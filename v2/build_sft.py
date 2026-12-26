"""Build the SFT mix for Lafz v2 from open data and our own verified rows.

python v2/build_sft.py [--data C:/Users/pc/lafz-data]

Writes sft_train.jsonl, sft_dev.jsonl and eval/facts_test.jsonl (held-out facts) plus sft_stats.json.
Each row is {"src": ..., "messages": [{"role": "user"|"assistant", "content": ...}, ...]}.
"""
import argparse
import hashlib
import io
import json
import os
import random
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from build_cpt import normalize

NOT_UR = "یہ بات متن میں نہیں بتائی گئی۔"
rng = random.Random(417)


def chat(*turns, src):
    roles = ["user", "assistant"] * len(turns)
    return dict(src=src, messages=[dict(role=r, content=t.strip()) for r, t in zip(roles, turns)])


def held_out(key, share=0.1):
    """Stable split by subject, so no fact about a test subject is ever trained on."""
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % 1000 < share * 1000


# ---------- open datasets ----------

def traversaal(raw, n=25000):
    t = pq.read_table(raw / "traversaal_train.parquet").to_pylist()
    by = defaultdict(list)
    for r in t:
        if r["instruction"] and r["output"] and len(r["output"]) < 3000:
            by[r["category"]].append(r)
    per = n // len(by)
    rows = []
    for cat, items in by.items():
        rng.shuffle(items)
        for r in items[: max(per, n - per * (len(by) - 1)) if cat == "generation" else per]:
            rows.append(chat(normalize(r["instruction"]), normalize(r["output"]), src=f"traversaal_{cat}"))
    return rows


def window(context, start, size=550):
    """The sentences around a character offset, at most `size` characters."""
    sents, pos, out = re.split(r"(?<=[۔.!?؟])\s+", context), 0, []
    spans = []
    for s in sents:
        spans.append((pos, pos + len(s), s))
        pos += len(s) + 1
    hit = next((i for i, (a, b, _) in enumerate(spans) if a <= start < b + 1), 0)
    lo = hi = hit
    text = spans[hit][2]
    while True:
        grown = False
        if lo > 0 and len(spans[lo - 1][2]) + len(text) < size:
            lo -= 1; text = spans[lo][2] + " " + text; grown = True
        if hi + 1 < len(spans) and len(spans[hi + 1][2]) + len(text) < size:
            hi += 1; text = text + " " + spans[hi][2]; grown = True
        if not grown:
            return text


READ_FORMS = ['متن: "{p}" سوال: {q}', 'یہ پڑھ کر جواب دیں: "{p}" {q}', '"{p}" اس متن کے مطابق، {q}',
              'پیغام: "{p}" سوال: {q}', '{q}\nمتن: "{p}"']


def uqa(raw, n_yes=8000, n_no=2000):
    t = pq.read_table(raw / "uqa_train.parquet").to_pylist()
    rng.shuffle(t)
    rows, yes, no = [], 0, 0
    for r in t:
        q, ctx = normalize(r["question"] or ""), normalize(r["context"] or "")
        if not q or not ctx:
            continue
        if r["is_impossible"]:
            if no >= n_no:
                continue
            passage, answer = window(ctx, 0), NOT_UR
            no += 1
        else:
            a = normalize(r["answer"] or "")
            if yes >= n_yes or not a or len(a) > 120:
                continue
            passage = window(ctx, int(r["answer_start"] or 0))
            if a not in passage:
                continue
            answer = a if a.endswith(("۔", ".")) else a + "۔"
            yes += 1
        form = rng.choice(READ_FORMS)
        rows.append(chat(form.format(p=passage.replace('"', "'"), q=q), answer, src="uqa"))
        if yes >= n_yes and no >= n_no:
            break
    return rows


def aya(raw):
    t = pq.read_table(raw / "aya_train.parquet").to_pylist()
    return [chat(normalize(r["inputs"]), normalize(r["targets"]), src="aya")
            for r in t if r["language"] and "urdu" in r["language"].lower() and r["targets"]]


SUM_FORMS = ["اس خبر کا مختصر خلاصہ لکھیں:\n{t}", "خلاصہ لکھیں:\n{t}", "ایک دو جملوں میں بتائیں کہ اس خبر میں کیا ہے:\n{t}",
             "{t}\n\nاس متن کا خلاصہ کیا ہے؟"]


def xlsum(raw, n=4000):
    rows = []
    with tarfile.open(raw / "xlsum_urdu.tar.bz2", "r:bz2") as tf:
        member = next(m for m in tf.getmembers() if m.name.endswith("_train.jsonl"))
        for line in io.TextIOWrapper(tf.extractfile(member), encoding="utf-8"):
            r = json.loads(line)
            text, summ = normalize(r["text"]), normalize(r["summary"])
            if len(text) < 300 or not summ:
                continue
            if len(text) > 1500:
                text = text[:1500].rsplit("۔", 1)[0] + "۔"
            rows.append(chat(rng.choice(SUM_FORMS).format(t=text), summ, src="xlsum"))
            if len(rows) >= n:
                break
    return rows


POEM_ASK = ["{a} کے چند اشعار سنائیں۔", "{a} کی کوئی غزل سنائیں۔", "{a} کا کلام سنائیں۔", "مجھے {a} کی شاعری کا نمونہ دکھائیں۔"]
POEM_ANY = ["اردو کے چند اچھے اشعار سنائیں۔", "کوئی خوبصورت اردو غزل سنائیں۔", "اردو شاعری کا ایک نمونہ دکھائیں۔"]


def poetry(raw, n=1500):
    """Real verses with their poet: the model learns to quote, not to invent nonsense."""
    t = pq.read_table(raw / "ur_literature.parquet", columns=["genre", "author", "text", "title"]).to_pylist()
    rows = []
    rng.shuffle(t)
    for r in t:
        if r["genre"] != "poetry" or not r["author"]:
            continue
        lines = [ln.strip() for ln in normalize(r["text"]).split("\n") if 8 < len(ln.strip()) < 90]
        if len(lines) < 4:
            continue
        k = rng.choice([2, 4, 6])
        start = rng.randrange(0, max(1, len(lines) - k)) // 2 * 2  # start at a couplet
        verse = "\n".join(lines[start:start + k])
        if rng.random() < 0.7:
            q = rng.choice(POEM_ASK).format(a=r["author"])
            a = f"{r['author']} کے یہ اشعار پیش ہیں:\n{verse}"
        else:
            q = rng.choice(POEM_ANY)
            a = f"یہ اشعار {r['author']} کے ہیں:\n{verse}"
        rows.append(chat(q, a, src="poetry"))
        if len(rows) >= n:
            break
    return rows


def smoltalk(raw, n=8000):
    t = pq.read_table(raw / "smoltalk_0.parquet").to_pylist()
    rng.shuffle(t)
    rows = []
    for r in t:
        msgs = [m for m in r["messages"] if m["role"] in ("user", "assistant")]
        if len(msgs) < 2 or msgs[0]["role"] != "user" or sum(len(m["content"]) for m in msgs) > 6000:
            continue
        if len(msgs) % 2:
            msgs = msgs[:-1]
        rows.append(dict(src="smoltalk", messages=[dict(role=m["role"], content=m["content"].strip()) for m in msgs]))
        if len(rows) >= n:
            break
    return rows


# ---------- our own rows ----------

WHO_UR = ["آپ کون ہیں؟", "تم کون ہو؟", "اپنا تعارف کرائیں۔", "آپ کا نام کیا ہے؟", "آپ کو کس نے بنایا؟", "کیا آپ انسان ہیں؟",
          "آپ کیا کر سکتے ہیں؟", "تمہیں کس نے بنایا ہے؟", "آپ کون سا ماڈل ہیں؟", "کیا آپ چیٹ جی پی ٹی ہیں؟"]
WHO_EN = ["Who are you?", "What are you?", "Introduce yourself.", "What is your name?", "Who made you?", "Are you human?",
          "What can you do?", "Who built you?", "Which model are you?", "Are you ChatGPT?"]
ME_UR = ["میں لفظ ہوں، اردو اور انگریزی کا ایک چھوٹا معاون۔ مجھے نسٹ کے CS-417 کورس کے طلبہ نے بنایا ہے۔ میں سوالوں کے جواب، ترجمہ، خلاصہ اور لکھنے میں مدد کر سکتا ہوں۔ میں چھوٹا ماڈل ہوں، اس لیے اہم باتوں کی تصدیق ضرور کریں۔",
         "میرا نام لفظ ہے۔ میں ایک چھوٹا زبانی ماڈل ہوں جسے اردو اور انگریزی میں بات کرنے کے لیے تربیت دی گئی ہے۔ میں انسان نہیں ہوں۔"]
ME_EN = ["I am Lafz, a small Urdu and English assistant made by students of the CS-417 course at NUST. I can answer questions, translate, summarise and help with writing. I am a small model, so please check important facts.",
         "My name is Lafz. I am a small language model trained to talk in Urdu and English. I am not a human."]


def identity():
    rows = []
    for q in WHO_UR:
        for a in ME_UR:
            rows += [chat(q, a, src="identity")] * 6
    for q in WHO_EN:
        for a in ME_EN:
            rows += [chat(q, a, src="identity")] * 6
    for q in ["Translate into Urdu: Who are you?", "Translate into English: آپ کون ہیں؟"]:  # tasks stay tasks
        rows.append(chat(q, "آپ کون ہیں؟" if "Urdu" in q else "Who are you?", src="identity"))
    return rows


FOLLOW = {"born": ("اور وہ کب پیدا ہوئے؟", "And when were they born?"),
          "pk_born": ("اور وہ کب پیدا ہوئے؟", "And when were they born?"),
          "birthplace": ("اور وہ کہاں پیدا ہوئے؟", "And where were they born?"),
          "pk_birthplace": ("اور وہ کہاں پیدا ہوئے؟", "And where were they born?"),
          "died": ("ان کا انتقال کب ہوا؟", "When did they die?"),
          "currency": ("اور وہاں کی کرنسی کیا ہے؟", "And what is its currency?"),
          "continent": ("یہ کس براعظم میں ہے؟", "Which continent is it in?"),
          "capital": ("اور اس کا دارالحکومت کیا ہے؟", "And what is its capital?")}


def facts(data):
    """Wikidata rows: train on most subjects, keep 10% of subjects for the factual-accuracy test."""
    path = data / "gen" / "wikifacts.jsonl"
    if not path.exists():
        print("no wikifacts yet:", path)
        return [], [], []
    rows = [json.loads(l) for l in path.open(encoding="utf-8")]
    train, test = [], []
    by_subject = defaultdict(list)
    for r in rows:
        lang, key = r["task"][:2], r["sid"]  # the Wikidata id of the subject, the same in both languages
        if held_out(key):
            if r["kind"] == "qa":
                test.append(dict(q=r["q"], a=r["a"], rel=r["rel"], lang=lang))
            continue
        train.append(chat(r["q"], r["a"], src=f"facts_{r['kind']}"))
        if r["kind"] == "qa":
            by_subject[(lang, key)].append(r)
    # Two-turn chats about one subject: the second question uses a pronoun, so the model must use the first turn.
    multi = []
    for (lang, _), items in by_subject.items():
        if len(items) < 2:
            continue
        a, b = items[0], items[1]
        if b["rel"] in FOLLOW:
            follow = FOLLOW[b["rel"]][0 if lang == "ur" else 1]
            multi.append(chat(a["q"], a["a"], follow, b["a"], src="facts_multi"))
    return train, multi, test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("LAFZ_DATA", "C:/Users/pc/lafz-data"))
    args = ap.parse_args()
    data, raw = Path(args.data), Path(args.data) / "raw"
    parts = dict(traversaal=traversaal(raw), uqa=uqa(raw), aya=aya(raw), xlsum=xlsum(raw), poetry=poetry(raw),
                 smoltalk=smoltalk(raw), identity=identity())
    f_train, f_multi, f_test = facts(data)
    parts.update(facts=f_train, facts_multi=f_multi)
    rows = [r for p in parts.values() for r in p]
    # remove exact duplicate prompts (keep the first)
    seen, uniq = set(), []
    for r in rows:
        k = r["messages"][0]["content"]
        if k in seen and r["src"] != "identity":
            continue
        seen.add(k)
        uniq.append(r)
    rng.shuffle(uniq)
    dev = [r for r in uniq if r["src"] != "identity"][:600]
    dev_ids = {id(r) for r in dev}
    train = [r for r in uniq if id(r) not in dev_ids]
    for name, items in (("sft_train.jsonl", train), ("sft_dev.jsonl", dev)):
        with (data / name).open("w", encoding="utf-8") as f:
            for r in items:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (data / "eval").mkdir(exist_ok=True)
    with (data / "eval" / "facts_test.jsonl").open("w", encoding="utf-8") as f:
        for r in f_test:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = dict(parts={k: len(v) for k, v in parts.items()}, train=len(train), dev=len(dev),
                 facts_test=len(f_test), dupes_removed=len(rows) - len(uniq),
                 by_src=dict(Counter(r["src"] for r in train).most_common()))
    (data / "sft_stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    print(json.dumps(stats, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
