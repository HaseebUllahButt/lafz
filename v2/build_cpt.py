"""Build the continued-pretraining blocks for Lafz v2.

python v2/build_cpt.py [--data C:/Users/pc/lafz-data] [--ur-tokens 30e6] [--en-tokens 10e6] [--block 2048]

Urdu: Urdu Wikipedia (stubs removed), FineWeb-2 Urdu web text (Wikipedia copies removed),
and Urdu poetry and prose from Wikisource. English replay: English Wikipedia, read in part.
Every document is cleaned, normalised, filtered and deduplicated; 1% of documents per source
are held out for bits-per-character evaluation. Writes cpt_train.npy (uint32, rows of block+1
tokens), heldout.jsonl and cpt_stats.json.
"""
import argparse
import hashlib
import html
import json
import os
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

URDU_ONLY = re.compile(r"[ٹڈڑںےۓھہۂۃیۍ]")  # letters Arabic does not use: a line with them is Urdu
URDU_SCRIPT = re.compile(r"[\u0600-\u06FF]")
LATIN = re.compile(r"[A-Za-z]")
STOP = set("کا کی کو کہ ہے ہیں میں کے ایک بھی وہ یا نہ اور تھا تھے ہوا سے اس پر نے تو یہ تک لیے تھی جو".split())
INVISIBLE = re.compile(r"[\u200b\u200d\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff\u061c\u0640]")
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


def normalize(text):
    """NFC first (so ئ stays one letter), then Urdu letter forms on Urdu lines only."""
    text = unicodedata.normalize("NFC", html.unescape(text))
    text = CONTROL.sub(" ", INVISIBLE.sub("", text)).replace("\u00a0", " ")
    out = []
    for line in text.split("\n"):
        if URDU_ONLY.search(line):  # leave Arabic quotations alone
            line = line.replace("\u064a", "\u06cc").replace("\u0649", "\u06cc").replace("\u0643", "\u06a9")
            line = line.replace("\u06cc\u0654", "\u0626")
        out.append(re.sub(r"[ \t]+", " ", line).strip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def urdu_ok(text, min_chars):
    if len(text) < min_chars:
        return False
    letters = len(URDU_SCRIPT.findall(text)) + len(LATIN.findall(text))
    if letters == 0 or len(URDU_SCRIPT.findall(text)) / letters < 0.8:
        return False
    words = text.split()
    return sum(w in STOP for w in words) >= 0.08 * len(words)  # real Urdu prose, not lists or tables


def wikipedia_ur(raw, stats):
    t = pq.read_table(raw / "ur_wikipedia.parquet", columns=["title", "text"])
    for title, text in zip(t.column("title").to_pylist(), t.column("text").to_pylist()):
        stats["ur_wiki_seen"] += 1
        text = normalize(text)
        # drop reference and see-also tails that survive in the plain-text dump
        text = re.split(r"\n(حوالہ جات|مزید دیکھیے|بیرونی روابط|حوالے)\s*\n", text)[0]
        if urdu_ok(text, 600):
            yield "ur_wiki", text


def fineweb_ur(raw, stats):
    for name in ("fineweb2_ur_train_head.parquet", "fineweb2_ur_test.parquet"):
        t = pq.read_table(raw / name, columns=["text", "url"])
        for text, url in zip(t.column("text").to_pylist(), t.column("url").to_pylist()):
            stats["ur_web_seen"] += 1
            if "wikipedia.org" in (url or ""):  # already in the Wikipedia part
                stats["ur_web_wiki_copy"] += 1
                continue
            text = normalize(text)
            if urdu_ok(text, 400):
                yield "ur_web", text


def literature(raw, stats):
    t = pq.read_table(raw / "ur_literature.parquet", columns=["genre", "text", "title"])
    for genre, text in zip(t.column("genre").to_pylist(), t.column("text").to_pylist()):
        stats["ur_lit_seen"] += 1
        text = normalize(text)
        if len(text) >= 200 and len(URDU_SCRIPT.findall(text)) > 0.6 * len(text.replace(" ", "")):
            yield "ur_lit", text


def wikipedia_en(stats, chars):
    """English replay: the first articles of one English Wikipedia shard, read over HTTP."""
    from huggingface_hub import HfFileSystem

    fs, got = HfFileSystem(), 0
    path = "datasets/wikimedia/wikipedia/20231101.en/train-00005-of-00041.parquet"
    with fs.open(path, "rb", block_size=8 * 2**20) as f:
        pf = pq.ParquetFile(f)
        for g in range(pf.num_row_groups):
            for text in pf.read_row_group(g, columns=["text"]).column("text").to_pylist():
                stats["en_seen"] += 1
                text = re.split(r"\n(References|See also|External links|Further reading|Notes)\s*\n", text)[0]
                text = unicodedata.normalize("NFC", text).strip()
                if len(text) >= 1000:
                    got += len(text)
                    yield "en_wiki", text
                if got >= chars:
                    return


def boilerplate(docs, min_docs=8):
    """Lines that repeat across many documents (menus, share buttons, footers)."""
    seen = Counter()
    for _, text in docs:
        seen.update({ln for ln in text.split("\n") if 10 <= len(ln) <= 200})
    return {ln for ln, n in seen.items() if n >= min_docs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("LAFZ_DATA", "C:/Users/pc/lafz-data"))
    ap.add_argument("--ur-tokens", type=float, default=30e6)
    ap.add_argument("--en-tokens", type=float, default=10e6)
    ap.add_argument("--block", type=int, default=2048)
    ap.add_argument("--keep-heldout", action="store_true",
                    help="keep the existing heldout.jsonl (so models stay comparable) and never train on its documents")
    args = ap.parse_args()
    data, raw = Path(args.data), Path(args.data) / "raw"
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained((data / "base_path.txt").read_text().strip())
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    rng = random.Random(417)
    stats = Counter()
    keep = set()
    if args.keep_heldout and (data / "heldout.jsonl").exists():
        keep = {json.loads(l)["text"] for l in (data / "heldout.jsonl").open(encoding="utf-8")}
        print("keeping", len(keep), "held-out documents", flush=True)

    ur = list(wikipedia_ur(raw, stats)) + list(fineweb_ur(raw, stats)) + list(literature(raw, stats))
    stats["ur_docs_after_filter"] = len(ur)
    print("urdu documents after filtering:", len(ur), flush=True)
    bad = boilerplate([d for d in ur if d[0] == "ur_web"])
    stats["boilerplate_lines"] = len(bad)
    seen, docs = set(), []
    for src, text in ur:
        if src == "ur_web":
            kept = [ln for ln in text.split("\n") if ln not in bad]
            stats["boilerplate_removed"] += text.count("\n") + 1 - len(kept)
            text = "\n".join(kept).strip()
            if not urdu_ok(text, 400):
                continue
        key = hashlib.sha1(re.sub(r"\W+", "", text[:1000]).encode()).digest()  # exact and near-exact copies
        if key in seen:
            stats["dupes_" + src] += 1
            continue
        seen.add(key)
        docs.append((src, text[:50000]))  # a whole book would crowd out everything else
    rng.shuffle(docs)

    # Mix by token budget: literature in full, the rest split evenly between Wikipedia and the web.
    held, train, tokens = [], [], Counter()
    budget = {"ur_lit": args.ur_tokens, "ur_wiki": args.ur_tokens * 0.47, "ur_web": args.ur_tokens * 0.47}
    batch = []

    def flush():
        if not batch:
            return
        ids = tok([t for _, t in batch], add_special_tokens=False)["input_ids"]
        for (s, t), x in zip(batch, ids):
            if tokens[s] >= budget[s]:
                continue
            tokens[s] += len(x)
            stats["chars_" + s] += len(t)
            train.append(x + [eos])
        batch.clear()

    for i, (src, text) in enumerate(docs):
        if keep and text in keep:
            stats["heldout_kept_" + src] += 1
            continue
        if not keep and i % 100 == 0 and len(held) < 3000:  # 1% held out, never trained on
            held.append(dict(src=src, text=text))
            continue
        if tokens[src] < budget[src]:
            batch.append((src, text))
        if len(batch) >= 256:
            flush()
        if sum(tokens[s] for s in ("ur_lit", "ur_wiki", "ur_web")) >= args.ur_tokens:
            break
    flush()
    print("urdu tokens:", dict(tokens), flush=True)
    budget["en_wiki"] = args.en_tokens
    en_docs = list(wikipedia_en(stats, chars=args.en_tokens * 4.6))
    for j, (src, text) in enumerate(en_docs):
        if keep and text in keep:
            stats["heldout_kept_" + src] += 1
            continue
        if not keep and j % 100 == 0:
            held.append(dict(src=src, text=text))
            continue
        batch.append((src, text))
        if len(batch) >= 256:
            flush()
    flush()

    rng.shuffle(train)
    flat = np.fromiter((t for x in train for t in x), dtype=np.uint32)
    n = len(flat) // (args.block + 1)
    blocks = flat[: n * (args.block + 1)].reshape(n, args.block + 1)
    np.save(data / "cpt_train.npy", blocks)
    if not keep:
        with (data / "heldout.jsonl").open("w", encoding="utf-8") as f:
            for h in held:
                f.write(json.dumps(h, ensure_ascii=False) + "\n")
    stats.update({"tokens_" + k: int(v) for k, v in tokens.items()})
    stats.update(blocks=int(n), block=args.block, heldout_docs=len(held) or len(keep), train_docs=len(train))
    (data / "cpt_stats.json").write_text(json.dumps(dict(sorted(stats.items())), indent=1))
    print(json.dumps(dict(sorted(stats.items())), indent=1))


if __name__ == "__main__":
    main()
