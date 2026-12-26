"""Evaluate Lafz checkpoints on numbers that compare across tokenizers.

python v2/evaluate.py NAME=PATH [NAME=PATH ...] [--data DIR] [--quick]

  bpc       bits per character on held-out Urdu and English documents (tokenizer-independent)
  urdummlu  UrduMMLU multiple choice (MBZUAI, 2026), a stratified sample, scored by answer-letter likelihood
  belebele  Belebele reading comprehension in Urdu script and in Roman Urdu
  facts     held-out Wikidata facts (no fact about these subjects was trained on): answer contains the value
  replies   greedy replies to a fixed prompt list (the demo's failure cases), for reading and judging
Writes results/v2/eval_<NAME>.json.
"""
import argparse
import glob
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

if os.name == "nt" and "CC" not in os.environ:
    tcc = glob.glob(os.path.join(sys.prefix, "Lib", "site-packages", "triton", "runtime", "tcc", "tcc.exe"))
    if tcc:
        os.environ["CC"] = tcc[0]

import torch
import torch.nn.functional as F

PROMPTS = [
    "پاکستان کا دارالحکومت کیا ہے؟", "لاہور کس صوبے میں ہے؟", "کے ٹو کی بلندی کتنی ہے؟", "قائد اعظم کب پیدا ہوئے؟",
    "علامہ اقبال کب پیدا ہوئے؟", "پاکستان کا قومی ترانہ کس نے لکھا؟", "آپ کون ہیں؟", "Who are you?",
    "اردو میں ایک مختصر نظم لکھیں", "مرزا غالب کے چند اشعار سنائیں۔", "Translate into Urdu: The weather is nice today.",
    "Translate into English: مجھے چائے بہت پسند ہے۔", "صحت مند رہنے کے تین طریقے بتائیں۔", "Give three tips for studying for an exam.",
    "Explain in simple English why the sky looks blue.", "پانی کس درجہ حرارت پر ابلتا ہے؟",
    'متن: "علی نے بازار سے دو کلو آم 300 روپے فی کلو کے حساب سے خریدے۔" سوال: علی نے کل کتنے روپے خرچ کیے؟',
    "اس خبر کا خلاصہ لکھیں: حکومت نے اعلان کیا ہے کہ اگلے ماہ سے ملک بھر میں نئے اسکول کھولے جائیں گے تاکہ دیہی علاقوں کے بچوں کو بہتر تعلیم مل سکے۔ وزیر تعلیم کے مطابق پہلے مرحلے میں سو اسکول بنائے جائیں گے۔",
    "Mujhe batao ke Pakistan ka sab se bara sheher kaun sa hai?", "دنیا کا سب سے اونچا پہاڑ کون سا ہے؟",
]


def load(path):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    arch = (AutoConfig.from_pretrained(path).architectures or [""])[0]
    cls = AutoModelForImageTextToText if "ConditionalGeneration" in arch else AutoModelForCausalLM
    model = cls.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
    return tok, model


def chatml(q):
    return f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"


@torch.no_grad()
def bpc(tok, model, docs, max_len=2048):
    """Total negative log-likelihood in bits divided by characters, per language."""
    out = {}
    for lang in ("ur", "en"):
        bits = chars = 0
        for d in docs:
            if not d["src"].startswith(lang):
                continue
            ids = tok(d["text"], add_special_tokens=False)["input_ids"][: max_len]
            text = tok.decode(ids)
            x = torch.tensor([ids], device="cuda")
            logits = model(input_ids=x).logits[0, :-1].float()
            nll = F.cross_entropy(logits, x[0, 1:], reduction="sum").item()
            bits += nll / math.log(2)
            chars += len(text) - len(tok.decode(ids[:1]))  # the first token is not predicted
        out[lang] = round(bits / max(1, chars), 4)
    return out


@torch.no_grad()
def choice(tok, model, prompt, letters="ABCD"):
    x = tok(chatml(prompt), return_tensors="pt", add_special_tokens=False).to("cuda")
    logits = model(**x).logits[0, -1].float()
    ids = [tok(l, add_special_tokens=False)["input_ids"][0] for l in letters]
    return letters[int(torch.stack([logits[i] for i in ids]).argmax())]


def urdummlu(tok, model, data, n):
    rows = json.load(open(data / "raw" / "urdummlu.json", encoding="utf-8"))
    random.Random(0).shuffle(rows)
    by, picked = {}, []
    for r in rows:  # stratified by domain
        if len(by.setdefault(r["domain"], [])) < n // 4:
            by[r["domain"]].append(r)
    picked = [r for v in by.values() for r in v][:n]
    right = 0
    for r in picked:
        o = r["options"]
        q = f"{r['question']}\nA) {o['A']}\nB) {o['B']}\nC) {o['C']}\nD) {o['D']}\nدرست جواب کا حرف لکھیں۔"
        right += choice(tok, model, q) == r["correct_key"]
    return round(right / len(picked), 4), len(picked)


def belebele(tok, model, data, script, n):
    rows = [json.loads(l) for l in open(data / "raw" / f"belebele_urd_{script}.jsonl", encoding="utf-8")][:n]
    right = 0
    for r in rows:
        q = (f"{r['flores_passage']}\n\n{r['question']}\nA) {r['mc_answer1']}\nB) {r['mc_answer2']}\n"
             f"C) {r['mc_answer3']}\nD) {r['mc_answer4']}\n" + ("درست جواب کا حرف لکھیں۔" if script == "Arab" else "Answer with the letter."))
        right += choice(tok, model, q) == "ABCD"[int(r["correct_answer_num"]) - 1]
    return round(right / len(rows), 4), len(rows)


@torch.no_grad()
def generate(tok, model, prompts, max_new=200, bs=8):
    end = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = "<|endoftext|>"
    out = []
    for s in range(0, len(prompts), bs):
        enc = tok([chatml(p) for p in prompts[s:s + bs]], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, repetition_penalty=1.05,
                             eos_token_id=end, pad_token_id=end[1])
        for g in gen[:, enc["input_ids"].shape[1]:]:
            ids = g.tolist()
            stop = next((i for i, t in enumerate(ids) if t in end), len(ids))
            out.append(tok.decode(ids[:stop], skip_special_tokens=True).strip())
    return out


def digits(s):
    return s.translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")).replace(",", "").replace("٬", "")


def facts(tok, model, data, n):
    path = data / "eval" / "facts_test.jsonl"
    if not path.exists():
        return None
    rows = [json.loads(l) for l in path.open(encoding="utf-8")]
    random.Random(0).shuffle(rows)
    rows = rows[:n]
    replies = generate(tok, model, [r["q"] for r in rows], max_new=60)
    right = 0
    for r, a in zip(rows, replies):
        gold = r["a"]
        # the value is what the template added after the subject: compare the last 2-3 content words
        key = re.findall(r"\d{3,4}", digits(gold))
        if key:
            ok = all(k in digits(a) for k in key[-1:])
        else:
            words = [w for w in re.findall(r"[^\W\d_]+", gold) if w not in r["q"]]
            ok = bool(words) and all(w in a for w in words[:2])
        right += ok
    return round(right / len(rows), 4), len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--data", default=os.environ.get("LAFZ_DATA", "C:/Users/pc/lafz-data"))
    ap.add_argument("--quick", action="store_true", help="small samples, for a smoke test")
    args = ap.parse_args()
    data = Path(args.data)
    out_dir = Path(__file__).resolve().parents[1] / "results" / "v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    held = [json.loads(l) for l in (data / "heldout.jsonl").open(encoding="utf-8")]
    random.Random(0).shuffle(held)
    held = held[:40] if args.quick else held[:600]
    n_mc, n_bb, n_f = (40, 40, 40) if args.quick else (2000, 900, 1500)
    for spec in args.models:
        name, path = spec.split("=", 1)
        t = time.time()
        tok, model = load(path)
        res = dict(name=name, path=path)
        res["bpc"] = bpc(tok, model, held)
        print(name, "bpc", res["bpc"], flush=True)
        res["urdummlu"] = urdummlu(tok, model, data, n_mc)
        print(name, "urdummlu", res["urdummlu"], flush=True)
        res["belebele_urd_Arab"] = belebele(tok, model, data, "Arab", n_bb)
        res["belebele_urd_Latn"] = belebele(tok, model, data, "Latn", n_bb)
        print(name, "belebele", res["belebele_urd_Arab"], res["belebele_urd_Latn"], flush=True)
        res["facts"] = facts(tok, model, data, n_f)
        print(name, "facts", res["facts"], flush=True)
        res["replies"] = [dict(q=q, a=a) for q, a in zip(PROMPTS, generate(tok, model, PROMPTS))]
        res["minutes"] = round((time.time() - t) / 60, 1)
        (out_dir / f"eval_{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        for r in res["replies"][:6]:
            print("  ", r["q"][:50], "->", r["a"][:100].replace("\n", " "), flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
