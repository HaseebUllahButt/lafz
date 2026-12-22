"""Build continued-pretraining blocks on Colab.

Urdu: Assignment 1 corpus (data/train.txt in urdu_bpe_data.tar.gz), cleaned and deduplicated.
English replay: one Wikipedia shard that earlier runs never sampled.
Writes /content/cpt_train.npy (uint32, rows of BLOCK+1 tokens) and /content/cpt_stats.json.
"""

import gzip
import hashlib
import html
import json
import os
import re
import tarfile
import unicodedata

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

BLOCK = 1024
UR_TOK = int(os.environ.get("UR_TOK", "21000000"))
EN_FRAC = float(os.environ.get("EN_FRAC", "0.25"))
EN_TOK = int(UR_TOK * EN_FRAC / (1 - EN_FRAC))
EOS = 151643
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
COMMON = set("کا کی کو کہ ہے ہیں میں کے ایک بھی وہ یا نہ اور تھا تھے ہوا سے اس پر نے تو یہ تک لیے تھی جو".split())


def clean(text):
    text = unicodedata.normalize("NFC", html.unescape(text))
    text = re.sub(r"<[^>\n]{1,160}>|https?://\S+|[\x00-\x09\x0b-\x1f​-‏�]", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def docs(f, name):
    parts = []
    for b in f.extractfile(f.getmember(f"data/{name}.txt")):
        if b.strip() == b"<|endoftext|>":
            yield b"".join(parts).strip()
            parts = []
        else:
            parts.append(b)


def pack(stream, target):
    buf, rows = [], []
    for ids in stream:
        buf.extend(ids + [EOS])
        while len(buf) >= BLOCK + 1:
            rows.append(buf[: BLOCK + 1])
            buf = buf[BLOCK + 1 :]
        if len(rows) * BLOCK >= target:
            break
    return np.array(rows, dtype=np.uint32)


def subset():
    """Train-split documents already cut on the VM (val/test documents removed by hash there)."""
    with gzip.open("/content/ur_subset.jsonl.gz", "rt") as f:
        for line in f:
            yield json.loads(line).encode()


def urdu(stats):
    if os.path.exists("/content/ur_subset.jsonl.gz"):
        held, stream = set(), subset()
        stats["ur_source"] = "Assignment 1 data/train.txt, first documents after removing val/test duplicates"
    else:
        tf = tarfile.open("/content/urdu_bpe_data.tar.gz", "r:gz")
        held = {hashlib.sha256(d).digest() for k in ("val", "test") for d in docs(tf, k)}
        stream = docs(tarfile.open("/content/urdu_bpe_data.tar.gz", "r:gz"), "train")
    seen = set()
    batch = []
    stats.update(ur_docs=0, ur_dupes=0, ur_held_out_skipped=0, ur_filtered=0)
    for d in stream:
        h = hashlib.sha256(d).digest()
        if h in held:
            stats["ur_held_out_skipped"] += 1
            continue
        if h in seen:
            stats["ur_dupes"] += 1
            continue
        seen.add(h)
        t = clean(d.decode("utf-8", "ignore"))
        w = t.split()
        if len(t) < 400 or sum(x in COMMON for x in w) < len(w) * 0.12 or len(re.findall("[A-Za-z]", t)) > len(t) * 0.1:
            stats["ur_filtered"] += 1
            continue
        stats["ur_docs"] += 1
        batch.append(t)
        if len(batch) == 512:
            yield from tok(batch, add_special_tokens=False)["input_ids"]
            batch = []
    if batch:
        yield from tok(batch, add_special_tokens=False)["input_ids"]


def english(stats):
    p = hf_hub_download("wikimedia/wikipedia", "20231101.en/train-00040-of-00041.parquet", repo_type="dataset")
    stats["en_source"] = "wikimedia/wikipedia 20231101.en train-00040-of-00041.parquet"
    stats["en_docs"] = 0
    for b in pq.ParquetFile(p).iter_batches(batch_size=512, columns=["text"]):
        texts = [clean(t) for t in b.column(0).to_pylist() if len(t) > 600]
        stats["en_docs"] += len(texts)
        yield from tok(texts, add_special_tokens=False)["input_ids"]


def main():
    stats = dict(block=BLOCK, ur_target=UR_TOK, en_target=EN_TOK)
    ur = pack(urdu(stats), UR_TOK)
    en = pack(english(stats), EN_TOK)
    stats.update(ur_blocks=len(ur), en_blocks=len(en), ur_tokens=int(len(ur) * BLOCK), en_tokens=int(len(en) * BLOCK))
    stats["en_share"] = round(len(en) / (len(ur) + len(en)), 4)
    data = np.concatenate([ur, en])
    np.random.default_rng(417).shuffle(data, axis=0)
    np.save("/content/cpt_train.npy", data)
    json.dump(stats, open("/content/cpt_stats.json", "w"), indent=1)
    print(stats, flush=True)


if __name__ == "__main__":
    main()
