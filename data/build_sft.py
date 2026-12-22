"""Merge generated rows into SFT train/dev files.

Removes exact and near duplicates, and any row whose question or passage is close to an exam item
(character 4-gram Jaccard >= 0.35 on the quoted text or the question). Writes sft_train.jsonl,
sft_dev.jsonl and build_stats.json next to this file.
"""

import json
import random
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXAM = json.load(open(HERE.parent / "data/exam.json"))


def norm(s):
    return re.sub(r"[\W_]+", " ", s.lower()).strip()


def grams(s, n=4):
    s = norm(s)
    return {s[i : i + n] for i in range(max(1, len(s) - n + 1))}


def quoted(s):
    m = re.findall(r'"([^"]{8,})"', s)
    return max(m, key=len) if m else s


def jac(a, b):
    return len(a & b) / max(1, len(a | b))


def main():
    exam = [(grams(x["q"]), grams(quoted(x["q"]))) for x in EXAM]
    rows, stats = [], Counter()
    for f in sorted((HERE / "out").glob("*.jsonl")):
        for line in open(f):
            rows.append(json.loads(line))
    stats["raw"] = len(rows)
    seen_q, seen_a, keep = set(), Counter(), []
    for r in rows:
        k = norm(r["q"])
        if k in seen_q:
            stats["dup_question"] += 1
            continue
        seen_q.add(k)
        if r["task"] in ("en2ur", "ur2en") and seen_a[norm(r["a"])]:
            stats["dup_translation"] += 1
            continue
        seen_a[norm(r["a"])] += 1
        gq, gp = grams(r["q"]), grams(quoted(r["q"]))
        if any(jac(gq, eq) >= 0.35 or jac(gp, ep) >= 0.35 for eq, ep in exam):
            stats["near_exam"] += 1
            continue
        keep.append(r)
    rng = random.Random(417)
    rng.shuffle(keep)
    dev = keep[:600]
    train = keep[600:]
    stats["train"] = len(train)
    stats["dev"] = len(dev)
    stats.update({"task_" + t: n for t, n in Counter(r["task"] for r in train).items()})
    with open(HERE / "sft_train.jsonl", "w") as f:
        for r in train:
            f.write(json.dumps(dict(q=r["q"], a=r["a"], task=r["task"]), ensure_ascii=False) + "\n")
    with open(HERE / "sft_dev.jsonl", "w") as f:
        for r in dev:
            f.write(json.dumps(dict(q=r["q"], a=r["a"], task=r["task"]), ensure_ascii=False) + "\n")
    json.dump(stats, open(HERE / "build_stats.json", "w"), indent=1)
    print(dict(stats))


if __name__ == "__main__":
    main()
