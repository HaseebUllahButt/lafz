"""Measure what the Wikipedia lookup adds: the held-out fact test, sent to a running demo server.

python v2/eval_lookup.py URL [--data DIR] [--n 847] [--workers 4]

Each of the held-out Wikidata questions (no fact about these subjects was trained on) is asked
twice through /api/chat, with the lookup on and off, and graded by the rule of evaluate.py:
the reply must contain the answer's year, or its first two words that are not in the question.
Replies are cut at 300 characters in both conditions. Writes results/v2/eval_lookup.json.
"""
import argparse
import base64
import json
import random
import re
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def digits(s):
    return s.translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")).replace(",", "").replace("٬", "")


def correct(row, reply):  # the same rule as evaluate.facts()
    key = re.findall(r"\d{3,4}", digits(row["a"]))
    if key:
        return all(k in digits(reply) for k in key[-1:])
    words = [w for w in re.findall(r"[^\W\d_]+", row["a"]) if w not in row["q"]]
    return bool(words) and all(w in reply for w in words[:2])


def ask(url, model, question, wiki, limit=300):
    body = json.dumps(dict(message=question, model=model, wiki=wiki)).encode()
    req = urllib.request.Request(url.rstrip("/") + "/api/chat", body, {"content-type": "application/json"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                meta = json.loads(base64.b64decode(r.headers["X-Lafz-Meta"]).decode())
                text = b""
                while len(text) < 4 * limit:
                    chunk = r.read(256)
                    if not chunk:
                        break
                    text += chunk
                return meta, text.decode("utf-8", "ignore")[:limit]
        except Exception:
            time.sleep(5 * (attempt + 1))
    return dict(kind="error", sources=[]), ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--model", default="Lafz v2")
    ap.add_argument("--data", default="C:/Users/pc/lafz-data")
    ap.add_argument("--n", type=int, default=847)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    rows = [json.loads(l) for l in (Path(args.data) / "eval" / "facts_test.jsonl").open(encoding="utf-8")]
    random.Random(0).shuffle(rows)
    rows = rows[: args.n]

    def one(row):
        out = dict(q=row["q"], a=row["a"], rel=row["rel"], lang=row["lang"])
        for wiki in (False, True):
            meta, reply = ask(args.url, args.model, row["q"], wiki)
            tag = "on" if wiki else "off"
            out[tag] = dict(reply=reply, kind=meta.get("kind"), source=[s["title"] for s in meta.get("sources", [])],
                            ok=correct(row, reply))
        return out

    t = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        done = []
        for i, r in enumerate(pool.map(one, rows), 1):
            done.append(r)
            if i % 50 == 0:
                print(i, "of", len(rows), round((time.time() - t) / 60, 1), "min", flush=True)

    def score(items):
        n = len(items)
        on = [r for r in items if r["on"]["kind"] == "fact"]
        return dict(n=n, off=round(sum(r["off"]["ok"] for r in items) / n, 4),
                    on=round(sum(r["on"]["ok"] for r in items) / n, 4),
                    passage_used=round(len(on) / n, 4),
                    on_when_used=round(sum(r["on"]["ok"] for r in on) / max(1, len(on)), 4),
                    off_when_used=round(sum(r["off"]["ok"] for r in on) / max(1, len(on)), 4),
                    fixed=sum(r["on"]["ok"] and not r["off"]["ok"] for r in items),
                    broken=sum(r["off"]["ok"] and not r["on"]["ok"] for r in items))

    groups = defaultdict(list)
    for r in done:
        groups["all"].append(r)
        groups["lang:" + r["lang"]].append(r)
        groups["rel:" + r["rel"]].append(r)
    res = dict(model=args.model, url=args.url, minutes=round((time.time() - t) / 60, 1),
               scores={k: score(v) for k, v in sorted(groups.items())},
               errors=sum(r[c]["kind"] == "error" for r in done for c in ("on", "off")), items=done)
    out = Path(__file__).resolve().parents[1] / "results" / "v2" / "eval_lookup.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res["scores"]["all"]), "errors", res["errors"])


if __name__ == "__main__":
    main()
