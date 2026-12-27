"""Write the static Hugging Face Space for Lafz v2: the chat page of demo/index.html, talking to Modal.

    python deploy/build_space.py [--api URL] [--out DIR]
    hf upload ahmedkhubaib7/lafz DIR . --repo-type space

The Space only serves this one page (free); the model runs on the Modal server (deploy/modal_app.py).
"""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = """---
title: Lafz v2
emoji: 💬
colorFrom: gray
colorTo: blue
sdk: static
pinned: false
license: apache-2.0
short_description: A small Urdu and English assistant (CS-417, NUST)
models:
  - ahmedkhubaib7/lafz-v2
---

# Lafz v2

A small Urdu and English chat assistant: Qwen3.5-0.8B after Urdu reading and instruction tuning.
This page is the front end only. Replies come from a GPU server on Modal that sleeps when nobody
is chatting, so the first reply after a quiet spell can take up to a minute.

- Weights: [ahmedkhubaib7/lafz-v2](https://huggingface.co/ahmedkhubaib7/lafz-v2)
- Code: [github.com/HaseebUllahButt/lafz](https://github.com/HaseebUllahButt/lafz)

Factual questions are looked up on Wikipedia first, so they are sent to Wikipedia's servers.
It is a small model: check anything important.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="https://khubaib-ahmed7--lafz-v2-web.us-east.modal.run/")
    ap.add_argument("--out", default=str(ROOT.parent / "lafz-data" / "release" / "space-static"))
    a = ap.parse_args()
    page = (ROOT / "demo" / "index.html").read_text(encoding="utf-8")
    api = a.api.rstrip("/") + "/"
    rep = [
        ('<meta name="lafz-api" content="">', f'<meta name="lafz-api" content="{api}">'),
        ('<a href="report.pdf" target="_blank" rel="noopener">Report</a>',
         '<a href="https://github.com/HaseebUllahButt/lafz/blob/main/report/report.pdf" target="_blank" rel="noopener">Report</a>'),
        ('let MODELS = [["Lafz", "Read Urdu first, then learned to chat"], ["Instructions only", "Learned to chat without the Urdu reading"], ["Qwen Instruct", "The original model, for comparison"]];',
         'let MODELS = [["Lafz v2", "Qwen3.5-0.8B after Urdu reading and instruction tuning"]];'),
    ]
    for old, new in rep:
        if page.count(old) != 1:
            raise SystemExit(f"demo/index.html changed, cannot find: {old[:60]}")
        page = page.replace(old, new)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(page, encoding="utf-8")
    (out / "README.md").write_text(README, encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
