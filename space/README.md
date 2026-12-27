---
title: Lafz
emoji: 💬
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 5.50.0
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
short_description: A small Urdu and English assistant (CS-417, NUST)
models:
- ahmedkhubaib7/lafz-v2
---

# Lafz

A small Urdu and English assistant made for the CS-417 (Large Language Models) course at NUST. The model is
[Lafz v2](https://huggingface.co/ahmedkhubaib7/lafz-v2), which is Qwen3.5-0.8B after Urdu reading and instruction tuning.

The app answers questions about itself and plain arithmetic directly. For factual questions it looks up a short
Wikipedia passage and has the model answer from it, showing the source under the reply. Everything else goes
to the model as it is. It runs on a free CPU, so replies stream at a few words a second, and the first visit after a
quiet spell wakes the Space up, which takes a minute or two.

Code: [github.com/HaseebUllahButt/lafz](https://github.com/HaseebUllahButt/lafz) (`demo/` is this app; `space/` holds
this page and the requirements).
