---
title: Lafz
emoji: 💬
colorFrom: gray
colorTo: blue
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12.12"
app_file: app.py
pinned: false
license: apache-2.0
short_description: A small Urdu and English assistant (CS-417, NUST)
models:
  - ahmedkhubaib7/lafz-v2
  - ahmedkhubaib7/lafz-v1
  - Qwen/Qwen2.5-0.5B-Instruct
---

# Lafz

A small Urdu and English chat assistant. Choose the model in the menu:

- **Lafz v2:** Qwen3.5-0.8B after Urdu reading and instruction tuning on open data ([weights](https://huggingface.co/ahmedkhubaib7/lafz-v2))
- **Lafz v1:** Qwen2.5-0.5B, the course submission ([weights](https://huggingface.co/ahmedkhubaib7/lafz-v1))
- **Qwen Instruct:** the official Qwen2.5-0.5B-Instruct, for comparison ([weights](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct))

The page and the models both run here, on a free Hugging Face GPU (ZeroGPU). Each visitor has a daily
share of GPU replies, and it is larger when you are signed in to Hugging Face. After that, replies come from
the CPU and are slower. After a quiet spell, the Space needs a minute or two to start.

- Report: [report.pdf](report.pdf); results: [lafz-results.xlsx](lafz-results.xlsx)
- Code: [github.com/HaseebUllahButt/lafz](https://github.com/HaseebUllahButt/lafz)

Factual questions are looked up on Wikipedia first, so they are sent to Wikipedia's servers.
It is a small model: check anything important.
