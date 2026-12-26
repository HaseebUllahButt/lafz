# Lafz

A small Urdu and English assistant built from Qwen2.5-0.5B for the CS-417 (Large Language Models) semester project at NUST.

Haseeb Ullah Butt (CMS 481182) and Ahmad Hassan Tanveer (CMS 457627)

We follow the two stages in the brief:

1. **Continual pre-training (CPT).** The base model reads about 10 million tokens: 75% Urdu text from our Assignment 1 corpus and 25% English Wikipedia as a replay buffer against forgetting.
2. **Supervised fine-tuning (SFT).** The CPT model learns to follow instructions in ChatML from 36,719 bilingual instruction turns.

We compare four models: the untouched base, the official Qwen2.5-0.5B-Instruct, our two-stage model (CPT then SFT) and a direct SFT of the base model with the same instructions.

## What is where

| Folder | What it does |
| --- | --- |
| `data/prep_cpt.py` | Cleans the Urdu corpus (HTML, links, control characters, Unicode NFC), removes duplicates and held-out documents, filters noisy text, adds the English replay buffer and packs 1,025-token blocks |
| `data/gen_sft.py`, `data/build_sft.py` | Write bilingual instruction rows with teacher models, then remove exact and near duplicates and anything close to a test prompt |
| `data/stats/` | Counts for both datasets |
| `pipeline/train.py` | Full-weight CPT and SFT on one T4 (fp16 autocast, fp32 master weights, gradient checkpointing) |
| `pipeline/run.py`, `pipeline/browser.py` | Run the whole pipeline: CPT, two-stage SFT, direct SFT, then the comparison |
| `pipeline/answer.py` | Perplexity on held-out Urdu and English text, and replies to the 60 test prompts |
| `pipeline/paper.py` | Builds a blind review sheet for the LLM judge, with a separate answer key |
| `ablation/urdu_share.py` | Question 1: the same CPT budget with 100%, 75%, 50% and 25% Urdu |
| `eval/` | Judge instructions and scores |
| `notebooks/` | The same pipeline as Kaggle and Colab notebooks |
| `demo/` | Chat demo: Wikipedia lookup for facts, exact arithmetic, fixed answers about Lafz, and the model for everything else |
| `v2/` | Lafz v2: open data, Qwen3.5-0.8B, training and evaluation (see below) |
| `data/wikifacts.py` | Verified Urdu and English fact questions from Wikidata, used in v2 |
| `space/` | Page and requirements for a Hugging Face Space |
| `results/` | Training logs, perplexity, judge scores and the ablation |
| `report/` | Technical report |

## Run it

Use one T4 GPU. The pinned versions are `transformers==4.49.0` and `tokenizers==0.21.4`.

- **Kaggle:** attach the private dataset with `CS417-Inputs.zip` (reading blocks, instruction files, test prompts), import `notebooks/Lafz-Kaggle.ipynb` and run all.
- **Colab:** open `notebooks/Lafz-Colab.ipynb`, choose a T4 and run all. Each finished stage is saved to Drive, so a stopped session can continue.
- **Ablation:** run `ablation/urdu_share.py` on a GPU machine with the same inputs.
- **Demo:** `pip install -r demo/requirements.txt && python demo/app.py`.

The full pipeline takes about five hours on a T4. The seed is 417, and both Qwen models are pinned to exact revisions.

## Results

- **Live demo:** https://lafz.130-210-33-163.sslip.io
- **Weights:** https://www.kaggle.com/models/justletmehaveaname/lafz-qwen2-5-0-5b (variations `two-stage`, `direct` and `cpt`)
- **Report:** [`report/report.pdf`](report/report.pdf)
- **All results in one sheet:** https://docs.google.com/spreadsheets/d/1qagSnall2eJjlugQXoZPsA36MEnRl4mujmEKhIBg0Io (perplexity, judge scores, Urdu share, weight merging, facts, seeds, and every test answer with its grades)

| Model | Urdu test PPL | English test PPL | Judge score (Claude / GPT, out of 120) |
|---|---:|---:|---:|
| Qwen2.5-0.5B (base) | 28.52 | 27.62 | 10 / 14 |
| Qwen2.5-0.5B-Instruct | 35.19 | 30.70 | 25 / 26 |
| SFT only (direct) | 22.59 | 37.50 | 65 / 64 |
| **Lafz (CPT then SFT)** | **17.57** | 34.76 | 65 / 64 |

- **Question 1 (Urdu share):** more Urdu always gives better Urdu. English only suffers when the English replay buffer is removed completely. Our 75/25 mix keeps 96% of the Urdu gain without hurting English.
- **Question 2 (CPT then SFT, or SFT only):** CPT then SFT is clearly better on perplexity in both languages. Judged answer quality is a tie on our 60 prompts.
- **Extra (weight merging):** blending Lafz with the CPT-only model lowers perplexity in both languages, but the judges score the blends lower (45 to 54 against 65 to 68). Lafz stays the demo model. Code: [`experiments/lafz-weight-merging.py`](experiments/lafz-weight-merging.py), results in `results/merge/`.

Details, charts and failure cases are in the report.

## Lafz v2

Lafz v2 retrains the assistant from [Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base) on open data only:

- 40M tokens of Urdu and English reading
- 61,001 instruction rows, including 13,400 Wikidata facts checked against their Wikipedia passage

It trained in about 8 hours on one RTX 5060 Ti. Everything is in [`v2/`](v2/README.md).

- **Weights:** https://huggingface.co/ahmedkhubaib7/lafz-v2
- **Results:** `results/v2/`

| Test | Lafz v1 | **Lafz v2** |
|---|---:|---:|
| Urdu bits per character, held-out documents (lower is better) | 2.03 | **1.36** |
| UrduMMLU, 2,000 questions (chance 25%) | 23.7% | **35.6%** |
| Belebele, Urdu script, 900 questions | 22.2% | **49.9%** |
| Belebele, Roman Urdu, 900 questions | 28.4% | 30.0% |
| Facts about subjects never trained on, 847 questions, no lookup | 12.4% | **25.4%** |

To chat with v2 on your own machine:

```
pip install torch "transformers==5.15.1" "gradio==5.50.0" fastapi uvicorn regex python-dateutil
LAFZ_MODELS='[["Lafz v2","ahmedkhubaib7/lafz-v2","Qwen3.5-0.8B after Urdu reading and instruction tuning"]]' LAFZ_BASE="Qwen3.5-0.8B" python demo/app.py
```

Then open http://127.0.0.1:7860.
