# Lafz v2


Lafz v2 is [Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base) after two stages of training:

1. **Urdu reading (continual pre-training):** 40 million tokens of Urdu and English text.
2. **Instruction tuning:** 61,001 examples, including 13,446 facts from Wikidata, each checked against its Wikipedia passage.

All the training data is open, and the whole build runs on one 16 GB GPU in about 8 hours. The demo looks up factual questions on Wikipedia, shows the source, and calculates arithmetic exactly instead of asking the model.

- **Chat with it online:** https://huggingface.co/spaces/ahmedkhubaib7/lafz
- **Weights:** https://huggingface.co/ahmedkhubaib7/lafz-v2 (branches `reading` and `fp32` hold the checkpoint after the reading stage and the full-precision weights)
- **Code for v2:** [`v2/`](v2/README.md), plus `data/wikifacts.py` and `demo/`
- **Results:** `results/v2/` (v2), and `results/` with the [report](report/report.pdf) (v1)

## v1 and v2 compared

Both models were given the same tests by `v2/evaluate.py`.

| Test | Lafz v1 | **Lafz v2** | Change |
|---|---:|---:|---|
| Urdu bits per character, 600 held-out documents (lower is better) | 2.027 | **1.364** | 33% lower |
| English bits per character (lower is better) | 0.945 | **0.906** | 4% lower |
| UrduMMLU, 2,000 questions (chance is 25%) | 23.7% | **35.6%** | v1 was at chance |
| Belebele reading comprehension, Urdu script, 900 questions | 22.2% | **49.9%** | more than doubled |
| Belebele, Roman Urdu, 900 questions | 28.4% | **30.0%** | still weak |
| Facts about subjects never trained on, 847 questions, no lookup | 12.4% | **25.4%** | doubled |

Bits per character is used instead of perplexity because the two models have different tokenizers, so their perplexities are not comparable.

### The same questions, answered from memory (no Wikipedia lookup)

| Question | Lafz v1 | Lafz v2 |
|---|---|---|
| پاکستان کا دارالحکومت کیا ہے؟ | بلوچستان ✗ | اسلام آباد ✓ |
| لاہور کس صوبے میں ہے؟ | سندھ ✗ | پنجاب ✓ |
| کے ٹو کی بلندی کتنی ہے؟ | 10,995 میٹر ✗ | 8611 میٹر ✓ |
| قائد اعظم کب پیدا ہوئے؟ | 1206 ✗ | 1930 ✗ (1876 with the lookup) |
| پاکستان کا قومی ترانہ کس نے لکھا؟ | محمد علی جناح ✗ | علامہ اقبال ✗ (حفیظ جالندھری with the lookup) |
| آپ کون ہیں؟ | میرا نام اسٹیٹ ہے۔ ✗ | میں لفظ ہوں، اردو اور انگریزی کا ایک چھوٹا معاون… ✓ |
| Who are you? | I'm a computer scientist. ✗ | I am Lafz, a small Urdu and English assistant… ✓ |
| Mujhe batao ke Pakistan ka sab se bara sheher kaun sa hai? | an answer about pence and shillings ✗ | Karachi ✓ |
| متن: "علی نے … دو کلو آم 300 روپے فی کلو …" سوال: کل کتنے روپے؟ | ۳۰۰ روپے ✗ | 2 × 300 = 600 روپے ✓ |
| Translate into Urdu: The weather is nice today. | آج موسم اچھا ہے۔ ✓ | آج موسم بہت خوشگوار ہے۔ ✓ |
| اردو میں ایک مختصر نظم لکھیں | repeats one broken line ✗ | readable, but not much of a poem |

The full replies to all 20 prompts are in `results/v2/eval_v1.json` and `results/v2/eval_lafz-v2.json`.

## What changed from v1

| | Lafz v1 | Lafz v2 | Why |
|---|---|---|---|
| **Base model** | Qwen2.5-0.5B | Qwen3.5-0.8B-Base: 24 layers mixing linear attention (Gated DeltaNet) and full attention, a 248k-token vocabulary | stronger base, and a tokenizer built for more languages |
| **Tokens per Urdu word** | 3.04 | 1.98 | measured on 100 Urdu Wikipedia articles: the model sees about 50% more Urdu per token, and answers faster |
| **Urdu reading data** | 7.5M tokens from our Assignment 1 corpus | 30.2M tokens: Urdu Wikipedia (13.6M), FineWeb-2 Urdu web text (14.1M), Urdu Wikisource literature (2.4M) | four times more Urdu, from three kinds of writing, all open |
| **English replay** | 2.5M tokens of English Wikipedia | 10.0M tokens of English Wikipedia | the same 75/25 mix, which v1's ablation found keeps English without hurting Urdu |
| **Cleaning** | NFC, HTML and link removal, exact duplicates, a quality filter | the same, plus: invisible characters removed, Arabic yeh and kaf mapped to Urdu, lines repeated across 8 or more pages removed (52,329 lines), web copies of Wikipedia removed (2,176 pages), pages that start with the same 1,000 characters removed (466) | less boilerplate, and no article counted twice |
| **Block length** | 1,025 tokens | 2,049 tokens | longer context during reading |
| **Instruction data** | 36,719 rows, about half written by teacher models | 61,001 rows from open datasets plus our own checked facts (details in [`v2/README.md`](v2/README.md)) | no teacher-model text, more Urdu tasks, real facts |
| **Facts** | none in particular | 13,446 Wikidata rows about countries, Pakistani people, cities and provinces, mountains, rivers, universities and books, each answer checked against its Wikipedia passage | v1 got capitals, provinces and heights wrong |
| **Reading a passage** | some reading-comprehension rows | 9,896 UQA rows plus 6,162 fact rows with a passage, including ones where the passage lacks the answer and the model must say so | answering from a passage is what the demo's lookup relies on |
| **Identity** | none | 242 rows | v1 called itself a computer scientist |
| **Held-out test** | 60 prompts graded by LLM judges | 10% of Wikidata subjects never trained on (847 questions), 626 held-out documents, UrduMMLU, Belebele and 20 fixed prompts | numbers that can be checked and repeated |
| **Hardware** | one T4, fp16 autocast | one RTX 5060 Ti (16 GB), bf16 autocast, 8-bit AdamW, chunked loss, linear-attention kernels | fits a 248k vocabulary and 2,048-token blocks in 16 GB |
| **Training time** | about 5 hours | 5.6 h of reading, 2.5 h of instruction tuning | |
| **Software** | transformers 4.49.0 | transformers 5.15.1, torch 2.11, triton-windows 3.7.1, flash-linear-attention 0.6.2 | Qwen3.5 needs transformers 5 |
| **Weights** | Kaggle | Hugging Face, public | |
| **Online demo** | a server of our own | a free static Hugging Face Space for the page, and a GPU on Modal that sleeps when nobody is chatting | no PC or server of ours has to stay on |

### What changed in the demo

The demo code (`demo/`) works with both versions:

- **Fact lookup:** factual questions get a short Wikipedia passage, given to the model in the reading format it was trained on. The source is shown under the answer. If the model says the passage does not help, it answers from memory and no source is shown. A switch in the model menu turns the lookup off.
- **Copying numbers exactly:** answers built from a passage turn the repetition penalty off. That penalty also covers the prompt, and it made v1 copy 1877 as 1879.
- **Fixed answers:** questions about Lafz itself get a fixed, correct answer, and plain arithmetic is calculated, not generated.
- **Stopping:** Stop or a closed tab now ends generation on the server, and a reply ends when the model starts repeating a sentence.
- **Configuration:**
  - `LAFZ_MODELS` chooses which models the page offers.
  - `LAFZ_BASE` names the base model in the answer about Lafz.
  - `THREADS` sets the CPU thread count.
  - An optional llama.cpp backend can be used on CPU servers.
- **A separate server:** the page can call a chat server on another address (the `lafz-api` meta tag), so it can be hosted on its own; `LAFZ_CORS` lists the pages allowed to call the server. While a sleeping server wakes up, the page says so.
- **Tests:** offline tests in `demo/test_ground.py`.

## Chat with v2 on your own machine

```
pip install torch "transformers==5.15.1" "gradio==5.50.0" fastapi uvicorn regex python-dateutil
LAFZ_MODELS='[["Lafz v2","ahmedkhubaib7/lafz-v2","Qwen3.5-0.8B after Urdu reading and instruction tuning"]]' LAFZ_BASE="Qwen3.5-0.8B" python demo/app.py
```

Open http://127.0.0.1:7860.
- **Where it runs:** on a GPU if there is one; otherwise on the CPU in float32, at a few words a second.
- **Offline use:** after the first run, `HF_HUB_OFFLINE=1` keeps it offline. Untick **Look up facts** so it does not contact Wikipedia either.
- **On Windows PowerShell,** set the variables first: `$env:LAFZ_MODELS='...'; $env:LAFZ_BASE="Qwen3.5-0.8B"`.

## The online demo

https://huggingface.co/spaces/ahmedkhubaib7/lafz runs on two free services:

| Part | Where | Cost |
|---|---|---|
| The page (`demo/index.html`, built by `deploy/build_space.py`) | a static Hugging Face Space | free |
| The model and the Wikipedia lookup (`demo/app.py`, served by `deploy/modal_app.py`) | Modal, on an L4 GPU (or an A10G or T4 when no L4 is free) | Modal's monthly free credits |

- **When nobody is chatting,** the GPU shuts down after 5 minutes. The first message after that wakes it in about 15 to 20 seconds; replies then take 1 to 3 seconds.
- **At most one GPU** runs at a time, so it cannot use more than one GPU's worth of credits.
- **The weights** are copied from the Hugging Face repo into the server's image when it is built, so the server does not download them on every start.

To put it online, from the repository folder:

```
pip install modal
modal token new                      # once, to log in
modal deploy deploy/modal_app.py     # prints the server's URL
python deploy/build_space.py --api <that URL>
hf upload <user>/<space> ../lafz-data/release/space-static . --repo-type space
```

To take it offline: `modal app stop lafz-v2`. The page then says that Lafz could not answer.

Hugging Face's own GPU Spaces (ZeroGPU) and Gradio Spaces now need a PRO account, which is why the model runs on Modal.

## Rebuild v2

The commands, with the instruction mix and data licences, are in [`v2/README.md`](v2/README.md) and [`v2/SOURCES.md`](v2/SOURCES.md):

1. `v2/fetch.py` downloads the open data.
2. `data/wikifacts.py` builds the facts.
3. `v2/build_cpt.py` and `v2/build_sft.py` build the training sets.
4. `v2/train.py` runs the two training stages.
5. `v2/evaluate.py` scores the checkpoints.

The seed is 417 everywhere.

**On Qwen2.5-0.5B instead (the same base model as v1):** set `LAFZ_BASE_MODEL=Qwen/Qwen2.5-0.5B` before `v2/fetch.py`, and run `v2/build_cpt.py --ur-tokens 45e6 --keep-heldout`.
- **Why 45M Urdu tokens:** Qwen2.5's tokenizer needs about 50% more tokens per Urdu word, so this budget gives the model the same amount of Urdu text as v2 read.
- **Why `--keep-heldout`:** it keeps the same 626 held-out documents, and leaves them out of training, so the results stay comparable with v1 and v2.
- `v2/train.py` and `v2/evaluate.py` work with either base model.

## Known limits

- It is a 0.8B model. From memory it still gets some facts wrong (Jinnah's birth year, the anthem's writer); with the lookup, the demo answers both correctly in Urdu.
- In English, it names the anthem's composer (Chagla) instead of its lyricist, even though the passage names both.
- Original Urdu poetry is weak, and Roman Urdu is only a little above chance.
- Each message is answered on its own; earlier turns are not remembered.
- English answers longer than about 250 tokens are cut off.

## Repository

| Path | What it does |
| --- | --- |
| `v2/fetch.py` | Downloads the open data for v2 and the base model |
| `v2/build_cpt.py` | Cleans, filters and deduplicates the reading data, holds out documents, and packs 2,049-token blocks |
| `v2/build_sft.py` | Builds the instruction mix and the held-out fact test |
| `v2/train.py` | Both training stages for v2, with resumable checkpoints |
| `v2/evaluate.py` | Bits per character, UrduMMLU, Belebele, held-out facts and fixed prompts |
| `data/wikifacts.py` | Verified Urdu and English fact questions from Wikidata |
| `demo/` | The chat demo (`app.py`, `ground.py`, `index.html`) and its tests |
| `deploy/modal_app.py` | The online demo's server: `demo/app.py` on a Modal GPU that sleeps when idle |
| `deploy/build_space.py` | Builds the static Hugging Face Space that hosts the chat page |
| `space/` | A Gradio Space setup for the whole demo (Gradio Spaces now need a PRO account) |
| `results/v2/` | Evaluation of v1, the base, the base after reading, and v2 |
| `data/prep_cpt.py` | v1: cleans the Assignment 1 corpus, adds the English replay buffer and packs 1,025-token blocks |
| `data/gen_sft.py`, `data/build_sft.py` | v1: write instruction rows with teacher models, then remove duplicates and anything close to a test prompt |
| `data/stats/` | v1: counts for both datasets |
| `pipeline/` | v1: training on a T4 (`train.py`), the full run (`run.py`, `browser.py`), perplexity and test replies (`answer.py`), the judge sheet (`paper.py`) |
| `ablation/urdu_share.py` | v1, question 1: the same reading budget with 100%, 75%, 50% and 25% Urdu |
| `experiments/` | v1: weight merging |
| `eval/` | v1: judge instructions and scores |
| `notebooks/` | v1: the pipeline as Kaggle and Colab notebooks |
| `results/` | v1: training logs, perplexity, judge scores and the ablation |
| `report/` | Technical report (v1) |

## Lafz v1 (the course submission)

Lafz v1 is Qwen2.5-0.5B after:
- **reading** 10 million tokens: 75% Urdu from our Assignment 1 corpus, 25% English Wikipedia;
- **instruction tuning** on 36,719 bilingual rows in ChatML.

It was compared with three other models: the untouched base, the official Qwen2.5-0.5B-Instruct, and a direct instruction tuning of the base with the same rows.

- **Live demo (v1):** https://lafz.130-210-33-163.sslip.io
- **Weights:** https://www.kaggle.com/models/justletmehaveaname/lafz-qwen2-5-0-5b (variations `two-stage`, `direct` and `cpt`)
- **Report:** [`report/report.pdf`](report/report.pdf)
- **All v1 results in one sheet:** https://docs.google.com/spreadsheets/d/1qagSnall2eJjlugQXoZPsA36MEnRl4mujmEKhIBg0Io (perplexity, judge scores, Urdu share, weight merging, facts, seeds, and every test answer with its grades)

| Model | Urdu test PPL | English test PPL | Judge score (Claude / GPT, out of 120) |
|---|---:|---:|---:|
| Qwen2.5-0.5B (base) | 28.52 | 27.62 | 10 / 14 |
| Qwen2.5-0.5B-Instruct | 35.19 | 30.70 | 25 / 26 |
| SFT only (direct) | 22.59 | 37.50 | 65 / 64 |
| **Lafz v1 (CPT then SFT)** | **17.57** | 34.76 | 65 / 64 |

- **Question 1 (Urdu share):** more Urdu always gives better Urdu. English only suffers when the English replay buffer is removed completely. The 75/25 mix keeps 96% of the Urdu gain without hurting English, so v2 uses the same mix.
- **Question 2 (CPT then SFT, or SFT only):** CPT then SFT is clearly better on perplexity in both languages. Judged answer quality is a tie on the 60 prompts.
- **Extra (weight merging):** blending Lafz with the CPT-only model lowers perplexity in both languages, but the judges score the blends lower (45 to 54 against 65 to 68). Code: [`experiments/lafz-weight-merging.py`](experiments/lafz-weight-merging.py), results in `results/merge/`.

### Run v1

Use one T4 GPU, with `transformers==4.49.0` and `tokenizers==0.21.4`.

- **Kaggle:** attach the private dataset with `CS417-Inputs.zip` (reading blocks, instruction files, test prompts), import `notebooks/Lafz-Kaggle.ipynb` and run all.
- **Colab:** open `notebooks/Lafz-Colab.ipynb`, choose a T4 and run all. Each finished stage is saved to Drive, so a stopped session can continue.
- **Ablation:** run `ablation/urdu_share.py` on a GPU machine with the same inputs.

The full v1 pipeline takes about five hours on a T4. The seed is 417, and both Qwen models are pinned to exact revisions.
