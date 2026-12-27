<p align="center"><img src="demo/logo.svg" width="64" alt=""></p>

<h1 align="center">Lafz · لفظ</h1>

<p align="center">
A small Urdu and English assistant, built twice: on Qwen2.5-0.5B for the CS-417 brief (v1), and on Qwen3.5-0.8B with open data and a Wikipedia lookup (v2).
</p>

<p align="center">
<a href="https://huggingface.co/spaces/Haseeb9009/lafz"><b>Chat online</b></a> ·
<a href="https://huggingface.co/ahmedkhubaib7/lafz-v1">Weights v1</a> ·
<a href="https://huggingface.co/ahmedkhubaib7/lafz-v2">Weights v2</a> ·
<a href="report/lafz.pdf">Report (PDF)</a> ·
<a href="results/lafz-results.xlsx">All results (xlsx)</a>
</p>

<p align="center"><a href="https://huggingface.co/spaces/Haseeb9009/lafz"><img src="docs/demo.jpg" width="820" alt="The Lafz chat page, with a model menu set to Lafz v2"></a></p>

**Authors:** Haseeb Ullah Butt (481182), Ahmad Hassan Tanveer (457627), Khubaib Ahmed (467487), Hamid Sarfaraz (453812). CS-417, NUST SEECS.

## The two models

| | **Lafz v1**, the course submission | **Lafz v2**, beyond the brief |
|---|---|---|
| Base model | Qwen2.5-0.5B (494M) | Qwen3.5-0.8B-Base (752M language, plus a frozen vision tower) |
| Urdu reading (CPT) | 10.0M tokens: 75% Urdu from our Assignment 1 corpus, 25% English Wikipedia | 40.2M tokens: Urdu Wikipedia, FineWeb-2 and Wikisource, 25% English Wikipedia |
| Instruction tuning (SFT) | 36,719 ChatML rows, about half written by a teacher model | 61,001 ChatML rows from open data, including 13,446 Wikidata facts checked against Wikipedia |
| Hardware and time | one T4, 2.3 h | one RTX 5060 Ti (16 GB), 8.1 h |
| Weights | [ahmedkhubaib7/lafz-v1](https://huggingface.co/ahmedkhubaib7/lafz-v1) (`main`, and `direct` for SFT only) | [ahmedkhubaib7/lafz-v2](https://huggingface.co/ahmedkhubaib7/lafz-v2) (`main`, `reading`, `fp32`) |
| Code | `data/`, `pipeline/`, `notebooks/`, `ablation/`, `experiments/` | `v2/`, `data/wikifacts.py` |

Both models run in the same demo, which can look factual questions up in Wikipedia before answering. The menu next to the message box switches between them.

## Lafz v1 results

v1 follows the brief: the specified base model, our own corpus with a 25% English replay buffer, ChatML SFT, perplexity and an LLM judge against both Qwen baselines, and the two research questions.

| Model | Urdu test PPL | English test PPL | Judge score, out of 120 (Claude / GPT) |
|---|---:|---:|---:|
| Qwen2.5-0.5B (base) | 28.52 | **27.62** | 10 / 14 |
| Qwen2.5-0.5B-Instruct | 35.19 | 30.70 | 25 / 26 |
| SFT only (direct) | 22.59 | 37.50 | **65 / 64** |
| **Lafz v1 (CPT then SFT)** | **17.57** | 34.76 | **65 / 64** |

The judges graded a blind sheet of replies to 60 unseen prompts: question answering, summarisation and translation, ten of each per language. Each reply got 0, 1 or 2 marks.

![v1 training: CPT loss, validation perplexity in Urdu and English, and SFT dev loss with and without CPT](report/figures/v1_training.png)

- **Question 1, how much Urdu?** More Urdu always gives better Urdu. English suffers only when the English replay is removed completely. The 75/25 mix keeps 96% of the Urdu gain without hurting English, so v2 uses it too.
- **Question 2, CPT then SFT, or SFT only?** CPT first gives much lower perplexity in both languages (Urdu 17.6 against 22.6). Judged answer quality is a tie (sign test p = 0.82).
- **Extra, weight merging:** blending Lafz with the CPT-only model lowers perplexity in both languages, but the judges score the blends lower (45 to 54, against 65 to 68). The code is in [`experiments/lafz-weight-merging.py`](experiments/lafz-weight-merging.py) and the results in `results/merge/`.

<p align="center"><img src="report/figures/ablation.png" width="560" alt="Urdu and English perplexity after CPT with 100, 75, 50 and 25 percent Urdu"></p>

## Lafz v2 results

`v2/evaluate.py` gave every model the same tests. Bits per character replaces perplexity because the models use different tokenizers.

| Test | Lafz v1 | Qwen3.5-0.8B-Base | v2 after CPT | **Lafz v2** |
|---|---:|---:|---:|---:|
| Urdu bits per character, 600 held-out documents (lower is better) | 2.027 | 1.617 | **1.270** | 1.364 |
| English bits per character (lower is better) | 0.945 | 0.849 | **0.836** | 0.906 |
| UrduMMLU, 2,000 questions (chance 25%) | 23.7% | 24.5% | 23.7% | **35.6%** |
| Belebele reading comprehension, Urdu script, 900 questions | 22.2% | 25.1% | 23.6% | **49.9%** |
| Belebele, Roman Urdu, 900 questions | 28.4% | 24.6% | 22.9% | **30.0%** |
| Facts about subjects never trained on, 847 questions, no lookup | 12.4% | 10.9% | 19.8% | **25.4%** |

![Accuracy and bits per character of v1, the Qwen3.5 base, v2 after CPT and v2](report/figures/v1_v2.png)

The multiple-choice gains appear only after SFT: the base and CPT checkpoints never learned to answer a chat prompt with a single letter, so they score near chance.

![v2 training: CPT loss and SFT loss](report/figures/v2_training.png)

### The same questions, answered from memory (no lookup)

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

## The Wikipedia lookup

A 0.8B model cannot hold reliable facts. For factual questions, the demo finds a short Wikipedia passage. It gives the passage to the model in the reading-comprehension format the model was trained on, and shows the source under the answer. If the model replies that the passage does not help, the demo drops the passage and the source, and the model answers from memory.

On the 847 held-out fact questions, which v2 never saw in training (`v2/eval_lookup.py`, through the live demo):

| | Lookup off | **Lookup on** |
|---|---:|---:|
| All questions | 24.8% | **57.0%** |
| English | 35.9% | **73.8%** |
| Urdu | 13.7% | **40.2%** |

The lookup fixed 295 answers and broke 22.

![Accuracy by relation with the lookup off and on](report/figures/lookup.png)

## What changed from v1 to v2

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
| **Reading a passage** | some reading-comprehension rows | 9,896 UQA rows plus 6,162 fact rows with a passage, including ones where the passage lacks the answer and the model must say so | answering from a passage is what the lookup relies on |
| **Identity** | none | 242 rows | v1 called itself a computer scientist |
| **Held-out test** | 60 prompts graded by LLM judges | 10% of Wikidata subjects never trained on (847 questions), 626 held-out documents, UrduMMLU, Belebele and 20 fixed prompts | numbers that can be checked and repeated |
| **Hardware** | one T4, fp16 autocast | one RTX 5060 Ti (16 GB), bf16 autocast, 8-bit AdamW, chunked loss, linear-attention kernels | fits a 248k vocabulary and 2,048-token blocks in 16 GB |
| **Software** | transformers 4.49.0 | transformers 5.15.1, torch 2.11, triton-windows 3.7.1, flash-linear-attention 0.6.2 | Qwen3.5 needs transformers 5 |

## The demo

`demo/` serves both models from one page:

- **Model menu:** v1 and v2 sit side by side, so the same question can be put to both.
- **Wikipedia lookup:** described [above](#the-wikipedia-lookup). The **Look up facts** switch in the model menu turns it off.
- **Copying numbers exactly:** answers built from a passage turn the repetition penalty off. That penalty also covers the prompt, and it made v1 copy 1877 as 1879.
- **Fixed answers:** questions about Lafz itself get a fixed answer that names the right base model, and plain arithmetic is calculated, not generated.
- **Stopping:** Stop or a closed tab ends generation on the server, and a reply ends when the model starts repeating a sentence.
- **Configuration:**
  - `LAFZ_MODELS` lists the models to offer as `[[name, repo, description, base], ...]`.
  - `THREADS` sets the CPU thread count.
  - An optional llama.cpp backend can be used on CPU servers.
  - `LAFZ_CORS` lists the pages on other sites that may call the server; the page finds the server through its `lafz-api` meta tag.
- **Tests:** offline tests in `demo/test_ground.py`.

### Chat on your own machine

```
pip install torch "transformers==5.15.1" "gradio==5.50.0" fastapi uvicorn regex python-dateutil
LAFZ_MODELS='[["Lafz v2","ahmedkhubaib7/lafz-v2","Qwen3.5-0.8B","Qwen3.5-0.8B"],["Lafz v1","ahmedkhubaib7/lafz-v1","Qwen2.5-0.5B","Qwen2.5-0.5B"]]' python demo/app.py
```

Open http://127.0.0.1:7860.
- **Where it runs:** on a GPU if there is one; otherwise on the CPU in float32, at a few words a second. Leave one model out of `LAFZ_MODELS` to save memory.
- **Offline use:** after the first run, `HF_HUB_OFFLINE=1` keeps it offline. Untick **Look up facts** so it does not contact Wikipedia either.
- **On Windows PowerShell,** set the variable first: `$env:LAFZ_MODELS='...'`.

### The online demo

https://huggingface.co/spaces/Haseeb9009/lafz runs the page, the Wikipedia lookup and three models (v2, v1 and the official Qwen2.5-0.5B-Instruct, for comparison) in one free Hugging Face Space. Its server is `space/app.py`.

- **Two views:** the chat page at `/`, and a standard Gradio chat at `/gradio`.
- **GPU:** ZeroGPU lends the Space a GPU only while a reply is written. The lookup, sums and fixed answers use no GPU time.
- **Daily limit:** each visitor has a daily share of GPU replies, and it is larger when signed in to Hugging Face. After that, the Space answers on its CPU, which is slower.
- **When nobody is chatting,** the Space goes to sleep. The next visit starts it again.
- **Hosting:** a free account can host two ZeroGPU Spaces if its email is verified and it is more than 30 days old.

To put it online, from the repository folder:

```
python deploy/build_space.py
hf upload <user>/<space> ../lafz-data/release/space . --repo-type space
```

Then choose **ZeroGPU** under Settings > Hardware of the Space. To show the page on another web host, build it with `--space https://NAME.hf.space`; the models still run in the Space.

## Rebuild

### v1

Use one T4 GPU, with `transformers==4.49.0` and `tokenizers==0.21.4`.

- **Kaggle:** attach the private dataset with `CS417-Inputs.zip` (reading blocks, instruction files, test prompts), import `notebooks/Lafz-Kaggle.ipynb` and run all.
- **Colab:** open `notebooks/Lafz-Colab.ipynb`, choose a T4 and run all. Each finished stage is saved to Drive, so a stopped session can continue.
- **Ablation:** run `ablation/urdu_share.py` on a GPU machine with the same inputs.

The full v1 pipeline, with the baselines and the ablation, takes about five hours on a T4. The seed is 417, and both Qwen models are pinned to exact revisions.

### v2

The commands, the instruction mix and the data licences are in [`v2/README.md`](v2/README.md) and [`v2/SOURCES.md`](v2/SOURCES.md):

1. `v2/fetch.py` downloads the open data.
2. `data/wikifacts.py` builds the facts.
3. `v2/build_cpt.py` and `v2/build_sft.py` build the training sets.
4. `v2/train.py` runs the two training stages.
5. `v2/evaluate.py` scores the checkpoints, and `v2/eval_lookup.py` scores the lookup through a running demo.

The seed is 417 everywhere.

**The v2 recipe on Qwen2.5-0.5B (v1's base):** set `LAFZ_BASE_MODEL=Qwen/Qwen2.5-0.5B` before `v2/fetch.py`, and run `v2/build_cpt.py --ur-tokens 45e6 --keep-heldout`.
- **Why 45M Urdu tokens:** Qwen2.5's tokenizer needs about 50% more tokens per Urdu word, so this budget gives the model the same amount of Urdu text as v2 read.
- **Why `--keep-heldout`:** it keeps the same 626 held-out documents out of training, so the results stay comparable with v1 and v2.

### Report and results

- `report/lafz.tex` is the report (XeLaTeX, with the Amiri font for Urdu). `report/figures.py` draws its figures from the logs in `results/`.
- `results/make_sheet.py` builds `results/lafz-results.xlsx`, with the v1 sheets, v1 against v2, v2 training, the v2 data mix, the lookup and every lookup answer.
- The original v1 report is kept in `report/report.pdf`.

## Known limits

- Both are small models. From memory they still get facts wrong; with the lookup, v2 answers Jinnah's birth year and the anthem's writer correctly in Urdu.
- In English, v2 names the anthem's composer (Chagla) instead of its lyricist, even though the passage names both.
- Both answer Roman Urdu in English, and Roman Urdu understanding is only a little above chance.
- Original Urdu poetry is weak.
- Each message is answered on its own; earlier turns are not remembered.
- English answers longer than about 250 tokens are cut off.

## Repository

| Path | What it does |
| --- | --- |
| `data/prep_cpt.py` | v1: cleans the Assignment 1 corpus, adds the English replay buffer and packs 1,025-token blocks |
| `data/gen_sft.py`, `data/build_sft.py` | v1: write instruction rows with teacher models, then remove duplicates and anything close to a test prompt |
| `data/stats/` | v1: counts for both datasets |
| `pipeline/` | v1: training on a T4 (`train.py`), the full run (`run.py`, `browser.py`), perplexity and test replies (`answer.py`), the judge sheet (`paper.py`) |
| `ablation/urdu_share.py` | v1, question 1: the same reading budget with 100%, 75%, 50% and 25% Urdu |
| `experiments/` | v1: weight merging |
| `eval/` | v1: judge instructions |
| `notebooks/` | v1: the pipeline as Kaggle and Colab notebooks |
| `v2/fetch.py` | v2: downloads the open data and the base model |
| `v2/build_cpt.py` | v2: cleans, filters and deduplicates the reading data, holds out documents, and packs 2,049-token blocks |
| `v2/build_sft.py` | v2: builds the instruction mix and the held-out fact test |
| `v2/train.py` | v2: both training stages, with resumable checkpoints |
| `v2/evaluate.py`, `v2/eval_lookup.py` | v2: bits per character, UrduMMLU, Belebele, held-out facts, fixed prompts, and the lookup |
| `data/wikifacts.py` | v2: verified Urdu and English fact questions from Wikidata |
| `demo/` | The chat demo for both models (`app.py`, `ground.py`, `index.html`) and its tests |
| `deploy/` | `build_space.py` collects the files of the online demo's Space; `modal_app.py` runs the demo on a Modal GPU instead |
| `space/` | The online demo: its server (`app.py`), settings and requirements |
| `results/` | v1: training logs, perplexity, judge scores, the ablation and merging; `results/v2/`: v2 evaluations and training curves; `lafz-results.xlsx`: everything in one workbook |
| `report/` | The report (`lafz.tex`, `lafz.pdf`), its figures, and the original v1 report |
| `docs/` | Images for this README |
