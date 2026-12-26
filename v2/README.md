# Lafz v2

Lafz v2 rebuilds the assistant on a newer base and only open data, so anyone can reproduce it on one 16 GB GPU.

**Status: trained and evaluated** (26 December 2026). Weights: https://huggingface.co/ahmedkhubaib7/lafz-v2

## Results

Every checkpoint was given the same tests by `evaluate.py`. The full outputs, with every reply to the fixed prompts, are in `results/v2/`.

| Test | Lafz v1 | Qwen3.5-0.8B-Base | after Urdu reading | **Lafz v2** |
|---|---:|---:|---:|---:|
| Urdu bits per character, 600 held-out documents (lower is better) | 2.027 | 1.617 | 1.270 | 1.364 |
| English bits per character | 0.945 | 0.849 | 0.836 | 0.906 |
| UrduMMLU, 2,000 questions (chance 25%) | 23.7% | 24.5% | 23.7% | **35.6%** |
| Belebele, Urdu script, 900 questions (chance 25%) | 22.2% | 25.1% | 23.6% | **49.9%** |
| Belebele, Roman Urdu, 900 questions | 28.4% | 24.6% | 22.9% | **30.0%** |
| Wikidata facts about subjects never trained on, 847 questions, no lookup | 12.4% | 10.9% | 19.8% | **25.4%** |

- **Urdu reading** (CPT) lowered Urdu bits per character by 21%: 1.617 to 1.270. Instruction tuning gives a little of that back (1.364), as usual, and is what makes the multiple-choice scores rise. The base checkpoints never learned to answer with a letter after a chat prompt, so they score near chance there.
- **Training:**
  - CPT: 613 steps; loss went from 2.65 to about 2.2.
  - SFT: two passes; dev loss 1.32 → 1.03 after the first, 1.04 after the second, so the second pass added little.
- **Still wrong without the Wikipedia lookup:** Jinnah's birth year (it says 1930) and the anthem's writer (it says Iqbal). With the lookup, the demo answers both correctly in Urdu. In English it still names the composer, Chagla, instead of the lyricist.
- **Weakest areas:** original Urdu poetry and Roman Urdu.

## Hosting

`space/` holds a Hugging Face Space page and CPU-only requirements. Gradio and Docker Spaces now need a PRO account, though, so v2 currently runs locally: see "Lafz v2" in the main README. On a CPU the app loads the model in float32; bfloat16 is much slower there. Set `THREADS` to the number of cores the container really has.

What changes from v1, and why:

| | v1 | v2 | Why |
|---|---|---|---|
| Base | Qwen2.5-0.5B | Qwen3.5-0.8B-Base | Its tokenizer needs 1.98 tokens per Urdu word against 3.04 (measured on 100 Urdu Wikipedia articles), so the model sees about 50% more Urdu per token and answers faster |
| Urdu reading (CPT) | 7.5 M tokens from our Assignment 1 corpus | 30 M Urdu tokens (Urdu Wikipedia, FineWeb-2 Urdu, Urdu poetry and prose) plus 10 M English | four times more Urdu, three genres |
| Instructions (SFT) | 36.7k rows, half teacher-written | 61,001 rows from open datasets plus our own verified rows | see below |
| Facts | none | Wikidata facts with their Wikipedia passage, every answer verified | the live demo got capitals, provinces and heights wrong |
| Precision | fp16, fp32 master weights | bf16 autocast, fp32 master weights, 8-bit AdamW, chunked loss | fits a 248k-word vocabulary in 16 GB |
| Evaluation | perplexity, 60 judged prompts | bits per character, UrduMMLU, Belebele (Urdu and Roman Urdu), held-out facts, fixed prompts | bits per character compares models with different tokenizers |

## Rebuild

Use the training environment (Python 3.10, torch 2.11, triton-windows 3.7.1, transformers 5.15, bitsandbytes 0.50.2, flash-linear-attention 0.6.2). The linear-attention kernels make Qwen3.5 six to seven times faster; `train.py` points Triton at the TinyCC compiler that ships with triton-windows.

```
python v2/fetch.py --data C:/Users/pc/lafz-data         # about 2.5 GB of open data and the base model
python data/wikifacts.py --out C:/Users/pc/lafz-data/gen/wikifacts.jsonl
python v2/build_cpt.py                                   # cpt_train.npy, heldout.jsonl, cpt_stats.json
python v2/build_sft.py                                   # sft_train.jsonl, sft_dev.jsonl, eval/facts_test.jsonl
python v2/train.py cpt <base> runs/reading
python v2/train.py sft runs/reading runs/lafz-v2
python v2/evaluate.py v1=<lafz v1 path> base=<base> reading=runs/reading lafz-v2=runs/lafz-v2
```

The seed is 417 everywhere. `train.py` saves a resume point every 100 (CPT) or 200 (SFT) steps.

## Instruction mix

| Source | Rows | For |
|---|---:|---|
| Traversaal Urdu Instruct, balanced over its 7 categories | 24,755 | general Urdu tasks |
| UQA (Urdu SQuAD 2.0) in our reading format, answerable and unanswerable | 9,896 | reading a passage, copying names and numbers, saying "not in the text" |
| Wikidata facts, closed-book (1,586 of them two-turn chats: "And when were they born?") | 7,284 | facts about countries, Pakistani people and places, mountains, rivers, universities, books |
| Wikidata facts with their Wikipedia passage | 4,775 | answering from a passage |
| Wikidata facts with a passage that lacks the answer | 1,387 | saying "not in the text" |
| SmolTalk (English) | 7,631 | keeping English |
| XL-Sum Urdu news summaries | 3,971 | summarisation |
| Aya dataset, human-written Urdu rows | 537 | natural Urdu |
| Real verses from Urdu Wikisource, with the poet's name | 523 | quoting poetry instead of inventing it |
| Identity rows | 242 | "Who are you?" |
| **Total** (after removing 2,979 duplicates; 600 more rows kept for dev loss) | **61,001** | |

10% of Wikidata subjects are held out. No fact about them is trained on, and they make the factual-accuracy test.

Licences are in [SOURCES.md](SOURCES.md).
