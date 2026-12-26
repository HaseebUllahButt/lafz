# Lafz v2

Lafz v2 rebuilds the assistant on a newer base and only open data, so anyone can reproduce it on one 16 GB GPU.

**Status: in progress.** The data, training and evaluation scripts are written; the training runs have not been done yet, so the row counts below are the planned mix.

What changes from v1, and why:

| | v1 | v2 | Why |
|---|---|---|---|
| Base | Qwen2.5-0.5B | Qwen3.5-0.8B-Base | Its tokenizer needs 1.98 tokens per Urdu word against 3.04 (measured on 100 Urdu Wikipedia articles), so the model sees about 50% more Urdu per token and answers faster |
| Urdu reading (CPT) | 7.5 M tokens from our Assignment 1 corpus | about 30 M tokens: Urdu Wikipedia, FineWeb-2 Urdu, Urdu poetry and prose | four times more Urdu, three genres |
| Instructions (SFT) | 36.7k rows, half teacher-written | about 55k rows from open datasets plus our own verified rows | see below |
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
| Traversaal Urdu Instruct, balanced over its 7 categories | 25,000 | general Urdu tasks |
| UQA (Urdu SQuAD 2.0) in our reading format, answerable and unanswerable | 10,000 | reading a passage, copying names and numbers, saying "not in the text" |
| Wikidata facts: closed-book, with passage, and with an unrelated passage | built by `data/wikifacts.py` | facts about countries, Pakistani people and places, mountains, rivers, universities |
| Two-turn chats built from those facts ("And when were they born?") | | following up on the previous turn |
| XL-Sum Urdu news summaries | 4,000 | summarisation |
| Real verses from Urdu Wikisource, with the poet's name | 1,500 | quoting poetry instead of inventing nonsense |
| Aya dataset, all human-written Urdu rows | 654 | natural Urdu |
| SmolTalk (English) | 8,000 | keeping English |
| Identity rows | about 250 | "Who are you?" |

10% of Wikidata subjects are held out. No fact about them is trained on, and they make the factual-accuracy test.

Licences are in [SOURCES.md](SOURCES.md).
