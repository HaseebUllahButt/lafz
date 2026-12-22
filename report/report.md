---
title: "Lafz: A Compact Urdu and English Assistant from Qwen2.5-0.5B"
subtitle: "CS-417 Large Language Models, Semester Project"
author: "Haseeb Ullah Butt (481182) and Ahmad Hassan Tanveer (457627), BSCS-13"
---

## 1. Introduction

Small open models are cheap to run, but they are weak in Urdu. Qwen2.5-0.5B can read Urdu script, yet its Urdu answers are often broken or switch to English. In this project we adapt Qwen2.5-0.5B into a bilingual assistant in two stages. First, continual pre-training (CPT) on Urdu text, mixed with English so the model does not forget it. Second, supervised fine-tuning (SFT) on bilingual instructions in the ChatML format.

We call the result Lafz. We compare it with the untouched base model, the official Qwen2.5-0.5B-Instruct and a model that skips CPT. We also answer the two research questions in the brief:

1. Does a larger share of Urdu in CPT improve Urdu at the cost of English?
2. Does CPT followed by SFT beat direct SFT of the base model?

- Code: <https://github.com/HaseebUllahButt/lafz>
- Weights: <https://www.kaggle.com/models/justletmehaveaname/lafz-qwen2-5-0-5b>
- Live demo: <https://lafz.130-210-33-163.sslip.io>

## 2. Data

### 2.1 CPT corpus

The Urdu text is the corpus we collected in Assignment 1. We cleaned it as follows:

- Unicode NFC normalisation and HTML unescaping.
- Removal of HTML tags, links, control characters and zero-width characters.
- Removal of exact duplicates by SHA-256 hash, and of any document that also appears in our validation or test split.
- A quality filter. We drop documents shorter than 400 characters, documents where under 12% of words are common Urdu function words, and documents where Latin letters make up over 10% of the text.

For the English replay buffer we use one shard of the `wikimedia/wikipedia` 20231101.en dump, keeping articles longer than 600 characters. All text is tokenised with the Qwen tokenizer, joined with an end-of-text token and packed into blocks of 1,025 tokens.

| | Documents | Blocks | Tokens | Share |
|---|---:|---:|---:|---:|
| Urdu (Assignment 1) | 4,096 | 7,332 | 7.51 M | 75.0% |
| English (Wikipedia) | 2,343 | 2,442 | 2.50 M | 25.0% |
| Total | | 9,774 | 10.0 M | |

The filter removed 67 Urdu documents. A separate held-out set (48 Urdu and 70 English validation blocks, 128 Urdu and 131 English test blocks, 64 tokens each) is used only for perplexity.

### 2.2 SFT dataset

The instruction set has two parts.

- **18,719 rows written by a larger teacher model** over nine tasks: Urdu and English question answering, Urdu and English summarisation, Urdu reading comprehension, Urdu and English free writing, and translation in both directions. We removed exact and near duplicates (452 repeated questions, 145 repeated translations) and every row close to a test prompt (character 4-gram Jaccard of 0.35 or more, 251 rows).
- **18,000 rows from open datasets:** 16,634 from Traversaal Urdu Instruct and 1,366 sentence pairs from Tatoeba. These make up 5,000 Urdu QA, 8,000 English-to-Urdu and 5,000 Urdu-to-English examples.

This gives 36,719 training turns and 600 validation turns. The average turn is 141 characters long.

## 3. Method

We use full fine-tuning rather than LoRA. A 0.5B model fits on one 16 GB T4 with fp16 autocast, fp32 master weights and gradient checkpointing, and full fine-tuning lets CPT change the embeddings that Urdu needs. Both stages use AdamW (betas 0.9 and 0.95, epsilon 1e-6), gradient clipping at 1.0 and a cosine schedule with warm-up that decays to 10% of the peak rate. The seed is 417, and both Qwen models are pinned to exact revisions.

| Setting | CPT | SFT |
|---|---|---|
| Start point | Qwen2.5-0.5B | CPT model, or the base for direct SFT |
| Learning rate | 4e-5 | 2e-5 |
| Batch | 4 blocks x 8 accumulation = 32,768 tokens | about 6,144 tokens x 4 accumulation |
| Length | 1,024 tokens | up to 768 tokens |
| Steps / epochs | 305 steps, one pass | 3 epochs |
| Loss | next token, all tokens | answer tokens only (prompt masked) |
| Checkpoint kept | best product of Urdu and English validation perplexity | lowest validation loss |

SFT uses the ChatML template: `<|im_start|>user`, the question, `<|im_end|>`, then `<|im_start|>assistant` and the answer, closed by `<|im_end|>`. The system turn is left out, so the model sees the same short prompt at training and test time.

## 4. Evaluation setup

**Perplexity.** We report perplexity on the held-out Urdu and English test blocks for all four models.

**LLM-as-a-judge.** We wrote 60 test prompts: 10 each for Urdu and English question answering, summarisation and translation. None of them appear in the training data. Each model answers with greedy decoding, a repetition penalty of 1.1 and at most 160 new tokens.

To keep the judging fair, the replies are put on one blind sheet. For each prompt the replies are shuffled and given letters, and identical replies share one letter. The judge never sees model names. It grades each reply 2 (complete and in the right language), 1 (partly useful) or 0 (wrong, wrong language, an echo of the prompt or nonsense), using a written rubric and a reference answer. We used two judges from different model families, Claude (Anthropic) and GPT (OpenAI). Each graded the sheet on its own, with no access to the answer key or the internet. A model's score is 2 x (full marks) + (partial marks), out of 120 for all 60 prompts.

## 5. Results

### 5.1 Training

CPT ran for 305 steps over 10.0 M tokens. The training loss fell from 2.68 to about 2.0. Urdu validation perplexity fell from 30.5 to 20.5, while English stayed flat (25.2 to 24.5), so the replay buffer did its job. The last checkpoint was also the best one.

![CPT training loss and validation perplexity](../results/figures/cpt.png)

Each SFT run took 372 steps over 3 epochs. The CPT start point helps from the first step. Its validation loss begins at 2.37 against 2.82 for the base model, and it ends lower (best 1.036 at epoch 2, against 1.112 at epoch 3 for direct SFT). The CPT run starts to overfit slightly after epoch 2, so we keep its epoch-2 checkpoint.

![SFT training loss and validation loss for both runs](../results/figures/sft.png)

On one T4 the whole pipeline (CPT, two SFT runs and evaluation of four models) took about 2 hours 20 minutes.

### 5.2 Perplexity

| Model | Urdu test PPL | English test PPL |
|---|---:|---:|
| Qwen2.5-0.5B (base) | 28.52 | **27.62** |
| Qwen2.5-0.5B-Instruct | 35.19 | 30.70 |
| SFT only (direct) | 22.59 | 37.50 |
| **Lafz (CPT then SFT)** | **17.57** | 34.76 |

CPT followed by SFT cuts Urdu perplexity by 38% against the base model and by 22% against direct SFT. Both SFT models score worse than the base on plain English text, and so does the official instruct model. Raw-text perplexity is measured without the chat template, so it partly measures how far a model has moved from plain text towards short chat answers. Even so, the Lafz model loses less English than direct SFT does (34.8 against 37.5).

### 5.3 LLM-as-a-judge

Scores out of 120 for all prompts and out of 60 for each language (Claude / GPT):

| Model | All | Urdu | English |
|---|---:|---:|---:|
| Qwen2.5-0.5B (base) | 10 / 14 | 1 / 2 | 9 / 12 |
| Qwen2.5-0.5B-Instruct | 25 / 26 | 4 / 5 | 21 / 21 |
| SFT only (direct) | **65 / 64** | **23 / 24** | 42 / 40 |
| **Lafz (CPT then SFT)** | **65 / 64** | 21 / 21 | **44 / 43** |

Scores out of 20 for each task (Claude / GPT):

| Model | Urdu QA | Urdu translation | Urdu summary | English QA | English translation | English summary |
|---|---:|---:|---:|---:|---:|---:|
| Base | 1 / 2 | 0 / 0 | 0 / 0 | 5 / 5 | 0 / 0 | 4 / 7 |
| Instruct | 4 / 5 | 0 / 0 | 0 / 0 | 10 / 12 | 0 / 0 | 11 / 9 |
| Direct SFT | 5 / 6 | 7 / 8 | 11 / 10 | 14 / 14 | 11 / 11 | 17 / 15 |
| Lafz | 6 / 6 | 5 / 5 | 10 / 10 | 14 / 14 | 14 / 14 | 16 / 15 |

The two judges agree closely. They gave the same grade to 201 of the 223 graded replies (90%), and they never differed by more than one point. Both fine-tuned models score about 2.5 times higher than the official instruct model, and over four times higher than the base. The official instruct model usually answers Urdu prompts in Persian or in broken mixed text, and it never produced a usable Urdu translation or summary. Both of our models answer in the language of the prompt.

## 6. Research question 1: the Urdu share

**Setup.** We trained four more CPT models from the same base, with the same code, learning rate and seed. Each one reads the same budget of 2,400 blocks (2.46 M tokens, 75 steps). Only the Urdu share changes: 100%, 75%, 50% and 25%. We measure perplexity on the held-out Urdu and English test blocks.

| Urdu share | Urdu test PPL | English test PPL |
|---:|---:|---:|
| Base model (no CPT) | 28.52 | 27.61 |
| 100% | **21.27** | 29.75 |
| 75% | 21.59 | 26.67 |
| 50% | 22.18 | **26.43** |
| 25% | 23.23 | 26.53 |

![Urdu and English test perplexity against the Urdu share of the CPT mix](../results/figures/ablation.png)

**Answer.** Yes, with an important detail. Urdu perplexity falls steadily as the Urdu share rises, from 23.23 at 25% to 21.27 at 100%. With no English at all, English perplexity rises above the base model (29.75 against 27.61), which is clear forgetting. As soon as some English is mixed in, English does not get worse. It even improves a little, because Wikipedia is clean text. Between 25% and 75% Urdu, English barely moves (26.4 to 26.7).

So the trade-off is not smooth. Almost all of the cost to English comes from removing the replay buffer completely. Our main 75% mix keeps 96% of the Urdu gain of the all-Urdu run (6.9 of 7.3 points) while keeping English better than the base model. This supports the 20 to 30% replay buffer suggested in the brief.

## 7. Research question 2: CPT then SFT, or direct SFT

**Setup.** Both models use the same SFT data, learning rate, epochs and seed. The only difference is the start point: the CPT model or the untouched base.

**Answer.** It depends on what we measure.

- **Language modelling: yes, clearly.** CPT then SFT has much lower Urdu perplexity (17.6 against 22.6), and it also keeps more English (34.8 against 37.5).
- **Judged instruction following: no clear difference.** Both judges give the two models the same total (65 and 64 out of 120). Lafz is a little better in English (44 against 42, and 43 against 40) and a little worse in Urdu (21 against 23 or 24). The two models wrote the same reply for 16 prompts. Of the 20 prompts where the judges' average marks differ, Lafz wins 9 and direct SFT wins 11. That split is what we would expect by chance (a sign test gives p = 0.82).

Our reading of this: 10 M tokens of CPT clearly improve how well the model knows Urdu text, but 60 prompts are too few to show a gain in answer quality. Also, 36,719 SFT turns may already teach most of the Urdu needed for these short tasks. The biggest effect in our study is SFT itself. Both of our SFT models are far ahead of the official instruct model on Urdu, which shows that targeted bilingual instruction data matters more than anything else at this size.

## 8. Extra experiment: weight merging

**Setup.** We blended finished models by averaging their weights, with no extra training. The *soup* mixes Lafz and direct SFT 50/50. The *WiSE* blends mix Lafz with the CPT-only model, 70/30 and 50/50. We used the same 60 prompts and the same two judges, and we graded Lafz again on the new sheet as a control.

| Model | Urdu PPL | English PPL | Claude (of 120) | GPT (of 120) |
|---|---|---|---|---|
| Lafz | 17.6 | 34.8 | **65** | **68** |
| Soup: Lafz + direct SFT, 50/50 | 18.1 | 33.4 | 60 | 64 |
| WiSE: Lafz + CPT, 70/30 | **16.7** | 30.9 | 50 | 54 |
| WiSE: Lafz + CPT, 50/50 | 16.9 | **29.4** | 45 | 52 |

**Result.** Mixing the CPT model back in lowers perplexity in both languages, so it recovers some of the English that SFT lost. But it costs answer quality: the more CPT weight, the lower the judge score. The soup comes close to Lafz but does not beat it. Lower perplexity did not give better answers, so the demo keeps Lafz. The judges agreed exactly on 156 of 183 grades (85%), and always within one point.

## 9. Failure cases

**Hallucinated facts in Urdu.** This is the main weakness. Asked for the capital of Pakistan, Lafz answered Lahore. It said a week has 300 days and that water boils at 1534.8 °C at sea level. The answers are fluent and grammatical, so a reader could trust them. Urdu QA scores are low for every model (6 out of 20 at best), while similar English questions get 14 out of 20 ("Mercury is the closest planet to the Sun"). Facts that the model handles in English are often lost when the question comes in Urdu. A 0.5B model learns the surface of a language faster than it links that language to what it knows.

**Arithmetic.** For a shopping message (two litres of milk at Rs 220 per litre), both SFT models answered Rs 600 instead of Rs 440. The English version of a similar question ("At 7:20") was right.

**Translation drift.** Translations into Urdu keep the structure but change details. "Before dinner" became "after noon", and "for the guests" became "for the family". One reply also mixed a Latin-script word into the Urdu ("نoon"). These are code-switching errors, and they cost Lafz marks in Urdu translation (5 out of 20).

**Summaries that miss the outcome.** Some Urdu summaries are fluent but lose the main result. In one story Hina studied hard and came first, but the Lafz summary only says she "got a result".

**Forgetting.** CPT alone did not hurt English when 25% English was mixed in (section 6). But SFT made plain-text English perplexity worse for every model, including the official one.

**Base and instruct failures.** The base model mostly repeats the prompt. The instruct model switches to Persian for Urdu prompts, as in "این متن نہیں بارگزار شوی". It also often runs out of tokens: only 42 of its 60 replies ended within 160 tokens, against 60 of 60 for both of our models.

## 10. Limitations and conclusion

**Limitations.**

- The test set is small (60 prompts, 10 for each task and language). It shows large gaps clearly, but it cannot separate two models whose totals are within a few points.
- The perplexity test sets are short (128 Urdu and 131 English blocks of 64 tokens).
- The judges are LLMs. Their high agreement (90%) suggests the grading is consistent, but no human checked every grade.
- About half of the SFT data was written by a larger model, so some of its style and errors may carry over.
- Each setting was trained once, with one seed.
- We used full fine-tuning because the model is small. LoRA would be needed for larger models.

**Conclusion.** We adapted Qwen2.5-0.5B into Lafz, a bilingual assistant that answers in the language of the prompt.

- **CPT works for Urdu.** Ten million tokens of continual pre-training cut Urdu perplexity by about a third.
- **English replay works.** With 25% English, CPT did not hurt English at all. Removing the English completely did hurt it.
- **SFT matters most for answer quality.** Both of our fine-tuned models score about 2.5 times higher than the official Qwen2.5-0.5B-Instruct on our bilingual test.
- **CPT then SFT beats direct SFT on perplexity, but not on judged answers.** Both judges gave the two models the same total.

The main weakness left is wrong facts in fluent Urdu. Next steps would be a larger Urdu QA set built from verified facts, more CPT tokens, and a larger test set with human grading.
