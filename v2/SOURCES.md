# Data sources and licences (downloaded 26 December 2026)

| Source | Hugging Face ID | What we use | Licence |
|---|---|---|---|
| Urdu Wikipedia (20231101) | `wikimedia/wikipedia` | CPT; articles of 600+ characters | CC BY-SA 3.0 |
| English Wikipedia (20231101, shard 5) | `wikimedia/wikipedia` | English replay for CPT | CC BY-SA 3.0 |
| FineWeb-2, Urdu | `HuggingFaceFW/fineweb-2` (`urd_Arab`) | CPT web text; first 120k train docs and the test split, Wikipedia copies removed | ODC-By 1.0 |
| Urdu Open Literature (Wikisource) | `qmmughal/urdu-open-literature` | CPT and the poetry SFT rows | CC BY-SA 4.0 |
| Traversaal Urdu Instruct | `large-traversaal/urdu-instruct` | SFT | CC BY-SA 4.0 |
| UQA | `uqa/UQA` | SFT in reading format | CC BY 4.0 |
| Aya Dataset (Urdu rows) | `CohereLabs/aya_dataset` | SFT | Apache 2.0 |
| XL-Sum (Urdu) | `csebuetnlp/xlsum` | SFT summarisation | CC BY-NC-SA 4.0 (non-commercial: fine for a course project) |
| SmolTalk | `HuggingFaceTB/smol-smoltalk` | English SFT | Apache 2.0 |
| Wikidata | query.wikidata.org | facts for SFT and the held-out fact test | CC0 |
| UrduMMLU | `MBZUAI/UrduMMLU` | evaluation only | CC BY 4.0 |
| Belebele (urd_Arab, urd_Latn) | `facebook/belebele` | evaluation only | CC BY-SA 4.0 |
| Base model | `Qwen/Qwen3.5-0.8B-Base` | starting weights | Apache 2.0 |

We share the trained model, not the text. Wikipedia and Wikidata were queried through their public APIs with an identifying user agent and at a low rate.
