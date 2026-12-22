"""Generate exam replies and held-out perplexity for several checkpoints with identical settings.

python answer.py NAME=PATH [NAME=PATH ...]
Writes ./replies/NAME.json and ./replies/ppl.json.
"""

import json
import math
import os
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MAX_NEW = int(os.environ.get("MAX_NEW", "160"))
OUT = "./replies"
os.makedirs(OUT, exist_ok=True)


def prompt(q):
    return f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"


@torch.no_grad()
def ppl(model, blocks):
    tot = n = 0
    for s in range(0, len(blocks), 16):
        x = torch.tensor(blocks[s : s + 16], dtype=torch.long, device="cuda")
        logits = model(x).logits[:, :-1].float()
        tot += torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="sum").item()
        n += x[:, 1:].numel()
    return math.exp(tot / n)


def main():
    exam = json.load(open("./exam.json"))
    ev = np.load("./original.npz")
    path = os.path.join(OUT, "ppl.json")
    scores = json.load(open(path)) if os.path.exists(path) else {}
    for spec in sys.argv[1:]:
        name, src = spec.split("=", 1)
        tok = AutoTokenizer.from_pretrained(src)
        tok.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(src, torch_dtype=torch.float16).cuda().eval()
        scores[name] = {k: ppl(model, ev[k + "_test"].tolist()) for k in ("ur", "en")}
        replies = []
        for s in range(0, len(exam), 12):
            qs = [prompt(x["q"]) for x in exam[s : s + 12]]
            enc = tok(qs, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, repetition_penalty=1.1,
                                 eos_token_id=[151645, 151643], pad_token_id=151643)
            for x, o in zip(exam[s : s + 12], out[:, enc["input_ids"].shape[1] :]):
                ids = o.tolist()
                end = next((i for i, t in enumerate(ids) if t in (151645, 151643)), len(ids))
                replies.append(dict(id=x["id"], reply=tok.decode(ids[:end]).strip(), tokens=end, finished=end < len(ids)))
        json.dump(replies, open(os.path.join(OUT, name + ".json"), "w"), ensure_ascii=False, indent=1)
        json.dump(scores, open(path, "w"), indent=1)
        print(name, scores[name], sum(r["finished"] for r in replies), "finished", flush=True)
        for r in replies[:3] + replies[30:33]:
            print("  ", r["id"], r["reply"][:120].replace("\n", " "), flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
