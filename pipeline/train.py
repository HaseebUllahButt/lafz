"""Full-weight training of Qwen2.5-0.5B on one T4 (fp16 autocast, fp32 master weights).

python train.py cpt  INIT OUT            continued pretraining on ./cpt_train.npy
python train.py sft  INIT OUT            instruction tuning on ./sft_train.jsonl
Keeps the checkpoint with the lowest held-out loss. Never reads the exam.
"""

import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.backends.cuda.matmul.allow_tf32 = True
EOS = 151643
IM_END = 151645
SEED = int(os.environ.get("SEED", "417"))


def prompt(q):
    return f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"


def chunked_loss(model, ids, labels, mask):
    """Cross entropy over label positions only, computed in chunks to save memory."""
    with torch.autocast("cuda", dtype=torch.float16):
        h = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    h = h[:, :-1][labels[:, 1:] >= 0]
    y = labels[:, 1:][labels[:, 1:] >= 0]
    total = h.new_zeros((), dtype=torch.float32)
    for s in range(0, len(y), 1024):
        hs, ys = h[s : s + 1024], y[s : s + 1024]
        if torch.is_grad_enabled():
            total = total + checkpoint(head_loss, model.lm_head.weight, hs, ys, use_reentrant=False)
        else:
            total = total + head_loss(model.lm_head.weight, hs, ys)
    return total, len(y)


def head_loss(w, hs, ys):
    with torch.autocast("cuda", dtype=torch.float16):
        logits = F.linear(hs, w)
    return F.cross_entropy(logits.float(), ys, reduction="sum")


@torch.no_grad()
def ppl(model, blocks, bs=16):
    model.eval()
    tot = n = 0
    for s in range(0, len(blocks), bs):
        x = torch.tensor(blocks[s : s + bs], dtype=torch.long, device="cuda")
        lab = x.clone()
        lab[:, 0] = -100
        l, k = chunked_loss(model, x, lab, torch.ones_like(x))
        tot += l.item()
        n += k
    model.train()
    return math.exp(tot / n)


def load(init):
    model = AutoModelForCausalLM.from_pretrained(init, torch_dtype=torch.float32, attn_implementation="sdpa").cuda()
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    return model


def optimizer(model, lr):
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    rest = [p for n, p in model.named_parameters() if p.ndim < 2]
    return torch.optim.AdamW(
        [dict(params=decay, weight_decay=0.01), dict(params=rest, weight_decay=0.0)],
        lr=lr, betas=(0.9, 0.95), eps=1e-6, fused=True,
    )


def schedule(step, total, warm, lr):
    if step < warm:
        return lr * (step + 1) / warm
    p = (step - warm) / max(1, total - warm)
    return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


def save(model, tok, out, log):
    model.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    json.dump(log, open(os.path.join(out, "train_log.json"), "w"), indent=1)


def cpt(init, out):
    tok = AutoTokenizer.from_pretrained(init)
    data = np.load("./cpt_train.npy")  # (N, L+1) uint32, Urdu and English blocks mixed
    ev = np.load("./original.npz")
    held = {k: ev[k + "_val"].tolist() for k in ("ur", "en")}
    model = load(init)
    lr = float(os.environ.get("LR", "4e-5"))
    micro = int(os.environ.get("MICRO", "4"))
    accum = int(os.environ.get("ACCUM", "8"))
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(data))
    steps = len(order) // (micro * accum)
    opt = optimizer(model, lr)
    scaler = torch.amp.GradScaler()
    log = dict(kind="cpt", init=init, lr=lr, blocks=int(len(data)), block_len=int(data.shape[1] - 1),
               tokens=int(len(data) * (data.shape[1] - 1)), steps=steps, eval=[], train=[])
    base = {k: ppl(model, v) for k, v in held.items()}
    log["eval"].append(dict(step=0, **base))
    print("step 0", base, flush=True)
    best = base["ur"] * base["en"]
    every = max(1, steps // 8)
    t0 = time.time()
    i = 0
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = schedule(step, steps, max(10, steps // 50), lr)
        run = 0.0
        for _ in range(accum):
            x = torch.tensor(data[order[i : i + micro]].astype(np.int64), device="cuda")
            i += micro
            lab = x.clone()
            lab[:, 0] = -100
            l, k = chunked_loss(model, x, lab, torch.ones_like(x))
            scaler.scale(l / k / accum).backward()
            run += l.item() / k / accum
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        log["train"].append(round(run, 4))
        if step % 20 == 0:
            tps = i * (data.shape[1] - 1) / (time.time() - t0)
            print(f"step {step}/{steps} loss {run:.3f} tok/s {tps:.0f}", flush=True)
        if (step + 1) % every == 0 or step == steps - 1:
            r = {k: ppl(model, v) for k, v in held.items()}
            log["eval"].append(dict(step=step + 1, **r))
            print("eval", step + 1, r, flush=True)
            if r["ur"] * r["en"] < best:
                best = r["ur"] * r["en"]
                log["best"] = dict(step=step + 1, **r)
                save(model, tok, out, log)
    json.dump(log, open(os.path.join(out, "train_log.json"), "w"), indent=1)


def encode(tok, rows):
    out = []
    for r in rows:
        q = tok.encode(prompt(r["q"]), add_special_tokens=False)
        a = tok.encode(r["a"], add_special_tokens=False) + [IM_END]
        ids = (q + a)[:768]
        lab = ([-100] * len(q) + a)[:768]
        out.append((ids, lab))
    return out


def batches(items, max_tokens, rng):
    idx = sorted(range(len(items)), key=lambda j: len(items[j][0]) + rng.random())
    groups, cur, longest = [], [], 0
    for j in idx:
        longest2 = max(longest, len(items[j][0]))
        if cur and longest2 * (len(cur) + 1) > max_tokens:
            groups.append(cur)
            cur, longest2 = [], len(items[j][0])
        cur.append(j)
        longest = longest2
    if cur:
        groups.append(cur)
    rng.shuffle(groups)
    return groups


def collate(items, group):
    L = max(len(items[j][0]) for j in group)
    ids = torch.full((len(group), L), EOS, dtype=torch.long)
    lab = torch.full((len(group), L), -100, dtype=torch.long)
    mask = torch.zeros((len(group), L), dtype=torch.long)
    for r, j in enumerate(group):
        a, b = items[j]
        ids[r, : len(a)] = torch.tensor(a)
        lab[r, : len(b)] = torch.tensor(b)
        mask[r, : len(a)] = 1
    return ids.cuda(), lab.cuda(), mask.cuda()


@torch.no_grad()
def sft_eval(model, items):
    model.eval()
    tot = n = 0
    for g in batches(items, 8192, random.Random(0)):
        ids, lab, mask = collate(items, g)
        l, k = chunked_loss(model, ids, lab, mask)
        tot += l.item()
        n += k
    model.train()
    return tot / n


def sft(init, out):
    tok = AutoTokenizer.from_pretrained(init)
    rows = [json.loads(x) for x in open("./sft_train.jsonl")]
    dev = [json.loads(x) for x in open("./sft_dev.jsonl")]
    items, dev_items = encode(tok, rows), encode(tok, dev)
    model = load(init)
    lr = float(os.environ.get("LR", "2e-5"))
    epochs = int(os.environ.get("EPOCHS", "3"))
    max_tokens = int(os.environ.get("MAXTOK", "6144"))
    accum = int(os.environ.get("ACCUM", "4"))
    rng = random.Random(SEED)
    per_epoch = [batches(items, max_tokens, rng) for _ in range(epochs)]
    steps = sum(math.ceil(len(b) / accum) for b in per_epoch)
    opt = optimizer(model, lr)
    scaler = torch.amp.GradScaler()
    log = dict(kind="sft", init=init, lr=lr, epochs=epochs, examples=len(rows), dev=len(dev), steps=steps,
               eval=[], train=[])
    d0 = sft_eval(model, dev_items)
    log["eval"].append(dict(step=0, epoch=0, dev_loss=d0))
    print("dev 0", d0, flush=True)
    best = 1e9
    step = 0
    t0 = time.time()
    for ep, groups in enumerate(per_epoch):
        half = len(groups) // 2
        for gi, g in enumerate(groups):
            ids, lab, mask = collate(items, g)
            l, k = chunked_loss(model, ids, lab, mask)
            scaler.scale(l / k / min(accum, len(groups) - gi // accum * accum)).backward()
            if (gi + 1) % accum and gi + 1 < len(groups):
                continue
            for pg in opt.param_groups:
                pg["lr"] = schedule(step, steps, max(10, steps // 30), lr)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            log["train"].append(round(l.item() / k, 4))
            if step % 25 == 0:
                print(f"ep {ep} step {step}/{steps} loss {l.item()/k:.3f} {time.time()-t0:.0f}s", flush=True)
            if gi + 1 == half - half % accum or gi + 1 == len(groups):
                d = sft_eval(model, dev_items)
                log["eval"].append(dict(step=step, epoch=round(ep + (gi + 1) / len(groups), 2), dev_loss=d))
                print("dev", step, d, flush=True)
                if d < best:
                    best = d
                    log["best"] = log["eval"][-1]
                    save(model, tok, out, log)
    json.dump(log, open(os.path.join(out, "train_log.json"), "w"), indent=1)


if __name__ == "__main__":
    torch.manual_seed(SEED)
    random.seed(SEED)
    {"cpt": cpt, "sft": sft}[sys.argv[1]](sys.argv[2], sys.argv[3])
