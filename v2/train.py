"""Full-weight training of Lafz v2 (Qwen2.5-0.5B, or Qwen3.5-0.8B-Base) on one 16 GB GPU.

python v2/train.py cpt INIT OUT [--data DIR]       continued pretraining on cpt_train.npy
python v2/train.py sft INIT OUT [--data DIR]       instruction tuning on sft_train.jsonl

fp32 master weights with bf16 autocast, 8-bit AdamW (bitsandbytes), gradient checkpointing,
and a chunked cross-entropy so the large output layer never holds full logits in memory.
For Qwen3.5 the vision tower of the checkpoint is frozen and saved unchanged. Training resumes from
OUT/resume if it exists. Settings come from environment variables (see the defaults below).
"""
import argparse
import glob
import json
import math
import os
import random
import sys
import time
from pathlib import Path

# Triton (for the linear-attention kernels) needs a C compiler; triton-windows ships TinyCC.
if os.name == "nt" and "CC" not in os.environ:
    tcc = glob.glob(os.path.join(sys.prefix, "Lib", "site-packages", "triton", "runtime", "tcc", "tcc.exe"))
    if tcc:
        os.environ["CC"] = tcc[0]

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

SEED = int(os.environ.get("SEED", "417"))
IM_START = IM_END = EOS = None  # set from the tokenizer in load()


def env(name, default, kind=float):
    return kind(os.environ.get(name, default))


def load(path):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    global IM_START, IM_END, EOS
    tok = AutoTokenizer.from_pretrained(path)
    IM_START, IM_END, EOS = (tok.convert_tokens_to_ids(t) for t in ("<|im_start|>", "<|im_end|>", "<|endoftext|>"))
    arch = (AutoConfig.from_pretrained(path).architectures or [""])[0]
    cls = AutoModelForImageTextToText if "ConditionalGeneration" in arch else AutoModelForCausalLM
    model = cls.from_pretrained(path, dtype=torch.float32).cuda()
    for name, p in model.named_parameters():
        if "visual" in name:  # text-only training: keep the vision encoder as it is
            p.requires_grad_(False)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    return tok, model


def text_model(model):
    """The decoder that maps token ids to hidden states."""
    m = model.model
    return m.language_model if hasattr(m, "language_model") else m


def chunked_loss(hidden, weight, labels, chunk=512):
    """Mean cross-entropy over labels != -100, computing logits for `chunk` positions at a time."""
    h = hidden[:, :-1].reshape(-1, hidden.size(-1))
    y = labels[:, 1:].reshape(-1)
    keep = y != -100
    h, y = h[keep], y[keep]
    total = h.new_zeros((), dtype=torch.float32)

    def piece(hc, yc):
        return F.cross_entropy((hc @ weight.t()).float(), yc, reduction="sum")

    for s in range(0, h.size(0), chunk):
        total = total + checkpoint(piece, h[s:s + chunk], y[s:s + chunk], use_reentrant=False)
    return total / max(1, y.numel()), int(y.numel())


def forward(model, ids, labels):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = text_model(model)(input_ids=ids).last_hidden_state
        return chunked_loss(hidden, model.lm_head.weight, labels)


def optimizer(model, lr):
    import bitsandbytes as bnb

    decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2 and "norm" not in n]
    other = [p for n, p in model.named_parameters() if p.requires_grad and (p.ndim < 2 or "norm" in n)]
    return bnb.optim.AdamW8bit([dict(params=decay, weight_decay=0.1), dict(params=other, weight_decay=0.0)],
                               lr=lr, betas=(0.9, 0.95), eps=1e-8)


def lr_at(step, total, warm, peak):
    if step < warm:
        return peak * (step + 1) / warm
    p = (step - warm) / max(1, total - warm)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


class Run:
    """Logging, checkpoints and resume for one training run."""

    def __init__(self, out, kind, **info):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.log_path = self.out / "train_log.json"
        self.log = json.loads(self.log_path.read_text()) if self.log_path.exists() else dict(kind=kind, **info, train=[], eval=[])
        self.t0 = time.time()

    def write(self):
        self.log["gpu"] = torch.cuda.get_device_name(0)
        self.log["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        self.log_path.write_text(json.dumps(self.log, indent=1))

    def save_resume(self, model, opt, step):
        r = self.out / "resume"
        r.mkdir(exist_ok=True)
        torch.save(dict(model={k: v for k, v in model.state_dict().items() if "visual" not in k},
                        opt=opt.state_dict(), step=step), r / "state.pt.tmp")
        os.replace(r / "state.pt.tmp", r / "state.pt")
        self.write()

    def resume(self, model, opt):
        f = self.out / "resume" / "state.pt"
        if not f.exists():
            return 0
        st = torch.load(f, map_location="cuda", weights_only=False)
        model.load_state_dict(st["model"], strict=False)
        opt.load_state_dict(st["opt"])
        print("resumed at step", st["step"], flush=True)
        return st["step"]

    def finish(self, model, tok):
        model.config.use_cache = True
        model.save_pretrained(self.out, safe_serialization=True)
        tok.save_pretrained(self.out)
        for f in (self.out / "resume").glob("*"):
            f.unlink()
        self.log["minutes"] = round((time.time() - self.t0) / 60, 1)
        self.write()


# ---------- continued pretraining ----------

def cpt(init, out, data):
    blocks = np.load(Path(data) / "cpt_train.npy", mmap_mode="r")
    micro, accum = env("MICRO", 2, int), env("ACCUM", 16, int)
    peak = env("LR", 3e-5)
    tok, model = load(init)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(blocks))
    steps = len(order) // (micro * accum)
    opt = optimizer(model, peak)
    run = Run(out, "cpt", init=str(init), lr=peak, micro=micro, accum=accum, blocks=int(len(blocks)),
              block=int(blocks.shape[1] - 1), steps=steps, tokens=int(len(blocks) * (blocks.shape[1] - 1)))
    start = run.resume(model, opt)
    warm = max(10, steps // 50)
    t, seen = time.time(), 0
    for step in range(start, steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, warm, peak)
        total = 0.0
        for k in range(accum):
            idx = np.sort(order[(step * accum + k) * micro:(step * accum + k + 1) * micro])
            x = torch.from_numpy(np.asarray(blocks[idx], dtype=np.int64)).cuda()
            loss, n = forward(model, x, x)
            (loss / accum).backward()
            total += loss.item() / accum
            seen += n
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 10 == 0 or step == steps - 1:
            tps = seen / (time.time() - t)
            run.log["train"].append(dict(step=step, loss=round(total, 4), lr=opt.param_groups[0]["lr"], tok_s=round(tps)))
            print(f"cpt step {step}/{steps} loss {total:.3f} tok/s {tps:.0f} eta {(steps - step) * micro * accum * 2048 / max(tps, 1) / 3600:.1f} h", flush=True)
        if (step + 1) % env("SAVE_EVERY", 100, int) == 0:
            run.save_resume(model, opt, step + 1)
    run.finish(model, tok)


# ---------- supervised fine-tuning ----------

def encode(tok, messages, max_len):
    """ChatML ids and labels: the loss covers only the assistant's words and its <|im_end|>."""
    ids, labels = [], []
    for m in messages:
        head = tok(f"{m['role']}\n", add_special_tokens=False)["input_ids"]
        body = tok(m["content"], add_special_tokens=False)["input_ids"]
        tail = tok("\n", add_special_tokens=False)["input_ids"]
        part = [IM_START] + head + body + [IM_END] + tail
        ids += part
        if m["role"] == "assistant":
            labels += [-100] * (1 + len(head)) + body + [IM_END] + [-100] * len(tail)
        else:
            labels += [-100] * len(part)
    return ids[:max_len], labels[:max_len]


def batches(items, max_tokens, rng):
    """Group examples of similar length so a micro-batch holds about max_tokens padded tokens."""
    items = sorted(items, key=lambda x: len(x[0]))
    groups, cur, longest = [], [], 0
    for it in items:
        longest2 = max(longest, len(it[0]))
        if cur and longest2 * (len(cur) + 1) > max_tokens:
            groups.append(cur)
            cur, longest2 = [], len(it[0])
        cur.append(it)
        longest = longest2
    if cur:
        groups.append(cur)
    rng.shuffle(groups)
    return groups


def collate(group):
    n = max(len(x[0]) for x in group)
    ids = torch.full((len(group), n), EOS, dtype=torch.long)
    lab = torch.full((len(group), n), -100, dtype=torch.long)
    for i, (a, b) in enumerate(group):
        ids[i, :len(a)] = torch.tensor(a)
        lab[i, :len(b)] = torch.tensor(b)
    return ids.cuda(), lab.cuda()


@torch.no_grad()
def dev_loss(model, groups):
    model.eval()
    tot = n = 0
    for g in groups:
        ids, lab = collate(g)
        loss, k = forward(model, ids, lab)
        tot += loss.item() * k
        n += k
    model.train()
    return tot / max(1, n)


def sft(init, out, data):
    data = Path(data)
    peak, epochs = env("LR", 2e-5), env("EPOCHS", 2, int)
    max_len, max_tokens, accum = env("MAXLEN", 2048, int), env("MAXTOK", 8192, int), env("ACCUM", 4, int)
    tok, model = load(init)
    rows = [json.loads(l) for l in (data / "sft_train.jsonl").open(encoding="utf-8")]
    dev = [json.loads(l) for l in (data / "sft_dev.jsonl").open(encoding="utf-8")]
    items = [encode(tok, r["messages"], max_len) for r in rows]
    items = [x for x in items if any(v != -100 for v in x[1])]
    dev_groups = batches([encode(tok, r["messages"], max_len) for r in dev], max_tokens, random.Random(0))
    rng = random.Random(SEED)
    per_epoch = [batches(items, max_tokens, rng) for _ in range(epochs)]
    steps = sum(math.ceil(len(g) / accum) for g in per_epoch)
    opt = optimizer(model, peak)
    run = Run(out, "sft", init=str(init), lr=peak, epochs=epochs, examples=len(items), steps=steps,
              max_tokens=max_tokens, accum=accum)
    start = run.resume(model, opt)
    if start == 0:
        run.log["eval"].append(dict(step=0, dev_loss=round(dev_loss(model, dev_groups), 4)))
        print("dev loss", run.log["eval"][-1], flush=True)
    warm, step, t, seen = max(10, steps // 30), 0, time.time(), 0
    for ep, groups in enumerate(per_epoch):
        for s in range(0, len(groups), accum):
            if step < start:
                step += 1
                continue
            for g_ in opt.param_groups:
                g_["lr"] = lr_at(step, steps, warm, peak)
            chunk = groups[s:s + accum]
            weights = [sum(sum(v != -100 for v in b) for _, b in g) for g in chunk]
            total, tl = sum(weights), 0.0
            for g, w in zip(chunk, weights):
                ids, lab = collate(g)
                loss, n = forward(model, ids, lab)
                (loss * w / total).backward()  # weight micro-batches by their answer tokens
                tl += loss.item() * w / total
                seen += ids.numel()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if step % 20 == 0:
                tps = seen / (time.time() - t)
                run.log["train"].append(dict(step=step, epoch=ep, loss=round(tl, 4), lr=opt.param_groups[0]["lr"], tok_s=round(tps)))
                print(f"sft ep {ep} step {step}/{steps} loss {tl:.3f} tok/s {tps:.0f}", flush=True)
            if (step + 1) % env("SAVE_EVERY", 200, int) == 0:
                run.save_resume(model, opt, step + 1)
            step += 1
        run.log["eval"].append(dict(step=step, epoch=ep + 1, dev_loss=round(dev_loss(model, dev_groups), 4)))
        print("dev loss", run.log["eval"][-1], flush=True)
    run.finish(model, tok)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["cpt", "sft"])
    ap.add_argument("init")
    ap.add_argument("out")
    ap.add_argument("--data", default=os.environ.get("LAFZ_DATA", "C:/Users/pc/lafz-data"))
    a = ap.parse_args()
    torch.manual_seed(SEED)
    random.seed(SEED)
    {"cpt": cpt, "sft": sft}[a.kind](a.init, a.out, a.data)
