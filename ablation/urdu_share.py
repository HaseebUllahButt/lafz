"""CS-417 Do Zubaan, question 1: does more Urdu reading help Urdu at the cost of English?
Same base model, same settings and the same token budget (2,400 blocks of 1,024 tokens).
Only the Urdu share changes: 100%, 75% (our main mix), 50% and 25%."""
import json, os, shutil, subprocess, sys, time
from pathlib import Path
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.49.0", "tokenizers==0.21.4", "huggingface-hub>=0.26,<1"], check=True)
import numpy as np, torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

WORK = Path(os.environ.get("ABLATION_WORK", "/kaggle/working/ablation")); WORK.mkdir(parents=True, exist_ok=True); os.chdir(WORK)
INPUT = next(Path("/kaggle/input").rglob("cs417-manifest.json")).parent
shutil.copyfile(Path(__file__).resolve().parent.parent / "pipeline" / "train.py", WORK / "train.py")  # same training code as the main run
shutil.copyfile(INPUT / "original.npz", WORK / "original.npz")
base = snapshot_download("Qwen/Qwen2.5-0.5B", revision="060db6499f32faf8b98477b0a26969ef7d8b9987",
    allow_patterns=["config.json", "generation_config.json", "model.safetensors", "tokenizer*.json", "vocab.json", "merges.txt"])
tok = AutoTokenizer.from_pretrained(base)
blocks = np.load(INPUT / "reading.npz")["blocks"]

def urdu(block):
    text = tok.decode(block[:400].tolist())
    letters = [c for c in text if c.isalpha()]
    return sum("\u0600" <= c <= "\u06ff" for c in letters) / max(1, len(letters)) > 0.5

lang = np.array([urdu(b) for b in blocks])
ur_idx, en_idx = np.flatnonzero(lang), np.flatnonzero(~lang)
print("Urdu blocks", len(ur_idx), "English blocks", len(en_idx), flush=True)
rng = np.random.default_rng(417)
ur_pool, en_pool = rng.permutation(ur_idx), rng.permutation(en_idx)
BUDGET = 2400
ev = np.load(WORK / "original.npz")
sys.path.insert(0, str(WORK))
import train as T

def test_ppl(path):
    model = T.load(str(path))
    with torch.no_grad():
        out = {k: T.ppl(model, ev[k + "_test"].tolist()) for k in ("ur", "en")}
    del model; torch.cuda.empty_cache()
    return out

results = {"budget_blocks": BUDGET, "block_tokens": int(blocks.shape[1] - 1), "settings": dict(LR="4e-5", MICRO="4", ACCUM="8", SEED="417"),
           "urdu_blocks_found": int(len(ur_idx)), "english_blocks_found": int(len(en_idx)), "base_test": test_ppl(base), "runs": []}
print("base", results["base_test"], flush=True)
for share in (1.0, 0.75, 0.5, 0.25):
    n_ur = int(round(BUDGET * share)); n_en = BUDGET - n_ur
    pick = np.concatenate([ur_pool[:n_ur], en_pool[:n_en]])
    np.save(WORK / "cpt_train.npy", blocks[pick])
    out = WORK / f"ur{int(share*100)}"
    out.mkdir(exist_ok=True)
    t0 = time.time()
    subprocess.run([sys.executable, "-u", "train.py", "cpt", str(base), str(out)], check=True,
                   env=dict(os.environ, MICRO="4", ACCUM="8", LR="4e-5", SEED="417"))
    log = json.loads((out / "train_log.json").read_text())
    run = dict(urdu_share=share, urdu_blocks=n_ur, english_blocks=n_en, minutes=round((time.time() - t0) / 60, 1),
               val_curve=log["eval"], best=log.get("best"), train_loss=log["train"])
    run["test"] = test_ppl(out) if (out / "model.safetensors").exists() else results["base_test"]
    results["runs"].append(run)
    print("RESULT", share, run["test"], flush=True)
    for f in out.glob("*.safetensors"): f.unlink()
    (WORK / "ablation.json").write_text(json.dumps(results, indent=1))
print(json.dumps({r["urdu_share"]: r["test"] for r in results["runs"]}, indent=1))
