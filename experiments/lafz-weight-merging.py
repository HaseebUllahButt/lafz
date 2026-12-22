"""Lafz extra experiment: weight merging (no training).

soup50 = 0.5 Lafz + 0.5 direct SFT   (average of two fine-tuned models)
wise70 = 0.7 Lafz + 0.3 CPT model    (pull the fine-tuned model part way back to its start point)
wise50 = 0.5 Lafz + 0.5 CPT model
Each blend is evaluated exactly like the main run: held-out perplexity and the same 60 prompts.
"""
import os, shutil, subprocess, sys
from pathlib import Path
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.49.0", "tokenizers==0.21.4", "huggingface-hub>=0.26,<1"], check=True)
import torch
from safetensors.torch import load_file, save_file

IN = Path("/kaggle/input")
def stage(name):
    return next(p.parent for p in IN.rglob(f"{name}/model.safetensors"))
two, direct, cpt = stage("two_stage"), stage("direct"), stage("reading")
data = next(IN.rglob("cs417-manifest.json")).parent
WORK = Path("/kaggle/working/merge"); WORK.mkdir(parents=True, exist_ok=True); os.chdir(WORK)
for f in ("exam.json", "original.npz"):
    shutil.copyfile(data / f, WORK / f)
(WORK / "answer.py").write_text('"""Generate exam replies and held-out perplexity for several checkpoints with identical settings.\n\npython answer.py NAME=PATH [NAME=PATH ...]\nWrites ./replies/NAME.json and ./replies/ppl.json.\n"""\n\nimport json\nimport math\nimport os\nimport sys\n\nimport numpy as np\nimport torch\nfrom transformers import AutoModelForCausalLM, AutoTokenizer\n\nMAX_NEW = int(os.environ.get("MAX_NEW", "160"))\nOUT = "./replies"\nos.makedirs(OUT, exist_ok=True)\n\n\ndef prompt(q):\n    return f"<|im_start|>user\\n{q}<|im_end|>\\n<|im_start|>assistant\\n"\n\n\n@torch.no_grad()\ndef ppl(model, blocks):\n    tot = n = 0\n    for s in range(0, len(blocks), 16):\n        x = torch.tensor(blocks[s : s + 16], dtype=torch.long, device="cuda")\n        logits = model(x).logits[:, :-1].float()\n        tot += torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="sum").item()\n        n += x[:, 1:].numel()\n    return math.exp(tot / n)\n\n\ndef main():\n    exam = json.load(open("./exam.json"))\n    ev = np.load("./original.npz")\n    path = os.path.join(OUT, "ppl.json")\n    scores = json.load(open(path)) if os.path.exists(path) else {}\n    for spec in sys.argv[1:]:\n        name, src = spec.split("=", 1)\n        tok = AutoTokenizer.from_pretrained(src)\n        tok.padding_side = "left"\n        model = AutoModelForCausalLM.from_pretrained(src, torch_dtype=torch.float16).cuda().eval()\n        scores[name] = {k: ppl(model, ev[k + "_test"].tolist()) for k in ("ur", "en")}\n        replies = []\n        for s in range(0, len(exam), 12):\n            qs = [prompt(x["q"]) for x in exam[s : s + 12]]\n            enc = tok(qs, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")\n            out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, repetition_penalty=1.1,\n                                 eos_token_id=[151645, 151643], pad_token_id=151643)\n            for x, o in zip(exam[s : s + 12], out[:, enc["input_ids"].shape[1] :]):\n                ids = o.tolist()\n                end = next((i for i, t in enumerate(ids) if t in (151645, 151643)), len(ids))\n                replies.append(dict(id=x["id"], reply=tok.decode(ids[:end]).strip(), tokens=end, finished=end < len(ids)))\n        json.dump(replies, open(os.path.join(OUT, name + ".json"), "w"), ensure_ascii=False, indent=1)\n        json.dump(scores, open(path, "w"), indent=1)\n        print(name, scores[name], sum(r["finished"] for r in replies), "finished", flush=True)\n        for r in replies[:3] + replies[30:33]:\n            print("  ", r["id"], r["reply"][:120].replace("\\n", " "), flush=True)\n        del model\n        torch.cuda.empty_cache()\n\n\nif __name__ == "__main__":\n    main()\n')
A = load_file(two / "model.safetensors")
blends = {"soup50": (direct, 0.5), "wise70": (cpt, 0.3), "wise50": (cpt, 0.5)}
specs = []
for name, (other, w) in blends.items():
    B = load_file(other / "model.safetensors")
    assert A.keys() == B.keys()
    out = WORK / name
    shutil.copytree(two, out, ignore=shutil.ignore_patterns("model.safetensors", "complete.json", "lineage.json", "train_log.json"))
    save_file({k: (A[k].float() * (1 - w) + B[k].float() * w).to(A[k].dtype).contiguous() for k in A}, str(out / "model.safetensors"), metadata={"format": "pt"})
    del B
    specs.append(f"{name}={out}")
    print("built", name, flush=True)
del A
subprocess.run([sys.executable, "-u", "answer.py", *specs], check=True, env=dict(os.environ, MAX_NEW="160"))
for name in blends:
    (WORK / name / "model.safetensors").unlink()  # keep the output small; blends are cheap to rebuild
print(open(WORK / "replies" / "ppl.json").read())
