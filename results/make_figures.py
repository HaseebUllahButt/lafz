"""Turn the saved training logs and scores into the figures and tables of the report.

python results/make_figures.py RUN_DIR
RUN_DIR holds reading/, two_stage/, direct/ (each with train_log.json), replies/ppl.json,
and optionally ablation.json and judge.json.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

run = Path(sys.argv[1])
out = Path(__file__).resolve().parent / "figures"
out.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "figure.dpi": 160, "axes.spines.top": False, "axes.spines.right": False})
INK, BLUE, ORANGE, GREEN, GREY = "#222222", "#2f6db5", "#d9822b", "#3a9a5b", "#999999"


def load(name):
    p = run / name / "train_log.json"
    return json.loads(p.read_text()) if p.exists() else None


def smooth(xs, k=10):
    out, acc = [], []
    for x in xs:
        acc.append(x)
        acc = acc[-k:]
        out.append(sum(acc) / len(acc))
    return out


tables = {}
cpt = load("reading")
if cpt:
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6))
    a.plot(cpt["train"], color=GREY, lw=0.6, label="per step")
    a.plot(smooth(cpt["train"]), color=INK, lw=1.4, label="10-step mean")
    a.set(title="CPT training loss", xlabel="step", ylabel="loss")
    a.legend(frameon=False)
    steps = [e["step"] for e in cpt["eval"]]
    b.plot(steps, [e["ur"] for e in cpt["eval"]], "o-", color=GREEN, ms=3, label="Urdu")
    b.plot(steps, [e["en"] for e in cpt["eval"]], "o-", color=BLUE, ms=3, label="English")
    b.set(title="Validation perplexity during CPT", xlabel="step", ylabel="perplexity")
    b.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "cpt.png")
    tables["cpt"] = dict(start=cpt["eval"][0], end=cpt["eval"][-1], best=cpt.get("best"), steps=cpt["steps"], tokens=cpt["tokens"], lr=cpt["lr"])

sft = {k: load(k) for k in ("two_stage", "direct")}
if all(sft.values()):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for (name, log), c in zip(sft.items(), (GREEN, ORANGE)):
        label = "CPT then SFT" if name == "two_stage" else "SFT only"
        a.plot(smooth(log["train"], 25), color=c, lw=1.2, label=label)
        b.plot([e["epoch"] for e in log["eval"]], [e["dev_loss"] for e in log["eval"]], "o-", color=c, ms=3, label=label)
        tables[name] = dict(steps=log["steps"], first_dev=log["eval"][0]["dev_loss"], best=log.get("best"), epochs=log.get("epochs"), lr=log.get("lr"))
    a.set(title="SFT training loss (25-step mean)", xlabel="step", ylabel="loss")
    b.set(title="SFT validation loss", xlabel="epoch", ylabel="loss")
    a.legend(frameon=False)
    b.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "sft.png")

ppl_file = next(iter(run.rglob("ppl.json")), None)
if ppl_file:
    tables["ppl"] = json.loads(ppl_file.read_text())

abl_file = run / "ablation.json"
if abl_file.exists():
    abl = json.loads(abl_file.read_text())
    runs = sorted(abl["runs"], key=lambda r: r["urdu_share"])
    share = [round(r["urdu_share"] * 100) for r in runs]
    fig, a = plt.subplots(figsize=(3.6, 2.6))
    a.plot(share, [r["test"]["ur"] for r in runs], "o-", color=GREEN, label="Urdu test")
    a.plot(share, [r["test"]["en"] for r in runs], "o-", color=BLUE, label="English test")
    a.axhline(abl["base_test"]["ur"], color=GREEN, ls=":", lw=1)
    a.axhline(abl["base_test"]["en"], color=BLUE, ls=":", lw=1)
    a.set(title="Urdu share of the CPT mix", xlabel="Urdu share (%)", ylabel="perplexity (dotted: base)")
    a.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "ablation.png")
    tables["ablation"] = dict(base=abl["base_test"], runs=[dict(share=r["urdu_share"], test=r["test"], minutes=r["minutes"]) for r in runs])

judge_file = run / "judge.json"
if judge_file.exists():
    tables["judge"] = json.loads(judge_file.read_text())

(out / "tables.json").write_text(json.dumps(tables, indent=1))
print("wrote", sorted(p.name for p in out.iterdir()))
