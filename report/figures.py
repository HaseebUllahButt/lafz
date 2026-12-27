"""Figures of the LaTeX report (report/lafz.tex), drawn from the saved logs and results.

python report/figures.py      writes report/figures/*.pdf
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "axes.edgecolor": "#666666",
    "xtick.color": "#444444", "ytick.color": "#444444", "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "pdf.fonttype": 42, "lines.linewidth": 1.6, "lines.markersize": 4,
})
# Categorical slots in fixed order (validated reference palette); grey for context.
BLUE, ORANGE, AQUA, YELLOW, GREY, INK = "#257de0", "#f47230", "#00b894", "#f2a600", "#9a9a9a", "#191919"


def load(p):
    return json.loads((ROOT / p).read_text(encoding="utf-8"))


def smooth(xs, k):
    out = []
    for i in range(len(xs)):
        w = xs[max(0, i - k + 1): i + 1]
        out.append(sum(w) / len(w))
    return out


def save(fig, name):
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=220, facecolor="white")  # for the README
    plt.close(fig)


# 1. v1 training: CPT loss, validation perplexity, SFT dev loss of both runs.
cpt = load("results/train_logs/reading.json")
two, direct = load("results/train_logs/two_stage.json"), load("results/train_logs/direct.json")
fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.0, 2.0))
a.plot(cpt["train"], color=GREY, lw=0.5)
a.plot(smooth(cpt["train"], 10), color=INK, lw=1.3)
a.set(title="(a) v1 CPT training loss", xlabel="step", ylabel="loss")
st = [e["step"] for e in cpt["eval"]]
b.plot(st, [e["ur"] for e in cpt["eval"]], "o-", color=BLUE, label="Urdu")
b.plot(st, [e["en"] for e in cpt["eval"]], "s-", color=ORANGE, label="English")
b.set(title="(b) v1 validation perplexity", xlabel="CPT step", ylabel="perplexity")
b.legend(frameon=False)
for log, col, mk, lab in ((two, BLUE, "o", "CPT then SFT"), (direct, ORANGE, "s", "SFT only")):
    c.plot([e["epoch"] for e in log["eval"]], [e["dev_loss"] for e in log["eval"]], mk + "-", color=col, label=lab)
c.set(title="(c) v1 SFT validation loss", xlabel="epoch", ylabel="loss")
c.legend(frameon=False)
save(fig, "v1_training")

# 2. Research question 1: the Urdu share.
abl = load("results/figures/tables.json")["ablation"]
runs = sorted(abl["runs"], key=lambda r: r["share"])
share = [r["share"] * 100 for r in runs]
fig, a = plt.subplots(figsize=(3.3, 2.1))
a.plot(share, [r["test"]["ur"] for r in runs], "o-", color=BLUE, label="Urdu test")
a.plot(share, [r["test"]["en"] for r in runs], "s-", color=ORANGE, label="English test")
a.axhline(abl["base"]["ur"], color=BLUE, ls=":", lw=1)
a.axhline(abl["base"]["en"], color=ORANGE, ls=":", lw=1)
a.text(26, abl["base"]["ur"] + 0.25, "base, Urdu", color="#444444", fontsize=6.5)
a.text(26, abl["base"]["en"] - 0.75, "base, English", color="#444444", fontsize=6.5)
a.set(xlabel="Urdu share of the CPT mix (%)", ylabel="test perplexity", xticks=share)
a.legend(frameon=False, loc="center left")
save(fig, "ablation")

# 3. v2 training: CPT loss and SFT loss with dev loss.
cur = load("results/v2/train_curves.json")
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.0))
s, l = zip(*cur["cpt"]["loss"])
a.plot(s, l, color=GREY, lw=0.6)
a.plot(s, smooth(list(l), 5), color=INK, lw=1.3)
a.set(title="(a) v2 CPT training loss (40.2M tokens)", xlabel="step", ylabel="loss")
pts = sorted({st: v for _, st, v in cur["sft"]["loss"]}.items())  # steps count across both epochs
x, y = [p[0] for p in pts], [p[1] for p in pts]
b.plot(x, y, color=GREY, lw=0.6, label="train (per 20 steps)")
b.plot(x, smooth(y, 4), color=INK, lw=1.3, label="train, smoothed")
dev = cur["sft"]["dev"]
b.plot([d["step"] for d in dev], [d["dev_loss"] for d in dev], "o-", color=BLUE, label="validation")
b.axvline(418, color="#cccccc", lw=0.8, ls="--")
b.set(title="(b) v2 SFT loss (two epochs)", xlabel="step", ylabel="loss")
b.legend(frameon=False)
save(fig, "v2_training")

# 4. v1 against v2 and its stages, on the tokenizer-independent tests.
ev = {n: load(f"results/v2/eval_{n}.json") for n in ("v1", "base", "reading", "lafz-v2")}
names = {"v1": "Lafz v1 (0.5B)", "base": "Qwen3.5-0.8B-Base", "reading": "v2 after CPT", "lafz-v2": "Lafz v2"}
cols = {"v1": ORANGE, "base": GREY, "reading": AQUA, "lafz-v2": BLUE}
tests = [("urdummlu", "UrduMMLU"), ("belebele_urd_Arab", "Belebele\n(Urdu)"), ("belebele_urd_Latn", "Belebele\n(Roman Urdu)"),
         ("facts", "Held-out\nfacts")]
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.2), gridspec_kw=dict(width_ratios=[2.4, 1]))
w = 0.2
for i, n in enumerate(ev):
    vals = [ev[n][t][0] * 100 for t, _ in tests]
    xs = [j + (i - 1.5) * w for j in range(len(tests))]
    a.bar(xs, vals, w * 0.9, color=cols[n], label=names[n])
    if n == "lafz-v2":
        for xx, v in zip(xs, vals):
            a.text(xx, v + 0.8, f"{v:.0f}", ha="center", fontsize=6, color=INK)
a.axhline(25, color="#555555", lw=0.8, ls=":")
a.text(-0.42, 26, "chance, multiple choice", fontsize=6, ha="left", color="#444444")
a.set(xticks=range(len(tests)), xticklabels=[t for _, t in tests], ylabel="accuracy (%)", ylim=(0, 55))
a.legend(frameon=False, ncol=2, loc="upper right", fontsize=6.5)
a.grid(axis="x", visible=False)
for i, n in enumerate(ev):
    b.bar(i - 0.2, ev[n]["bpc"]["ur"], 0.38, color=cols[n])
    b.bar(i + 0.2, ev[n]["bpc"]["en"], 0.38, color=cols[n], alpha=0.45, hatch="////", edgecolor="white", lw=0)
b.set(xticks=range(4), xticklabels=["v1", "base", "CPT", "v2"], ylabel="bits per character",
      title="Urdu (solid), English (hatched)")
b.grid(axis="x", visible=False)
save(fig, "v1_v2")

# 5. The Wikipedia lookup, per relation (written once v2/eval_lookup.py has run).
p = ROOT / "results" / "v2" / "eval_lookup.json"
if p.exists():
    sc = load("results/v2/eval_lookup.json")["scores"]
    rels = sorted([k for k in sc if k.startswith("rel:") and sc[k]["n"] >= 30], key=lambda k: -sc[k]["on"])
    fig, a = plt.subplots(figsize=(7.0, 1.9))
    xs = range(len(rels))
    label = lambda k: (k[7:] + "\n(Pakistan)" if k.startswith("rel:pk_") else k[4:]) + f"\nn={sc[k]['n']}"
    a.bar([x - 0.2 for x in xs], [sc[k]["off"] * 100 for k in rels], 0.38, color=ORANGE, label="from memory")
    a.bar([x + 0.2 for x in xs], [sc[k]["on"] * 100 for k in rels], 0.38, color=BLUE, label="with the lookup")
    a.set(xticks=list(xs), ylabel="accuracy (%)", ylim=(0, 100))
    a.set_xticklabels([label(k) for k in rels], fontsize=6.5)
    a.legend(frameon=False, ncol=2, loc="upper right")
    a.grid(axis="x", visible=False)
    save(fig, "lookup")
    # The numbers of Table 6 and Section 8, as LaTeX macros read by lafz.tex.
    pct = lambda v: f"{v * 100:.1f}"
    m = dict(LKoff=pct(sc["all"]["off"]), LKon=pct(sc["all"]["on"]), LKused=pct(sc["all"]["passage_used"]),
             LKoffUr=pct(sc["lang:ur"]["off"]), LKonUr=pct(sc["lang:ur"]["on"]), LKusedUr=pct(sc["lang:ur"]["passage_used"]),
             LKoffEn=pct(sc["lang:en"]["off"]), LKonEn=pct(sc["lang:en"]["on"]), LKusedEn=pct(sc["lang:en"]["passage_used"]),
             LKfixed=str(sc["all"]["fixed"]), LKbroken=str(sc["all"]["broken"]),
             LKonUsed=pct(sc["all"]["on_when_used"]), LKoffUsed=pct(sc["all"]["off_when_used"]))
    (ROOT / "report" / "lookup_numbers.tex").write_text(
        "% written by report/figures.py from results/v2/eval_lookup.json\n"
        + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()), encoding="utf-8")
print("figures in", OUT)
