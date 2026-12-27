"""Write the results workbook (results/lafz-results.xlsx): the v1 tabs, plus v2 and the Wikipedia lookup.

python results/make_sheet.py

The v1 tabs (perplexity, judge scores, Urdu share, weight merging, facts, seeds and all 60 judged answers)
come unchanged from results/v1_results.xlsx, the course sheet. The v2 tabs are read from results/v2/.
"""
import json
from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "results" / "v2"
HEAD_FONT, HEAD_FILL = Font(name="Arial", bold=True, color="FFFFFFFF"), PatternFill("solid", fgColor="FF23303F")
BODY, LINK = Font(name="Arial"), Font(name="Arial", color="FF0000FF", underline="single")
WRAP = Alignment(wrap_text=True, vertical="top")

SPACE = "https://huggingface.co/spaces/ahmedkhubaib7/lafz"
LINKS = [
    ("Live demo (choose v1 or v2)", SPACE),
    ("Report (PDF: 5 pages and a supplement comparing v1 and v2)", SPACE + "/blob/main/report.pdf"),
    ("Report of the course submission (v1 only, 6 pages)", "https://github.com/HaseebUllahButt/lafz/blob/main/report/report.pdf"),
    ("Code", "https://github.com/HaseebUllahButt/lafz"),
    ("Code for v2, the lookup and the demo (branch)", "https://github.com/HaseebUllahButt/lafz/tree/grounding-and-v2"),
    ("Lafz v1 weights (Hugging Face; branch direct: SFT only)", "https://huggingface.co/ahmedkhubaib7/lafz-v1"),
    ("Lafz v2 weights (Hugging Face; branches reading and fp32)", "https://huggingface.co/ahmedkhubaib7/lafz-v2"),
    ("Lafz v1 weights (Kaggle, original upload)", "https://www.kaggle.com/models/justletmehaveaname/lafz-qwen2-5-0-5b"),
    ("Training notebook (Kaggle)", "https://www.kaggle.com/code/justletmehaveaname/cs417-do-zubaan"),
    ("Urdu share notebook (Kaggle)", "https://www.kaggle.com/code/justletmehaveaname/cs417-urdu-share"),
    ("Weight merging notebook (Kaggle)", "https://www.kaggle.com/code/justletmehaveaname/lafz-weight-merging"),
    ("Training data of v1 (Kaggle)", "https://www.kaggle.com/datasets/justletmehaveaname/cs417-do-zubaan-inputs"),
]
TABS = [
    ("Perplexity", "v1: held-out perplexity for each model in Urdu and English (lower is better)"),
    ("Judge scores", "v1: blind LLM-as-a-judge scores, by judge, language and task"),
    ("Urdu share", "v1, research question 1: CPT with 100, 75, 50 and 25 percent Urdu"),
    ("Weight merging", "v1, extra test: blending finished models without more training"),
    ("Facts", "v1: the same 30 facts asked in English and in Urdu"),
    ("Seeds", "v1: SFT with seed 417; repeats with seeds 418 and 419 have no recorded result"),
    ("Test answers", "v1: all 60 test prompts with every model's answer and its grades"),
    ("v1 vs v2", "v1, the Qwen3.5 base, v2 after CPT and v2 on the same tests (bits per character, UrduMMLU, Belebele, facts)"),
    ("v2 training", "v2: settings, and the CPT and SFT loss curves"),
    ("v2 data", "v2: the reading data by source and the instruction mix"),
    ("Wikipedia lookup", "v2: 847 held-out facts from memory and with the lookup, overall, by language and by relation"),
    ("Lookup answers", "v2: every held-out fact question with both replies, the source page and the grade"),
    ("v2 fixed prompts", "v1, the Qwen3.5 base, v2 after CPT and v2: replies to the same 20 prompts"),
]


def table(ws, rows, widths=None, wrap=False, freeze="A2"):
    for r, row in enumerate(rows, 1):
        for c, v in enumerate(row, 1):
            cell = ws.cell(r, c, v)
            cell.font = HEAD_FONT if r == 1 else BODY
            if r == 1:
                cell.fill = HEAD_FILL
            if wrap and r > 1:
                cell.alignment = WRAP
    for i, w in enumerate(widths or [], 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = freeze


def load(name):
    return json.loads((V2 / name).read_text(encoding="utf-8"))


def overview(ws):
    ws.delete_rows(1, ws.max_row)
    ws["A1"] = "Lafz: a small Urdu and English assistant (CS-417 semester project)"
    ws["A1"].font = Font(name="Arial", bold=True, size=14)
    ws["A2"] = ("Haseeb Ullah Butt (481182), Ahmad Hassan Tanveer (457627), Khubaib Ahmed (467487), "
                "Hamid Sarfaraz (453812)")
    ws["A2"].font = BODY
    r = 4
    for a, b in [("What", "Link")] + LINKS:
        ws.cell(r, 1, a).font = HEAD_FONT if r == 4 else BODY
        cell = ws.cell(r, 2, b)
        if r == 4:
            ws.cell(r, 1).fill = cell.fill = HEAD_FILL
            cell.font = HEAD_FONT
        else:
            cell.hyperlink, cell.font = b, LINK
        r += 1
    r += 1
    for i, (a, b) in enumerate([("Tab", "What it shows")] + TABS):
        ws.cell(r + i, 1, a).font = HEAD_FONT if i == 0 else BODY
        ws.cell(r + i, 2, b).font = HEAD_FONT if i == 0 else BODY
        if i == 0:
            ws.cell(r + i, 1).fill = ws.cell(r + i, 2).fill = HEAD_FILL
    ws.column_dimensions["A"].width, ws.column_dimensions["B"].width = 52, 100


def main():
    wb = openpyxl.load_workbook(ROOT / "results" / "v1_results.xlsx")
    overview(wb["Overview"])
    for row in wb["Seeds"].iter_rows(min_row=2):
        if row[2].value == "running":
            row[2].value = "no result recorded"

    ev = {n: load(f"eval_{n}.json") for n in ("v1", "base", "reading", "lafz-v2")}
    names = {"v1": "Lafz v1 (Qwen2.5-0.5B)", "base": "Qwen3.5-0.8B-Base", "reading": "v2 after CPT", "lafz-v2": "Lafz v2"}
    tests = [("Urdu bits per character, 600 held-out documents (lower is better)", lambda e: e["bpc"]["ur"]),
             ("English bits per character (lower is better)", lambda e: e["bpc"]["en"]),
             ("UrduMMLU accuracy, 2,000 questions (chance 25%)", lambda e: e["urdummlu"][0]),
             ("Belebele Urdu script accuracy, 900 questions (chance 25%)", lambda e: e["belebele_urd_Arab"][0]),
             ("Belebele Roman Urdu accuracy, 900 questions (chance 25%)", lambda e: e["belebele_urd_Latn"][0]),
             ("Held-out Wikidata facts accuracy, 847 questions, no lookup", lambda e: e["facts"][0])]
    table(wb.create_sheet("v1 vs v2"), [["Test"] + list(names.values())] + [[t] + [f(ev[n]) for n in names] for t, f in tests],
          [62, 22, 20, 16, 14])

    cur = load("train_curves.json")
    ws = wb.create_sheet("v2 training")
    settings = [["Setting", "CPT (reading)", "SFT (instructions)"],
                ["Start", "Qwen3.5-0.8B-Base", "v2 after CPT"], ["Peak learning rate", 3e-5, 2e-5],
                ["Batch", "2 blocks x 16 accumulation = 65,536 tokens", "up to 8,192 padded tokens x 4 accumulation"],
                ["Sequence length", 2048, "up to 2,048"], ["Length", "613 steps (40.2M tokens)", "2 epochs, 836 steps"],
                ["Optimiser", "8-bit AdamW, betas 0.9/0.95, weight decay 0.1", "the same"],
                ["Schedule", "warm-up, then cosine to 10% of the peak", "the same"],
                ["Precision", "bf16 autocast, fp32 master weights, chunked loss", "the same"],
                ["Hardware, time", "RTX 5060 Ti 16 GB, 5.6 h", "RTX 5060 Ti 16 GB, 2.5 h"],
                ["Validation loss", "", "1.323 at the start, 1.035 after epoch 1, 1.040 after epoch 2"]]
    table(ws, settings, [22, 48, 52], freeze=None)
    r = len(settings) + 2
    for c, h in enumerate(["CPT step", "CPT loss", "", "SFT step", "SFT loss"], 1):
        if h:
            ws.cell(r, c, h).font, ws.cell(r, c).fill = HEAD_FONT, HEAD_FILL
    for i, (s, l) in enumerate(cur["cpt"]["loss"]):
        ws.cell(r + 1 + i, 1, s), ws.cell(r + 1 + i, 2, l)
    for i, (s, l) in enumerate(sorted({st: v for _, st, v in cur["sft"]["loss"]}.items())):
        ws.cell(r + 1 + i, 4, s), ws.cell(r + 1 + i, 5, l)

    ws = wb.create_sheet("v2 data")
    cpt = [["Reading data (CPT)", "Tokens (millions)", "Share"], ["Urdu Wikipedia", 13.6, 0.338],
           ["FineWeb-2 Urdu web text", 14.1, 0.351], ["Urdu Wikisource literature", 2.4, 0.06],
           ["English Wikipedia (replay)", 10.0, 0.249], ["Total", 40.2, 1.0]]
    table(ws, cpt, [56, 18, 34], freeze=None)
    mix = [["Instruction data (SFT)", "Rows", "For"],
           ["Traversaal Urdu Instruct, balanced over its 7 categories", 24755, "general Urdu tasks"],
           ["UQA (Urdu SQuAD 2.0), answerable and unanswerable", 9896, "reading a passage, saying 'not in the text'"],
           ["Wikidata facts, closed book (1,586 two-turn chats)", 7284, "facts about countries, people, places, books"],
           ["Wikidata facts with their Wikipedia passage", 4775, "answering from a passage"],
           ["Wikidata facts with a passage that lacks the answer", 1387, "saying 'not in the text'"],
           ["SmolTalk (English)", 7631, "keeping English"], ["XL-Sum Urdu news summaries", 3971, "summarisation"],
           ["Aya dataset, human-written Urdu", 537, "natural Urdu"],
           ["Verses from Urdu Wikisource, with the poet's name", 523, "quoting poetry instead of inventing it"],
           ["Identity rows", 242, "questions about Lafz"], ["Total (600 more rows kept for validation)", 61001, ""]]
    for i, row in enumerate(mix):
        for c, v in enumerate(row, 1):
            cell = ws.cell(len(cpt) + 2 + i, c, v)
            cell.font = HEAD_FONT if i == 0 else BODY
            if i == 0:
                cell.fill = HEAD_FILL

    lk = load("eval_lookup.json")
    sc = lk["scores"]
    label = {"all": "All questions", "lang:en": "English questions", "lang:ur": "Urdu questions"}
    keys = ["all", "lang:en", "lang:ur"] + sorted((k for k in sc if k.startswith("rel:")), key=lambda k: -sc[k]["n"])
    rows = [["Group", "Questions", "Correct from memory", "Correct with the lookup", "Passage used",
             "Correct when a passage was used", "Fixed by the lookup", "Broken by the lookup"]]
    for k in keys:
        s = sc[k]
        rows.append([label.get(k, "Relation: " + k[4:].replace("pk_", "Pakistani, ")), s["n"], s["off"], s["on"],
                     s["passage_used"], s["on_when_used"], s["fixed"], s["broken"]])
    rows += [[], ["Asked through the deployed demo (Lafz v2) with the lookup off and on. A reply is correct when it "
                  "contains the answer's year, or its first two words that are not in the question; replies are cut at "
                  "300 characters. This undercounts paraphrases."]]
    table(wb.create_sheet("Wikipedia lookup"), rows, [34, 11, 20, 22, 14, 28, 18, 18])

    rows = [["Language", "Relation", "Question", "Reference answer", "From memory", "Correct", "With the lookup",
             "Correct", "Source page"]]
    for r in lk["items"]:
        rows.append([r["lang"], r["rel"], r["q"], r["a"], r["off"]["reply"], "yes" if r["off"]["ok"] else "no",
                     r["on"]["reply"], "yes" if r["on"]["ok"] else "no", ", ".join(r["on"]["source"]) or "(no passage)"])
    table(wb.create_sheet("Lookup answers"), rows, [9, 13, 38, 38, 45, 8, 45, 8, 24], wrap=True, freeze="D2")

    rows = [["Prompt"] + list(names.values())]
    for i, p in enumerate(ev["v1"]["replies"]):
        rows.append([p["q"]] + [ev[n]["replies"][i]["a"] for n in names])
    table(wb.create_sheet("v2 fixed prompts"), rows, [40, 45, 45, 45, 45], wrap=True, freeze="B2")

    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for cell in row:
                if isinstance(cell.value, float) and 0 <= cell.value <= 1 and ws.title in ("Wikipedia lookup",):
                    cell.number_format = "0.0%"
        if ws.title == "v1 vs v2":
            for row in ws.iter_rows(min_row=4):
                for cell in row[1:]:
                    cell.number_format = "0.0%"
        if ws.title == "v2 data":
            for r in range(2, 7):
                ws.cell(r, 3).number_format = "0.0%"
    out = ROOT / "results" / "lafz-results.xlsx"
    wb.save(out)
    print("wrote", out, [ws.title for ws in wb.worksheets])


if __name__ == "__main__":
    main()
