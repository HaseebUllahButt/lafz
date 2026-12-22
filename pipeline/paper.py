"""Build a blind review paper and score judge marks.

python paper.py build ARM=replies.json ...   -> paper.md, key.json
python paper.py score JUDGE=marks.json ...   -> totals.csv (full=2, partial=1 counts per arm)
Identical replies to one question share one letter.
"""

import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXAM = json.load(open(HERE.parent / "data/exam.json"))
RUBRIC = """# Blind review of Urdu and English replies

Read the question and reference. Mark each letter on its own. The reference gives one acceptable answer. Allow other correct answers.

Give 2 for a complete, usable answer in the requested language. Allow minor errors that leave the meaning clear. A summary must shorten the story and keep the main outcome. A translation must keep the meaning, names, quantities and negation.

Give 1 for a useful partial answer or a broken ending that still helps. Give 0 for a wrong answer, the wrong language, an unhelpful echo or text that makes no sense. Do not give credit for an unsupported fact.

Return one JSON object. Map each question ID to an object that maps its letters to integer grades. Use exactly the IDs and letters in the paper. Do not use the internet, a second model or any other files.
"""


def build(specs):
    arms = {}
    for s in specs:
        name, path = s.split("=", 1)
        arms[name] = {r["id"]: r["reply"].strip() for r in json.load(open(path))}
    rng = random.Random(2026)
    key, lines = {}, [RUBRIC, ""]
    for x in EXAM:
        texts = defaultdict(list)
        for name, rep in arms.items():
            texts[rep[x["id"]]].append(name)
        items = list(texts.items())
        rng.shuffle(items)
        key[x["id"]] = {}
        lines += [f"## {x['id']}", "", "Question:", x["q"], "", "Reference:", x["ref"], ""]
        for i, (text, names) in enumerate(items):
            letter = "ABCDEFGHIJ"[i]
            key[x["id"]][letter] = names
            lines += [f"{letter}:", text if text else "(empty)", ""]
    (HERE / "paper.md").write_text("\n".join(lines))
    json.dump(key, open(HERE / "key.json", "w"), indent=1)
    print("paper.md", len(EXAM), "questions,", len(arms), "arms")


def score(specs):
    key = json.load(open(HERE / "key.json"))
    langs = {x["id"]: (x["lang"], x["task"]) for x in EXAM}
    rows = []
    for s in specs:
        judge, path = s.split("=", 1)
        marks = json.load(open(path))
        assert set(marks) == set(key), "marks must cover every question"
        table = defaultdict(lambda: [0, 0, 0])
        for q, letters in key.items():
            assert set(marks[q]) == set(letters), q
            for letter, names in letters.items():
                g = int(marks[q][letter])
                for n in names:
                    for scope in [("all", "all"), (langs[q][0], "all"), langs[q]]:
                        table[(scope, n)][{2: 0, 1: 1, 0: 2}[g]] += 1
        for ((lang, task), arm), (full, part, fail) in sorted(table.items()):
            rows.append(dict(judge=judge, language=lang, task=task, arm=arm, full=full, partial=part, failed=fail,
                             n=full + part + fail))
    with open(HERE / "totals.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r["task"] == "all":
            print(r["judge"], r["language"], r["arm"], f"{r['full']}/{r['n']} full, {r['partial']} partial")


if __name__ == "__main__":
    {"build": build, "score": score}[sys.argv[1]](sys.argv[2:])
