"""Write bilingual instruction data with teacher models through the Codex CLI.

Each job asks for N JSONL rows {"q": ..., "a": ...} for one task and one theme.
Jobs are resumable: finished files in out/ are skipped.
"""

import json
import os
import random
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
URDU = re.compile("[؀-ۿ]")
LATIN = re.compile("[A-Za-z]")

THEMES = """school and exams; university life; family and relatives; cooking and food; shopping and prices;
markets and bargaining; weather and seasons; rain and floods; cricket; hockey and other sports; health and doctors;
hospitals and medicine; hygiene; transport, buses and rickshaws; trains and travel; mobile phones and apps;
computers and the internet; banking and money; jobs and offices; farming and villages; animals and pets; birds;
plants and gardens; the human body; space and planets; physics in daily life; chemistry in the kitchen; water and electricity;
geography of Pakistan; world geography; history of the subcontinent; world history; famous people; languages and literature;
Urdu poetry and poets; festivals like Eid and Basant; weddings; neighbours and community; libraries and books;
newspapers and TV; environment and pollution; recycling; traffic and road safety; time, calendar and dates;
mathematics in daily life; measurement and units; cars and motorbikes; tailoring and clothes; hotels and restaurants;
friendship; manners and etiquette; government and civic duties; police and law; post office and couriers; airports;
mountains and rivers; oceans; countries and capitals; inventions; jobs at home; childhood games; tea and chai culture""".replace(
    "\n", " "
).split("; ")

COMMON = """Write exactly {n} lines of JSONL and nothing else. Each line is one JSON object with keys "q" (the user message) and "a" (the ideal assistant reply).
No numbering, no markdown, no code fences. Every row must be different from the others in wording and content.
Use natural, correct, everyday language. Urdu must be standard Urdu in Urdu script (Nastaliq characters), as an educated Pakistani speaker writes it.
Never mention that you are an AI. Keep facts certain and well known; skip anything you are not sure about.
Theme for this batch: {theme}. Variation seed: {seed}."""

TASKS = {
    "ur_qa": dict(
        total=3000,
        model="astra",
        spec="""Task: Urdu factual question answering.
"q": a clear question in Urdu about a simple, certain fact (general knowledge, science, geography, daily life, Pakistan, numbers, history). Include basic school-level facts too: time and calendar, units, directions, colours, the body, animals, capitals, famous writers and leaders, planets, simple science. Vary the question words (کیا، کون، کب، کہاں، کتنے، کس، کیوں، کیسے).
"a": a short correct answer in Urdu, one sentence, that gives the fact directly in its first words and repeats the key noun (for example "زمین کا سب سے بڑا سمندر بحرالکاہل ہے۔"). No extra explanation.""",
    ),
    "ur_read": dict(
        total=2200,
        model="astra",
        spec="""Task: Urdu reading comprehension of short everyday texts.
"q": a short Urdu text in double quotes (a WhatsApp message, SMS, notice, school circular, shop receipt, announcement or note, 1 to 4 sentences, with concrete details such as times, days, rooms, prices, names, places), followed by one Urdu question about it. Vary the format, e.g. 'پیغام: "..." سوال: ...' or 'امی کو یہ میسج ملا: "..." ...?' or 'نوٹس: "..." ...'.
"a": a short Urdu answer taken from the text, one short sentence or phrase. About one in six questions needs simple arithmetic from the text (for example the total cost of two items). About one in ten questions asks for a detail the text does not give; then the answer is exactly "یہ بات متن میں نہیں بتائی گئی۔".""",
    ),
    "en2ur": dict(
        total=3500,
        model="astra",
        spec="""Task: English to Urdu translation.
"q": a request to translate one everyday English sentence (4 to 14 words; daily life, school, home, work, travel, feelings, plans) into Urdu. Write most requests in Urdu with varied wording (e.g. 'اس جملے کا اردو میں ترجمہ کریں: "..."', 'یہ جملہ اردو میں لکھیں: "..."', 'اردو میں ترجمہ چاہیے: "..."', '"..." اس کا اردو ترجمہ کیا ہوگا؟') and some in English ('Translate into Urdu: "..."'). Put the English sentence in double quotes. Mix tenses, questions, negatives and requests.
"a": only the Urdu translation, natural and faithful, with correct gender and verb agreement. Common loanwords such as بس، ٹیسٹ، فون are fine. Nothing else.""",
    ),
    "ur2en": dict(
        total=2500,
        model="terra",
        spec="""Task: Urdu to English translation.
"q": a request in English to translate one everyday Urdu sentence (4 to 14 words, in Urdu script, in double quotes) into English. Vary the wording (e.g. 'Translate into English: "..."', 'What is the English translation of "..."?', '"..." Give me this in English, please.', 'Render this Urdu sentence in English: "..."'). Mix tenses, questions, negatives and requests.
"a": only the natural English translation. Nothing else.""",
    ),
    "ur_sum": dict(
        total=2500,
        model="astra",
        spec="""Task: Urdu summarisation.
"q": an Urdu instruction to summarise (vary it: 'اس کہانی کا مختصر خلاصہ لکھیں:', 'ایک جملے میں بتائیں کہ اس کہانی میں کیا ہوا:', 'خلاصہ لکھیں:', 'مختصراً بتائیں کہ اس کہانی کا مرکزی خیال کیا ہے:' and others) followed by a new Urdu story of 3 to 6 sentences in double quotes about ordinary Pakistani life with named people, a problem and an outcome.
"a": a summary in Urdu of one sentence (two at most, under 30 words) in your own words. It must name the main person, the problem and the outcome. Never copy the first sentence of the story.""",
    ),
    "en_sum": dict(
        total=1500,
        model="terra",
        spec="""Task: English summarisation.
"q": an English instruction to summarise (vary it: 'Summarize this story in one sentence:', 'Give a short summary of what happened:', 'What is this story about? Answer in one or two sentences.', 'Sum up this story in a sentence:' and others) followed by a new English story of 3 to 6 sentences in double quotes with named people, a problem and an outcome.
"a": a one sentence summary (under 30 words) in your own words naming the main person, the problem and the outcome. Never copy the first sentence.""",
    ),
    "en_qa": dict(
        total=2000,
        model="terra",
        spec="""Task: English question answering.
Two thirds of rows: "q" is a simple, certain factual question in English (science, geography, history, numbers, daily life); "a" is one short correct sentence that states the answer first.
One third of rows: "q" is a short message or notice in double quotes (1 to 3 sentences with concrete details) followed by a question about it; "a" is a short answer from the text, or "The text does not say." when the detail is missing (about one in ten of these).""",
    ),
    "ur_gen": dict(
        total=2000,
        model="astra",
        spec="""Task: general Urdu assistant requests.
"q": a natural Urdu request a student or family member might type (explain a concept simply, give 3 tips, write a short message or paragraph, compare two things, define a word, suggest ideas, simple advice).
"a": a helpful, correct Urdu reply of 2 to 5 short sentences, or a short numbered list of 3 items. Stay in Urdu.""",
    ),
    "en_gen": dict(
        total=1000,
        model="terra",
        spec="""Task: general English assistant requests.
"q": a natural English request (explain simply, give tips, write a short note, compare, define, suggest).
"a": a helpful, correct English reply of 2 to 5 short sentences or a short numbered list of 3 items.""",
    ),
}

MODELS = {
    "astra": ("~/.codex", "gpt-6.3-astra"),
    "terra": ("~/.codex", "gpt-6.3-astra"),
}


def valid(task, q, a):
    if not (isinstance(q, str) and isinstance(a, str) and q.strip() and a.strip()):
        return False
    if len(q) > 900 or len(a) > 700:
        return False
    if task in ("ur_qa", "ur_read", "ur_sum", "ur_gen"):
        return bool(URDU.search(q)) and bool(URDU.search(a)) and len(LATIN.findall(a)) < 6
    if task == "en2ur":
        return bool(LATIN.search(q)) and bool(URDU.search(a)) and not LATIN.search(a)
    if task == "ur2en":
        return bool(URDU.search(q)) and not URDU.search(a)
    return not URDU.search(q) and not URDU.search(a)


def run(job):
    task, i, n = job
    path = OUT / f"{task}_{i:04d}.jsonl"
    if path.exists():
        return task, i, -1
    rng = random.Random(f"{task}-{i}")
    theme = rng.choice(THEMES)
    prompt = COMMON.format(n=n, theme=theme, seed=rng.randrange(10**6)) + "\n\n" + TASKS[task]["spec"]
    home, model = MODELS[TASKS[task]["model"]]
    tmp = OUT / f".{task}_{i:04d}.txt"
    env = dict(os.environ, CODEX_HOME=os.path.expanduser(home))
    for attempt in range(3):
        try:
            subprocess.run(
                ["codex", "exec", "--skip-git-repo-check", "-m", model,
                 "-c", "model_reasoning_effort=low", "--sandbox", "read-only",
                 "-o", str(tmp), prompt],
                env=env, cwd="/tmp", stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=600,
            )
        except subprocess.TimeoutExpired:
            continue
        rows = []
        for line in tmp.read_text().splitlines() if tmp.exists() else []:
            line = line.strip().strip(",")
            if not line.startswith("{"):
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if valid(task, r.get("q"), r.get("a")):
                rows.append(dict(q=r["q"].strip(), a=r["a"].strip(), task=task, theme=theme))
        if len(rows) >= n // 2:
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
            tmp.unlink(missing_ok=True)
            return task, i, len(rows)
    return task, i, 0


def main():
    n = 50
    if any(":" in a for a in sys.argv[1:]):
        # extra round: task:rows, numbered from 1000 so earlier files stay untouched
        jobs = [(t, 1000 + i, n) for a in sys.argv[1:] for t, c in [a.split(":")] for i in range(int(c) // n)]
    else:
        only = sys.argv[1:] or list(TASKS)
        jobs = [(t, i, n) for t in only for i in range(TASKS[t]["total"] // n)]
    random.Random(0).shuffle(jobs)
    workers = int(os.environ.get("WORKERS", "14"))
    done = 0
    with ThreadPoolExecutor(workers) as pool:
        for f in as_completed([pool.submit(run, j) for j in jobs]):
            task, i, k = f.result()
            done += 1
            print(f"{done}/{len(jobs)} {task}_{i} rows={k}", flush=True)


if __name__ == "__main__":
    main()
