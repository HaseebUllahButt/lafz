"""Build verified factual SFT rows from Wikidata and Wikipedia.

python data/wikifacts.py [--out data/v2/wikifacts.jsonl] [--per 400]

Every answer is a Wikidata fact, so no teacher model can get it wrong. Three kinds of row:
  qa       a closed-book question and a one-sentence answer, only for well-known subjects
  read     the question with a short Wikipedia passage in the reading format of our SFT
           ('متن: "..." سوال: ...'); kept only if the answer appears in the passage
  read_no  a passage about something else, answered 'یہ بات متن میں نہیں بتائی گئی۔'
Both Urdu (questions on ur.wikipedia text) and English rows are written.
"""
import argparse
import json
import random
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

UA = {"User-Agent": "LafzData/1.0 (https://github.com/HaseebUllahButt/lafz; CS-417 course project)"}
MONTHS_UR = "جنوری فروری مارچ اپریل مئی جون جولائی اگست ستمبر اکتوبر نومبر دسمبر".split()
MONTHS_EN = "January February March April May June July August September October November December".split()
NOT_UR, NOT_EN = "یہ بات متن میں نہیں بتائی گئی۔", "The text does not say."
FEMALE = "http://www.wikidata.org/entity/Q6581072"

# Each relation: SPARQL body (binds ?s subject, ?sUr/?sEn labels, ?o value or ?oUr/?oEn labels),
# value type, minimum number of sitelinks for closed-book rows, and question/answer templates.
RELATIONS = {
    "capital": dict(
        where="?s wdt:P31 wd:Q6256; wdt:P36 ?o.", kind="item", popular=30,
        ur=("{s} کا دارالحکومت کیا ہے؟", "{s} کا دارالحکومت {o} ہے۔"),
        en=("What is the capital of {s}?", "The capital of {s} is {o}.")),
    "currency": dict(
        where="?s wdt:P31 wd:Q6256; wdt:P38 ?o.", kind="item", popular=30,
        ur=("{s} کی کرنسی کیا ہے؟", "{s} کی کرنسی {o} ہے۔"),
        en=("What is the currency of {s}?", "The currency of {s} is the {o}.")),
    "continent": dict(
        where="?s wdt:P31 wd:Q6256; wdt:P30 ?o.", kind="item", popular=30,
        ur=("{s} کس براعظم میں ہے؟", "{s} براعظم {o} میں ہے۔"),
        en=("Which continent is {s} in?", "{s} is in {o}.")),
    "born": dict(minsl=30,
        where="?s wdt:P31 wd:Q5; p:P569/psv:P569 [wikibase:timeValue ?o; wikibase:timePrecision ?prec].",
        kind="date", popular=60,
        ur=("{s} کب پیدا {verb}؟", "{s} {o} کو پیدا {verb}۔"),
        en=("When was {s} born?", "{s} was born on {o}.")),
    "died": dict(minsl=30,
        where="?s wdt:P31 wd:Q5; p:P570/psv:P570 [wikibase:timeValue ?o; wikibase:timePrecision ?prec].",
        kind="date", popular=60,
        ur=("{s} کا انتقال کب ہوا؟", "{s} کا انتقال {o} کو ہوا۔"),
        en=("When did {s} die?", "{s} died on {o}.")),
    "birthplace": dict(minsl=30,
        where="?s wdt:P31 wd:Q5; wdt:P19 ?o.", kind="item", popular=60,
        ur=("{s} کہاں پیدا {verb}؟", "{s} {o} میں پیدا {verb}۔"),
        en=("Where was {s} born?", "{s} was born in {o}.")),
    "pk_born": dict(minsl=6,  # Pakistani people: the facts our users ask about most
        where="?s wdt:P27 wd:Q843; wdt:P31 wd:Q5; p:P569/psv:P569 [wikibase:timeValue ?o; wikibase:timePrecision ?prec].",
        kind="date", popular=20,
        ur=("{s} کب پیدا {verb}؟", "{s} {o} کو پیدا {verb}۔"),
        en=("When was {s} born?", "{s} was born on {o}.")),
    "pk_birthplace": dict(minsl=6,
        where="?s wdt:P27 wd:Q843; wdt:P31 wd:Q5; wdt:P19 ?o.", kind="item", popular=20,
        ur=("{s} کہاں پیدا {verb}؟", "{s} {o} میں پیدا {verb}۔"),
        en=("Where was {s} born?", "{s} was born in {o}.")),
    "mountain": dict(
        where="?s wdt:P31 wd:Q8502; wdt:P2044 ?o.", kind="metres", popular=25,
        ur=("{s} کی بلندی کتنی ہے؟", "{s} کی بلندی {o} میٹر ہے۔"),
        en=("How high is {s}?", "{s} is {o} metres high.")),
    "river": dict(
        where="?s wdt:P31 wd:Q4022; wdt:P2043 ?o.", kind="km", popular=25,
        ur=("{s} کی لمبائی کتنی ہے؟", "{s} کی لمبائی {o} کلومیٹر ہے۔"),
        en=("How long is {s}?", "{s} is {o} kilometres long.")),
    "founded": dict(
        where="?s wdt:P31/wdt:P279* wd:Q3918; p:P571/psv:P571 [wikibase:timeValue ?o; wikibase:timePrecision ?prec].",
        kind="year", popular=25,
        ur=("{s} کب قائم ہوئی؟", "{s} {o} میں قائم ہوئی۔"),
        en=("When was {s} founded?", "{s} was founded in {o}.")),
    "author": dict(
        where="?s wdt:P31 wd:Q7725634; wdt:P50 ?o.", kind="item", popular=20,
        ur=("{s} کس نے لکھی؟", "{s} {o} نے لکھی۔"),
        en=("Who wrote {s}?", "{s} was written by {o}.")),
    "province": dict(  # Pakistani cities: which province
        # one to three "located in" steps (city, district, division) to a current province
        where="?o wdt:P31 wd:Q15058985. FILTER NOT EXISTS { ?o wdt:P576 [] } ?s wdt:P131/wdt:P131?/wdt:P131? ?o; wdt:P17 wd:Q843.",
        ordered=True,  # bind the six provinces first: the planner otherwise walks every "located in" path
        cls="?p wdt:P31 wd:Q15058985. ?s wdt:P131/wdt:P131?/wdt:P131? ?p; wdt:P17 wd:Q843.",
        kind="item", popular=8,
        ur=("{s} کس صوبے میں ہے؟", "{s} صوبہ {o} میں ہے۔"),
        en=("Which province is {s} in?", "{s} is in {o}.")),
}


def sparql(query):
    url = "https://query.wikidata.org/sparql?" + urllib.parse.urlencode({"query": query, "format": "json"})
    req = urllib.request.Request(url, headers={**UA, "Accept": "application/sparql-results+json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read().decode("utf-8", "replace"), strict=False)["results"]["bindings"]
        except Exception as e:  # WDQS times out now and then: wait and retry
            print("  retry", attempt + 1, e)
            time.sleep(10 * (attempt + 1))
    return []


def _type(where):
    """The class part of a relation ('?s wdt:P31 wd:Q5') used to find subjects fast."""
    return where.split(";")[0].rstrip(".") + "."


def fetch(rel, spec, limit):
    """Two light queries instead of one heavy one (the public endpoint times out on the heavy one).

    1. Subjects of the right class that have an Urdu Wikipedia article, best known first.
    2. Their facts and labels, 150 subjects at a time.
    """
    # For people (millions of items) start from the Urdu articles; for small classes let the planner start from the class.
    # Pakistani people (P27) and provinces are small sets: start from them, which takes seconds.
    cls = spec.get("cls", _type(spec["where"]))
    articles = "?ua schema:isPartOf <https://ur.wikipedia.org/>; schema:about ?s; schema:name ?urTitle."
    links = f"?s wikibase:sitelinks ?sl. FILTER(?sl >= {spec.get('minsl', 8)})"
    if "wd:Q5." in cls:
        body = f'hint:Query hint:optimizer "None".\n{articles}\n{links}\n{cls}'
    else:
        body = f"{cls}\n{links}\n{articles}"
    q1 = f"""SELECT DISTINCT ?s ?sl ?urTitle WHERE {{
      {body}
    }} LIMIT {limit * 4}"""
    subjects = {}
    for b in sparql(q1):
        subjects.setdefault(b["s"]["value"], (int(b["sl"]["value"]), b["urTitle"]["value"]))
    best = sorted(subjects, key=lambda k: -subjects[k][0])[: limit * 2]
    value = "?o" if spec["kind"] != "item" else ""
    labels = ("?oUr ?oEn" if spec["kind"] == "item" else "") + (" ?prec" if spec["kind"] in ("date", "year") else "")
    olabels = ('?o rdfs:label ?oUr FILTER(lang(?oUr)="ur"). ?o rdfs:label ?oEn FILTER(lang(?oEn)="en").'
               if spec["kind"] == "item" else "")
    rows, seen = [], set()
    for i in range(0, len(best), 150):
        ids = " ".join("wd:" + k.rsplit("/", 1)[1] for k in best[i:i + 150])
        q2 = f"""SELECT ?s ?sUr ?sEn {value} {labels} ?gender ?enTitle WHERE {{
          {'hint:Query hint:optimizer "None".' if spec.get("ordered") else ""}
          VALUES ?s {{ {ids} }}
          {spec["where"]}
          ?s rdfs:label ?sUr FILTER(lang(?sUr)="ur"). ?s rdfs:label ?sEn FILTER(lang(?sEn)="en").
          {olabels}
          OPTIONAL {{ ?ea schema:about ?s; schema:isPartOf <https://en.wikipedia.org/>; schema:name ?enTitle. }}
          OPTIONAL {{ ?s wdt:P21 ?gender. }}
        }}"""
        for b in sparql(q2):
            k = b["s"]["value"]
            if k in seen:  # one value per subject (the first one)
                continue
            seen.add(k)
            row = {kk: v["value"] for kk, v in b.items()}
            row["sl"], row["urTitle"] = str(subjects[k][0]), subjects[k][1]
            rows.append(row)
        time.sleep(1)
    rows.sort(key=lambda r: -int(r["sl"]))  # best-known first
    print(f"{rel}: {len(rows)} subjects")
    return rows


def value(rel, spec, b, lang):
    kind = spec["kind"]
    if kind == "item":
        return b["oUr"] if lang == "ur" else b["oEn"]
    if kind in ("metres", "km"):
        x = float(b["o"])
        return f"{round(x):,}" if lang == "en" else str(round(x))
    m = re.match(r"(-?\d+)-(\d\d)-(\d\d)", b["o"])
    if not m:
        return None
    y, mo, d = int(m[1]), int(m[2]), int(m[3])
    prec = int(b.get("prec", 9))
    if y < 1 or y > 2030:
        return None
    if kind == "year" or prec < 11:
        return f"{y}ء" if lang == "ur" else str(y)
    return f"{d} {MONTHS_UR[mo - 1]} {y}ء" if lang == "ur" else f"{d} {MONTHS_EN[mo - 1]} {y}"


def ask(rel, spec, b, lang):
    o = value(rel, spec, b, lang)
    if not o:
        return None
    s = b["sUr"] if lang == "ur" else b["sEn"]
    if not s or s == o or re.search(r"[A-Za-z]", s) and lang == "ur":
        return None
    verb = "ہوئیں" if b.get("gender") == FEMALE else "ہوئے"
    q, a = spec[lang]
    return q.format(s=s, o=o, verb=verb), a.format(s=s, o=o, verb=verb), o


def extracts(lang, titles):
    """Lead sections of up to 20 pages per request."""
    out = {}
    for i in range(0, len(titles), 20):
        params = dict(action="query", prop="extracts", exintro=1, explaintext=1, exlimit=20, redirects=1,
                      titles="|".join(titles[i:i + 20]), format="json")
        url = f"https://{lang}.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)
        for attempt in range(3):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                    data = json.loads(r.read())["query"]
                break
            except Exception:
                time.sleep(5 * (attempt + 1))
        else:
            continue
        back = {m["to"]: m["from"] for m in data.get("redirects", []) + data.get("normalized", [])}
        for p in data.get("pages", {}).values():
            if p.get("extract"):
                out[back.get(p["title"], p["title"])] = p["extract"]
        time.sleep(0.3)
    return out


def digits(text):
    return text.translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")).replace(",", "").replace("٬", "")


def short(extract, answer, lang):
    """1-4 sentences of the lead that contain the answer (or None)."""
    sents = [s.strip() for s in re.split(r"(?<=[۔.!?؟])\s+|\n+", extract) if 15 < len(s.strip()) < 400]
    key = digits(answer.replace("ء", ""))
    if lang == "ur" and re.search(r"\d", key):  # dates: the year is enough to find the sentence
        key = re.findall(r"\d{3,4}", key)[-1] if re.findall(r"\d{3,4}", key) else key
    for i, s in enumerate(sents):
        if key in digits(s):
            keep = sents[max(0, i - 1):i + 2]
            text = " ".join(keep)
            return text if len(text) < 700 else s
    return None


def reading(q, passage, lang):
    p = passage.replace('"', "'")
    forms = ([f'متن: "{p}" سوال: {q}', f'یہ پڑھ کر جواب دیں: "{p}" {q}', f'"{p}" اس متن کے مطابق، {q}']
             if lang == "ur" else
             [f'Text: "{p}" Question: {q}', f'Read this and answer: "{p}" {q}', f'"{p}" According to this text, {q}'])
    return random.choice(forms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).parent / "v2" / "wikifacts.jsonl"))
    ap.add_argument("--per", type=int, default=400, help="subjects per relation")
    ap.add_argument("--rel", default="", help="comma-separated relations (default: all)")
    args = ap.parse_args()
    random.seed(417)
    rows, stats = [], {}
    for rel, spec in RELATIONS.items():
        if args.rel and rel not in args.rel.split(","):
            continue
        subjects = fetch(rel, spec, args.per * 3)[: args.per]
        time.sleep(2)
        made = dict(qa=0, read=0, read_no=0)
        for lang in ("ur", "en"):
            title_key = "urTitle" if lang == "ur" else "enTitle"
            titles = [b[title_key] for b in subjects if b.get(title_key)]
            pages = extracts(lang, titles)
            items = []
            for b in subjects:
                qa = ask(rel, spec, b, lang)
                if qa:
                    items.append((b, *qa))
            for b, q, a, o in items:
                if int(float(b["sl"])) >= spec["popular"]:
                    rows.append(dict(task=f"{lang}_fact", kind="qa", rel=rel, sid=b["s"].rsplit("/", 1)[1], q=q, a=a))
                    made["qa"] += 1
                page = pages.get(b.get(title_key, ""))
                passage = page and short(page, o, lang)
                if passage:
                    rows.append(dict(task=f"{lang}_read", kind="read", rel=rel, sid=b["s"].rsplit("/", 1)[1],
                                     q=reading(q, passage, lang), a=a))
                    made["read"] += 1
            # Negatives: a passage about another subject of the same relation.
            with_pages = [(b, q) for b, q, a, o in items if pages.get(b.get(title_key, ""))]
            for (b, q), (b2, _) in zip(with_pages[::7], with_pages[3::7]):
                other = pages[b2[title_key]]
                passage = " ".join(re.split(r"(?<=[۔.!?؟])\s+", other)[:2])[:500]
                subject = b["sUr"] if lang == "ur" else b["sEn"]
                if subject not in passage and 40 < len(passage):
                    rows.append(dict(task=f"{lang}_read", kind="read_no", rel=rel, sid=b["s"].rsplit("/", 1)[1],
                                     q=reading(q, passage, lang),
                                     a=NOT_UR if lang == "ur" else NOT_EN))
                    made["read_no"] += 1
        stats[rel] = made
        print(rel, made, flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out.parent / "wikifacts_stats.json").write_text(json.dumps(stats, indent=1))
    print("wrote", len(rows), "rows to", out)


if __name__ == "__main__":
    main()
