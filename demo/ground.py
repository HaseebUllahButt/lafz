"""Help a 0.5B model with what it cannot hold in its weights.

route() decides how to answer a message:
  about  - questions about Lafz itself, answered from a fixed text
  math   - plain arithmetic, computed exactly
  fact   - factual questions, answered from a short Wikipedia passage
  chat   - everything else goes to the model unchanged

For facts we use the reading-comprehension format the model saw in SFT
('متن: "..." سوال: ...'), so the passage is in a shape it already knows.
"""
import ast
import json
import operator
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from functools import lru_cache

UA = {"User-Agent": "LafzDemo/1.1 (https://github.com/HaseebUllahButt/lafz; CS-417 course demo)"}
URDU = re.compile(r"[\u0600-\u06FF]")

# Function words that say nothing about the topic.
STOP_UR = set("""کیا کون کونسا کونسی کونسے کب کہاں کتنے کتنی کتنا کس کسے کیوں کیسے کیسا کیسی سا سی سے ہے ہیں تھا تھے تھی
کا کی کے کو میں پر نے اور یہ وہ ایک بھی ہوا ہوئے ہوئی ہو گیا گئی گئے ہوتا ہوتی ہوتے ہوتا جاتا جاتی جاتے
سب بہت بتائیں بتاؤ بتایئے بتا دیں مجھے ہمیں آپ تم جو جس جن اس ان نام کہتے لیے والا والی والے تک""".split())
STOP_EN = set("""what who whom whose when where which how why is are was were be been the a an of in on at to for and or
did does do tell me please about name named called many much there it its by from with as that this tall""".split())

WH_UR = re.compile(r"(^|\s)(کیا|کون|کونسا|کونسی|کب|کہاں|کتنے|کتنی|کتنا|کس|کسے)(\s|$|؟)")
WH_EN = re.compile(r"^\s*(who|what|when|where|which|how (many|much|old|tall|long|far|big|high))\b", re.I)
# Requests that are tasks, not lookups: the model should handle these itself.
TASK = re.compile(r"translat|ترجم|summar|خلاص|\bwrite\b|لکھیں|لکھو|لکھیے|لکھئے|لکھ دیں|poem|نظم|شعر|story|کہانی|"
                  r"tips|مشور|explain|سمجھائیں|سمجھاؤ|"
                  r"\bwhat is \d|meaning of|مطلب|معنی|recipe|ترکیب", re.I)

ABOUT = re.compile(r"who (are|made|built|created|trained) you|what are you|your name|introduce yourself|"
                   r"آپ کون|تم کون|آپ کا نام|تمہارا نام|آپ کو کس نے|تمہیں کس نے|اپنا تعارف", re.I)
BASE = os.environ.get("LAFZ_BASE", "Qwen2.5-0.5B")  # the model Lafz was trained from, unless a model names its own


def about(ur, base=None):
    """The fixed answer to 'who are you?', naming the base model of the version that answers."""
    base = base or BASE
    if ur:
        return ("میں لفظ ہوں، اردو اور انگریزی کا ایک چھوٹا معاون۔ مجھے نسٹ کے CS-417 کورس کے لیے بنایا گیا: "
                f"پہلے {base} کو اردو متن پڑھایا گیا، پھر ہدایات پر عمل کرنا سکھایا گیا۔ "
                "میں چھوٹا ماڈل ہوں، اس لیے اہم باتوں کی تصدیق ضرور کریں۔")
    return ("I am Lafz, a small Urdu and English assistant. I was built for the CS-417 (Large Language Models) "
            f"course at NUST by continuing the training of {base} on Urdu text and then teaching it to "
            "follow instructions. I am small, so please check important facts.")


ABOUT_EN, ABOUT_UR = about(False), about(True)

URDU_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
       ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
       ast.USub: operator.neg, ast.UAdd: operator.pos}


def is_urdu(text):
    return len(URDU.findall(text)) >= max(1, len(re.findall(r"[A-Za-z]", text)))


# ---------- arithmetic ----------

def _calc(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        a, b = _calc(node.left), _calc(node.right)
        if isinstance(node.op, ast.Pow) and (abs(b) > 64 or abs(a) > 10**6):
            raise ValueError("too big")
        return OPS[type(node.op)](a, b)
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
        return OPS[type(node.op)](_calc(node.operand))
    raise ValueError("not arithmetic")


def arithmetic(message):
    """Return (expression, value) if the message is only a sum, else None."""
    text = message.translate(URDU_DIGITS).replace("×", "*").replace("÷", "/").replace("^", "**")
    text = re.sub(r"(?i)^\s*(what is|what's|calculate|compute|solve)\s+", "", text)
    text = re.sub(r"\s*(کتنا|کتنے)\s*(ہے|ہوتا ہے|ہوتے ہیں|ہوں گے)?\s*[؟?]?\s*$|\s*[=?؟]+\s*$", "", text).strip()
    text = re.sub(r"\s*(جمع)\s*", "+", text)
    text = re.sub(r"\s*(ضرب)\s*", "*", text)
    if not re.fullmatch(r"[\d\s.+\-*/%()]+", text) or not re.search(r"\d\s*[-+*/%]", text):
        return None
    try:
        value = _calc(ast.parse(text, mode="eval").body)
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError, TypeError):
        return None
    if isinstance(value, float):
        value = int(value) if value.is_integer() else round(value, 6)
    return text, value


# ---------- Wikipedia ----------

def _get(lang, **params):
    url = f"https://{lang}.wikipedia.org/w/api.php?" + urllib.parse.urlencode(dict(params, format="json"))
    for wait in (0, 1.5):  # one polite retry if Wikipedia asks us to slow down
        time.sleep(wait)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=6) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code != 429 or wait:
                raise


def _words(text, lang):
    stop = STOP_UR if lang == "ur" else STOP_EN
    # Letters and marks only: drops punctuation such as ؟ and ۔ that \w would keep.
    return [w for w in re.findall(r"[^\W_]+", text.lower()) if w not in stop and len(w) > 1]


def _spans(text, lang):
    """Runs of content words, cut at function words: candidate page titles, longest first."""
    stop = STOP_UR if lang == "ur" else STOP_EN
    runs, cur = [], []
    for w in re.findall(r"[^\W_]+", text):
        if w.lower() in stop:
            runs, cur = runs + ([cur] if cur else []), []
        else:
            cur.append(w)
    runs += [cur] if cur else []
    out = []
    toks = re.findall(r"[^\W_]+", text)
    for n in range(5, 2, -1):  # phrases with a function word inside, never at the edges
        for i in range(len(toks) - n + 1):
            g = toks[i:i + n]
            if g[0].lower() not in stop and g[-1].lower() not in stop:
                out.append(" ".join(g))
    for run in runs:
        for n in range(min(4, len(run)), 0, -1):
            out += [" ".join(run[i:i + n]) for i in range(len(run) - n + 1)]
    return sorted(dict.fromkeys(t for t in out if len(t) > 1), key=lambda t: -len(t.split()))[:45]


# Words a question uses where Wikipedia often uses another.
SYN = {"پیدا": ("ولادت", "پیدائش"), "وفات": ("انتقال", "فوت", "وفات"), "انتقال": ("وفات", "فوت"),
       "born": ("birth",), "died": ("death",), "founded": ("established", "founded"),
       "لکھا": ("مصنف", "تحریر", "لکھا", "شاعر", "بول", "تخلیق", "لکھے"), "لکھی": ("مصنف", "تحریر", "لکھی", "تصنیف"), "wrote": ("written", "author", "lyrics", "writer"),
       "اونچا": ("بلند",), "اونچی": ("بلند",), "بڑا": ("بڑی", "وسیع"), "highest": ("tallest", "highest")}


def _stem(w):
    """Drop one Urdu inflection letter (صوبے / صوبہ, لڑکا / لڑکے)."""
    return w[:-1] if len(w) >= 4 and w[-1] in "ےہاںیؤ" else w


def _covers(word, sentence_words, compact):
    """Does a sentence mention this question word (or a close form of it)?"""
    for w in (word,) + SYN.get(word, ()):
        if len(w) >= 3 and w in compact:  # also finds دارالحکومت in 'دار الحکومت'
            return True
        a = _stem(w)
        for x in sentence_words:
            b = _stem(x)
            if a == b or (min(len(a), len(b)) >= 3 and (a.startswith(b) or b.startswith(a))):
                return True
    return False


def _compact(text):
    return re.sub(r"[\s\u200c\u064b-\u065f\u0670]+", "", text.lower())


def _sentences(extract):
    out = []
    # No break after an initial or a title: "A. G. Chagla", "Dr. Iqbal".
    for s in re.split(r"(?<!\b[A-Z]\.)(?<!\bDr\.)(?<!\bMr\.)(?<!\bSt\.)(?<=[۔.!?؟])\s+|\n+", extract):
        s = s.strip()
        if 25 <= len(s) <= 450 and not s.startswith(("==", "مزید دیکھیے")):
            out.append(s)
    return out


@lru_cache(maxsize=512)
def _pages(question, lang):
    """Pages for a question: {title: (extract, words of the question that name this page)}.

    Exact titles and redirects come first: they name the subject of the question
    (قائد اعظم redirects to محمد علی جناح). A full-text search fills in the rest.
    """
    pages = {}
    spans = _spans(question, lang)
    if spans:
        data = _get(lang, action="query", titles="|".join(spans), redirects=1, prop="extracts",
                    exintro=1, explaintext=1, exlimit=20).get("query", {})
        final = {t: t for t in spans}
        for step in ("normalized", "redirects"):
            for m in data.get(step, []):
                for k, v in final.items():
                    if v == m["from"]:
                        final[k] = m["to"]
        named, alias = {}, {}
        for span, title in final.items():
            named.setdefault(title, set()).update(_words(span, lang))
            if span != title and len(span) > len(alias.get(title, "")):
                alias[title] = span  # قائد اعظم for محمد علی جناح
        for p in data.get("pages", {}).values():
            text = p.get("extract", "")
            if "missing" in p or not text or re.search(r"ابہام|may refer to|can refer to", text[:300]):
                continue
            pages[p["title"]] = (text, frozenset(named.get(p["title"], ())), alias.get(p["title"], ""))
    data = _get(lang, action="query", generator="search", gsrsearch=" ".join(_words(question, lang)),
                gsrlimit=4, prop="extracts", exintro=1, explaintext=1, exlimit=4, redirects=1)
    for p in data.get("query", {}).get("pages", {}).values():
        pages.setdefault(p["title"], (p.get("extract", ""), frozenset(), ""))
    return pages


WHEN = re.compile(r"(^|\s)(کب)(\s|؟|$)|^\s*when\b|what year|which year", re.I)
HOW_MUCH = re.compile(r"کتن[اےی]|how (many|much|tall|high|long|far|big|old)|\bpopulation\b|آبادی|بلندی|لمبائی", re.I)
ORDINAL = re.compile(r"دوسر[اےی]|تیسر[اےی]|چوتھ[اےی]|پانچو[اایں]|چھٹ[اےی]|ساتو[اایں]|آٹھو[اایں]|نو[وا]ں|دسو[اایں]|"
                     r"\b(second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|\d+(st|nd|rd|th))[- ](highest|largest|"
                     r"longest|tallest|biggest|most)", re.I)
DATE = re.compile(r"\d{3,4}\s*ء|\b1\d{3}\b|\b20\d\d\b|[۰-۹]{4}")


def _fits(question, sentence):
    """+1 if the sentence has the kind of answer the question asks for, -1 if it is clearly a different item."""
    score = 0
    if WHEN.search(question):
        score += 1 if DATE.search(sentence) else -1
    elif HOW_MUCH.search(question):
        score += 1 if re.search(r"\d|[۰-۹]", sentence) else -1
    if ORDINAL.search(sentence) and not ORDINAL.search(question):  # 'fourth highest' does not answer 'highest'
        score -= 2
    return score


def lookup(question, lang):
    """Best short passage for a question, its sources and a 0-1 confidence.

    A sentence scores by how many question words it covers (the page's own
    title words count, and so do the words that named the page). Pages the
    question names directly get a bonus, so the page on Iqbal beats a page on
    his son that happens to repeat every word of the question.
    """
    q = set(_words(question, lang))
    if not q:
        return None
    scored = []
    pages = _pages(question, lang)
    for title, (extract, named, _) in pages.items():
        sents = _sentences(extract)
        if not sents:
            continue
        lead = sents[0]
        base = set(_words(title, lang))
        for i, s in enumerate(sents):
            words = base | set(_words(s, lang)) | set(_words(lead, lang))
            text = _compact(title + " " + s + " " + lead)
            got = {w for w in q if w in named or _covers(w, words, text)}
            own = {w for w in q if _covers(w, set(_words(s, lang)), _compact(s))}  # words in the sentence itself
            coverage = len(got) / len(q)
            score = (coverage + 0.6 * len(named & q) / len(q) + 0.1 * len(own) / len(q) - len(s) / 4000
                     + 0.25 * _fits(question, s))
            scored.append((score, coverage, bool(named), title, i, sents))
    if not scored:
        return None
    scored.sort(key=lambda x: -x[0])
    _, coverage, subject, title, i, sents = scored[0]
    if coverage < (0.66 if subject else 1.0):  # a page the question did not name must cover every word
        return None
    # The two best sentences of that page, in page order, then its lead sentence if there is room.
    picks = sorted([x[4] for x in scored if x[3] == title][:2])
    chosen = [sents[k] for k in picks]
    if 0 not in picks:
        chosen.append(sents[0])
    if not ORDINAL.search(question) and any(ORDINAL.search(c) for c in chosen):
        return None  # 'the seventh highest mountain' does not answer 'the highest mountain'
    alias = pages[title][2]
    passage = f"{title} ({alias}):" if alias and alias.lower() not in title.lower() else f"{title}:"
    for c in chosen:
        if len(passage) + len(c) > 650:
            if c is chosen[-1] and len(passage) < 450:
                passage += " " + c[: 650 - len(passage)].rsplit(" ", 1)[0] + " ..."
            break
        passage += " " + c
    url = f"https://{lang}.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
    return dict(passage=passage, sources=[dict(title=title, url=url)], confidence=round(coverage, 2))


# ---------- routing ----------

def route(message, use_wiki=True, base=None):
    """Return a dict: kind, and either reply (fixed answer) or prompt (text for the model).

    base names the answering model's base in the answer about Lafz (default: LAFZ_BASE)."""
    msg = message.strip()
    ur = is_urdu(msg)
    task = TASK.search(msg)
    if ABOUT.search(msg) and not task:
        return dict(kind="about", reply=about(ur, base))
    calc = arithmetic(msg)
    if calc:
        expr, value = calc
        return dict(kind="math", reply=(f"{expr} = {value}"))
    looks_factual = (WH_UR.search(msg) if ur else WH_EN.search(msg)) and not task
    if use_wiki and looks_factual and len(msg) < 200:
        lang = "ur" if ur else "en"
        try:
            hit = lookup(msg, lang)
        except Exception:  # Wikipedia slow or down: answer without it
            hit = None
        if hit:
            text = hit["passage"].replace('"', "'")
            prompt = f'متن: "{text}" سوال: {msg}' if lang == "ur" else f'Text: "{text}" Question: {msg}'
            return dict(kind="fact", prompt=prompt, sources=hit["sources"], passage=hit["passage"])
    return dict(kind="chat", prompt=msg)


# Replies that mean "the passage did not help": then we answer without it.
NOT_IN_TEXT = re.compile(r"^\s*(یہ بات متن میں نہیں|متن میں نہیں|the text does not|the text doesn't|not mentioned)", re.I)
