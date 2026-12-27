"""Offline tests for ground.py: python -m pytest demo/test_ground.py (no network needed)."""
import ground


def no_wiki(monkeypatch):
    monkeypatch.setattr(ground, "lookup", lambda q, lang: None)


def test_arithmetic():
    assert ground.arithmetic("17 + 25") == ("17 + 25", 42)
    assert ground.arithmetic("What is 12*(3+4)?") == ("12*(3+4)", 84)
    assert ground.arithmetic("۲۵ جمع ۱۷ کتنا ہے؟") == ("25+17", 42)
    assert ground.arithmetic("10 / 4") == ("10 / 4", 2.5)
    assert ground.arithmetic("2 ** 100000") is None  # too big
    assert ground.arithmetic("1 / 0") is None
    assert ground.arithmetic("What is 2024?") is None  # a year, not a sum
    assert ground.arithmetic("__import__('os')") is None


def test_identity_route():
    assert ground.route("Who are you?")["kind"] == "about"
    assert ground.route("آپ کون ہیں؟")["kind"] == "about"
    assert "لفظ" in ground.route("آپ کون ہیں؟")["reply"]
    assert ground.route("Translate into Urdu: Who are you?")["kind"] == "chat"  # a task stays a task


def test_tasks_are_not_looked_up(monkeypatch):
    calls = []
    monkeypatch.setattr(ground, "lookup", lambda q, lang: calls.append(q))
    for msg in ["اردو میں ایک مختصر نظم لکھیں", "Give three tips for studying for an exam.",
                "Translate into English: مجھے چائے بہت پسند ہے۔", "Explain why the sky is blue."]:
        assert ground.route(msg)["kind"] == "chat"
    assert calls == []


def test_fact_route_uses_reading_format(monkeypatch):
    monkeypatch.setattr(ground, "lookup", lambda q, lang: dict(
        passage='کے ٹو: اس کی بلندی 8611 میٹر ہے۔', sources=[dict(title="کے ٹو", url="u")], confidence=1.0))
    r = ground.route("کے ٹو کی بلندی کتنی ہے؟")
    assert r["kind"] == "fact" and r["prompt"].startswith('متن: "') and "سوال: کے ٹو" in r["prompt"]
    r = ground.route("How tall is K2?")
    assert r["kind"] == "fact" and r["prompt"].startswith('Text: "')


def test_no_passage_falls_back(monkeypatch):
    no_wiki(monkeypatch)
    assert ground.route("پاکستان کا دارالحکومت کیا ہے؟")["kind"] == "chat"
    assert ground.route("پاکستان کا دارالحکومت کیا ہے؟", use_wiki=False)["kind"] == "chat"


def test_matching_helpers():
    assert ground._covers("دارالحکومت", {"دار", "الحکومت"}, ground._compact("اسلام آباد اس کا دار الحکومت ہے"))
    assert ground._covers("صوبے", {"صوبہ"}, "صوبہ")
    assert ground._covers("پیدا", {"ولادت"}, "ولادت")
    assert ground._fits("قائد اعظم کب پیدا ہوئے؟", "25 دسمبر 1876ء کو پیدا ہوئے") > 0
    assert ground._fits("دنیا کا سب سے اونچا پہاڑ", "یہ دنیا کا ساتواں سب سے اونچا پہاڑ ہے") < 0
    assert ground.NOT_IN_TEXT.search("یہ بات متن میں نہیں بتائی گئی۔")
