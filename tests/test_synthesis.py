"""複数の資料を合わせる部品（synthesis.py）、長考のタスク（/deep）、検索サーバーの combine。LLM もネットも使わない。"""
import time
from types import SimpleNamespace

import numpy as np
import pytest

from neuracpu import synthesis
from neuracpu.router import needs_synthesis
from neuracpu.session import AssistantSession, SessionSettings
from neuracpu.synthesis import (LOCAL, PERSONAL, WEB, collect, find_conflicts, related_chunks, settled_texts,
                                shorten, stated_date, web_kind)
from neuracpu.tasks import parse_request, run_request, select_task
from neuracpu.tasks.deep_qa import answer_part, readable_chars, think


def source(text, date="", kind=LOCAL, title="資料"):
    return {"kind": kind, "title": title, "source": title, "locator": "", "url": "", "provider": "local",
            "date": date, "text": text}


class FakeRAG:
    """文字の重なりを近さとみなす検索"""

    dense_min_score = 0.05
    embedding_id = "fake"

    def __init__(self, documents):
        self.chunks = [{"path": f"C:/docs/{name}", "source": name, "source_root": "C:/docs", "text": text,
                        "locator": f"{name}:1-3", "headings": []} for name, text in documents.items()]
        self.embeddings = np.array([self.get_embedding(c["text"]) for c in self.chunks], dtype=np.float32)
        self.asked = []

    def query_prefix(self):
        return ""

    def document_prefix(self):
        return ""

    def refresh_if_changed(self, roots, interval_seconds=30):
        pass

    def get_embedding(self, text):
        vector = np.zeros(4096, dtype=np.float32)
        for pair in zip(text, text[1:]):
            vector[hash(pair) % 4096] += 1
        return vector / max(1e-6, float(np.linalg.norm(vector)))

    def search(self, query, top_k, candidate_k):
        near = self.embeddings @ self.get_embedding(query)
        order = np.argsort(-near)[:top_k]
        return [{**self.chunks[i], "dense_score": float(near[i]), "sparse_score": 9.0, "score": 1.0} for i in order if near[i] > 0.1]


# ---------------------------------------------------------------- 日付と出どころ


@pytest.mark.parametrize("name, head, expected", [
    ("案内 2026-04-01.md", "", "2026-04-01"),
    ("案内.md", "更新日: 2026年4月1日\n本文", "2026-04-01"),
    ("案内.md", "最終更新 2025/12/3", "2025-12-03"),
    ("案内.md", "2026年4月1日に開業した店です。", ""),  # 出来事の日付は、資料の日付ではない
])
def test_stated_date_uses_only_dates_of_the_document(name, head, expected):
    assert stated_date(name, head) == expected


def test_web_kind_knows_personal_pages():
    assert web_kind("https://someone.hatenablog.com/entry/1") == PERSONAL
    assert web_kind("https://note.com/a/n/b") == PERSONAL
    assert web_kind("https://www.city.example.jp/") == WEB
    assert web_kind("https://notnote.com/") == WEB


# ---------------------------------------------------------------- 食い違い


def test_newer_source_wins_and_the_old_sentence_is_dropped():
    sources = [source("宿泊費の上限は9,000円です。領収書は5日以内に出します。", "2024-04-01"),
               source("宿泊費の上限は12,000円です。", "2026-04-01")]
    conflicts = find_conflicts("宿泊費の上限はいくら？", sources)
    assert conflicts and all(c["use"] == 2 for c in conflicts)
    old, new = settled_texts(sources, conflicts)
    assert "9,000" not in old["text"] and "領収書" in old["text"]
    assert "12,000" in new["text"]
    assert "9,000" in sources[0]["text"]  # 元の資料は書き換えない


def test_personal_page_loses_even_when_it_is_newer():
    sources = [source("灯台の高さは31mです。", "2023-05-01"), source("灯台の高さは51mらしい。", "2026-08-15", PERSONAL)]
    assert find_conflicts("灯台の高さは？", sources)[0]["use"] == 1


@pytest.mark.parametrize("dates", [("2026-08-01", "2026-08-01"), ("", "2026-08-01"), ("", "")])
def test_undecidable_conflict_keeps_both_values(dates):
    sources = [source("フェリーの所要時間は55分。", dates[0]), source("フェリーの所要時間は70分です。", dates[1])]
    conflict = find_conflicts("フェリーの所要時間は？", sources)[0]
    assert conflict["use"] is None and conflict["values"] == {"1": "55分", "2": "70分"}
    assert settled_texts(sources, [conflict]) == sources


def test_numbers_of_different_things_are_not_conflicts():
    rooms = [source("東棟の会議室Aの定員は8人です。"), source("西棟の会議室Bの定員は12人です。")]
    assert find_conflicts("会議室Aと会議室Bの定員は？", rooms) == [] or all(
        c["use"] is None for c in find_conflicts("会議室Aと会議室Bの定員は？", rooms))
    assert find_conflicts("東棟の定員は？", rooms) == []
    # 単位が違えば比べない
    assert find_conflicts("橋の長さは？", [source("橋の長さは240m。"), source("橋の長さは3時間で測った。")]) == []


# ---------------------------------------------------------------- 資料を集める


DOCUMENTS = {
    "引っ越し.md": "新しい備品の管理は森下が担当します。古い仕組みは年末で止まります。",
    "内線一覧.md": "大谷 4120、森下 4127、三宅 4130。外線は代表番号を使います。",
    "食堂.md": "食堂は十一時に開きます。支払いは社員証だけです。",
    "駐車場.md": "来客用の駐車場は六台分あります。夜は二十一時に門を閉めます。",
}


def test_related_chunks_follow_a_rare_word():
    rag = FakeRAG(DOCUMENTS)
    rag.dense_min_score = -1
    found = related_chunks(rag, "備品の管理の担当の番号は？", [DOCUMENTS["引っ越し.md"]], ["C:/docs/引っ越し.md"], count=1)
    assert [chunk["source"] for chunk in found] == ["内線一覧.md"]


class FakeWeb:
    default_name = "wikipedia"

    def __init__(self, articles=(), error=None):
        self.articles, self.error, self.asked = list(articles), error, []

    def ask(self, query, names):
        self.asked.append((query, names))
        if self.error:
            raise self.error
        return self.articles, {}, False

    def read_all(self, results):
        return results


def article(title, text, date="2026-10-10", url="https://news.example.jp/1"):
    return {"title": title, "source": "Web", "locator": date, "url": url, "text": text, "provider": "hatena"}


def test_collect_joins_local_and_web_and_sends_only_the_question():
    web = FakeWeb([article("駐車場の来客用が十台に", "来客用の駐車場は十台分に増えました。")])
    found = collect("来客用の駐車場は何台分？", FakeRAG(DOCUMENTS), web=web, web_names=["hatena"])
    assert web.asked == [("来客用の駐車場は何台分？", ["hatena"])]
    assert {s["kind"] for s in found["sources"]} == {LOCAL, WEB}
    assert found["sources"][-1]["date"] == "2026-10-10"  # 古い順。日付のないものが先
    assert len(found["sources"]) <= synthesis.MAX_SOURCES


def test_collect_keeps_local_results_when_the_web_fails():
    found = collect("来客用の駐車場は何台分？", FakeRAG(DOCUMENTS), web=FakeWeb(error=RuntimeError("切断")),
                    web_names=["hatena"])
    assert found["sources"] and "切断" in found["skipped"]["web"]


def test_collect_drops_the_older_edition_of_the_same_guide():
    rag = FakeRAG({"健康診断の案内 2024.md": "更新日: 2024-05-10\n健康診断の予約は窓口で受け付けます。",
                   "健康診断の案内 2026.md": "更新日: 2026-05-12\n健康診断の予約は専用サイトで受け付けます。"})
    found = collect("健康診断の予約はどこ？", rag)
    assert [s["title"] for s in found["sources"]] == ["健康診断の案内 2026.md"]
    assert "更新日" not in found["sources"][0]["text"] and found["sources"][0]["date"] == "2026-05-12"


def test_collect_without_anything():
    found = collect("zzz", FakeRAG(DOCUMENTS))
    assert found == {"sources": [], "conflicts": [], "skipped": {}}


# ---------------------------------------------------------------- 長考のタスク


class ScriptedLLM:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def create_chat_completion(self, **kwargs):
        self.calls.append(kwargs)
        for piece in self.replies.pop(0):
            yield {"choices": [{"delta": {"content": piece}}]}

    def tokenize(self, data, add_bos=False):
        return [0] * len(data)


def make_session(*replies, documents=DOCUMENTS):
    session = AssistantSession(SessionSettings(model="qwen-3b", threads=1, context=4096), ScriptedLLM(*replies),
                               FakeRAG(documents), None, roots=["C:/docs"], emit=lambda *a, **k: None)
    return session


def test_think_returns_only_the_answer_with_one_call():
    session = make_session(["メモ:\n- [1] 6台\n答え: 6台です。"])
    assert think(session, "何台？", [source("6台")], [], time.time()) == "6台です。"
    assert len(session.llm.calls) == 1


def test_think_corrects_a_wrong_sum_with_a_short_second_call():
    session = make_session(["計算: 8×4+6 = 40\n答え: 40です。"], ["答え: 38です。"])
    assert think(session, "合計は？", [source("8")], [], time.time()) == "38です。"
    first, second = session.llm.calls
    assert second["messages"][: len(first["messages"])] == first["messages"]  # 読み終えた部分を使い回せる形
    assert "38" in second["messages"][-1]["content"]


def test_think_corrects_an_end_time_that_does_not_follow_the_memo():
    memo = "メモ:\n- [1] 説明に30分、見学に60分かかる\n計算: 30 + 60 = 90\n"
    session = make_session([memo + "答え: 10時50分に終わります。"], ["答え: 11時10分に終わります。"])
    assert think(session, "9時40分に始まると何時に終わる？", [source("30分")], [], time.time()) == "11時10分に終わります。"
    assert "9時40分 + 90分 = 11時10分" in session.llm.calls[1]["messages"][-1]["content"]


def test_think_finishes_the_answer_when_time_runs_out():
    session = make_session(["メモ:", "- 長い", "- 長い"], ["6台です。"])
    assert think(session, "何台？", [source("6台")], [], time.time() - 25) == "6台です。"
    assert len(session.llm.calls) == 2


def test_instructions_are_read_while_collecting():
    session = make_session([""], ["答え: 六台です。"])
    run_request("/deep 来客用の駐車場は何台分？", session)
    first, second = session.llm.calls
    assert first["max_tokens"] == 1 and first["messages"][0] == second["messages"][0]
    assert second["messages"][-1]["content"].startswith(first["messages"][-1]["content"])


def test_less_is_read_when_time_is_short():
    assert readable_chars(time.time()) > readable_chars(time.time() - 8) >= 300
    long = [source("駐車場は六台分あります。" + "関係のない話が続きます。" * 20), source("食堂は十一時に開きます。" * 20)]
    short = shorten("駐車場は何台分？", long, 200)
    assert sum(len(s["text"]) for s in short) <= 200 and "六台分" in short[0]["text"]
    assert shorten("駐車場は？", short, 900) == short


def test_answer_part():
    assert answer_part("メモ: a\n答え：はい") == "はい"
    assert answer_part("メモだけ") == ""


def test_deep_task_is_chosen_for_combining_questions():
    session = make_session()
    assert select_task(parse_request("/deep 何でも"), session).name == "deep_qa"
    assert select_task(parse_request("本社と工場では、どちらが広い？"), session).name == "deep_qa"
    assert select_task(parse_request("食堂は何時に開く？"), session).name == "grounded_qa"
    session.analyzer = SimpleNamespace(tree_str="")  # プロジェクトを開いている時は今までどおり
    assert select_task(parse_request("本社と工場では、どちらが広い？"), session).name == "grounded_qa"


def test_deep_task_records_the_answer_and_stays_offline_by_default():
    session = make_session([""], ["メモ: x\n答え: 六台です。"])
    session.web_sources = FakeWeb(error=AssertionError("Web を調べてはいけない"))
    assert run_request("/deep 来客用の駐車場は何台分？", session) == "六台です。"
    assert session.web_sources.asked == []
    assert session.history[-1]["content"] == "六台です。"


def test_exact_answers_are_joined_only_by_clearly_relevant_documents(monkeypatch):
    web = FakeWeb([article("東京の天気予報", "明日は晴れ。")])
    web.ask = lambda query, names: (web.articles, {}, True)
    monkeypatch.setattr(synthesis, "is_relevant", lambda *_: False)
    found = collect("来客用の駐車場は何台分？", FakeRAG(DOCUMENTS), web=web, web_names=["weather"])
    assert [s["title"] for s in found["sources"]] == ["東京の天気予報"]


def test_deep_task_falls_back_when_nothing_is_found():
    session = make_session([""], ["ふつうの答え"])
    session.rag.format_context_for_prompt = lambda *a, **k: ""
    assert run_request("/deep zzz", session) == "ふつうの答え"


def test_deep_model_is_used_only_while_thinking(monkeypatch):
    from neuracpu import session as session_module

    session = make_session()
    loaded, closed = [], []
    replies = {"bigger": [[""], ["答え: 六台です。"], [""], ["答え: 七台です。"]], None: [["ふつうの答え"]]}

    def load(settings, key):
        assert len(loaded) == len(closed) - 1  # 前のモデルを閉じてから読み込む（メモリに置くのは1つだけ）
        loaded.append(key)
        llm = ScriptedLLM(*replies[key])
        llm.close = lambda: closed.append(key)
        return llm

    session.llm.close = lambda: closed.append("初めのモデル")
    monkeypatch.setattr(session_module, "load_model", load)
    session.settings.deep_model = "bigger"
    assert run_request("/deep 来客用の駐車場は何台分？", session) == "六台です。"
    assert session.model_name == "qwen-3b"
    assert run_request("/deep 来客用の駐車場は何台分？", session) == "七台です。"
    assert loaded == ["bigger"]  # 続けて長考する時は、そのまま使う
    session.rag.format_context_for_prompt = lambda *a, **k: ""
    assert run_request("食堂は何時？", session) == "ふつうの答え"
    assert loaded == ["bigger", None] and closed == ["初めのモデル", "bigger"]


def test_missing_deep_model_falls_back_to_the_usual_one(monkeypatch):
    from neuracpu import session as session_module

    def missing(settings, key):
        if key:
            raise FileNotFoundError(key)
        return ScriptedLLM([""], ["答え: 六台です。"])

    monkeypatch.setattr(session_module, "load_model", missing)
    session = make_session()
    session.settings.deep_model = "gone"
    assert run_request("/deep 来客用の駐車場は何台分？", session) == "六台です。"
    assert session.settings.deep_model is None  # 毎回は読み込もうとしない


@pytest.mark.parametrize("query, expected", [
    ("V30 と S8 はどちらが軽い？", True), ("重さと、防水の等級を教えて。", True), ("合計いくら？", True),
    ("何時に開く？予約は要る？", True), ("富士山の高さは？", False), ("ベートーヴェンの交響曲は全部で何曲？", False),
    ("こんにちは", False), ("def add(a, b): の違いは？", False),
])
def test_needs_synthesis(query, expected):
    assert needs_synthesis(query) is expected
