"""長考に読ませる資料を絞る部品（focus.py）と、質問で変わる指示。LLM もネットも使わない。"""
import pytest

from neuracpu.focus import excerpt, focus, is_name, join_overlapping, join_units, linking_words, split_units
from neuracpu.prompts import DEEP_BRIEF, DEEP_CAREFUL, DEEP_SYSTEM
from neuracpu.router import needs_careful_memo
from neuracpu.session import AssistantSession, SessionSettings
from neuracpu.tasks import deep_qa, run_request
from neuracpu.tasks.deep_qa import instructions
from test_synthesis import FakeRAG, FakeWeb, ScriptedLLM, article

FILLER = "共用部分の清掃は月曜の朝に行います。ごみ袋は棚の下に置いてあります。\n傘立ての傘は月の終わりに片付けます。忘れ物は箱で預かります。\n"
DOCUMENTS = {
    "修理の頼み先.md": "更新日: 2026-02-10\n\nコピー機の修理はナカノ事務機に頼みます。",
    "取引先の電話番号.md": "更新日: 2026-02-12\n\nツバキ通信 3315、ナカノ事務機 3308、ミドリ文具 3322。",
    "植木の世話.md": "玄関の植木には、月曜に水をやります。",
    "傘立て.md": "傘立ての傘は、月の終わりに片付けます。",
    "写真の撮影.md": "館内で写真を撮る時は、書類が写らないように気を付けます。",
}


def by_words(*words, high=5.0, low=-9.0):
    """words のどれかが出る文に高い点数を付ける、並べ替えのモデルの代わり"""
    return lambda question, texts: [high if any(word in text for word in words) else low for text in texts]


def titles(found):
    return [source["title"] for source in found["sources"]]


@pytest.mark.parametrize("word, expected", [
    ("ナカノ事務機", True), ("NX-5", True), ("けやきホール", True), ("森下", False), ("必要", False), ("3308", False),
])
def test_names_are_told_from_common_words(word, expected):
    assert is_name(word) is expected


def test_names_mixed_with_hiragana_are_found():
    assert {"けやきホール", "くも"} <= linking_words("会場はけやきホールです。カフェ「くも」の隣です。")


def test_a_name_in_a_relevant_document_leads_to_another():
    found = focus("コピー機が壊れた時の電話番号は？", FakeRAG(DOCUMENTS), by_words("コピー機の修理"), gap=4.0)
    assert {"修理の頼み先.md", "取引先の電話番号.md"} <= set(titles(found))
    assert found["sources"][-1]["date"] == "2026-02-12"  # 古い順


def test_a_name_in_the_question_keeps_a_low_scored_document():
    documents = {"工具の一覧.md": "NX-5 は倉庫にあります。", "植木の世話.md": "植木には月曜に水をやります。",
                 **{f"掃除{n}.md": f"床の掃除は{n}回します。コピー機の横も掃除します。" for n in range(3)}}
    found = focus("コピー機の横の NX-5 はどこ？", FakeRAG(documents), by_words("コピー機"), gap=4.0)
    assert "工具の一覧.md" in titles(found)
    assert "植木の世話.md" not in titles(found)


def test_only_the_fitting_part_of_a_long_document_is_read():
    text = f"## 清掃\n{FILLER * 3}\n## 倉庫\n北倉庫の天井は6.5mです。冷房はありません。\n## 台車\n{FILLER * 3}"
    found = focus("北倉庫の天井は何mですか？冷房はありますか？", FakeRAG({"施設の手引き.md": text}), by_words("天井"), gap=4.0)
    assert found["sources"][0]["text"] == "倉庫: 北倉庫の天井は6.5mです。\n冷房はありません。"


def test_the_reading_limit_is_decided_last():
    text = "\n".join(f"倉庫{n}の天井は{n}mです。" for n in range(60))
    found = focus("倉庫の天井の高さは？", FakeRAG({"一覧.md": text}), by_words("天井"), gap=4.0, max_chars=lambda: 100)
    assert len(found["sources"][0]["text"]) <= 110


def test_little_room_goes_to_the_documents_that_fit():
    documents = {"北棟.md": "北棟の会議室は定員8人です。\n" + "机は動かせます。\n" * 3 + "北棟の会議室は500円です。",
                 "南棟.md": "南棟の会議室は定員9人です。", "傘.md": "傘は月の終わりに片付けます。" * 3}
    found = focus("会議室の定員は？", FakeRAG(documents), by_words("会議室"), gap=4.0, max_chars=lambda: 80)
    assert sorted(titles(found)) == ["北棟.md", "南棟.md"]
    assert "500円" in next(source["text"] for source in found["sources"] if source["title"] == "北棟.md")


def test_excerpt_puts_named_sentences_first():
    units = split_units("あの話です。" * 10 + "森下 4127。\n" + "その話です。" * 10)
    assert "森下 4127。" in join_units([units[i] for i in excerpt(units, [0.0] * len(units), {"森下"}, -4.0, 30)])


def test_a_paragraph_is_read_as_a_whole_and_others_only_when_they_fit():
    units = split_units("## 清掃\n床の掃除は月曜です。\n\n## 説明会\n説明会は2回です。\n1回目は60人です。\n2回目は80人です。\n\n傘は片付けます。")
    scores = [-9.0, 5.0, -9.0, -9.0, -8.0]
    assert excerpt(units, scores, set(), 1.0, 40) == [1, 2, 3]
    assert excerpt(units, scores, set(), -8.5, 40) == [1, 2, 3, 4]
    assert excerpt(units, scores, {"床"}, 1.0, 40) == [0, 1, 2, 3]


def test_the_answer_paragraph_is_found_by_words_of_the_other_document():
    guide = f"## 清掃\n{FILLER * 3}\n## 困った時は\nランプが点滅する時は、センサーの前の物を取り除きます。\n\n## 台車\n{FILLER * 3}"
    documents = {"守衛の日誌.md": "自動ドアが開かない。青いランプが点滅している。", "自動ドアの手引き.md": guide}
    found = focus("自動ドアが開かない時の直し方は？", FakeRAG(documents), by_words("自動ドアが開かない"), gap=4.0)
    text = next(source["text"] for source in found["sources"] if source["title"] == "自動ドアの手引き.md")
    assert "センサーの前の物" in text and "ごみ袋" not in text


def test_overlapping_chunks_are_joined_into_one_text():
    assert join_overlapping(["前の文です。重なる所はここです。", "重なる所はここです。次の文です。"]) == "前の文です。重なる所はここです。次の文です。"
    assert join_overlapping(["前の文です。", "離れた文です。"]) == "前の文です。\n離れた文です。"


def test_web_is_asked_with_the_question_only_and_failures_are_reported():
    web = FakeWeb([article("倉庫の話", "北倉庫の天井は6.5mです。")])
    found = focus("北倉庫の天井の高さは？", FakeRAG(DOCUMENTS), by_words("天井"), gap=4.0, web=web, web_names=["wikipedia"])
    assert "倉庫の話" in titles(found)
    assert web.asked == [("北倉庫の天井の高さは？", ["wikipedia"])]
    broken = FakeWeb(error=RuntimeError("切断"))
    found = focus("北倉庫の天井の高さは？", FakeRAG(DOCUMENTS), by_words("天井"), gap=4.0, web=broken, web_names=["wikipedia"])
    assert found["skipped"] == {"web": "RuntimeError: 切断"}


def test_nothing_found():
    assert focus("zzz", FakeRAG(DOCUMENTS), by_words("x"), gap=4.0) == {"sources": [], "conflicts": [], "skipped": {}}


@pytest.mark.parametrize("settle, old_value_left", [(True, False), (False, True)])
def test_the_losing_side_of_a_conflict_can_be_kept(settle, old_value_left):
    documents = {"旧い案内.md": "更新日: 2024-01-01\n\n宿泊費の上限は9,000円です。", "新しい案内.md": "更新日: 2026-01-01\n\n宿泊費の上限は12,000円です。"}
    found = focus("宿泊費の上限は？", FakeRAG(documents), by_words("宿泊費"), gap=4.0, settle=settle)
    assert any("9,000円" in source["text"] for source in found["sources"]) is old_value_left


# ---------------------------------------------------------------- 長考での使い方


class FakeReranker:
    model_key = "japanese-xsmall"

    def score(self, question, texts):
        return by_words("コピー機の修理")(question, texts)


def make_session(*replies, model="m"):
    session = AssistantSession(SessionSettings(model=model, threads=1, context=4096), ScriptedLLM(*replies),
                               FakeRAG(DOCUMENTS), None, ["C:/docs"], emit=lambda *a, **k: None)
    return session


def test_deep_mode_reads_only_the_focused_sources():
    session = make_session("", "メモ: 1\n答え: 3308 です。")
    session.settings.reranker, session._reranker = "japanese-xsmall", FakeReranker()
    assert run_request("/deep コピー機が壊れた時の電話番号は？", session) == "3308 です。"
    read = session.llm.calls[-1]["messages"][-1]["content"]
    assert "ナカノ事務機 3308" in read and "撮影" not in read


@pytest.mark.parametrize("question", ["what is the phone number?", "コピー機が壊れた時の電話番号は？"])
def test_deep_mode_collects_as_before_without_a_measured_reranker(monkeypatch, question):
    session = make_session("", "答え: はい。")
    session.settings.reranker, session._reranker = "other", FakeReranker()
    if question.startswith("コピー機"):
        session._reranker.model_key = "other"
    monkeypatch.setattr(deep_qa, "focus", lambda *a, **k: pytest.fail("使わないはず"))
    run_request(f"/deep {question}", session)


@pytest.mark.parametrize("question, careful", [
    ("来客用の Wi-Fi の名前は？", False), ("市民プールの利用料は、大人いくら？", False), ("ヤマネ山の標高は？", False),
    ("本社と工場では、どちらが広い？", True), ("材料費は12人分でいくら？", True), ("自動ドアが開かない原因と、直し方は？", True),
])
def test_careful_memo_is_chosen_by_the_question(monkeypatch, question, careful):
    assert needs_careful_memo(question) is careful
    session = make_session()
    assert instructions(session, question) == DEEP_SYSTEM  # 印のないモデルは、今までの指示のまま
    monkeypatch.setattr(deep_qa, "get_model_spec", lambda key: {"deep_memo": "by_question"})
    assert instructions(session, question) == (DEEP_CAREFUL if careful else DEEP_BRIEF)
