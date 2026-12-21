"""CLI の根拠: 並べ替え＋短い根拠と、使わない時の今までの根拠（neuracpu/evidence.py）。モデルは使わない。"""
import pytest

from neuracpu import cli, evidence, prompts
from neuracpu.router import plan_retrieval
from neuracpu.session import AssistantSession, SessionSettings
from neuracpu.tasks import TaskRequest, get_task


class Reranker:
    model_key = "japanese-xsmall"


class Rag:
    chunks, embedding_model = [], None

    def __init__(self, score=2.0, symbol="", fails=False):
        self.score, self.symbol, self.fails, self.used = score, symbol, fails, []

    def refresh_if_changed(self, *_, **__):
        pass

    def search(self, question, top_k, candidate_k, reranker=None):
        self.used.append(reranker)
        results = [{"text": f"第{n}会議室の受付の窓口は、本館の{n}階です。\n" + "関係のない話が続きます。\n" * 80, "path": f"C:/docs/{n}.md",
                    "locator": f"{n}.md:{n}-{n + 9}", "source_id": f"local:{n + 40}", "symbol": self.symbol} for n in range(1, 6)]
        if reranker is not None and not self.fails:
            results = [{**result, "rerank_score": self.score - rank} for rank, result in enumerate(results)]
        return results

    def format_context_for_prompt(self, question, top_k, max_chars, results):
        return "今までの根拠"


class LLM:
    def __init__(self):
        self.prompts = []

    def create_chat_completion(self, messages, **options):
        self.temperature = options["temperature"]
        self.prompts.append(messages[-1]["content"])
        yield {"choices": [{"delta": {"content": "2階です。[local:2]"}}]}

    def tokenize(self, text, add_bos):
        return list(text)


def make(rag, reranker=True):
    lines = []
    settings = SessionSettings(model="qwen-3b", threads=1, context=4096)
    session = AssistantSession(settings, LLM(), rag, None, ["docs"], emit=lambda *a, **_: lines.append(" ".join(map(str, a))))
    session._reranker = Reranker() if reranker else None
    return session, lines


def ask(session, question):
    return get_task("grounded_qa").run(TaskRequest(question, question, ""), session)


def gather(session, question):
    return evidence.gather_evidence(session, question, plan_retrieval(question, context=4096, has_roots=True, web_enabled=False))


def test_reranked_evidence_is_short_and_code_shows_the_places():
    session, lines = make(Rag())
    assert ask(session, "窓口は何階ですか？") == "2階です。[local:2]"
    prompt = session.llm.prompts[0]
    assert "[local:1]\n" in prompt and "[local:4]" not in prompt and "C:/docs" not in prompt
    assert prompt.count("受付の窓口は") == 3 and len(prompt) < 1300
    places = [line for line in "\n".join(lines).splitlines() if line.startswith("  [local:")]
    assert places == ["  [local:2] C:/docs/2.md (2-11行)"]  # 答えが引用した資料だけ
    assert not any("[確認]" in line for line in lines)
    assert prompt.endswith(prompts.DIRECT) and session.llm.temperature == 0.0


def test_low_scores_warn_that_the_answer_may_be_missing():
    session, lines = make(Rag(score=-3.0))
    ask(session, "窓口は何階ですか？")
    assert any("[確認]" in line for line in lines)
    assert session.llm.prompts[0].endswith(prompts.CAREFUL)  # 作り話を減らす、慎重な指示のまま


@pytest.mark.parametrize("rag, question", [
    (Rag(), "Which floor is the desk on?"),  # 日本語専用のモデルなので、英語の質問では使わない
    (Rag(), "窓口の全体の構成を調査して"),  # 広く集めたい質問
    (Rag(symbol="def f"), "窓口は何階ですか？"),  # コードは行を抜くと読めなくなる
    (Rag(fails=True), "窓口は何階ですか？"),  # 採点に失敗した
])
def test_other_cases_keep_the_full_evidence(rag, question):
    session, _ = make(rag)
    found = gather(session, question)
    assert found.text == "今までの根拠" and not found.citations and not found.doubtful


def test_without_a_reranker_nothing_changes():
    session, lines = make(Rag(), reranker=False)
    ask(session, "窓口は何階ですか？")
    assert "今までの根拠" in session.llm.prompts[0] and session.rag.used == [None]
    assert not any("出典:" in line for line in lines)
    assert session.llm.prompts[0].endswith(prompts.CAREFUL) and session.llm.temperature == 0.55


def test_uncited_answers_show_everything_that_was_read():
    places = {"local:1": "a", "local:2": "b"}
    assert evidence.cited("2階です", places) == places
    assert evidence.cited("[local:9]", places) == places  # ない ID
    assert evidence.cited("[local:1]", places) == {"local:1": "a"}


def test_a_broken_reranker_is_dropped_once(monkeypatch):
    session, lines = make(Rag(), reranker=False)
    session.settings.reranker = "unknown-model"
    gather(session, "窓口は何階ですか？")
    gather(session, "窓口は何階ですか？")
    assert session.settings.reranker is None
    assert sum("reranker を使えない" in line for line in lines) == 1


@pytest.mark.parametrize("installed, args, expected", [
    (True, [], "japanese-xsmall"), (False, [], None), (True, ["--no-reranker"], None),
    (True, ["--reranker", "--reranker-model", "BAAI/bge-reranker-v2-m3-int8"], "BAAI/bge-reranker-v2-m3-int8"),
])
def test_cli_uses_the_reranker_when_it_is_installed(monkeypatch, installed, args, expected):
    monkeypatch.setattr(cli, "reranker_installed", lambda: installed)
    assert cli.settings_from_args(cli.parse_args(args)).reranker == expected
