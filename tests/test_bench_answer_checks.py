"""答えの検査の評価（scripts/bench_answer_checks.py）のテスト。LLM も索引も使わない。"""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("bench_answer_checks", ROOT / "scripts" / "bench_answer_checks.py")
bench = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = bench
spec.loader.exec_module(bench)

EVIDENCE = "[1] manual.md L1-3\n既定のポートは 18765 です。起動には uv を使います。"
SOURCES = "既定のポートは 18765 です。起動には uv を使います。"


def row(answer, expect, query="既定のポートは何番？"):
    return {"query": query, "expect": expect, "answer": answer, "evidence": EVIDENCE, "sources_text": SOURCES}


def test_cli_citation_numbers_are_not_counted():
    # CLI の [local:12] の 12 は根拠にない数ではない
    result = bench.apply_policy("既定のポートは何番？", "18765 です [local:12]。", EVIDENCE, SOURCES)
    assert result["ungrounded"] == [] and result["answer"] == "18765 です [local:12]。"


def test_policy_replaces_broken_and_ungrounded_answers():
    broken = bench.apply_policy("既定のポートは何番？", "出典：[1]", EVIDENCE, SOURCES)
    assert broken["broken"] and broken["answer"] == "資料には「既定のポートは 18765 です。」とあります。"
    wrong = bench.apply_policy("既定のポートは何番？", "8080 です。", EVIDENCE, SOURCES)
    assert wrong["ungrounded"] == ["8080"] and "18765" in wrong["answer"]


def test_search_without_answer_is_not_checked():
    result = bench.apply_policy("価格は？", None, "", "")
    assert result == {"answer": bench.NOT_FOUND, "broken": False, "ungrounded": []}


def test_analyze_counts_fires_on_wrong_and_correct_answers():
    rows = [
        row("18765 です。", ["18765"]),  # 正しい。反応しない
        row("8080 です。", ["18765"]),  # 誤り。根拠にない数で反応し、差し替えで正しくなる
        row("出典：[1]", ["18765"]),  # 中身がない。差し替えで正しくなる
        row("価格は 3000 円です。", [], query="価格は？"),  # 答えがないのに数を作った
        row(None, [], query="価格は？"),  # 検索が答えなし
    ]
    summary = bench.analyze_variant(rows)
    assert summary["correct_before"] == "2/5"
    assert summary["correct_after_policy"] == "5/5"
    assert summary["broken"] == {"fired": 1, "on_wrong": 1, "on_correct": 0}
    assert summary["ungrounded_numbers"] == {"fired": 2, "on_wrong": 2, "on_correct": 0, "on_unanswerable": 1}
    assert summary["wrong_answers_with_numbers"] == 2
    assert summary["best_sentence_only"] == "3/3"


def test_candidates_match_picarx_behaviour():
    # PiCar-X の tests/test_neuracpu_agent.py と同じ例
    assert bench.ungrounded_numbers("http://127.0.0.1:8765/ を開きます。", "http://127.0.0.1:8765/") == []
    assert bench.ungrounded_numbers("3秒前進します。", "30 の速さ") == ["3"]
    assert bench.is_broken_answer("出典：[1]") and not bench.is_broken_answer("50")
