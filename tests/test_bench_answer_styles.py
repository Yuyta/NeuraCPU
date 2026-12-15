"""答え方の比較（scripts/bench_answer_styles.py）のテスト。LLM も索引も使わない。"""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("bench_answer_styles", ROOT / "scripts" / "bench_answer_styles.py")
bench = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = bench
spec.loader.exec_module(bench)


def row(answer, expect, seconds=1.0):
    return {"query": "既定のポートは何番？", "expect": expect, "answer": answer, "seconds": seconds}


def test_answerable_and_unanswerable_questions_are_counted_apart():
    summary = bench.analyze_variant([
        row("18765 です。", ["18765"], 2.0),  # 正しい
        row("8080 です。", ["18765"], 4.0),  # 誤り
        row("資料には見つかりませんでした。", [], 6.0),  # 答えのない質問を断った
        row("3000 円です。", [], 8.0),  # 答えのない質問に答えた
    ])
    assert summary["answerable"] == "1/2" and summary["unanswerable"] == "1/2"
    assert summary["median_answer_seconds"] == 5.0


def test_search_without_answer_counts_as_a_refusal_and_not_as_time():
    summary = bench.analyze_variant([row(None, [], 0.0), row(None, ["18765"], 0.0)])
    assert summary["unanswerable"] == "1/1" and summary["answerable"] == "0/1"
    assert summary["median_answer_seconds"] is None and summary["median_answer_chars"] is None
