"""既定の検索プロファイルを決める評価（scripts/bench_search_profile.py）のテスト。索引は作らない。"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from neuracpu import search_profile

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("bench_search_profile", ROOT / "scripts" / "bench_search_profile.py")
bench = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = bench  # dataclass が自分のモジュールを探すため
spec.loader.exec_module(bench)


@pytest.mark.parametrize("dense,sparse", [(0.7, 0.0), (0.55, 12.0), (0.55, 5.0), (0.3, 30.0), (0.62, 0.0)])
def test_thresholds_judge_like_the_server(dense, sparse):
    result = {"dense_score": dense, "sparse_score": sparse}
    assert bench.CURRENT.accepts(dense, sparse) == search_profile.is_relevant(result)


def row(split, answerable, hit, dense, sparse):
    return {"split": split, "answerable": answerable, "hit": hit, "dense": dense, "sparse": sparse}


def test_summary_counts_found_and_abstained():
    rows = [
        row("tune", True, True, 0.7, 0),  # 見つかる
        row("tune", True, False, 0.7, 0),  # 答えありと判定したが根拠に語がない
        row("tune", True, True, 0.3, 0),  # 根拠はあるが「答えなし」と判定
        row("tune", False, False, 0.3, 0),  # 正しく「答えなし」
        row("tune", False, False, 0.7, 0),  # 答えがないのに「答えあり」
    ]
    summary = bench.summarize(rows, bench.CURRENT)
    assert summary["found"] == "1/3" and summary["abstained"] == "1/2" and summary["evidence"] == "2/3"


def test_best_thresholds_prefers_the_current_values_on_a_tie():
    rows = [row("tune", True, True, 0.9, 20), row("tune", False, False, 0.1, 0)]
    assert bench.best_thresholds(rows) == bench.CURRENT


def test_best_thresholds_moves_when_it_helps():
    # 答えのない質問が 0.63 まで来るなら、strong_dense を上げる方が良い
    rows = [row("tune", True, True, 0.66, 0), row("tune", False, False, 0.63, 0)]
    chosen = bench.best_thresholds(rows)
    assert bench.summarize(rows, chosen)["score"] == 2.0
    assert 0.63 < chosen.strong_dense <= 0.66


def test_heldout_is_not_used_to_choose():
    rows = [row("tune", True, True, 0.9, 20), row("tune", False, False, 0.1, 0),
            row("heldout", False, False, 0.7, 0)]
    report = bench.report_for(rows)
    assert report["chosen"]["thresholds"] == bench.CURRENT.__dict__
    assert report["chosen"]["heldout"]["abstained"] == "0/1"


def test_parse_chunks():
    assert bench.parse_chunks("250:60,400,250:60:align") == [
        (250, 60, False), (400, 0, False), (250, 60, True)
    ]
    with pytest.raises(ValueError):
        bench.parse_chunks("250:60:x")


def test_questions_match_the_pinned_corpus(tmp_path):
    """期待する語が、決まった版の文書のうち出てほしいファイルに本当に書かれている"""
    sources = bench.materialize_corpus(bench.CORPUS_REV, tmp_path)
    texts = {path.name: path.read_text(encoding="utf-8") for path in sources}
    gold = bench.load_gold(ROOT / "scripts" / "search_qa.jsonl")
    assert {r["split"] for r in gold} == {"tune", "heldout"}
    for item in gold:
        for term in item["expected_contains"]:
            assert any(term in texts[name] for name in item["relevant_sources"]), item["query"]
    unanswerable = [r for r in gold if not r["expected_contains"]]
    assert unanswerable and all(not r["relevant_sources"] for r in unanswerable)


def test_gold_lines_are_json_objects():
    for line in (ROOT / "scripts" / "search_qa.jsonl").read_text(encoding="utf-8").splitlines():
        assert isinstance(json.loads(line), dict)


def test_rerank_report_counts_by_score():
    rows = [
        {**row("tune", True, True, 0.1, 0), "rerank": -1.0},
        {**row("tune", False, False, 0.9, 30), "rerank": -4.0},
    ]
    report = bench.rerank_report(rows, [-5.0, -3.0, 0.0])
    found = [(v["tune"]["found"], v["tune"]["abstained"]) for v in report.values()]
    assert found == [("1/1", "0/1"), ("1/1", "1/1"), ("0/1", "1/1")]
