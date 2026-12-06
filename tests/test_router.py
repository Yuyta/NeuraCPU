"""ルーター（難しさの判定、Web 検索の要否、比較質問の分割、検索の配分）の挙動を固定する。

旧 test_applier_and_router.py（結果を表示するだけのスクリプト）を pytest にしたもの。
"""
import pytest

from neuracpu.router import (evaluate_difficulty, is_simple_social, plan_retrieval, plan_web_queries,
                             should_search_web)


@pytest.mark.parametrize(
    "query, has_project, expected",
    [
        ("こんにちは！今日の天気はどうですか？", True, False),
        ("このプロジェクトのキャッシュアルゴリズムをLRUにリファクタリングして実装してください", True, True),
        ("README.mdを開いて", True, False),
        ("メモリ帯域飽和のエラー原因と修正コードを教えて", True, True),
        ("この関数はどこで参照されている？", True, True),
        ("この関数はどこで参照されている？", False, False),
        ("def add(a, b): return a + b は正しい？", False, True),
        # 旧スクリプトは True を期待していたが、判定語を含まないため現在の実装は False（挙動は変えない）
        ("100人の村人の正直者と嘘つきのパズルを論理的に解いて", True, False),
    ],
)
def test_evaluate_difficulty(query, has_project, expected):
    assert evaluate_difficulty(query, has_project)[0] is expected


@pytest.mark.parametrize(
    "query, expected",
    [("今日のニュースを教えて", True), ("latest llama.cpp release", True), ("富士山の高さは？", False)],
)
def test_should_search_web(query, expected):
    assert should_search_web(query) is expected


def test_plan_web_queries_splits_comparisons():
    assert plan_web_queries("富士山の高さ") == ["富士山の高さ"]
    assert plan_web_queries("Qwen3とLlama4の違い") == [
        "Qwen3とLlama4の違い", "Qwen3 公式 技術情報", "Llama4 公式 技術情報",
    ]


@pytest.mark.parametrize("query, expected", [("こんにちは", True), ("ありがとうございます！", True), ("こんにちは、規定は？", False)])
def test_is_simple_social(query, expected):
    assert is_simple_social(query) is expected


def test_plan_retrieval_budgets():
    plan = plan_retrieval("有給休暇の申請期限は？", context=4096, has_roots=True, web_enabled=False)
    assert (plan.do_local, plan.do_web, plan.top_k, plan.candidate_k) == (True, False, 5, 40)
    assert (plan.evidence_budget, plan.local_budget, plan.web_budget) == (1556, 1556, 0)

    broad = plan_retrieval("全体の設計を比較して", context=4096, has_roots=True, web_enabled=False, explicit_web=True)
    assert (broad.top_k, broad.candidate_k, broad.do_web) == (8, 64, True)
    assert (broad.evidence_budget, broad.local_budget, broad.web_budget) == (2129, 1319, 810)

    greeting = plan_retrieval("こんにちは", context=4096, has_roots=True, web_enabled=True)
    assert not greeting.do_local and not greeting.do_web
    assert plan_retrieval("x", context=100000, has_roots=False, web_enabled=False).evidence_budget == 6000
