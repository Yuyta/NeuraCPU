"""CLI のルーター（難しさの判定、Web 検索の要否、比較質問の分割）の挙動を固定する。

旧 test_applier_and_router.py（結果を表示するだけのスクリプト）を pytest にしたもの。
"""
import pytest

pytest.importorskip("llama_cpp")  # neuracpu.cli は読み込み時に llama-cpp-python を必要とする

from neuracpu.cli import evaluate_difficulty, plan_web_queries, should_search_web  # noqa: E402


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
