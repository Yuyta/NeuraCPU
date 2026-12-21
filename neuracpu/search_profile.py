"""検索サーバーの設定（検索プロファイル）: 既定値、TOML の読み込みと検証、索引を分ける ID。"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

# 既定の検索プロファイル。NeuraCPU の文書と質問（scripts/search_qa.jsonl、bench_search_profile.py）で
# 測って決めた値（SPEC.md「7.2」）。しきい値が外せるのは話題の違う質問だけ。
# 使う側は自分の資料で測り、プロファイルで値を渡す
MIN_DENSE = 0.5
MIN_SPARSE = 11.0
STRONG_DENSE = 0.62
CHUNK_CHARS = 250
CHUNK_OVERLAP = 60
# 選べる reranker（cpu_reranker と同じ。設定を読む時に重い依存を読まないよう、ここにも書く）
DEFAULT_RERANKER = "BAAI/bge-reranker-v2-m3-int8"
RERANKER_KEYS = (DEFAULT_RERANKER, "BAAI/bge-reranker-v2-m3-q4f16", "japanese-xsmall")


@dataclass(frozen=True)
class SearchProfile:
    """資料・索引ごとに調整する、検索サーバー起動時の設定。"""

    chunk_chars: int = CHUNK_CHARS
    chunk_overlap: int = CHUNK_OVERLAP
    min_dense: float = MIN_DENSE
    min_sparse: float = MIN_SPARSE
    strong_dense: float = STRONG_DENSE
    # None は従来どおり環境変数で決める（プロファイル省略時との互換性）。
    table_cells: bool | None = None
    # True にすると、索引のチャンクを文（行）の頭から始める（rag_engine._chunk_text の align）
    chunk_align: bool = False
    # 数を書くと、「資料に答えがあるか」を reranker の点数で決める（上の3つのしきい値の代わり）。
    # メモリと検索の時間が余分にかかるので、既定では使わない（SPEC.md「7.2」）
    min_rerank: float | None = None
    # min_rerank の判定に使うモデル（RERANKER_KEYS）。点数の尺度が違うので、替えたら min_rerank も替える
    reranker: str = DEFAULT_RERANKER
    # True にすると、上位 24 件を reranker の点数で並べ替えてから top_k 件を選ぶ
    rerank_order: bool = False

    @property
    def uses_table_cells(self) -> bool:
        if self.table_cells is not None:
            return self.table_cells
        return os.environ.get("NEURACPU_TABLE_CELLS", "0") == "1"

    @property
    def cache_id(self) -> str:
        settings = {
            "chunk_chars": self.chunk_chars,
            "chunk_overlap": self.chunk_overlap,
            "min_dense": self.min_dense,
            "min_sparse": self.min_sparse,
            "strong_dense": self.strong_dense,
            "table_cells": self.uses_table_cells,
        }
        # 足した項目は既定値の時は ID に入れない（既存の索引と /health の profile を変えないため）
        if self.chunk_align:
            settings["chunk_align"] = True
        if self.min_rerank is not None:
            settings["min_rerank"] = self.min_rerank
        if self.reranker != DEFAULT_RERANKER:
            settings["reranker"] = self.reranker
        if self.rerank_order:
            settings["rerank_order"] = True
        canonical = json.dumps(settings, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:10]


DEFAULT_SEARCH_PROFILE = SearchProfile()
PROFILE_KEYS = {
    "chunk_chars",
    "chunk_overlap",
    "min_dense",
    "min_sparse",
    "strong_dense",
    "table_cells",
    "chunk_align",
    "min_rerank",
    "reranker",
    "rerank_order",
}


def load_search_profile(path: Path) -> SearchProfile:
    """TOML の検索プロファイルを読み、値と組み合わせを検証する。"""
    with path.open("rb") as file:
        values = tomllib.load(file)
    unknown = set(values) - PROFILE_KEYS
    if unknown:
        raise ValueError(f"未対応の設定項目: {', '.join(sorted(unknown))}")

    defaults = {
        "chunk_chars": CHUNK_CHARS,
        "chunk_overlap": CHUNK_OVERLAP,
        "min_dense": MIN_DENSE,
        "min_sparse": MIN_SPARSE,
        "strong_dense": STRONG_DENSE,
    }
    for key, default in defaults.items():
        values.setdefault(key, default)

    for key in ("chunk_chars", "chunk_overlap"):
        if isinstance(values[key], bool) or not isinstance(values[key], int):
            raise ValueError(f"{key} は整数で指定してください")
    if values["chunk_chars"] <= 0:
        raise ValueError("chunk_chars は1以上で指定してください")
    if not 0 <= values["chunk_overlap"] < values["chunk_chars"]:
        raise ValueError("chunk_overlap は0以上、chunk_chars 未満で指定してください")

    for key in ("min_dense", "min_sparse", "strong_dense"):
        value = values[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} は数値で指定してください")
        values[key] = float(value)
    if not all(math.isfinite(values[key]) for key in ("min_dense", "min_sparse", "strong_dense")):
        raise ValueError("検索しきい値には有限の数値を指定してください")
    if not 0 <= values["min_dense"] <= 1:
        raise ValueError("min_dense は0〜1で指定してください")
    if values["min_sparse"] < 0:
        raise ValueError("min_sparse は0以上で指定してください")
    if not values["min_dense"] <= values["strong_dense"] <= 1:
        raise ValueError("strong_dense は min_dense 以上、1以下で指定してください")

    table_cells = values.get(
        "table_cells", os.environ.get("NEURACPU_TABLE_CELLS", "0") == "1"
    )
    if not isinstance(table_cells, bool):
        raise ValueError("table_cells は true または false で指定してください")
    values["table_cells"] = table_cells
    if not isinstance(values.setdefault("chunk_align", False), bool):
        raise ValueError("chunk_align は true または false で指定してください")
    min_rerank = values.get("min_rerank")
    if min_rerank is not None:
        if (isinstance(min_rerank, bool) or not isinstance(min_rerank, (int, float))
                or not math.isfinite(min_rerank)):
            raise ValueError("min_rerank は有限の数値で指定してください")
        values["min_rerank"] = float(min_rerank)
    if values.setdefault("reranker", DEFAULT_RERANKER) not in RERANKER_KEYS:
        raise ValueError(f"reranker は次のどれかで指定してください: {', '.join(RERANKER_KEYS)}")
    if not isinstance(values.setdefault("rerank_order", False), bool):
        raise ValueError("rerank_order は true または false で指定してください")
    if min_rerank is None and (values["rerank_order"] or values["reranker"] != DEFAULT_RERANKER):
        raise ValueError("reranker と rerank_order は、min_rerank と一緒に指定してください")
    return SearchProfile(**values)


def profile_cache_path(cache_file: Path, profile: SearchProfile) -> Path:
    """同じベース名を使っても、設定の違うプロファイルで索引を分ける。"""
    return cache_file.with_name(f"{cache_file.stem}.{profile.cache_id}{cache_file.suffix}")


def is_relevant(result: Dict, profile: SearchProfile = DEFAULT_SEARCH_PROFILE) -> bool:
    dense = float(result.get("dense_score", 0.0))
    sparse = float(result.get("sparse_score", 0.0))
    return dense >= profile.strong_dense or (
        dense >= profile.min_dense and sparse >= profile.min_sparse
    )
