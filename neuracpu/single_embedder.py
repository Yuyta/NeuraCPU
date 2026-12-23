"""1文ずつ埋め込むモデル。値は llama-cpp-python の `Llama(embedding=True)` と同じで、使うメモリが少ない。

`embedding=True` は 256 文をまとめて埋め込む用意をして、使わない出力（256 文 × 語彙の数）の場所まで取る。語彙が 25 万の
bge-m3 では、それだけで約 240 MB になる。ここでは1文分だけを用意する。
"""
from __future__ import annotations

from typing import Any

import llama_cpp
import numpy as np
from llama_cpp import Llama


class SingleEmbedder(Llama):
    def __init__(self, **kwargs: Any):
        super().__init__(embedding=False, **kwargs)  # まとめて埋め込む文の数が、既定の 1 のままになる
        self.context_params.embeddings = True
        llama_cpp.llama_set_embeddings(self.ctx, True)
        self.scores = np.empty((0, self._n_vocab), dtype=np.single)  # 文を書く時だけ使う場所（bge-m3 では 1 GB を予約する）
