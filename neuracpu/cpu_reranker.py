"""Optional ONNX CPU cross-encoder reranker; model download happens only when enabled."""
from __future__ import annotations

from pathlib import Path
from typing import List, Sequence

import numpy as np
from huggingface_hub import hf_hub_download


class CPUCrossEncoder:
    REPO_ID = "onnx-community/bge-reranker-v2-m3-ONNX"
    # 取得する版を固定する（2026-12-13 の版）。取得元のリポジトリにライセンスの表記はなく、
    # 元のモデル BAAI/bge-reranker-v2-m3 は Apache-2.0
    REVISION = "6f5ff65298512715a1e669753bc754d2bc8f367b"
    MODELS = {
        "BAAI/bge-reranker-v2-m3-int8": "onnx/model_int8.onnx",
        "BAAI/bge-reranker-v2-m3-q4f16": "onnx/model_q4f16.onnx",
    }
    TOKENIZER_FILE = "tokenizer.json"

    def __init__(self, cache_dir: str | Path, model_key: str = "BAAI/bge-reranker-v2-m3-int8",
                 threads: int = 2, max_length: int = 512):
        if model_key not in self.MODELS:
            raise ValueError(f"未対応のreranker: {model_key}; 選択肢: {list(self.MODELS)}")
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise RuntimeError("rerankerには `uv sync --extra rerank` が必要です") from exc
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        model_path = Path(hf_hub_download(self.REPO_ID, self.MODELS[model_key], revision=self.REVISION,
                                          local_dir=self.cache_dir))
        tokenizer_path = Path(hf_hub_download(self.REPO_ID, self.TOKENIZER_FILE, revision=self.REVISION,
                                              local_dir=self.cache_dir))
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_truncation(max_length=max_length)
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, int(threads))
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(str(model_path), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.input_names = {item.name for item in self.session.get_inputs()}

    def score(self, query: str, documents: Sequence[str], batch_size: int = 8) -> List[float]:
        scores: List[float] = []
        for offset in range(0, len(documents), max(1, batch_size)):
            batch = documents[offset:offset + max(1, batch_size)]
            encoded = [self.tokenizer.encode(query, document) for document in batch]
            max_tokens = max((len(item.ids) for item in encoded), default=0)
            input_ids = np.zeros((len(encoded), max_tokens), dtype=np.int64)
            attention_mask = np.zeros((len(encoded), max_tokens), dtype=np.int64)
            token_type_ids = np.zeros((len(encoded), max_tokens), dtype=np.int64)
            for row, item in enumerate(encoded):
                length = len(item.ids)
                input_ids[row, :length] = item.ids
                attention_mask[row, :length] = item.attention_mask
                if item.type_ids:
                    token_type_ids[row, :length] = item.type_ids
            feeds = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "token_type_ids": token_type_ids,
            }
            output = self.session.run(None, {name: value for name, value in feeds.items() if name in self.input_names})[0]
            output = np.asarray(output, dtype=np.float32)
            if output.ndim == 2 and output.shape[1] > 1:
                output = output[:, -1]
            scores.extend(float(value) for value in output.reshape(-1))
        return scores

    def close(self):
        self.session = None

