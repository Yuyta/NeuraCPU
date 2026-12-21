"""Optional ONNX CPU cross-encoder reranker; model download happens only when enabled."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from huggingface_hub import hf_hub_download

from .model_manager import check_model_file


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
    # 版・大きさ・SHA-256 まで固定して取得するモデル。置き場所は <cache_dir>/<名前>/。
    # 点数の尺度はモデルごとに違うので、min_rerank もモデルごとに決める
    PINNED: Dict[str, Dict] = {
        # 日本語専用の小さなモデル（ModernBERT、36.8M）。ライセンスは MIT（2026-12-21 に確認）
        "japanese-xsmall": {
            "repo_id": "hotchpotch/japanese-reranker-xsmall-v2",
            "revision": "de99fd2f16c7b5df1df1bcc1d9ad2c16d88ce93a",
            "license": "mit",
            "files": {
                "model": {"filename": "onnx/model_qint8_avx2.onnx", "size": 37367189,
                          "sha256": "34d4657df53c875f970dbf87e584a21d59e6cfcd9368f9828d69a09ed152168f"},
                "tokenizer": {"filename": "tokenizer.json", "size": 6724873,
                              "sha256": "0a94ac9a0a02c067bdef25b72ae9f4ee33f48f552e55988d444f6d25eeb1d062"},
            },
        },
    }

    def __init__(self, cache_dir: str | Path, model_key: str = "BAAI/bge-reranker-v2-m3-int8",
                 threads: int = 2, max_length: int = 512):
        if model_key not in self.MODELS and model_key not in self.PINNED:
            raise ValueError(f"未対応のreranker: {model_key}; 選択肢: {[*self.MODELS, *self.PINNED]}")
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise RuntimeError("rerankerには `uv sync --extra rerank` が必要です") from exc
        self.model_key = model_key
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if model_key in self.PINNED:
            model_path, tokenizer_path = self._fetch_pinned(self.PINNED[model_key], self.cache_dir / model_key)
        else:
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

    @staticmethod
    def _fetch_pinned(spec: Dict, folder: Path) -> List[Path]:
        """モデルと tokenizer の場所。無ければ取得し、大きさと SHA-256 が合わなければ消して止まる"""
        paths = []
        for role in ("model", "tokenizer"):
            info = spec["files"][role]
            path = folder / info["filename"]
            if not path.exists():
                print(f"[neuracpu] reranker を取得中: {spec['repo_id']}/{info['filename']}", flush=True)
                hf_hub_download(spec["repo_id"], info["filename"], revision=spec["revision"], local_dir=folder)
            problem = check_model_file(info, path)
            if problem:
                path.unlink(missing_ok=True)
                raise RuntimeError(f"reranker の {info['filename']} が一覧と合いません（{problem}）。消しました")
            paths.append(path)
        return paths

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

