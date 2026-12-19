"""主張が根拠から言えるかを採点する、CPU だけで動く含意の判定（NLI）。検索サーバーの POST /verify で使う。

`python -m neuracpu serve --verifier mdeberta-nli` の時だけ読み込む（初回に約 339 MB を取得する）。
onnxruntime と tokenizers が要る（`uv sync --extra rerank`）。

得意なのは、根拠に書いていない付け足しと、関係のない文を見つけること。数の取り違えと、主語や役割の
入れ替えはよく見逃す（design/verify_api.md の 5.1）。数は使う側が事実と照らす。
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from huggingface_hub import hf_hub_download

from .model_manager import check_model_file

# 取得する版とファイルを固定する（2026-12-20 に Hugging Face の表記で確認）。ライセンスは MIT
MODELS: Dict[str, Dict] = {
    "mdeberta-nli": {
        "repo_id": "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
        "revision": "b5113eb38ab63efdd7f280f8c144ea8b13f978ce",
        "license": "mit",
        "files": {
            "model": {"filename": "onnx/model_quantized.onnx", "size": 338679133,
                      "sha256": "18307c3bcb5d896a624c077af061b259d341829f3d13c8b3d49a044e28d4fe6a"},
            "tokenizer": {"filename": "tokenizer.json", "size": 16316151,
                          "sha256": "e23095eb61ba944c7be3a5d3e8ec19e37ce7ced0daa03550bde03e83c21b3f8a"},
            "config": {"filename": "config.json", "size": 1093,
                       "sha256": "bc7b85f164a17c1b007d87fb99d3676f4a4d2e6511d2288dd3f5334dc0f34e6b"},
        },
    },
}
# 文の切れ目（句点・感嘆符・疑問符・改行の後）
_SENTENCE_END = re.compile(r"(?<=[。！？!?\n])")


def split_sentences(text: str) -> List[str]:
    return [part for part in _SENTENCE_END.split(text) if part.strip()]


class NLIVerifier:
    def __init__(self, cache_dir: str | Path, model_key: str = "mdeberta-nli", threads: int = 2,
                 max_length: int = 512):
        if model_key not in MODELS:
            raise ValueError(f"未対応の判定モデル: {model_key}; 選択肢: {list(MODELS)}")
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise RuntimeError("/verify には `uv sync --extra rerank` が必要です") from exc
        spec = MODELS[model_key]
        folder = Path(cache_dir) / model_key
        paths = {role: self._fetch(spec, info, folder) for role, info in spec["files"].items()}
        config = json.loads(paths["config"].read_text(encoding="utf-8"))
        labels = {str(name).lower(): int(index) for index, name in config["id2label"].items()}
        self.entailment = labels["entailment"]
        self.contradiction = labels["contradiction"]
        self.max_length = max_length
        self.tokenizer = Tokenizer.from_file(str(paths["tokenizer"]))
        self.tokenizer.enable_truncation(max_length=max_length)
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, int(threads))
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(str(paths["model"]), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.input_names = {item.name for item in self.session.get_inputs()}
        digest = hashlib.sha256("".join(info["sha256"] for info in spec["files"].values()).encode("ascii"))
        # 点数の尺度はモデルで変わる。使う側は、この ID が変わったらしきい値を測り直す
        self.verifier_id = f"{model_key}-{digest.hexdigest()[:12]}"

    @staticmethod
    def _fetch(spec: Dict, info: Dict, folder: Path) -> Path:
        """版を固定して取得し、大きさと SHA-256 を確かめる。合わなければ消して止まる"""
        path = folder / info["filename"]
        if not path.exists():
            print(f"[neuracpu] 判定モデルを取得中: {spec['repo_id']}/{info['filename']}", flush=True)
            hf_hub_download(spec["repo_id"], info["filename"], revision=spec["revision"], local_dir=folder)
        problem = check_model_file(info, path)
        if problem:
            path.unlink(missing_ok=True)
            raise RuntimeError(f"判定モデルの {info['filename']} が一覧と合いません（{problem}）。消しました")
        return path

    def _windows(self, claim: str, evidence: str) -> List[str]:
        """根拠を、主張と合わせてモデルの読む量に収まるよう、文の切れ目でまとめ直す"""
        budget = self.max_length - len(self.tokenizer.encode(claim).ids) - 4
        windows: List[str] = []
        current, used = "", 0
        for sentence in split_sentences(evidence):
            size = len(self.tokenizer.encode(sentence, add_special_tokens=False).ids)
            if current and used + size > budget:
                windows.append(current)
                current, used = "", 0
            current += sentence
            used += size
        if current:
            windows.append(current)
        return windows or [evidence]

    def _probabilities(self, premise: str, hypothesis: str) -> np.ndarray:
        encoded = self.tokenizer.encode(premise, hypothesis)
        feeds = {
            "input_ids": np.asarray([encoded.ids], dtype=np.int64),
            "attention_mask": np.asarray([encoded.attention_mask], dtype=np.int64),
            "token_type_ids": np.asarray([encoded.type_ids], dtype=np.int64),
        }
        logits = self.session.run(None, {name: value for name, value in feeds.items()
                                         if name in self.input_names})[0][0]
        exp = np.exp(logits - logits.max())
        return exp / exp.sum()

    def score(self, claim: str, evidence: Sequence[str]) -> Dict:
        """1つの主張を、根拠のどれかから言えるか採点する。

        supported: 根拠の箇所のうち、含意の確率が一番高いものの値。evidence_index はその根拠の番号。
        contradicted: 根拠の箇所のうち、矛盾の確率が一番高いものの値（別の根拠のこともある）
        """
        supported, contradicted, best = 0.0, 0.0, 0
        for index, text in enumerate(evidence):
            for window in self._windows(claim, text):
                probs = self._probabilities(window, claim)
                if probs[self.entailment] > supported:
                    supported, best = float(probs[self.entailment]), index
                contradicted = max(contradicted, float(probs[self.contradiction]))
        return {"supported": round(supported, 4), "contradicted": round(contradicted, 4), "evidence_index": best}

    def close(self):
        self.session = None
