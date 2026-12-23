"""既定のバックエンド: llama-cpp-python で GGUF を CPU だけで動かす。"""
from __future__ import annotations

from pathlib import Path

try:
    from llama_cpp import Llama
except ImportError:
    Llama = None

try:
    from llama_cpp.llama_speculative import LlamaPromptLookupDecoding
except ImportError:
    LlamaPromptLookupDecoding = None

from ..model_manager import get_model_path
from .base import BackendConfig, register_backend

# モデル一覧の `load_options` で上書きできる読み込み設定
DEFAULT_LOAD_OPTIONS = {
    "n_batch": 256, "n_ubatch": 128,
    # CPU 向けに並べ替えた重みを別に持つので、ファイルを割り当てたままだと、Windows では同じ重みが二重にメモリに残る
    "use_mmap": False,
}


@register_backend("llama.cpp", "llama-cpp-python で GGUF を読み込む（CPU のみ）")
def load_llama_cpp(config: BackendConfig):
    if Llama is None:
        raise SystemExit("llama-cpp-python が必要です。uv sync を実行してください。")
    model_path = str(get_model_path(config.model))
    print(f"[LLM] {Path(model_path).name} / CPU only / threads={config.threads}（読み込み {config.batch_threads or '全部'}） / ctx={config.context}")
    spec = config.spec or {}
    overrides = dict(spec.get("load_options") or {})
    kwargs = {"model_path": model_path, "n_threads": config.threads, "n_ctx": config.context,
              # 指定しないと、llama-cpp-python は入力を読む時に全部の論理 CPU を使う
              "n_threads_batch": config.batch_threads,
              **DEFAULT_LOAD_OPTIONS, **overrides,
              # GPU へのオフロードは常に無効（上書き不可）
              "n_gpu_layers": 0, "verbose": False}
    if spec.get("thinking") is False:
        from .chatml import QuietLlama

        if config.speculative:
            print("[LLM] このモデルは書きかけの文を戻せないので、Prompt Lookup は使いません")
        return QuietLlama(**kwargs)
    if config.speculative and LlamaPromptLookupDecoding is not None:
        # 全トークン分の出力（文脈長 × 語彙の数）を計算して持つので、入力を読む時間とメモリが増える
        try:
            kwargs["draft_model"] = LlamaPromptLookupDecoding(max_ngram_size=2, num_pred_tokens=4)
            kwargs["logits_all"] = True
        except Exception as exc:
            print(f"[LLM] Prompt Lookupを無効化しました: {exc}")
    return Llama(**kwargs)
