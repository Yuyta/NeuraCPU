"""推論バックエンドの層。読み込むと組み込みのバックエンドが登録される。

組み込み: `llama.cpp`（既定）、`bitnet`、`openai-compatible`。
"""
from .base import (BackendConfig, BackendInfo, ChatModel, add_backend_arguments, available_backends,
                   get_backend, load_chat_model, register_backend)
from . import llama_cpp_backend, bitnet_backend, openai_compatible  # noqa: F401  (登録のため)

__all__ = ["BackendConfig", "BackendInfo", "ChatModel", "add_backend_arguments", "available_backends",
           "get_backend", "load_chat_model", "register_backend", "resolve_backend"]


def resolve_backend(model: str, requested: str | None = None) -> str:
    """使うバックエンドを決める: 明示の指定 > モデル一覧の `backend` > `llama.cpp`。"""
    if requested:
        return requested
    from ..model_manager import get_model_spec

    spec = get_model_spec(model) or {}
    return spec.get("backend") or "llama.cpp"
