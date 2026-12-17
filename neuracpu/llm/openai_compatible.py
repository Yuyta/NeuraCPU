"""任意のバックエンド: 手元で動く OpenAI 互換サーバー（llama-server、Ollama、LM Studio など）。

llama-cpp-python がまだ対応していない新しいモデルでも、最新の llama.cpp の `llama-server` や
Ollama で動かせれば、この形で NeuraCPU の検索・引用・タスクをそのまま使えます。
資料を外へ送らないため、接続先は loopback に限ります。
"""
from __future__ import annotations

import argparse
import os
from typing import Any, Dict, Iterator, List

from .base import BackendConfig, register_backend
from .http_stream import require_loopback, stream_chat_completions

DEFAULT_SERVER_URL = "http://127.0.0.1:8080/v1"
_PASS_THROUGH = ("messages", "max_tokens", "temperature", "top_p", "top_k", "min_p", "stop", "seed",
                 "frequency_penalty", "presence_penalty", "repeat_penalty",
                 # 答えの前に長い思考を書くモデルで、思考を切る値（モデル一覧の generation に書く）
                 "reasoning_effort")


class OpenAICompatibleClient:
    def __init__(self, base_url: str, model: str, api_key: str | None = None, timeout: float = 300):
        self.base_url = require_loopback(base_url)
        self.model = model
        self.timeout = timeout
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    def create_chat_completion(self, **kwargs: Any) -> Iterator[Dict[str, Any]]:
        payload = {key: kwargs[key] for key in _PASS_THROUGH if key in kwargs}
        payload["model"] = self.model
        payload["stream"] = True
        yield from stream_chat_completions(self.base_url + "/chat/completions", payload,
                                           timeout=self.timeout, headers=self._headers,
                                           connect_error=f"LLMサーバー ({self.base_url}) への接続に失敗しました")

    def tokenize(self, text: bytes, add_bos: bool = False) -> List[int]:
        # OpenAI 互換 API には共通のトークン化が無い。呼び出し側は文字数からの概算に切り替える。
        raise NotImplementedError("このバックエンドはトークン化を提供しません")

    def close(self) -> None:
        pass


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--server-url", default=os.environ.get("NEURACPU_SERVER_URL"),
                        help=f"openai-compatible バックエンドの接続先 (loopbackのみ、既定 {DEFAULT_SERVER_URL})")


@register_backend("openai-compatible", "手元の OpenAI 互換サーバーへ接続する（loopback のみ）", _add_arguments)
def load_openai_compatible(config: BackendConfig):
    spec = config.spec or {}
    url = config.options.get("server_url") or spec.get("server_url") or DEFAULT_SERVER_URL
    model = spec.get("server_model") or config.model
    client = OpenAICompatibleClient(url, model, api_key=os.environ.get("NEURACPU_SERVER_API_KEY"))
    print(f"[LLM] {model} / OpenAI互換サーバー {client.base_url}")
    return client
