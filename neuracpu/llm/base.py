"""LLM バックエンドの共通の形と登録簿。

新しい推論エンジン（別の llama.cpp ビルド、Ollama、将来の CPU ランタイムなど）を足す時は、
`ChatModel` の3つのメソッドを持つオブジェクトを返す関数を `@register_backend("名前")` で登録します。
CLI の `--backend` の選択肢とモデル一覧の `backend` 項目は、この登録簿から決まります。
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Protocol, runtime_checkable


@runtime_checkable
class ChatModel(Protocol):
    """llama-cpp-python の `Llama` と同じ呼び出し方をする生成モデル。

    - `create_chat_completion(messages=..., max_tokens=..., temperature=..., stream=True, ...)` は
      OpenAI 形式のチャンク `{"choices": [{"delta": {"content": "..."}}]}` を順に返す。
    - `tokenize(text: bytes, add_bos=False)` はトークン列を返す（速度表示にだけ使う。失敗してもよい）。
    - `close()` は資源を解放する。
    """

    def create_chat_completion(self, **kwargs: Any) -> Iterator[Dict[str, Any]]: ...

    def tokenize(self, text: bytes, add_bos: bool = False) -> List[int]: ...

    def close(self) -> None: ...


@dataclass
class BackendConfig:
    """バックエンドへ渡す読み込み設定。

    `model` はモデルキー（`model_manager.MODEL_CATALOG`）か、バックエンドが解釈できる値
    （GGUF のパスやサーバー上のモデル名）。`spec` はモデル一覧の項目（無ければ None）。
    `options` は CLI の引数など、バックエンド固有の設定。
    """

    model: str
    threads: int
    context: int
    speculative: bool = False
    spec: Optional[Dict[str, Any]] = None
    options: Dict[str, Any] = field(default_factory=dict)
    batch_threads: Optional[int] = None  # 入力を読む時のスレッド数。None ならバックエンドの既定


BackendFactory = Callable[[BackendConfig], ChatModel]
ArgumentAdder = Callable[[argparse.ArgumentParser], None]


@dataclass
class BackendInfo:
    name: str
    factory: BackendFactory
    description: str = ""
    add_arguments: Optional[ArgumentAdder] = None


_BACKENDS: Dict[str, BackendInfo] = {}


def register_backend(name: str, description: str = "",
                     add_arguments: Optional[ArgumentAdder] = None):
    """バックエンドを登録するデコレーター。同じ名前は後から登録したものが勝つ。"""

    def decorator(factory: BackendFactory) -> BackendFactory:
        _BACKENDS[name] = BackendInfo(name, factory, description, add_arguments)
        return factory

    return decorator


def available_backends() -> List[str]:
    return list(_BACKENDS)


def get_backend(name: str) -> BackendInfo:
    try:
        return _BACKENDS[name]
    except KeyError:
        raise ValueError(f"未知のバックエンドです: {name}. 利用可能: {available_backends()}") from None


def add_backend_arguments(parser: argparse.ArgumentParser) -> None:
    """各バックエンドの固有オプション（例: --bitnet-root）を CLI に加える。"""
    for info in _BACKENDS.values():
        if info.add_arguments:
            info.add_arguments(parser)


def load_chat_model(backend: str, config: BackendConfig) -> ChatModel:
    return get_backend(backend).factory(config)
