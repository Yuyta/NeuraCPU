"""任意のバックエンド: Microsoft BitNet.cpp の CPU サーバー（`neuracpu/bitnet_server.py`）。"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from .base import BackendConfig, register_backend


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--bitnet-root", default=os.environ.get("NEURACPU_BITNET_ROOT"), help="BitNet.cppのビルド済みリポジトリ")
    parser.add_argument("--bitnet-model", default=os.environ.get("NEURACPU_BITNET_MODEL"), help="BitNet I2_S GGUFモデル")
    parser.add_argument("--bitnet-port", type=int, default=18080, help="BitNet専用loopbackサーバーポート")


@register_backend("bitnet", "BitNet.cpp の llama-server を loopback で起動する", _add_arguments)
def load_bitnet(config: BackendConfig):
    from ..bitnet_server import BitNetServerClient  # bitnet_server も llm を読むので、循環しないよう遅らせる

    spec = config.spec or {}
    bitnet_root = config.options.get("bitnet_root") or spec.get("bitnet_root")
    bitnet_model = config.options.get("bitnet_model") or spec.get("path")
    port = config.options.get("bitnet_port") or spec.get("port") or 18080
    if not bitnet_root:
        raise ValueError("BitNetには --bitnet-root または NEURACPU_BITNET_ROOT が必要です")
    model_path = bitnet_model or str(Path(bitnet_root) / "models" / "BitNet-b1.58-2B-4T" / "ggml-model-i2_s.gguf")
    return BitNetServerClient(bitnet_root, model_path, config.threads, config.context, port)
