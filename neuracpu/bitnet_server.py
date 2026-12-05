"""Optional BitNet.cpp backend using its local llama.cpp-compatible HTTP server."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterator, Optional


class BitNetServerClient:
    def __init__(self, repo_path: str | Path, model_path: str | Path, threads: int = 4,
                 context: int = 4096, port: int = 18080):
        self.repo_path = Path(repo_path).expanduser().resolve()
        self.model_path = Path(model_path).expanduser().resolve()
        if not self.repo_path.is_dir():
            raise FileNotFoundError("BitNet.cppリポジトリがありません。READMEのCPUセットアップ手順を参照してください。")
        if not self.model_path.is_file():
            raise FileNotFoundError(f"BitNet I2_Sモデルがありません: {self.model_path}")
        binary = self.repo_path / "build" / "bin" / "Release" / "llama-server.exe"
        if not binary.exists():
            binary = self.repo_path / "build" / "bin" / "llama-server.exe"
        if not binary.exists():
            binary = self.repo_path / "build" / "bin" / "llama-server"
        if not binary.exists():
            raise FileNotFoundError(f"BitNet CPUサーバーが見つかりません: {binary}。BitNet.cppをビルドしてください。")
        self.base_url = f"http://127.0.0.1:{int(port)}"
        self._log_handle = None
        log_path = self.repo_path / "logs" / "neuracpu-server.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_handle = log_path.open("ab")
        command = [str(binary), "-m", str(self.model_path), "-c", str(context), "-t", str(threads),
                   "-n", "768", "-ngl", "0", "--temp", "0.55", "--host", "127.0.0.1",
                   "--port", str(port), "-cb"]
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        try:
            self.process = subprocess.Popen(command, cwd=self.repo_path, stdout=self._log_handle,
                                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                            creationflags=flags)
        except OSError:
            self._log_handle.close()
            raise
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"BitNetサーバーが起動直後に終了しました。ログ: {log_path}")
            try:
                self._get("/health", timeout=1.0)
                print(f"[LLM] BitNet.cpp CPUサーバー起動: {self.base_url}")
                return
            except Exception:
                time.sleep(0.5)
        self.close()
        raise TimeoutError(f"BitNetサーバーの起動タイムアウト。ログ: {log_path}")

    def _get(self, path: str, timeout: float = 10.0):
        request = urllib.request.Request(self.base_url + path)
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()

    def create_chat_completion(self, **kwargs) -> Iterator[Dict[str, Any]]:
        payload = {key: kwargs[key] for key in ("messages", "max_tokens", "temperature", "stream",
                                                "frequency_penalty", "presence_penalty") if key in kwargs}
        payload.setdefault("model", "bitnet-local")
        payload["stream"] = True
        request = urllib.request.Request(
            self.base_url + "/v1/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            response = urllib.request.urlopen(request, timeout=300)
        except urllib.error.URLError as exc:
            raise RuntimeError(f"BitNetサーバーへの接続に失敗しました: {exc}") from exc
        with response:
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    event = json.loads(data)
                except ValueError:
                    continue
                yield event

    def tokenize(self, text: bytes, add_bos: bool = False):
        payload = json.dumps({"content": text.decode("utf-8", errors="replace"), "add_special": add_bos}).encode()
        request = urllib.request.Request(self.base_url + "/tokenize", data=payload,
                                         headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=15) as response:
            value = json.loads(response.read().decode("utf-8"))
        return value.get("tokens", [])

    def close(self):
        process = getattr(self, "process", None)
        if process and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
        handle = getattr(self, "_log_handle", None)
        if handle and not handle.closed:
            handle.close()

