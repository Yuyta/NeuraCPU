"""モデル一覧（model_manager.py）の GGUF を、Ollama のモデルとして登録する。

    python -m neuracpu ollama-register --model qwen-3b --name neuracpu-qwen2.5-3b

- ダウンロードはしない。models/ にある GGUF を Ollama の保存先へ写す（`ollama create`）
- すでに同じ名前のモデルがあれば何もしない
- 使う側が読めるよう、標準出力の最後の行に結果を JSON で1行出す:
  {"ok": true, "status": "exists|created|missing_model|ollama_unavailable|failed", "name": "...", "message": "..."}
  終了コードは ok なら 0、それ以外は 1
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Dict, Optional

EXISTS = "exists"
CREATED = "created"
MISSING_MODEL = "missing_model"
OLLAMA_UNAVAILABLE = "ollama_unavailable"
FAILED = "failed"

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
# Ollama のモデル名。- で始まると ollama のオプションとして読まれるので断る
MODEL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,99}$")


def result(ok: bool, status: str, name: str, message: str) -> Dict:
    return {"ok": ok, "status": status, "name": name, "message": message}


def fetch_model_names(ollama_url: str, timeout: float = 5.0) -> set:
    """Ollama にあるモデルの名前。つながらなければ OSError（urllib.error.URLError を含む）"""
    with urllib.request.urlopen(f"{ollama_url.rstrip('/')}/api/tags", timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
    return {str(m.get("name", "")) for m in data.get("models", [])}


def resolve_model(model_key: str) -> Path:
    """モデル一覧のキーから GGUF の場所。無ければ FileNotFoundError（ダウンロードはしない）"""
    from .model_manager import get_model_path

    return get_model_path(model_key, auto_download=False)


def ollama_host(ollama_url: str) -> str:
    """`ollama` コマンドが使う OLLAMA_HOST（http://host:port）"""
    parsed = urllib.parse.urlparse(ollama_url)
    return f"{parsed.scheme}://{parsed.netloc}"


def register(
    model_key: str,
    name: str,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    modelfile_dir: Optional[Path] = None,
    fetch: Callable[[str], set] = fetch_model_names,
    resolve: Callable[[str], Path] = resolve_model,
    run=subprocess.run,
) -> Dict:
    if not MODEL_NAME.match(name):
        return result(False, FAILED, name, "名前は英数字と . _ : / - だけにしてください（先頭は英数字）")
    try:
        names = fetch(ollama_url)
    except (OSError, ValueError) as error:
        return result(False, OLLAMA_UNAVAILABLE, name, f"Ollama につながりません（{ollama_url}）: {error}")
    if name in names or f"{name}:latest" in names:
        return result(True, EXISTS, name, "すでに登録されています")
    try:
        gguf = resolve(model_key)
    except (FileNotFoundError, ValueError) as error:
        return result(
            False,
            MISSING_MODEL,
            name,
            f"モデル '{model_key}' の GGUF がありません（python scripts/download_models.py で取得）: {error}",
        )

    if modelfile_dir is None:
        from .paths import DATA_DIR

        modelfile_dir = DATA_DIR / "ollama"
    modelfile_dir.mkdir(parents=True, exist_ok=True)
    modelfile = modelfile_dir / f"{re.sub(r'[^A-Za-z0-9._-]', '_', name)}.Modelfile"
    modelfile.write_text(f"FROM {Path(gguf).resolve().as_posix()}\n", encoding="utf-8")

    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    env = {**os.environ, "OLLAMA_HOST": ollama_host(ollama_url)}
    try:
        completed = run(
            ["ollama", "create", name, "-f", str(modelfile)],
            capture_output=True,
            text=True,
            timeout=600,
            creationflags=flags,
            env=env,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return result(False, FAILED, name, f"ollama create を実行できません: {error}")
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip().splitlines()[-1:] or [""]
        return result(False, FAILED, name, f"ollama create が失敗しました: {detail[0]}")
    return result(True, CREATED, name, f"{gguf.name} を登録しました")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m neuracpu ollama-register",
        description="モデル一覧の GGUF を Ollama のモデルとして登録する（ダウンロードはしない）",
    )
    parser.add_argument("--model", required=True, help="モデル一覧のキー（例: qwen-3b）")
    parser.add_argument("--name", required=True, help="Ollama に登録する名前")
    parser.add_argument("--ollama-url", default=os.environ.get("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL))
    args = parser.parse_args(argv)
    outcome = register(args.model, args.name, args.ollama_url)
    print(json.dumps(outcome, ensure_ascii=False), flush=True)
    return 0 if outcome["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
