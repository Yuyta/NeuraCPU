"""ローカルの OpenAI 互換サーバー（llama-server など）とのやり取り。"""
from __future__ import annotations

import ipaddress
import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, Iterator


def stream_chat_completions(url: str, payload: Dict[str, Any], *, timeout: float = 300,
                            connect_error: str = "サーバーへの接続に失敗しました",
                            headers: Dict[str, str] | None = None) -> Iterator[Dict[str, Any]]:
    """`/v1/chat/completions` に stream=True で送り、Server-Sent Events を1件ずつ返す。"""
    request = urllib.request.Request(
        url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})}, method="POST")
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.URLError as exc:
        raise RuntimeError(f"{connect_error}: {exc}") from exc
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


def require_loopback(url: str) -> str:
    """手元の資料を外へ送らないため、接続先は loopback（127.0.0.1 / localhost / ::1）に限る。"""
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in {"http", "https"} or not host:
        raise ValueError(f"サーバーの URL が不正です: {url}")
    if host == "localhost":
        return url.rstrip("/")
    try:
        if ipaddress.ip_address(host).is_loopback:
            return url.rstrip("/")
    except ValueError:
        pass
    raise ValueError(f"LLM サーバーは loopback のみ許可しています（資料を外へ送らないため）: {url}")
