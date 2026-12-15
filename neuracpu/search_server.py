"""NeuraCPU の検索（手元の資料と Web）を、他のアプリへ HTTP で提供する小さなサーバー。

NeuraCPU の仮想環境で動かす（llama-cpp-python と文書の読み込みに NeuraCPU の依存を使う）。
使うアプリ（会話アプリなど）が必要な時に自動で起動する。手で動かす時は:

    uv run --project <NeuraCPU の場所> --no-sync python -X utf8 -m neuracpu serve ^
        --port 18765 --instance <使う側の名前> [--profile <設定.toml>] --source <資料>

- 索引は <NeuraCPU>/data/search/<使う側の名前>/index.<設定の ID>.npz（--data-dir で場所を変えられる）
- 127.0.0.1 だけで待ち受ける。手元の資料の中身は外へ送らない
- Web 検索は、BRAVE_SEARCH_API_KEY があれば Brave、なければ日本語版 Wikipedia を使う。
  送るのは検索語（利用者の発言から作る）だけ
- LLM は読み込まない。回答は使う側が作る
- 下の HTTP の形と起動の引数が、使う側との約束（SPEC.md「4.3」）。互換性のない変更をしない

POST /search {"kind": "local" | "web", "query": "...", "max_chars": 700}
  -> {"ok": true, "results": [{"title", "source", "locator", "url", "text"}], "provider": "..."}
GET /health -> {"ok": true, "api": "1.1", "features": ["profile", "serve"], "profile": "<id>",
                "chunks": 25, "web": "wikipedia"}
"""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
import tomllib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List

from .passages import best_passages, line_range, select_evidence
from .search_profile import (
    DEFAULT_SEARCH_PROFILE,
    SearchProfile,
    is_relevant,
    load_search_profile,
    profile_cache_path,
)
from .wikipedia import Wikipedia

# HTTP の約束の版。major は互換性のない変更の時だけ上げる（使う側は major が違えば使わない）。
# 1.0: /health と /search。1.1: /health に api・features・profile を追加
API_VERSION = "1.1"
# /health で知らせる、この NeuraCPU で使える機能。
# profile: --profile を受け付ける。serve: python -m neuracpu serve（--instance・--data-dir）で起動できる
FEATURES = ("profile", "serve")


class Brave:
    name = "brave"

    def __init__(self):
        from .web_search import WebSearch

        self.web = WebSearch(max_pages=2)

    def search(self, query: str, count: int = 3) -> List[Dict]:
        results = []
        for item in self.web.search(query, count=count, fetch_pages=True):
            results.append(
                {
                    "title": item.get("title", ""),
                    "source": "Web",
                    "locator": item.get("published") or "",
                    "url": item.get("url", ""),
                    "text": item.get("text") or item.get("description", ""),
                }
            )
        return results


CELL_SEPARATOR = " ｜ "


def keep_table_cells(document_sources) -> None:
    """NeuraCPU の HTML の読み取りで、表のセルと見出しの区切りを残す。

    区切りがないと、マニュアルの表の「Control Center を開く」と「cd python の後に…」が
    1行につながり、LLM が答えの行を読み違えた（2026-11-25）。
    document_sources.py は変えず、このサーバーの中だけで差し替える。
    """
    parser = document_sources._TextHTMLParser
    if getattr(parser, "_neuracpu_cells", False):
        return
    original = parser.handle_starttag

    def handle_starttag(self, tag, attrs):
        name = tag.lower()
        if not self.skip_depth:
            if name in ("td", "th"):
                self.parts.append(CELL_SEPARATOR)
            elif name in ("h4", "h5", "h6", "dt", "dd", "table", "dl"):
                self.parts.append("\n")
        original(self, tag, attrs)

    parser.handle_starttag = handle_starttag
    parser._neuracpu_cells = True


class Service:
    def __init__(
        self,
        sources: List[Path],
        cache_file: Path,
        threads: int,
        profile: SearchProfile = DEFAULT_SEARCH_PROFILE,
        embedding_model_key: str = "bge-m3",
    ):
        # 重い依存（numpy・llama-cpp-python）はここで読む。テストや他のアプリが関数だけを使えるように
        from . import document_sources
        from .rag_engine import LocalRAGEngine, _tokens

        # 表のセルの区切りを残すと、根拠に答えを含む割合が 24/26 → 23/26 に下がったので既定では使わない
        if profile.uses_table_cells:
            keep_table_cells(document_sources)

        self.profile = profile
        self.tokens = _tokens
        self.sources = [path for path in sources if path.exists()]
        # CLI の700文字より細かく切ると、1つの資料から多くの箇所を拾える（検索は1資料2件まで）
        self.rag = LocalRAGEngine(embedding_threads=threads, cache_file=cache_file,
                                  embedding_model_key=embedding_model_key,
                                  chunk_size=profile.chunk_chars,
                                  chunk_overlap=profile.chunk_overlap,
                                  chunk_align=profile.chunk_align)
        self.lock = threading.Lock()
        started = time.perf_counter()
        if self.sources:
            self.rag.index_roots(self.sources)
        self.index_seconds = time.perf_counter() - started
        # /health に答える前にモデルを読み込む。CPU が混んでいる時、最初の検索だけが使う側の
        # 待ち時間を超えることがあった（2026-12-13）
        self.rag.warm_up()
        self.web = Brave() if os.environ.get("BRAVE_SEARCH_API_KEY") else Wikipedia()

    def search_local(self, query: str, max_chars: int, top_k: int) -> List[Dict]:
        with self.lock:
            if self.sources:
                self.rag.refresh_if_changed(self.sources, interval_seconds=30)
            results = self.rag.search(query, top_k=top_k, candidate_k=40)
        # 一番よく合う箇所でも弱ければ、資料には答えがないとみなす（Agent は Web を調べる）
        if results and not is_relevant(results[0], self.profile):
            return []
        picked = select_evidence(self.tokens, query, [r["text"] for r in results], max_chars)
        items = []
        for rank, text in picked:
            result = results[rank]
            items.append(
                {
                    "title": Path(result["path"]).name,
                    "source": Path(result["path"]).name,
                    "locator": line_range(result),
                    "url": "",
                    "text": text,
                    "score": round(float(result.get("score", 0.0)), 4),
                    "sparse": round(float(result.get("sparse_score", 0.0)), 3),
                    "dense": round(float(result.get("dense_score", 0.0)), 3),
                }
            )
        return items

    def search_web(self, query: str, max_chars: int) -> List[Dict]:
        results = self.web.search(query)
        items, budget = [], max_chars
        for result in results:
            if budget < 120:
                break
            share = budget if len(results) == 1 else max(160, budget // 2)
            text = best_passages(self.tokens, query, result["text"], share)
            items.append({**result, "text": text})
            budget -= len(text)
        return items


def health_payload(service) -> Dict:
    """GET /health の応答。項目は足すだけにし、消したり意味を変えたりしない"""
    return {
        "ok": True,
        "api": API_VERSION,
        "features": list(FEATURES),
        # 実際に使っている検索設定の ID（索引キャッシュの名前と同じ）。同じ値なら同じ設定
        "profile": service.profile.cache_id,
        "chunks": len(service.rag.chunks),
        "sources": [p.name for p in service.sources],
        "web": service.web.name,
        "index_seconds": round(service.index_seconds, 1),
    }


def make_handler(service: Service):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _send(self, status: int, payload: Dict):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != "/health":
                return self._send(404, {"ok": False})
            self._send(200, health_payload(service))

        def do_POST(self):
            if self.path != "/search":
                return self._send(404, {"ok": False})
            try:
                length = min(int(self.headers.get("Content-Length", "0")), 64_000)
                request = json.loads(self.rfile.read(length).decode("utf-8"))
                query = str(request.get("query", "")).strip()[:500]
                max_chars = max(200, min(4000, int(request.get("max_chars", 700))))
                started = time.perf_counter()
                if request.get("kind") == "web":
                    results, provider = service.search_web(query, max_chars), service.web.name
                else:
                    top_k = max(1, min(8, int(request.get("top_k", 3))))
                    results, provider = service.search_local(query, max_chars, top_k), "local"
                self._send(
                    200,
                    {
                        "ok": True,
                        "provider": provider,
                        "results": results,
                        "ms": round((time.perf_counter() - started) * 1000, 1),
                    },
                )
            except Exception as error:  # 検索の失敗で会話を止めない。理由は返す
                self._send(200, {"ok": False, "error": f"{type(error).__name__}: {error}"})

    return Handler


# 使う側の名前。フォルダ名に使う（Windows は大文字と小文字を区別しないので小文字だけ）
INSTANCE_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
# 依存が入っていない時に出す文言。使う側はこの文言で「uv sync してください」と案内できる
MISSING_DEPENDENCY = "NeuraCPU の依存が入っていません"
REQUIRED_MODULES = ("numpy", "llama_cpp", "psutil")
OWNER_CHECK_SEC = 2.0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m neuracpu serve",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--source", action="append", default=[])
    parser.add_argument(
        "--instance",
        default="default",
        help="使う側の名前（例: my-app）。索引を <data-dir>/search/<名前>/ に分けて置く",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="実行データの置き場所（既定は NeuraCPU の data/）",
    )
    parser.add_argument(
        "--profile",
        type=Path,
        default=None,
        help="検索設定を記述したTOMLファイル（省略時は現行の既定値）",
    )
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--owner-pid",
        type=int,
        default=None,
        help="このプロセスが終わったら検索サーバーも止まる（使う側が落ちてもポートを掴み続けないため）",
    )
    args = parser.parse_args(argv)
    if not INSTANCE_NAME.match(args.instance):
        parser.error("--instance は小文字の英数字・_・- の40文字までにしてください（先頭は英数字）")
    try:
        args.search_profile = (
            load_search_profile(args.profile) if args.profile else DEFAULT_SEARCH_PROFILE
        )
    except (OSError, tomllib.TOMLDecodeError, ValueError) as error:
        parser.error(f"検索プロファイルを読み込めません: {error}")
    return args


def index_cache_path(args) -> Path:
    """索引の保存先。使う側ごと・設定ごとに分ける"""
    from .paths import DATA_DIR

    root = Path(args.data_dir) if args.data_dir else DATA_DIR
    return profile_cache_path(root / "search" / args.instance / "index.npz", args.search_profile)


def missing_dependencies(find_spec=None) -> List[str]:
    """検索サーバーに要る、入っていないモジュール（重い読み込みはしない）"""
    import importlib.util

    find_spec = find_spec or importlib.util.find_spec
    return [name for name in REQUIRED_MODULES if find_spec(name) is None]


def watch_owner(owner_pid: int, stop, interval: float = OWNER_CHECK_SEC, alive=None) -> threading.Thread:
    """owner_pid のプロセスが終わったら stop() を呼ぶ見張り（背景のスレッド）。

    uv run 経由で起動すると、使う側が uv だけを止めた時に、このプロセスが残ってポートを掴み続けた
    （2026-12-07 に Windows で確認）。使う側が落ちた時も同じなので、使う側の終わりを見て自分で止まる。
    """
    if alive is None:
        import psutil

        alive = psutil.pid_exists

    def run():
        while alive(owner_pid):
            time.sleep(interval)
        print(f"[neuracpu] owner {owner_pid} ended; stopping", flush=True)
        stop()

    thread = threading.Thread(target=run, name="owner-watch", daemon=True)
    thread.start()
    return thread


def use_utf8_output() -> None:
    """記録（標準出力・標準エラー）を、使う側が読める UTF-8 にする"""
    import sys

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def main(argv=None):
    import sys

    use_utf8_output()
    args = parse_args(argv)
    missing = missing_dependencies()
    if missing:
        print(
            f"[neuracpu] error: {MISSING_DEPENDENCY}（{', '.join(missing)}）。"
            "NeuraCPU のフォルダで uv sync を実行してください",
            file=sys.stderr,
            flush=True,
        )
        raise SystemExit(3)
    profile = args.search_profile
    cache = index_cache_path(args)
    cache.parent.mkdir(parents=True, exist_ok=True)
    service = Service([Path(s) for s in args.source], cache, args.threads, profile)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(service))
    if args.owner_pid:
        watch_owner(args.owner_pid, server.shutdown)
    print(
        f"[neuracpu] ready on 127.0.0.1:{args.port} chunks={len(service.rag.chunks)} "
        f"web={service.web.name} instance={args.instance} profile={profile.cache_id} "
        f"cache={cache}",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
