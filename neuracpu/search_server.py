"""NeuraCPU の検索（手元の資料と Web）を、他のアプリへ HTTP で提供する小さなサーバー。

NeuraCPU の仮想環境で動かす（llama-cpp-python と文書の読み込みに NeuraCPU の依存を使う）。
使うアプリ（例: PiCar-X の会話 Agent）が必要な時に自動で起動する。手で動かす時は:

    uv run --project <NeuraCPU の場所> --no-sync python -X utf8 -m neuracpu serve ^
        --port 18765 --instance <使う側の名前> [--profile <設定.toml>] --source <資料>

    （移行期間の互換: .\\.venv\\Scripts\\python.exe search_server.py --port 18765 --source <資料>）

- 索引は <NeuraCPU>/data/search/<使う側の名前>/index.<設定の ID>.npz（--data-dir で場所を変えられる）
- 127.0.0.1 だけで待ち受ける。手元の資料の中身は外へ送らない
- Web 検索は、BRAVE_SEARCH_API_KEY があれば Brave、なければ日本語版 Wikipedia を使う。
  送るのは検索語（利用者の発言から作る）だけ
- LLM は読み込まない。回答は使う側が作る（PiCar-X では同じ GGUF を Ollama で動かす方が速かった）
- 下の HTTP の形と起動の引数が、使う側との約束。変える時は使う側（PiCar-X の
  python/src/neuracpu/client.py）も合わせる

POST /search {"kind": "local" | "web", "query": "...", "max_chars": 700}
  -> {"ok": true, "results": [{"title", "source", "locator", "url", "text"}], "provider": "..."}
GET /health -> {"ok": true, "api": "1.1", "features": ["profile", "serve"], "profile": "<id>",
                "chunks": 25, "web": "wikipedia"}
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
import re
import threading
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List

# 既定の検索プロファイル。最初は PiCar-X の操作マニュアルで決めた値（2026-11-23）。
# 2026-12-08 に NeuraCPU 自身の文書と質問（scripts/search_qa.jsonl、bench_search_profile.py）で
# 測り直し、変えなかった: 根拠に答えが入る数は 250 文字が最も多く（31/38。200・300・700 は 30、
# 400 は 27、500 は 26）、しきい値は答えのある質問とない質問の類似度が重なって（どちらも 0.43〜0.69）
# 選び直しても調整外の質問で良くならなかった。しきい値が外せるのは話題の違う質問だけ。
# 使う側は自分の資料で測り、プロファイルで値を渡す
MIN_DENSE = 0.5
MIN_SPARSE = 11.0
STRONG_DENSE = 0.62
CHUNK_CHARS = 250
CHUNK_OVERLAP = 60
USER_AGENT = "NeuraCPU/0.1 (local assistant)"
# HTTP の約束の版。major は互換性のない変更の時だけ上げる（使う側は major が違えば使わない）。
# 1.0: /health と /search。1.1: /health に api・features・profile を追加
API_VERSION = "1.1"
# /health で知らせる、この NeuraCPU で使える機能。
# profile: --profile を受け付ける。serve: python -m neuracpu serve（--instance・--data-dir）で起動できる
FEATURES = ("profile", "serve")
WIKIPEDIA_API = "https://ja.wikipedia.org/w/api.php"


@dataclass(frozen=True)
class SearchProfile:
    """資料・索引ごとに調整する、検索サーバー起動時の設定。"""

    chunk_chars: int = CHUNK_CHARS
    chunk_overlap: int = CHUNK_OVERLAP
    min_dense: float = MIN_DENSE
    min_sparse: float = MIN_SPARSE
    strong_dense: float = STRONG_DENSE
    # None は従来どおり環境変数で決める（プロファイル省略時との互換性）。
    table_cells: bool | None = None
    # True にすると、索引のチャンクを文（行）の頭から始める（rag_engine._chunk_text の align）
    chunk_align: bool = False

    @property
    def uses_table_cells(self) -> bool:
        if self.table_cells is not None:
            return self.table_cells
        return os.environ.get("NEURACPU_TABLE_CELLS", "0") == "1"

    @property
    def cache_id(self) -> str:
        settings = {
            "chunk_chars": self.chunk_chars,
            "chunk_overlap": self.chunk_overlap,
            "min_dense": self.min_dense,
            "min_sparse": self.min_sparse,
            "strong_dense": self.strong_dense,
            "table_cells": self.uses_table_cells,
        }
        # 足した項目は既定値の時は ID に入れない（既存の索引と /health の profile を変えないため）
        if self.chunk_align:
            settings["chunk_align"] = True
        canonical = json.dumps(settings, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:10]


DEFAULT_SEARCH_PROFILE = SearchProfile()
PROFILE_KEYS = {
    "chunk_chars",
    "chunk_overlap",
    "min_dense",
    "min_sparse",
    "strong_dense",
    "table_cells",
    "chunk_align",
}


def load_search_profile(path: Path) -> SearchProfile:
    """TOML の検索プロファイルを読み、値と組み合わせを検証する。"""
    with path.open("rb") as file:
        values = tomllib.load(file)
    unknown = set(values) - PROFILE_KEYS
    if unknown:
        raise ValueError(f"未対応の設定項目: {', '.join(sorted(unknown))}")

    defaults = {
        "chunk_chars": CHUNK_CHARS,
        "chunk_overlap": CHUNK_OVERLAP,
        "min_dense": MIN_DENSE,
        "min_sparse": MIN_SPARSE,
        "strong_dense": STRONG_DENSE,
    }
    for key, default in defaults.items():
        values.setdefault(key, default)

    for key in ("chunk_chars", "chunk_overlap"):
        if isinstance(values[key], bool) or not isinstance(values[key], int):
            raise ValueError(f"{key} は整数で指定してください")
    if values["chunk_chars"] <= 0:
        raise ValueError("chunk_chars は1以上で指定してください")
    if not 0 <= values["chunk_overlap"] < values["chunk_chars"]:
        raise ValueError("chunk_overlap は0以上、chunk_chars 未満で指定してください")

    for key in ("min_dense", "min_sparse", "strong_dense"):
        value = values[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} は数値で指定してください")
        values[key] = float(value)
    if not all(math.isfinite(values[key]) for key in ("min_dense", "min_sparse", "strong_dense")):
        raise ValueError("検索しきい値には有限の数値を指定してください")
    if not 0 <= values["min_dense"] <= 1:
        raise ValueError("min_dense は0〜1で指定してください")
    if values["min_sparse"] < 0:
        raise ValueError("min_sparse は0以上で指定してください")
    if not values["min_dense"] <= values["strong_dense"] <= 1:
        raise ValueError("strong_dense は min_dense 以上、1以下で指定してください")

    table_cells = values.get(
        "table_cells", os.environ.get("NEURACPU_TABLE_CELLS", "0") == "1"
    )
    if not isinstance(table_cells, bool):
        raise ValueError("table_cells は true または false で指定してください")
    values["table_cells"] = table_cells
    if not isinstance(values.setdefault("chunk_align", False), bool):
        raise ValueError("chunk_align は true または false で指定してください")
    return SearchProfile(**values)


def profile_cache_path(cache_file: Path, profile: SearchProfile) -> Path:
    """同じベース名を使っても、設定の違うプロファイルで索引を分ける。"""
    return cache_file.with_name(f"{cache_file.stem}.{profile.cache_id}{cache_file.suffix}")
# 検索語に要らない、質問の言い回し
QUESTION_TAIL = re.compile(
    r"(について|を|って|は|の)?(ネットで|ウェブで|Webで|web で)?"
    r"(調べて(ください|くれる|ほしい)?|検索して(ください)?|教えて(ください|くれる|ほしい)?|知りたい|"
    r"とは|って何|ってなに|は何|はなに|はどれくらい|はいくつ|はどこ|は誰|はだれ|はいつ)?[?？。!！\s]*$"
)
LEADING_WEB = re.compile(r"^(ネットで|ウェブで|Webで|ちょっと|ねえ|ねぇ)\s*")


def search_terms(query: str) -> str:
    """「富士山の高さは？」→「富士山の高さ」。Wikipedia は文より語の方が当たる。"""
    text = LEADING_WEB.sub("", query.strip())
    text = QUESTION_TAIL.sub("", text).strip()
    return text or query.strip()


# 漢字・カタカナ・英数字のまとまり。ひらがなは助詞や送り仮名として区切りに使う
CONTENT_RUN = re.compile(r"[㐀-鿿゠-ヿー々A-Za-z0-9][㐀-鿿゠-ヿー々A-Za-z0-9.\-_]*")
OKURIGANA = set("いさしっくきけかめみれ")
QUESTION_WORDS = re.compile(r"^(何.*|誰|一番|最も|全部|全体|今|今日|教|調)$")


def content_runs(query: str) -> List[str]:
    """内容の語の並び。送り仮名で切れた1文字（「高さ」の「高」、「作った」の「作」）は外す"""
    text = search_terms(query)
    runs = []
    for match in CONTENT_RUN.finditer(text):
        run = match.group()
        following = text[match.end() : match.end() + 1]
        if QUESTION_WORDS.match(run) or (len(run) == 1 and following in OKURIGANA):
            continue
        runs.append(run)
    return runs


def keywords(query: str) -> str:
    """「将棋の駒は全部で何枚？」→「将棋 駒」。Wikipedia の検索は語を並べた方が目的の記事に当たる"""
    return " ".join(content_runs(query)) or search_terms(query)


def title_candidates(query: str) -> List[str]:
    """記事の題名の候補。助詞「の」でつないだ先頭の名詞句（「将棋の駒」）と、一番長い語"""
    text = search_terms(query)
    candidates = []
    head = re.match(r"^(.+?)(?:[はがをにでともへや]|について|って)", text)
    if head and len(head.group(1)) >= 2:
        candidates.append(head.group(1).strip())
    runs = sorted(content_runs(query), key=len, reverse=True)
    if runs and len(runs[0]) >= 2:
        candidates.append(runs[0])
    return list(dict.fromkeys(candidates))[:2] or [text]


def best_passages(tokens_of, query: str, text: str, max_chars: int, keep_lead: bool = True) -> str:
    """長い本文から、検索語と重なる段落とその直後の段落を選ぶ。LLM の読む量（待ち時間）を減らすため。

    表や箇条書きは「見出しの行 → 答えの行」と続くことが多いので、当たった行の次の行も残す。
    """
    paragraphs = join_headings(
        [p.strip() for p in re.split(r"\n+|(?<=。)", text) if len(p.strip()) >= 2]
    )
    if sum(len(p) for p in paragraphs) <= max_chars:
        return "\n".join(paragraphs)
    query_tokens = set(tokens_of(query))
    scored = []
    for index, paragraph in enumerate(paragraphs):
        overlap = len(query_tokens.intersection(tokens_of(paragraph)))
        if overlap:
            scored.append((overlap / math.sqrt(len(paragraph) + 20), -index))
    chosen, used = set(), 0

    def take(index: int) -> bool:
        nonlocal used
        if index in chosen or index >= len(paragraphs):
            return True
        if used + len(paragraphs[index]) > max_chars:
            return False
        chosen.add(index)
        used += len(paragraphs[index])
        return True

    # 冒頭は定義が多い（Wikipedia など）。少しだけ超えても入れる
    if keep_lead and paragraphs and len(paragraphs[0]) <= max_chars * 0.4:
        take(0)
    for _, neg_index in sorted(scored, reverse=True):
        if take(-neg_index):
            take(-neg_index + 1)
    if not chosen:  # 重なる語がなければ先頭から
        for index in range(len(paragraphs)):
            if not take(index):
                break
    return "\n".join(paragraphs[index] for index in sorted(chosen))


HEADING = re.compile(r"^#{1,6}\s*")


def join_headings(paragraphs: List[str]) -> List[str]:
    """Markdown の見出しの行を、続く本文と1つにする。本文のない最後の見出しは捨てる。

    見出しだけが根拠に残ると、LLM は「資料に記載されています」としか答えられなかった
    （「## 統合GUI（ランチャー）でできること」だけが残り、本文は次の箇所に切れていた）
    """
    joined: List[str] = []
    pending = ""
    for paragraph in paragraphs:
        if HEADING.match(paragraph):
            pending = HEADING.sub("", paragraph)
            continue
        joined.append(f"{pending}: {paragraph}" if pending else paragraph)
        pending = ""
    return joined


def line_range(result: Dict) -> str:
    """NeuraCPU の位置 "manual.html:181-204" を "181-204行" にする（出典の名前と重ねない）"""
    locator = str(result.get("locator", ""))
    name = Path(str(result.get("path", ""))).name
    if name and locator.startswith(f"{name}:"):
        locator = locator[len(name) + 1 :]
    return f"{locator}行" if re.fullmatch(r"\d+(-\d+)?", locator) else locator


def is_relevant(result: Dict, profile: SearchProfile = DEFAULT_SEARCH_PROFILE) -> bool:
    dense = float(result.get("dense_score", 0.0))
    sparse = float(result.get("sparse_score", 0.0))
    return dense >= profile.strong_dense or (
        dense >= profile.min_dense and sparse >= profile.min_sparse
    )


def select_evidence(tokens_of, query: str, texts: List[str], max_chars: int) -> List[tuple]:
    """検索の上位から順に、残りの量を等分して要点を抜き出す。(順位, 抜き出した文) を返す。"""
    picked, remaining = [], max_chars
    seen = set()
    for rank, text in enumerate(texts):
        # 一番よく合う箇所には半分を渡す（等分だと答えの行が入りきらないことがあった）
        share = remaining // 2 if rank == 0 and len(texts) > 2 else remaining // (len(texts) - rank)
        if share < 60:
            break
        # 索引の箇所は前後が重なるので、前の箇所で渡した行は渡さない（同じ文が2回入っていた）
        lines = [line for line in text.splitlines() if line.strip() not in seen]
        part = best_passages(tokens_of, query, "\n".join(lines), share, keep_lead=False)
        seen.update(
            line.strip() for line in lines if line.strip() and HEADING.sub("", line.strip()) in part
        )
        if len(part) < 20:
            continue
        picked.append((rank, part))
        remaining -= len(part)
    return picked


class Wikipedia:
    """日本語版 Wikipedia。API の利用の決まりに合わせ、1秒に1回までにし、同じ質問は覚えておく"""

    name = "wikipedia"
    MIN_INTERVAL_SEC = 1.0
    CACHE_SIZE = 128
    BACKOFF_SEC = 120.0

    def __init__(self, timeout: float = 6.0, clock=time.monotonic, sleep=time.sleep):
        self.timeout = timeout
        self._clock = clock
        self._sleep = sleep
        self._last = 0.0
        self._blocked_until = 0.0
        self._lock = threading.Lock()
        self._cache: "OrderedDict[str, List[Dict]]" = OrderedDict()

    def _get(self, params: Dict) -> Dict:
        url = f"{WIKIPEDIA_API}?{urllib.parse.urlencode({**params, 'format': 'json'})}"
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with self._lock:
            if self._clock() < self._blocked_until:
                raise RuntimeError("Wikipedia の利用の上限に達したので、しばらく待っています")
            wait = self._last + self.MIN_INTERVAL_SEC - self._clock()
            if wait > 0:
                self._sleep(wait)
            self._last = self._clock()
        try:
            return self._fetch(request)
        except urllib.error.HTTPError as error:
            if error.code == 429:
                # 続けて頼むと止められる時間が延びるので、しばらく問い合わせない
                self._blocked_until = self._clock() + self.BACKOFF_SEC
            raise

    def _fetch(self, request) -> Dict:
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read(2_000_000).decode("utf-8"))

    def _pages(self, titles: List[str]) -> List[Dict]:
        """記事の本文を取る。転送（「エベレスト」→「エベレスト山」など）もたどる"""
        data = self._get(
            {
                "action": "query",
                "prop": "extracts|info",
                "explaintext": 1,
                "exsectionformat": "plain",
                "exchars": 6000,
                "inprop": "url",
                "redirects": 1,
                "titles": "|".join(titles),
            }
        ).get("query", {})
        results = []
        for page in data.get("pages", {}).values():
            if page.get("extract") and "missing" not in page:
                results.append(
                    {
                        "title": page.get("title", ""),
                        "source": "Wikipedia",
                        "locator": "",
                        "url": page.get("fullurl", ""),
                        "text": page["extract"],
                    }
                )
        # 頼んだ順に並べる（API は順を保たない）。表記の正規化と転送の先もたどる
        renamed = {}
        for item in data.get("normalized", []) + data.get("redirects", []):
            renamed[item.get("from")] = item.get("to")

        def final(title):
            for _ in range(3):
                title = renamed.get(title, title)
            return title

        order = {final(title): index for index, title in enumerate(titles)}
        return sorted(results, key=lambda r: order.get(r["title"], len(titles)))

    def search(self, query: str, count: int = 2) -> List[Dict]:
        key = search_terms(query)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        # 全文検索の1位（「日本で一番長い川」→「信濃川」）と、題名で引いた記事（「東京タワー」）の
        # 2つを使う。問い合わせは検索と本文の2回にまとめる（Wikipedia の上限に当たりにくくする）
        found = self._get(
            {
                "action": "query",
                "list": "search",
                "srsearch": search_terms(query),
                "srlimit": count,
                "srprop": "",
            }
        )
        hits = [item["title"] for item in found.get("query", {}).get("search", [])]
        titles = list(dict.fromkeys(hits[:1] + title_candidates(query)[:1] + hits[1:]))[:count]
        results = self._pages(titles) if titles else []
        self._cache[key] = results
        if len(self._cache) > self.CACHE_SIZE:
            self._cache.popitem(last=False)
        return results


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
    1行につながり、LLM が答えの行を読み違えた（2026-11-25、PiCar-X の操作マニュアル）。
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
        self.rag = LocalRAGEngine(embedding_threads=threads, cache_file=cache_file,
                                  embedding_model_key=embedding_model_key)
        # 既定の700文字より細かく切ると、1つの資料から多くの箇所を拾える（NeuraCPU は1資料2件まで）
        # 変更検知の再索引も同じ大きさで切るよう、索引の関数を差し替える
        self.rag.index_roots = functools.partial(
            self.rag.index_roots,
            chunk_size=profile.chunk_chars,
            chunk_overlap=profile.chunk_overlap,
            chunk_align=profile.chunk_align,
        )
        self.lock = threading.Lock()
        started = time.perf_counter()
        if self.sources:
            self.rag.index_roots(self.sources)
        self.index_seconds = time.perf_counter() - started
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
        help="使う側の名前（例: picarx）。索引を <data-dir>/search/<名前>/ に分けて置く",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="実行データの置き場所（既定は NeuraCPU の data/）",
    )
    parser.add_argument(
        "--cache-file",
        default=None,
        help="索引の場所を直接決める（移行期間の互換。指定すると --instance と --data-dir は使わない）",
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
    """索引の保存先。--cache-file があれば従来どおり、なければ使う側ごと・設定ごとに分ける"""
    profile = args.search_profile
    if args.cache_file:
        cache = Path(args.cache_file)
        return profile_cache_path(cache, profile) if args.profile else cache
    from .paths import DATA_DIR

    root = Path(args.data_dir) if args.data_dir else DATA_DIR
    return profile_cache_path(root / "search" / args.instance / "index.npz", profile)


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
