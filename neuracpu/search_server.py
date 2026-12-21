"""NeuraCPU の検索（手元の資料と Web）を、他のアプリへ HTTP で提供する小さなサーバー。

NeuraCPU の仮想環境で動かす（llama-cpp-python と文書の読み込みに NeuraCPU の依存を使う）。
使うアプリ（会話アプリなど）が必要な時に自動で起動する。手で動かす時は:

    uv run --project <NeuraCPU の場所> --no-sync python -X utf8 -m neuracpu serve ^
        --port 18765 --instance <使う側の名前> [--profile <設定.toml>] --source <資料>

- 索引は <NeuraCPU>/data/search/<使う側の名前>/index.<設定の ID>.npz（--data-dir で場所を変えられる）
- 127.0.0.1 だけで待ち受ける。手元の資料の中身は外へ送らない
- Web 検索は、BRAVE_SEARCH_API_KEY があれば Brave、なければ日本語版 Wikipedia を使う。
  要求の web_sources で、天気・為替・はてなブックマークも選べる。送るのは検索語（利用者の発言から作る）だけ
- LLM は読み込まない。回答は使う側が作る
- 下の HTTP の形と起動の引数が、使う側との約束（SPEC.md「4.3」）。互換性のない変更をしない

POST /search {"kind": "local" | "web", "query": "...", "max_chars": 700}
  -> {"ok": true, "results": [{"title", "source", "locator", "url", "text"}], "provider": "..."}
POST /search {"kind": "combine", "query": "...", "max_chars": 900, "web_sources": ["wikipedia", "hatena"]}
  -> 手元の資料と Web をまとめた results（古い順。kind・date・provider 付き）と conflicts（数の食い違い）
POST /embed {"texts": ["...", ...]} -> {"ok": true, "embedding_id": "<id>", "vectors": [[...], ...]}
POST /verify {"claims": ["...", ...], "evidence": ["...", ...]}（--verifier で起動した時だけ）
  -> {"ok": true, "verifier_id": "<id>", "results": [{"supported": 0.91, "contradicted": 0.03, "evidence_index": 1}, ...]}
GET /health -> {"ok": true, "api": "1.4", "features": ["profile", "serve", "heading", "rerank", "rerank_models", "web_sources", "combine", "embed", "web_score", "verify"],
                "profile": "<id>", "embedding_id": "<id>", "verifier_id": "<id>", "chunks": 25, "web": "wikipedia"}
"""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
import tomllib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List

from .passages import best_passages, evidence_heading, line_range, select_evidence
from .search_profile import (
    DEFAULT_RERANKER,
    DEFAULT_SEARCH_PROFILE,
    SearchProfile,
    is_relevant,
    load_search_profile,
    profile_cache_path,
)
from .synthesis import collect
from .web_sources import default_web, requested_sources, source_names, WebSources

# HTTP の約束の版。major は互換性のない変更の時だけ上げる（使う側は major が違えば使わない）。
# 1.0: /health と /search。1.1: /health に api・features・profile を追加
# 1.2: POST /embed、/health の embedding_id、手元の資料の結果の heading・heading_id、
#      Web の検索の min_dense・dense と web_sources、プロファイルの min_rerank を追加
# 1.3: POST /verify と /health の verifier_id を追加（serve --verifier の時だけ）
# 1.4: プロファイルの reranker と rerank_order を追加
API_VERSION = "1.4"
# /health で知らせる、この NeuraCPU で使える機能。
# profile: --profile を受け付ける。serve: python -m neuracpu serve（--instance・--data-dir）で起動できる
# heading: 手元の資料の結果に見出し（heading・heading_id）が付く
# rerank: プロファイルの min_rerank を受け付ける。rerank_models: reranker と rerank_order も受け付ける
# web_sources: Web の検索で web_sources を受け付ける（選べる名前は /health の web_sources）
# combine: kind に "combine" を受け付け、手元の資料と Web をまとめて返す
FEATURES = ("profile", "serve", "heading", "rerank", "rerank_models", "web_sources", "combine")
# 埋め込みモデルが使える時だけ足す機能。
# embed: POST /embed。web_score: Web の検索で min_dense を受け付け、質問との近さ（dense）を返す
EMBEDDING_FEATURES = ("embed", "web_score")
# 判定モデル（serve --verifier）を読み込めた時だけ足す機能。verify: POST /verify
VERIFY_FEATURES = ("verify",)
# --verifier で選べる名前（nli_verifier.MODELS と同じ。起動の引数を読む時に重い依存を読まないよう、ここにも書く）
VERIFIER_KEYS = ("mdeberta-nli",)
# Web の記事の、質問との近さを測る範囲（題名と、本文の冒頭のこの字数）。冒頭は何の記事かの説明が多く、
# 題名だけや、質問と語が重なる段落で測るより、関係のない記事と分かれた（SPEC.md「7.2」）
WEB_LEAD_CHARS = 300
# web_sources で集めた記事のうち、根拠に使う数
WEB_ARTICLES = 2

# POST /embed の上限。1文の長さは、記号や英字だけの文でも埋め込みの読む量（1024 トークン）に
# 収まる値にする（超えた分は黙って切り捨てられ、違う意味のベクトルになるため、断る）
EMBED_MAX_TEXTS = 64
EMBED_MAX_CHARS = 1000
SEARCH_MAX_BYTES = 64_000
EMBED_MAX_BYTES = 1_000_000
# POST /verify の上限。主張1文ごとに根拠の箇所の数だけモデルを動かす（1組 約 0.1 秒）ので、
# 1回の要求で数秒に収まる量にする。超えた時は切り詰めずに断る
VERIFY_MAX_CLAIMS = 16
VERIFY_MAX_CLAIM_CHARS = 500
VERIFY_MAX_EVIDENCE = 8
VERIFY_MAX_EVIDENCE_CHARS = 4000
VERIFY_MAX_BYTES = 128_000


def embed_texts(request: Dict) -> List[str]:
    """POST /embed の要求を確かめて、文の並びを返す。上限を超えた時は切り詰めずに断る"""
    texts = request.get("texts")
    if not isinstance(texts, list) or not texts:
        raise ValueError("texts に1つ以上の文を並べてください")
    if len(texts) > EMBED_MAX_TEXTS:
        raise ValueError(f"texts は1回 {EMBED_MAX_TEXTS} 件までです（{len(texts)} 件）")
    for index, text in enumerate(texts):
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"texts[{index}] が空か、文字ではありません")
        if len(text) > EMBED_MAX_CHARS:
            raise ValueError(f"texts[{index}] は {EMBED_MAX_CHARS} 字までです（{len(text)} 字）")
    return texts


def verify_request(request: Dict) -> tuple[List[str], List[str]]:
    """POST /verify の要求を確かめて、主張と根拠の並びを返す。上限を超えた時は切り詰めずに断る"""
    claims, evidence = request.get("claims"), request.get("evidence")
    if isinstance(evidence, str):
        evidence = [evidence]
    if not isinstance(claims, list) or not claims:
        raise ValueError("claims に1つ以上の文を並べてください")
    if not isinstance(evidence, list) or not evidence:
        raise ValueError("evidence に1つ以上の根拠を並べてください")
    if len(claims) > VERIFY_MAX_CLAIMS:
        raise ValueError(f"claims は1回 {VERIFY_MAX_CLAIMS} 件までです（{len(claims)} 件）")
    if len(evidence) > VERIFY_MAX_EVIDENCE:
        raise ValueError(f"evidence は1回 {VERIFY_MAX_EVIDENCE} 件までです（{len(evidence)} 件）")
    for name, items, limit in (("claims", claims, VERIFY_MAX_CLAIM_CHARS), ("evidence", evidence, None)):
        for index, text in enumerate(items):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"{name}[{index}] が空か、文字ではありません")
            if limit and len(text) > limit:
                raise ValueError(f"{name}[{index}] は {limit} 字までです（{len(text)} 字）")
    total = sum(len(text) for text in evidence)
    if total > VERIFY_MAX_EVIDENCE_CHARS:
        raise ValueError(f"evidence は合わせて {VERIFY_MAX_EVIDENCE_CHARS} 字までです（{total} 字）")
    return claims, evidence


class FairLock:
    """待った順に渡す鍵。threading.Lock は順を守らず、POST /embed が1文ごとに取り直すと、
    待っている検索が何文も追い越された"""

    def __init__(self):
        self._turn = threading.Condition()
        self._next_ticket = 0
        self._serving = 0

    def __enter__(self):
        with self._turn:
            ticket = self._next_ticket
            self._next_ticket += 1
            self._turn.wait_for(lambda: self._serving == ticket)

    def __exit__(self, *_):
        with self._turn:
            self._serving += 1
            self._turn.notify_all()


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
        verifier_key: str | None = None,
        batch_threads: int | None = None,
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
                                  chunk_align=profile.chunk_align,
                                  embedding_batch_threads=batch_threads)
        self.lock = FairLock()
        started = time.perf_counter()
        if self.sources:
            self.rag.index_roots(self.sources)
        self.index_seconds = time.perf_counter() - started
        # /health に答える前にモデルを読み込む。CPU が混んでいる時、最初の検索だけが使う側の
        # 待ち時間を超えることがあった（2026-12-13）
        self.rag.warm_up()
        self.reranker = self._load_reranker(threads, profile.reranker) if profile.min_rerank is not None else None
        self.verifier = self._load_verifier(verifier_key, threads) if verifier_key else None
        self.web = default_web()
        self.web_sources = WebSources(self.web)

    @staticmethod
    def _load_reranker(threads: int, model_key: str = DEFAULT_RERANKER):
        """準備完了の前に reranker を読み込む（なければ取得する）。失敗しても検索は今までの判定で続ける"""
        from .cpu_reranker import CPUCrossEncoder
        from .paths import MODELS_DIR

        try:
            reranker = CPUCrossEncoder(MODELS_DIR / "reranker", model_key=model_key, threads=threads)
            reranker.score("準備", ["準備"])
            return reranker
        except Exception as error:
            print(f"[neuracpu] reranker を使えないため、類似度で判定します: {error}", flush=True)
            return None

    @staticmethod
    def _load_verifier(model_key: str, threads: int):
        """準備完了の前に判定モデルを読み込む（なければ取得する）。失敗しても検索は続け、/verify だけ使えなくする"""
        from .nli_verifier import NLIVerifier
        from .paths import MODELS_DIR

        try:
            verifier = NLIVerifier(MODELS_DIR / "verifier", model_key=model_key, threads=min(threads, 2))
            verifier.score("準備", ["準備"])
            return verifier
        except Exception as error:
            print(f"[neuracpu] 判定モデルを使えないため、/verify は使えません: {error}", flush=True)
            return None

    def verify(self, claims: List[str], evidence: List[str]) -> Dict:
        """主張ごとに、根拠から言えるかの点数。鍵は主張ごとに取り、待っている検索を長く止めない"""
        if self.verifier is None:
            raise RuntimeError("判定モデルが使えません（serve --verifier で起動してください）")
        results = []
        for claim in claims:
            with self.lock:
                results.append(self.verifier.score(claim, evidence))
        return {"verifier_id": self.verifier.verifier_id, "results": results}

    def _has_answer(self, query: str, results: List[Dict]) -> bool:
        """見つかった箇所に答えがありそうか。reranker を使う時は、各箇所に点数（rerank）も付ける"""
        if self.reranker is not None:
            try:
                # 並べ替え（rerank_order）で採点した箇所は、もう一度採点しない
                scores = ([result["rerank_score"] for result in results]
                          if all("rerank_score" in result for result in results)
                          else self.reranker.score(query, [result["text"] for result in results]))
            except Exception as error:
                print(f"[neuracpu] reranker の採点に失敗したので、類似度で判定します: {error}", flush=True)
            else:
                for result, score in zip(results, scores):
                    result["rerank_score"] = score
                return max(scores) >= self.profile.min_rerank
        return is_relevant(results[0], self.profile)

    def search_local(self, query: str, max_chars: int, top_k: int) -> List[Dict]:
        with self.lock:
            if self.sources:
                self.rag.refresh_if_changed(self.sources, interval_seconds=30)
            results = self.rag.search(query, top_k=top_k, candidate_k=40,
                                      reranker=self.reranker if self.profile.rerank_order else None)
            # 一番よく合う箇所でも弱ければ、資料には答えがないとみなす（Agent は Web を調べる）
            if results and not self._has_answer(query, results):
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
                    **evidence_heading(self.tokens, query, result, text),
                }
            )
            if "rerank_score" in result:
                items[-1]["rerank"] = round(float(result["rerank_score"]), 3)
        return items

    def embed(self, texts: List[str]) -> Dict:
        """文ごとの埋め込み（長さ1に正規化。内積がコサイン類似度になる）。

        鍵は1文ごとに取り、まとめて頼まれている間も検索が待つのは1文の計算だけにする
        """
        vectors = [[round(float(value), 6) for value in self._embedding(text)] for text in texts]
        return {"embedding_id": self.rag.embedding_id, "dimensions": len(vectors[0]), "vectors": vectors}

    def _embedding(self, text: str):
        with self.lock:
            # モデルがなければここで断る（要求の中でモデルを取得しない）
            if not self.rag.embedding_id:
                raise RuntimeError("埋め込みモデルが使えません")
            return self.rag.get_embedding(text)

    def _near_results(self, query: str, results: List[Dict], min_dense: float) -> List[Dict]:
        """Web の結果に質問との近さ（dense）を付け、min_dense より遠い記事を外す"""
        if not results:
            return []
        wanted = self._embedding(self.rag.query_prefix() + query)
        scored = []
        for result in results:
            lead = f"{self.rag.document_prefix()}{result['title']}\n{result['text'][:WEB_LEAD_CHARS]}"
            dense = round(float(wanted @ self._embedding(lead)), 3)
            if dense >= min_dense:
                scored.append({**result, "dense": dense})
        return scored

    def search_web(self, query: str, max_chars: int, min_dense: float | None = None) -> List[Dict]:
        """min_dense を渡した時だけ、質問との近さを測って遠い記事を外す（測る分だけ時間がかかるため）"""
        results = self.web.search(query)
        if min_dense is not None:
            results = self._near_results(query, results, min_dense)
        return self._excerpts(query, results, max_chars)

    def search_web_sources(
        self, query: str, max_chars: int, names: List[str], min_dense: float | None = None
    ) -> Dict:
        """選ばれた検索先を調べる。記事は、どの検索先のものでも質問に近い順に選ぶ"""
        results, skipped, exact = self.web_sources.ask(query, names)
        if exact:
            # 短く作った答えなので、行を選ばずにそのまま渡す
            return {"results": [{**r, "text": r["text"][:max_chars]} for r in results], "skipped": skipped}
        if self.rag.embedding_id:
            results = self._near_results(query, results, -1.0 if min_dense is None else min_dense)
            results.sort(key=lambda result: -result["dense"])
        elif min_dense is not None:
            raise RuntimeError("埋め込みモデルが使えません")
        picked = self.web_sources.read_all(results[:WEB_ARTICLES])
        return {"results": self._excerpts(query, picked, max_chars), "skipped": skipped}

    def search_combined(self, query: str, max_chars: int, names: List[str]) -> Dict:
        """手元の資料と Web をまとめて調べる。資料どうしのつながりと、数の食い違いも調べる"""
        if self.sources:
            with self.lock:
                self.rag.refresh_if_changed(self.sources, interval_seconds=30)
        found = collect(query, self.rag, web=self.web_sources, web_names=names, max_chars=max_chars,
                        profile=self.profile, lock=self.lock)
        return {"results": found["sources"], "conflicts": found["conflicts"], "skipped": found["skipped"]}

    def _excerpts(self, query: str, results: List[Dict], max_chars: int) -> List[Dict]:
        """各記事から質問に合う段落を抜き出し、全部で max_chars に収める"""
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
    embedding_id = service.rag.embedding_id
    verifier = getattr(service, "verifier", None)
    return {
        "ok": True,
        "api": API_VERSION,
        "features": list(FEATURES + (EMBEDDING_FEATURES if embedding_id else ())
                         + (VERIFY_FEATURES if verifier else ())),
        # 実際に使っている検索設定の ID（索引キャッシュの名前と同じ）。同じ値なら同じ設定
        "profile": service.profile.cache_id,
        # 埋め込みを作るモデルの ID。変わったら、使う側が保存した埋め込みは作り直す。使えなければ空
        "embedding_id": embedding_id,
        # 判定モデルの ID。変わったら点数の尺度が変わるので、使う側はしきい値を測り直す。使えなければ空
        "verifier_id": verifier.verifier_id if verifier else "",
        "chunks": len(service.rag.chunks),
        "sources": [p.name for p in service.sources],
        "web": service.web.name,
        # Web の検索の web_sources で選べる名前
        "web_sources": source_names(),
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

        def _read_json(self, max_bytes: int):
            length = min(int(self.headers.get("Content-Length", "0")), max_bytes)
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def do_POST(self):
            if self.path == "/search":
                return self._search()
            if self.path == "/embed":
                return self._embed()
            if self.path == "/verify":
                return self._verify()
            self._send(404, {"ok": False})

        def _verify(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length > VERIFY_MAX_BYTES:
                    raise ValueError(f"要求は {VERIFY_MAX_BYTES} バイトまでです（{length} バイト）")
                request = self._read_json(VERIFY_MAX_BYTES)
                if not isinstance(request, dict):
                    raise ValueError('要求は {"claims": [...], "evidence": [...]} の形にしてください')
                claims, evidence = verify_request(request)
                started = time.perf_counter()
                payload = service.verify(claims, evidence)
                ms = round((time.perf_counter() - started) * 1000, 1)
                self._send(200, {"ok": True, **payload, "ms": ms})
            except Exception as error:  # /search・/embed と同じく、失敗の理由を返す
                self._send(200, {"ok": False, "error": f"{type(error).__name__}: {error}"})

        def _embed(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length > EMBED_MAX_BYTES:
                    raise ValueError(f"要求は {EMBED_MAX_BYTES} バイトまでです（{length} バイト）")
                request = self._read_json(EMBED_MAX_BYTES)
                if not isinstance(request, dict):
                    raise ValueError('要求は {"texts": [...]} の形にしてください')
                texts = embed_texts(request)
                started = time.perf_counter()
                payload = service.embed(texts)
                ms = round((time.perf_counter() - started) * 1000, 1)
                self._send(200, {"ok": True, **payload, "ms": ms})
            except Exception as error:  # /search と同じく、失敗の理由を返す
                self._send(200, {"ok": False, "error": f"{type(error).__name__}: {error}"})

        def _search(self):
            try:
                request = self._read_json(SEARCH_MAX_BYTES)
                query = str(request.get("query", "")).strip()[:500]
                max_chars = max(200, min(4000, int(request.get("max_chars", 700))))
                started = time.perf_counter()
                extra = {}
                if request.get("kind") == "combine":
                    names = request.get("web_sources")
                    if names is None:
                        names = [service.web.name]
                    elif names != []:  # 空の並びは、手元の資料だけを合わせる
                        names = requested_sources(names)
                    extra = service.search_combined(query, max_chars, names)
                    results = extra.pop("results")
                    provider = "+".join(dict.fromkeys(result["provider"] for result in results))
                elif request.get("kind") == "web":
                    min_dense = request.get("min_dense")
                    min_dense = None if min_dense is None else float(min_dense)
                    if request.get("web_sources") is not None:
                        names = requested_sources(request["web_sources"])
                        extra = service.search_web_sources(query, max_chars, names, min_dense)
                        results = extra.pop("results")
                        provider = "+".join(dict.fromkeys(result["provider"] for result in results))
                    else:
                        results = service.search_web(query, max_chars, min_dense)
                        provider = service.web.name
                else:
                    top_k = max(1, min(8, int(request.get("top_k", 3))))
                    results, provider = service.search_local(query, max_chars, top_k), "local"
                self._send(
                    200,
                    {
                        "ok": True,
                        "provider": provider,
                        "results": results,
                        **extra,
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
# プロファイルに min_rerank がある時だけ要る（uv sync --extra rerank）
RERANK_MODULES = ("onnxruntime", "tokenizers")
OWNER_CHECK_SEC = 2.0


def batch_threads(value: str) -> int:
    """--batch-threads の値。auto なら、この PC の CPU の数から決める"""
    if value == "auto":
        from .machine import estimate

        return estimate().batch_threads
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("1以上の数か auto にしてください")
    return count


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
    parser.add_argument(
        "--verifier",
        choices=VERIFIER_KEYS,
        default=None,
        help="POST /verify に使う判定モデル（初回に約 339 MB を取得。uv sync --extra rerank が必要）。省略時は読み込まない",
    )
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--batch-threads",
        type=batch_threads,
        default=None,
        help="埋め込みの計算に使うスレッド数（省略時は全部の論理 CPU）。auto は PC の論理 CPU の約 2/3 で、速さをほぼ保って CPU 使用率が下がる",
    )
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


def missing_dependencies(find_spec=None, modules=REQUIRED_MODULES) -> List[str]:
    """検索サーバーに要る、入っていないモジュール（重い読み込みはしない）"""
    import importlib.util

    find_spec = find_spec or importlib.util.find_spec
    return [name for name in modules if find_spec(name) is None]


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
    profile = args.search_profile
    needed = [(REQUIRED_MODULES, "uv sync")]
    if profile.min_rerank is not None or args.verifier:
        needed.append((RERANK_MODULES, "uv sync --extra rerank"))
    for modules, command in needed:
        missing = missing_dependencies(modules=modules)
        if missing:
            print(
                f"[neuracpu] error: {MISSING_DEPENDENCY}（{', '.join(missing)}）。"
                f"NeuraCPU のフォルダで {command} を実行してください",
                file=sys.stderr,
                flush=True,
            )
            raise SystemExit(3)
    cache = index_cache_path(args)
    cache.parent.mkdir(parents=True, exist_ok=True)
    service = Service([Path(s) for s in args.source], cache, args.threads, profile, verifier_key=args.verifier,
                      batch_threads=args.batch_threads)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(service))
    if args.owner_pid:
        watch_owner(args.owner_pid, server.shutdown)
    print(
        f"[neuracpu] ready on 127.0.0.1:{args.port} chunks={len(service.rag.chunks)} "
        f"web={service.web.name} instance={args.instance} profile={profile.cache_id} "
        f"verifier={service.verifier.verifier_id if service.verifier else '-'} "
        f"cache={cache}",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
