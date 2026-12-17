"""要求の web_sources で選ぶ、Web の検索先。キーの要らない検索先をまとめて調べる。

- 数字を直接取る検索先（weather・exchange）: その質問に当たれば、その答えだけを返す
- 記事の検索先（wikipedia・hatena・brave）: 同時に調べて候補を集める。選ぶのは検索サーバー
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List

from .exchange import Exchange
from .hatena import Hatena
from .polite_http import NotAnswerable
from .weather import Weather
from .wikipedia import Wikipedia

EXACT = ("weather", "exchange")
# 記事の本文を待つ時間。ほとんどのページは1秒前後で読めるが、6秒かかるページもあった
READ_WAIT_SEC = 3.0


def source_names() -> List[str]:
    """この環境で選べる検索先。brave はキーがある時だけ"""
    articles = ["wikipedia", "hatena"]
    if os.environ.get("BRAVE_SEARCH_API_KEY"):
        articles.insert(0, "brave")
    return [*EXACT, *articles]


def requested_sources(value) -> List[str]:
    """要求の web_sources を確かめる。知らない名前は、黙って飛ばさずに断る"""
    if not isinstance(value, list) or not value or not all(isinstance(name, str) for name in value):
        raise ValueError("web_sources には検索先の名前を1つ以上並べてください")
    unknown = [name for name in value if name not in source_names()]
    if unknown:
        raise ValueError(f"使えない検索先: {', '.join(unknown)}（使えるのは {', '.join(source_names())}）")
    return list(dict.fromkeys(value))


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


def default_web():
    """いつもの Web の検索先。BRAVE_SEARCH_API_KEY があれば Brave、なければ日本語版 Wikipedia"""
    return Brave() if os.environ.get("BRAVE_SEARCH_API_KEY") else Wikipedia()


class WebSources:
    """検索先をまとめて持つ。間隔の決まりとキャッシュを守るため、1つのサーバーで1つだけ作る"""

    def __init__(self, web):
        # 従来の Web 検索と同じ検索先は、同じものを使う（Wikipedia の間隔の決まりを共有する）
        self.default_name = web.name
        self.sources = {"weather": Weather(), "exchange": Exchange(), "hatena": Hatena(), web.name: web}
        if "wikipedia" not in self.sources:
            self.sources["wikipedia"] = Wikipedia()

    def ask(self, query: str, names: List[str]) -> tuple[List[Dict], Dict[str, str], bool]:
        """(結果, 答えられなかった検索先と理由, 数字を直接取った答えか)。各結果に検索先の名前（provider）を付ける"""
        skipped: Dict[str, str] = {}
        for name in names:
            if name not in EXACT:
                continue
            try:
                results = self.sources[name].search(query)
            except NotAnswerable as reason:
                # 天気や為替を聞いている質問に、記事は答えにならないので、ほかは調べない
                return [], {name: str(reason)}, True
            except Exception as error:
                skipped[name] = f"{type(error).__name__}: {error}"
                continue
            if results is not None:
                return [{**result, "provider": name} for result in results], skipped, True

        articles = [name for name in names if name not in EXACT]
        found: List[Dict] = []
        if articles:
            with ThreadPoolExecutor(max_workers=len(articles)) as pool:
                futures = [(name, pool.submit(self.sources[name].search, query)) for name in articles]
            for name, future in futures:
                try:
                    found += [{**result, "provider": name} for result in future.result()]
                except Exception as error:
                    skipped[name] = f"{type(error).__name__}: {error}"
        if not found and len(skipped) == len(names):
            raise RuntimeError("、".join(f"{name}: {reason}" for name, reason in skipped.items()))
        return found, skipped, False

    def read_all(self, results: List[Dict]) -> List[Dict]:
        """選ばれた記事の本文を同時に読む（検索先が概要しか返さない時だけ）。遅いページは待たずに概要を使う"""
        pool = ThreadPoolExecutor(max_workers=max(1, len(results)))
        deadline = time.monotonic() + READ_WAIT_SEC
        futures = []
        for result in results:
            reader = getattr(self.sources[result["provider"]], "read", None)
            futures.append(pool.submit(reader, result) if reader else None)
        read = []
        for result, future in zip(results, futures):
            try:
                wait = max(0.0, deadline - time.monotonic())
                read.append(future.result(timeout=wait) if future else result)
            except Exception:  # 間に合わない時も、読めない時も、概要はある
                read.append(result)
        pool.shutdown(wait=False)
        return read
