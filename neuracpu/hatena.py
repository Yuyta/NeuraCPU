"""日本語の記事・ニュース・ブログの検索（はてなブックマークの検索の RSS。API キーは要らない）。

検索の結果は新しい順に並ぶだけで、関係の薄い記事も混ざる。ここでは語の重なりで候補を絞り、
質問との近さで選ぶのは検索サーバー（埋め込みを使う）が行う。
"""

from __future__ import annotations

import datetime as dt
import math
import re
import urllib.parse
import xml.etree.ElementTree as ElementTree
from typing import Dict, List

from .polite_http import PoliteClient
from .web_search import WebSearch
from .wikipedia import content_runs

SEARCH = "https://b.hatena.ne.jp/search/"
JST = dt.timezone(dt.timedelta(hours=9))
MIN_USERS = 3  # これより少ない人しか残していない記事は、宣伝や個人の覚え書きが多い
# 時期を表す言葉は、記事の題名には入らないので検索語から外し、代わりに期間を絞る
TIME_WORDS = re.compile(r"今年|今月|今週|今日|最新|最近|近頃|現在|話題|新しい|ニュース$")
RECENT = re.compile(r"最新|最近|近頃|現在|話題|新しい|ニュース|今どき|今の")
RECENT_DAYS = 365
MIN_TITLE_HITS = 5  # 題名で見つかった記事がこれより少なければ、本文の検索も足す
PAGE_TIMEOUT_SEC = 4.0
CANDIDATES = 6  # 埋め込みで比べる記事の数。10件にしても、答えの入る数は変わらなかった


def since(query: str, today: dt.date) -> dt.date | None:
    """「今年」「最新」と聞かれた時の、記事の日付の下限"""
    if "今年" in query:
        return dt.date(today.year, 1, 1)
    if re.search(r"今月|今週|今日", query):
        return today - dt.timedelta(days=31)
    return today - dt.timedelta(days=RECENT_DAYS) if RECENT.search(query) else None


def search_words(query: str) -> List[str]:
    """検索語。漢字1字（「食べる」の「食」、「使い方」の「方」）は、どの記事にも当たるので使わない"""
    words = [TIME_WORDS.sub("", run) for run in content_runs(query)]
    words = [word for word in words if len(word) >= 2 or word.isascii()]
    return list(dict.fromkeys(word for word in words if word))[:5]


def overlap(words: List[str], item: Dict) -> float:
    """検索語との重なり。題名の一致を重く、長い語を重くみて、残した人の数を少しだけ足す"""
    title, text = item["title"].lower(), item["text"].lower()
    score = 0.0
    for word in words:
        word = word.lower()
        score += (2 * (word in title) + (word in text)) * min(len(word), 6)
    return score + 0.5 * math.log1p(item["users"])


def parse_rss(body: bytes) -> List[Dict]:
    """RSS 1.0 の記事を {title, url, date, text, users} にする"""
    if b"<!DOCTYPE" in body[:1000] or b"<!ENTITY" in body:
        raise ValueError("RSS ではない応答です")
    items = []
    for element in ElementTree.fromstring(body):
        if element.tag.split("}")[-1] != "item":
            continue
        fields = {child.tag.split("}")[-1]: (child.text or "").strip() for child in element}
        if fields.get("title") and fields.get("link", "").startswith("https://"):
            items.append(
                {
                    "title": fields["title"],
                    "url": fields["link"],
                    "date": fields.get("date", "")[:10],
                    "text": fields.get("description", ""),
                    "users": int(fields.get("bookmarkcount") or 0),
                }
            )
    return items


class Hatena(PoliteClient):
    name = "hatena"
    source = "はてなブックマーク"
    MIN_INTERVAL_SEC = 5.0  # robots.txt の Crawl-delay

    def __init__(self, *args, today=lambda: dt.datetime.now(JST).date(), **kwargs):
        super().__init__(*args, **kwargs)
        self._today = today
        self._pages = WebSearch(timeout=PAGE_TIMEOUT_SEC)

    def find(self, words: List[str], begin: dt.date | None, where: str = "title") -> List[Dict]:
        params = {"q": " ".join(words), "mode": "rss", "users": MIN_USERS}
        if begin:
            params |= {"date_begin": begin.isoformat(), "date_end": self._today().isoformat()}
        return parse_rss(self.get(f"{SEARCH}{where}?{urllib.parse.urlencode(params)}"))

    def search(self, query: str) -> List[Dict]:
        words = search_words(query)
        if not any(len(word) >= 2 for word in words):
            return []
        begin = since(query, self._today())
        items = self.find(words, begin)
        if len(items) < MIN_TITLE_HITS:
            seen = {item["url"] for item in items}
            items += [item for item in self.find(words, begin, "text") if item["url"] not in seen]
        items.sort(key=lambda item: -overlap(words, item))
        return [
            {"title": i["title"], "source": self.source, "locator": i["date"], "url": i["url"], "text": i["text"]}
            for i in items[:CANDIDATES]
        ]

    def read(self, result: Dict) -> Dict:
        """記事の本文を読む。読めない時（robots.txt の対象外、文字コードの違いなど）は概要のまま返す"""
        page = self._pages.page_text(result["url"])
        # UTF-8 でないページは文字が化けるので使わない
        if len(page) < len(result["text"]) or page.count("\ufffd") > len(page) // 100:
            return result
        return {**result, "text": f"{result['text']}\n{page}"}
