"""キーの要らない公開データの取得。相手に負担をかけないように、間をあけ、答えを覚え、断られたら休む。"""

from __future__ import annotations

import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict

USER_AGENT = "NeuraCPU/0.1 (local assistant)"


class NotAnswerable(Exception):
    """その検索先への質問だが、答えを出せない（地名がない、予報の範囲の外など）。理由を文にして持つ"""


class PoliteClient:
    """1つの相手への GET。間隔・キャッシュ・止められた時の休みを、検索先ごとに持つ"""

    MIN_INTERVAL_SEC = 1.0
    CACHE_SEC = 600.0
    CACHE_SIZE = 128
    BACKOFF_SEC = 120.0
    MAX_BYTES = 4_000_000

    def __init__(self, timeout: float = 6.0, clock=time.monotonic, sleep=time.sleep):
        self.timeout = timeout
        self._clock = clock
        self._sleep = sleep
        self._next = 0.0
        self._blocked_until = 0.0
        self._lock = threading.Lock()
        self._cache: "OrderedDict[str, tuple[float, bytes]]" = OrderedDict()

    def get(self, url: str, cache_sec: float | None = None) -> bytes:
        keep = self.CACHE_SEC if cache_sec is None else cache_sec
        with self._lock:
            cached = self._cache.get(url)
            if cached and self._clock() < cached[0]:
                self._cache.move_to_end(url)
                return cached[1]
            if self._clock() < self._blocked_until:
                raise RuntimeError("利用の上限に達したので、しばらく待っています")
            # 同時に頼まれても間があくように、次に使える時刻を先に進めてから待つ
            start = max(self._clock(), self._next)
            self._next = start + self.MIN_INTERVAL_SEC
            wait = start - self._clock()
        if wait > 0:
            self._sleep(wait)
        try:
            body = self._fetch(url)
        except urllib.error.HTTPError as error:
            if error.code in (429, 503):
                # 続けて頼むと止められる時間が延びるので、しばらく問い合わせない
                self._blocked_until = self._clock() + self.BACKOFF_SEC
            raise
        with self._lock:
            self._cache[url] = (self._clock() + keep, body)
            while len(self._cache) > self.CACHE_SIZE:
                self._cache.popitem(last=False)
        return body

    def _fetch(self, url: str) -> bytes:
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            body = response.read(self.MAX_BYTES + 1)
        if len(body) > self.MAX_BYTES:
            raise ValueError(f"応答が {self.MAX_BYTES} バイトを超えました")
        return body
