"""キーの要らない検索先（天気・為替・はてなブックマーク）と、そのまとめ方。通信はしない。"""

import datetime as dt
import json
import urllib.error
from types import SimpleNamespace

import pytest

from neuracpu import hatena, weather
from neuracpu.exchange import Exchange, parse_rate_question
from neuracpu.hatena import Hatena
from neuracpu.polite_http import NotAnswerable, PoliteClient
from neuracpu.weather import Weather, asked_days, telop, weather_text
from neuracpu.web_sources import WebSources, requested_sources, source_names

WED = dt.date(2026, 12, 16)


# ------------------------------------------------------------------ 取得のしかた


def test_polite_client_waits_caches_and_backs_off():
    now, slept, fetched = [100.0], [], []

    def sleep(seconds):
        slept.append(seconds)
        now[0] += seconds

    client = PoliteClient(clock=lambda: now[0], sleep=sleep)
    client._fetch = lambda url: fetched.append(url) or url.encode()
    assert client.get("a") == b"a" and client.get("a") == b"a"
    client.get("b")
    assert fetched == ["a", "b"] and slept == [pytest.approx(1.0)]
    now[0] += client.CACHE_SEC + 1
    client.get("a")
    assert fetched == ["a", "b", "a"]  # 期限が過ぎたら取り直す

    def limited(url):
        fetched.append(url)
        raise urllib.error.HTTPError(url, 429, "Too Many Requests", {}, None)

    client._fetch = limited
    with pytest.raises(urllib.error.HTTPError):
        client.get("c")
    with pytest.raises(RuntimeError):
        client.get("d")
    assert fetched[-1] == "c"  # 休んでいる間は問い合わせない


# ------------------------------------------------------------------ 為替


@pytest.mark.parametrize(
    "query,expected",
    [
        ("今のドル円の相場は？", ("USD", "JPY", None)),
        ("１ユーロは何円？", ("EUR", "JPY", 1.0)),
        ("1ユーロは何ドル？", ("EUR", "USD", 1.0)),
        ("1万円は何ドル？", ("JPY", "USD", 10000.0)),
        ("円に100ドルを替えるといくら", ("USD", "JPY", 100.0)),
        ("USDJPYのレート", ("USD", "JPY", None)),
        ("香港ドルのレートは", ("HKD", "JPY", None)),
        ("今の為替は？", ("USD", "JPY", None)),
        # 為替ではない質問と、今の値では答えられない質問
        ("1ポンドは何グラム？", None),
        ("このりんごは何円？", None),
        ("新しいiPhoneは何ドル？", None),
        ("ハイドルームのレートは", None),
        ("金の相場は？", None),
        ("円安の理由は？", None),
        ("昨日のドル円は？", None),
    ],
)
def test_rate_questions(query, expected):
    assert parse_rate_question(query) == expected


def test_exchange_answers_with_the_date_and_the_amount():
    exchange = Exchange(today=lambda: WED)
    asked = []
    rows = [
        {"date": "2026-12-16", "base": "USD", "quote": "JPY", "rate": 161.96},
        {"date": "2026-12-09", "base": "USD", "quote": "JPY", "rate": 160.99},
    ]
    exchange._fetch = lambda url: asked.append(url) or json.dumps(rows).encode()
    (answer,) = exchange.search("100ドルは日本円でいくら？")
    assert "16,196円" in answer["text"] and "12月16日" in answer["text"] and "160.99円" in answer["text"]
    assert answer["locator"] == "2026-12-16"
    assert "base=USD" in asked[0] and "quotes=JPY" in asked[0] and "from=2026-12-09" in asked[0]
    assert exchange.search("富士山の高さは？") is None


# ------------------------------------------------------------------ 天気


def city(name, parent):
    return {"name": name, "parent": parent}


AREA = {
    "offices": {
        "130000": {"name": "東京都"}, "250000": {"name": "滋賀県"}, "280000": {"name": "兵庫県"},
        "210000": {"name": "岐阜県"}, "340000": {"name": "広島県"}, "471000": {"name": "沖縄本島地方"},
        "016000": {"name": "石狩・空知・後志地方"}, "430000": {"name": "熊本県"},
    },
    "class10s": {
        "130010": {"name": "東京地方", "parent": "130000"}, "130040": {"name": "小笠原諸島", "parent": "130000"},
        "250010": {"name": "南部", "parent": "250000"}, "250020": {"name": "北部", "parent": "250000"},
        "280010": {"name": "南部", "parent": "280000"}, "210010": {"name": "美濃地方", "parent": "210000"},
        "340010": {"name": "南部", "parent": "340000"}, "471010": {"name": "本島中南部", "parent": "471000"},
        "016010": {"name": "石狩地方", "parent": "016000"}, "430010": {"name": "熊本地方", "parent": "430000"},
    },
    "class15s": {code + "x": {"parent": code} for code in
                 ("130010", "250010", "280010", "210010", "340010", "471010", "016010", "430010")},
    "class20s": dict(enumerate([
        city("渋谷区", "130010x"), city("府中市", "130010x"), city("府中市", "340010x"),
        city("大津市南部", "250010x"), city("大津町", "430010x"), city("神戸市灘区", "280010x"),
        city("神戸町", "210010x"), city("札幌市", "016010x"), city("那覇市", "471010x"),
    ])),
}
FORECAST_AREA = {
    region["parent"]: [{"class10": code, "amedas": ["44132"]}]
    for code, region in reversed(AREA["class10s"].items())
}


def series(times, **area):
    return {"timeDefines": [f"2026-12-{t}:00:00+09:00" for t in times], "areas": [area]}


FORECAST = [
    {
        "reportDatetime": "2026-12-16T17:00:00+09:00",
        "timeSeries": [
            series(["16T17", "17T00", "18T00"], area={"code": "130010"},
                   weathers=["くもり", "くもり　朝　から　昼過ぎ　雨", "晴れ"]),
            series(["16T18", "17T00", "17T06"], area={"code": "130010"}, pops=["10", "30", "80"]),
            series(["17T00", "17T09"], area={"code": "44132"}, temps=["5", "8"]),
        ],
    },
    {
        "timeSeries": [
            series(["17T00", "18T00", "19T00", "20T00"], area={"code": "130010"},
                   weatherCodes=["203", "100", "200", "214"], pops=["", "10", "40", "60"]),
            series(["17T00", "18T00", "19T00", "20T00"], area={"code": "44132"},
                   tempsMin=["", "6", "7", "5"], tempsMax=["", "17", "13", "8"]),
        ]
    },
]


@pytest.fixture
def forecast():
    source = Weather(now=lambda: dt.datetime(2026, 12, 16, 20, tzinfo=weather.JST), sleep=lambda s: None)
    asked = []

    def fetch(url):
        asked.append(url)
        data = AREA if url.endswith("const/area.json") else FORECAST_AREA if "forecast_area" in url else FORECAST
        return json.dumps({} if "week_area" in url else data).encode()

    source._fetch = fetch
    source.asked = asked
    return source


def test_weather_gives_the_asked_day_with_rain_by_hour(forecast):
    (answer,) = forecast.search("明日の東京の天気は？")
    head, line = answer["text"].split("\n")
    assert head == "東京都 東京地方の天気予報（気象庁、12月16日17時発表）"
    assert line == (
        "明日 12月17日(木): くもり、朝から昼過ぎ雨。最高8度。最低5度。降水確率 0〜6時30%・6〜12時80%。"
    )
    assert "area_code=130000" in answer["url"]


def test_weather_uses_the_weekly_forecast_after_two_days(forecast):
    (answer,) = forecast.search("渋谷の週末の天気")
    lines = answer["text"].split("\n")[1:]
    assert lines == [
        "12月19日(土): くもり。最高13度。最低7度。降水確率 40%。",
        "12月20日(日): くもりのち雨。最高8度。最低5度。降水確率 60%。",
    ]
    assert len(forecast.search("東京の天気")[0]["text"].split("\n")) == 4  # 日を言わなければ3日分


@pytest.mark.parametrize(
    "query,label",
    [
        ("大津市の天気", "滋賀県 南部"),  # 表では「大津市南部」。熊本県の大津町と読まない
        ("神戸の天気", "兵庫県 南部"),  # 表では区ごと。岐阜県の神戸町と読まない
        ("岐阜県神戸町の天気", "岐阜県 美濃地方"),
        ("広島県府中市の天気", "広島県 南部"),
        ("北海道の天気", "北海道 石狩地方"),
        ("沖縄の天気", "沖縄県 本島中南部"),
        ("滋賀県北部の天気", "滋賀県 北部"),
        ("小笠原の天気", "東京都 小笠原諸島"),
    ],
)
def test_weather_places(forecast, query, label):
    assert forecast._area_tables().find(query)[0].label == label


@pytest.mark.parametrize(
    "query,reason",
    [
        ("明日の天気は？", "場所が分かりません"),
        ("ニューヨークの天気", "場所が分かりません"),
        ("府中市の天気", "複数あります（東京都、広島県）"),
        ("東京の12月30日の天気", "12月20日まで"),
    ],
)
def test_weather_says_why_it_cannot_answer(forecast, query, reason):
    with pytest.raises(NotAnswerable) as error:
        forecast.search(query)
    assert reason in str(error.value)


@pytest.mark.parametrize("query", ["天気予報の仕組みは？", "昨日の東京の天気は？", "天気の子って映画", "富士山の高さは？"])
def test_weather_leaves_other_questions(forecast, query):
    assert forecast.search(query) is None and forecast.asked == []


def test_umbrella_question_is_weather(forecast):
    assert forecast.search("東京は明日傘いる？")  # 「明日傘」を「日傘」と読まない


@pytest.mark.parametrize(
    "text,days",
    [
        ("あさっての", [18]), ("しあさって", [19]), ("水曜日", [16]), ("来週の水曜日", [23]), ("月曜", [21]),
        ("今週末", [19, 20]), ("20日", [20]), ("3日後", [19]), ("", None),
    ],
)
def test_asked_days(text, days):
    found = asked_days(text, WED)
    assert (found and [day.day for day in found]) == days


def test_weather_wording():
    assert weather_text("北　後　南") == "北のち南"
    assert telop("125") == "晴れ、午後は雷雨" and telop("111") == "晴れのちくもり"
    assert telop("299") == "くもり"  # 表にない番号


# ------------------------------------------------------------------ はてなブックマーク


def rss(*items):
    body = "".join(
        f"<item><title>{title}</title><link>https://example.com/{i}</link><description>{text}</description>"
        f"<dc:date>2026-10-06T00:00:00Z</dc:date><hatena:bookmarkcount>{users}</hatena:bookmarkcount></item>"
        for i, (title, text, users) in enumerate(items)
    )
    return (
        '<rdf:RDF xmlns="http://purl.org/rss/1.0/" xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:hatena="http://www.hatena.ne.jp/info/xmlns#">'
        f"{body}</rdf:RDF>"
    ).encode()


@pytest.fixture
def bookmarks():
    source = Hatena(today=lambda: WED, sleep=lambda s: None)
    source.asked = []
    items = [("無関係", "x", 900)] * 6 + [("ノーベル物理学賞にハルツェン氏", "受賞した", 31)]
    source._fetch = lambda url: source.asked.append(url) or rss(*items)
    return source


def test_hatena_narrows_the_period_and_puts_matches_first(bookmarks):
    results = bookmarks.search("今年のノーベル物理学賞は誰？")
    assert results[0]["title"] == "ノーベル物理学賞にハルツェン氏" and results[0]["locator"] == "2026-10-06"
    assert len(results) == hatena.CANDIDATES
    assert len(bookmarks.asked) == 1  # 題名で十分見つかれば、本文は検索しない
    assert "date_begin=2026-01-01" in bookmarks.asked[0] and "/title?" in bookmarks.asked[0]
    assert "%E4%BB%8A%E5%B9%B4" not in bookmarks.asked[0]  # 「今年」は検索語にしない


def test_hatena_also_searches_text_when_titles_are_few(bookmarks):
    bookmarks._fetch = lambda url: bookmarks.asked.append(url) or rss(("uv の話", "便利", 3))
    assert len(bookmarks.search("uv って何が便利なの？")) == 1  # 同じ記事は1つにする
    assert ["/title?" in url for url in bookmarks.asked] == [True, False]
    assert "date_begin" not in bookmarks.asked[0]


def test_hatena_does_not_ask_without_words(bookmarks):
    assert bookmarks.search("お腹すいたなあ") == [] and bookmarks.asked == []


def test_hatena_keeps_the_summary_when_the_page_is_unreadable(bookmarks):
    result = {"url": "https://example.com/", "text": "概要の文"}
    bookmarks._pages = SimpleNamespace(page_text=lambda url: "")
    assert bookmarks.read(result) == result
    bookmarks._pages = SimpleNamespace(page_text=lambda url: "�" * 500)
    assert bookmarks.read(result) == result
    bookmarks._pages = SimpleNamespace(page_text=lambda url: "記事の本文。" * 10)
    assert "記事の本文。" in bookmarks.read(result)["text"]


def test_hatena_rejects_what_is_not_rss(bookmarks):
    bookmarks._fetch = lambda url: b"<!DOCTYPE html><html></html>"
    with pytest.raises(ValueError):
        bookmarks.search("ノーベル物理学賞")


# ------------------------------------------------------------------ 検索先のまとめ方


def test_requested_sources(monkeypatch):
    monkeypatch.delenv("BRAVE_SEARCH_API_KEY", raising=False)
    assert source_names() == ["weather", "exchange", "wikipedia", "hatena"]
    assert requested_sources(["hatena", "weather", "hatena"]) == ["hatena", "weather"]
    for bad in ([], "weather", [1], ["brave"], ["google"]):
        with pytest.raises(ValueError):
            requested_sources(bad)
    monkeypatch.setenv("BRAVE_SEARCH_API_KEY", "test")
    assert requested_sources(["brave"]) == ["brave"]


def source(answer):
    def search(query):
        if isinstance(answer, Exception):
            raise answer
        return answer

    return SimpleNamespace(search=search)


def combined(**answers):
    sources = WebSources(SimpleNamespace(name="wikipedia"))
    sources.sources = {name: source(answer) for name, answer in answers.items()}
    return sources


def test_exact_sources_answer_alone_and_articles_are_merged():
    sources = combined(weather=None, exchange=[{"title": "e"}], wikipedia=[{"title": "w"}], hatena=[{"title": "h"}])
    names = ["weather", "exchange", "wikipedia", "hatena"]
    assert sources.ask("q", names) == ([{"title": "e", "provider": "exchange"}], {}, True)
    found, skipped, exact = sources.ask("q", ["weather", "hatena", "wikipedia"])
    assert [(r["title"], r["provider"]) for r in found] == [("h", "hatena"), ("w", "wikipedia")]
    assert skipped == {} and exact is False


def test_a_weather_question_without_a_place_does_not_fall_back_to_articles():
    sources = combined(weather=NotAnswerable("場所が分かりません"), wikipedia=[{"title": "天気"}])
    assert sources.ask("q", ["wikipedia", "weather"]) == ([], {"weather": "場所が分かりません"}, True)


def test_one_failed_source_is_reported_and_all_failed_is_an_error():
    sources = combined(wikipedia=[{"title": "w"}], hatena=RuntimeError("待っています"))
    found, skipped, _ = sources.ask("q", ["wikipedia", "hatena"])
    assert len(found) == 1 and "待っています" in skipped["hatena"]
    with pytest.raises(RuntimeError):
        sources.ask("q", ["hatena"])


def test_a_slow_or_broken_page_keeps_its_summary(monkeypatch):
    import threading

    from neuracpu import web_sources

    monkeypatch.setattr(web_sources, "READ_WAIT_SEC", 0.2)
    release = threading.Event()

    def read(result):
        if result["title"] == "遅い":
            release.wait(5)
        if result["title"] == "読めない":
            raise OSError("切れた")
        return {**result, "text": "本文"}

    sources = combined(wikipedia=[], hatena=[])
    sources.sources["hatena"].read = read
    results = [{"title": t, "provider": "hatena", "text": "概要"} for t in ("速い", "遅い", "読めない")]
    results.append({"title": "記事", "provider": "wikipedia", "text": "全文"})
    try:
        assert [r["text"] for r in sources.read_all(results)] == ["本文", "概要", "概要", "全文"]
    finally:
        release.set()
