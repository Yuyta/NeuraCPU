"""為替の参考値（Frankfurter。API キーは要らない）。各国の中央銀行などの値をまとめた、1日1回の値。"""

from __future__ import annotations

import datetime as dt
import json
import re
import unicodedata
import urllib.parse
from typing import Dict, List

from .polite_http import NotAnswerable, PoliteClient

API = "https://api.frankfurter.dev/v2/rates"
JST = dt.timezone(dt.timedelta(hours=9))

# 長い名前から順に探す（「香港ドル」を「ドル」と読まない）
CURRENCIES = {
    "USD": ("米ドル", "アメリカドル", "ドル"),
    "EUR": ("ユーロ",),
    "GBP": ("英ポンド", "イギリスポンド", "ポンド"),
    "AUD": ("豪ドル", "オーストラリアドル", "オーストラリア・ドル"),
    "NZD": ("ニュージーランドドル", "NZドル"),
    "CAD": ("カナダドル", "カナダ・ドル"),
    "HKD": ("香港ドル",),
    "SGD": ("シンガポールドル",),
    "TWD": ("台湾ドル", "ニュー台湾ドル"),
    "CHF": ("スイスフラン", "スイス・フラン"),
    "CNY": ("人民元", "中国元"),
    "KRW": ("韓国ウォン", "ウォン"),
    "THB": ("タイバーツ", "バーツ"),
    "INR": ("インドルピー", "ルピー"),
    "IDR": ("インドネシアルピア", "ルピア"),
    "PHP": ("フィリピンペソ",),
    "MXN": ("メキシコペソ",),
    "VND": ("ベトナムドン",),
    "MYR": ("リンギット",),
    "BRL": ("ブラジルレアル",),
    "ZAR": ("南アフリカランド", "南アランド"),
    "TRY": ("トルコリラ",),
    "SEK": ("スウェーデンクローナ",),
    "NOK": ("ノルウェークローネ",),
    "DKK": ("デンマーククローネ",),
    "JPY": ("日本円", "円"),
}
NAMES = {code: names[0] for code, names in CURRENCIES.items()}
_CODE_OF = {name: code for code, names in CURRENCIES.items() for name in names}
# 英字のコードは、前後が英字でない時だけ（USD/JPY、USDJPY は両方読む）
_CURRENCY = re.compile(
    "|".join(sorted(map(re.escape, _CODE_OF), key=len, reverse=True))
    + "|(?:" + "|".join(CURRENCIES) + ")(?=[^A-Za-z]|$|" + "|".join(CURRENCIES) + ")"
)
# 為替を聞いている言葉。通貨の名前だけ（「ドルの歴史」「1ポンドは何グラム」）では答えない
ASKS_RATE = re.compile(r"為替|レート|相場|いくら|何(円|ドル|ユーロ|ポンド|ウォン|元|バーツ)|換算|両替|円安|円高")
PAIR_ONLY = re.compile(r"(ドル|ユーロ|ポンド)円|[A-Z]{3}\s*/?\s*JPY")
# 今の値では答えられない質問（過去の値、理由、言葉の意味、予想）
NOT_NOW = re.compile(
    r"なぜ|どうして|理由|原因|とは|意味|仕組み|歴史|影響|予想|見通し|今後|来週|来月|来年|明日|"
    r"昨日|先週|先月|去年|昨年|当時|過去|\d{4}年|\d+年前|最高値|最安値"
)
AMOUNT = re.compile(r"(\d+(?:\.\d+)?)\s*(万|千|億)?\s*$")
KATAKANA = re.compile(r"[ァ-ヺー]")
UNITS = {"千": 1_000, "万": 10_000, "億": 100_000_000, None: 1}


def parse_rate_question(query: str) -> tuple[str, str, float | None] | None:
    """(元の通貨, 先の通貨, 金額)。為替の質問でなければ None"""
    text = unicodedata.normalize("NFKC", query).replace(",", "")
    if NOT_NOW.search(text) or not (ASKS_RATE.search(text) or PAIR_ONLY.search(text)):
        return None
    codes, amount, wanted, end = [], None, None, 0
    for match in _CURRENCY.finditer(text):
        before, after = text[: match.start()], text[match.end() :]
        # 「ハイドルーム」の「ドル」を通貨と読まない（「ユーロドル」のように続く通貨は読む）
        if KATAKANA.match(match.group()) and (
            (match.start() != end and KATAKANA.match(before[-1:]))
            or (KATAKANA.match(after[:1]) and not _CURRENCY.match(after))
        ):
            continue
        end = match.end()
        code = _CODE_OF.get(match.group(), match.group())
        if code == "JPY" and after.startswith(("安", "高")):
            continue
        # 「何円」「何ドル」は聞かれている側。元の通貨がなければ、物の値段の質問（「iPhone は何ドル」）
        if before.endswith("何"):
            wanted = code
            continue
        # 最初に金額の付いた通貨を、元の通貨にする（「円に 100ドルを替えると」）
        number = AMOUNT.search(before)
        if number and amount is None:
            amount = float(number.group(1)) * UNITS[number.group(2)]
            codes.insert(0, code)
        else:
            codes.append(code)
    codes = list(dict.fromkeys(codes))
    if not codes and wanted:
        return None
    if not codes:
        # 「今の為替は？」「円安なの？」はドル円で答える。「金の相場」は為替ではない
        return ("USD", "JPY", None) if re.search(r"為替|円安|円高", text) else None
    base = codes[0]
    if wanted and wanted != base:
        quote = wanted
    elif len(codes) > 1:
        quote = codes[1]
    elif base == "JPY":
        # 「1万円は何ドル」は上で2つ見つかる。円だけなら、為替と言っている時だけドル円で答える
        if "為替" not in text:
            return None
        base, quote = "USD", "JPY"
    else:
        quote = "JPY"
    if base == "JPY" and amount is None:
        base, quote = quote, base  # 「円ドル」も、1ドルが何円かで答える
    return base, quote, amount


def _number(value: float) -> str:
    digits = 2 if abs(value) >= 1 else 4
    text = f"{value:,.{digits}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def _money(value: float, code: str) -> str:
    return f"{_number(value)}{'円' if code == 'JPY' else NAMES[code]}"


class Exchange(PoliteClient):
    name = "exchange"
    source = "Frankfurter"
    CACHE_SEC = 1800.0

    def __init__(self, *args, today=lambda: dt.datetime.now(JST).date(), **kwargs):
        super().__init__(*args, **kwargs)
        self._today = today

    def search(self, query: str) -> List[Dict] | None:
        """為替の質問でなければ None（ほかの検索先に任せる）"""
        asked = parse_rate_question(query)
        if asked is None:
            return None
        base, quote, amount = asked
        since = self._today() - dt.timedelta(days=7)
        url = API + "?" + urllib.parse.urlencode({"from": since.isoformat(), "base": base, "quotes": quote})
        rows = sorted(json.loads(self.get(url)), key=lambda row: row["date"])
        rates = [(dt.date.fromisoformat(row["date"]), float(row["rate"])) for row in rows
                 if row.get("quote") == quote]
        if not rates:
            raise NotAnswerable(f"{NAMES[base]}と{NAMES[quote]}の値がありません")
        day, rate = rates[-1]
        # ウォンや円が元の時は、1単位では小さすぎて読めない
        unit = 100 if rate < 0.1 else 1
        lines = []
        if amount is not None and amount != unit:
            lines.append(f"{_money(amount, base)}は、約{_money(amount * rate, quote)}。")
        lines.append(
            f"{_money(unit, base)} = {_money(rate * unit, quote)}"
            f"（{day.month}月{day.day}日の参考値。1日1回の値で、今この瞬間の値ではない）。"
        )
        if len(rates) > 1:
            past_day, past = rates[0]
            lines.append(f"{past_day.month}月{past_day.day}日は{_money(past * unit, quote)}。")
        return [
            {
                "title": f"{NAMES[base]}と{NAMES[quote]}の為替",
                "source": self.source,
                "locator": day.isoformat(),
                "url": "https://frankfurter.dev/",
                "text": "\n".join(lines),
            }
        ]
