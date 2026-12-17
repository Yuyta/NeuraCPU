"""日本の天気予報（気象庁のホームページが画面に使う JSON。API キーは要らない）。

仕様が公開されたデータではないので、形が変わることがある。その時は検索の失敗として理由を返す。
"""

from __future__ import annotations

import datetime as dt
import json
import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, List

from .polite_http import NotAnswerable, PoliteClient

BOSAI = "https://www.jma.go.jp/bosai"
JST = dt.timezone(dt.timedelta(hours=9))

ASKS_WEATHER = re.compile(r"天気|気温|降水確率|(雨|雪)(は|が|も)?(降|ふ)|傘|何度まで(上|下)が")
# 予報では答えられない質問（過去、理由、言葉の意味）と、天気の付く別の言葉
NOT_FORECAST = re.compile(
    r"なぜ|どうして|理由|とは|意味|仕組み|作り方|歴史|平均|記録|史上|過去|昨日|おととい|先週|先月|去年|昨年|"
    r"\d{4}年|天気図|天気の子|天気雨|(?<![明今\d])日傘"
)
# この2つの地域の予報は、隣の地域のファイルに入っている
OFFICE_FILE = {"014030": "014100", "460040": "460100"}
HOKKAIDO_CLASS10 = "016010"  # 「北海道」だけの時は札幌のある石狩地方
SUFFIXES = "都道府県市区町村"
# 市区町村の名前の後に続いたら、別の場所とみなす字（「富士山」の「富士」は富士市ではない）
NOT_AFTER_PLACE = tuple("山岳川湖島" + SUFFIXES)
WEEKDAYS = "月火水木金土日"
MAIN_WEATHER = {"1": "晴れ", "2": "くもり", "3": "雨", "4": "雪"}
# 週間予報の天気の番号と名前（気象庁のページの表のまま）
TELOPS = dict(
    (item[:3], item[3:])
    for item in (
        "100晴 101晴時々曇 102晴一時雨 103晴時々雨 104晴一時雪 105晴時々雪 106晴一時雨か雪 107晴時々雨か雪 "
        "108晴一時雨か雷雨 110晴後時々曇 111晴後曇 112晴後一時雨 113晴後時々雨 114晴後雨 115晴後一時雪 "
        "116晴後時々雪 117晴後雪 118晴後雨か雪 119晴後雨か雷雨 120晴朝夕一時雨 121晴朝の内一時雨 "
        "122晴夕方一時雨 123晴山沿い雷雨 124晴山沿い雪 125晴午後は雷雨 126晴昼頃から雨 127晴夕方から雨 "
        "128晴夜は雨 130朝の内霧後晴 131晴明け方霧 132晴朝夕曇 140晴時々雨で雷を伴う 160晴一時雪か雨 "
        "170晴時々雪か雨 181晴後雪か雨 200曇 201曇時々晴 202曇一時雨 203曇時々雨 204曇一時雪 205曇時々雪 "
        "206曇一時雨か雪 207曇時々雨か雪 208曇一時雨か雷雨 209霧 210曇後時々晴 211曇後晴 212曇後一時雨 "
        "213曇後時々雨 214曇後雨 215曇後一時雪 216曇後時々雪 217曇後雪 218曇後雨か雪 219曇後雨か雷雨 "
        "220曇朝夕一時雨 221曇朝の内一時雨 222曇夕方一時雨 223曇日中時々晴 224曇昼頃から雨 225曇夕方から雨 "
        "226曇夜は雨 228曇昼頃から雪 229曇夕方から雪 230曇夜は雪 231曇海上海岸は霧か霧雨 "
        "240曇時々雨で雷を伴う 250曇時々雪で雷を伴う 260曇一時雪か雨 270曇時々雪か雨 281曇後雪か雨 300雨 "
        "301雨時々晴 302雨時々止む 303雨時々雪 304雨か雪 306大雨 308雨で暴風を伴う 309雨一時雪 311雨後晴 "
        "313雨後曇 314雨後時々雪 315雨後雪 316雨か雪後晴 317雨か雪後曇 320朝の内雨後晴 321朝の内雨後曇 "
        "322雨朝晩一時雪 323雨昼頃から晴 324雨夕方から晴 325雨夜は晴 326雨夕方から雪 327雨夜は雪 "
        "328雨一時強く降る 329雨一時みぞれ 340雪か雨 350雨で雷を伴う 361雪か雨後晴 371雪か雨後曇 400雪 "
        "401雪時々晴 402雪時々止む 403雪時々雨 405大雪 406風雪強い 407暴風雪 409雪一時雨 411雪後晴 413雪後曇 "
        "414雪後雨 420朝の内雪後晴 421朝の内雪後曇 422雪昼頃から雨 423雪夕方から雨 425雪一時強く降る "
        "426雪後みぞれ 427雪一時みぞれ 450雪で雷を伴う"
    ).split()
)


def telop(code: str) -> str:
    """天気の番号を読める文にする。表にない番号は、百の位の天気だけを返す"""
    name = TELOPS.get(code)
    if name is None:
        return MAIN_WEATHER.get(code[:1], "")
    name = re.sub(r"(?<!午)後", "のち", name).replace("曇", "くもり").replace("晴", "晴れ")
    return re.sub(r"(?<=^くもり)(?=[朝昼夕夜日海])|(?<=^晴れ)(?=[朝昼夕夜午山明])|(?<=^[雨雪])(?=[朝昼夕夜])", "、", name)


def weather_text(text: str) -> str:
    """「くもり　朝　から　昼過ぎ　雨」→「くもり、朝から昼過ぎ雨」"""
    text = text.strip().replace("　後　", "のち")
    text = re.sub(r"　(?=未明|明け方|朝|昼|夕|夜|所により)", "、", text, count=1)
    return re.sub(r"　(?=所により|\S+　では)", "、", text).replace("　", "")


@dataclass(frozen=True)
class Place:
    label: str  # 「東京都 東京地方」
    class10: str
    office: str


class Areas:
    """気象庁の地域の表（都道府県 → 予報の地域 → 市区町村）から、質問の地名を探す"""

    def __init__(self, area: Dict, forecast_area: Dict, week_area: Dict):
        self.offices = area["offices"]
        self.class10s = area["class10s"]
        self.points = {e["class10"]: e["amedas"] for entries in forecast_area.values() for e in entries}
        self.week = week_area
        self._names: Dict[str, List[tuple]] = {}  # 名前 → [(優先, class10)]
        class15s = area["class15s"]
        cities = [(c["name"], class15s[c["parent"]]["parent"]) for c in area["class20s"].values()]
        whole = [city for city in cities if city[0][-1] in SUFFIXES]
        # 警報の単位で分かれた市（「大津市南部」「神戸市灘区」）は、市の名前で引けるようにする
        split = [(found.group(1) or found.group(2), class10) for name, class10 in cities
                 if (found := re.match(r"(.+?[市町村])[^市区町村]+$|(.+市).+区$", name))]
        for name, class10 in whole + split:
            self._add(name, 0, class10)
            # 「札幌」「渋谷」。「港」「津」のような1字は、ほかの言葉と区別できないので使わない
            if len(name) >= 3:
                self._add(name[:-1], 1 + "市区町村".find(name[-1]), class10)
        for code, region in self.class10s.items():
            # 「佐渡」「十勝」。「南部」のような名前は、都道府県と一緒の時だけ使う（_region）
            name = re.sub(r"(地方|諸島)$", "", region["name"])
            if len(name) >= 2 and not re.search(r"部|内陸|沿岸|山沿い|平地|山地|・", name):
                self._add(name, 5, code)
        for code, office in self.offices.items():
            name = office["name"].split("（")[0]
            if name[-1] in "都府県":
                first = forecast_area[code][0]["class10"]
                capital = self._names.get(name[:-1], [])
                same = [c for _, c in capital if self.class10s[c]["parent"] == code]
                self._add(name, 0, (same or [first])[0])
                self._add(name[:-1], 0, (same or [first])[0])
        self._add("北海道", 0, HOKKAIDO_CLASS10)
        self._add("沖縄県", 0, forecast_area["471000"][0]["class10"])
        self._add("沖縄", 0, forecast_area["471000"][0]["class10"])
        self._pattern = re.compile("|".join(sorted(map(re.escape, self._names), key=len, reverse=True)))

    def _add(self, name: str, priority: int, class10: str) -> None:
        self._names.setdefault(name, []).append((priority, class10))

    def _prefecture(self, class10: str) -> str:
        office = self.class10s[class10]["parent"]
        if office.startswith("01"):
            return "北海道"
        if office.startswith("47"):
            return "沖縄県"
        return "鹿児島県" if office.startswith("46") else self.offices[office]["name"]

    def find(self, query: str) -> tuple[Place, str]:
        """(場所, 地名を除いた質問)。見つからない時や、1つに決まらない時は NotAnswerable"""
        found = []
        rest, end = [], 0
        for match in self._pattern.finditer(query):
            name = match.group()
            # 表にない「神戸市」を、「神戸」で神戸町と読まない（表にあれば長い名前で当たっている）
            if name[-1] not in SUFFIXES and query[match.end() : match.end() + 1] in NOT_AFTER_PLACE:
                continue
            found.append(name)
            rest.append(query[end : match.start()])
            end = match.end()
        if not found:
            raise NotAnswerable("天気を調べる場所が分かりません（日本の都道府県か市区町村の名前を入れてください）")
        rest = "".join(rest) + query[end:]
        prefectures = {p for name in found for p in [self._prefecture(self._names[name][0][1])]
                       if name in (p, p[:-1])}
        # 都道府県と市区町村の両方があれば、市区町村を使う
        cities = [n for n in found if not any(n in (p, p[:-1]) for p in prefectures)]
        name = max(cities or found, key=len)
        options = self._names[name]
        if cities and prefectures:
            inside = [o for o in options if self._prefecture(o[1]) in prefectures]
            options = inside or options
        best = min(priority for priority, _ in options)
        codes = list(dict.fromkeys(code for priority, code in options if priority == best))
        if len({self._prefecture(code) for code in codes}) > 1:
            where = "、".join(dict.fromkeys(self._prefecture(code) for code in codes))
            raise NotAnswerable(f"「{name}」は複数あります（{where}）。都道府県の名前も入れてください")
        code = codes[0]
        if not cities:
            code = self._region(code, rest) or code
        prefecture, region = self._prefecture(code), self.class10s[code]["name"]
        label = prefecture if region == prefecture else f"{prefecture} {region}"
        return Place(label, code, self.class10s[code]["parent"]), rest

    def _region(self, class10: str, rest: str) -> str | None:
        """「静岡県の西部」のように、都道府県に続けて地域を言った時の地域"""
        prefecture = self._prefecture(class10)
        for code, region in self.class10s.items():
            name = region["name"].removesuffix("地方")
            if name in rest and self._prefecture(code) == prefecture:
                return code
        return None


def asked_days(text: str, today: dt.date) -> List[dt.date] | None:
    """質問が聞いている日。日を言っていなければ None"""
    def after(days: int) -> dt.date:
        return today + dt.timedelta(days=days)

    if found := re.search(r"(\d{1,2})月(\d{1,2})日", text):
        for year in (today.year, today.year + 1):
            try:
                day = dt.date(year, int(found.group(1)), int(found.group(2)))
            except ValueError:
                raise NotAnswerable(f"{found.group()} という日はありません") from None
            if day >= today:
                return [day]
    if found := re.search(r"(\d{1,2})日後", text):
        return [after(int(found.group(1)))]
    if found := re.search(r"(?<!\d)(\d{1,2})日(?!間)", text):
        for offset in range(62):
            if after(offset).day == int(found.group(1)):
                return [after(offset)]
    monday = after(-today.weekday())
    if found := re.search(rf"(来週|再来週)?の?([{WEEKDAYS}])曜", text):
        target = WEEKDAYS.index(found.group(2))
        if found.group(1):
            return [monday + dt.timedelta(days=(7 if found.group(1) == "来週" else 14) + target)]
        return [after((target - today.weekday()) % 7)]
    if re.search(r"週末|土日", text):
        weekend = [monday + dt.timedelta(days=d + (7 if "来週" in text else 0)) for d in (5, 6)]
        return [day for day in weekend if day >= today]
    if re.search(r"来週", text):
        return [monday + dt.timedelta(days=7 + d) for d in range(7)]
    if re.search(r"週間|今週|これから先|7日間", text):
        return [after(d) for d in range(8)]
    for pattern, days in ((r"しあさって|明々後日", 3), (r"あさって|明後日", 2), (r"明日|あした|あす", 1),
                          (r"今日|きょう|本日|今夜|今晩|今から|これから|今の", 0)):
        if re.search(pattern, text):
            return [after(days)]
    return None


def daily_forecast(data: List[Dict], place: Place, areas: Areas) -> Dict[dt.date, Dict]:
    """予報の JSON を、日ごとの {weather, pops, max, min} にまとめる"""
    days: Dict[dt.date, Dict] = {}

    def rows(series: Dict, codes: List[str], key: str):
        for code in codes:
            for area in series["areas"]:
                if area["area"]["code"] == code and key in area:
                    return [(dt.datetime.fromisoformat(t), v) for t, v in zip(series["timeDefines"], area[key]) if v]
        return []

    def put(when: dt.datetime, key: str, value) -> None:
        days.setdefault(when.date(), {}).setdefault(key, value)

    short = data[0]["timeSeries"]
    issued = dt.datetime.fromisoformat(data[0]["reportDatetime"])
    for when, text in rows(short[0], [place.class10], "weathers"):
        put(when, "weather", weather_text(text))
    for when, value in rows(short[1], [place.class10], "pops"):
        days.setdefault(when.date(), {}).setdefault("pops", []).append((when.hour, int(value)))
    for when, value in rows(short[2], areas.points.get(place.class10, []), "temps"):
        # 0時が朝の最低、9時が日中の最高。発表した日の0時の値は、最低気温ではない（最高と同じ値が入る）
        if when.hour == 9:
            put(when, "max", int(value))
        elif when.date() > issued.date():
            put(when, "min", int(value))
    if len(data) > 1:
        weekly, temps = data[1]["timeSeries"][:2]
        wanted = [place.class10, *reversed(areas.week.get(place.class10, [])), place.office]
        codes = [area["area"]["code"] for area in weekly["areas"]]
        code = next((c for c in wanted if c in codes), codes[0])
        for when, value in rows(weekly, [code], "weatherCodes"):
            put(when, "weather", telop(value))
        for when, value in rows(weekly, [code], "pops"):
            put(when, "pops", [(0, int(value))])
        # 気温の地点は、天気の地域と同じ順に並んでいる
        point = temps["areas"][min(codes.index(code), len(temps["areas"]) - 1)]["area"]["code"]
        for when, value in rows(temps, [point], "tempsMax"):
            put(when, "max", int(value))
        for when, value in rows(temps, [point], "tempsMin"):
            put(when, "min", int(value))
    return {day: values for day, values in sorted(days.items()) if values.get("weather")}


def day_name(day: dt.date, today: dt.date) -> str:
    near = {0: "今日 ", 1: "明日 ", 2: "あさって "}.get((day - today).days, "")
    return f"{near}{day.month}月{day.day}日({WEEKDAYS[day.weekday()]})"


def day_line(day: dt.date, values: Dict, today: dt.date, by_hour: bool) -> str:
    parts = [values["weather"]]
    if "max" in values:
        parts.append(f"最高{values['max']}度")
    if "min" in values:
        parts.append(f"最低{values['min']}度")
    pops = values.get("pops", [])
    if by_hour and len(pops) > 1:
        parts.append("降水確率 " + "・".join(f"{hour}〜{hour // 6 * 6 + 6}時{value}%" for hour, value in pops))
    elif pops:
        parts.append(f"降水確率 {max(value for _, value in pops)}%")
    return f"{day_name(day, today)}: " + "。".join(parts) + "。"


class Weather(PoliteClient):
    name = "weather"
    source = "気象庁"
    MIN_INTERVAL_SEC = 0.2  # 最初の1回は地域の表と予報の4つを続けて取る。その後は1回だけ
    AREA_CACHE_SEC = 7 * 24 * 3600.0

    def __init__(self, *args, now=lambda: dt.datetime.now(JST), **kwargs):
        super().__init__(*args, **kwargs)
        self._now = now
        self._areas: tuple | None = None

    def _area_tables(self) -> Areas:
        raw = [
            self.get(f"{BOSAI}/{path}.json", self.AREA_CACHE_SEC)
            for path in ("common/const/area", "forecast/const/forecast_area", "forecast/const/week_area05")
        ]
        if self._areas is None or self._areas[0] != raw:
            self._areas = (raw, Areas(*(json.loads(body) for body in raw)))
        return self._areas[1]

    def search(self, query: str) -> List[Dict] | None:
        """天気予報の質問でなければ None（ほかの検索先に任せる）"""
        text = unicodedata.normalize("NFKC", query)
        if not ASKS_WEATHER.search(text) or NOT_FORECAST.search(text):
            return None
        areas = self._area_tables()
        place, rest = areas.find(text)
        today = self._now().date()
        wanted = asked_days(rest, today)
        office = OFFICE_FILE.get(place.office, place.office)
        data = json.loads(self.get(f"{BOSAI}/forecast/data/forecast/{office}.json"))
        days = {d: v for d, v in daily_forecast(data, place, areas).items() if d >= today}
        if not days:
            raise NotAnswerable(f"{place.label}の予報がまだありません")
        picked = list(days)[:3] if wanted is None else [d for d in wanted if d in days]
        if not picked:
            last = max(days)
            raise NotAnswerable(f"予報があるのは{last.month}月{last.day}日までです")
        issued = dt.datetime.fromisoformat(data[0]["reportDatetime"])
        lines = [f"{place.label}の天気予報（気象庁、{issued.month}月{issued.day}日{issued.hour}時発表）"]
        lines += [day_line(day, days[day], today, by_hour=len(picked) == 1) for day in picked]
        return [
            {
                "title": f"{place.label}の天気予報",
                "source": self.source,
                "locator": issued.strftime("%Y-%m-%d %H:%M"),
                "url": f"{BOSAI}/forecast/#area_type=offices&area_code={office}",
                "text": "\n".join(lines),
            }
        ]
