"""モデルが書いた式の検算（長考で使う）。LLM は使わない。

- wrong_sums: 「700円×2 + 300円 = 2,000円」「9時40分 + 90分 = 11時」のような行を計算し直す
- wrong_end_time: 「9時40分に始まると何時に終わる？」の答えが、メモで足した時間と合うかを見る

正しい式まで直させると答えが壊れるので、読み方がはっきりしない式（1km と 500m のように、同じものを測る別の単位が
混ざる式など）は見逃す。
"""
from __future__ import annotations

import ast
import operator
import re
import unicodedata
from typing import List, Optional, Tuple

_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
# 同じものを測る別の単位。混ざっていれば、数だけを足しても合わない
_SAME_KIND = (("km", "m", "cm", "mm"), ("kg", "g", "mg", "t"), ("l", "ml", "dl", "リットル", "ミリリットル"),
              ("億", "万", "千", "円"), ("年", "か月", "ヶ月", "週間", "週", "日"))
_NUMBER = r"\d[\d,]*(?:\.\d+)?"
_LABEL = re.compile(r"\[[\d,\s]+\]|^\s*\d+[.)]\s+", re.M)  # 出典の番号と、箇条書きの番号
_UNIT = re.compile(_NUMBER + r"\s*([a-z]+|[^\W\d_a-z]{1,7})", re.I)
# 9:40／1時間30分・1時間半／9時40分・9時半／30分（「3分の1」は除く）
_TIME = re.compile(r"(?P<h1>\d{1,2}):(?P<m1>\d{2})(?!\d)"
                   r"|(?P<hours>\d+(?:\.\d+)?)\s*時間(?:\s*(?P<m2>\d+)\s*分|(?P<half2>半))?"
                   r"|(?P<h3>\d{1,2})\s*時(?!間)(?:\s*(?P<m3>\d{1,2})\s*分|(?P<half3>半))?"
                   r"|(?P<minutes>\d+(?:\.\d+)?)\s*分(?!の)")
_HALF_DAY = 12 * 60  # 午前・午後は書かないことが多いので、時刻は 12 時間で一周とみなして比べる
_ASKS_END = re.compile(r"何時(?:何分)?(?:ごろ|頃)?(?:に|まで)?\s*(?:終わ|着|到着|戻|帰|でき|仕上|完成|なる|なり|かか)")


def _evaluate(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_evaluate(node.left), _evaluate(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_evaluate(node.operand)
    raise ValueError("四則演算だけの式ではありません")


def _calculate(text: str) -> Tuple[str, Optional[float]]:
    """(数と記号だけの式, 結果)。式でなければ結果は None"""
    expression = re.sub(r"[^\d.+*/()-]", "", text).strip()
    if len(expression) > 80 or not re.search(r"\d\)*[+*/-]+\(*\d", expression):
        return expression, None
    try:
        return expression, _evaluate(ast.parse(expression, mode="eval"))
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError, RecursionError):
        return expression, None


def _minutes(match: re.Match) -> Tuple[float, bool]:
    """(分, 時刻か)。時刻は 0 時からの分"""
    part = match.groupdict()
    if part["minutes"]:
        return float(part["minutes"]), False
    if part["hours"]:
        return float(part["hours"]) * 60 + (30 if part["half2"] else int(part["m2"] or 0)), False
    if part["h1"]:
        return int(part["h1"]) * 60 + int(part["m1"]), True
    return int(part["h3"]) * 60 + (30 if part["half3"] else int(part["m3"] or 0)), True


def _clocks(text: str) -> List[float]:
    return [minutes for minutes, is_clock in map(_minutes, _TIME.finditer(text)) if is_clock]


def _in_minutes(text: str) -> str:
    return _TIME.sub(lambda match: f" {_minutes(match)[0]:g} ", text)


def _show_time(minutes: float, is_clock: bool) -> str:
    hours, rest = divmod(minutes % (24 * 60) if is_clock else minutes, 60)
    if is_clock:
        return f"{hours:.0f}時{rest:.0f}分" if rest else f"{hours:.0f}時"
    return f"{minutes:g}分" + (f"（{hours:.0f}時間{f'{rest:g}分' if rest else ''}）" if hours else "")


def _mixes_units(line: str) -> bool:
    units = {match.group(1).lower() for match in _UNIT.finditer(line)}
    for kind in _SAME_KIND:
        found = {max((name for name in kind if unit.startswith(name)), key=len, default="") for unit in units}
        if len(found - {""}) > 1:
            return True
    return False


def _equations(text: str) -> List[str]:
    """式を1つずつに分ける。「2026 - 2015 = 11年、2026 - 2009 = 17年」は2つの式"""
    found: List[str] = []
    for line in text.splitlines():
        parts = re.split(r"[、。;]", line)
        if sum("=" in part for part in parts) > 1:
            found += parts
        else:
            found.append(line)
    return [part for part in found if "=" in part]


def _wrong_time(left: str, right: str) -> Optional[str]:
    """時間の入った式の誤り。合っているか、確かめられなければ空。時間の式でなければ None"""
    clocks, stated = len(_clocks(left)), _TIME.search(right)
    _, value = _calculate(_in_minutes(left))
    if not stated or value is None or not _TIME.search(left):
        return "" if clocks else None
    is_clock = clocks == 1  # 時刻 + 時間 は時刻、時刻 - 時刻 は時間になる
    if is_clock and not _clocks(right):
        return ""
    gap = abs(value - _minutes(stated)[0])
    if (min(gap % _HALF_DAY, -gap % _HALF_DAY) if is_clock else gap) < 0.5:
        return ""
    return f"{left.strip()} = {_show_time(value, is_clock)}".replace("*", "×").replace("/", "÷")


def wrong_sums(text: str) -> List[str]:
    """「700円×2 + 300円 = 2,000円」のような行を計算し直し、結果が違う式だけを、正しい結果を付けて返す"""
    wrong = []
    plain = unicodedata.normalize("NFKC", text).replace("×", "*").replace("÷", "/").replace("−", "-")
    for line in _equations(_LABEL.sub("", plain)):
        sides = line.split("=")
        # 前置きと箇条書きの印を外す。「計算: -5 + 8」のマイナスは残す
        left = re.sub(r"^[^\d(]*?(?::\s*(?=-\d)|(?=[\d(]))", "", sides[0]).strip()
        expression, value = _calculate(left.split(":")[-1] if not _TIME.search(left) else left)
        stated = re.search(_NUMBER, sides[-1])
        time_error = _wrong_time(left, sides[-1])
        if value is None or not stated or time_error == "":
            continue
        # 割り算は丸めて書くことがあるので、書かれた桁までが合っていればよい
        number = stated.group().replace(",", "")
        digits = len(number.partition(".")[2])
        gap = abs(value - float(number))
        if gap <= (0.5001 * 10 ** -digits if "/" in expression else 1e-6):
            continue
        if time_error:
            wrong.append(time_error)
        elif not _mixes_units(line) and len({kind for kind in ("時間", "分", "秒") if re.search(rf"\d\s*{kind}", line)}) < 2:
            shown = f"{value:.2f}".rstrip("0").rstrip(".")
            wrong.append(f"{expression.replace('*', '×').replace('/', '÷')} = {shown}")
    return wrong


def wrong_end_time(question: str, draft: str, answer: str) -> Optional[str]:
    """始まる時刻から終わる時刻を聞く質問で、メモの「30 + 60 = 90」（分）と答えの時刻が合わなければ、正しい式を返す"""
    question, draft, answer = (unicodedata.normalize("NFKC", text) for text in (question, draft, answer))
    starts, sums = _clocks(question), _equations(_LABEL.sub("", draft))
    if len(starts) != 1 or not _ASKS_END.search(question) or not sums or _clocks(sums[-1]):
        return None
    left = re.sub(r"^[^\d]*:", "", sums[-1].split("=")[0])
    if not re.fullmatch(r"\s*\d+(?:分)?(?:\s*\+\s*\d+(?:分)?)+\s*", left):
        return None
    parts = re.findall(r"\d+", left)
    ends = [clock for clock in _clocks(answer) if clock != starts[0]]
    if len(ends) != 1 or not all(re.search(rf"(?<!\d){part}\s*分(?!の)", draft) for part in parts):
        return None
    total = sum(map(int, parts))
    if (starts[0] + total - ends[0]) % _HALF_DAY == 0:
        return None
    return f"{_show_time(starts[0], True)} + {total}分 = {_show_time(starts[0] + total, True)}"
