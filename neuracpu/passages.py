"""見つかった本文から、質問に合う要点だけを字数の中で抜き出す。

検索サーバー（search_server.py）が手元の資料と Web の本文に、CLI が短い根拠（evidence.py）に使う。
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Dict, List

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


def evidence_heading(tokens_of, query: str, result: Dict, evidence: str) -> Dict[str, str]:
    """抜き出した文 evidence がどの見出しの下にあるか。{"heading": 見出し, "heading_id": HTML の id} を返す。

    1つの箇所が複数の節にまたがる時は、抜き出した文が質問と一番よく重なる節を選ぶ。箇所の先頭の
    見出しにすると、前の節の終わりが少し入っただけで違う節になった（2つの資料の69件で、正しい節は
    先頭の見出しで30件、この方法で69件。2026-12-16）。見出しが分からなければ空の文字を返す
    """
    text, headings = result.get("text", ""), result.get("headings") or []
    query_tokens = set(tokens_of(query))
    kept_text = "".join(evidence.split())
    best, best_key = None, None
    for index, heading in enumerate(headings):
        end = headings[index + 1].offset if index + 1 < len(headings) else len(text)
        lines = [p.strip() for p in re.split(r"\n+|(?<=。)", text[heading.offset : end])]
        kept = [p for p in lines if len(p) >= 2 and "".join(HEADING.sub("", p).split()) in kept_text]
        overlap = len(query_tokens.intersection(tokens_of("\n".join([heading.title, *kept])))) if kept else 0
        key = (overlap, sum(len(p) for p in kept))
        if best_key is None or key > best_key:
            best, best_key = heading, key
    return {"heading": best.title if best else "", "heading_id": best.anchor if best else ""}


def line_range(result: Dict) -> str:
    """NeuraCPU の位置 "manual.html:181-204" を "181-204行" にする（出典の名前と重ねない）"""
    locator = str(result.get("locator", ""))
    name = Path(str(result.get("path", ""))).name
    if name and locator.startswith(f"{name}:"):
        locator = locator[len(name) + 1 :]
    return f"{locator}行" if re.fullmatch(r"\d+(-\d+)?", locator) else locator
