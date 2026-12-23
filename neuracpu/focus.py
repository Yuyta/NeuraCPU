"""長考（tasks/deep_qa.py）に読ませる資料を、質問と関係のあるものだけに絞る。LLM は使わない。

synthesis.collect はいつも5件ほどを渡すが、数えるとその6割は質問と関係がなかった。小さなモデルは、関係のない資料の
値を答えに混ぜることがあり、読む時間もかかる。そこで、並べ替え用の小さなモデル（cpu_reranker.py）で選ぶ。

1. 候補を広めに集め、文ごとに質問と合うかを見て、一番合う箇所に近い点数の箇所を残す
2. 質問に出る固有の名前（型番など）が題名か本文にある箇所は、点数が低くても残す
3. よく合う箇所は、すぐ前と後ろも読む（答えの段落に、質問の言葉が出てこないことがある）
4. 残した文に出る、質問にはない固有の名前をたどって、別の箇所を足す
5. 残した箇所から、質問に合う段落だけを抜き出す

手元の資料の言葉は Web に送らない。たどる先は、手元の資料と、質問で見つけた Web の記事だけ。
"""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Sequence, Set, Tuple

from .passages import HEADING, best_passages, line_range
from .search_profile import DEFAULT_SEARCH_PROFILE, is_relevant
from .synthesis import (_HEADER_DATE, LOCAL, _iso, _linking_words, find_conflicts, settled_texts, stated_date,
                        web_kind)

# 一番合う箇所との点数の差がこれ以内なら残す。点数の尺度はモデルで違うので、測ったモデルだけを使う
GAPS = {"japanese-xsmall": 4.0}
LOCAL_CANDIDATES = 8
WEB_CANDIDATES = 6
WEB_READ = 3          # 本文まで読む Web の記事の数
WEB_LEAD_CHARS = 300  # どの記事を読むかを決めるのに、点数を付ける字数
WEB_CHARS = 1200      # Web の記事のうち、点数を付ける字数
MOST = 5              # 読ませる箇所の数（たどって足す分を含む）
LEAST = 3             # 点数が離れていても、上位のこの数までは読ませる
NAMED_CANDIDATES = 4  # 質問の固有の名前があるのに検索で見つからず、候補に足す箇所の数
WIDENED = 2           # 前後も読む箇所の数
LINKED = 2            # たどって足す箇所の数
LINKED_CHUNKS = 4     # たどった先が題名だけで分かった時に、その資料から読む箇所の数
NAMED = 4             # この数以下の資料にしか出ない語を、固有の名前とみなす
SOURCE_CHARS = 260    # 1つの箇所から読ませる字数
MIN_SOURCE_CHARS = 60
PIECE_CHARS = 60      # この字数まで続きの文をまとめて点数を付ける。1文ずつより約3倍速く、選ばれる文はほぼ同じ

PARAGRAPH = re.compile(r"\n\s*\n|\n(?=#{1,6}\s)")
_KANJI, _HIRAGANA, _KATAKANA = "㐀-鿿々", "ぁ-ん", "゠-ヿー"
_NAME = re.compile(
    rf"[A-Za-z.\-]{{3,}}|[{_KATAKANA}]{{3,}}.*|[{_KANJI}]{{3,}}|.*[{_KATAKANA}]{{2,}}[{_KANJI}].*"
    rf"|.*[{_KANJI}{_HIRAGANA}][{_KATAKANA}]{{2,}}.*|.*[{_KANJI}][{_HIRAGANA}]{{1,4}}|[{_HIRAGANA}]{{3,}}")


class Unit(NamedTuple):
    section: str  # 見出し。なければ空
    text: str
    block: int = 0  # 何番目の段落か（見出しか空行で変わる）


def is_name(word: str) -> bool:
    """型番や固有の名前らしい語か。「必要」「一覧」のような短い普通の語や、数量は除く"""
    if word[:1].isdigit():
        return False
    return bool(re.search(r"[A-Za-z]", word) and re.search(r"\d", word) or _NAME.fullmatch(word))


def linking_words(text: str) -> Set[str]:
    """つながりに使う語。漢字・カタカナ・英数字の語に、ひらがなの混じる名前（けやきホール、「くも」など）を足す"""
    names = re.findall(rf"[{_HIRAGANA}]{{2,4}}[ァ-ヴー]{{2,}}", text)
    names += [name[1:] for name in names if re.match(rf"[はがのをにでとも][{_HIRAGANA}]{{2}}", name)]  # 「会場はけやきホール」
    names += re.findall(rf"([{_KANJI}]{{1,3}}[{_HIRAGANA}]{{1,4}})(?:さん|氏|先生)", text)
    names += re.findall(r"「([^」\n]{2,12})」", text)
    names += re.findall(r"(?:^|[。\n])\s*([^\s。、:：]{3,12})[:：]", text)
    return _linking_words(text) | set(names)


def split_units(text: str, section: str = "") -> List[Unit]:
    """文（箇条書きや表は行）に分け、どの見出しの、どの段落にあるかを付ける"""
    units: List[Unit] = []
    for block, paragraph in enumerate(PARAGRAPH.split(text)):
        for part in re.split(r"\n+|(?<=[。！？])", paragraph):
            part = part.strip()
            if HEADING.match(part):
                section = HEADING.sub("", part)
            elif len(part) >= 2:
                units.append(Unit(section, part, block))
    return units


def join_units(units: Sequence[Unit]) -> str:
    """見出しは、変わった所にだけ付ける"""
    lines, section = [], ""
    for unit in units:
        lines.append(f"{unit.section}: {unit.text}" if unit.section and unit.section != section else unit.text)
        section = unit.section
    return "\n".join(lines)


def excerpt(units: Sequence[Unit], scores: Sequence[float], names: Set[str], floor: float, max_chars: int) -> List[int]:
    """読ませる文の番号。名前の出る段落、点数の高い段落の順に、段落ごと取る（文だけを抜くと、主語や続きが落ちる）

    2つ目からの段落は、名前が出るか、点数が floor 以上の時だけ取る。入りきらない段落からは、合う文とその次の文を取る
    """
    named = [any(name in f"{unit.section}\n{unit.text}" for name in names) for unit in units]
    blocks: Dict[int, List[int]] = {}
    for index, unit in enumerate(units):
        blocks.setdefault(unit.block, []).append(index)

    def fit(index: int) -> Tuple[bool, float]:
        return named[index], scores[index]

    chosen: Set[int] = set()
    room = max_chars
    for members in sorted(blocks.values(), key=lambda members: max(map(fit, members)), reverse=True):
        if chosen and max(map(fit, members)) < (False, floor):
            break
        if sum(len(units[index].text) for index in members) <= room:
            picked = members
        else:
            picked = []
            for index in sorted(members, key=fit, reverse=True):
                for near in (index, index + 1):
                    size = len(units[near].text) if near in members else 0
                    if near in members and near not in picked and (size <= room or not (chosen or picked)):
                        picked.append(near)
                        room -= size
            room += sum(len(units[index].text) for index in picked)
        chosen.update(picked)
        room -= sum(len(units[index].text) for index in picked)
    return sorted(chosen)


class _Pool:
    """たどる先になる箇所と、その語。語が珍しいかは、出てくる資料（ファイルか記事）の数で決める"""

    def __init__(self, documents: Sequence[Dict[str, Any]], words: Sequence[Set[str]]):
        self.documents, self.words = documents, words
        by_file: Dict[str, Set[str]] = {}
        for document, found in zip(documents, words):
            by_file.setdefault(document["key"], set()).update(found)
        self.titles = {document["key"]: linking_words(_stem(document)) for document in documents}
        self.files = len(by_file)
        self.frequency = Counter(word for found in by_file.values() for word in found)
        self.in_titles = Counter(word for found in self.titles.values() for word in found)

    def rare(self, word: str) -> bool:
        return 0 < self.frequency[word] <= NAMED

    def weight(self, word: str) -> float:
        return math.log(1 + self.files / self.frequency[word])

    def leads_to(self, document: Dict[str, Any], word: str) -> bool:
        """この語を手がかりに、この箇所へたどってよいか。1つの資料だけの題名に出る語なら、2文字の姓などでもよい"""
        return is_name(word) or (not word[:1].isdigit() and self.in_titles[word] == 1
                                 and word in self.titles[document["key"]])


def join_overlapping(texts: Sequence[str]) -> str:
    """続きの箇所を1つの文章に戻す。箇所の終わりと次の始まりは重なっている"""
    whole = texts[0]
    for text in texts[1:]:
        size = next((n for n in range(min(len(whole), len(text), 400), 9, -1) if whole.endswith(text[:n])), 0)
        whole += text[size:] if size else "\n" + text
    return whole


def shorten_page(tokens_of, question: str, text: str) -> str:
    """長いページから、質問と重なる段落を WEB_CHARS 字まで残す（段落の区切りは残す）"""
    paragraphs = [part.strip() for part in PARAGRAPH.split(text) if part.strip()]
    if len(text) <= WEB_CHARS or len(paragraphs) < 2:
        return text if len(text) <= WEB_CHARS else best_passages(tokens_of, question, text, WEB_CHARS)
    wanted = set(tokens_of(question))
    order = sorted(range(len(paragraphs)), reverse=True,
                   key=lambda n: (len(wanted & set(tokens_of(paragraphs[n]))) / math.sqrt(len(paragraphs[n]) + 20), -n))
    chosen, used = [], 0
    for n in order:
        if not chosen or used + len(paragraphs[n]) <= WEB_CHARS:
            chosen.append(n)
            used += len(paragraphs[n])
    return "\n\n".join(paragraphs[n] for n in sorted(chosen))


def _stem(document: Dict[str, Any]) -> str:
    return Path(document["title"]).stem if document["provider"] == "local" else document["title"]


def _local_documents(rag) -> Tuple[List[Dict[str, Any]], List[Set[str]]]:
    """索引の全部の箇所と、その語。索引が変わるまで使い回す"""
    cached = getattr(rag, "_focus_documents", None)
    if cached is None or cached[0] is not rag.chunks:
        heads: Dict[str, str] = {}
        for chunk in rag.chunks:
            heads.setdefault(chunk["path"], chunk["text"])
        documents = []
        for chunk in rag.chunks:
            name = Path(chunk["path"]).name
            headings = chunk.get("headings") or []
            documents.append({
                "kind": LOCAL, "title": name, "source": name, "locator": line_range(chunk), "url": "",
                "provider": "local", "date": stated_date(name, heads[chunk["path"]]), "key": chunk["path"],
                "section": headings[0].title if headings and headings[0].offset == 0 else "",
                "text": _HEADER_DATE.sub("", chunk["text"]).strip()})
        words = [linking_words(f"{_stem(d)}\n{d['section']}\n{d['text']}") for d in documents]
        cached = (rag.chunks, documents, words)
        rag._focus_documents = cached
    return cached[1], cached[2]


def _web_documents(articles: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [{"kind": web_kind(a.get("url", "")), "title": a["title"], "source": a["source"],
             "locator": a.get("locator", ""), "url": a.get("url", ""), "provider": a["provider"],
             "date": _iso(a.get("locator", "")), "key": a.get("url") or a["title"], "section": "", "text": a["text"]}
            for a in articles]


class _Reader:
    """箇所に点数を付け、続きの箇所をまとめて読む"""

    def __init__(self, question: str, score: Callable[[str, List[str]], List[float]], pool: _Pool):
        self.question, self.score, self.pool = question, score, pool
        self.known: Dict[str, float] = {}  # 箇所の重なりなどで同じ文が出ても、点数は1回だけ付ける

    def passages(self, groups: Sequence[Sequence[int]]) -> List[Dict[str, Any]]:
        """箇所の番号の組ごとに、文と点数の付いた1つの文章を作る。文章の点数は、一番高い文の点数"""
        made, lines = [], []
        for group in groups:
            documents = [self.pool.documents[index] for index in group]
            units = split_units(join_overlapping([d["text"] for d in documents]), documents[0]["section"])
            made.append({**documents[0], "chunks": list(group), "units": units, "names": set(), "filler": False,
                         "locator": "・".join(dict.fromkeys(d["locator"] for d in documents if d["locator"])),
                         "words": set().union(*(self.pool.words[index] for index in group))})
            lines.append(self._lines(_stem(documents[0]), units))
        # 長さの近い文をまとめて渡すと、余白を読む分が減って速い
        new = sorted({line for part in lines for line in part if line not in self.known}, key=len)
        self.known.update(zip(new, map(float, self.score(self.question, new) if new else [])))
        for passage, part in zip(made, lines):
            passage["scores"] = [self.known[line] for line in part]
            passage["score"] = max(passage["scores"], default=-math.inf)
        return made

    @staticmethod
    def _lines(title: str, units: Sequence[Unit]) -> List[str]:
        """文ごとの、点数を付ける文字列。題名と見出しを付け、短い文は同じ段落の続きとまとめる"""
        pieces: List[List[Unit]] = []
        for unit in units:
            if pieces and pieces[-1][0].block == unit.block and sum(len(u.text) for u in pieces[-1]) < PIECE_CHARS:
                pieces[-1].append(unit)
            else:
                pieces.append([unit])
        return [": ".join(filter(None, (title, piece[0].section, "".join(u.text for u in piece))))
                for piece in pieces for _ in piece]

    def runs(self, indexes: Sequence[int]) -> List[List[int]]:
        """同じ資料の続きの番号をまとめる"""
        groups: List[List[int]] = []
        for index in sorted(set(indexes)):
            if groups and index == groups[-1][-1] + 1 and self._file(index) == self._file(groups[-1][-1]):
                groups[-1].append(index)
            else:
                groups.append([index])
        return groups

    def around(self, chunks: Sequence[int]) -> List[int]:
        """すぐ前と後ろの箇所も足した番号"""
        near = range(max(0, chunks[0] - 1), min(len(self.pool.documents), chunks[-1] + 2))
        return [index for index in near if self._file(index) == self._file(chunks[0])]

    def _file(self, index: int) -> str:
        return self.pool.documents[index]["key"]


def focus(question: str, rag, score: Callable[[str, List[str]], List[float]], *, gap: float, web=None,
          web_names: Sequence[str] = (), max_chars: Callable[[], int] = lambda: MOST * SOURCE_CHARS,
          settle: bool = True) -> Dict[str, Any]:
    """synthesis.collect と同じ形 {"sources", "conflicts", "skipped"} を返す。

    score は（質問, 文の並び）に点数を付ける。max_chars は、読ませる字数を最後に決めるための関数（残り時間で変わる）。
    settle=False なら、食い違いで負けた側の文も残す（新旧を自分で選べるモデル用。要る文まで消すことがあるため）
    """
    from .rag_engine import _tokens

    skipped: Dict[str, str] = {}
    articles: List[Dict[str, Any]] = []
    exact = False
    if web is not None and web_names:
        try:
            articles, skipped, exact = web.ask(question, list(web_names))
        except Exception as error:
            skipped = {"web": f"{type(error).__name__}: {error}"}

    local, local_words = _local_documents(rag)
    results = rag.search(question, top_k=LOCAL_CANDIDATES, candidate_k=40)
    # 天気や為替の答えが取れた時は、はっきり関係のある手元の資料だけを足す
    if exact and results and not is_relevant(results[0], DEFAULT_SEARCH_PROFILE):
        results = []
    places = {(chunk["path"], chunk["locator"]): index for index, chunk in enumerate(rag.chunks)}
    found = [places[result["path"], result["locator"]] for result in results]

    articles = articles[:WEB_CANDIDATES]
    if articles and not exact:
        # 概要で選んでから、本文を読む（検索先のページを、要る数だけ読むため）
        leads = _web_documents([{**article, "text": article["text"][:WEB_LEAD_CHARS]} for article in articles])
        graded = _Reader(question, score, _Pool(leads, [set() for _ in leads])).passages([[n] for n in range(len(leads))])
        best = sorted(range(len(leads)), key=lambda n: -graded[n]["score"])[:WEB_READ]
        for n, article in zip(best, web.read_all([articles[n] for n in best])):
            articles[n] = {**article, "text": shorten_page(_tokens, question, article["text"])}
    online = _web_documents(articles)
    pool = _Pool([*local, *online], [*local_words, *(linking_words(f"{d['title']}\n{d['text']}") for d in online)])
    asked = linking_words(question)
    names = {word for word in asked if is_name(word) and pool.rare(word)}
    if not found and not online:
        return {"sources": [], "conflicts": [], "skipped": skipped}

    # 検索で見つからなくても、質問の固有の名前がある箇所は候補にする。本文に名前がある箇所を先にする
    missed = [] if exact else [n for n in range(len(local)) if names & local_words[n] and n not in found]
    missed.sort(key=lambda n: not any(name in local[n]["text"] for name in names))
    reader = _Reader(question, score, pool)
    groups = [*reader.runs([*found, *missed[:NAMED_CANDIDATES]]), *([n] for n in range(len(local), len(pool.documents)))]
    passages = reader.passages(groups)
    if exact:
        for passage in passages:
            passage["score"] = math.inf if passage["provider"] != "local" else passage["score"]
    passages.sort(key=lambda passage: -passage["score"])
    top = max((passage["score"] for passage in passages if passage["score"] < math.inf), default=0.0)

    def fits(passage: Dict[str, Any]) -> bool:
        return passage["score"] >= top - gap or bool(names & passage["words"])

    kept = [passage for rank, passage in enumerate(passages) if rank < LEAST or fits(passage)][:MOST]
    wide = [n for n, passage in enumerate(kept) if fits(passage) and passage["provider"] == "local"][:WIDENED]
    for passage in kept:
        passage["filler"] = not fits(passage)
    for n, passage in zip(wide, reader.passages([reader.around(kept[n]["chunks"]) for n in wide])):
        kept[n] = passage
    for passage in kept:
        passage["names"] = names
    # 手がかりは、質問に合うと言える箇所の、合う段落からだけ取る（数合わせで残した箇所からたどると、無関係な資料が増える）
    clues: Dict[int, Set[str]] = {}
    for n in [n for n, passage in enumerate(kept) if fits(passage)][:2]:
        passage = kept[n]
        read = [passage["units"][m] for m in excerpt(passage["units"], passage["scores"], names, top - gap, SOURCE_CHARS)]
        text = "\n".join(f"{unit.section}\n{unit.text}" for unit in read)
        if passage["score"] < top - gap and not any(name in text for name in names):
            text = ""  # 質問の名前が題名にしかなく、どの段落が合うか分からない
        clues[n] = {word for word in linking_words(f"{_stem(passage)}\n{text}") - asked if pool.rare(word)}
    for n, passage in enumerate(kept):  # 答えの段落は、質問の言葉ではなく、ほかの資料からの手がかりで分かることがある
        passage["names"] = names.union(*(words for m, words in clues.items() if m != n))
    linked = _follow(set().union(*clues.values()), pool, {n for passage in kept for n in passage["chunks"]}, passages)
    followed = reader.passages([chunks for chunks, _ in linked])
    for passage, (_, shared) in zip(followed, linked):
        passage["names"] = shared
    kept = kept[:MOST - len(followed)] + followed

    sources = _read(kept, top - gap, max_chars())
    conflicts = find_conflicts(question, sources)
    return {"sources": settled_texts(sources, conflicts) if settle else sources, "conflicts": conflicts,
            "skipped": skipped}


def _follow(clues: Set[str], pool: _Pool, used: Set[int], passages: Sequence[Dict[str, Any]]
            ) -> List[Tuple[List[int], Set[str]]]:
    """手がかりの語が出る別の箇所。（箇所の番号, 手がかりになった語）を、珍しい語の多い順に LINKED 個まで"""
    scores = {n: passage["score"] for passage in passages for n in passage["chunks"]}
    ranked = []
    for n, document in enumerate(pool.documents):
        shared = {word for word in clues & pool.words[n] if pool.leads_to(document, word)}
        if shared and n not in used:
            written = any(word in f"{document['section']}\n{document['text']}" for word in shared)
            ranked.append((sum(map(pool.weight, shared)), written, scores.get(n, -math.inf), -n, shared))
    linked: List[Tuple[List[int], Set[str]]] = []
    seen = set()
    for _, written, _, n, shared in sorted(ranked, key=lambda item: item[:4], reverse=True):
        key = pool.documents[-n]["key"]
        if key in seen or len(linked) >= LINKED:
            continue
        seen.add(key)
        # 題名にしか語がなければ、どの箇所に答えがあるか分からないので、続けて読む
        chunks = [-n] if written else [m for m in range(-n, len(pool.documents)) if pool.documents[m]["key"] == key
                                       and m not in used][:LINKED_CHUNKS]
        linked.append((chunks, shared))
    return linked


def _read(passages: Sequence[Dict[str, Any]], floor: float, max_chars: int) -> List[Dict[str, Any]]:
    """残した箇所から段落を抜き出し、同じ資料の箇所は1つにまとめて、古い順に並べる"""
    # 全部は入らない時は、数合わせで残した箇所を後ろから外す。残りを同じだけ削ると、答えの文まで落ちる
    def size(passage: Dict[str, Any]) -> int:
        return sum(len(passage["units"][n].text) for n in
                   excerpt(passage["units"], passage["scores"], passage["names"], floor, SOURCE_CHARS))

    passages, sizes = list(passages), {id(passage): size(passage) for passage in passages}
    for passage in reversed([passage for passage in passages if passage["filler"]]):
        if sum(sizes[id(other)] for other in passages) > max_chars and len(passages) > 1:
            passages = [other for other in passages if other is not passage]

    # 短い箇所から順に、残りの字数を分ける。短い箇所の余りは、長い箇所に回る
    taken: Dict[str, List[Tuple[int, Dict[str, Any], List[Unit]]]] = {}
    remaining = max_chars
    for rank, passage in enumerate(sorted(passages, key=lambda passage: sizes[id(passage)])):
        limit = max(MIN_SOURCE_CHARS, min(SOURCE_CHARS, remaining // (len(passages) - rank)))
        already = {unit.text for _, _, units in taken.get(passage["key"], []) for unit in units}
        chosen = [passage["units"][n] for n in excerpt(passage["units"], passage["scores"], passage["names"], floor, limit)]
        chosen = [unit for unit in chosen if unit.text not in already]
        if chosen:
            remaining -= sum(len(unit.text) for unit in chosen)
            taken.setdefault(passage["key"], []).append((passage["chunks"][0], passage, chosen))
    sources = []
    for parts in taken.values():
        parts.sort(key=lambda part: part[0])
        first = parts[0][1]
        sources.append({
            **{name: first[name] for name in ("kind", "title", "source", "url", "provider", "date")},
            "locator": "・".join(dict.fromkeys(part["locator"] for _, part, _ in parts if part["locator"])),
            "text": join_units([unit for _, _, units in parts for unit in units])})
    return sorted(sources, key=lambda source: source["date"])
