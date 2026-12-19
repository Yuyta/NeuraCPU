"""複数の資料を合わせて答えるための部品。LLM は使わない。

小さなモデルは、離れた資料をつなぐこと、どの資料が新しいかに気づくこと、計算が苦手で、読む量が増えるほど
遅くなる。そこで、その部分をコードで先に済ませ、短くまとめた資料と注意書きだけを渡す。

- collect: 手元の資料と Web の記事を集め、見つかった資料とつながる別の資料も足し、日付の順に並べる
- find_conflicts: 同じことなのに数の違う資料を見つけ、どれを使うかを日付と出どころで決める
- wrong_sums: モデルが書いた式を計算し直す

検索サーバー（/search の combine）と、CLI の長考（tasks/deep_qa.py）が同じものを使う。
"""
from __future__ import annotations

import ast
import math
import operator
import re
import unicodedata
import urllib.parse
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Sequence

from .passages import best_passages, line_range, select_evidence
from .search_profile import DEFAULT_SEARCH_PROFILE, SearchProfile, is_relevant
from .wikipedia import content_runs

LOCAL, WEB, PERSONAL = "手元の資料", "Web", "個人のブログ"
# 個人が書く場所。公式の発表やニュースと食い違ったら、こちらを使わない
PERSONAL_HOSTS = ("hatenablog.com", "hatenablog.jp", "hateblo.jp", "hatenadiary.com", "hatenadiary.jp", "note.com",
                  "ameblo.jp", "livedoor.blog", "blog.jp", "fc2.com", "qiita.com", "zenn.dev", "seesaa.net",
                  "blogspot.com", "wordpress.com", "medium.com", "togetter.com")
LOCAL_TOP = 3
RELATED = 2          # つながる資料を足す数
WEB_TOP = 2          # Web の記事を使う数
WEB_LEAD_CHARS = 300
MAX_SOURCES = 5      # 読ませる資料の数。5件で、集めた中の要る資料がすべて入った。増やすと、その分だけ答えが遅くなる
MAX_CHARS = 900
# つながりに使う語は、資料の中でこの数以下の箇所にしか出ないもの（どこにでもある語ではつながない）
RARE_CHUNKS = 6
RARE_SHARE = 0.1

_DATE = r"(20\d\d)\s*[-/.年]\s*(\d{1,2})\s*[-/.月]\s*(\d{1,2})"
_LABELLED_DATE = re.compile(r"(?:更新日?時?|改[訂定]日?|日付|作成日|発行日?|公開日?|updated|date)[^\d\n]{0,6}" + _DATE, re.I)
_HEADER_DATE = re.compile(r"^\s*(?:最終)?(?:更新日?|改[訂定]日|日付|作成日|発行日|公開日)\s*[::]?\s*" + _DATE + r"日?\s*\n?")
_NUMBER_UNIT = r"(\d[\d,]*(?:\.\d+)?)\s*(km|cm|mm|kg|[^\W\d_]|[%℃])"


# --- 資料を集める -------------------------------------------------------------

def stated_date(name: str, head: str) -> str:
    """資料に書かれた日付（題名か、冒頭の「更新日」など）。なければ空。

    ファイルの更新日時は、写しただけでも変わるので使わない。本文の中の日付は、出来事の日付かもしれないので使わない
    """
    match = re.search(_DATE, name) or _LABELLED_DATE.search(head[:400])
    return "{}-{:0>2}-{:0>2}".format(*match.groups()) if match else ""


def _iso(text: str) -> str:
    match = re.match(_DATE, text)
    return "{}-{:0>2}-{:0>2}".format(*match.groups()) if match else ""


def web_kind(url: str) -> str:
    host = (urllib.parse.urlsplit(url).hostname or "").casefold()
    return PERSONAL if any(host == h or host.endswith("." + h) for h in PERSONAL_HOSTS) else WEB


def _linking_words(text: str) -> set:
    return {run for run in content_runs(unicodedata.normalize("NFKC", text))
            if len(run) >= 2 and not re.fullmatch(r"[\d.,]+\D?", run)}


def _chunk_words(rag) -> tuple[List[set], Counter, int]:
    """索引の箇所ごとの語、その語が出る箇所の数、珍しいとみなす上限。索引が変わるまで使い回す"""
    cached = getattr(rag, "_synthesis_words", None)
    if cached is None or cached[0] is not rag.chunks:
        words = [_linking_words(f"{Path(chunk['path']).stem}\n{chunk['text']}") for chunk in rag.chunks]
        limit = min(RARE_CHUNKS, max(2, int(len(rag.chunks) * RARE_SHARE)))
        cached = (rag.chunks, words, Counter(word for chunk_words in words for word in chunk_words), limit)
        rag._synthesis_words = cached
    return cached[1:]


def related_chunks(rag, question: str, found: Sequence[str], used: Sequence[str],
                   count: int = RELATED) -> List[Dict[str, Any]]:
    """見つかった文章 found に出る珍しい語を手がかりに、質問の言葉だけでは見つからない資料を探す。

    例: 質問「担当者の内線は？」→ 見つかった資料に「担当は森下」→ 「森下 4127」のある内線一覧
    """
    if rag.embeddings is None or len(rag.embeddings) != len(rag.chunks) or not found:
        return []
    words, frequency, limit = _chunk_words(rag)
    seeds = {word for text in found for word in _linking_words(text) if 0 < frequency[word] <= limit}
    near = rag.embeddings @ rag.get_embedding(rag.query_prefix() + question)
    ranked = []
    for index, chunk in enumerate(rag.chunks):
        shared = words[index] & seeds
        if shared and chunk["path"] not in used and near[index] >= rag.dense_min_score:
            rarity = sum(math.log(len(rag.chunks) / frequency[word]) for word in shared)
            ranked.append((float(near[index]) + 0.02 * rarity, index))
    picked, paths = [], set(used)
    for _, index in sorted(ranked, reverse=True):
        chunk = rag.chunks[index]
        if chunk["path"] not in paths:
            paths.add(chunk["path"])
            picked.append({**chunk, "dense_score": float(near[index])})
        if len(picked) >= count:
            break
    return picked


def collect(question: str, rag, *, web=None, web_names: Sequence[str] = (), max_chars: int = MAX_CHARS,
            profile: SearchProfile = DEFAULT_SEARCH_PROFILE, lock=None) -> Dict[str, Any]:
    """手元の資料と Web を集めて1つにする。{"sources": [...], "conflicts": [...], "skipped": {...}}

    sources は古い順（日付の分からないものが先）。どちらを使うか決まった食い違いは、負けた側の文を外してある。
    Web へ送るのは質問だけで、手元の資料の中身は送らない。
    """
    from .rag_engine import _tokens

    lock = lock or nullcontext()
    skipped: Dict[str, str] = {}
    articles: List[Dict[str, Any]] = []
    exact = False
    if web is not None and web_names:
        try:
            articles, skipped, exact = web.ask(question, list(web_names))
        except Exception as error:
            skipped = {"web": f"{type(error).__name__}: {error}"}
        if not exact and articles:
            articles = _nearest(question, rag, articles, lock)
            articles = web.read_all(articles)
    with lock:
        local = rag.search(question, top_k=LOCAL_TOP, candidate_k=40)
        # いつもの検索の「答えがありそうか」の判定は使わない。合わせて初めて答えになる資料まで落とすため、答えの有無は
        # 読む側に任せる。天気や為替の答えが取れた時だけは、はっきり関係のある手元の資料でなければ足さない
        if exact and local and not is_relevant(local[0], profile):
            local = []
        found = ([f"{Path(result['path']).stem}\n{result['text']}" for result in local]
                 + [f"{article['title']}\n{article['text'][:1500]}" for article in articles])
        if local:
            local = local + related_chunks(rag, question, found, [result["path"] for result in local])
        heads: Dict[str, str] = {}
        for chunk in rag.chunks:
            heads.setdefault(chunk["path"], chunk["text"])
    local = [{**result, "title": Path(result["path"]).name,
              "date": stated_date(Path(result["path"]).name, heads.get(result["path"], ""))} for result in local]
    articles = [{**article, "date": _iso(article.get("locator", ""))} for article in articles]
    local, articles = _readable(local, articles)

    web_budget = 0
    if articles:
        web_budget = max_chars if not local else min(max_chars // 2, 260 * len(articles))
    sources = []
    for article in articles:
        sources.append({
            "kind": web_kind(article.get("url", "")), "title": article["title"], "source": article["source"],
            "locator": article.get("locator", ""), "url": article.get("url", ""), "provider": article["provider"],
            "date": article["date"],
            "text": best_passages(_tokens, question, article["text"], web_budget // len(articles)),
        })
    budget = max_chars - sum(len(source["text"]) for source in sources)
    for rank, text in select_evidence(_tokens, question, [result["text"] for result in local], budget) if local else []:
        result = local[rank]
        text = _HEADER_DATE.sub("", text)  # 日付は題名の横に付ける
        sources.append({"kind": LOCAL, "title": result["title"], "source": result["title"], "locator": line_range(result),
                        "url": "", "provider": "local", "date": result["date"], "text": text})
    sources.sort(key=lambda source: source["date"])
    conflicts = find_conflicts(question, sources)
    return {"sources": settled_texts(sources, conflicts), "conflicts": conflicts, "skipped": skipped}


def settled_texts(sources: Sequence[Dict[str, Any]], conflicts: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """食い違いのうち、使う資料が決まったものについて、負けた側の文を外した資料。

    「新しい方を使う」と書き添えるだけでは、小さなモデルは古い値を答えることがあった
    """
    texts = [source["text"] for source in sources]
    for conflict in conflicts:
        for number, value in conflict["values"].items():
            if conflict["use"] is None or int(number) == conflict["use"]:
                continue
            index = int(number) - 1
            kept = [part for part in re.split(r"(?<=。)|(?<=\n)", texts[index])
                    if not (conflict["word"] in (plain := unicodedata.normalize("NFKC", part)) and value in plain)]
            texts[index] = "".join(kept).strip()
    return [{**source, "text": text or "（古いか、確かでない内容なので省いた）"} for source, text in zip(sources, texts)]


def _series(title: str) -> str:
    """年・版・「旧」「改訂」などを除いた題名。同じなら、同じ案内の別の版とみなす"""
    plain = unicodedata.normalize("NFKC", Path(title).stem)
    plain = re.sub(r"20\d\d\s*(?:年度?)?|\d+(?:[-/.]\d+)*\s*(?:月|日|版)?|旧版?|新版?|改[訂定]版?|のお知らせ|v(?:er)?\.?(?=\s|$)", "", plain, flags=re.I)
    return re.sub(r"[\W_]+", "", plain)


def _readable(local: List[Dict], articles: List[Dict]) -> tuple[List[Dict], List[Dict]]:
    """読ませる資料を、古い版を外してから、質問に近い MAX_SOURCES 件に絞る（並びは変えない）"""
    everything = [*local, *articles]
    newest: Dict[str, str] = {}
    for result in everything:
        series = _series(result["title"])
        newest[series] = max(newest.get(series, ""), result["date"])
    ranked = []
    for order, result in enumerate(everything):
        series = _series(result["title"])
        # 短い題名は、別のものが同じ題名になりやすいので比べない
        if len(series) >= 4 and result["date"] and result["date"] < newest[series]:
            continue
        ranked.append((-float(result.get("dense_score", 0.0)), order))
    kept = {order for _, order in sorted(ranked)[:MAX_SOURCES]}
    return ([result for order, result in enumerate(local) if order in kept],
            [article for order, article in enumerate(articles, len(local)) if order in kept])


def _nearest(question: str, rag, articles: List[Dict], lock) -> List[Dict]:
    """質問に近い記事を WEB_TOP 件。埋め込みが使えなければ、検索先の順のまま"""
    if not rag.embedding_id:
        return articles[:WEB_TOP]
    with lock:
        wanted = rag.get_embedding(rag.query_prefix() + question)
    scored = []
    for article in articles:
        with lock:
            lead = rag.get_embedding(f"{rag.document_prefix()}{article['title']}\n{article['text'][:WEB_LEAD_CHARS]}")
        scored.append({**article, "dense_score": float(wanted @ lead)})
    return sorted(scored, key=lambda article: -article["dense_score"])[:WEB_TOP]


def format_sources(sources: Sequence[Dict[str, Any]]) -> str:
    blocks = []
    for number, source in enumerate(sources, 1):
        blocks.append(f"[{number}] {source['kind']}「{source['title']}」{source['date'] or '日付なし'}\n{source['text']}")
    return "\n\n".join(blocks)


def shorten(question: str, sources: Sequence[Dict[str, Any]], max_chars: int) -> List[Dict[str, Any]]:
    """残り時間が少ない時に、各資料を同じ割合で、質問に合う文だけに縮める"""
    from .rag_engine import _tokens

    total = sum(len(source["text"]) for source in sources)
    if total <= max_chars:
        return list(sources)
    return [{**source, "text": best_passages(_tokens, question, source["text"],
                                             max(60, len(source["text"]) * max_chars // total), keep_lead=False)
             or source["text"][:60]} for source in sources]


# --- 食い違い -----------------------------------------------------------------

def find_conflicts(question: str, sources: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """質問の言葉のすぐ後ろの数が、資料によって違う所。{"word", "values", "use", "note"} の並び。

    別のものの数（A の定員と B の定員）を食い違いと間違えないように、質問の言葉を全部含む資料どうしだけを比べる。
    見落としはあるが、間違った注意は小さなモデルの答えを悪くするため、確かなものだけを知らせる。
    use は使う資料の番号。決められない時は None で、両方の値を伝えるのがよい
    """
    texts = [unicodedata.normalize("NFKC", source["text"]) for source in sources]
    whole = [unicodedata.normalize("NFKC", source["title"]) + "\n" + text for source, text in zip(sources, texts)]
    words = [w for w in _linking_words(question) if any(w in text for text in whole)]
    same_topic = [i for i, text in enumerate(whole) if words and all(word in text for word in words)]
    conflicts = []
    for word in sorted(words):
        values = {}
        for index in same_topic:
            match = re.search(re.escape(word) + r"[^。\n\d]{0,10}" + _NUMBER_UNIT, texts[index])
            if match:
                values[index] = (match.group(1).replace(",", ""), match.group(2), match.group(1) + match.group(2))
        indexes = sorted(values)
        for position, a in enumerate(indexes):
            for b in indexes[position + 1:]:
                if values[a][1] == values[b][1] and values[a][0] != values[b][0]:
                    conflicts.append(_judge(word, sources, a, b, values[a][2], values[b][2]))
    return conflicts


def _judge(word: str, sources: Sequence[Dict[str, Any]], a: int, b: int, value_a: str, value_b: str) -> Dict[str, Any]:
    first, second = sources[a], sources[b]
    use, reason = None, "どちらが正しいか決められないので、両方の値を答える"
    if (first["kind"] == PERSONAL) != (second["kind"] == PERSONAL):
        use = b if first["kind"] == PERSONAL else a
        reason = f"個人のブログではない [{use + 1}] を使う"
    elif first["date"] and second["date"] and first["date"] != second["date"]:
        use = a if first["date"] > second["date"] else b
        reason = f"新しい [{use + 1}] を使う"
    return {"word": word, "values": {str(a + 1): value_a, str(b + 1): value_b},
            "use": None if use is None else use + 1,
            "note": f"「{word}」は [{a + 1}] {value_a} と [{b + 1}] {value_b} で違う。{reason}。"}


# --- 検算 ---------------------------------------------------------------------

_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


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


def wrong_sums(text: str) -> List[str]:
    """「700円×2 + 300円 = 2,000円」のような行を計算し直し、結果が違う式だけを、正しい結果を付けて返す"""
    wrong = []
    plain = unicodedata.normalize("NFKC", text).replace("×", "*").replace("÷", "/").replace("−", "-")
    for line in plain.splitlines():
        sides = line.split("=")
        if len(sides) < 2:
            continue
        expression = re.sub(r"[^\d.+*/()-]", "", sides[0].split(":")[-1].strip().lstrip("-・* ")).strip()
        stated = re.search(r"\d[\d,]*(?:\.\d+)?", sides[-1])
        if not stated or len(expression) > 80 or not re.search(r"\d\)*[+*/-]+\(*\d", expression):
            continue
        try:
            value = _evaluate(ast.parse(expression, mode="eval"))
        except (SyntaxError, ValueError, ZeroDivisionError, OverflowError, RecursionError):
            continue
        # 割り算は丸めて書くことがあるので、書かれた桁までが合っていればよい
        number = stated.group().replace(",", "")
        digits = len(number.partition(".")[2])
        if abs(value - float(number)) > 0.5001 * 10 ** -digits or ("/" not in expression and abs(value - float(number)) > 1e-6):
            shown = f"{value:.2f}".rstrip("0").rstrip(".")
            wrong.append(f"{expression.replace('*', '×').replace('/', '÷')} = {shown}")
    return wrong
