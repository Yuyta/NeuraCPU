"""質問の振り分け: 難しさ、Web 検索の要否、検索の広さと根拠の文字数の配分。

LLM を読み込まない純粋な関数だけを置く（テストしやすく、他のタスクからも使える）。
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import List, Tuple

_COMPLEX_WORDS = ("実装", "設計", "アルゴリズム", "リファクタ", "バグ", "原因", "証明", "計算", "比較",
                  "アーキテクチャ", "implement", "design", "algorithm", "refactor", "debug", "prove")
_PROJECT_WORDS = ("コード", "関数", "クラス", "ファイル", "どこ", "参照")
_CODE_MARKERS = ("def ", "class ", "function", "=>", "==", "!=")
_BROAD_WORDS = ("全体", "横断", "関連", "依存", "比較", "設計", "実装", "調査", "全て", "全件",
                "across", "compare", "architecture")
_WEB_PATTERN = re.compile(r"最新|現在|今日|今週|今年|直近|最近|ニュース|価格|相場|スケジュール|最新版|最新情報|as of|latest|current|today|news|price", re.I)
_SOCIAL_PATTERN = re.compile(r"(こんにちは|こんばんは|おはよう|ありがとう(?:ございます)?|助かりました|やあ|hello|hi|thanks|thank you)[!！。\s]*", re.I)


def evaluate_difficulty(query: str, has_project: bool) -> Tuple[bool, str]:
    q = query.casefold()
    if any(word in q for word in _COMPLEX_WORDS):
        return True, "複雑な推論/実装タスク"
    if has_project and any(word in q for word in _PROJECT_WORDS):
        return True, "プロジェクト解析タスク"
    if any(marker in query for marker in _CODE_MARKERS):
        return True, "コード/数式の検証タスク"
    return False, "通常回答"


def should_search_web(query: str) -> bool:
    return bool(_WEB_PATTERN.search(query))


def plan_web_queries(query: str) -> List[str]:
    if not re.search(r"比較|違い|対比|vs\.?|versus|compare|difference", query, re.I):
        return [query]
    parts = re.split(r"\s+vs\.?\s+|\s+versus\s+|と|対|、|,", query, flags=re.I)
    entities = [re.sub(r"(の違い|の比較|について|についての|を比較|を教えて)$", "", part.strip())
                for part in parts]
    entities = [part for part in entities if len(part) >= 2 and not re.fullmatch(r"(比較|違い|最新情報|教えて|それぞれ)", part)]
    if len(entities) >= 2:
        return [query] + [f"{entity} 公式 技術情報" for entity in entities[:2]]
    return [query]


def is_simple_social(query: str) -> bool:
    """挨拶やお礼だけの入力（検索しても根拠にならない）。"""
    return bool(_SOCIAL_PATTERN.fullmatch(query))


def is_broad_question(query: str) -> bool:
    """横断的な質問（多めに検索し、根拠の文字数を増やす）。"""
    return any(word in query.casefold() for word in _BROAD_WORDS)


# 比べる・足し引きする・いくつも聞く質問。1つの資料を写すだけでは答えられないことが多い
_SYNTHESIS_PATTERN = re.compile(
    r"どちら|どっち|見?比べ|比較|違い|違う？|差は|食い違|"
    r"合計|合わせて|何.{0,4}(?:増えた|減った)|足りる|"
    r"まとめて|総合的|予算.{0,12}(?:円|以内)|"
    r"と、?[^。？?]{1,16}を教えて|[^。？?]{2,}も教えて|[？?].{2,}[？?]")


def needs_synthesis(query: str) -> bool:
    """いくつもの資料を合わせて考える質問か（長考に回す）。コードの質問は別の扱いなので含めない。"""
    return not any(marker in query for marker in _CODE_MARKERS) and bool(_SYNTHESIS_PATTERN.search(query))


# 計算・条件選び・比べる・理由と直し方・いくつも聞く質問。1つの値を答えるだけではない
_CAREFUL_PATTERN = re.compile(
    r"合計|合わせ|足す|足し|引い|全部|残り|残って|増え|減っ|減り|差|違う|人分|払う|以内|以上|以下|までに.*(?:そろ|買)|"
    r"できて|て、|どちら|どっち|より|なぜ|原因|理由|直し方|対策|どれ|まとめて|教えて。.*教えて|"
    r"\d+\s*(?:人|個|台|脚|回|枚|本)|(?:多|少な|長|短|高|安|早|遅|重|軽)[いく].{0,8}(?:のは|できるのは)|"
    r"と、|、[^、]{1,12}、|[^、。]+と、?[^、。]+(?:を教えて|は？$|は\?$)")


def needs_careful_memo(query: str) -> bool:
    """長考で、候補ごとに条件を書き出させる質問か（1つのことを聞くだけなら、短いメモで足りる）"""
    return bool(_CAREFUL_PATTERN.search(unicodedata.normalize("NFKC", query)))


@dataclass
class RetrievalPlan:
    do_local: bool
    do_web: bool
    top_k: int
    candidate_k: int
    evidence_budget: int
    local_budget: int
    web_budget: int


def plan_retrieval(question: str, *, context: int, has_roots: bool, web_enabled: bool,
                   explicit_local: bool = False, explicit_web: bool = False) -> RetrievalPlan:
    """どこを何件検索し、根拠に何文字使うかを決める（Web には質問だけを送る）。"""
    do_web = explicit_web or (web_enabled and should_search_web(question))
    do_local = explicit_local or (has_roots and not is_simple_social(question))
    broad = is_broad_question(question)
    evidence_budget = max(900, min(6000, int(context * (0.52 if broad else 0.38))))
    local_budget = int(evidence_budget * (0.62 if do_web else 1.0))
    web_budget = evidence_budget - local_budget if do_local else evidence_budget
    return RetrievalPlan(do_local=do_local, do_web=do_web,
                         top_k=8 if broad else 5, candidate_k=64 if broad else 40,
                         evidence_budget=evidence_budget, local_budget=local_budget, web_budget=web_budget)
