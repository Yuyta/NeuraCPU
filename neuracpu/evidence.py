"""根拠集め: ローカル検索・Web 検索・プロジェクト構成を、文字数の配分に従って1つの根拠にまとめる。

どのタスクからも同じ形で使えるようにしてある（複雑なタスクは何度でも呼べる）。
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List

from .passages import line_range, select_evidence
from .prompts import LOCAL_HEADER
from .router import RetrievalPlan, is_broad_question, plan_web_queries
from .web_search import WebSearch

if TYPE_CHECKING:
    from .session import AssistantSession

# 短い根拠: 並べ替えた上位の箇所から、質問に合う文だけを渡す。正解が増え、時間は約半分になった
# （並べ替えずに短くすると、正解が減る。SPEC.md「7.2」）
SHORT_TOP = 3
SHORT_CHARS = 900
# reranker の最高点がこれより低ければ、資料に答えがない可能性が高いとみなす（点数の尺度はモデルで違う。
# 検索サーバーの min_rerank の目安と同じ値）
DOUBTFUL_SCORES = {"japanese-xsmall": -2.0}
_JAPANESE = re.compile(r"[ぁ-んァ-ヶ一-龠]")


@dataclass
class Evidence:
    text: str = ""
    local_results: List[Dict[str, Any]] = field(default_factory=list)
    web_results: List[Dict[str, Any]] = field(default_factory=list)
    citations: Dict[str, str] = field(default_factory=dict)  # 短い根拠の時の、引用 ID → 資料の場所
    doubtful: bool = False  # 資料に答えがない可能性が高い
    confident: bool = False  # 短い根拠に答えがある見込みが高い


def is_japanese(text: str) -> bool:
    return bool(_JAPANESE.search(text))


def _reranker_for(session: "AssistantSession", question: str) -> Any:
    """この質問で使う reranker。日本語専用のモデルなので、日本語の質問の時だけ。
    コードを丸ごと見たい時（--project）と、広く集めたい横断的な質問では使わない"""
    if session.analyzer is not None or is_broad_question(question) or not is_japanese(question):
        return None
    return session.get_reranker()


def short_context(question: str, results: List[Dict[str, Any]], max_chars: int) -> tuple[str, Dict[str, str]]:
    """上位の箇所から質問に合う文だけを抜き出す。(根拠, 引用 ID → 場所)。場所は読ませず、答えの後にコードで示す"""
    from .rag_engine import _tokens

    picked = select_evidence(_tokens, question, [result["text"] for result in results[:SHORT_TOP]], max_chars)
    parts, citations = [], {}
    for number, (rank, text) in enumerate(picked, 1):
        parts.append(f"[local:{number}]\n{text}")
        citations[f"local:{number}"] = f"{results[rank]['path']} ({line_range(results[rank])})"
    return "\n\n".join([LOCAL_HEADER, *parts]) if parts else "", citations


def cited(answer: str, citations: Dict[str, str]) -> Dict[str, str]:
    """答えが引用した資料だけ。引用がなければ、読ませた資料の全部"""
    used = set(re.findall(r"local:\d+", answer))
    return {key: place for key, place in citations.items() if key in used} or citations


def gather_evidence(session: "AssistantSession", question: str, plan: RetrievalPlan) -> Evidence:
    emit = session.emit
    web_budget = plan.web_budget
    local_started = time.perf_counter()
    reranker = _reranker_for(session, question) if plan.do_local else None
    options = {"reranker": reranker} if reranker is not None else {}
    local_results = session.rag.search(question, top_k=plan.top_k, candidate_k=plan.candidate_k, **options) if plan.do_local else []
    local_search_ms = (time.perf_counter() - local_started) * 1000 if plan.do_local else 0.0
    if local_results:
        emit(f"[RAG] {len(local_results)}件 / {local_search_ms:.0f}ms")
    if plan.do_web and not local_results:
        web_budget = plan.evidence_budget
    scores = [result["rerank_score"] for result in local_results if "rerank_score" in result]
    citations: Dict[str, str] = {}
    local_context = ""
    # コードの箇所（symbol がある）は、行を抜くと読めなくなるので短くしない
    if scores and not any(result.get("symbol") for result in local_results[:SHORT_TOP]):
        local_context, citations = short_context(question, local_results, min(SHORT_CHARS, plan.local_budget))
    if local_results and not local_context:
        local_context = session.rag.format_context_for_prompt(
            question, top_k=plan.top_k, max_chars=plan.local_budget, results=local_results)
    limit = DOUBTFUL_SCORES.get(getattr(reranker, "model_key", ""))
    judged = bool(scores) and limit is not None
    doubtful = judged and max(scores) < limit

    # Web receives only the user's query, never any retrieved local document text.
    web_results: List[Dict[str, Any]] = []
    if plan.do_web:
        web_started = time.perf_counter()
        try:
            web_results = session.web.search_many(plan_web_queries(question), count=5)
            emit(f"[Web] {len(web_results)}件 / {(time.perf_counter() - web_started):.1f}s")
        except Exception as exc:
            emit(f"[Web] 利用できません: {exc}")
    web_context = WebSearch.format_context(web_results, max_chars=web_budget)

    project_context = ""
    if session.analyzer and session.analyzer.tree_str:
        project_context = f"【プロジェクト構成】\n{session.analyzer.tree_str}\n"

    text = "\n\n".join(part for part in (project_context, local_context, web_context) if part)
    return Evidence(text=text, local_results=local_results, web_results=web_results,
                    citations=citations, doubtful=doubtful and not web_results,
                    confident=judged and not doubtful and bool(citations))
