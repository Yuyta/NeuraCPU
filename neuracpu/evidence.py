"""根拠集め: ローカル検索・Web 検索・プロジェクト構成を、文字数の配分に従って1つの根拠にまとめる。

どのタスクからも同じ形で使えるようにしてある（複雑なタスクは何度でも呼べる）。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List

from .router import RetrievalPlan, plan_web_queries
from .web_search import WebSearch

if TYPE_CHECKING:
    from .session import AssistantSession


@dataclass
class Evidence:
    text: str = ""
    local_results: List[Dict[str, Any]] = field(default_factory=list)
    web_results: List[Dict[str, Any]] = field(default_factory=list)


def gather_evidence(session: "AssistantSession", question: str, plan: RetrievalPlan) -> Evidence:
    emit = session.emit
    web_budget = plan.web_budget
    local_started = time.perf_counter()
    local_results = session.rag.search(question, top_k=plan.top_k, candidate_k=plan.candidate_k) if plan.do_local else []
    local_search_ms = (time.perf_counter() - local_started) * 1000 if plan.do_local else 0.0
    if local_results:
        emit(f"[RAG] {len(local_results)}件 / {local_search_ms:.0f}ms")
    if plan.do_web and not local_results:
        web_budget = plan.evidence_budget
    local_context = session.rag.format_context_for_prompt(
        question, top_k=plan.top_k, max_chars=plan.local_budget, results=local_results) if local_results else ""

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
    return Evidence(text=text, local_results=local_results, web_results=web_results)
