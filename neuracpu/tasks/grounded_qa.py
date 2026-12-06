"""既定のタスク: 手元の資料（と任意の Web）を根拠に、引用付きで答える。"""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from ..evidence import gather_evidence
from ..prompts import NO_EVIDENCE, SYSTEM_BASE, THINK_INSTRUCTION, grounded_user_content
from ..router import evaluate_difficulty, plan_retrieval
from .base import Task, TaskRequest, register_task

if TYPE_CHECKING:
    from ..session import AssistantSession

THINK_TEMPERATURE = 0.25
NORMAL_TEMPERATURE = 0.55


@register_task
class GroundedQATask(Task):
    name = "grounded_qa"
    description = "資料と Web を根拠に引用付きで答える（/local: ローカル検索を強制, /web: Web 検索を強制, /think: 検算モード）"
    commands = ("/local", "/web", "/think")
    priority = -100
    fallback = True

    def run(self, request: TaskRequest, session: "AssistantSession") -> Optional[str]:
        question = request.question
        force_think = request.command == "/think"

        is_think, reason = evaluate_difficulty(question, bool(session.analyzer))
        is_think = is_think or force_think
        if is_think:
            session.emit(f"[Router] {reason if not force_think else '手動検算'}")

        session.rag.refresh_if_changed(session.roots, interval_seconds=30)

        plan = plan_retrieval(question, context=session.settings.context, has_roots=bool(session.roots),
                              web_enabled=session.settings.web_enabled,
                              explicit_local=request.command == "/local",
                              explicit_web=request.command == "/web")
        evidence = gather_evidence(session, question, plan).text or NO_EVIDENCE

        system = SYSTEM_BASE + (THINK_INSTRUCTION if is_think else "")
        messages = session.chat_messages(system, grounded_user_content(evidence, question))
        answer = session.generate(messages, temperature=THINK_TEMPERATURE if is_think else NORMAL_TEMPERATURE)
        if answer is not None:
            session.record_turn(question, answer)
        return answer
