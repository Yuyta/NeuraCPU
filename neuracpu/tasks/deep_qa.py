"""長考のタスク: 手元の資料と Web を合わせて、メモ → 検算 → 答えの順に考える。

資料集め・つながる資料探し・食い違いの判定・計算はコードが受け持ち、小さなモデルには短い文章だけを読ませる。
モデルを呼ぶのは普段は1回で、計算が違っていた時と、時間内に答えまで書けなかった時だけ、もう1回呼ぶ。
"""
from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING, Callable, List, Optional

from ..arithmetic import wrong_end_time, wrong_sums
from ..evidence import is_japanese
from ..focus import GAPS, focus
from ..model_manager import get_model_spec
from ..prompts import DEEP_BRIEF, DEEP_CAREFUL, DEEP_SYSTEM, deep_user_content
from ..router import needs_careful_memo, needs_synthesis, should_search_web
from ..synthesis import collect, format_sources, shorten
from ..web_sources import WebSources, default_web
from .base import Task, TaskRequest, get_task, register_task

if TYPE_CHECKING:
    from ..session import AssistantSession

# 質問を受けてから答え終わるまでの目安。最後の RESERVE_SECONDS は、答えだけを書く時間に残す
LIMIT_SECONDS = 30.0
RESERVE_SECONDS = 7.0
# 締め切りを過ぎても、答えだけを書くためにこれだけは待つ（途中で切れた答えは役に立たないため）。
# ふだんは 3〜5 秒で書き終わる。他の処理で PC が遅い時に効く
GRACE_SECONDS = 12.0
# 読ませる量を決める目安。1秒に読める資料の字数（指示や注意書きを読む時間も入れて、控えめにしてある）。
# 30 秒に収まることを確かめた PC の値で、その PC を machine.py で測ると毎秒 68 トークンになる。
# 他の PC では、測った速さに比例させる
READ_CHARS_PER_SECOND = 50
READ_TOKENS_PER_SECOND = 68
WRITE_SECONDS = 8.0
MIN_CHARS = 300
MEMO_TOKENS = 260
ANSWER_TOKENS = 100
ANSWER_MARK = "答え:"


def answer_part(text: str) -> str:
    """「答え:」の後ろ。まだ書かれていなければ空"""
    _, mark, answer = text.replace("答え：", ANSWER_MARK).rpartition(ANSWER_MARK)
    return answer.strip() if mark else ""


def memo_by_question(session: "AssistantSession") -> bool:
    """今のモデルは、質問で指示を変え、食い違う資料の新旧も自分で選べるか（モデル一覧の `deep_memo`）"""
    return (get_model_spec(session.model_name) or {}).get("deep_memo") == "by_question"


def instructions(session: "AssistantSession", question: str) -> str:
    if not memo_by_question(session):
        return DEEP_SYSTEM
    return DEEP_CAREFUL if needs_careful_memo(question) else DEEP_BRIEF


def think(session: "AssistantSession", question: str, sources: List[dict], notes: List[str],
          started: float, limit: float = LIMIT_SECONDS) -> Optional[str]:
    """メモを書かせ、検算して、答えを返す"""
    messages = session.chat_messages(instructions(session, question),
                                     deep_user_content(format_sources(sources), notes, question), history_chars=200)
    stop_at = started + limit - RESERVE_SECONDS
    draft = session.generate(messages, temperature=0.0, max_tokens=MEMO_TOKENS, stop_at=stop_at)
    cut = session.cut_off  # 答えの途中で切れたかもしれない
    if draft is None:
        return None
    answer, wrong = answer_part(draft), wrong_sums(draft)
    if answer and not wrong:
        end = wrong_end_time(question, draft, answer)
        wrong = [end] if end else []
    if answer and not wrong and not cut:
        return answer
    if wrong:
        session.emit(f"[検算] 計算を直します: {'、'.join(wrong)}")
        order = f"計算が違います。正しくは {'、'.join(wrong)} です。これを使い、メモは書かずに、答えだけを短い1〜2文で書き直してください。"
    else:
        order = "ここまでのメモを使い、メモは書かずに、質問への答えだけを短い1〜2文で書いてください。"
    # 読み終えた部分は読み直さないので、2回目は短い
    final = session.generate([*messages, {"role": "assistant", "content": draft}, {"role": "user", "content": order}],
                             temperature=0.0, max_tokens=ANSWER_TOKENS,
                             stop_at=max(started + limit, time.time() + GRACE_SECONDS))
    return (answer_part(final) or final.strip()) if final else (answer or None)


def read_instructions(session: "AssistantSession", question: str) -> threading.Thread:
    """資料を集めている間に、いつも同じ指示文をモデルに読ませておく（続きから読めるので、後の待ち時間が減る）"""
    messages = [{"role": "system", "content": instructions(session, question)}, {"role": "user", "content": "<資料>"}]
    reader = threading.Thread(target=session.generate, args=(messages,), daemon=True,
                              kwargs={"temperature": 0.0, "max_tokens": 1, "show": False})
    reader.start()
    return reader


def readable_chars(started: float, limit: float = LIMIT_SECONDS, tokens_per_second: Optional[float] = None) -> int:
    """残り時間で読める資料の字数"""
    speed = READ_CHARS_PER_SECOND * (tokens_per_second or READ_TOKENS_PER_SECOND) / READ_TOKENS_PER_SECOND
    left = started + limit - RESERVE_SECONDS - WRITE_SECONDS - time.time()
    return max(MIN_CHARS, int(left * speed))


@register_task
class DeepQATask(Task):
    name = "deep_qa"
    description = "いくつもの資料を合わせ、メモと検算をしてから答える（/deep: 長考。比べる・計算する・いくつも聞く質問では自動）"
    commands = ("/deep",)
    priority = -50

    def matches(self, request: TaskRequest, session: "AssistantSession") -> bool:
        # プロジェクトを開いている時の質問は、コードの検索と構成図を使う既定のタスクに任せる
        return bool(session.roots) and session.analyzer is None and needs_synthesis(request.question)

    def run(self, request: TaskRequest, session: "AssistantSession") -> Optional[str]:
        session.rag.refresh_if_changed(session.roots, interval_seconds=30)
        with session.deep_thinking():
            if memo_by_question(session) and hasattr(session.llm, "prepare"):
                # 初めての時は 20 秒ほどかかる。30 秒の目安に入れると、答えを考える時間がなくなる
                session.llm.prepare([DEEP_BRIEF, DEEP_CAREFUL])
            started = time.time()
            session.emit("[長考] 資料を集めています")
            reader = read_instructions(session, request.question)

            def room() -> int:
                """読ませてよい字数。指示文を読み終えてから、残り時間で決める"""
                reader.join()
                tuned = session.settings.tuned.get(session.model_name)
                return readable_chars(started, tokens_per_second=tuned.read_tokens_per_second if tuned else None)

            try:
                found = self._collect(session, request.question, room)
            finally:
                reader.join()
            if found["sources"]:
                return self._answer(session, request.question, found, started)
        return get_task("grounded_qa").run(request, session)

    def _collect(self, session: "AssistantSession", question: str, room: Callable[[], int]) -> dict:
        web, names = None, []
        if session.settings.web_enabled:
            web = self._web(session)
            # 天気と為替は、それを聞いている質問の時だけ答える。はてなは雑談に近い記事が多いので、新しい話の時だけ
            names = ["weather", "exchange", web.default_name] + (["hatena"] if should_search_web(question) else [])
        reranker = session.get_reranker() if is_japanese(question) else None  # 日本語専用のモデルなので
        gap = GAPS.get(getattr(reranker, "model_key", ""))
        if gap is None:
            found = collect(question, session.rag, web=web, web_names=names)
            found["sources"] = shorten(question, found["sources"], room())
        else:
            found = focus(question, session.rag, reranker.score, gap=gap, web=web, web_names=names,
                          max_chars=room, settle=not memo_by_question(session))
        for name, reason in found["skipped"].items():
            session.emit(f"[Web] {name}: {reason}")
        return found

    def _answer(self, session: "AssistantSession", question: str, found: dict, started: float) -> Optional[str]:
        notes = "".join(f"\n[食い違い] {conflict['note']}" for conflict in found["conflicts"])
        session.emit(f"[長考] {len(found['sources'])}件 / {time.time() - started:.1f}s{notes}")
        # 決着の付いた食い違いは資料から外してあるので、注意書きは両方の値を伝える時だけ渡す
        open_notes = [conflict["note"] for conflict in found["conflicts"] if conflict["use"] is None]
        answer = think(session, question, found["sources"], open_notes, started)
        if answer is None:
            session.emit("[長考] 答えを書けませんでした。質問を分けるか、軽いモデルで試してください。")
            return None
        session.emit("\n".join(["出典:"] + [
            f"  [{number}] {source['title']} {source['locator']} {source['url']}".rstrip()
            for number, source in enumerate(found["sources"], 1)]))
        session.record_turn(question, answer)
        return answer

    @staticmethod
    def _web(session: "AssistantSession") -> WebSources:
        if session.web_sources is None:
            session.web_sources = WebSources(default_web())
        return session.web_sources
