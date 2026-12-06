"""タスクの共通の形と登録簿。

新しい種類の仕事（要約、コード生成、複数段の調査など）は `Task` を継承して `@register_task` で登録します。
- `commands`: このタスクを明示的に呼ぶ接頭辞（例: `("/summarize",)` → `/summarize <本文>`）。
- `matches()`: 接頭辞が無い時に、このタスクが引き受けるかどうか（`priority` の高い順に聞く）。
- `run()`: `AssistantSession` の道具（`gather_evidence`、`session.generate`、`session.record_turn` など）で処理する。

どのタスクも引き受けない入力は、既定のタスク（`grounded_qa`: 根拠付き質問応答）が処理します。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, Type, Union

if TYPE_CHECKING:
    from ..session import AssistantSession


@dataclass
class TaskRequest:
    question: str
    command: Optional[str] = None  # 入力に付いていた接頭辞（例: "/web"）
    raw: str = ""


class Task:
    name: str = ""
    description: str = ""
    commands: Tuple[str, ...] = ()
    priority: int = 0
    fallback: bool = False  # True なら、他のどのタスクも引き受けない時に使う

    def matches(self, request: TaskRequest, session: "AssistantSession") -> bool:
        return False

    def run(self, request: TaskRequest, session: "AssistantSession") -> Optional[str]:
        raise NotImplementedError


_TASKS: Dict[str, Task] = {}


def register_task(task: Union[Task, Type[Task]]):
    """タスクを登録する（クラスにも、インスタンスにも使える）。同じ名前は上書き。"""
    instance = task() if isinstance(task, type) else task
    if not instance.name:
        raise ValueError("Task.name を設定してください")
    _TASKS[instance.name] = instance
    return task


def unregister_task(name: str) -> None:
    _TASKS.pop(name, None)


def all_tasks() -> List[Task]:
    return sorted(_TASKS.values(), key=lambda task: -task.priority)


def get_task(name: str) -> Task:
    return _TASKS[name]


def parse_request(user_input: str) -> TaskRequest:
    """`/web 質問` のような接頭辞を外し、タスクへの依頼にする。"""
    for task in all_tasks():
        for command in task.commands:
            if user_input.startswith(command + " "):
                return TaskRequest(question=user_input[len(command) + 1:].strip(), command=command, raw=user_input)
    return TaskRequest(question=user_input, raw=user_input)


def select_task(request: TaskRequest, session: "AssistantSession") -> Task:
    tasks = all_tasks()
    if request.command:
        for task in tasks:
            if request.command in task.commands:
                return task
    for task in tasks:
        if not task.fallback and task.matches(request, session):
            return task
    for task in tasks:
        if task.fallback:
            return task
    raise LookupError("処理できるタスクがありません")


def run_request(user_input: str, session: "AssistantSession") -> Optional[str]:
    request = parse_request(user_input)
    return select_task(request, session).run(request, session)
