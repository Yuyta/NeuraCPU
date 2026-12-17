"""タスクの層。読み込むと組み込みのタスクが登録される。"""
from .base import (Task, TaskRequest, all_tasks, get_task, parse_request, register_task, run_request,
                   select_task, unregister_task)
from . import deep_qa, grounded_qa  # noqa: F401  (登録のため)

__all__ = ["Task", "TaskRequest", "all_tasks", "get_task", "parse_request", "register_task", "run_request",
           "select_task", "unregister_task"]
