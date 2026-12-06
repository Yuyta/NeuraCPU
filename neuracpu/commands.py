"""CLI の管理コマンド（/sources、/apply など）の登録簿。

新しいコマンドは `@command(名前, 判定, 説明)` で足します。判定は小文字にした入力を受け取ります。
コマンドに当たらない入力はタスク（`neuracpu.tasks`）へ渡ります。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, List, Optional

from .model_manager import list_available_models
from .paths import DOCS_DIR

if TYPE_CHECKING:
    from .session import AssistantSession

QUIT = "quit"
Handler = Callable[["AssistantSession", str], Optional[str]]


@dataclass
class Command:
    name: str
    match: Callable[[str], bool]
    handler: Handler
    help: str = ""


COMMANDS: List[Command] = []


def command(name: str, match: Callable[[str], bool], help: str = ""):
    def decorator(handler: Handler) -> Handler:
        COMMANDS.append(Command(name, match, handler, help))
        return handler

    return decorator


def dispatch(session: "AssistantSession", user_input: str) -> Optional[str]:
    """コマンドなら実行して "handled" か QUIT を返す。コマンドでなければ None。"""
    lowered = user_input.lower()
    for item in COMMANDS:
        if item.match(lowered):
            return item.handler(session, user_input) or "handled"
    return None


def _safe_path_arg(text: str) -> str:
    return text.strip().strip('"').strip("'")


def format_sources(session: "AssistantSession") -> None:
    registry, active_roots = session.registry, session.roots
    print("[Sources] 組み込みdocs/:", "有効" if DOCS_DIR.resolve() in active_roots else "無効")
    for index, source in enumerate(registry.sources, 1):
        state = "有効" if Path(source["path"]).resolve() in active_roots else "パス不在"
        print(f"  {index}. {source['name']} — {source['path']} ({state})")
    for path in active_roots:
        if path.resolve() not in {Path(item["path"]).resolve() for item in registry.sources} and path.resolve() != DOCS_DIR.resolve():
            print(f"  今回のみ: {path}")
    print("追加: /addsource <フォルダまたはファイル> | 削除: /removesource <番号/名前/パス>")


@command("/quit", lambda s: s in {"exit", "quit", "q", "/quit"}, "終了（exit・quit・q も可）")
def _quit(session, user_input):
    print("終了します。")
    return QUIT


@command("/models", lambda s: s in {"/models", "/model"}, "モデルの一覧と取得状況")
def _models(session, user_input):
    list_available_models()


@command("/model", lambda s: s.startswith("/model "), "/model <キーまたはGGUFパス>: 実行中にモデルを切り替える")
def _switch_model(session, user_input):
    target = _safe_path_arg(user_input.split(maxsplit=1)[1])
    if session.switch_model(target):
        print(f"[Model] 切替完了: {target}")


@command("/clear", lambda s: s == "/clear", "会話の履歴を消す")
def _clear(session, user_input):
    session.history.clear()
    print("[Chat] 会話履歴を消去しました")


@command("/sources", lambda s: s == "/sources", "検索対象の一覧")
def _sources(session, user_input):
    format_sources(session)


@command("/reindex", lambda s: s == "/reindex", "全部を索引し直す")
def _reindex(session, user_input):
    session.refresh_index(force=True)
    print("[RAG] 全ソースを再索引しました")


@command("/addsource", lambda s: s.startswith("/addsource "), "/addsource <パス>: 資料を登録して索引")
def _addsource(session, user_input):
    try:
        item = session.registry.add(_safe_path_arg(user_input.split(maxsplit=1)[1]))
        session.refresh_index()
        print(f"[Sources] 登録・索引しました: {item['name']} ({item['path']})")
    except Exception as exc:
        print(f"[Sources] 登録失敗: {exc}")


@command("/removesource", lambda s: s.startswith("/removesource "), "/removesource <番号/名前/パス>: 登録を外す")
def _removesource(session, user_input):
    selector = user_input.split(maxsplit=1)[1]
    if session.registry.remove(selector):
        session.refresh_index()
        print("[Sources] 情報源を解除しました (元ファイルは削除しません)")
    else:
        print("[Sources] 該当する情報源がありません")


@command("/project", lambda s: s.startswith("/project"), "/project [パス]: プロジェクトの表示・切り替え")
def _project(session, user_input):
    parts = user_input.split(maxsplit=1)
    if len(parts) == 1:
        print(f"[Project] 現在: {session.analyzer.project_path if session.analyzer else '未指定'}")
        return
    target = Path(_safe_path_arg(parts[1])).expanduser().resolve()
    try:
        session.load_project(str(target))
        session.refresh_index()
        print(f"[Project] 切替完了: {target}")
    except Exception as exc:
        print(f"[Project] 読み込み失敗: {exc}")


@command("/apply", lambda s: s == "/apply", "直前の回答のコードを、差分を見て確認のうえ書き込む")
def _apply(session, user_input):
    applier = session.applier
    if not applier or not session.last_response:
        print("[Apply] プロジェクトと適用可能な直前の回答が必要です")
        return
    blocks = applier.extract_code_blocks(session.last_response)
    if not blocks:
        print("[Apply] filepath付きコードブロックがありません")
        return
    for block in blocks:
        try:
            diff = applier.generate_diff(block["filepath"], block["content"])
        except ValueError as exc:
            print(f"[Apply] 拒否: {exc}")
            continue
        print(diff or "（差分なし/新規ファイル）")
        confirm = input(f"'{block['filepath']}' に適用しますか？ (y/n) [n]: ").strip().lower()
        if confirm in {"y", "yes"}:
            try:
                applier.apply_block(block["filepath"], block["content"], create_backup=True)
            except ValueError as exc:
                print(f"[Apply] 拒否: {exc}")


@command("/help", lambda s: s == "/help", "コマンドとタスクの一覧")
def _help(session, user_input):
    from .tasks import all_tasks

    print("[Commands]")
    for item in COMMANDS:
        print(f"  {item.name:<14} {item.help}")
    print("[Tasks]")
    for task in all_tasks():
        prefixes = " ".join(task.commands) or "(自動)"
        print(f"  {task.name:<14} {prefixes} — {task.description}")
