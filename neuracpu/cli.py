"""CPU-first NeuraCPU assistant with local sources, grounded Web search, and adaptive retrieval.

この CLI は入出力だけを受け持ちます。部品の場所:
- 推論バックエンド: `neuracpu/llm/`（`--backend` の選択肢は登録簿から決まる）
- モデル一覧: `neuracpu/model_manager.py`（`models/catalog.json` で追加できる）
- 質問の振り分け: `neuracpu/router.py` / 根拠集め: `neuracpu/evidence.py` / 指示文: `neuracpu/prompts.py`
- タスク: `neuracpu/tasks/`（既定は根拠付き質問応答 `grounded_qa`）
- 管理コマンド: `neuracpu/commands.py`
"""
from __future__ import annotations

import argparse
import importlib.util
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from .commands import QUIT, dispatch
from .document_sources import SourceRegistry
from .llm import add_backend_arguments, available_backends
from .model_manager import DEFAULT_EMBEDDING_MODEL, DEFAULT_MODEL, MODEL_CATALOG
from .paths import DOCS_DIR
from .rag_engine import LocalRAGEngine
from .search_profile import RERANKER_KEYS
from .session import AssistantSession, SessionSettings, collect_roots, load_model
from .tasks import run_request

CLI_RERANKER = "japanese-xsmall"
UNLOAD_MINUTES = 5.0


def reranker_installed() -> bool:
    return all(importlib.util.find_spec(name) for name in ("onnxruntime", "tokenizers"))


def choose_reranker(args) -> str | None:
    """使う reranker。指定がなければ、必要なパッケージがある時だけ使う"""
    if args.reranker is False or not (args.reranker or reranker_installed()):
        return None
    return args.reranker_model


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="NeuraCPU: CPU-first grounded local assistant")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"モデルキーまたはGGUFパス: {', '.join(MODEL_CATALOG)}")
    parser.add_argument("--deep-model", help="長考（/deep）の時だけ使うモデルキー。省略すれば --model と同じ")
    parser.add_argument("--backend", choices=available_backends(), default=None,
                        help="推論バックエンド。既定はモデル一覧の指定、無ければ llama.cpp")
    parser.add_argument("--project", help="コードベースをローカル情報源として追加")
    parser.add_argument("--source", action="append", default=[], help="ローカル情報源。複数指定可。初回登録ではなく今回だけ使用")
    parser.add_argument("--rag", action=argparse.BooleanOptionalAction, default=True,
                        help="組み込みdocs/資料を検索 (既定有効、--no-ragで無効)")
    parser.add_argument("--web", action="store_true", help="Web検索を有効にする (BRAVE_SEARCH_API_KEYが必要)")
    parser.add_argument("--threads", type=int, default=None,
                        help="1トークンずつの生成のスレッド数。省略すると、この PC に合わせて決める")
    parser.add_argument("--batch-threads", type=int, default=None,
                        help="入力（指示と根拠）を読む時と、埋め込みの計算のスレッド数。省略すると、この PC に合わせて決める")
    parser.add_argument("--tune", action=argparse.BooleanOptionalAction, default=None,
                        help="--tune はスレッド数を測り直す。--no-tune は測らず、CPU の数から決める。"
                             "どちらもなければ、初めての PC やモデルの時だけ測る")
    parser.add_argument("--unload-after", type=float, default=UNLOAD_MINUTES, metavar="分",
                        help=f"入力がこの時間なければ、モデルをメモリから下ろす（既定 {UNLOAD_MINUTES:g} 分。次の質問で読み込み直す）。"
                             "0 なら下ろさない")
    parser.add_argument("--context", type=int, default=4096, help="コンテキスト長 (既定4096)")
    add_backend_arguments(parser)
    parser.add_argument("--speculative", action=argparse.BooleanOptionalAction, default=False,
                        help="Prompt Lookup投機的デコード (既定無効)。入力の書き写しが多いコードの修正では速くなるが、"
                             "資料への質問では遅くなり、メモリを約2.3GB多く使う")
    parser.add_argument("--no-dense", action="store_true", help="埋め込みモデルをロードせず、語彙検索と完全一致のみ使用")
    parser.add_argument("--dense-threshold", type=float, default=0.27, help="Cosine similarityの最小値。評価データで調整してください")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL,
                        help="Dense検索の埋め込みモデルキー (変えると索引の埋め込みは作り直されます)")
    parser.add_argument("--reranker", action=argparse.BooleanOptionalAction, default=None,
                        help="見つけた箇所を並べ替え、上位の要点だけを読ませる（速くなる）。省略すると、"
                             "`uv sync --extra rerank` を済ませてあれば使う（初回にモデルを取得）")
    parser.add_argument("--reranker-model", default=CLI_RERANKER, choices=RERANKER_KEYS,
                        help="並べ替えのモデル。既定の japanese-xsmall は日本語専用で、小さく速い")
    return parser.parse_args(argv)


def settings_from_args(args) -> SessionSettings:
    backend_parser = argparse.ArgumentParser(add_help=False)
    add_backend_arguments(backend_parser)
    backend_options = {name: getattr(args, name) for name in vars(backend_parser.parse_args([]))}
    return SessionSettings(
        model=args.model, threads=args.threads, batch_threads=args.batch_threads, context=args.context,
        speculative=args.speculative, backend=args.backend, deep_model=args.deep_model,
        reranker=choose_reranker(args),
        backend_options=backend_options,
        auto_tune=True, measure_machine=args.tune is not False, retune=bool(args.tune),
        rag_enabled=args.rag, extra_sources=list(args.source), web_enabled=args.web)


@contextmanager
def resting(session: AssistantSession, minutes: float):
    """この中（入力待ち）が `minutes` 分続いたら、モデルをメモリから下ろす"""
    if minutes <= 0:
        yield
        return
    timer = threading.Timer(minutes * 60, session.rest)
    timer.daemon = True
    timer.start()
    try:
        yield
    finally:
        timer.cancel()
        timer.join()  # ちょうど下ろしている時は、終わるまで待つ


def main():
    args = parse_args()
    if args.threads is not None and args.threads < 1:
        raise SystemExit("--threads は1以上にしてください")
    if args.batch_threads is not None and args.batch_threads < 1:
        raise SystemExit("--batch-threads は1以上にしてください")
    if args.context < 1024:
        raise SystemExit("--context は1024以上にしてください")

    print("=" * 72)
    print(" NeuraCPU — CPU only / grounded local & Web retrieval")
    print(" /sources /addsource /removesource /reindex /local /web /think /deep /models /clear /apply /project /quit")
    print(" Web検索語はBrave Searchへ（長考では、Wikipedia・はてなブックマーク・Frankfurterへも）送信されます。")
    print(" ローカル検索結果はWeb検索へ渡しません。")
    print("=" * 72)

    settings = settings_from_args(args)
    if args.reranker and not reranker_installed():
        raise SystemExit("--reranker には `uv sync --extra rerank` が必要です")
    if settings.reranker is None and args.reranker is None:
        print("[RAG] `uv sync --extra rerank` で、答えを速くする並べ替え（約 44 MB のモデル）を使えます")
    registry = SourceRegistry()
    project_path = Path(args.project).expanduser().resolve() if args.project else None
    roots = collect_roots(settings, registry, project_path)

    t0 = time.time()
    llm = load_model(settings)
    tuning = settings.tuned[args.model]
    rag = LocalRAGEngine(embedding_threads=min(tuning.threads, 4),
                         cache_file=DOCS_DIR / "knowledge_cache.npz",
                         embedding_model_key=args.embedding_model,
                         enable_dense=not args.no_dense,
                         dense_min_score=args.dense_threshold,
                         embedding_batch_threads=tuning.batch_threads, lean_embedder=True)
    if roots:
        rag.index_roots(roots)
    print(f"[Ready] 初期化 {time.time() - t0:.1f}s / indexed chunks={len(rag.chunks)}")

    session = AssistantSession(settings, llm, rag, registry, roots)
    del llm  # 下ろした後に残らないよう、session だけに持たせる
    if args.project:
        try:
            session.load_project(args.project)
        except Exception as exc:
            print(f"[Project] 指定プロジェクトは利用できません: {exc}")

    while True:
        try:
            with resting(session, args.unload_after):
                user_input = input("\n[あなた] > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n終了します。")
            break
        if not user_input:
            continue
        handled = dispatch(session, user_input)
        if handled == QUIT:
            break
        if handled:
            continue
        run_request(user_input, session)

    session.close()


if __name__ == "__main__":
    main()
