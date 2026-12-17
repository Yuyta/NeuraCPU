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
import os
import time
from pathlib import Path

from .commands import QUIT, dispatch
from .document_sources import SourceRegistry
from .llm import add_backend_arguments, available_backends
from .model_manager import DEFAULT_EMBEDDING_MODEL, DEFAULT_MODEL, MODEL_CATALOG
from .paths import DOCS_DIR
from .rag_engine import LocalRAGEngine
from .session import AssistantSession, SessionSettings, collect_roots, load_model
from .tasks import run_request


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
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 4),
                        help="推論スレッド数。Pコア固定ではありません。1/2/4/6/8/12で実機比較してください")
    parser.add_argument("--context", type=int, default=4096, help="コンテキスト長 (既定4096)")
    add_backend_arguments(parser)
    parser.add_argument("--no-speculative", action="store_true", help="Prompt Lookup投機的デコードを無効化")
    parser.add_argument("--no-dense", action="store_true", help="埋め込みモデルをロードせず、語彙検索と完全一致のみ使用")
    parser.add_argument("--dense-threshold", type=float, default=0.27, help="Cosine similarityの最小値。評価データで調整してください")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL,
                        help="Dense検索の埋め込みモデルキー (変えると索引の埋め込みは作り直されます)")
    parser.add_argument("--reranker", action="store_true", help="任意の日本語対応CPU Cross-Encoder rerankerを有効化 (初回モデル取得あり)")
    parser.add_argument("--reranker-model", default="BAAI/bge-reranker-v2-m3-int8",
                        help="FastEmbed Cross-Encoder model key")
    return parser.parse_args(argv)


def settings_from_args(args) -> SessionSettings:
    known = {"model", "deep_model", "backend", "project", "source", "rag", "web", "threads", "context", "no_speculative",
             "no_dense", "dense_threshold", "embedding_model", "reranker", "reranker_model"}
    return SessionSettings(
        model=args.model, threads=args.threads, context=args.context,
        speculative=not args.no_speculative, backend=args.backend, deep_model=args.deep_model,
        backend_options={key: value for key, value in vars(args).items() if key not in known},
        rag_enabled=args.rag, extra_sources=list(args.source), web_enabled=args.web)


def main():
    args = parse_args()
    if args.threads < 1:
        raise SystemExit("--threads は1以上にしてください")
    if args.context < 1024:
        raise SystemExit("--context は1024以上にしてください")

    print("=" * 72)
    print(" NeuraCPU — CPU only / grounded local & Web retrieval")
    print(" /sources /addsource /removesource /reindex /local /web /think /deep /models /clear /apply /project /quit")
    print(" Web検索語はBrave Searchへ（長考では、Wikipedia・はてなブックマーク・Frankfurterへも）送信されます。")
    print(" ローカル検索結果はWeb検索へ渡しません。")
    print("=" * 72)

    settings = settings_from_args(args)
    registry = SourceRegistry()
    project_path = Path(args.project).expanduser().resolve() if args.project else None
    roots = collect_roots(settings, registry, project_path)

    t0 = time.time()
    llm = load_model(settings)
    rag = LocalRAGEngine(embedding_threads=min(args.threads, 4),
                         cache_file=DOCS_DIR / "knowledge_cache.npz",
                         embedding_model_key=args.embedding_model,
                         enable_dense=not args.no_dense,
                         reranker_model_key=args.reranker_model if args.reranker else None,
                         dense_min_score=args.dense_threshold)
    if roots:
        rag.index_roots(roots)
    print(f"[Ready] 初期化 {time.time() - t0:.1f}s / indexed chunks={len(rag.chunks)}")

    session = AssistantSession(settings, llm, rag, registry, roots)
    if args.project:
        try:
            session.load_project(args.project)
        except Exception as exc:
            print(f"[Project] 指定プロジェクトは利用できません: {exc}")

    while True:
        try:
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
