"""`python -m neuracpu <コマンド>`: 他のアプリが NeuraCPU を使うための入口。

    python -m neuracpu serve ...            検索サーバーを起動する（neuracpu/search_server.py）
    python -m neuracpu ollama-register ...  モデル一覧の GGUF を Ollama へ登録する

コマンドを付けない時は、これまでの対話の CLI（`python main.py` と同じ）を起動する。
使う側は NeuraCPU の場所だけを知り、次の形で呼ぶ（.venv の場所やファイルの配置は知らなくてよい）:

    uv run --project <NeuraCPU の場所> --no-sync python -m neuracpu serve ...
"""

import importlib
import sys

COMMANDS = {
    "serve": "neuracpu.search_server",
    "ollama-register": "neuracpu.ollama_register",
}


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in COMMANDS:
        return importlib.import_module(COMMANDS[args[0]]).main(args[1:])
    if args and not args[0].startswith("-"):
        # 打ち間違い（serv など）で対話の CLI が起動して入力を待ち続けないようにする
        print(
            f"python -m neuracpu: error: 不明なコマンド '{args[0]}'（{' / '.join(COMMANDS)}）",
            file=sys.stderr,
        )
        return 2
    from neuracpu.cli import main as cli_main

    sys.argv = [sys.argv[0], *args]
    return cli_main()


if __name__ == "__main__":
    sys.exit(main())
