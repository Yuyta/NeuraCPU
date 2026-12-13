"""Download one of the model presets from neuracpu/model_manager.py."""
import argparse
import sys
from pathlib import Path

# scripts/ から直接実行しても neuracpu パッケージ（リポジトリ直下）を読めるようにする
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neuracpu.model_manager import MODEL_CATALOG, check_model_file, get_model_path  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", default="qwen-3b", choices=MODEL_CATALOG)
    parser.add_argument("--verify", action="store_true",
                        help="手元のファイルを一覧の大きさ・SHA-256 と比べる（取得はしない）")
    args = parser.parse_args()
    if args.verify:
        path = get_model_path(args.model, auto_download=False)
        problem = check_model_file(MODEL_CATALOG[args.model], path)
        print(f"{'NG' if problem else 'OK'}: {path}" + (f" ({problem})" if problem else ""))
        raise SystemExit(1 if problem else 0)
    path = get_model_path(args.model)
    print(f"Model ready: {path} ({path.stat().st_size / (1024 * 1024):.0f} MiB)")


if __name__ == "__main__":
    main()
