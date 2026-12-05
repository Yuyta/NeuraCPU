"""Download one of the model presets from neuracpu/model_manager.py."""
import argparse
import sys
from pathlib import Path

# scripts/ から直接実行しても neuracpu パッケージ（リポジトリ直下）を読めるようにする
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neuracpu.model_manager import MODEL_CATALOG, get_model_path  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", default="qwen-3b", choices=MODEL_CATALOG)
    args = parser.parse_args()
    path = get_model_path(args.model)
    print(f"Model ready: {path} ({path.stat().st_size / (1024 * 1024):.0f} MiB)")


if __name__ == "__main__":
    main()
