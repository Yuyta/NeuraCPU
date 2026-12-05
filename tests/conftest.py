import sys
from pathlib import Path

# リポジトリ直下の neuracpu パッケージを読めるようにする
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
