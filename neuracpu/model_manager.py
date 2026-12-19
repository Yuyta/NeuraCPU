"""
NeuraCPU モデルマネージャー (Model Manager)
- 複数モデルのプリセット定義とオンデマンド取得
- 後から任意のモデルにスケールアップ・切り替え可能な拡張機構

新しいモデルの足し方（どれもコードの他の場所は変えずに `--model <キー>` で使える）:
1. 組み込みとして全員に配る: 下の `BUILTIN_MODELS` に1項目足す。
2. この PC だけで試す: `models/catalog.json`（Git 管理外）に同じ形の項目を書く。
3. プログラムから: `register_model("キー", repo_id=..., filename=...)`。

項目のキー:
- `repo_id` + `filename`: Hugging Face から `models/` へ取得する GGUF。
- `path`: 手元にある GGUF の絶対パス（取得しない）。
- `description`, `context_size`, `is_embedding`: 一覧の表示と用途。
- `backend`: 使う推論バックエンド（既定 `llama.cpp`。`neuracpu.llm.available_backends()` を参照）。
- `load_options`: バックエンドへ渡す読み込み設定の上書き（llama.cpp なら `n_batch`, `chat_format` など）。
- `generation`: 生成時の設定の上書き（例: `{"temperature": 0.7, "top_p": 0.8}`）。
- `server_url`, `server_model`: `openai-compatible` バックエンドで使うローカルサーバーとモデル名。
- `query_prefix`, `document_prefix`（埋め込みモデル）: 質問と資料の埋め込みの前に付ける文（例: ruri-v3 の「検索クエリ: 」「検索文書: 」）。
- `tokenizer`（埋め込みモデル）: llama.cpp の代わりに使う Hugging Face の tokenizer.json。`repo_id` + `filename`（+ `revision`、
  `sha256`、`size`）か `path` の辞書。GGUF の区切り方が元のモデルと違う時に使う（`uv sync --extra rerank` で入る tokenizers が要る）。

版とライセンス（組み込みのモデルは必ず書く。catalog.json では任意）:
- `revision`: 取得する Hugging Face のコミット。書けば取得元が後で更新されても同じファイルを取る。
- `sha256`, `size`: ファイルの SHA-256 と大きさ。取得の直後に確かめる（`scripts/download_models.py --verify` でも）。
- `license`, `license_url`: 取得元のリポジトリのライセンス（Hugging Face の表記）と本文の場所。
- `base_model`, `base_license`: 量子化の元のモデルとそのライセンス（取得元と違う時に確かめるため）。
NeuraCPU は GGUF を配らない（`models/` は Git 管理外）。使う人が取得元から取り、各ライセンスに従う。
"""
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Any, Optional
from huggingface_hub import hf_hub_download

from .paths import MODELS_DIR

MODELS_DIR.mkdir(exist_ok=True)

USER_CATALOG_FILE = MODELS_DIR / "catalog.json"

BUILTIN_DEFAULT_MODEL = "qwen-3b"
# 環境変数で既定のモデルを変えられる（未設定なら従来どおり qwen-3b）
DEFAULT_MODEL = os.environ.get("NEURACPU_MODEL") or BUILTIN_DEFAULT_MODEL
DEFAULT_EMBEDDING_MODEL = "bge-m3"

BUILTIN_MODELS: Dict[str, Dict[str, Any]] = {
    "qwen-3b": {
        "repo_id": "Qwen/Qwen2.5-3B-Instruct-GGUF",
        "filename": "qwen2.5-3b-instruct-q4_k_m.gguf",
        "description": "既定の軽量候補: Qwen2.5 3B Q4_K_M (CPU速度を優先)",
        "context_size": 4096,
        "is_embedding": False,
        "revision": "7dabda4d13d513e3e842b20f0d435c732f172cbe",
        "sha256": "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d",
        "size": 2104932768,
        # 研究・評価の目的に限るライセンス。商用で使う時は Alibaba Cloud に許諾を求める
        "license": "qwen-research",
        "license_url": "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/blob/main/LICENSE",
        "base_model": "Qwen/Qwen2.5-3B-Instruct",
        "base_license": "qwen-research",
    },
    "r1-7b": {
        "repo_id": "unsloth/DeepSeek-R1-Distill-Qwen-7B-GGUF",
        "filename": "DeepSeek-R1-Distill-Qwen-7B-Q3_K_M.gguf",
        "description": "比較用の高度推論候補: DeepSeek-R1 Distill Qwen 7B Q3_K_M (RAM/速度を実測)",
        "context_size": 4096,
        "is_embedding": False,
        "revision": "097680e4eed7a83b3df6b0bb5e5134099cadf1b0",
        "sha256": "0931f946c6f439a3b5cc0226f39dce14c092c2ee4386be98f12ca6305cef7ec7",
        "size": 3808390880,
        "license": "apache-2.0",
        "license_url": "https://huggingface.co/unsloth/DeepSeek-R1-Distill-Qwen-7B-GGUF",
        "base_model": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        "base_license": "mit",
    },
    "qwen3-4b": {
        "repo_id": "Qwen/Qwen3-4B-GGUF",
        "filename": "Qwen3-4B-Q4_K_M.gguf",
        "description": "品質比較候補: Qwen3 4B Q4_K_M (約2.5GB、CPU負荷は3Bより大きめ)",
        "context_size": 8192,
        "is_embedding": False,
        "revision": "bc640142c66e1fdd12af0bd68f40445458f3869b",
        "sha256": "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5",
        "size": 2497280256,
        "license": "apache-2.0",
        "license_url": "https://huggingface.co/Qwen/Qwen3-4B-GGUF/blob/main/LICENSE",
        "base_model": "Qwen/Qwen3-4B",
        "base_license": "apache-2.0",
    },
    "bge-m3": {
        "repo_id": "gpustack/bge-m3-GGUF",
        "filename": "bge-m3-Q4_K_M.gguf",
        "description": "多言語高精度Embeddingモデル (約420MB, RAG外部知識用)",
        "context_size": 8192,
        "is_embedding": True,
        "revision": "2d48f1737679ad900d5c26c5aad5410e9c70fdca",
        "sha256": "6d39681b26c61279ac1f82db35a04a05009e94c415b51c858ff571489a82fc06",
        "size": 437778496,
        "license": "mit",
        "license_url": "https://huggingface.co/gpustack/bge-m3-GGUF",
        "base_model": "BAAI/bge-m3",
        "base_license": "mit",
    }
}

# 実際に使う一覧（組み込み + models/catalog.json + register_model）
MODEL_CATALOG: Dict[str, Dict[str, Any]] = {key: dict(value) for key, value in BUILTIN_MODELS.items()}


def _validate_spec(key: str, spec: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(spec, dict):
        raise ValueError(f"モデル '{key}' の定義は辞書にしてください")
    backend = spec.get("backend", "llama.cpp")
    if backend == "llama.cpp" and not spec.get("path") and not (spec.get("repo_id") and spec.get("filename")):
        raise ValueError(f"モデル '{key}' には repo_id と filename、または path が必要です")
    spec.setdefault("description", "")
    spec.setdefault("is_embedding", False)
    return spec


def register_model(key: str, **spec: Any) -> Dict[str, Any]:
    """モデルを一覧に加える（同じキーは上書き）。"""
    MODEL_CATALOG[key] = _validate_spec(key, dict(spec))
    return MODEL_CATALOG[key]


def load_user_catalog(path: Path = USER_CATALOG_FILE) -> int:
    """`models/catalog.json`（`{"キー": {...}}`）を読み込んで一覧に加える。無ければ何もしない。"""
    if not path.is_file():
        return 0
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"[ModelManager] {path} を読めません: {exc}")
        return 0
    if not isinstance(data, dict):
        print(f"[ModelManager] {path} は {{\"キー\": {{...}}}} の形にしてください")
        return 0
    loaded = 0
    for key, spec in data.items():
        try:
            register_model(key, **spec)
            loaded += 1
        except (TypeError, ValueError) as exc:
            print(f"[ModelManager] {path} の '{key}' を無視しました: {exc}")
    return loaded


def get_model_spec(model_key: str) -> Optional[Dict[str, Any]]:
    """一覧の項目を返す。キーでなければ（直接のパスなど）None。"""
    return MODEL_CATALOG.get(model_key)


def _local_file(info: Dict[str, Any]) -> Optional[Path]:
    if info.get("path"):
        return Path(info["path"]).expanduser()
    if info.get("filename"):
        return MODELS_DIR / info["filename"]
    return None


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_model_file(info: Dict[str, Any], path: Path) -> Optional[str]:
    """一覧の size・sha256 とファイルを比べる。合えば None、違えば理由（書いていない項目は比べない）"""
    if info.get("size") is not None and path.stat().st_size != int(info["size"]):
        return f"大きさ {path.stat().st_size} != {info['size']}"
    if info.get("sha256") and file_sha256(path) != str(info["sha256"]).lower():
        return "SHA-256 が違います"
    return None


def get_tokenizer_path(model_key: str, auto_download: bool = True) -> Optional[Path]:
    """一覧の `tokenizer` が指す tokenizer.json の場所。書いていなければ None（llama.cpp の区切り方を使う）。

    取得先は models/tokenizers/<repo_id>/。同じ tokenizer を使うモデルどうしで1つを共有する。
    """
    info = (MODEL_CATALOG.get(model_key) or {}).get("tokenizer")
    if not info:
        return None
    if info.get("path"):
        return Path(info["path"]).expanduser()
    folder = MODELS_DIR / "tokenizers" / str(info["repo_id"]).replace("/", "--")
    local_path = folder / info["filename"]
    if not local_path.exists():
        if not auto_download:
            raise FileNotFoundError(f"モデル '{model_key}' の tokenizer が見つかりません。")
        print(f"[ModelManager] モデル '{model_key}' の tokenizer を取得中 ({info['repo_id']}/{info['filename']})...")
        hf_hub_download(repo_id=info["repo_id"], filename=info["filename"],
                        revision=info.get("revision"), local_dir=folder)
    problem = check_model_file(info, local_path)
    if problem:
        local_path.unlink(missing_ok=True)
        raise RuntimeError(f"モデル '{model_key}' の tokenizer が一覧と合いません（{problem}）。消しました")
    return local_path


def get_model_path(model_key: str, auto_download: bool = True) -> Path:
    """
    指定されたキーまたは直接のファイルパスからモデルの絶対パスを解決する。
    ローカルにない場合は自動ダウンロードを実行。
    """
    if model_key in MODEL_CATALOG:
        info = MODEL_CATALOG[model_key]
        local_path = _local_file(info)
        if local_path is None:
            raise ValueError(f"モデル '{model_key}' はファイルを持ちません (backend={info.get('backend')})")
        if local_path.exists():
            return local_path

        if not auto_download or info.get("path"):
            raise FileNotFoundError(f"モデル '{model_key}' が見つかりません。")

        print(f"\n[ModelManager] モデル '{model_key}' をダウンロード中 ({info['filename']})...")
        if info.get("license"):
            print(f"[ModelManager] ライセンス: {info['license']} {info.get('license_url', '')}".rstrip())
        hf_hub_download(
            repo_id=info["repo_id"],
            filename=info["filename"],
            revision=info.get("revision"),
            local_dir=MODELS_DIR
        )
        problem = check_model_file(info, local_path)
        if problem:
            local_path.unlink(missing_ok=True)
            raise RuntimeError(f"モデル '{model_key}' の取得したファイルが一覧と合いません（{problem}）。消しました")
        print(f"[ModelManager] ダウンロード完了: {local_path.name}")
        return local_path

    # 直接パスが指定された場合
    custom_path = Path(model_key)
    if custom_path.exists():
        return custom_path

    raise ValueError(f"未知のモデルキーまたは無効なパスです: {model_key}. 利用可能: {list(MODEL_CATALOG.keys())}")


def list_available_models():
    """利用可能なモデル一覧とローカル存在状況を表示"""
    print("=" * 60)
    print("  NeuraCPU 利用可能モデルカタログ")
    print("=" * 60)
    for key, info in MODEL_CATALOG.items():
        print(f"[{key}] : {info['description']}")
        local_path = _local_file(info)
        if local_path is None:
            print(f"  バックエンド: {info.get('backend')} ({info.get('server_model') or key})")
            continue
        exists = local_path.exists()
        status = "★ ローカル配置済" if exists else (
            "○ ファイルがありません" if info.get("path") else "○ 未ダウンロード (自動取得可)")
        print(f"  ファイル: {info.get('filename') or local_path} ({status})")
        if info.get("license"):
            print(f"  ライセンス: {info['license']} {info.get('license_url', '')}".rstrip())
    print("=" * 60)


load_user_catalog()

if __name__ == "__main__":
    list_available_models()
