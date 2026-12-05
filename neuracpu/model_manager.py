"""
NeuraCPU モデルマネージャー (Model Manager)
- 複数モデルのプリセット定義とオンデマンド取得
- 後から任意のモデルにスケールアップ・切り替え可能な拡張機構
"""
import os
from pathlib import Path
from typing import Dict, Any, Optional
from huggingface_hub import hf_hub_download

from .paths import MODELS_DIR

MODELS_DIR.mkdir(exist_ok=True)

DEFAULT_MODEL = "qwen-3b"

MODEL_CATALOG: Dict[str, Dict[str, Any]] = {
    "qwen-3b": {
        "repo_id": "Qwen/Qwen2.5-3B-Instruct-GGUF",
        "filename": "qwen2.5-3b-instruct-q4_k_m.gguf",
        "description": "既定の軽量候補: Qwen2.5 3B Q4_K_M (CPU速度を優先)",
        "context_size": 4096,
        "is_embedding": False
    },
    "r1-7b": {
        "repo_id": "unsloth/DeepSeek-R1-Distill-Qwen-7B-GGUF",
        "filename": "DeepSeek-R1-Distill-Qwen-7B-Q3_K_M.gguf",
        "description": "比較用の高度推論候補: DeepSeek-R1 Distill Qwen 7B Q3_K_M (RAM/速度を実測)",
        "context_size": 4096,
        "is_embedding": False
    },
    "qwen3-4b": {
        "repo_id": "Qwen/Qwen3-4B-GGUF",
        "filename": "Qwen3-4B-Q4_K_M.gguf",
        "description": "品質比較候補: Qwen3 4B Q4_K_M (約2.5GB、CPU負荷は3Bより大きめ)",
        "context_size": 8192,
        "is_embedding": False
    },
    "bge-m3": {
        "repo_id": "gpustack/bge-m3-GGUF",
        "filename": "bge-m3-Q4_K_M.gguf",
        "description": "多言語高精度Embeddingモデル (約350MB, RAG外部知識用)",
        "context_size": 8192,
        "is_embedding": True
    }
}

def get_model_path(model_key: str, auto_download: bool = True) -> Path:
    """
    指定されたキーまたは直接のファイルパスからモデルの絶対パスを解決する。
    ローカルにない場合は自動ダウンロードを実行。
    """
    if model_key in MODEL_CATALOG:
        info = MODEL_CATALOG[model_key]
        local_path = MODELS_DIR / info["filename"]
        if local_path.exists():
            return local_path
        
        if not auto_download:
            raise FileNotFoundError(f"モデル '{model_key}' が見つかりません。")

        print(f"\n[ModelManager] モデル '{model_key}' をダウンロード中 ({info['filename']})...")
        hf_hub_download(
            repo_id=info["repo_id"],
            filename=info["filename"],
            local_dir=MODELS_DIR
        )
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
        exists = (MODELS_DIR / info["filename"]).exists()
        status = "★ ローカル配置済" if exists else "○ 未ダウンロード (自動取得可)"
        print(f"[{key}] : {info['description']}")
        print(f"  ファイル: {info['filename']} ({status})")
    print("=" * 60)

if __name__ == "__main__":
    list_available_models()
