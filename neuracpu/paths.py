"""Repository-relative locations shared by every module.

The package lives in ``<repo>/neuracpu/``; model files, the built-in knowledge folder and
local state stay at the repository root exactly where they were before the package existed,
so existing caches, registered sources and external callers keep working.
"""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
# Built-in knowledge folder indexed by the CLI by default (also holds the local source registry
# and the CLI's embedding cache; both are ignored by Git).
DOCS_DIR = REPO_ROOT / "docs"
# GGUF models downloaded on demand, plus the optional reranker cache.
MODELS_DIR = REPO_ROOT / "models"
# Run data written by services (search indexes per consumer, Ollama Modelfiles). Ignored by Git.
DATA_DIR = REPO_ROOT / "data"
