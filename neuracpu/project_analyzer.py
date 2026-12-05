"""Repository overview and query interface backed by LocalRAGEngine."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from .document_sources import discover_files
from .rag_engine import LocalRAGEngine


class ProjectAnalyzer:
    def __init__(self, project_path: str, rag_engine: Optional[LocalRAGEngine] = None):
        self.project_path = Path(project_path).expanduser().resolve()
        if not self.project_path.exists() or not self.project_path.is_dir():
            raise ValueError(f"プロジェクトディレクトリが存在しません: {project_path}")
        self.rag = rag_engine or LocalRAGEngine(cache_file=self.project_path / ".neuracpu_cache.npz")
        self.files: List[Path] = []
        self.tree_str = ""
        self.chunks: List[Dict[str, Any]] = []

    def scan_project(self) -> List[Path]:
        self.files = [path for path in discover_files([self.project_path])
                      if path.suffix.lower() in {
                          ".py", ".pyi", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".vue",
                          ".svelte", ".html", ".css", ".scss", ".json", ".yaml", ".yml", ".toml",
                          ".md", ".rst", ".txt", ".rs", ".go", ".c", ".cpp", ".h", ".hpp", ".java",
                          ".kt", ".swift", ".cs", ".php", ".rb", ".sql", ".sh", ".ps1", ".bat",
                      }]
        return self.files

    def generate_tree(self, max_depth: int = 5, max_entries: int = 100) -> str:
        if not self.files:
            self.scan_project()
        lines = [f"{self.project_path.name}/"]
        directories = set()
        for path in self.files:
            rel = path.relative_to(self.project_path)
            if len(rel.parts) > max_depth:
                continue
            for parent in rel.parents:
                if parent == Path("."):
                    continue
                directories.add(parent.as_posix())
            directories.add(rel.as_posix())
        for entry in sorted(directories, key=lambda value: (value.count("/"), value.casefold()))[:max_entries]:
            depth = entry.count("/") + 1
            lines.append(f"{'  ' * depth}├── {entry.rsplit('/', 1)[-1]}")
        if len(directories) > max_entries:
            lines.append(f"  ... ({len(directories) - max_entries} 件省略)")
        self.tree_str = "\n".join(lines)
        return self.tree_str

    def index_codebase(self, chunk_size: int = 900, chunk_overlap: int = 120, force_rebuild: bool = False):
        self.scan_project()
        self.generate_tree()
        self.rag.index_roots([self.project_path], chunk_size, chunk_overlap, force_rebuild)
        self.chunks = self.rag.chunks

    def format_prompt_context(self, query: str, top_k: int = 5) -> str:
        if not self.tree_str:
            self.scan_project()
            self.generate_tree()
        retrieved = self.rag.search(query, top_k=top_k)
        lines = ["【対象プロジェクト情報】", f"ルート: {self.project_path}",
                 "▼ ファイル構成", self.tree_str, "▼ 質問に関連する検索結果"]
        for result in retrieved:
            lines.append(f"\n[{result['source_id']}] {result['locator']} / symbol={result.get('symbol') or 'n/a'}")
            lines.append(result["text"])
        return "\n".join(lines)
