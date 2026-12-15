"""`--project` で指定したフォルダのファイル一覧と構成ツリー。"""
from __future__ import annotations

from pathlib import Path
from typing import List

from .document_sources import discover_files


class ProjectAnalyzer:
    def __init__(self, project_path: str):
        self.project_path = Path(project_path).expanduser().resolve()
        if not self.project_path.exists() or not self.project_path.is_dir():
            raise ValueError(f"プロジェクトディレクトリが存在しません: {project_path}")
        self.files: List[Path] = []
        self.tree_str = ""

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
