"""Explicit, local-only document source discovery and text extraction."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from .paths import DOCS_DIR

SUPPORTED_EXTENSIONS = {
    ".txt", ".md", ".rst", ".log", ".json", ".jsonl", ".yaml", ".yml",
    ".toml", ".ini", ".cfg", ".xml", ".html", ".htm", ".csv", ".tsv",
    ".pdf", ".docx", ".xlsx", ".xlsm", ".pptx", ".py", ".pyi", ".js",
    ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".vue", ".svelte", ".html",
    ".css", ".scss", ".less", ".rs", ".go", ".c", ".h", ".cpp", ".hpp",
    ".java", ".kt", ".swift", ".cs", ".php", ".rb", ".sql", ".sh", ".ps1",
    ".bat", ".dockerfile", ".makefile", ".gradle", ".proto", ".graphql",
}
IGNORE_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "env", "node_modules",
    "__pycache__", "dist", "build", "target", "vendor", ".cache",
    ".next", ".nuxt", "coverage", "site-packages", "models",
}
IGNORE_NAMES = {".env", ".env.local", ".env.production", "id_rsa", "id_ed25519",
                "package-lock.json", "pnpm-lock.yaml", "yarn.lock", "uv.lock",
                "poetry.lock", "cargo.lock", "gemfile.lock", "sources.json",
                "rag_eval.jsonl", "rag_eval.example.jsonl", "rag_eval_results.json",
                "model_benchmark_results.json", "retrieval_eval_results.json"}
MAX_FILE_SIZE = 2 * 1024 * 1024
SOURCES_FILE = DOCS_DIR / "sources.json"


class SourceRegistry:
    """Persists only user-selected local roots; source contents stay on disk."""
    def __init__(self, config_path: Optional[Path] = None):
        self.config_path = Path(config_path or SOURCES_FILE)
        self.sources: List[Dict[str, str]] = []
        try:
            payload = json.loads(self.config_path.read_text(encoding="utf-8"))
            self.sources = [item for item in payload.get("sources", [])
                            if isinstance(item, dict) and item.get("path")]
        except (OSError, ValueError, TypeError):
            self.sources = []

    def add(self, path: str | Path, name: Optional[str] = None) -> Dict[str, str]:
        resolved = Path(path).expanduser().resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"情報源が見つかりません: {resolved}")
        if resolved.is_file() and resolved.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"未対応のファイル形式です: {resolved.suffix}")
        key = str(resolved).casefold()
        for item in self.sources:
            if item["path"].casefold() == key:
                return item
        item = {"name": name or resolved.name or str(resolved), "path": str(resolved)}
        self.sources.append(item)
        self._save()
        return item

    def remove(self, selector: str) -> bool:
        value = selector.strip().strip('"').strip("'")
        kept = [item for item in self.sources
                if item["path"].casefold() != value.casefold() and item["name"].casefold() != value.casefold()]
        if len(kept) == len(self.sources) and value.isdigit():
            idx = int(value) - 1
            if 0 <= idx < len(self.sources):
                del self.sources[idx]
                self._save()
                return True
        if len(kept) == len(self.sources):
            return False
        self.sources = kept
        self._save()
        return True

    def roots(self) -> List[Path]:
        return [Path(item["path"]) for item in self.sources if Path(item["path"]).exists()]

    def _save(self):
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(json.dumps({"version": 1, "sources": self.sources},
                                               ensure_ascii=False, indent=2), encoding="utf-8")


class _TextHTMLParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: List[str] = []
        self.skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag.lower() in {"script", "style", "noscript", "svg"}:
            self.skip_depth += 1
        elif tag.lower() in {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "section"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag.lower() in {"script", "style", "noscript", "svg"} and self.skip_depth:
            self.skip_depth -= 1
        elif tag.lower() in {"p", "div", "li", "tr", "h1", "h2", "h3", "section"}:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip_depth:
            self.parts.append(data)


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\t\v\f ]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md", ".rst", ".log", ".json", ".jsonl", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".py", ".pyi", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".vue", ".svelte", ".css", ".scss", ".less", ".rs", ".go", ".c", ".h", ".cpp", ".hpp", ".java", ".kt", ".swift", ".cs", ".php", ".rb", ".sql", ".sh", ".ps1", ".bat", ".dockerfile", ".makefile", ".gradle", ".proto", ".graphql"}:
        return clean_text(path.read_text(encoding="utf-8", errors="replace"))
    if suffix in {".html", ".htm", ".xml"}:
        parser = _TextHTMLParser()
        parser.feed(path.read_text(encoding="utf-8", errors="replace"))
        return clean_text("".join(parser.parts))
    if suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        rows = csv.reader(io.StringIO(path.read_text(encoding="utf-8-sig", errors="replace")), delimiter=delimiter)
        return clean_text("\n".join(" | ".join(cell.strip() for cell in row) for row in rows))
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("PDF読み込みには pypdf が必要です (uv sync)") from exc
        reader = PdfReader(str(path))
        return clean_text("\n\n".join(f"[ページ {i + 1}]\n{page.extract_text() or ''}" for i, page in enumerate(reader.pages)))
    if suffix == ".docx":
        try:
            from docx import Document
        except ImportError as exc:
            raise RuntimeError("DOCX読み込みには python-docx が必要です (uv sync)") from exc
        doc = Document(str(path))
        parts = [p.text for p in doc.paragraphs]
        for table_no, table in enumerate(doc.tables, 1):
            parts.append(f"[表 {table_no}]")
            parts.extend(" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows)
        return clean_text("\n".join(parts))
    if suffix in {".xlsx", ".xlsm"}:
        try:
            from openpyxl import load_workbook
        except ImportError as exc:
            raise RuntimeError("Excel読み込みには openpyxl が必要です (uv sync)") from exc
        workbook = load_workbook(path, read_only=True, data_only=True)
        parts = []
        try:
            for sheet in workbook.worksheets:
                parts.append(f"[シート: {sheet.title}]")
                for row_no, row in enumerate(sheet.iter_rows(values_only=True), 1):
                    values = [str(value) for value in row if value is not None]
                    if values:
                        parts.append(f"{row_no}: " + " | ".join(values))
        finally:
            workbook.close()
        return clean_text("\n".join(parts))
    if suffix == ".pptx":
        try:
            from pptx import Presentation
        except ImportError as exc:
            raise RuntimeError("PowerPoint読み込みには python-pptx が必要です (uv sync)") from exc
        presentation = Presentation(str(path))
        parts = []
        for slide_no, slide in enumerate(presentation.slides, 1):
            parts.append(f"[スライド {slide_no}]")
            for shape in slide.shapes:
                if getattr(shape, "has_text_frame", False):
                    parts.append(shape.text)
                if getattr(shape, "has_table", False):
                    parts.extend(" | ".join(cell.text for cell in row.cells) for row in shape.table.rows)
        return clean_text("\n".join(parts))
    return ""


def discover_files(roots: Sequence[Path], max_file_size: int = MAX_FILE_SIZE) -> List[Path]:
    found: List[Path] = []
    for root in roots:
        root = Path(root).expanduser().resolve()
        if not root.exists():
            continue
        candidates: Iterable[Path]
        if root.is_file():
            candidates = [root]
        else:
            paths = []
            for base, dirs, files in os.walk(root):
                dirs[:] = [d for d in dirs if d not in IGNORE_DIRS and not d.startswith(".")]
                paths.extend(Path(base) / name for name in files)
            candidates = paths
        for path in candidates:
            try:
                if path.is_symlink():
                    continue
                if path.name.lower() in IGNORE_NAMES or path.name.lower().startswith((".env.", "credentials", "secrets.")):
                    continue
                if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    continue
                stat = path.stat()
                if stat.st_size <= max_file_size and stat.st_size > 0:
                    found.append(path.resolve())
            except OSError:
                continue
    return sorted(set(found), key=lambda item: str(item).casefold())


def file_fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

