"""Structure-aware source code chunking with lightweight cross-file symbol metadata."""
from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PYTHON_EXTENSIONS = {".py", ".pyi"}
CODE_EXTENSIONS = {
    ".py", ".pyi", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".vue",
    ".svelte", ".rs", ".go", ".c", ".h", ".cpp", ".hpp", ".java", ".kt",
    ".swift", ".cs", ".php", ".rb", ".sql", ".sh", ".ps1", ".bat",
}
SYMBOL_RE = re.compile(
    r"^\s*(?:(?:export|public|private|protected|static|async|abstract|final)\s+)*(?:def|class|function|interface|type|enum|struct|trait|impl|fn|func|module)\s+([\w$]+)",
    re.MULTILINE,
)


def _node_start(node: ast.AST) -> int:
    start = int(getattr(node, "lineno", 1))
    for decorator in getattr(node, "decorator_list", []):
        start = min(start, int(getattr(decorator, "lineno", start)))
    return start


def _split_lines(text: str, start: int, end: int, size: int, overlap: int, symbol: str) -> List[Dict[str, Any]]:
    lines = text.splitlines()
    output = []
    cursor = max(0, start - 1)
    stop = min(len(lines), end)
    while cursor < stop:
        chunk_start = cursor
        chars = 0
        chunk_lines = []
        while cursor < stop and (chars < size or not chunk_lines):
            line = lines[cursor]
            chunk_lines.append(line)
            chars += len(line) + 1
            cursor += 1
        content = "\n".join(chunk_lines).strip()
        if content:
            output.append({"text": content, "line_start": chunk_start + 1,
                           "line_end": cursor, "symbol": symbol})
        if cursor >= stop:
            break
        rewind = min(len(chunk_lines) - 1, max(0, overlap // max(30, chars // max(1, len(chunk_lines)))))
        cursor = max(chunk_start + 1, cursor - rewind)
    return output


def structure_code(path: Path, text: str, chunk_size: int = 900,
                   chunk_overlap: int = 120) -> List[Dict[str, Any]]:
    """Split Python by AST symbols; use declaration spans for other common languages."""
    lines = text.splitlines()
    if not lines:
        return []
    spans: List[Tuple[int, int, str]] = []
    if path.suffix.lower() in PYTHON_EXTENSIONS:
        try:
            tree = ast.parse(text)
            nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
            for node in nodes:
                spans.append((_node_start(node), int(node.end_lineno), node.name))
            spans.sort()
            covered = set()
            for node in nodes:
                covered.update(range(_node_start(node), int(node.end_lineno) + 1))
            module_lines = [idx for idx, line in enumerate(lines, 1)
                            if idx not in covered and line.strip()]
            if module_lines:
                group_start = previous = module_lines[0]
                for line_no in module_lines[1:]:
                    if line_no > previous + 2:
                        spans.append((group_start, previous, "module/imports"))
                        group_start = line_no
                    previous = line_no
                spans.append((group_start, previous, "module/imports"))
            spans.sort()
        except (SyntaxError, ValueError):
            spans = []
    else:
        matches = list(SYMBOL_RE.finditer(text))
        for i, match in enumerate(matches):
            start = text.count("\n", 0, match.start()) + 1
            end = text.count("\n", 0, matches[i + 1].start()) if i + 1 < len(matches) else len(lines)
            spans.append((start, max(start, end), match.group(1)))
        if spans and spans[0][0] > 1:
            spans.insert(0, (1, spans[0][0] - 1, "module/header"))

    if not spans:
        return _split_lines(text, 1, len(lines), chunk_size, chunk_overlap, "")

    chunks: List[Dict[str, Any]] = []
    for start, end, symbol in spans:
        chunks.extend(_split_lines(text, start, end, chunk_size, chunk_overlap, symbol))
    for chunk in chunks:
        tokens = set(re.findall(r"\b[A-Za-z_$][\w$]*\b", chunk["text"]))
        tokens.discard(chunk["symbol"])
        chunk["references"] = sorted(tokens)
    return chunks

