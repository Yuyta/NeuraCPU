"""
NeuraCPU コード差分・自動適用モジュール (Code Applier & Patch Tool)
- AIの回答から変更・新規コードブロックを抽出
- 安全なバックアップ (.bak) 作成
- 差分 (Unified Diff) 表示
- ローカルファイルへの自動適用
"""
import os
import re
import difflib
from pathlib import Path
from typing import List, Dict, Any, Optional

class CodeApplier:
    def __init__(self, project_root: str):
        self.project_root = Path(project_root).resolve()

    def _safe_target(self, filepath: str) -> Path:
        candidate = Path(filepath)
        if candidate.is_absolute():
            raise ValueError("絶対パスへの書き込みは許可されません")
        target = (self.project_root / candidate).resolve()
        if not target.is_relative_to(self.project_root):
            raise ValueError("プロジェクト外への書き込みは許可されません")
        return target

    def extract_code_blocks(self, ai_text: str) -> List[Dict[str, Any]]:
        """
        AIの出力テキストからファイルパスとコードブロックを抽出
        形式例:
        ```python:src/main.py
        ...
        ```
        または
        // [ファイル: src/main.py]
        ```python
        ...
        ```
        """
        blocks = []
        
        # パターン1: ```language:filepath
        pattern1 = r"```(?:\w+)?:([^\n\r]+)[\r\n](.*?)```"
        for match in re.finditer(pattern1, ai_text, re.DOTALL):
            filepath = match.group(1).strip()
            content = match.group(2)
            blocks.append({"filepath": filepath, "content": content})

        # パターン2: [ファイル: filepath] ... ```...```
        pattern2 = r"(?:\[ファイル|File):\s*([^\n\r\]]+)\]?[\r\n]+```(?:\w+)?[\r\n](.*?)```"
        for match in re.finditer(pattern2, ai_text, re.DOTALL):
            filepath = match.group(1).strip().strip("`").strip("'").strip('"')
            content = match.group(2)
            # 重複排除
            if not any(b["filepath"] == filepath for b in blocks):
                blocks.append({"filepath": filepath, "content": content})

        return blocks

    def generate_diff(self, filepath: str, new_content: str) -> Optional[str]:
        """既存ファイルと新しいコードのUnified Diffを生成"""
        target_path = self._safe_target(filepath)
        old_lines = []
        if target_path.exists():
            try:
                old_lines = target_path.read_text(encoding="utf-8", errors="ignore").splitlines(keepends=True)
            except Exception:
                old_lines = []

        new_lines = [line + "\n" for line in new_content.splitlines()]
        diff = difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"a/{filepath}" if target_path.exists() else "/dev/null",
            tofile=f"b/{filepath}",
            lineterm=""
        )
        diff_text = "\n".join(diff)
        return diff_text if diff_text.strip() else None

    def apply_block(self, filepath: str, new_content: str, create_backup: bool = True) -> bool:
        """ファイルを更新または新規作成"""
        target_path = self._safe_target(filepath)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        if target_path.exists() and create_backup:
            backup_path = target_path.with_suffix(target_path.suffix + ".bak")
            try:
                backup_path.write_text(target_path.read_text(encoding="utf-8", errors="ignore"), encoding="utf-8")
                print(f"[Apply] バックアップ作成: {backup_path.name}")
            except Exception as e:
                print(f"[Apply] バックアップ失敗 (スキップ): {e}")

        try:
            target_path.write_text(new_content, encoding="utf-8")
            print(f"[Apply] 適用成功: {filepath}")
            return True
        except Exception as e:
            print(f"[Apply] 書き込みエラー ({filepath}): {e}")
            return False
