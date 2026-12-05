"""/apply のコード抽出・差分・書き込みの安全性（旧 test_applier_and_router.py を pytest にしたもの）。"""
import pytest

from neuracpu.code_applier import CodeApplier

SAMPLE = (
    "新しいユーティリティ関数を `sample_tool.py` に作成しました。\n\n"
    "```python:sample_tool.py\n"
    "def compute_throughput(tokens: int, duration_sec: float) -> float:\n"
    "    if duration_sec <= 0:\n"
    "        return 0.0\n"
    "    return round(tokens / duration_sec, 2)\n"
    "```\n"
)


def test_extract_diff_and_apply_with_backup(tmp_path):
    applier = CodeApplier(str(tmp_path))
    blocks = applier.extract_code_blocks(SAMPLE)
    assert [b["filepath"] for b in blocks] == ["sample_tool.py"]
    block = blocks[0]

    diff = applier.generate_diff(block["filepath"], block["content"])
    assert diff.startswith("--- /dev/null")
    assert applier.apply_block(block["filepath"], block["content"]) is True
    target = tmp_path / "sample_tool.py"
    assert "compute_throughput" in target.read_text(encoding="utf-8")

    assert applier.apply_block("sample_tool.py", "x = 1\n") is True
    assert (tmp_path / "sample_tool.py.bak").read_text(encoding="utf-8") == block["content"]


def test_file_label_pattern_is_extracted(tmp_path):
    text = "[ファイル: src/app.py]\n```python\nprint('hi')\n```"
    assert CodeApplier(str(tmp_path)).extract_code_blocks(text) == [
        {"filepath": "src/app.py", "content": "print('hi')\n"}
    ]


@pytest.mark.parametrize("path", ["../outside.py", "sub/../../outside.py"])
def test_refuses_paths_outside_the_project(tmp_path, path):
    applier = CodeApplier(str(tmp_path / "project"))
    with pytest.raises(ValueError):
        applier.apply_block(path, "x = 1\n")


def test_refuses_absolute_paths(tmp_path):
    with pytest.raises(ValueError):
        CodeApplier(str(tmp_path)).generate_diff(str(tmp_path / "abs.py"), "x = 1\n")
