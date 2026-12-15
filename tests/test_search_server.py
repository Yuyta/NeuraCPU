import re

import pytest

from neuracpu.passages import best_passages, join_headings, line_range, select_evidence
from neuracpu.search_profile import is_relevant
from neuracpu.wikipedia import Wikipedia, content_runs, search_terms, title_candidates


def tokens(text):
    return re.findall(r"\w", text)


@pytest.mark.parametrize(
    "query, expected",
    [
        ("富士山の高さは？", "富士山の高さ"),
        ("ネットで llama.cpp について調べて", "llama.cpp"),
        ("日本の首都はどこ？", "日本の首都"),
        ("Qwen3.5 はいつ発表された？", "Qwen3.5 はいつ発表された"),
        ("？", "？"),
    ],
)
def test_search_terms_drops_question_wording(query, expected):
    assert search_terms(query) == expected


def test_best_passages_keeps_short_text():
    assert best_passages(tokens, "犬", "犬は動物です。猫も動物です。", 100) == (
        "犬は動物です。\n猫も動物です。"
    )


def test_best_passages_picks_overlapping_paragraphs_within_budget():
    text = "冒頭の定義です。\n" + "\n".join(f"関係のない段落{i}です。" * 3 for i in range(20))
    text += "\n富士山の標高は3776メートルです。"
    picked = best_passages(tokens, "富士山の標高", text, 60)
    assert "3776" in picked
    assert picked.startswith("冒頭")  # 冒頭は定義が多いので残す
    assert len(picked) <= 60 * 1.3 + 20


def test_line_range_drops_the_file_name():
    assert line_range({"path": "C:/x/manual.html", "locator": "manual.html:181-204"}) == "181-204行"
    assert line_range({"path": "a.pdf", "locator": "a.pdf:p3"}) == "p3"


@pytest.mark.parametrize(
    "dense, sparse, expected",
    [
        (0.66, 11.7, True),
        (0.53, 4.2, False),
        (0.56, 7.2, False),
        (0.63, 0.0, True),
        (0.56, 9.7, False),
        (0.44, 1.4, False),
    ],
)
def test_is_relevant(dense, sparse, expected):
    assert is_relevant({"dense_score": dense, "sparse_score": sparse}) is expected


@pytest.mark.parametrize(
    "query, expected",
    [
        ("将棋の駒は全部で何枚？", "将棋 駒"),
        ("東京タワーの高さは？", "東京タワー"),  # 送り仮名で切れた1文字は外す
        ("ダイナマイトを発明したのは誰？", "ダイナマイト 発明"),
        ("ネットで llama.cpp について調べて", "llama.cpp"),
        ("Raspberry Pi 5 の最新の OS のバージョンは？", "Raspberry Pi 5 最新 OS バージョン"),
    ],
)
def test_content_words_for_wikipedia(query, expected):
    assert " ".join(content_runs(query)) == expected


def test_title_candidates_try_the_noun_phrase_then_the_longest_word():
    assert title_candidates("将棋の駒は全部で何枚？") == ["将棋の駒", "将棋"]
    assert title_candidates("東京タワーの高さは？") == ["東京タワー"]


def test_wikipedia_waits_between_requests_and_caches_answers():
    now = [100.0]
    slept = []
    wiki = Wikipedia(clock=lambda: now[0], sleep=slept.append)
    fetched = []

    def fake_fetch(request):
        fetched.append(request.full_url)
        if "list=search" in request.full_url:
            return {"query": {"search": [{"title": "富士山"}]}}
        page = {"title": "富士山", "extract": "標高3776m", "fullurl": "u"}
        return {"query": {"pages": {"1": page}}}

    wiki._fetch = fake_fetch
    assert wiki.search("富士山の高さは？")[0]["title"] == "富士山"
    assert wiki.search("富士山の高さは？")[0]["title"] == "富士山"
    assert len(fetched) == 2  # 検索と本文の2回。2回目は覚えた答えを使う
    wiki.search("エベレストの標高は？")
    assert slept and all(s == pytest.approx(1.0) for s in slept)  # 続けて問い合わせる時は1秒あける


def test_wikipedia_backs_off_after_429():
    import urllib.error

    now = [0.0]
    wiki = Wikipedia(clock=lambda: now[0], sleep=lambda s: None)
    calls = []

    def limited(request):
        calls.append(1)
        raise urllib.error.HTTPError(request.full_url, 429, "Too Many Requests", {}, None)

    wiki._fetch = limited
    with pytest.raises(urllib.error.HTTPError):
        wiki.search("富士山の高さは？")
    with pytest.raises(RuntimeError):
        wiki.search("エベレストの標高は？")  # 待っている間は問い合わせない
    assert len(calls) == 1
    now[0] += Wikipedia.BACKOFF_SEC + 1
    with pytest.raises(urllib.error.HTTPError):
        wiki.search("エベレストの標高は？")
    assert len(calls) == 2


def test_table_cells_stay_separated():
    from html.parser import HTMLParser
    from types import SimpleNamespace

    from neuracpu.search_server import keep_table_cells

    class TextHTMLParser(HTMLParser):  # NeuraCPU の読み取り器と同じ形
        def __init__(self):
            super().__init__()
            self.parts = []
            self.skip_depth = 0

        def handle_starttag(self, tag, attrs):
            if tag == "tr":
                self.parts.append("\n")

        def handle_data(self, data):
            self.parts.append(data)

    module = SimpleNamespace(_TextHTMLParser=TextHTMLParser)
    keep_table_cells(module)
    keep_table_cells(module)  # 2回呼んでも区切りは1つ
    parser = TextHTMLParser()
    parser.feed(
        "<table><tr><td>Control Center を開く</td><td>uv run python -m src.gui.web</td></tr>"
    )
    text = "".join(parser.parts)
    assert "Control Center を開く ｜ uv run python -m src.gui.web" in text


def test_heading_is_kept_with_its_body_and_a_trailing_heading_is_dropped():
    paragraphs = ["## 統合GUIの機能", "ツールを起動します。", "## 画面の呼び方"]
    assert join_headings(paragraphs) == ["統合GUIの機能: ツールを起動します。"]


def test_overlapping_chunks_are_not_repeated_in_the_evidence():
    first = "起動のコマンドは launcher です。\n右上で Control Center を開きます。"
    second = "右上で Control Center を開きます。\nブラウザのアドレスは 127.0.0.1:8765 です。"
    picked = select_evidence(tokens, "Control Center を開く", [first, second], 400)
    text = "\n".join(part for _, part in picked)
    assert text.count("右上で Control Center を開きます。") == 1
    assert "8765" in text


# ------------------------------------------------------------------ 検索プロファイルと /health


def write_profile(tmp_path, text):
    path = tmp_path / "profile.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_example_profile_matches_the_defaults(monkeypatch):
    from pathlib import Path

    from neuracpu.search_profile import DEFAULT_SEARCH_PROFILE, load_search_profile

    monkeypatch.delenv("NEURACPU_TABLE_CELLS", raising=False)
    example = Path(__file__).resolve().parents[1] / "docs" / "search_profile.example.toml"
    profile = load_search_profile(example)
    assert profile.cache_id == DEFAULT_SEARCH_PROFILE.cache_id


def test_profile_fills_missing_values_with_defaults(tmp_path):
    from neuracpu.search_profile import CHUNK_OVERLAP, MIN_DENSE, load_search_profile

    profile = load_search_profile(write_profile(tmp_path, "chunk_chars = 400\n"))
    assert profile.chunk_chars == 400
    assert profile.chunk_overlap == CHUNK_OVERLAP and profile.min_dense == MIN_DENSE


@pytest.mark.parametrize(
    "text",
    [
        "chunk_size = 250\n",  # 未対応の項目
        "chunk_chars = 0\n",
        "chunk_chars = 100\nchunk_overlap = 100\n",
        "chunk_chars = 2.5\n",
        "min_dense = 1.5\n",
        'min_sparse = "x"\n',
        "strong_dense = true\n",
    ],
)
def test_bad_profiles_are_refused(tmp_path, text):
    from neuracpu.search_profile import load_search_profile

    with pytest.raises(ValueError):
        load_search_profile(write_profile(tmp_path, text))


def test_different_settings_use_different_index_files(tmp_path):
    from pathlib import Path

    from neuracpu.search_profile import SearchProfile, profile_cache_path

    base = Path("data") / "index.npz"
    a = profile_cache_path(base, SearchProfile(chunk_chars=250))
    b = profile_cache_path(base, SearchProfile(chunk_chars=400))
    assert a != b and a.parent == base.parent and a.suffix == ".npz"
    assert profile_cache_path(base, SearchProfile(chunk_chars=250)) == a


def test_relevance_uses_the_profile_thresholds():
    from neuracpu.search_profile import SearchProfile

    result = {"dense_score": 0.55, "sparse_score": 12.0}
    assert is_relevant(result)
    assert not is_relevant(result, SearchProfile(min_dense=0.6, strong_dense=0.7))


def test_health_reports_api_features_and_the_profile_in_use():
    from pathlib import Path
    from types import SimpleNamespace

    from neuracpu.search_profile import SearchProfile
    from neuracpu.search_server import API_VERSION, health_payload

    profile = SearchProfile(chunk_chars=400)
    service = SimpleNamespace(
        profile=profile,
        rag=SimpleNamespace(chunks=[1, 2, 3]),
        sources=[Path("docs") / "manual.html"],
        web=SimpleNamespace(name="wikipedia"),
        index_seconds=1.234,
    )
    health = health_payload(service)
    assert health["ok"] is True and health["api"] == API_VERSION
    assert API_VERSION.split(".")[0] == "1"  # major を上げる時は使う側と合わせる
    assert "profile" in health["features"] and health["profile"] == profile.cache_id
    # 1.0 からある項目は残す
    assert health["chunks"] == 3 and health["sources"] == ["manual.html"]
    assert health["web"] == "wikipedia" and health["index_seconds"] == 1.2


def test_service_loads_the_embedder_before_it_is_ready(tmp_path, monkeypatch):
    """索引が保存済みでも、準備ができた時にはモデルを読み込んである"""
    import numpy as np

    from neuracpu.rag_engine import LocalRAGEngine
    from neuracpu.search_server import Service

    (tmp_path / "a.md").write_text("検索サーバーのポートは 18765 です。\n", encoding="utf-8")
    embedded = []
    monkeypatch.setattr(
        LocalRAGEngine,
        "get_embedding",
        lambda self, text: embedded.append(text) or np.ones(2, dtype=np.float32),
    )
    cache = tmp_path / "cache" / "index.npz"
    Service([tmp_path / "a.md"], cache, 1)
    embedded.clear()
    again = Service([tmp_path / "a.md"], cache, 1)
    assert len(again.rag.chunks) == 1 and len(embedded) == 1  # 資料は計算し直さず、読み込みの1回だけ

    embedded.clear()
    Service([], tmp_path / "empty" / "index.npz", 1)
    assert embedded == []  # 資料がなければ（Web だけなら）モデルを読み込まない


def test_service_starts_even_if_the_embedder_cannot_load(tmp_path, monkeypatch, capsys):
    import numpy as np

    from neuracpu.rag_engine import LocalRAGEngine
    from neuracpu.search_server import Service

    (tmp_path / "a.md").write_text("検索サーバーのポートは 18765 です。\n", encoding="utf-8")
    cache = tmp_path / "cache" / "index.npz"
    monkeypatch.setattr(LocalRAGEngine, "get_embedding", lambda self, text: np.ones(2, dtype=np.float32))
    Service([tmp_path / "a.md"], cache, 1)

    def broken(self, text):
        raise RuntimeError("壊れたモデル")

    monkeypatch.setattr(LocalRAGEngine, "get_embedding", broken)
    service = Service([tmp_path / "a.md"], cache, 1)
    assert len(service.rag.chunks) == 1
    assert "先に読み込めません: 壊れたモデル" in capsys.readouterr().out
    assert service.rag.search("ポート", top_k=1)  # 語の一致だけで検索できる


def test_chunk_align_keeps_existing_profile_ids_and_separates_its_index(tmp_path):
    import hashlib
    import json

    from neuracpu.search_profile import SearchProfile, load_search_profile

    # chunk_align を足す前の ID の作り方。既定のままなら ID（索引の名前と /health の profile）は変わらない
    plain = SearchProfile(table_cells=False)
    old = json.dumps(
        {"chunk_chars": 250, "chunk_overlap": 60, "min_dense": 0.5, "min_sparse": 11.0,
         "strong_dense": 0.62, "table_cells": False},
        sort_keys=True, separators=(",", ":"),
    )
    assert plain.cache_id == hashlib.sha256(old.encode("utf-8")).hexdigest()[:10]
    aligned = load_search_profile(write_profile(tmp_path, "chunk_align = true\n"))
    assert aligned.chunk_align and aligned.cache_id != SearchProfile(table_cells=aligned.table_cells).cache_id
    with pytest.raises(ValueError):
        load_search_profile(write_profile(tmp_path, 'chunk_align = "yes"\n'))


def test_aligned_chunks_start_at_a_sentence():
    from neuracpu.rag_engine import _chunk_text

    text = "".join(f"文{i}の主語は、確かめてから起動します。" for i in range(30))
    plain = _chunk_text(text, 120, 30)
    aligned = _chunk_text(text, 120, 30, align=True)
    assert any(not piece.startswith("文") for piece, _, _ in plain[1:])
    assert all(piece.startswith("文") for piece, _, _ in aligned)
    # 文の境目がなければ従来どおり重なりの位置から始め、必ず先へ進む
    assert _chunk_text("あ" * 500, 120, 30, align=True) == _chunk_text("あ" * 500, 120, 30)
