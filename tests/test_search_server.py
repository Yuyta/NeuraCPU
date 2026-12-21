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
        rag=SimpleNamespace(chunks=[1, 2, 3], embedding_id="bge-m3-abc"),
        sources=[Path("docs") / "manual.html"],
        web=SimpleNamespace(name="wikipedia"),
        index_seconds=1.234,
    )
    health = health_payload(service)
    assert health["ok"] is True and health["api"] == API_VERSION
    assert API_VERSION.split(".")[0] == "1"  # major を上げる時は使う側と合わせる
    assert {"profile", "serve", "heading", "rerank", "web_sources", "embed", "web_score"} <= set(health["features"])
    assert health["profile"] == profile.cache_id and health["embedding_id"] == "bge-m3-abc"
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
    assert service.rag.embedding_id == ""  # /embed は使えないと知らせる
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


# ------------------------------------------------------------------ 見出し（heading・heading_id）


def test_markdown_headings_skip_code_blocks(tmp_path):
    from neuracpu.document_sources import extract_document, extract_file

    path = tmp_path / "a.md"
    path.write_text(
        "前書き\n\n\n\n# 題名 #\n本文\n```sh\n# コメント\n```\n#タグ\n## 節 A\n本文A\n", encoding="utf-8"
    )
    text, headings = extract_document(path)
    assert text == extract_file(path)
    assert [h.title for h in headings] == ["題名", "節 A"]
    assert [text[h.offset :].splitlines()[0] for h in headings] == ["# 題名 #", "## 節 A"]


def test_html_headings_carry_the_id_of_the_heading_or_its_section(tmp_path):
    from neuracpu.document_sources import extract_document, extract_file

    path = tmp_path / "a.html"
    path.write_text(
        """<script>var x = "<h2>違う</h2>";</script><p>はじめ &amp; 前書き</p>
        <section id="start"><h2>はじめに</h2><p>開始の説明</p>
          <h3 id="launch"><span class="icon"></span> 起動 <code>run</code></h3><p>起動の説明</p>
          <h3>id のない見出し</h3><p>説明</p></section>
        <div class="tool" id="tool-x"><h4>道具 X</h4><p>X の説明</p></div>
        <h2><a name="old"></a>古い書き方</h2><p>終わり</p>""",
        encoding="utf-8",
    )
    text, headings = extract_document(path)
    assert text == extract_file(path)  # 見出しを読んでも本文（索引）は変わらない
    assert [(h.title, h.anchor) for h in headings] == [
        ("はじめに", "start"),
        ("起動 run", "launch"),
        ("id のない見出し", ""),
        ("道具 X", "tool-x"),
        ("古い書き方", "old"),
    ]
    assert all(text[h.offset :].startswith(h.title) for h in headings)


def test_files_without_headings_have_none(tmp_path):
    from neuracpu.document_sources import extract_document

    path = tmp_path / "a.py"
    path.write_text("# コメント\nx = 1\n", encoding="utf-8")
    assert extract_document(path)[1] == []


def test_evidence_heading_is_the_section_that_matches_the_question():
    from neuracpu.document_sources import Heading
    from neuracpu.passages import evidence_heading

    text = "前の節の終わりの長い説明がここまで続いています。\n## 停止の方法\n赤いボタンで停止します。"
    result = {
        "text": text,
        "headings": [Heading(0, "起動の方法", "start"), Heading(text.index("## "), "停止の方法", "stop")],
    }
    evidence = "前の節の終わりの長い説明がここまで続いています。\n停止の方法: 赤いボタンで停止します。"
    found = evidence_heading(tokens, "停止するには？", result, evidence)
    assert found == {"heading": "停止の方法", "heading_id": "stop"}
    nothing = {"heading": "", "heading_id": ""}
    assert evidence_heading(tokens, "停止", {"text": text, "headings": []}, evidence) == nothing


def test_local_results_have_headings(tmp_path, monkeypatch):
    import numpy as np

    from neuracpu.rag_engine import LocalRAGEngine
    from neuracpu.search_server import Service

    body = "\n".join(f"説明の文その{i}は、ほかの話です。" for i in range(40))
    (tmp_path / "a.md").write_text(
        f"# 全体\n{body}\n## ポート\n検索サーバーのポートは 18765 です。\n{body}\n", encoding="utf-8"
    )
    monkeypatch.setattr(LocalRAGEngine, "get_embedding", lambda self, text: np.ones(2, dtype=np.float32))
    service = Service([tmp_path / "a.md"], tmp_path / "cache" / "index.npz", 1)
    results = service.search_local("検索サーバーのポートは？", 700, 3)
    assert results[0]["heading"] == "ポート" and results[0]["heading_id"] == ""
    assert "18765" in results[0]["text"]
    # 1.0 からある項目は残す
    assert {"title", "source", "locator", "url", "text", "score", "sparse", "dense"} <= set(results[0])


# ------------------------------------------------------------------ POST /embed


@pytest.fixture
def embed_server(tmp_path, monkeypatch):
    """埋め込みモデルの代わりに、文の長さをベクトルにする検索サーバー"""
    import json
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer

    import numpy as np

    from neuracpu.rag_engine import LocalRAGEngine
    from neuracpu.search_server import Service, make_handler

    monkeypatch.setattr(
        LocalRAGEngine, "get_embedding", lambda self, text: np.asarray([len(text), 0.5], dtype=np.float32)
    )
    monkeypatch.setattr(LocalRAGEngine, "_get_embedding_identity", lambda self: "bge-m3:C:/secret/model.gguf:1:2")
    service = Service([], tmp_path / "index.npz", 1)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(service))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def call(path, payload=None):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(f"http://127.0.0.1:{server.server_port}{path}", data=data)
        with urllib.request.urlopen(request, timeout=10) as response:
            return json.loads(response.read())

    call.service = service
    yield call
    server.shutdown()
    server.server_close()


def test_embed_returns_vectors_in_order_with_the_model_id(embed_server):
    answer = embed_server("/embed", {"texts": ["犬", "ねこ"]})
    assert answer["ok"] is True
    assert answer["vectors"] == [[1.0, 0.5], [2.0, 0.5]] and answer["dimensions"] == 2
    health = embed_server("/health")
    assert "embed" in health["features"]
    assert health["embedding_id"] == answer["embedding_id"] != ""
    assert "secret" not in answer["embedding_id"]  # ファイルの場所は返さない


@pytest.mark.parametrize(
    "payload, reason",
    [
        ({}, "texts"),
        ({"texts": []}, "texts"),
        ({"texts": "文"}, "texts"),
        ({"texts": ["文", " "]}, "texts[1]"),
        ({"texts": [1]}, "texts[0]"),
        ({"texts": ["文"] * 65}, "64 件まで"),
        ({"texts": ["あ" * 1001]}, "1000 字まで"),
        (["文"], "texts"),
    ],
)
def test_embed_refuses_bad_requests_with_a_reason(embed_server, payload, reason):
    answer = embed_server("/embed", payload)
    assert answer["ok"] is False and reason in answer["error"]


def test_the_largest_embed_request_fits_the_body_limit(embed_server):
    # 既定の json.dumps は日本語1文字を6バイト（\\uXXXX）にする
    assert embed_server("/embed", {"texts": ["あ" * 1000] * 64})["ok"] is True


def test_embed_is_not_offered_without_a_model(embed_server, monkeypatch):
    from neuracpu.rag_engine import LocalRAGEngine

    monkeypatch.setattr(LocalRAGEngine, "_get_embedding_identity", lambda self: "bge-m3:unavailable")
    health = embed_server("/health")
    assert "embed" not in health["features"] and health["embedding_id"] == ""
    answer = embed_server("/embed", {"texts": ["文"]})  # モデルを取得しに行かずに断る
    assert answer["ok"] is False and "埋め込みモデルが使えません" in answer["error"]


def test_embedding_id_changes_with_the_model(monkeypatch, tmp_path):
    from neuracpu.rag_engine import LocalRAGEngine

    identity = ["bge-m3:a:1:1"]
    monkeypatch.setattr(LocalRAGEngine, "_get_embedding_identity", lambda self: identity[0])
    first = LocalRAGEngine(cache_file=tmp_path / "a.npz").embedding_id
    assert first == LocalRAGEngine(cache_file=tmp_path / "b.npz").embedding_id
    assert first.startswith("bge-m3-")
    identity[0] = "bge-m3:a:1:2"
    assert first != LocalRAGEngine(cache_file=tmp_path / "a.npz").embedding_id
    assert LocalRAGEngine(cache_file=tmp_path / "a.npz", enable_dense=False).embedding_id == ""


# ------------------------------------------------------------------ Web の結果の関係の有無（min_dense）


@pytest.fixture
def web_server(embed_server, monkeypatch):
    """「車」を含む文どうしだけが近い埋め込みと、決まった2記事を返す Web 検索"""
    from types import SimpleNamespace

    import numpy as np

    from neuracpu.rag_engine import LocalRAGEngine

    monkeypatch.setattr(
        LocalRAGEngine,
        "get_embedding",
        lambda self, text: np.asarray([1.0, 0.0] if "車" in text else [0.6, 0.8], dtype=np.float32),
    )
    article = {"source": "Wikipedia", "locator": "", "url": "u"}
    embed_server.service.web = SimpleNamespace(
        name="wikipedia",
        search=lambda query: [
            {**article, "title": "カーズ (映画)", "text": "2006年のアニメ映画。"},
            {**article, "title": "自動車", "text": "原動機で走る乗り物。"},
        ],
    )
    return embed_server


def test_web_results_are_unchanged_without_min_dense(web_server):
    answer = web_server("/search", {"kind": "web", "query": "車の選び方"})
    assert [r["title"] for r in answer["results"]] == ["カーズ (映画)", "自動車"]
    assert all(set(r) == {"title", "source", "locator", "url", "text"} for r in answer["results"])


def test_min_dense_drops_far_web_results_and_adds_scores(web_server):
    assert "web_score" in web_server("/health")["features"]
    asked = {"kind": "web", "query": "車の選び方"}
    scored = web_server("/search", {**asked, "min_dense": 0})
    assert [(r["title"], r["dense"]) for r in scored["results"]] == [("カーズ (映画)", 0.6), ("自動車", 1.0)]
    near = web_server("/search", {**asked, "min_dense": 0.7})
    assert [r["title"] for r in near["results"]] == ["自動車"]
    none = web_server("/search", {"kind": "web", "query": "こんにちは", "min_dense": 1.5})
    assert none["ok"] is True and none["results"] == []


def test_min_dense_needs_the_embedding_model(web_server, monkeypatch):
    from neuracpu.rag_engine import LocalRAGEngine

    monkeypatch.setattr(LocalRAGEngine, "_get_embedding_identity", lambda self: "bge-m3:unavailable")
    assert "web_score" not in web_server("/health")["features"]
    answer = web_server("/search", {"kind": "web", "query": "車", "min_dense": 0.5})
    assert answer["ok"] is False and "埋め込みモデルが使えません" in answer["error"]
    assert web_server("/search", {"kind": "web", "query": "車"})["ok"] is True


# ------------------------------------------------------------------ Web の検索先を選ぶ（web_sources）


@pytest.fixture
def sources_server(web_server):
    """2つの記事の検索先と、天気の検索先（「天気」を含む質問だけに答える）"""
    from types import SimpleNamespace

    def article(title, text):
        return {"source": "s", "locator": "", "url": "u", "title": title, "text": text}

    web_server.service.web_sources.sources = {
        "wikipedia": SimpleNamespace(search=lambda q: [article("カーズ (映画)", "2006年のアニメ映画。")]),
        "hatena": SimpleNamespace(
            search=lambda q: [article("猫", "猫の話。"), article("車の選び方", "概要")],
            read=lambda r: {**r, "text": r["text"] + "と本文"},
        ),
        "weather": SimpleNamespace(search=lambda q: [article("予報", "晴れ")] if "天気" in q else None),
    }
    return web_server


def test_web_sources_pick_the_nearest_articles_from_all_sources(sources_server):
    health = sources_server("/health")
    assert "web_sources" in health["features"] and "hatena" in health["web_sources"]
    asked = {"kind": "web", "query": "車を買いたい", "web_sources": ["weather", "wikipedia", "hatena"]}
    answer = sources_server("/search", asked)
    assert [(r["title"], r["provider"]) for r in answer["results"]] == [
        ("車の選び方", "hatena"), ("カーズ (映画)", "wikipedia"),
    ]
    assert answer["results"][0]["text"] == "概要と本文"  # 選ばれた記事だけ本文を読む
    assert answer["provider"] == "hatena+wikipedia" and answer["skipped"] == {}
    near = sources_server("/search", {**asked, "min_dense": 0.7})
    assert [r["title"] for r in near["results"]] == ["車の選び方"]
    exact = sources_server("/search", {**asked, "query": "東京の天気は？", "min_dense": 0.7})
    assert exact["provider"] == "weather" and exact["results"][0]["text"] == "晴れ"


def test_web_sources_refuse_unknown_names_and_keep_the_default(sources_server):
    answer = sources_server("/search", {"kind": "web", "query": "車", "web_sources": ["google"]})
    assert answer["ok"] is False and "google" in answer["error"] and "hatena" in answer["error"]
    default = sources_server("/search", {"kind": "web", "query": "車"})
    assert default["provider"] == "wikipedia" and "skipped" not in default


def test_combine_joins_local_and_web(sources_server, monkeypatch):
    from neuracpu import search_server

    asked = []

    def fake_collect(query, rag, **options):
        asked.append((query, options["web_names"], options["max_chars"]))
        result = {"kind": "手元の資料", "title": "a.md", "date": "2026-04-01", "provider": "local", "text": "本文"}
        return {"sources": [result, {**result, "kind": "Web", "provider": "hatena"}], "conflicts": [{"use": 2}], "skipped": {}}

    monkeypatch.setattr(search_server, "collect", fake_collect)
    assert "combine" in sources_server("/health")["features"]
    answer = sources_server("/search", {"kind": "combine", "query": "車", "web_sources": ["wikipedia", "hatena"]})
    assert answer["ok"] and answer["provider"] == "local+hatena" and answer["conflicts"] == [{"use": 2}]
    sources_server("/search", {"kind": "combine", "query": "車", "web_sources": []})  # 手元の資料だけ
    sources_server("/search", {"kind": "combine", "query": "車"})  # 省くと、いつもの Web の検索先
    assert [names for _, names, _ in asked] == [["wikipedia", "hatena"], [], ["wikipedia"]]
    refused = sources_server("/search", {"kind": "combine", "query": "車", "web_sources": ["google"]})
    assert refused["ok"] is False and "google" in refused["error"]


def test_a_waiting_search_goes_before_the_next_embedding():
    import threading
    import time

    from neuracpu.search_server import FairLock

    lock, order = FairLock(), []

    def embed():
        for index in range(4):
            with lock:
                order.append(f"embed{index}")
                time.sleep(0.05)

    worker = threading.Thread(target=embed)
    worker.start()
    time.sleep(0.02)  # 1文目の途中で検索が来る
    with lock:
        order.append("search")
    worker.join()
    assert order == ["embed0", "search", "embed1", "embed2", "embed3"]


# ------------------------------------------------------------------ 「答えなし」の reranker での判定（min_rerank）


@pytest.fixture
def rerank_service(tmp_path, monkeypatch):
    """点数を決められる reranker を使う検索サーバー。類似度では必ず「答えあり」になる"""
    import numpy as np

    from neuracpu import cpu_reranker
    from neuracpu.rag_engine import LocalRAGEngine
    from neuracpu.search_profile import SearchProfile
    from neuracpu.search_server import Service

    class Reranker:
        value = 0.0
        best = ""  # この言葉を含む箇所を一番にする
        calls = 0
        loaded = []

        def __init__(self, *_, model_key=None, **__):
            type(self).loaded.append(model_key)

        def score(self, query, documents, batch_size=8):
            type(self).calls += 1
            if self.value is None:
                raise RuntimeError("採点の失敗")
            if self.best:
                return [self.value if self.best in text else self.value - 9 for text in documents]
            return [self.value - index for index in range(len(documents))]

    monkeypatch.setattr(cpu_reranker, "CPUCrossEncoder", Reranker)
    monkeypatch.setattr(LocalRAGEngine, "get_embedding", lambda self, text: np.asarray([1.0, 0.0], dtype=np.float32))
    (tmp_path / "a.md").write_text("# 設定\n検索サーバーのポートは 18765 です。\n", encoding="utf-8")

    def make(**profile):
        return Service([tmp_path / "a.md"], tmp_path / "cache" / "i.npz", 1, SearchProfile(**profile))

    make.reranker = Reranker
    return make


def test_min_rerank_decides_whether_there_is_an_answer(rerank_service):
    service = rerank_service(min_rerank=-3.0)
    rerank_service.reranker.value = -2.9
    results = service.search_local("ポートは？", 700, 3)
    assert results[0]["rerank"] == -2.9
    rerank_service.reranker.value = -3.1
    assert service.search_local("ポートは？", 700, 3) == []


def test_reranker_is_not_loaded_by_default(rerank_service):
    rerank_service.reranker.value = -99.0
    service = rerank_service()
    assert service.reranker is None
    assert "rerank" not in service.search_local("ポートは？", 700, 3)[0]


def test_search_goes_on_without_the_reranker(rerank_service, capsys):
    service = rerank_service(min_rerank=-3.0)
    rerank_service.reranker.value = None  # 途中で採点できなくなる
    assert "rerank" not in service.search_local("ポートは？", 700, 3)[0]
    assert rerank_service(min_rerank=-3.0).reranker is None  # 起動の時に読み込めない
    assert "類似度で判定します" in capsys.readouterr().out


def test_min_rerank_keeps_existing_profile_ids(tmp_path):
    from neuracpu.search_profile import SearchProfile, load_search_profile

    base = SearchProfile(table_cells=False)
    assert base.cache_id == SearchProfile(table_cells=False, min_rerank=None).cache_id
    loaded = load_search_profile(write_profile(tmp_path, "min_rerank = -3\n"))
    assert loaded.min_rerank == -3.0 and loaded.cache_id != base.cache_id
    for bad in ('"x"', "true", "nan", "inf"):
        with pytest.raises(ValueError, match="min_rerank"):
            load_search_profile(write_profile(tmp_path, f"min_rerank = {bad}\n"))


def test_missing_reranker_packages_name_the_command(tmp_path, monkeypatch, capsys):
    from neuracpu import search_server as server

    monkeypatch.setattr(
        server, "missing_dependencies", lambda modules: ["onnxruntime"] if modules == server.RERANK_MODULES else []
    )
    profile = write_profile(tmp_path, "min_rerank = -3.0\n")
    with pytest.raises(SystemExit) as stopped:
        server.main(["--profile", str(profile), "--data-dir", str(tmp_path)])
    assert stopped.value.code == 3
    err = capsys.readouterr().err
    assert server.MISSING_DEPENDENCY in err and "uv sync --extra rerank" in err


def test_profile_chooses_the_reranker(rerank_service):
    rerank_service(min_rerank=-3.0)
    rerank_service(min_rerank=-2.0, reranker="japanese-xsmall")
    assert rerank_service.reranker.loaded == ["BAAI/bge-reranker-v2-m3-int8", "japanese-xsmall"]


def test_rerank_order_moves_the_best_passage_first(rerank_service, tmp_path):
    for name in "bc":  # 元の順位も少し混ぜるので、紛らわしい資料が多いと1位にはならない
        (tmp_path / f"{name}.md").write_text(f"# ポートの話 {name}\nポートは ポートは {name} の説明です。\n", encoding="utf-8")
    sources = [tmp_path / f"{name}.md" for name in "abc"]

    def search(**profile):
        service = rerank_service(min_rerank=-3.0, **profile)
        service.sources = sources
        service.rag.index_roots(sources)
        rerank_service.reranker.calls = 0
        return service, service.search_local("ポートは？", 700, 1)

    rerank_service.reranker.best = "18765"
    _, plain = search()
    assert plain == []  # 1位の箇所だけを採点し、答えの箇所には届かない
    service, ordered = search(rerank_order=True)
    assert "18765" in ordered[0]["text"] and ordered[0]["rerank"] == 0.0
    assert rerank_service.reranker.calls == 1  # 並べ替えの点数を、判定にも使う
    rerank_service.reranker.value = None  # 採点に失敗しても、元の順位と類似度で続ける
    assert service.search_local("ポートは？", 700, 1)
    assert service.reranker is not None


def test_reranker_settings_are_checked(tmp_path):
    from neuracpu.cpu_reranker import CPUCrossEncoder
    from neuracpu.search_profile import RERANKER_KEYS, SearchProfile, load_search_profile

    assert RERANKER_KEYS == (*CPUCrossEncoder.MODELS, *CPUCrossEncoder.PINNED)
    before = load_search_profile(write_profile(tmp_path, "min_rerank = -2.0\n"))
    default = load_search_profile(write_profile(tmp_path, f'min_rerank = -2.0\nreranker = "{RERANKER_KEYS[0]}"\n'))
    assert default.cache_id == before.cache_id  # 既定と同じなら、今までの索引を使える
    small = load_search_profile(
        write_profile(tmp_path, 'min_rerank = -2.0\nreranker = "japanese-xsmall"\nrerank_order = true\n'))
    assert (small.reranker, small.rerank_order) == ("japanese-xsmall", True)
    assert len({before.cache_id, small.cache_id, SearchProfile(min_rerank=-2.0, rerank_order=True).cache_id}) == 3
    for bad in ('min_rerank = -2.0\nreranker = "x"\n', "min_rerank = -2.0\nrerank_order = 1\n",
                'reranker = "japanese-xsmall"\n', "rerank_order = true\n"):
        with pytest.raises(ValueError, match="rerank"):
            load_search_profile(write_profile(tmp_path, bad))


def test_a_wrong_reranker_file_is_removed(tmp_path, monkeypatch):
    from neuracpu import cpu_reranker

    spec = {"repo_id": "x/y", "revision": "r", "files": {
        role: {"filename": f"{role}.bin", "size": 2, "sha256": None} for role in ("model", "tokenizer")}}
    contents = {"model.bin": b"ok", "tokenizer.bin": b"bad"}
    monkeypatch.setattr(cpu_reranker, "hf_hub_download",
                        lambda repo, name, revision, local_dir: (local_dir / name).write_bytes(contents[name]))
    with pytest.raises(RuntimeError, match="tokenizer.bin"):
        cpu_reranker.CPUCrossEncoder._fetch_pinned(spec, tmp_path)
    assert (tmp_path / "model.bin").exists() and not (tmp_path / "tokenizer.bin").exists()
