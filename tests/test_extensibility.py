"""拡張の入口（モデル一覧、バックエンド、タスク、コマンド）が約束どおりに働くことを固定する。"""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from neuracpu import model_manager
from neuracpu.llm import (BackendConfig, available_backends, load_chat_model, register_backend,
                          resolve_backend)
from neuracpu.llm.base import _BACKENDS
from neuracpu.llm.http_stream import require_loopback
from neuracpu.llm.openai_compatible import OpenAICompatibleClient
from neuracpu.session import AssistantSession, SessionSettings
from neuracpu.tasks import Task, parse_request, register_task, run_request, select_task, unregister_task


# --- モデル一覧 ---------------------------------------------------------------

@pytest.fixture
def catalog(monkeypatch):
    monkeypatch.setattr(model_manager, "MODEL_CATALOG", dict(model_manager.MODEL_CATALOG))
    return model_manager.MODEL_CATALOG


def test_builtin_models_are_unchanged():
    assert model_manager.BUILTIN_DEFAULT_MODEL == "qwen-3b"
    assert set(model_manager.BUILTIN_MODELS) == {"qwen-3b", "r1-7b", "qwen3-4b", "bge-m3"}


def test_user_catalog_adds_models_without_code_changes(tmp_path, catalog, capsys):
    gguf = tmp_path / "new-model.gguf"
    gguf.write_bytes(b"x")
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps({
        "my-model": {"path": str(gguf), "description": "手元の新モデル", "load_options": {"n_batch": 512}},
        "ollama-qwen": {"backend": "openai-compatible", "server_model": "qwen3:4b", "description": "Ollama"},
        "broken": {"description": "repo_id も path も無い"},
    }), encoding="utf-8")
    assert model_manager.load_user_catalog(path) == 2
    assert "broken" in capsys.readouterr().out
    assert model_manager.get_model_path("my-model") == gguf
    assert resolve_backend("my-model") == "llama.cpp"
    assert resolve_backend("ollama-qwen") == "openai-compatible"
    assert resolve_backend("ollama-qwen", "bitnet") == "bitnet"  # 明示の指定が優先
    assert resolve_backend("qwen-3b") == "llama.cpp"
    model_manager.list_available_models()
    out = capsys.readouterr().out
    assert "[my-model]" in out and "openai-compatible (qwen3:4b)" in out


def test_missing_local_path_is_not_downloaded(tmp_path, catalog):
    model_manager.register_model("gone", path=str(tmp_path / "gone.gguf"))
    with pytest.raises(FileNotFoundError):
        model_manager.get_model_path("gone")


def test_builtin_models_record_version_checksum_and_license():
    for key, spec in model_manager.BUILTIN_MODELS.items():
        assert len(spec["revision"]) == 40, key  # Hugging Face のコミット
        assert len(spec["sha256"]) == 64 and spec["size"] > 0, key
        assert spec["license"] and spec["license_url"].startswith("https://huggingface.co/"), key
        assert spec["base_model"] and spec["base_license"], key
    # 既定のモデルは研究・評価向けのライセンス（商用は許諾が要る）
    assert model_manager.BUILTIN_MODELS["qwen-3b"]["license"] == "qwen-research"


def _fake_download(content):
    calls = []

    def download(repo_id, filename, revision, local_dir):
        calls.append({"repo_id": repo_id, "filename": filename, "revision": revision})
        (local_dir / filename).write_bytes(content)

    return download, calls


def test_download_pins_the_revision_and_checks_the_file(tmp_path, catalog, monkeypatch):
    import hashlib

    content = b"gguf"
    download, calls = _fake_download(content)
    monkeypatch.setattr(model_manager, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(model_manager, "hf_hub_download", download)
    model_manager.register_model(
        "pinned", repo_id="org/repo", filename="m.gguf", revision="a" * 40,
        sha256=hashlib.sha256(content).hexdigest(), size=len(content),
    )
    assert model_manager.get_model_path("pinned") == tmp_path / "m.gguf"
    assert calls == [{"repo_id": "org/repo", "filename": "m.gguf", "revision": "a" * 40}]
    # 手元にあれば取得しない
    model_manager.get_model_path("pinned")
    assert len(calls) == 1


def test_download_that_does_not_match_is_removed(tmp_path, catalog, monkeypatch):
    download, _ = _fake_download(b"other")
    monkeypatch.setattr(model_manager, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(model_manager, "hf_hub_download", download)
    model_manager.register_model("bad", repo_id="org/repo", filename="m.gguf", sha256="0" * 64)
    with pytest.raises(RuntimeError, match="SHA-256"):
        model_manager.get_model_path("bad")
    assert not (tmp_path / "m.gguf").exists()


def test_user_models_without_checksums_are_not_checked(tmp_path):
    path = tmp_path / "m.gguf"
    path.write_bytes(b"x")
    assert model_manager.check_model_file({}, path) is None
    assert "大きさ" in model_manager.check_model_file({"size": 2}, path)


# --- バックエンド -------------------------------------------------------------

def test_builtin_backends_are_registered():
    assert available_backends()[:3] == ["llama.cpp", "bitnet", "openai-compatible"]


def test_custom_backend_can_be_registered():
    seen = {}

    @register_backend("fake-test")
    def load(config):
        seen["config"] = config
        return "model-object"

    try:
        config = BackendConfig(model="m", threads=2, context=2048)
        assert load_chat_model("fake-test", config) == "model-object"
        assert seen["config"].threads == 2
    finally:
        _BACKENDS.pop("fake-test")


def test_llama_cpp_backend_keeps_cpu_only(monkeypatch, tmp_path, catalog):
    from neuracpu.llm import llama_cpp_backend

    captured = {}
    monkeypatch.setattr(llama_cpp_backend, "Llama", lambda **kwargs: captured.update(kwargs) or "llm")
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"x")
    model_manager.register_model("m", path=str(gguf), load_options={"n_batch": 512, "n_gpu_layers": 99})
    config = BackendConfig(model="m", threads=3, context=4096, speculative=False,
                           spec=model_manager.get_model_spec("m"))
    assert llama_cpp_backend.load_llama_cpp(config) == "llm"
    assert captured["n_batch"] == 512 and captured["n_ubatch"] == 128
    assert captured["n_gpu_layers"] == 0  # 一覧から上書きしても GPU は使わない
    assert captured["n_threads_batch"] is None  # 指定がなければ llama-cpp-python の既定のまま
    config.batch_threads = 6
    llama_cpp_backend.load_llama_cpp(config)
    assert (captured["n_threads"], captured["n_threads_batch"]) == (3, 6)


def test_prompt_lookup_is_opt_in(monkeypatch, tmp_path):
    from neuracpu import cli
    from neuracpu.llm import llama_cpp_backend

    assert cli.settings_from_args(cli.parse_args([])).speculative is False
    assert cli.settings_from_args(cli.parse_args(["--no-speculative"])).speculative is False  # 前からの書き方
    chosen = cli.settings_from_args(cli.parse_args(["--speculative"]))
    assert chosen.speculative is True and "speculative" not in chosen.backend_options

    captured = {}
    monkeypatch.setattr(llama_cpp_backend, "Llama", lambda **kwargs: captured.update(kwargs) or "llm")
    monkeypatch.setattr(llama_cpp_backend, "get_model_path", lambda key: tmp_path / "m.gguf")
    llama_cpp_backend.load_llama_cpp(BackendConfig(model="m", threads=2, context=2048))
    assert "draft_model" not in captured and "logits_all" not in captured
    llama_cpp_backend.load_llama_cpp(BackendConfig(model="m", threads=2, context=2048, speculative=True))
    assert captured["draft_model"] is not None and captured["logits_all"] is True


def test_embedder_batch_threads_are_opt_in(monkeypatch, tmp_path):
    from neuracpu import rag_engine

    captured = {}
    monkeypatch.setattr(rag_engine, "Llama", lambda **kwargs: captured.update(kwargs) or object())
    monkeypatch.setattr(rag_engine, "get_model_path", lambda key: tmp_path / "m.gguf")
    plain = rag_engine.LocalRAGEngine(cache_file=tmp_path / "a.npz")
    plain._init_embedder()
    assert captured["n_threads_batch"] is None
    limited = rag_engine.LocalRAGEngine(cache_file=tmp_path / "a.npz", embedding_batch_threads=8)
    limited._init_embedder()
    assert captured["n_threads_batch"] == 8
    assert limited.embedding_id == plain.embedding_id  # 埋め込みは同じなので、索引は作り直さない


def test_lean_embedder_is_opt_in(monkeypatch, tmp_path):
    single_embedder = pytest.importorskip("neuracpu.single_embedder")
    from neuracpu import rag_engine

    monkeypatch.setattr(rag_engine, "Llama", lambda **kwargs: ("ふつう", kwargs))
    monkeypatch.setattr(single_embedder, "SingleEmbedder", lambda **kwargs: ("1文ずつ", kwargs))
    monkeypatch.setattr(rag_engine, "get_model_path", lambda key: tmp_path / "m.gguf")
    plain = rag_engine.LocalRAGEngine(cache_file=tmp_path / "a.npz")
    lean = rag_engine.LocalRAGEngine(cache_file=tmp_path / "a.npz", lean_embedder=True)
    (usual, options), (single, lean_options) = plain._init_embedder(), lean._init_embedder()
    assert (usual, single) == ("ふつう", "1文ずつ") and options == {"embedding": True, **lean_options}
    assert lean.embedding_id == plain.embedding_id  # 値は同じなので、索引は作り直さない


@pytest.mark.parametrize("url", ["http://127.0.0.1:8080/v1", "http://localhost:11434/v1", "http://[::1]:8080/v1"])
def test_loopback_servers_are_allowed(url):
    assert require_loopback(url + "/") == url


@pytest.mark.parametrize("url", ["http://192.168.1.5:8080/v1", "https://api.example.com/v1", "file:///etc"])
def test_remote_servers_are_refused(url):
    with pytest.raises(ValueError):
        require_loopback(url)


def test_openai_compatible_client_streams_from_a_local_server():
    received = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received["path"] = self.path
            received["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for piece in ("こん", "にちは"):
                event = {"choices": [{"delta": {"content": piece}}]}
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = OpenAICompatibleClient(f"http://127.0.0.1:{server.server_port}/v1", "qwen3:4b")
        chunks = list(client.create_chat_completion(messages=[{"role": "user", "content": "hi"}],
                                                    max_tokens=8, temperature=0.5, stream=False))
    finally:
        server.shutdown()
    assert "".join(c["choices"][0]["delta"]["content"] for c in chunks) == "こんにちは"
    assert received["path"] == "/v1/chat/completions"
    assert received["body"]["model"] == "qwen3:4b" and received["body"]["stream"] is True
    with pytest.raises(NotImplementedError):
        client.tokenize(b"x")


# --- タスクとセッション --------------------------------------------------------

class FakeLLM:
    def __init__(self, reply="答え"):
        self.reply = reply
        self.calls = []

    def create_chat_completion(self, **kwargs):
        self.calls.append(kwargs)
        yield {"choices": [{"delta": {"content": self.reply}}]}

    def tokenize(self, data, add_bos=False):
        return [0] * len(data)

    def close(self):
        pass


class FakeRAG:
    embedding_model = None

    def __init__(self):
        self.chunks = []

    def refresh_if_changed(self, roots, interval_seconds=30):
        pass

    def search(self, question, top_k, candidate_k):
        return []


class FakeRegistry:
    sources = []

    def roots(self):
        return []


@pytest.fixture
def session():
    settings = SessionSettings(model="qwen-3b", threads=1, context=4096)
    return AssistantSession(settings, FakeLLM(), FakeRAG(), FakeRegistry(), roots=[], emit=lambda *a, **k: None)


def test_parse_request_strips_task_prefixes():
    assert parse_request("/web 最新の価格").command == "/web"
    assert parse_request("/web 最新の価格").question == "最新の価格"
    assert parse_request("/local").command is None  # 本文の無い接頭辞は質問として扱う（従来どおり）
    assert parse_request("ふつうの質問").question == "ふつうの質問"


def test_default_task_answers_and_records_history(session):
    assert run_request("/think 2+3は？", session) == "答え"
    call = session.llm.calls[0]
    assert call["temperature"] == 0.25 and call["max_tokens"] == 768 and call["stream"] is True
    assert "ユーザーの質問: 2+3は？" in call["messages"][-1]["content"]
    assert session.history[-1] == {"role": "assistant", "content": "答え"}
    assert session.last_response == "答え"


def test_custom_task_is_selected_by_prefix_and_by_match(session):
    class SummaryTask(Task):
        name = "summary-test"
        commands = ("/summary",)
        priority = 10

        def matches(self, request, session):
            return request.question.startswith("要約:")

        def run(self, request, session):
            return session.generate(session.chat_messages("要約してください", request.question), temperature=0.1)

    register_task(SummaryTask)
    try:
        assert select_task(parse_request("/summary 長い文"), session).name == "summary-test"
        assert select_task(parse_request("要約: 長い文"), session).name == "summary-test"
        assert select_task(parse_request("ふつうの質問"), session).name == "grounded_qa"
        assert run_request("/summary 長い文", session) == "答え"
        assert session.llm.calls[-1]["temperature"] == 0.1
        assert session.history == []  # 履歴に残すかはタスクが決める
    finally:
        unregister_task("summary-test")


def test_model_generation_overrides_apply(session, catalog):
    model_manager.register_model("tuned", path="x.gguf", generation={"temperature": 0.7, "top_p": 0.8})
    session.model_name, session.llm = "tuned", FakeLLM()
    session.generate([{"role": "user", "content": "hi"}], temperature=0.55)
    assert session.llm.calls[-1]["temperature"] == 0.7 and session.llm.calls[-1]["top_p"] == 0.8


def test_generation_failure_keeps_history(session):
    class Broken(FakeLLM):
        def create_chat_completion(self, **kwargs):
            raise RuntimeError("boom")
            yield

    session.llm = Broken()
    assert run_request("質問", session) is None
    assert session.history == [] and session.last_response == ""


def test_models_leave_memory_while_idle(session, monkeypatch):
    from neuracpu import cli, session as session_module

    closed = []

    class Closable(FakeLLM):
        def close(self):
            closed.append(self)

    monkeypatch.setattr(session_module, "load_model", lambda settings, model=None: Closable("読み込み直した答え"))
    session.llm, session.rag.embedding_model, session._reranker = Closable(), Closable(), Closable()
    with cli.resting(session, 0):
        time.sleep(0.05)
    with cli.resting(session, 60):  # すぐに入力があれば、下ろさない
        pass
    assert closed == []
    with cli.resting(session, 0.0001):
        time.sleep(0.3)
    assert len(closed) == 3 and session.rag.embedding_model is None and session._reranker is None
    assert session.generate([{"role": "user", "content": "hi"}], temperature=0) == "読み込み直した答え"


def test_a_model_that_cannot_be_loaded_again_is_reported(session, monkeypatch):
    from neuracpu import session as session_module

    def gone(settings, model=None):
        raise FileNotFoundError("no file")

    said = []
    monkeypatch.setattr(session_module, "load_model", gone)
    session.emit = lambda *parts, **_: said.append(" ".join(map(str, parts)))
    session.rest()
    assert session.generate([{"role": "user", "content": "hi"}], temperature=0) is None
    assert "no file" in said[-1]


def test_reloading_uses_the_tuned_threads(monkeypatch):
    from neuracpu import machine, session as session_module

    configs, measured = [], []
    monkeypatch.setattr(session_module, "load_chat_model", lambda backend, config: configs.append(config) or FakeLLM())
    monkeypatch.setattr(machine, "tune", lambda llm, key, **_: measured.append(key) or machine.Tuning(3, 7))
    settings = SessionSettings(model="qwen-3b", threads=None, context=512, auto_tune=True, retune=True)
    session_module.load_model(settings)
    session_module.load_model(settings)
    assert measured == ["qwen-3b"] and (configs[1].threads, configs[1].batch_threads) == (3, 7)


def test_switch_model_restores_previous_on_failure(session, monkeypatch):
    from neuracpu import session as session_module

    loaded = []

    def fake_load(settings, model=None):
        if model == "bad":
            raise FileNotFoundError("no file")
        loaded.append(model)
        return FakeLLM("復帰")

    monkeypatch.setattr(session_module, "load_model", fake_load)
    assert session.switch_model("bad") is False
    assert loaded == [None] and session.model_name == "qwen-3b"
    assert session.switch_model("qwen3-4b") is True
    assert session.model_name == "qwen3-4b"


def test_commands_dispatch_and_help(session, capsys):
    from neuracpu.commands import QUIT, dispatch

    assert dispatch(session, "/QUIT") == QUIT
    assert dispatch(session, "/help") == "handled"
    out = capsys.readouterr().out
    assert "/apply" in out and "grounded_qa" in out
    assert dispatch(session, "ふつうの質問") is None


def test_query_prefix_is_added_to_the_question_only(tmp_path, catalog, monkeypatch):
    import numpy as np

    from neuracpu.rag_engine import LocalRAGEngine

    model_manager.register_model("prefixed-embed", path=str(tmp_path / "e.gguf"), is_embedding=True,
                                 query_prefix="Query:")
    rag = LocalRAGEngine(embedding_model_key="prefixed-embed", cache_file=tmp_path / "i.npz")
    assert rag.query_prefix() == "Query:"
    assert LocalRAGEngine(cache_file=tmp_path / "j.npz").query_prefix() == ""  # bge-m3 には付けない

    seen = []
    monkeypatch.setattr(rag, "get_embedding", lambda text: seen.append(text) or np.ones(2, dtype=np.float32))
    rag.chunks = [{"text": "ポートは 18765", "source": "a.md", "source_root": ".", "path": "a.md",
                   "start_line": 1, "end_line": 1}]
    rag.embeddings = np.ones((1, 2), dtype=np.float32)
    rag._build_lexical_index()
    rag.search("ポート", top_k=1)
    assert seen == ["Query:ポート"]


def test_document_prefix_goes_to_chunks_and_changes_the_identity(tmp_path, catalog, monkeypatch):
    import numpy as np

    from neuracpu.rag_engine import LocalRAGEngine

    (tmp_path / "e.gguf").write_bytes(b"x")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text("ポートは 18765 です。", encoding="utf-8")
    model_manager.register_model("plain-embed", path=str(tmp_path / "e.gguf"), is_embedding=True)
    model_manager.register_model("doc-embed", path=str(tmp_path / "e.gguf"), is_embedding=True,
                                 query_prefix="Q: ", document_prefix="D: ")
    plain = LocalRAGEngine(embedding_model_key="plain-embed", cache_file=tmp_path / "p.npz")
    rag = LocalRAGEngine(embedding_model_key="doc-embed", cache_file=tmp_path / "i.npz")
    assert plain.document_prefix() == "" and rag.document_prefix() == "D: "
    # 資料の前置きの無いモデルは、今までと同じ同一性（索引を作り直さない）
    assert ":document_prefix" not in plain._get_embedding_identity()
    assert plain._get_embedding_identity().replace("plain-embed", "doc-embed") != rag._get_embedding_identity()

    seen = []
    monkeypatch.setattr(rag, "get_embedding", lambda text: seen.append(text) or np.ones(2, dtype=np.float32))
    rag.index_roots([tmp_path / "docs"], force_rebuild=True)
    assert seen and all(text.startswith("D: ") for text in seen)


def test_tokenizer_file_replaces_the_gguf_tokenizer(tmp_path, catalog, monkeypatch):
    tokenizers = pytest.importorskip("tokenizers")
    from neuracpu import rag_engine

    vocab = {"[UNK]": 0, "<s>": 1, "</s>": 2, "電気": 3, "を": 4, "消して": 5}
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tok.post_processor = tokenizers.processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 1), ("</s>", 2)])
    tok.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "e.gguf").write_bytes(b"x")
    model_manager.register_model("tok-embed", path=str(tmp_path / "e.gguf"), is_embedding=True,
                                 tokenizer={"path": str(tmp_path / "tokenizer.json")})
    assert model_manager.get_tokenizer_path("tok-embed") == tmp_path / "tokenizer.json"
    assert model_manager.get_tokenizer_path("bge-m3") is None

    class FakeLlama:
        def __init__(self, **kwargs):
            pass

        def tokenize(self, text, add_bos=True, special=False):
            return [99]

    monkeypatch.setattr(rag_engine, "Llama", FakeLlama)
    rag = rag_engine.LocalRAGEngine(embedding_model_key="tok-embed", cache_file=tmp_path / "i.npz")
    assert ":tokenizer=" in rag._get_embedding_identity()
    model = rag._init_embedder()
    assert model.tokenize("電気 を 消して".encode("utf-8")) == [1, 3, 4, 5, 2]
