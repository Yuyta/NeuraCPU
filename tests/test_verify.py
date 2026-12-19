"""POST /verify と、含意の判定（nli_verifier.py）。本物のモデルは読み込まない。"""
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np
import pytest

from neuracpu import nli_verifier, search_server
from neuracpu.nli_verifier import NLIVerifier, split_sentences
from neuracpu.search_server import (
    VERIFY_MAX_BYTES,
    VERIFY_MAX_CLAIM_CHARS,
    VERIFY_MAX_CLAIMS,
    VERIFY_MAX_EVIDENCE,
    VERIFY_MAX_EVIDENCE_CHARS,
    Service,
    health_payload,
    make_handler,
    parse_args,
    verify_request,
)


class FakeVerifier:
    """主張が根拠のどれかにそのまま書いてあれば言える、とする判定"""

    verifier_id = "mdeberta-nli-abc"

    def __init__(self):
        self.calls = []

    def score(self, claim, evidence):
        self.calls.append(claim)
        hits = [i for i, text in enumerate(evidence) if claim in text]
        return {"supported": 0.9 if hits else 0.1, "contradicted": 0.05, "evidence_index": hits[0] if hits else 0}


@pytest.fixture
def verify_server(tmp_path, monkeypatch):
    from neuracpu.rag_engine import LocalRAGEngine

    monkeypatch.setattr(LocalRAGEngine, "get_embedding", lambda self, text: np.ones(2, dtype=np.float32))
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


def test_verify_is_not_offered_by_default(verify_server):
    assert verify_server.service.verifier is None
    health = verify_server("/health")
    assert "verify" not in health["features"] and health["verifier_id"] == ""
    answer = verify_server("/verify", {"claims": ["a"], "evidence": ["a"]})
    assert answer["ok"] is False and "--verifier" in answer["error"]


def test_verify_scores_each_claim_in_order(verify_server):
    verify_server.service.verifier = FakeVerifier()
    answer = verify_server("/verify", {"claims": ["重さは2キロ", "色は赤"],
                                       "evidence": ["大きさは30センチ。", "重さは2キロです。"]})
    assert answer["ok"] is True and answer["verifier_id"] == "mdeberta-nli-abc"
    assert [r["supported"] for r in answer["results"]] == [0.9, 0.1]
    assert answer["results"][0]["evidence_index"] == 1
    health = verify_server("/health")
    assert "verify" in health["features"] and health["verifier_id"] == "mdeberta-nli-abc"


def test_evidence_may_be_one_string():
    assert verify_request({"claims": ["a"], "evidence": "根拠"}) == (["a"], ["根拠"])


@pytest.mark.parametrize(
    "payload, reason",
    [
        ({"evidence": ["a"]}, "claims"),
        ({"claims": [], "evidence": ["a"]}, "claims"),
        ({"claims": ["a"]}, "evidence"),
        ({"claims": [" "], "evidence": ["a"]}, "claims[0]"),
        ({"claims": ["a"], "evidence": ["a", 3]}, "evidence[1]"),
        ({"claims": ["a"] * (VERIFY_MAX_CLAIMS + 1), "evidence": ["a"]}, f"{VERIFY_MAX_CLAIMS} 件"),
        ({"claims": ["a"], "evidence": ["a"] * (VERIFY_MAX_EVIDENCE + 1)}, f"{VERIFY_MAX_EVIDENCE} 件"),
        ({"claims": ["あ" * (VERIFY_MAX_CLAIM_CHARS + 1)], "evidence": ["a"]}, f"{VERIFY_MAX_CLAIM_CHARS} 字"),
        ({"claims": ["a"], "evidence": ["あ" * 2001, "い" * 2000]}, f"{VERIFY_MAX_EVIDENCE_CHARS} 字"),
    ],
)
def test_verify_refuses_bad_requests_with_a_reason(verify_server, payload, reason):
    verify_server.service.verifier = FakeVerifier()
    answer = verify_server("/verify", payload)
    assert answer["ok"] is False and reason in answer["error"]
    assert verify_server.service.verifier.calls == []  # 断る時は採点しない


def test_the_largest_verify_request_fits_the_body_limit():
    claims = ["あ" * VERIFY_MAX_CLAIM_CHARS] * VERIFY_MAX_CLAIMS
    evidence = ["い" * (VERIFY_MAX_EVIDENCE_CHARS // VERIFY_MAX_EVIDENCE)] * VERIFY_MAX_EVIDENCE
    body = json.dumps({"claims": claims, "evidence": evidence}).encode("utf-8")  # \\uXXXX の形で最も長い
    assert len(body) < VERIFY_MAX_BYTES
    assert verify_request({"claims": claims, "evidence": evidence}) == (claims, evidence)


def test_verifier_option_names_the_known_models():
    assert parse_args([]).verifier is None
    assert parse_args(["--verifier", "mdeberta-nli"]).verifier == "mdeberta-nli"
    assert set(search_server.VERIFIER_KEYS) == set(nli_verifier.MODELS)
    with pytest.raises(SystemExit):
        parse_args(["--verifier", "unknown"])


def test_search_goes_on_if_the_verifier_cannot_load(tmp_path, monkeypatch, capsys):
    from neuracpu.rag_engine import LocalRAGEngine

    def broken(*args, **kwargs):
        raise RuntimeError("download failed")

    monkeypatch.setattr(LocalRAGEngine, "get_embedding", lambda self, text: np.ones(2, dtype=np.float32))
    monkeypatch.setattr(nli_verifier, "NLIVerifier", broken)
    service = Service([], tmp_path / "index.npz", 1, verifier_key="mdeberta-nli")
    assert service.verifier is None
    assert "/verify は使えません" in capsys.readouterr().out
    health = health_payload(service)
    assert "verify" not in health["features"] and health["verifier_id"] == ""


def test_health_without_a_verifier_attribute_still_works():
    service = SimpleNamespace(rag=SimpleNamespace(chunks=[], embedding_id=""), profile=SimpleNamespace(cache_id="p"),
                              sources=[], web=SimpleNamespace(name="wikipedia"), index_seconds=0.0)
    assert health_payload(service)["verifier_id"] == ""


# ------------------------------------------------------------------ nli_verifier.py


class CharTokenizer:
    """1文字を1トークンとする tokenizer の代わり"""

    def encode(self, text, pair=None, add_special_tokens=True):
        extra = 2 if add_special_tokens else 0
        return SimpleNamespace(ids=list(range(len(text) + len(pair or "") + extra)))


def bare_verifier(max_length=40):
    verifier = NLIVerifier.__new__(NLIVerifier)
    verifier.tokenizer = CharTokenizer()
    verifier.max_length = max_length
    verifier.entailment, verifier.contradiction = 0, 2
    return verifier


def test_sentences_split_after_japanese_and_western_marks():
    # 空白だけの切れ端（改行だけなど）は捨てる
    assert split_sentences("重さは2キロ。色は赤！本当?\n次の行") == ["重さは2キロ。", "色は赤！", "本当?", "次の行"]
    assert split_sentences("あ。い。う") == ["あ。", "い。", "う"]


def test_long_evidence_is_split_at_sentences_to_fit_the_model():
    verifier = bare_verifier(max_length=30)
    claim = "主張"  # 2 + 2 トークン。残りは 30 - 4 - 4 = 22
    evidence = "一二三四五六七八九十。" * 5  # 1文 11 トークン
    windows = verifier._windows(claim, evidence)
    assert "".join(windows) == evidence
    assert all(len(w) <= 22 for w in windows) and len(windows) == 3


def test_score_takes_the_best_supported_window_and_the_strongest_contradiction():
    verifier = bare_verifier()
    table = {"A。": [0.2, 0.1, 0.7], "B。": [0.8, 0.1, 0.1], "C。": [0.5, 0.4, 0.1]}
    verifier._probabilities = lambda premise, hypothesis: np.asarray(table[premise])
    result = verifier.score("主張", ["A。", "B。", "C。"])
    assert result == {"supported": 0.8, "contradicted": 0.7, "evidence_index": 1}


def test_a_model_file_with_the_wrong_hash_is_deleted(tmp_path):
    spec = nli_verifier.MODELS["mdeberta-nli"]
    info = spec["files"]["config"]
    bad = tmp_path / info["filename"]
    bad.write_text("x" * info["size"], encoding="ascii")  # 大きさは合うが中身が違う
    with pytest.raises(RuntimeError, match="合いません"):
        NLIVerifier._fetch(spec, info, tmp_path)
    assert not bad.exists()
