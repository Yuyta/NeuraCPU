"""思考を書かせないモデル（llm/chatml.py）。モデルは読み込まず、読み直しを減らす所だけを確かめる。"""
import ctypes

import numpy as np
import pytest

pytest.importorskip("llama_cpp")

from neuracpu.llm import llama_cpp_backend  # noqa: E402
from neuracpu.llm.base import BackendConfig  # noqa: E402
from neuracpu.llm.chatml import END, HEADS_KEPT, REPLY, Head, QuietLlama, _load, _save, render  # noqa: E402

SYSTEM = {"role": "system", "content": "短く答えます。"}
ASK = {"role": "user", "content": "本館は何階？"}


class TextLlama(QuietLlama):
    """1文字を1トークンとみなす代わりのモデル。読んだ文字を input_ids に置く"""

    def __init__(self, reply="3階です。"):
        self.input_ids, self.n_tokens = np.zeros(4096, dtype=np.intc), 0
        self._heads, self._asked, self._asked_tokens = [], [], 0
        self.reply, self.heads_read, self.restored, self.prompts = reply, 0, 0, []

    def __del__(self):
        pass

    def tokenize(self, text, add_bos=True, special=False):
        return [ord(c) for c in text.decode()]

    def detokenize(self, tokens, prev_tokens=None, special=False):
        return "".join(map(chr, tokens)).encode()

    def _read(self, tokens):
        self.input_ids[:len(tokens)], self.n_tokens = tokens, len(tokens)

    def _read_head(self, text):
        self.heads_read += 1
        self._read(self._tokens(text))
        return Head(text, self._tokens(text), (ctypes.c_uint8 * 2)(1, 2))

    def _restore(self, head):
        if head.state is None and _load(head.path) is None:
            return False
        self.restored += 1
        self._read(head.tokens)
        return True

    def create_completion(self, tokens, stream, **params):
        self.prompts.append("".join(map(chr, tokens)))
        self._read([*tokens, *map(ord, self.reply)])
        for char in self.reply:
            yield {"choices": [{"text": char, "finish_reason": None}]}
        yield {"choices": [{"text": "", "finish_reason": "stop"}]}


def answer(model, messages):
    chunks = list(model.create_chat_completion(messages=messages, stream=True, max_tokens=9))
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    return "".join(chunk["choices"][0]["delta"].get("content", "") for chunk in chunks)


def test_the_reply_starts_after_an_empty_thought():
    model = TextLlama()
    assert answer(model, [SYSTEM, ASK]) == "3階です。"
    assert model.prompts == [f"<|im_start|>system\n短く答えます。{END}<|im_start|>user\n本館は何階？{END}{REPLY}"]


def test_the_same_instructions_are_read_once():
    model = TextLlama()
    answer(model, [SYSTEM, ASK])
    answer(model, [SYSTEM, {"role": "user", "content": "別館は？"}])
    assert (model.heads_read, model.restored) == (1, 1)


def test_only_a_few_instructions_are_kept():
    model = TextLlama()
    for number in range(HEADS_KEPT + 2):
        answer(model, [{"role": "system", "content": f"指示{number}"}, ASK])
    answer(model, [{"role": "system", "content": f"指示{HEADS_KEPT + 1}"}, ASK])
    assert len(model._heads) == HEADS_KEPT and model.heads_read == HEADS_KEPT + 2


@pytest.mark.parametrize("draft, unread", [("3階です。", ""), ("3階で", ""), ("3階です。です", "です")])
def test_a_follow_up_continues_from_the_written_answer(draft, unread):  # 途中で止めると、最後の文字は片方にだけある
    model = TextLlama()
    answer(model, [SYSTEM, ASK])
    before = "".join(map(chr, model.input_ids[:model.n_tokens]))
    order = {"role": "user", "content": "短く"}
    answer(model, [SYSTEM, ASK, {"role": "assistant", "content": draft}, order])
    assert model.prompts[-1] == before + unread + END + render([order]) + REPLY
    assert (model.heads_read, model.restored) == (1, 0)


def test_the_instructions_are_read_once_even_after_a_restart(tmp_path):
    (tmp_path / "m.gguf").write_bytes(b"model")

    def start():
        model = TextLlama()
        model.model_path, model.n_ctx = str(tmp_path / "m.gguf"), lambda: 512
        return model

    first, second, updated = start(), start(), start()
    first.prepare(["指示A", "指示B"], tmp_path / "heads")
    second.prepare(["指示A", "指示B"], tmp_path / "heads")
    assert (first.heads_read, second.heads_read, len(second._heads)) == (2, 0, 2)
    assert all(head.state is None for head in [*first._heads, *second._heads])  # メモリには持たない
    answer(second, [{"role": "system", "content": "指示A"}, ASK])
    assert second.heads_read == 0
    updated.prepare(["指示A", "指示C"], tmp_path / "heads")
    assert updated.heads_read == 1
    assert len(list((tmp_path / "heads").iterdir())) == 2  # 使わなくなった指示Bのものは残さない


def test_a_state_that_cannot_be_restored_is_read_again(tmp_path, monkeypatch):
    (tmp_path / "m.gguf").write_bytes(b"model")
    models = [TextLlama(), TextLlama()]
    for model in models:
        model.model_path, model.n_ctx = str(tmp_path / "m.gguf"), lambda: 512
    models[0].prepare(["指示A"], tmp_path)

    monkeypatch.setattr(models[1], "_restore", lambda head: False)
    models[1].prepare(["指示A"], tmp_path)
    assert models[1].heads_read == 1


def test_a_state_that_cannot_be_saved_or_disappears(tmp_path, monkeypatch):
    (tmp_path / "m.gguf").write_bytes(b"model")
    monkeypatch.setattr("neuracpu.llm.chatml._save", lambda path, state: False)
    model = TextLlama()
    model.model_path, model.n_ctx = str(tmp_path / "m.gguf"), lambda: 512
    model.prepare(["指示A"], tmp_path)
    assert model._heads[0].state is not None  # 残せない時は、メモリに持つ
    model._heads[0] = model._heads[0]._replace(state=None, path=tmp_path / "消えた.head")
    answer(model, [{"role": "system", "content": "指示A"}, ASK])
    assert model.heads_read == 2


def test_a_broken_state_file_is_not_used(tmp_path):
    path = tmp_path / "a.head"
    _save(path, (ctypes.c_uint8 * 4)(1, 2, 3, 4))
    assert bytes(_load(path)) == bytes([1, 2, 3, 4])
    path.write_bytes(path.read_bytes()[:-1])
    assert _load(path) is None and _load(tmp_path / "none.head") is None


def test_a_different_answer_is_read_from_the_instructions():
    model = TextLlama()
    answer(model, [SYSTEM, ASK])
    messages = [SYSTEM, ASK, {"role": "assistant", "content": "違う答え"}, {"role": "user", "content": "短く"}]
    answer(model, messages)
    assert model.prompts[-1] == render(messages) + REPLY
    assert (model.heads_read, model.restored) == (1, 1)


def test_without_streaming_the_whole_answer_is_returned():
    result = TextLlama().create_chat_completion([ASK])
    assert result["choices"][0]["message"]["content"] == "3階です。"
    assert result["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize("thinking, quiet", [(False, True), (None, False)])
def test_only_marked_models_answer_without_thinking(monkeypatch, thinking, quiet):
    made = []
    monkeypatch.setattr(llama_cpp_backend, "get_model_path", lambda key: "x.gguf")
    monkeypatch.setattr(llama_cpp_backend, "Llama", lambda **kwargs: made.append("usual"))
    monkeypatch.setattr("neuracpu.llm.chatml.QuietLlama", lambda **kwargs: made.append("quiet"))
    spec = {} if thinking is None else {"thinking": thinking}
    llama_cpp_backend.load_llama_cpp(BackendConfig(model="m", threads=1, context=512, speculative=quiet, spec=spec))
    assert made == ["quiet" if quiet else "usual"]
