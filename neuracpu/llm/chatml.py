"""思考を書かせずに答えさせるモデル（モデル一覧の `"thinking": false`）。

Qwen3.5 のような ChatML のモデルに、空の思考を先に置いて、すぐに答えを書かせる。

このモデルには、文を順に畳み込む層があり、読んだ所を途中まで巻き戻せない。少しでも違う入力は初めから読み直しに
なるので、次の2つの時は、読んだ状態をそのまま使う。
- 指示文（system）が同じ時: 指示文を読んだ直後の状態を控えておき、そこへ戻す
- 書いたばかりの答えに続けて聞く時: 答えを書いた時の状態のまま、続きだけを読む

いつも使う指示文の状態は、ファイルにも残す（prepare）。起動のたびに 10 秒ほどかけて読み直さないため。
"""
from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Sequence

import llama_cpp
from llama_cpp import Llama

from ..paths import DATA_DIR

HEADS_DIR = DATA_DIR / "heads"
EMPTY_THOUGHT = "<think>\n\n</think>\n\n"
REPLY = "<|im_start|>assistant\n" + EMPTY_THOUGHT
END = "<|im_end|>\n"
HEADS_KEPT = 4  # 控えておく指示文の数


class Head(NamedTuple):
    text: str
    tokens: List[int]
    state: Any  # 読んだ直後の状態（60 MB ほど）。ファイルに残せた時は None にして、使う時に読む
    path: Optional[Path] = None


def render(messages: Sequence[Dict[str, str]]) -> str:
    return "".join((REPLY if m["role"] == "assistant" else f"<|im_start|>{m['role']}\n") + m["content"] + END
                   for m in messages)


def head_text(system: str) -> str:
    """質問の頭の「<|im_start|>user\n」までは、いつも同じ"""
    return render([{"role": "system", "content": system}]) + "<|im_start|>user\n"


def _digest(*parts: Any) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).hexdigest()[:16]


class QuietLlama(Llama):
    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self._heads: List[Head] = []
        self._asked: List[Dict[str, str]] = []  # 直前に聞いた内容
        self._asked_tokens = 0

    def prepare(self, systems: Sequence[str], folder: Path = HEADS_DIR) -> None:
        """指示文を先に読んでおく。前に残したファイルがあれば、読む代わりにそれを使う"""
        missing = [text for text in map(head_text, systems) if text not in {head.text for head in self._heads}]
        if not missing:
            return
        path = Path(self.model_path).resolve()
        file = path.stat()
        model = _digest(path)
        names = {head_text(system): f"{model}-{_digest(file.st_size, file.st_mtime_ns, self.n_ctx(), llama_cpp.__version__, system)}.head"
                 for system in systems}
        told = False
        for text in missing:
            head = Head(text, self._tokens(text), None, folder / names[text])
            if not self._restore(head):
                if not told:
                    print("[LLM] 指示文を読んでいます（このモデルを初めて使う時だけ、20 秒ほど）")
                    told = True
                read = self._read_head(text)
                if not _save(head.path, read.state):
                    head = read
            self._heads = [*self._heads, head][-HEADS_KEPT:]
        for old in folder.glob(f"{model}-*.head"):  # 指示文かモデルが変わる前のもの
            if old.name not in names.values():
                old.unlink(missing_ok=True)

    def create_chat_completion(self, messages: List[Dict[str, str]], stream: bool = False, **params: Any) -> Any:
        tokens = self._follow_up(messages) or self._from_start(messages)
        self._asked, self._asked_tokens = [dict(m) for m in messages], len(tokens)
        chunks = self._chat_chunks(self.create_completion(tokens, stream=True, **params))
        if stream:
            return chunks
        text, reason = "", None
        for chunk in chunks:
            text += chunk["choices"][0]["delta"].get("content", "")
            reason = chunk["choices"][0]["finish_reason"] or reason
        return {"choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": reason}]}

    @staticmethod
    def _chat_chunks(chunks: Iterator[Dict[str, Any]]) -> Iterator[Dict[str, Any]]:
        for chunk in chunks:
            choice = chunk["choices"][0]
            yield {"choices": [{"index": 0, "delta": {"content": choice["text"]} if choice["text"] else {},
                                "finish_reason": choice["finish_reason"]}]}

    def _tokens(self, text: str) -> List[int]:
        return self.tokenize(text.encode("utf-8"), add_bos=False, special=True)

    def _follow_up(self, messages: Sequence[Dict[str, str]]) -> Optional[List[int]]:
        """直前の質問と、それに書いた答えに続く内容なら、今の状態に続きを足したもの"""
        count = len(self._asked)
        if not count or len(messages) < count + 2 or list(messages[:count]) != self._asked:
            return None
        said = self.detokenize(self.input_ids[self._asked_tokens:self.n_tokens].tolist()).decode("utf-8", "ignore").strip()
        given = messages[count]["content"].strip()
        # 途中で止めた時は、最後の1〜2トークンが片方にだけある
        if messages[count]["role"] != "assistant" or not (said.startswith(given) or given.startswith(said)):
            return None
        rest = given[len(said):] + END + render(messages[count + 1:]) + REPLY
        return [*self.input_ids[:self.n_tokens].tolist(), *self._tokens(rest)]

    def _from_start(self, messages: Sequence[Dict[str, str]]) -> List[int]:
        text = render(messages) + REPLY
        if messages[0]["role"] != "system":
            return self._tokens(text)
        start = head_text(messages[0]["content"])
        if not text.startswith(start):
            return self._tokens(text)
        known = next((head for head in self._heads if head.text == start), None)
        self._heads = [head for head in self._heads if head is not known]
        if known is None or not self._restore(known):
            known = self._read_head(start)
        self._heads = [*self._heads, known][-HEADS_KEPT:]
        return [*known.tokens, *self._tokens(text[len(start):])]

    def _read_head(self, text: str) -> Head:
        """指示文を読み、その直後の状態を控える"""
        tokens = self._tokens(text)
        self.reset()
        self.eval(tokens)
        size = llama_cpp.llama_state_seq_get_size(self.ctx, 0)
        state = (ctypes.c_uint8 * size)()
        if llama_cpp.llama_state_seq_get_data(self.ctx, state, size, 0) == 0:
            raise RuntimeError("読んだ状態を控えられません")
        return Head(text, tokens, state)

    def _restore(self, head: Head) -> bool:
        """指示文を読んだ直後に戻す。ファイルが無いか、読み込みの設定（load_options）が変わっていれば戻せない"""
        state = head.state if head.state is not None else _load(head.path)
        self._ctx.kv_cache_clear()
        self.reset()
        if state is None or llama_cpp.llama_state_seq_set_data(self.ctx, state, len(state), 0) == 0:
            return False
        self.input_ids[:len(head.tokens)] = head.tokens
        self.n_tokens = len(head.tokens)
        self._requires_eval = True
        return True


def _load(path: Path) -> Any:
    """残した状態。無いか壊れていれば None"""
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if hashlib.sha256(data[32:]).digest() != data[:32]:
        return None
    return (ctypes.c_uint8 * (len(data) - 32)).from_buffer_copy(data, 32)


def _save(path: Path, state: Any) -> bool:
    """残せなくても続ける（控えをメモリに持ち、次の起動でまた読む）"""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_bytes(hashlib.sha256(state).digest() + bytes(state))
        os.replace(temporary, path)
        return True
    except OSError as exc:
        print(f"[LLM] 指示文の状態を保存できません: {exc}")
        return False
