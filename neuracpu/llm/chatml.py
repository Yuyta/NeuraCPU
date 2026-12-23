"""思考を書かせずに答えさせるモデル（モデル一覧の `"thinking": false`）。

Qwen3.5 のような ChatML のモデルに、空の思考を先に置いて、すぐに答えを書かせる。

このモデルには、文を順に畳み込む層があり、読んだ所を途中まで巻き戻せない。少しでも違う入力は初めから読み直しに
なるので、次の2つの時は、読んだ状態をそのまま使う。
- 指示文（system）が同じ時: 指示文を読んだ直後の状態を控えておき、そこへ戻す
- 書いたばかりの答えに続けて聞く時: 答えを書いた時の状態のまま、続きだけを読む
"""
from __future__ import annotations

import ctypes
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Sequence

import llama_cpp
from llama_cpp import Llama

EMPTY_THOUGHT = "<think>\n\n</think>\n\n"
REPLY = "<|im_start|>assistant\n" + EMPTY_THOUGHT
END = "<|im_end|>\n"
HEADS_KEPT = 4  # 控えておく指示文の数


class Head(NamedTuple):
    text: str
    tokens: List[int]
    state: Any


def render(messages: Sequence[Dict[str, str]]) -> str:
    return "".join((REPLY if m["role"] == "assistant" else f"<|im_start|>{m['role']}\n") + m["content"] + END
                   for m in messages)


class QuietLlama(Llama):
    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self._heads: List[Head] = []
        self._asked: List[Dict[str, str]] = []  # 直前に聞いた内容
        self._asked_tokens = 0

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
        if messages[count]["role"] != "assistant" or not said or not (said.startswith(given) or given.startswith(said)):
            return None
        return [*self.input_ids[:self.n_tokens].tolist(), *self._tokens(END + render(messages[count + 1:]) + REPLY)]

    def _from_start(self, messages: Sequence[Dict[str, str]]) -> List[int]:
        text = render(messages) + REPLY
        if messages[0]["role"] != "system":
            return self._tokens(text)
        # 質問の頭の「<|im_start|>user\n」までは、いつも同じ
        head = self._head(render(messages[:1]) + "<|im_start|>user\n")
        if not text.startswith(head.text):
            return self._tokens(text)
        self._restore(head)
        return [*head.tokens, *self._tokens(text[len(head.text):])]

    def _head(self, text: str) -> Head:
        for index, head in enumerate(self._heads):
            if head.text == text:
                self._heads.append(self._heads.pop(index))
                return head
        tokens = self._tokens(text)
        self.reset()
        self.eval(tokens)
        size = llama_cpp.llama_state_seq_get_size(self.ctx, 0)
        state = (ctypes.c_uint8 * size)()
        if llama_cpp.llama_state_seq_get_data(self.ctx, state, size, 0) == 0:
            raise RuntimeError("読んだ状態を控えられません")
        self._heads = [*self._heads, Head(text, tokens, state)][-HEADS_KEPT:]
        return self._heads[-1]

    def _restore(self, head: Head) -> None:
        self._ctx.kv_cache_clear()
        self.reset()
        if llama_cpp.llama_state_seq_set_data(self.ctx, head.state, len(head.state), 0) == 0:
            raise RuntimeError("控えた状態に戻せません")
        self.input_ids[:len(head.tokens)] = head.tokens
        self.n_tokens = len(head.tokens)
        self._requires_eval = True
