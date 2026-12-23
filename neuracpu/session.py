"""対話セッション: LLM・検索・Web・プロジェクト・履歴をまとめ、タスクとコマンドに共通の道具を渡す。

CLI 以外（GUI や HTTP など）から使う時は `emit` を差し替えれば、表示先だけを変えられる。
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from . import machine
from .code_applier import CodeApplier
from .document_sources import SourceRegistry
from .llm import BackendConfig, ChatModel, load_chat_model, resolve_backend
from .model_manager import get_model_spec
from .paths import DOCS_DIR, MODELS_DIR
from .project_analyzer import ProjectAnalyzer
from .rag_engine import LocalRAGEngine
from .web_search import WebSearch

DEFAULT_MAX_TOKENS = 768
HISTORY_LIMIT = 8


@dataclass
class SessionSettings:
    model: str
    threads: Optional[int]  # 1トークンずつの生成。None なら PC に合わせて決める
    context: int
    speculative: bool = False
    backend: Optional[str] = None  # None ならモデル一覧の backend（無ければ llama.cpp）
    backend_options: Dict[str, Any] = field(default_factory=dict)
    rag_enabled: bool = True
    extra_sources: List[str] = field(default_factory=list)
    web_enabled: bool = False
    batch_threads: Optional[int] = None  # 入力を読む時のスレッド数。None なら PC に合わせるか、バックエンドの既定
    auto_tune: bool = False  # モデルを読み込んだ時に、PC に合うスレッド数を決める（machine.py）
    measure_machine: bool = True  # 初めての PC やモデルで測る。False なら保存した値か推定だけを使う
    retune: bool = False  # 保存した値があっても測り直す
    tuned: Dict[str, machine.Tuning] = field(default_factory=dict)  # モデルごとに決めた値
    # 根拠の並べ替えに使うモデル。None なら使わない。長考では、関係のある資料だけに絞るのに使う（focus.py）
    reranker: Optional[str] = None
    deep_model: Optional[str] = None  # 長考（/deep）の時だけ使うモデル。None なら model と同じ


def load_model(settings: SessionSettings, model: Optional[str] = None) -> ChatModel:
    key = model or settings.model
    backend = resolve_backend(key, settings.backend if model is None else None)
    known = settings.tuned.get(key)  # 読み込み直す時は、前に決めた値を使う
    guess = known or machine.estimate()  # 初めての時は、読み込んだ後に、測った値に替える
    config = BackendConfig(model=key, threads=settings.threads or guess.threads, context=settings.context,
                           speculative=settings.speculative, spec=get_model_spec(key),
                           options=settings.backend_options,
                           batch_threads=settings.batch_threads or (guess.batch_threads if settings.auto_tune else None))
    llm = load_chat_model(backend, config)
    if settings.auto_tune and known is None:
        settings.tuned[key] = machine.tune(llm, key, threads=settings.threads, batch_threads=settings.batch_threads,
                                           enabled=settings.measure_machine, force=settings.retune)
    return llm


def collect_roots(settings: SessionSettings, registry: SourceRegistry,
                  project_path: Optional[Path] = None) -> List[Path]:
    roots: List[Path] = []
    if settings.rag_enabled:
        roots.append(DOCS_DIR.resolve())
    roots.extend(registry.roots())
    roots.extend(Path(path).expanduser().resolve() for path in settings.extra_sources)
    if project_path:
        roots.append(project_path)
    return list(dict.fromkeys(roots))


class AssistantSession:
    def __init__(self, settings: SessionSettings, llm: ChatModel, rag: LocalRAGEngine,
                 registry: SourceRegistry, roots: List[Path], web: Optional[WebSearch] = None,
                 emit: Callable[..., None] = print):
        self.settings = settings
        self.model_name = settings.model
        self.llm = llm
        self.rag = rag
        self.registry = registry
        self.roots = roots
        self.web = web or WebSearch()
        self.emit = emit
        self.analyzer: Optional[ProjectAnalyzer] = None
        self.applier: Optional[CodeApplier] = None
        self.history: List[Dict[str, str]] = []
        self.last_response = ""
        self._reranker: Any = None
        self.web_sources = None  # 長考の Web 検索。初めて使う時に作る
        self.cut_off = False  # 直前の生成が、長さか時間の上限で途中で終わったか

    # --- 情報源とプロジェクト ---
    def refresh_index(self, force: bool = False) -> None:
        self.roots = collect_roots(self.settings, self.registry,
                                   self.analyzer.project_path if self.analyzer else None)
        if self.roots:
            self.rag.index_roots(self.roots, force_rebuild=force)
        else:
            self.rag.chunks, self.rag.embeddings = [], None

    def load_project(self, path: str) -> None:
        analyzer = ProjectAnalyzer(path)
        analyzer.scan_project()
        analyzer.generate_tree()
        applier = CodeApplier(path)
        self.analyzer, self.applier = analyzer, applier

    def get_reranker(self) -> Any:
        """根拠の並べ替えに使うモデル。初めて使う時に読み込み、使えなければ、並べ替えずに続ける"""
        if self._reranker is None and self.settings.reranker:
            try:
                from .cpu_reranker import CPUCrossEncoder

                tuned = self.settings.tuned.get(self.settings.model)
                threads = self.settings.threads or (tuned or machine.estimate()).threads
                self._reranker = CPUCrossEncoder(MODELS_DIR / "reranker", model_key=self.settings.reranker, threads=threads)
            except Exception as exc:
                self.emit(f"[RAG] reranker を使えないため、並べ替えずに続けます: {exc}")
                self.settings.reranker = None
        return self._reranker

    # --- 生成 ---
    def chat_messages(self, system: str, user: str, history_turns: int = 2,
                      history_chars: int = 500) -> List[Dict[str, str]]:
        messages = [{"role": "system", "content": system}]
        for prior in self.history[-history_turns:] if history_turns else []:
            messages.append({"role": prior["role"], "content": prior["content"][-history_chars:]})
        messages.append({"role": "user", "content": user})
        return messages

    def generate(self, messages: List[Dict[str, str]], *, temperature: float,
                 max_tokens: int = DEFAULT_MAX_TOKENS, show: bool = True,
                 stop_at: Optional[float] = None, **options: Any) -> Optional[str]:
        """ストリームで生成して表示し、全文を返す。失敗したら表示して None。

        `stop_at`（`time.time()` の値）を過ぎたら、そこまでの文を返す。
        モデル一覧の `generation` は、タスクが決めた値より優先する（新しいモデルの推奨値を使うため）。
        """
        emit = self.emit if show else (lambda *args, **kwargs: None)
        try:
            llm = self.llm
        except (Exception, SystemExit) as exc:
            emit(f"[LLM] {self.model_name} を読み込めません (/model <キー> で替えられます): {exc}")
            return None
        emit("\n[NeuraCPU] > ", end="", flush=True)
        t_start = time.time()
        first_token = None
        response_text = ""
        self.cut_off = False
        params: Dict[str, Any] = {"max_tokens": max_tokens, "temperature": temperature,
                                  "frequency_penalty": 0.0, "presence_penalty": 0.0, **options}
        params.update((get_model_spec(self.model_name) or {}).get("generation") or {})
        try:
            stream = llm.create_chat_completion(messages=messages, **params, stream=True)
            for chunk in stream:
                content = chunk["choices"][0].get("delta", {}).get("content", "")
                self.cut_off = chunk["choices"][0].get("finish_reason") == "length"
                if content:
                    if first_token is None:
                        first_token = time.time()
                    emit(content, end="", flush=True)
                    response_text += content
                if stop_at is not None and time.time() >= stop_at:
                    self.cut_off = True
                    break
            emit()
            end = time.time()
            ttft = (first_token - t_start) if first_token else end - t_start
            try:
                token_count = len(llm.tokenize(response_text.encode("utf-8"), add_bos=False))
            except Exception:
                token_count = max(1, len(response_text) // 2)
            decode_time = max(0.0, end - t_start - ttft)
            tps = token_count / decode_time if decode_time > 0 else 0.0
            emit(f"\n[Stats: {token_count} tokens | {tps:.1f} tokens/s | TTFT: {ttft:.2f}s | total: {end - t_start:.2f}s]")
            return response_text
        except Exception as exc:
            emit(f"\n[LLM] 生成エラー: {exc}")
            return None

    def record_turn(self, question: str, answer: str) -> None:
        """回答を履歴に残し、/apply の対象にする。"""
        self.last_response = answer
        self.history.extend([{"role": "user", "content": question}, {"role": "assistant", "content": answer}])
        if len(self.history) > HISTORY_LIMIT:
            del self.history[:-HISTORY_LIMIT]

    # --- モデル ---
    @property
    def llm(self) -> ChatModel:
        """今のモデル（model_name）。メモリに無ければ、ここで読み込む"""
        self._ensure_loaded()
        return self._llm

    @llm.setter
    def llm(self, llm: ChatModel) -> None:
        self._llm: Optional[ChatModel] = llm
        self._loaded: Optional[str] = self.model_name  # メモリにあるモデル。無ければ None

    def _ensure_loaded(self) -> None:
        """今のモデルをメモリに置く。置くのはいつも1つだけで、別のモデルは先に閉じる"""
        if self._loaded != self.model_name:
            self._close_llm()
            self._llm = load_model(self.settings, None if self.model_name == self.settings.model else self.model_name)
            self._loaded = self.model_name

    def switch_model(self, model: str) -> bool:
        """実行中にモデルを切り替える。失敗したら元に戻す"""
        previous, self.model_name = self.model_name, model
        try:
            self._ensure_loaded()
            return True
        except (Exception, SystemExit) as exc:
            self.emit(f"[Model] 読み込み失敗: {exc} — {previous} に戻します")
            self.model_name = previous
        try:
            self._ensure_loaded()
        except (Exception, SystemExit) as exc:
            self.emit(f"[Model] 元のモデルも読み込めません: {exc}")
        return False

    @contextmanager
    def deep_thinking(self):
        """長考の間だけ `deep_model` に替える。使えなければ、いつものモデルのまま続ける。

        終わっても、いつものモデルを次に使う時までは読み込み直さない（続けて長考する時に待たせないため）
        """
        usual, key = self.model_name, self.settings.deep_model
        if key and key != usual:
            self.model_name = key
            try:
                self._ensure_loaded()
            except (Exception, SystemExit) as exc:
                self.emit(f"[Model] 長考のモデル {key} を使えないため、{usual} で考えます: {exc}")
                self.settings.deep_model, self.model_name = None, usual
        try:
            yield
        finally:
            self.model_name = usual

    def _close_llm(self) -> None:
        llm, self._llm, self._loaded = self._llm, None, None
        _close(llm)

    def rest(self) -> None:
        """モデルを全部メモリから下ろす。どれも、次に使う時に読み込み直す"""
        self._close_llm()
        embedder, self.rag.embedding_model = self.rag.embedding_model, None
        _close(embedder)
        reranker, self._reranker = self._reranker, None
        _close(reranker)

    close = rest


def _close(model: Any) -> None:
    if hasattr(model, "close"):
        try:
            model.close()
        except Exception:
            pass
