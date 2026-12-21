"""PC ごとの調整: スレッド数と、1秒に読める量を、その PC で短く測って決める。

速さの出るスレッド数は PC で変わる。使う人が測らなくてよいように、次の順で決める:
1. 引数（`--threads` など）で指定した値
2. この PC・このモデルで前に測った値（`data/machine.json`）
3. 初めての PC やモデルでは、読み込んだモデルで短く測った値（1回だけ、30 秒以内が目安）
4. 測れない時（別のサーバーの LLM など）は、CPU の数からの推定

答えの中身を変える設定（根拠の選び方、しきい値）は、PC で変わらないのでここでは扱わない。
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import psutil

from .paths import DATA_DIR

MACHINE_FILE = DATA_DIR / "machine.json"
FILE_VERSION = 1
# 一番速い時との差がこの割合までなら、少ないスレッド数を選ぶ（速さはほぼ同じで、CPU 使用率が下がる）
TOLERANCE = 0.10
# 1回の測定で読ませるトークン数。遅い PC では PASS_SECONDS に収まるように減らす
READ_TOKENS = 96
MIN_READ_TOKENS = 32
WRITE_TOKENS = 6
PASS_SECONDS = 2.5
# これを過ぎたら、残りの測定をやめて、そこまでの結果で決める
LIMIT_SECONDS = 25.0


@dataclass(frozen=True)
class Tuning:
    threads: int  # 1トークンずつの生成
    batch_threads: int  # 入力を読む時と、埋め込みの計算
    read_tokens_per_second: Optional[float] = None  # 測っていなければ None
    write_tokens_per_second: Optional[float] = None


def cpu_counts() -> tuple[int, int]:
    """(物理コアの数, 論理 CPU の数)"""
    logical = os.cpu_count() or 4
    return min(psutil.cpu_count(logical=False) or logical, logical), logical


def estimate() -> Tuning:
    """測る前の値。全部の論理 CPU を使っても 2/3 ほどの時と速さはほぼ同じで、使用率だけが上がる（SPEC.md「7.2」）"""
    _, logical = cpu_counts()
    return Tuning(threads=min(4, logical), batch_threads=max(min(4, logical), logical * 2 // 3))


def candidates() -> tuple[List[int], List[int]]:
    """測るスレッド数（生成, 読み込み）。どちらも推定の値を上限の目安にし、CPU 使用率が今より上がらないようにする"""
    physical, logical = cpu_counts()
    top = estimate().batch_threads
    write_top = max(min(4, logical), logical // 3)
    read = {n for n in (logical // 3, logical // 2, physical, top) if min(2, logical) <= n <= top}
    write = {n for n in (2, 4, write_top) if n <= write_top}
    return sorted(write | {min(write_top, logical)}), sorted(read | {top})


def _cpu_name() -> str:
    name = platform.processor()
    if platform.system() == "Linux":  # platform.processor() が空か、種類だけの環境が多い
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("model name"):
                    return line.partition(":")[2].strip()
        except OSError:
            pass
    return name or platform.machine()


def fingerprint() -> str:
    """この PC の ID。CPU・コア数・メモリ・llama-cpp-python の版が変われば変わる（個人の情報は入れない）"""
    try:
        from llama_cpp import __version__ as runtime
    except ImportError:
        runtime = "-"
    memory = round(psutil.virtual_memory().total / 2**30)
    text = "|".join(map(str, (platform.system(), platform.machine(), _cpu_name(), *cpu_counts(), memory, runtime)))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _read_file(path: Path) -> Dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("version") == FILE_VERSION and isinstance(data.get("machines"), dict):
            return data
    except (OSError, ValueError, AttributeError):
        pass
    return {"version": FILE_VERSION, "machines": {}}


def load_saved(model: str, path: Path = MACHINE_FILE) -> Optional[Tuning]:
    """この PC とモデルで前に測った値。無い・壊れている・範囲の外なら None（測り直す）"""
    try:
        saved = Tuning(**_read_file(path)["machines"][fingerprint()][model])
        _, logical = cpu_counts()
        speeds = (saved.read_tokens_per_second, saved.write_tokens_per_second)
        if (all(type(n) is int and 1 <= n <= logical for n in (saved.threads, saved.batch_threads))
                and all(s is None or s > 0 for s in speeds)):
            return saved
    except (KeyError, TypeError):
        pass
    return None


def save(model: str, tuning: Tuning, path: Path = MACHINE_FILE) -> None:
    """保存できなくても続ける（次の起動でまた測る）"""
    data = _read_file(path)
    data["machines"].setdefault(fingerprint(), {})[model] = asdict(tuning)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(temporary, path)
    except OSError as exc:
        print(f"[PC] 測った値を保存できません: {exc}")


def pick(speeds: Dict[int, float], tolerance: float = TOLERANCE) -> int:
    """一番速い時に近い速さが出る、一番少ないスレッド数"""
    best = max(speeds.values())
    return min(count for count, speed in speeds.items() if speed >= best * (1 - tolerance))


def _best_speeds(counts: Sequence[int], run: Callable[[int], float], stop_at: float) -> Dict[int, float]:
    """少ない順と多い順に1回ずつ測り、速い方を取る（他の処理や熱で遅くなった回に引かれないように）"""
    speeds: Dict[int, float] = {}
    for count in [*counts, *reversed(counts)]:
        if speeds and time.perf_counter() >= stop_at:
            break
        speeds[count] = max(speeds.get(count, 0.0), run(count))
    return speeds


def set_threads(llm: Any, threads: int, batch_threads: int) -> None:
    """読み込んだままのモデルのスレッド数を変える"""
    llm._ctx.set_n_threads(threads, batch_threads)
    llm.n_threads, llm.n_threads_batch = threads, batch_threads


def measure(llm: Any, limit: float = LIMIT_SECONDS) -> Tuning:
    """読み込んだ llama.cpp のモデルで、読む速さと書く速さを測り、スレッド数を決める"""
    write_counts, read_counts = candidates()
    started = time.perf_counter()
    text = "資料を読み、質問に短く答えてください。数と単位は、書いてあるとおりに写します。" * 8
    tokens = llm.tokenize(text.encode("utf-8"))[:READ_TOKENS]

    def read(count: int, amount: Optional[int] = None) -> float:
        part = tokens[:amount or size]
        set_threads(llm, write_counts[-1], count)
        llm.reset()
        begin = time.perf_counter()
        llm.eval(part)
        return len(part) / max(1e-9, time.perf_counter() - begin)

    def write(count: int) -> float:
        set_threads(llm, count, read_counts[-1])
        begin = time.perf_counter()
        for _ in range(WRITE_TOKENS):
            llm.eval([tokens[1]])
        return WRITE_TOKENS / max(1e-9, time.perf_counter() - begin)

    size = MIN_READ_TOKENS
    try:
        read(read_counts[-1])  # 1回目はディスクからの読み込みが混ざるので、数えない
        size = max(MIN_READ_TOKENS, min(len(tokens), int(read(read_counts[-1]) * PASS_SECONDS)))
        reads = _best_speeds(read_counts, read, started + limit * 0.75)
        writes = _best_speeds(write_counts, write, started + limit)
    finally:
        llm.reset()
    threads, batch_threads = pick(writes), pick(reads)
    return Tuning(threads, batch_threads, round(reads[batch_threads], 1), round(writes[threads], 1))


def tune(llm: Any, model: str, *, threads: Optional[int] = None, batch_threads: Optional[int] = None,
         enabled: bool = True, force: bool = False, path: Path = MACHINE_FILE,
         emit: Callable[..., None] = print) -> Tuning:
    """この PC に合わせた値を決めてモデルに使う。引数で指定された値は、いつも優先する"""
    tuning, source = None if force else load_saved(model, path), "保存した値"
    adjustable = hasattr(getattr(llm, "_ctx", None), "set_n_threads")
    if tuning is None and enabled and adjustable:
        emit("[PC] この PC に合うスレッド数を測っています（初めての時だけ、30 秒以内）", flush=True)
        try:
            tuning, source = measure(llm), "測った値"
            save(model, tuning, path)
        except Exception as exc:
            emit(f"[PC] 測れないため、CPU の数から決めます: {exc}")
    if tuning is None:
        tuning, source = estimate(), "CPU の数からの推定"
    chosen = Tuning(threads or tuning.threads, batch_threads or tuning.batch_threads,
                    tuning.read_tokens_per_second, tuning.write_tokens_per_second)
    if adjustable:
        set_threads(llm, chosen.threads, chosen.batch_threads)
    speed = f" / 読む速さ {chosen.read_tokens_per_second:.0f} tokens/s" if chosen.read_tokens_per_second else ""
    emit(f"[PC] スレッド数: 生成 {chosen.threads}・読み込み {chosen.batch_threads}（{source}）{speed}")
    return chosen
