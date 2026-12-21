"""PC ごとの調整（neuracpu/machine.py）。モデルは使わず、速さの違う PC をまねた LLM と時計で確かめる。"""
import json

import pytest

from neuracpu import machine


class FakeClock:
    now = 0.0

    def perf_counter(self):
        return self.now


class FakeLLM:
    """スレッド数ごとの速さ（tokens/s）が決まっている LLM"""

    def __init__(self, clock, read, write):
        self.clock, self.read, self.write = clock, read, write
        self.calls, self.resets = 0, 0
        self._ctx = self

    def set_n_threads(self, threads, batch_threads):
        self.now_threads = (threads, batch_threads)

    def tokenize(self, text, **_):
        return list(range(400))

    def reset(self):
        self.resets += 1

    def eval(self, tokens):
        self.calls += 1
        threads, batch = self.now_threads
        speed = self.write(threads) if len(tokens) == 1 else self.read(batch)
        self.clock.now += len(tokens) / speed


@pytest.fixture
def pc(monkeypatch, tmp_path):
    clock = FakeClock()
    monkeypatch.setattr(machine, "time", clock)

    def make(physical=10, logical=12, read=lambda n: 10.0 * n, write=lambda n: 10.0):
        monkeypatch.setattr(machine, "cpu_counts", lambda: (physical, logical))
        return FakeLLM(clock, read, write)

    make.clock, make.path = clock, tmp_path / "data" / "machine.json"
    make.log = []
    make.tune = lambda llm, model="m", **options: machine.tune(
        llm, model, path=make.path, emit=lambda *a, **_: make.log.append(" ".join(map(str, a))), **options)
    return make


@pytest.mark.parametrize("logical, expected", [(1, 1), (2, 2), (4, 4), (8, 5), (12, 8), (16, 10)])
def test_estimate_uses_two_thirds_of_the_cpus(monkeypatch, logical, expected):
    monkeypatch.setattr(machine.os, "cpu_count", lambda: logical)
    assert machine.estimate().batch_threads == expected
    write, read = machine.candidates()
    assert write and read and max(read) == expected  # 推定より多いスレッド数は試さない
    assert all(1 <= count <= logical for count in write + read)


def test_fewer_threads_win_when_the_speed_is_close():
    assert machine.pick({4: 31.0, 6: 37.0, 8: 40.0}) == 6
    assert machine.pick({4: 20.0, 6: 30.0, 8: 40.0}) == 8


def test_first_start_measures_once_and_later_starts_reuse_it(pc):
    llm = pc(read=lambda n: 40.0 if n >= 6 else 20.0)
    first = pc.tune(llm)
    assert (first.threads, first.batch_threads) == (2, 6)
    assert first.read_tokens_per_second == 40.0
    assert llm.now_threads == (2, 6) and llm.resets  # 測るために読ませた文は残さない
    calls = llm.calls
    assert pc.tune(llm) == first and llm.calls == calls
    assert pc.tune(llm, "other-model") and llm.calls > calls  # モデルが違えば測る
    calls = llm.calls
    assert pc.tune(llm, force=True) == first and llm.calls > calls


def test_another_pc_is_measured_again(pc, monkeypatch):
    llm = pc()
    pc.tune(llm)
    calls = llm.calls
    monkeypatch.setattr(machine, "fingerprint", lambda: "another-pc")
    pc.tune(llm)
    assert llm.calls > calls
    assert len(json.loads(pc.path.read_text(encoding="utf-8"))["machines"]) == 2  # 前の PC の値も残す


def test_a_slow_pc_does_not_wait_long(pc):
    pc.tune(pc(read=lambda n: 4.0, write=lambda n: 1.0))
    assert pc.clock.now < 60


def test_arguments_win_and_no_tune_never_measures(pc):
    llm = pc()
    chosen = pc.tune(llm, threads=3, batch_threads=5, enabled=False)
    assert (chosen.threads, chosen.batch_threads) == (3, 5) == llm.now_threads
    assert llm.calls == 0 and not pc.path.exists()
    assert pc.tune(object()) == machine.estimate()  # 別のサーバーの LLM など、スレッド数を変えられないもの


@pytest.mark.parametrize("text", ["", "{", "[]", '{"version": 1, "machines": {"ID": {"m": {"threads": 99, "batch_threads": 1}}}}',
                                  '{"version": 1, "machines": {"ID": {"m": {"unknown": 1}}}}', '{"version": 1, "machines": {"ID": 3}}'])
def test_a_broken_file_is_ignored(pc, text):
    llm = pc()
    pc.path.parent.mkdir()
    pc.path.write_text(text.replace("ID", machine.fingerprint()), encoding="utf-8")
    assert machine.load_saved("m", pc.path) is None


def test_a_failed_measurement_falls_back(pc):
    llm = pc()
    llm.eval = lambda tokens: 1 / 0
    assert pc.tune(llm) == machine.estimate()
    assert not pc.path.exists() and any("測れない" in line for line in pc.log)


def test_deep_mode_reads_less_on_a_slow_pc(monkeypatch):
    from neuracpu.tasks import deep_qa

    monkeypatch.setattr(deep_qa.time, "time", lambda: 100.0)
    usual = deep_qa.readable_chars(100.0)
    assert deep_qa.readable_chars(100.0, tokens_per_second=68.0) == usual
    assert deep_qa.readable_chars(100.0, tokens_per_second=34.0) == usual // 2
    assert deep_qa.readable_chars(100.0, tokens_per_second=0.5) == deep_qa.MIN_CHARS


def test_cli_and_server_options(monkeypatch):
    from neuracpu import cli, search_server

    plain = cli.settings_from_args(cli.parse_args([]))
    assert (plain.threads, plain.batch_threads, plain.auto_tune, plain.measure_machine, plain.retune) == (None, None, True, True, False)
    assert "tune" not in plain.backend_options
    assert cli.settings_from_args(cli.parse_args(["--tune"])).retune is True
    assert cli.settings_from_args(cli.parse_args(["--no-tune"])).measure_machine is False
    monkeypatch.setattr(machine, "cpu_counts", lambda: (10, 12))
    assert search_server.parse_args([]).batch_threads is None  # 使う側が選ばない限り、今までどおり
    assert search_server.parse_args(["--batch-threads", "auto"]).batch_threads == 8
