"""他のアプリが使う入口（python -m neuracpu serve / ollama-register）のテスト。

ここで決めた引数・文言・出力の形は、使う側のアプリとの約束（SPEC.md「4.3」）。
"""

import json
import subprocess
from pathlib import Path

import pytest

from neuracpu import __main__ as entry
from neuracpu import ollama_register as reg
from neuracpu import search_server as server

# ------------------------------------------------------------------ serve の引数と索引の場所


def test_serve_puts_the_index_under_the_instance_and_settings(tmp_path):
    args = server.parse_args(["--instance", "my-app", "--data-dir", str(tmp_path)])
    cache = server.index_cache_path(args)
    profile_id = server.DEFAULT_SEARCH_PROFILE.cache_id
    assert cache == tmp_path / "search" / "my-app" / f"index.{profile_id}.npz"


def test_serve_defaults_to_neuracpu_data_folder():
    from neuracpu.paths import DATA_DIR

    cache = server.index_cache_path(server.parse_args([]))
    assert cache.parent == DATA_DIR / "search" / "default"


def test_different_settings_get_different_index_files(tmp_path):
    profile = tmp_path / "p.toml"
    profile.write_text("chunk_chars = 400\n", encoding="utf-8")
    base = ["--instance", "my-app", "--data-dir", str(tmp_path)]
    default = server.index_cache_path(server.parse_args(base))
    tuned = server.index_cache_path(server.parse_args([*base, "--profile", str(profile)]))
    assert default != tuned and default.parent == tuned.parent


def test_callers_cannot_name_the_index_file(tmp_path, capsys):
    """移行期間の --cache-file は消した。索引の場所は NeuraCPU が決める"""
    with pytest.raises(SystemExit):
        server.parse_args(["--cache-file", str(tmp_path / "index.npz")])
    assert "unrecognized arguments" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["MyApp", "-x", "a b", "../up", "x" * 41, ""])
def test_instance_names_are_safe_folder_names(name, capsys):
    with pytest.raises(SystemExit):
        server.parse_args(["--instance", name])
    assert "--instance" in capsys.readouterr().err


def test_refused_profile_uses_the_wording_callers_look_for(tmp_path, capsys):
    profile = tmp_path / "p.toml"
    profile.write_text("min_dense = 1.5\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        server.parse_args(["--profile", str(profile)])
    err = capsys.readouterr().err
    assert "error: 検索プロファイルを読み込めません: min_dense" in err


def test_missing_dependencies_are_named():
    found = {"numpy": object(), "psutil": object()}
    assert server.missing_dependencies(lambda name: found.get(name)) == ["llama_cpp"]


def test_server_stops_when_its_owner_ends():
    import threading

    checks = iter([True, True, False])
    stopped = threading.Event()
    thread = server.watch_owner(1234, stopped.set, interval=0.01, alive=lambda pid: next(checks))
    thread.join(timeout=2)
    assert stopped.is_set()


def test_owner_pid_is_read():
    assert server.parse_args(["--owner-pid", "4321"]).owner_pid == 4321
    assert server.parse_args([]).owner_pid is None


def test_serve_without_dependencies_says_to_run_uv_sync(monkeypatch, capsys):
    monkeypatch.setattr(server, "missing_dependencies", lambda **_: ["numpy"])
    with pytest.raises(SystemExit) as stop:
        server.main(["--instance", "my-app"])
    assert stop.value.code == 3
    err = capsys.readouterr().err
    assert server.MISSING_DEPENDENCY in err and "uv sync" in err


# ------------------------------------------------------------------ python -m neuracpu


def test_entry_runs_the_named_command(monkeypatch):
    calls = []
    fake = type("Module", (), {"main": staticmethod(lambda argv: calls.append(argv) or 0)})
    monkeypatch.setattr(entry.importlib, "import_module", lambda name: fake)
    assert entry.main(["serve", "--port", "18766"]) == 0
    assert calls == [["--port", "18766"]]


def test_entry_refuses_unknown_commands_instead_of_starting_the_cli(capsys):
    assert entry.main(["serv"]) == 2
    assert "不明なコマンド 'serv'" in capsys.readouterr().err


# ------------------------------------------------------------------ ollama-register


class Run:
    def __init__(self, returncode=0, stderr=""):
        self.returncode = returncode
        self.stderr = stderr
        self.calls = []

    def __call__(self, command, **kwargs):
        self.calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, self.returncode, "", self.stderr)


def register(tmp_path, names=(), gguf=None, run=None, name="neuracpu-qwen2.5-3b"):
    gguf = gguf if gguf is not None else tmp_path / "qwen.gguf"
    if gguf and not gguf.exists():
        gguf.write_text("")

    def resolve(key):
        if not gguf:
            raise FileNotFoundError(key)
        return gguf

    return reg.register(
        "qwen-3b",
        name,
        "http://127.0.0.1:11500",
        modelfile_dir=tmp_path / "ollama",
        fetch=lambda url: set(names),
        resolve=resolve,
        run=run or Run(),
    )


def test_registers_with_a_from_only_modelfile(tmp_path):
    run = Run()
    outcome = register(tmp_path, run=run)
    assert outcome["ok"] and outcome["status"] == reg.CREATED
    [(command, kwargs)] = run.calls
    assert command[:3] == ["ollama", "create", "neuracpu-qwen2.5-3b"]
    modelfile = Path(command[command.index("-f") + 1])
    # TEMPLATE・PARAMETER・SYSTEM は足さない（モデルの振る舞いを変えない）
    assert modelfile.read_text(encoding="utf-8") == f"FROM {(tmp_path / 'qwen.gguf').resolve().as_posix()}\n"
    assert kwargs["env"]["OLLAMA_HOST"] == "http://127.0.0.1:11500"


@pytest.mark.parametrize("present", ["neuracpu-qwen2.5-3b", "neuracpu-qwen2.5-3b:latest"])
def test_existing_model_is_left_alone(tmp_path, present):
    run = Run()
    outcome = register(tmp_path, names=[present], run=run)
    assert outcome["ok"] and outcome["status"] == reg.EXISTS and not run.calls


def test_unreachable_ollama(tmp_path):
    def fetch(url):
        raise OSError("refused")

    outcome = reg.register("qwen-3b", "x", "http://127.0.0.1:1", fetch=fetch, run=Run())
    assert not outcome["ok"] and outcome["status"] == reg.OLLAMA_UNAVAILABLE


def test_missing_gguf_is_not_downloaded(tmp_path):
    outcome = register(tmp_path, gguf=False)
    assert not outcome["ok"] and outcome["status"] == reg.MISSING_MODEL


def test_failed_create_reports_the_last_line(tmp_path):
    outcome = register(tmp_path, run=Run(1, "pulling\nError: bad file"))
    assert not outcome["ok"] and outcome["status"] == reg.FAILED
    assert "Error: bad file" in outcome["message"]


@pytest.mark.parametrize("name", ["-f", "a b", "x;y", ""])
def test_unsafe_names_are_refused(tmp_path, name):
    run = Run()
    outcome = register(tmp_path, name=name, run=run)
    assert outcome["status"] == reg.FAILED and not run.calls


def test_main_prints_one_json_line_and_exit_code(monkeypatch, capsys):
    monkeypatch.setattr(
        reg, "register", lambda *a: {"ok": False, "status": reg.MISSING_MODEL, "name": "x", "message": "m"}
    )
    assert reg.main(["--model", "qwen-3b", "--name", "x"]) == 1
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert json.loads(last)["status"] == reg.MISSING_MODEL


def test_batch_threads_are_opt_in(capsys):
    assert server.parse_args([]).batch_threads is None  # 使う側が選ばない限り、今までどおり
    assert server.parse_args(["--batch-threads", "8"]).batch_threads == 8
    with pytest.raises(SystemExit):
        server.parse_args(["--batch-threads", "0"])
    assert "--batch-threads" in capsys.readouterr().err
