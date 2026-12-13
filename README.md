# NeuraCPU Engine

CPU-only local assistant built on llama.cpp/llama-cpp-python. It combines local document and code search with optional Web retrieval, citations, and a small model router. GPU offload is explicitly disabled.

**Full specification (Japanese, with diagrams): [SPEC.md](SPEC.md)** — how the CLI, hybrid retrieval, Web search and the HTTP search server work, every option, the HTTP contract, stored files, privacy boundaries and benchmark results.

**PiCar-X integration and boundary plan: [INTEGRATION_PLAN.md](INTEGRATION_PLAN.md)** — the staged plan for separating generic search/model services from robot-specific dialogue and control.

![Architecture](assets/architecture.svg)

## Quick start (Windows / PowerShell)

```powershell
cd NeuraCPU
uv sync
uv run python main.py
```

The first run downloads the default model (`qwen-3b`, Qwen2.5-3B-Instruct Q4_K_M) and the BGE-M3 embedding model into `models/`. Downloads are pinned to a Hugging Face revision and checked against a SHA-256 (`uv run python scripts/download_models.py <key> --verify` checks local files). **The default `qwen-3b` is under the Qwen Research License (research and evaluation only; commercial use needs a license from Alibaba Cloud).** NeuraCPU does not redistribute GGUF files; see SPEC.md §4.5 for each model's version and license. `python cli.py` is equivalent to `python main.py`.

Useful options (see SPEC.md §4.1 for all of them):

```powershell
uv run python main.py --model qwen3-4b          # compare a newer 4B model
uv run python main.py --threads 8               # llama.cpp worker threads (not pinned to P-cores)
uv run python main.py --source <folder-or-file> # extra local source for this run only
uv run python main.py --project <repo>          # code-aware retrieval, tree view and /apply
```

## Switching and adding models

Models are looked up in a catalog, so a new model needs no code changes:

- `--model <key-or-gguf-path>`, or set `NEURACPU_MODEL` to change the default.
- `/model <key>` switches the model while the CLI is running; `/models` lists the catalog.
- Add models for this computer only in `models/catalog.json` (ignored by Git), e.g. a local GGUF, a Hugging Face GGUF with recommended sampling settings, or a model served by Ollama / `llama-server`:

```json
{
  "my-gguf":      {"path": "D:/models/new-model-Q4_K_M.gguf", "description": "new local model"},
  "ollama-qwen3": {"backend": "openai-compatible", "server_url": "http://127.0.0.1:11434/v1",
                   "server_model": "qwen3:4b", "description": "served by Ollama"}
}
```

The `openai-compatible` backend only connects to loopback addresses, so prompts with local documents never leave the machine. Inference backends (`neuracpu/llm/`), tasks (`neuracpu/tasks/`) and CLI commands (`neuracpu/commands.py`) are registries too; SPEC.md §4.5–4.6 explains how to add each one. `/help` lists the registered commands and tasks.

## Local information sources

`docs/` is the built-in knowledge folder and is indexed by default (it holds example documents, not project documentation). Add folders or supported files at runtime:

```text
/addsource <folder-or-file>
/sources
/reindex
/removesource 1
```

Registered paths persist in `docs/sources.json` on this computer and are ignored by Git. Changed, added and removed files are detected every 30 seconds and reindexed incrementally. Supported formats include text/Markdown, HTML/XML, PDF, DOCX, XLSX/XLSM, PPTX, CSV/TSV and common source/configuration files (up to 2 MiB each). OCR is not included.

## Web retrieval (opt-in)

```powershell
$env:BRAVE_SEARCH_API_KEY = "your-key"
uv run python main.py --web
```

`--web` searches automatically for time-sensitive questions; `/web <question>` always searches. Only the search terms are sent to Brave Search; local file contents and retrieved snippets never leave the machine.

## Optional components

```powershell
# CPU cross-encoder reranker (adds a 571 MB INT8 ONNX model, downloaded on first use)
uv sync --extra rerank
uv run python main.py --reranker

# BitNet.cpp backend (build BitNet.cpp separately and prepare an I2_S model)
uv run python main.py --backend bitnet --bitnet-root <BitNet folder> --bitnet-model <ggml-model-i2_s.gguf>
```

`NEURACPU_BITNET_ROOT` and `NEURACPU_BITNET_MODEL` can replace the two BitNet paths.

## HTTP search server (for other apps)

`python -m neuracpu serve` exposes local document search and Web search on `127.0.0.1` without loading an LLM; the calling app writes the answer. Callers only need to know where NeuraCPU is; they do not use `.venv` or `search_server.py` directly. The launch arguments, output messages and HTTP shape are a contract with callers (SPEC.md §4.3).

```powershell
uv run --project <NeuraCPU folder> --no-sync python -X utf8 -m neuracpu serve --port 18765 --instance <caller-name> --source <docs>
```

- `--profile <file.toml>` sets chunking and relevance thresholds per collection (example: `docs/search_profile.example.toml`). Without it the defaults are used.
- The index is stored in `<data-dir>/search/<instance>/index.<profile id>.npz` (`--data-dir` defaults to `data/`, ignored by Git), so callers never name index files.
- `--owner-pid <pid>` stops the server about 2 seconds after the caller exits. On Windows, stop it with the whole process tree (`taskkill /PID <uv pid> /T /F`).

Register a catalog model with Ollama under a logical name (no download; prints one JSON line):

```powershell
uv run --project <NeuraCPU folder> --no-sync python -X utf8 -m neuracpu ollama-register --model qwen-3b --name neuracpu-qwen2.5-3b
```

The older launch (`.\.venv\Scripts\python.exe search_server.py --cache-file <index.npz> ...`) still works during the migration and will be removed once callers no longer use it.

- `GET /health` -> `{"ok": true, "api": "1.1", "features": ["profile", "serve"], "profile": "<id>", "chunks": 25, "sources": [...], "web": "wikipedia", "index_seconds": 3.1}`
- `POST /search {"kind": "local" | "web", "query": "...", "max_chars": 700, "top_k": 3}` -> `{"ok": true, "provider": "local", "results": [{"title", "source", "locator", "url", "text"}], "ms": 12.3}`

## Repository layout

| Path | Contents |
|---|---|
| `main.py`, `cli.py`, `search_server.py` | Entry points |
| `neuracpu/` | Engine package: CLI and commands, session, router, evidence, prompts, retrieval, extraction, Web search, model catalog, search server |
| `neuracpu/llm/` | Inference backends (`llama.cpp`, `bitnet`, `openai-compatible`) |
| `neuracpu/tasks/` | Tasks; the default is grounded Q&A with citations (`grounded_qa`) |
| `scripts/` | Evaluation, benchmarks, model download, diagram generation |
| `experiments/` | Early prototypes kept for reference (not used by the CLI) |
| `docs/` | Built-in example knowledge and the example evaluation set |
| `tests/` | `uv run pytest` |
| `assets/` | Diagrams used by SPEC.md |

## Evaluation

```powershell
uv run python scripts/retrieval_eval.py --source docs --gold docs/rag_eval.example.jsonl --k 5
uv run python scripts/rag_eval.py --source docs --gold docs/rag_eval.example.jsonl --model qwen-3b
uv run python scripts/benchmark_models.py --models qwen-3b,qwen3-4b --threads 1,2,4,6,8,12
```

Results and findings (speed vs. Ollama, retrieval variants, answer accuracy) are summarized in SPEC.md §7.

## Local state

GGUF files, reranker files, NumPy indexes, registered local paths and generated benchmark results are ignored by Git. Index files contain absolute file paths, so do not share them. Web search is the only feature that sends a user-entered query outside the machine.
