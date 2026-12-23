# NeuraCPU Engine

CPU-only local assistant built on llama.cpp/llama-cpp-python. It combines local document and code search with optional Web retrieval, citations, and a small model router. GPU offload is explicitly disabled.

**Full specification (Japanese, with diagrams): [SPEC.md](SPEC.md)** — how the CLI, hybrid retrieval, Web search and the HTTP search server work, every option, the HTTP contract, stored files, privacy boundaries and benchmark results.

![Architecture](assets/architecture.svg)

## Quick start (Windows / PowerShell)

```powershell
cd NeuraCPU
uv sync --extra rerank   # recommended; plain `uv sync` also works (slower answers)
uv run python main.py
```

The first start on a PC also measures the best thread counts for it (once, under 30 seconds) and saves them in `data/machine.json`; moving to another PC or model measures again. `--tune` repeats the measurement, `--no-tune` skips it.

The first run downloads the default model (`qwen-3b`, Qwen2.5-3B-Instruct Q4_K_M) and the BGE-M3 embedding model into `models/`. Downloads are pinned to a Hugging Face revision and checked against a SHA-256 (`uv run python scripts/download_models.py <key> --verify` checks local files). **The default `qwen-3b` is under the Qwen Research License (research and evaluation only; commercial use needs a license from Alibaba Cloud).** NeuraCPU does not redistribute GGUF files; see SPEC.md §4.5 for each model's version and license.

Useful options (see SPEC.md §4.1 for all of them):

```powershell
uv run python main.py --model qwen3-4b          # compare a newer 4B model
uv run python main.py --threads 4 --batch-threads 8   # set the thread counts yourself instead of tuning
uv run python main.py --speculative             # Prompt Lookup: faster for copy-heavy code edits, slower for questions, +2.3 GB RAM
uv run python main.py --source <folder-or-file> # extra local source for this run only
uv run python main.py --project <repo>          # code-aware retrieval, tree view and /apply
```

## Questions that need several sources

Questions that compare, add up or ask for several things switch to a slower "deep" mode; `/deep <question>` forces it. Plain code gathers local documents (and Web pages with `--web`), follows names from one document to the next, drops outdated versions and checks conflicting numbers and arithmetic, so a small model only reads a short brief. It aims to finish within 30 seconds on a CPU. Other apps can request the same brief, without any LLM, through the HTTP search API (`"kind": "combine"`). SPEC.md §3.8 has the details, §7.2 the measurements.

```powershell
uv run python main.py --deep-model <key>        # optional: a larger model for deep mode only
```

With the optional reranker installed (`uv sync --extra rerank`), Japanese questions in deep mode read only the sentences that fit the question, which leaves time for a better model. Qwen3.5 4B works well there; add a local GGUF of it to `models/catalog.json` and pass its key to `--deep-model`. Only one model is in memory at a time: the CLI swaps them when a question needs the other one, which adds a few seconds. Its very first use takes about 20 seconds longer.

After 5 minutes without input the CLI releases all its models and loads them again for the next question; `--unload-after <minutes>` changes that, and `0` keeps them loaded.

```json
{
  "qwen3.5-4b": {"path": "D:/models/Qwen3.5-4B-Q4_K_M.gguf", "description": "for deep mode",
                 "thinking": false, "deep_memo": "by_question"}
}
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
                   "server_model": "qwen3:4b", "generation": {"reasoning_effort": "none"},
                   "description": "served by Ollama, hidden reasoning turned off"}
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

`--web` searches automatically for time-sensitive questions; `/web <question>` always searches. Only the search terms are sent to Brave Search; local file contents and retrieved snippets never leave the machine. Deep mode with `--web` also works without a key: it uses Japanese Wikipedia (when there is no Brave key), and weather, exchange-rate and Hatena Bookmark sources when the question calls for them.

## Optional components

```powershell
# Reranker: reorders the passages so the LLM reads only a short brief (a small Japanese-only model, 44 MB, downloaded on first use).
# Once installed the CLI uses it for Japanese questions; --no-reranker turns it off.
uv sync --extra rerank

# BitNet.cpp backend (build BitNet.cpp separately and prepare an I2_S model)
uv run python main.py --backend bitnet --bitnet-root <BitNet folder> --bitnet-model <ggml-model-i2_s.gguf>
```

`NEURACPU_BITNET_ROOT` and `NEURACPU_BITNET_MODEL` can replace the two BitNet paths.

## HTTP search server (for other apps)

`python -m neuracpu serve` exposes local document search and Web search on `127.0.0.1` without loading an LLM; the calling app writes the answer. Callers only need to know where NeuraCPU is; they do not use `.venv` or NeuraCPU's modules directly. The launch arguments, output messages and HTTP shape are a contract with callers (SPEC.md §4.3).

```powershell
uv run --project <NeuraCPU folder> --no-sync python -X utf8 -m neuracpu serve --port 18765 --instance <caller-name> --source <docs>
```

- `--profile <file.toml>` sets chunking and relevance thresholds per collection (example: `docs/search_profile.example.toml`). Without it the defaults are used. Setting `min_rerank` (about `-3.0`) lets the optional reranker decide whether the documents contain an answer: far fewer false matches, at the cost of about 840 MB of RAM and 0.8 s per search (needs `uv sync --extra rerank`; downloads about 571 MB on first use). `reranker = "japanese-xsmall"` with `min_rerank = -2.0` uses a small Japanese-only model instead (about 44 MB, 164 MB of RAM, 0.06 s per search), and `rerank_order = true` also reorders the top 24 candidates (about 0.5 s more).
- The index is stored in `<data-dir>/search/<instance>/index.<profile id>.npz` (`--data-dir` defaults to `data/`, ignored by Git), so callers never name index files.
- `--batch-threads <n>` limits the threads used for embedding (default: all logical CPUs). `auto` uses about 2/3 of them, which keeps nearly the same speed with lower CPU usage; the vectors do not change.
- `--verifier mdeberta-nli` enables `POST /verify` (needs `uv sync --extra rerank`; downloads about 339 MB on first use, MIT license; uses about 600–850 MB more RAM). Without it nothing is loaded.
- `--owner-pid <pid>` stops the server about 2 seconds after the caller exits. On Windows, stop it with the whole process tree (`taskkill /PID <uv pid> /T /F`).

Register a catalog model with Ollama under a logical name (no download; prints one JSON line):

```powershell
uv run --project <NeuraCPU folder> --no-sync python -X utf8 -m neuracpu ollama-register --model qwen-3b --name neuracpu-qwen2.5-3b
```

- `GET /health` -> `{"ok": true, "api": "1.4", "features": ["profile", "serve", "heading", "rerank", "rerank_models", "web_sources", "combine", "embed", "web_score", "verify"], "profile": "<id>", "embedding_id": "<id>", "verifier_id": "<id>", "chunks": 25, "sources": [...], "web": "wikipedia", "web_sources": ["weather", "exchange", "wikipedia", "hatena"], "index_seconds": 3.1}`
- `POST /search {"kind": "local" | "web", "query": "...", "max_chars": 700, "top_k": 3}` -> `{"ok": true, "provider": "local", "results": [{"title", "source", "locator", "url", "text"}], "ms": 12.3}`. Local results also carry scores and the nearest `heading` / `heading_id`. For `"web"`, an optional `min_dense` (about `0.55` for Wikipedia) drops articles that are far from the question.
- For `"web"`, an optional `"web_sources": ["weather", "exchange", "wikipedia", "hatena"]` searches several sources without an API key: Japanese weather forecasts (JMA), daily exchange rates (Frankfurter), Wikipedia and Japanese news/blog articles (Hatena Bookmark). Sources that could not answer are listed in `skipped` with the reason. Without it, Web search works as before. See SPEC.md for the terms and limits of each source.
- `POST /embed {"texts": ["...", ...]}` -> `{"ok": true, "embedding_id": "<id>", "dimensions": 1024, "vectors": [[...], ...], "ms": 46.0}` (up to 64 texts of 1000 characters, normalized vectors). Store `embedding_id` with saved vectors and rebuild them when it changes.
- `POST /verify {"claims": ["...", ...], "evidence": ["...", ...]}` -> `{"ok": true, "verifier_id": "<id>", "results": [{"supported": 0.91, "contradicted": 0.03, "evidence_index": 1}, ...]}` (only when `verify` is in `features`; up to 16 claims and 8 evidence passages of 4000 characters in total). It scores whether each claim follows from the evidence. It reliably flags claims that add things the evidence does not say, but often misses wrong numbers, negations and swapped roles, so check numbers yourself. See SPEC.md §4.3.

## Repository layout

| Path | Contents |
|---|---|
| `main.py` | CLI entry point (the search server starts with `python -m neuracpu serve`) |
| `neuracpu/` | Engine package: CLI and commands, session, router, evidence, prompts, retrieval, extraction, Web search, model catalog, search server |
| `neuracpu/llm/` | Inference backends (`llama.cpp`, `bitnet`, `openai-compatible`) |
| `neuracpu/tasks/` | Tasks; the default is grounded Q&A with citations (`grounded_qa`) |
| `scripts/` | Evaluation, benchmarks, model download, diagram generation |
| `docs/` | Built-in example knowledge and the example evaluation set |
| `tests/` | `uv run pytest` |
| `assets/` | Diagrams used by SPEC.md |

## Evaluation

```powershell
uv run python scripts/retrieval_eval.py --source docs --gold docs/rag_eval.example.jsonl --k 5
uv run python scripts/bench_qa.py --variants neuracpu_cli
uv run python scripts/benchmark_models.py --models qwen-3b,qwen3-4b --threads 1,2,4,6,8,12
```

Results and findings (speed vs. Ollama, retrieval variants, answer accuracy) are summarized in SPEC.md §7.

## Local state

GGUF files, reranker files, NumPy indexes, registered local paths and generated benchmark results are ignored by Git. Index files contain absolute file paths, so do not share them. Web search is the only feature that sends a user-entered query outside the machine.
