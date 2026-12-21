"""Compare local CPU model/thread configurations and write reproducible JSON results."""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

# scripts/ から直接実行しても neuracpu パッケージ（リポジトリ直下）を読めるようにする
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llama_cpp import Llama

try:
    from llama_cpp.llama_speculative import LlamaPromptLookupDecoding
except ImportError:
    LlamaPromptLookupDecoding = None

import psutil

from neuracpu.bitnet_server import BitNetServerClient  # noqa: E402
from neuracpu.model_manager import MODEL_CATALOG, get_model_path  # noqa: E402

PROMPTS = [
    ("ja_reasoning", "リンゴ5個を1個120円、バナナ3本を1本80円で買い、1000円払いました。おつりを式とともに答えてください。", ["160"]),
    ("ja_knowledge", "水は標準大気圧で何度で沸騰しますか。摂氏で簡潔に答えてください。", ["100"]),
    ("ja_code", "Pythonで文字列を逆順にする関数を一行で示してください。", ["[::-1]"]),
]


class ProcessMonitor:
    def __init__(self, pid=None):
        self.process = psutil.Process(pid) if pid else psutil.Process()
        self.stop_event = threading.Event()
        self.peak_rss = self.process.memory_info().rss
        self.max_cpu = 0.0
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        self.process.cpu_percent(interval=None)
        while not self.stop_event.wait(0.1):
            try:
                self.peak_rss = max(self.peak_rss, self.process.memory_info().rss)
                self.max_cpu = max(self.max_cpu, self.process.cpu_percent(interval=None))
            except (psutil.Error, OSError):
                break

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop_event.set()
        self.thread.join(timeout=1)
        try:
            self.peak_rss = max(self.peak_rss, self.process.memory_info().rss)
            self.max_cpu = max(self.max_cpu, self.process.cpu_percent(interval=None))
        except (psutil.Error, OSError):
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default="qwen-3b,qwen3-4b", help="モデルキーのカンマ区切り")
    parser.add_argument("--threads", default="1,2,4,6,8,12", help="スレッド数のカンマ区切り")
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--speculative", action="store_true", help="Prompt Lookupを有効にして比較")
    parser.add_argument("--bitnet-root", help="任意: ビルド済みBitNet.cppを同じ評価セットに加える")
    parser.add_argument("--bitnet-model", help="BitNet I2_S GGUFパス")
    parser.add_argument("--bitnet-port", type=int, default=18100)
    parser.add_argument("--no-download", action="store_true", help="未取得モデルはスキップ")
    parser.add_argument("--output", default="docs/model_benchmark_results.json")
    args = parser.parse_args()
    models = [item.strip() for item in args.models.split(",") if item.strip()]
    thread_counts = [int(item) for item in args.threads.split(",") if item.strip()]
    unknown = set(models) - set(MODEL_CATALOG)
    if unknown:
        parser.error(f"未登録モデルキー: {sorted(unknown)}")

    records: List[Dict[str, Any]] = []
    for model_key in models:
        try:
            model_path = get_model_path(model_key, auto_download=not args.no_download)
        except Exception as exc:
            print(f"[Skip] {model_key}: {exc}")
            continue
        for thread_count in thread_counts:
            draft = LlamaPromptLookupDecoding(max_ngram_size=2, num_pred_tokens=4) if args.speculative and LlamaPromptLookupDecoding else None
            kwargs = {"model_path": str(model_path), "n_threads": thread_count, "n_threads_batch": thread_count, "n_ctx": args.context,
                      "n_batch": 256, "n_ubatch": 128, "n_gpu_layers": 0, "verbose": False}
            if draft:
                kwargs["draft_model"] = draft
                kwargs["logits_all"] = True
            started = time.perf_counter()
            llm = Llama(**kwargs)
            load_seconds = time.perf_counter() - started
            with ProcessMonitor() as monitor:
                rss_after_load_mb = psutil.Process().memory_info().rss / (1024 * 1024)
                for case_name, prompt, expected in PROMPTS:
                    t0 = time.perf_counter()
                    first_token = None
                    output = ""
                    stream = llm.create_chat_completion(
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=args.max_tokens, temperature=0.1, stream=True)
                    for chunk in stream:
                        text = chunk["choices"][0].get("delta", {}).get("content", "")
                        if text:
                            if first_token is None:
                                first_token = time.perf_counter()
                            output += text
                    end = time.perf_counter()
                    ttft = first_token - t0 if first_token else end - t0
                    decode = max(0.0, end - t0 - ttft)
                    tokens = len(llm.tokenize(output.encode("utf-8"), add_bos=False))
                    record = {
                        "model": model_key, "model_path": str(model_path), "threads": thread_count,
                        "speculative": bool(draft), "case": case_name, "load_seconds": round(load_seconds, 3),
                        "ttft_seconds": round(ttft, 3), "tokens": tokens,
                        "tokens_per_second": round(tokens / decode, 3) if decode else 0,
                        "expected_match": any(value.casefold() in output.casefold() for value in expected),
                        "rss_after_load_mb": round(rss_after_load_mb, 1),
                        "peak_rss_mb": round(monitor.peak_rss / (1024 * 1024), 1),
                        "max_cpu_percent": round(monitor.max_cpu, 1),
                        "output": output,
                    }
                    records.append(record)
                    print(f"{model_key:12} t={thread_count:2} {case_name:14} {record['tokens_per_second']:6.2f} tok/s TTFT={ttft:.2f}s RSS={record['peak_rss_mb']:.0f}MB match={record['expected_match']}")
            if hasattr(llm, "close"):
                llm.close()
    if args.bitnet_root:
        if not args.bitnet_model:
            parser.error("--bitnet-rootを指定した場合 --bitnet-model も指定してください")
        for thread_count in thread_counts:
            started = time.perf_counter()
            client = BitNetServerClient(args.bitnet_root, args.bitnet_model, thread_count,
                                        args.context, args.bitnet_port + thread_count)
            load_seconds = time.perf_counter() - started
            try:
                with ProcessMonitor(client.process.pid) as monitor:
                    rss_after_load_mb = monitor.process.memory_info().rss / (1024 * 1024)
                    for case_name, prompt, expected in PROMPTS:
                        t0 = time.perf_counter()
                        first_token = None
                        output = ""
                        for chunk in client.create_chat_completion(
                                messages=[{"role": "user", "content": prompt}],
                                max_tokens=args.max_tokens, temperature=0.1, stream=True):
                            text = chunk["choices"][0].get("delta", {}).get("content", "")
                            if text:
                                if first_token is None:
                                    first_token = time.perf_counter()
                                output += text
                        end = time.perf_counter()
                        ttft = first_token - t0 if first_token else end - t0
                        decode = max(0.0, end - t0 - ttft)
                        try:
                            tokens = len(client.tokenize(output.encode("utf-8"), add_bos=False))
                        except Exception:
                            tokens = max(1, len(output) // 2)
                        record = {
                            "model": "BitNet-b1.58-2B-4T", "model_path": args.bitnet_model,
                            "threads": thread_count, "speculative": False, "case": case_name,
                            "load_seconds": round(load_seconds, 3), "ttft_seconds": round(ttft, 3),
                            "tokens": tokens, "tokens_per_second": round(tokens / decode, 3) if decode else 0,
                            "expected_match": any(value.casefold() in output.casefold() for value in expected),
                            "rss_after_load_mb": round(rss_after_load_mb, 1),
                            "peak_rss_mb": round(monitor.peak_rss / (1024 * 1024), 1),
                            "max_cpu_percent": round(monitor.max_cpu, 1), "output": output,
                        }
                        records.append(record)
                        print(f"BitNet       t={thread_count:2} {case_name:14} {record['tokens_per_second']:6.2f} tok/s TTFT={ttft:.2f}s RSS={record['peak_rss_mb']:.0f}MB match={record['expected_match']}")
            finally:
                client.close()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps({"created_at": datetime.now(timezone.utc).isoformat(),
                                       "results": records}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Saved] {output_path.resolve()}")


if __name__ == "__main__":
    main()
