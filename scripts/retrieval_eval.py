"""Evaluate retrieval against a hand-labeled JSONL set; this does not call the LLM."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable

# scripts/ から直接実行しても neuracpu パッケージ（リポジトリ直下）を読めるようにする
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neuracpu.rag_engine import LocalRAGEngine  # noqa: E402
from neuracpu.search_profile import DEFAULT_RERANKER, RERANKER_KEYS  # noqa: E402


def _relevance(item: Dict[str, Any], result: Dict[str, Any]) -> bool:
    gold = {str(value).replace("\\", "/").casefold() for value in item.get("relevant_sources", [])}
    candidates = {str(result.get(key, "")).replace("\\", "/").casefold() for key in ("source", "path", "locator")}
    return any(value and any(value in candidate for candidate in candidates) for value in gold)


def evaluate(engine: LocalRAGEngine, records: Iterable[Dict[str, Any]], k: int = 5) -> Dict[str, Any]:
    totals = {"recall_at_k": 0.0, "reciprocal_rank": 0.0, "ndcg_at_k": 0.0,
              "retrieval_ms": 0.0, "queries": 0}
    rows = []
    for item in records:
        query = str(item["query"])
        gold = [str(value) for value in item.get("relevant_sources", [])]
        if not gold:
            continue
        started = time.perf_counter()
        raw_results = engine.search(query, top_k=k * 2, candidate_k=max(40, k * 8))
        retrieval_ms = (time.perf_counter() - started) * 1000
        results = []
        seen_sources = set()
        for result in raw_results:
            source = result["source"].casefold()
            if source not in seen_sources:
                results.append(result)
                seen_sources.add(source)
            if len(results) == k:
                break
        relevant = [_relevance(item, result) for result in results]
        matched_gold = {source.casefold() for source in gold
                        if any(source.replace("\\", "/").casefold() in
                               str(result.get(key, "")).replace("\\", "/").casefold()
                               for result, hit in zip(results, relevant) if hit
                               for key in ("source", "path", "locator"))}
        hits = sum(relevant)
        recall = min(1.0, len(matched_gold) / len(gold))
        rr = 1.0 / (relevant.index(True) + 1) if True in relevant else 0.0
        dcg = sum((1.0 / math.log2(rank + 2)) for rank, hit in enumerate(relevant) if hit)
        ideal_hits = min(k, len(gold))
        idcg = sum(1.0 / math.log2(rank + 2) for rank in range(ideal_hits))
        ndcg = dcg / idcg if idcg else 0.0
        rows.append({"query": query, "recall_at_k": recall, "reciprocal_rank": rr,
                     "ndcg_at_k": ndcg, "top_sources": [result["source"] for result in results]})
        totals["recall_at_k"] += recall
        totals["reciprocal_rank"] += rr
        totals["ndcg_at_k"] += ndcg
        totals["retrieval_ms"] += retrieval_ms
        totals["queries"] += 1
    count = totals["queries"] or 1
    for name in ("recall_at_k", "reciprocal_rank", "ndcg_at_k", "retrieval_ms"):
        totals[name] /= count
    totals["k"] = k
    totals["details"] = rows
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", required=True, help="索引対象のローカルファイル/フォルダ")
    parser.add_argument("--gold", required=True, help="query と relevant_sources を持つUTF-8 JSONL")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--no-dense", action="store_true")
    parser.add_argument("--reranker", action="store_true")
    parser.add_argument("--reranker-model", default=DEFAULT_RERANKER, choices=RERANKER_KEYS)
    parser.add_argument("--dense-threshold", type=float, default=0.27)
    parser.add_argument("--cache", default=".neuracpu_eval_cache.npz")
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.gold).read_text(encoding="utf-8").splitlines() if line.strip()]
    engine = LocalRAGEngine(enable_dense=not args.no_dense, cache_file=args.cache,
                            reranker_model_key=args.reranker_model if args.reranker else None,
                            dense_min_score=args.dense_threshold)
    engine.index_roots(args.source)
    result = evaluate(engine, rows, args.k)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
