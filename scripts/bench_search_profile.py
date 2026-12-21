"""検索サーバーの設定（検索プロファイル）ごとに、/search と同じ処理で検索の当たりを測る。LLM は使わない。

NeuraCPU の既定の検索プロファイルを決めるための評価。資料は NeuraCPU 自身の文書
（README.md・SPEC.md・docs/ の例の資料）を、決まった版（--corpus-rev）から取り出して使う。
文書が後で変わっても、同じ質問と同じ資料で測り直せる。

    uv run python scripts/bench_search_profile.py
    uv run python scripts/bench_search_profile.py --chunks 250:60,400:100 --output data/bench/profile.json
    uv run python scripts/bench_search_profile.py --source <資料> --gold <質問.jsonl> --corpus-rev ""

質問（scripts/search_qa.jsonl）は1行1問で、retrieval_eval.py と同じ形に split を足したもの:
- query、relevant_sources（出てほしいファイル名）、expected_contains（根拠に入ってほしい語。どれか1つ）
- expected_contains が空の質問は資料に答えがない。検索サーバーが「答えなし」（空の結果）を返せば正解
- split: tune（しきい値を選ぶのに使う）か heldout（選んだ値を確かめるだけ）

測るもの（チャンクの切り方ごと）:
- recall: 答えのある質問で、/search の上位 top_k 件に relevant_sources のファイルが入った数
- evidence: 答えのある質問で、/search が返す根拠（max_chars 字）に期待する語が入った数。しきい値に関係しない
- found: しきい値で「答えあり」と判定され、かつ根拠に期待する語が入った数
- abstained: 答えのない質問で「答えなし」と判定した数
しきい値（min_dense・min_sparse・strong_dense）は、索引を作り直さずに、記録した最上位の
類似度と語の一致の強さから格子で選ぶ。
--reranker を付けると、上位の箇所を reranker で採点し、プロファイルの min_rerank の値ごとの found と
abstained も出す（約 840 MB のメモリと、1問 約 0.8 秒が余分にかかる）。
索引の大きさは、埋め込み（メモリに載る float32 の行列）と保存した索引ファイルの MB で記録する。
--chunks の各項目に :align を付けると、チャンクを文（行）の頭から始める（プロファイルの chunk_align）。tune で found と abstained の割合の和が最大の組を選び、
同じ点なら今の既定値に近い組を選ぶ。heldout の数字は選んだ値の確認に使う。
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
import subprocess
import sys
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neuracpu.passages import select_evidence
from neuracpu.search_profile import DEFAULT_RERANKER, DEFAULT_SEARCH_PROFILE, RERANKER_KEYS, SearchProfile

# 質問を書いた時の NeuraCPU の文書の版。質問を書き直した時だけ変える
CORPUS_REV = "f47e3db"
CORPUS_FILES = ("README.md", "SPEC.md")
CORPUS_DIRS = ("docs",)
DEFAULT_CHUNKS = "200:50,250:60,300:75,400:100,500:120,700:100"

# 比べるための埋め込みモデル（組み込みの一覧には無いもの）。--embedding-model で選ぶ。
# 取得は版を固定し、SHA-256 は Hugging Face の値と同じ（2026-12-14 に確認）
CANDIDATE_EMBEDDINGS = {
    "bge-m3-q8": {
        "repo_id": "gpustack/bge-m3-GGUF",
        "filename": "bge-m3-Q8_0.gguf",
        "revision": "2d48f1737679ad900d5c26c5aad5410e9c70fdca",
        "sha256": "950f4a8e5e19477a6d3c26d2f162233c20002c601f75e4b002e3239997821167",
        "size": 634553760,
        "is_embedding": True,
        "license": "mit",
    },
    "qwen3-embedding-0.6b": {
        "repo_id": "Qwen/Qwen3-Embedding-0.6B-GGUF",
        "filename": "Qwen3-Embedding-0.6B-Q8_0.gguf",
        "revision": "370f27d7550e0def9b39c1f16d3fbaa13aa67728",
        "sha256": "06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439",
        "size": 639150592,
        "is_embedding": True,
        "license": "apache-2.0",
        # モデルの説明にある既定の指示（質問の側だけに付ける）
        "query_prefix": "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
    },
}

# ruri-v3（cl-nagoya、日本語専用、Apache-2.0）。GGUF は第三者の変換（取得元にライセンスの表記なし）で、
# 区切り方を WordPiece として持つため、元のモデルの tokenizer.json で区切る（3つの大きさで同じファイル）。
# 元の tokenizer で区切ると、モデルの説明の類似度の例と 0.002 以内で合う（2026-12-19 に確認）
RURI_TOKENIZER = {
    "repo_id": "cl-nagoya/ruri-v3-130m",
    "filename": "tokenizer.json",
    "revision": "e3114c6ee10dbab8b4b235fbc6dcf9dd4d5ac1a6",
    "sha256": "0a94ac9a0a02c067bdef25b72ae9f4ee33f48f552e55988d444f6d25eeb1d062",
    "size": 6724873,
}
for _size, _revision, _sha256, _bytes in (
    ("70m", "1d518cd5bbfe7423f3d36a3f6b26f8ce59df5bdd",
     "ec58ad8676d448e91762ca04e08e6df4376221f2661f453d70fa83485b1672f9", 76860704),
    ("130m", "693d3a26a97d5b24e3afc8524a2a36c76f32f078",
     "f4662343893ce96e75909f77f71b0ee3b0dc5dda66b4dc87c9652e6e213b2439", 142912384),
    ("310m", "501804dbdf7e69579ba7876468d9c0e17d209d07",
     "d3b42af9d13bef1f7c3fac192bf016223728642e97c40488fd7f0a5db0a779f3", 336846816),
):
    CANDIDATE_EMBEDDINGS[f"ruri-v3-{_size}"] = {
        "repo_id": f"keisuke-miyako/ruri-v3-{_size}-gguf-q8_0",
        "filename": f"ruri-v3-{_size}-Q8_0.gguf",
        "revision": _revision,
        "sha256": _sha256,
        "size": _bytes,
        "is_embedding": True,
        "base_model": f"cl-nagoya/ruri-v3-{_size}",
        "base_license": "apache-2.0",
        "tokenizer": RURI_TOKENIZER,
        "query_prefix": "検索クエリ: ",
        "document_prefix": "検索文書: ",
    }


@dataclass(frozen=True)
class Thresholds:
    min_dense: float
    min_sparse: float
    strong_dense: float

    def accepts(self, dense: float, sparse: float) -> bool:
        """search_profile.is_relevant と同じ判定"""
        return dense >= self.strong_dense or (dense >= self.min_dense and sparse >= self.min_sparse)


CURRENT = Thresholds(
    DEFAULT_SEARCH_PROFILE.min_dense,
    DEFAULT_SEARCH_PROFILE.min_sparse,
    DEFAULT_SEARCH_PROFILE.strong_dense,
)


def frange(start: float, stop: float, step: float) -> list[float]:
    count = round((stop - start) / step)
    return [round(start + i * step, 4) for i in range(count + 1)]


# 類似度の尺度はモデルで違う（ruri-v3 は関係のない文どうしでも 0.7 前後）。どのモデルでも選べる幅にしている
GRID = {
    "min_dense": frange(0.40, 0.92, 0.02),
    "min_sparse": frange(5.0, 16.0, 1.0),
    "strong_dense": frange(0.55, 0.95, 0.01),
}


RERANK_GRID = frange(-6.0, 2.0, 0.5)


def load_gold(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            row.setdefault("split", "tune")
            row.setdefault("expected_contains", [])
            rows.append(row)
    return rows


def contains_any(text: str, terms: Iterable[str]) -> bool:
    folded = text.casefold()
    return any(str(term).casefold() in folded for term in terms)


def summarize(rows: Sequence[dict], thresholds: Thresholds) -> dict:
    """1つのしきい値の組での成績。rows は measure() の結果（dense・sparse・hit を持つ）"""
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    found = sum(1 for r in answerable if r["hit"] and thresholds.accepts(r["dense"], r["sparse"]))
    abstained = sum(1 for r in unanswerable if not thresholds.accepts(r["dense"], r["sparse"]))
    score = (found / len(answerable) if answerable else 0.0) + (
        abstained / len(unanswerable) if unanswerable else 0.0
    )
    return {
        "found": f"{found}/{len(answerable)}",
        "abstained": f"{abstained}/{len(unanswerable)}",
        "evidence": f"{sum(r['hit'] for r in answerable)}/{len(answerable)}",
        "recall": f"{sum(r.get('recall', False) for r in answerable)}/{len(answerable)}",
        "score": round(score, 4),
    }


def distance(thresholds: Thresholds, base: Thresholds = CURRENT) -> float:
    """今の既定値からの離れ方（語の一致は尺度が違うので 1/20 にする）"""
    return (
        abs(thresholds.min_dense - base.min_dense)
        + abs(thresholds.strong_dense - base.strong_dense)
        + abs(thresholds.min_sparse - base.min_sparse) / 20
    )


def best_thresholds(rows: Sequence[dict], grid: dict[str, list[float]] = GRID) -> Thresholds:
    best, best_key = CURRENT, None
    for min_dense, min_sparse, strong_dense in itertools.product(
        grid["min_dense"], grid["min_sparse"], grid["strong_dense"]
    ):
        if strong_dense < min_dense:
            continue
        candidate = Thresholds(min_dense, min_sparse, strong_dense)
        key = (summarize(rows, candidate)["score"], -distance(candidate))
        if best_key is None or key > best_key:
            best, best_key = candidate, key
    return best


def split_rows(rows: Sequence[dict], split: str) -> list[dict]:
    return [r for r in rows if r["split"] == split]


def report_for(rows: Sequence[dict], grid: dict[str, list[float]] = GRID) -> dict:
    chosen = best_thresholds(split_rows(rows, "tune"), grid)
    return {
        "current": {
            "thresholds": CURRENT.__dict__,
            **{s: summarize(split_rows(rows, s), CURRENT) for s in ("tune", "heldout")},
        },
        "chosen": {
            "thresholds": chosen.__dict__,
            **{s: summarize(split_rows(rows, s), chosen) for s in ("tune", "heldout")},
        },
    }


def rerank_report(rows: Sequence[dict], grid: Sequence[float] = RERANK_GRID) -> dict:
    """reranker の点数だけで「答えあり」を決めた時の、min_rerank の値ごとの成績"""
    scored = [{**r, "dense": r["rerank"]} for r in rows]
    return {
        str(value): {
            split: summarize(split_rows(scored, split), Thresholds(math.inf, math.inf, value))
            for split in ("tune", "heldout")
        }
        for value in grid
    }


def materialize_corpus(rev: str, out_dir: Path) -> list[Path]:
    """決まった版の NeuraCPU の文書を out_dir に書き出す（作業中の変更の影響を受けない）"""
    target = out_dir / rev
    names = list(CORPUS_FILES)
    for folder in CORPUS_DIRS:
        listed = subprocess.run(
            ["git", "-C", str(ROOT), "ls-tree", "--name-only", f"{rev}:{folder}"],
            capture_output=True, text=True, check=True,
        ).stdout.split()
        names += [f"{folder}/{name}" for name in listed if name.endswith(".md")]
    for name in names:
        blob = subprocess.run(
            ["git", "-C", str(ROOT), "show", f"{rev}:{name}"], capture_output=True, check=True
        ).stdout
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_bytes() != blob:
            path.write_bytes(blob)
    return [target / name for name in names]


def measure(service, gold: Sequence[dict], max_chars: int, top_k: int, rerank_order: bool = False) -> list[dict]:
    """Service.search_local と同じ検索と根拠の選び方で、しきい値の判定の前の値を記録する"""
    rows = []
    for item in gold:
        query = item["query"]
        started = time.perf_counter()
        reranker = getattr(service, "reranker", None)
        order = {"reranker": reranker} if rerank_order else {}
        results = service.rag.search(query, top_k=top_k, candidate_k=40, **order)
        picked = select_evidence(service.tokens, query, [r["text"] for r in results], max_chars)
        if results and all("rerank_score" in r for r in results):
            scores = [r["rerank_score"] for r in results]
        else:
            scores = reranker.score(query, [r["text"] for r in results]) if reranker and results else []
        ms = (time.perf_counter() - started) * 1000
        evidence = "\n".join(text for _, text in picked)
        top = results[0] if results else {}
        names = {Path(str(r.get("path", ""))).name for r in results}
        relevant = set(item.get("relevant_sources", []))
        rows.append(
            {
                "query": query,
                "split": item["split"],
                "answerable": bool(item["expected_contains"]),
                "hit": bool(item["expected_contains"]) and contains_any(evidence, item["expected_contains"]),
                "recall": bool(relevant & names),
                "dense": round(float(top.get("dense_score", 0.0)), 4),
                "sparse": round(float(top.get("sparse_score", 0.0)), 3),
                "top_source": Path(str(top.get("path", ""))).name,
                "ms": round(ms, 1),
            }
        )
        if reranker:
            rows[-1]["rerank"] = round(max(scores, default=-math.inf), 3)
    return rows


def index_megabytes(embeddings) -> float | None:
    """埋め込みの行列がメモリに占める MB（密ベクトルが使えない時は None）"""
    return None if embeddings is None else round(embeddings.nbytes / 2**20, 2)


def parse_chunks(text: str) -> list[tuple]:
    """「250:60,250:60:align,400」→ [(250, 60, False), (250, 60, True), (400, 0, False)]"""
    configs = []
    for part in text.split(","):
        fields = part.split(":")
        if len(fields) > 3 or (len(fields) == 3 and fields[2] != "align"):
            raise ValueError(f"チャンクの指定が読めません: {part}")
        overlap = int(fields[1]) if len(fields) > 1 and fields[1] else 0
        configs.append((int(fields[0]), overlap, len(fields) == 3))
    return configs


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--gold", default=str(ROOT / "scripts" / "search_qa.jsonl"))
    parser.add_argument("--corpus-rev", default=CORPUS_REV,
                        help="NeuraCPU の文書の版。空にすると --source を使う")
    parser.add_argument("--source", action="append", default=[])
    parser.add_argument("--chunks", default=DEFAULT_CHUNKS, help="chunk_chars:chunk_overlap の並び")
    parser.add_argument("--max-chars", type=int, default=700, help="/search の max_chars")
    parser.add_argument("--top-k", type=int, default=3, help="/search の top_k")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--embed-max-tokens", type=int, default=None,
                        help="埋め込みに読ませるトークン数の上限（rag_engine.EMBED_MAX_TOKENS の比較用）")
    parser.add_argument("--embedding-model", default="bge-m3",
                        help=f"埋め込みモデルのキー（一覧のキーか {', '.join(CANDIDATE_EMBEDDINGS)}）")
    parser.add_argument("--reranker", action="store_true",
                        help="min_rerank の比較（uv sync --extra rerank が必要。初回にモデルを取得）")
    parser.add_argument("--reranker-model", default=DEFAULT_RERANKER, choices=RERANKER_KEYS)
    parser.add_argument("--rerank-order", action="store_true",
                        help="--reranker の時、上位 24 件も並べ替える（プロファイルの rerank_order）")
    parser.add_argument("--work-dir", default=str(ROOT / "data" / "bench"))
    parser.add_argument("--output", default=None, help="既定は <work-dir>/search_profile.json")
    args = parser.parse_args(argv)

    from neuracpu import rag_engine
    from neuracpu.search_server import Service

    if args.embed_max_tokens:
        rag_engine.EMBED_MAX_TOKENS = args.embed_max_tokens
    from neuracpu.model_manager import get_model_spec, register_model

    if args.embedding_model in CANDIDATE_EMBEDDINGS and not get_model_spec(args.embedding_model):
        register_model(args.embedding_model, **CANDIDATE_EMBEDDINGS[args.embedding_model])
    if not get_model_spec(args.embedding_model):
        parser.error(f"埋め込みモデル {args.embedding_model} がありません")

    work = Path(args.work_dir)
    if args.corpus_rev:
        sources = materialize_corpus(args.corpus_rev, work / "corpus")
    else:
        sources = [Path(s) for s in args.source]
    if not sources:
        parser.error("資料がありません（--corpus-rev か --source）")
    gold = load_gold(Path(args.gold))

    report = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "corpus_rev": args.corpus_rev or None,
        "questions": len(gold),
        "max_chars": args.max_chars,
        "top_k": args.top_k,
        "embed_max_tokens": rag_engine.EMBED_MAX_TOKENS,
        "embedding_model": args.embedding_model,
        "configs": [],
    }
    for chars, overlap, align in parse_chunks(args.chunks):
        profile = SearchProfile(chunk_chars=chars, chunk_overlap=overlap, chunk_align=align)
        model_tag = "" if args.embedding_model == "bge-m3" else f"{args.embedding_model}."
        cache = work / "index" / f"index.{model_tag}{profile.cache_id}.npz"
        cache.parent.mkdir(parents=True, exist_ok=True)
        service = Service(sources, cache, args.threads, profile, embedding_model_key=args.embedding_model)
        if args.reranker:
            # 索引は min_rerank に関係しないので、プロファイルの ID を変えずに reranker だけを足す
            service.reranker = service._load_reranker(args.threads, args.reranker_model)
            if service.reranker is None:
                parser.error("reranker を読み込めません")
        rows = measure(service, gold, args.max_chars, args.top_k, args.reranker and args.rerank_order)
        entry = {
            "chunk_chars": chars,
            "chunk_overlap": overlap,
            "chunk_align": align,
            "chunks": len(service.rag.chunks),
            "embeddings_mb": index_megabytes(service.rag.embeddings),
            "index_file_mb": round(cache.stat().st_size / 2**20, 2) if cache.exists() else None,
            "index_seconds": round(service.index_seconds, 1),
            "median_search_ms": round(statistics.median(r["ms"] for r in rows), 1),
            **report_for(rows),
            **({"rerank": rerank_report(rows)} if args.reranker else {}),
            "rows": rows,
        }
        report["configs"].append(entry)
        brief = {k: v for k, v in entry.items() if k != "rows"}
        print(json.dumps(brief, ensure_ascii=False), flush=True)

    output = Path(args.output) if args.output else work / "search_profile.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {output}")


if __name__ == "__main__":
    main()
