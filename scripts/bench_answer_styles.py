"""答えの作り方（指示と根拠の組み合わせ）と LLM を替えて、答えの正しさと時間を比べる。

    uv run python scripts/bench_answer_styles.py                 # 答えを作って測る（Ollama が要る）
    uv run python scripts/bench_answer_styles.py --analyze-only  # 保存した答えを数え直す

質問: scripts/search_qa.jsonl（52問）と qa_data.EXAMPLE_QA（11問）。資料は bench_search_profile.py と
同じく NeuraCPU の文書の決まった版（CORPUS_REV）。正解の判定は bench_qa.py の score（期待する語を含むか。
答えのない質問は「見つかりません」などと答えれば正解）。

答えの作り方（variant = <作り方>_<モデル>）。温度0で、同じ条件なら同じ答えになる:
- search: 検索サーバー（POST /search、既定のプロファイル、max_chars 700、top_k 3）の根拠と、
  bench_qa.py の短い指示。/search が「答えなし」を返した質問は LLM を呼ばない
- cli: NeuraCPU の CLI と同じ根拠（既定の索引、コンテキストの38%）と指示（SYSTEM_BASE）
- search-all・search-cliprompt・cli-shortprompt: しきい値・指示・根拠を1つだけ替えた形（STYLES）

測るもの（variant ごと）: 正解の数（答えのある質問とない質問を分ける）、1問の時間と答えの長さの中央値。
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(ROOT))

from bench_qa import COMPACT_SYSTEM, Ollama, score  # noqa: E402
from bench_search_profile import CORPUS_REV, load_gold, materialize_corpus  # noqa: E402
from qa_data import EXAMPLE_QA  # noqa: E402

# /search が「答えなし」を返した時の答え（LLM は呼ばない）
NOT_FOUND = "調べましたが、答えは見つかりませんでした。"


def analyze_variant(rows: List[Dict]) -> Dict:
    """1つの variant の答え（generate の rows）を数える。LLM も索引も使わない"""
    counts = {"answerable": [0, 0], "unanswerable": [0, 0]}
    for row in rows:
        answer = NOT_FOUND if row["answer"] is None else row["answer"]
        count = counts["answerable" if row["expect"] else "unanswerable"]
        count[0] += score(answer, row["expect"])
        count[1] += 1
    called = [row for row in rows if row["answer"] is not None]
    return {
        "questions": len(rows),
        **{name: f"{ok}/{total}" for name, (ok, total) in counts.items()},
        "median_answer_seconds": statistics.median(r["seconds"] for r in called) if called else None,
        "median_answer_chars": statistics.median(len(r["answer"]) for r in called) if called else None,
    }


def load_questions(gold_path: Path) -> List[Dict]:
    questions = [
        {"set": "search_qa", "query": row["query"], "expect": list(row["expected_contains"])}
        for row in load_gold(gold_path)
    ]
    questions += [{"set": "examples", "query": q, "expect": list(e)} for q, e in EXAMPLE_QA]
    return questions


def evidence_block(items: List[Dict]) -> str:
    """[番号] 名前 位置 / 本文"""
    return "\n\n".join(
        f"[{i}] {item['title']} {item['locator']}".rstrip() + f"\n{item['text']}"
        for i, item in enumerate(items, 1)
    )


# 答えの作り方。指示（短い指示か CLI の指示か）と根拠（検索サーバーの形か CLI の形か）を
# 別々に変えて、どちらが効くかを切り分ける
STYLES = {
    "search": "検索サーバーの根拠（しきい値あり）＋短い指示",
    "search-all": "検索サーバーの根拠（しきい値なし）＋短い指示",
    "search-cliprompt": "検索サーバーの根拠（しきい値あり）＋ CLI の指示",
    "cli": "CLI の根拠＋ CLI の指示",
    "cli-shortprompt": "CLI の根拠＋短い指示",
}


def build_messages(style: str, query: str, items: List[Dict], cli_rag, cli_results) -> Optional[List[Dict]]:
    from neuracpu.prompts import NO_EVIDENCE, SYSTEM_BASE, grounded_user_content

    if style.startswith("cli"):
        evidence = cli_rag.format_context_for_prompt(
            query, top_k=5, max_chars=int(4096 * 0.38), results=cli_results
        ) or NO_EVIDENCE
    elif not items:
        return None
    else:
        evidence = evidence_block(items)
    if style in ("search", "search-all", "cli-shortprompt"):
        return [
            {"role": "system", "content": COMPACT_SYSTEM},
            {"role": "user", "content": f"<資料>\n{evidence}\n</資料>\n\n質問: {query}"},
        ]
    return [
        {"role": "system", "content": SYSTEM_BASE},
        {"role": "user", "content": grounded_user_content(evidence, query)},
    ]


def generate(args, questions: List[Dict]) -> List[Dict]:
    from neuracpu.passages import line_range, select_evidence
    from neuracpu.rag_engine import LocalRAGEngine
    from neuracpu.search_profile import DEFAULT_SEARCH_PROFILE
    from neuracpu.search_server import Service

    work = Path(args.work_dir)
    sources = materialize_corpus(CORPUS_REV, work / "corpus")
    index_dir = work / "index"
    index_dir.mkdir(parents=True, exist_ok=True)
    profile = DEFAULT_SEARCH_PROFILE
    service = Service(sources, index_dir / f"index.{profile.cache_id}.npz", args.threads, profile)
    cli_rag = LocalRAGEngine(embedding_threads=args.threads, cache_file=index_dir / "cli.npz")
    cli_rag.index_roots(sources)

    prepared = []
    for item in questions:
        query = item["query"]
        found = service.search_local(query, max_chars=700, top_k=3)
        # しきい値で「答えなし」にしない場合の、同じ根拠の選び方
        ranked = service.rag.search(query, top_k=3, candidate_k=40)
        unfiltered = [
            {"title": Path(ranked[rank]["path"]).name, "locator": line_range(ranked[rank]), "text": text}
            for rank, text in select_evidence(service.tokens, query, [r["text"] for r in ranked], 700)
        ]
        cli_results = cli_rag.search(query, top_k=5, candidate_k=40)
        cli_items = [
            {"title": Path(r["path"]).name, "locator": line_range(r), "text": r["text"]}
            for r in cli_results
        ]
        prepared.append((item, found, unfiltered, cli_results, cli_items))

    rows = []
    for model in args.models.split(","):
        engine = Ollama(model)
        engine.chat([{"role": "user", "content": "こんにちは"}], 4)  # 読み込み
        try:
            for style in args.styles.split(","):
                variant = f"{style}_{model}"
                for item, found, unfiltered, cli_results, cli_items in prepared:
                    query = item["query"]
                    items = cli_items if style.startswith("cli") else (
                        unfiltered if style == "search-all" else found)
                    messages = build_messages(style, query, items, cli_rag, cli_results)
                    if messages is None:  # /search が「答えなし」を返した
                        answer, seconds = None, 0.0
                    else:
                        answer, _, seconds = engine.chat(messages)
                    rows.append(
                        {
                            "variant": variant,
                            "set": item["set"],
                            "query": query,
                            "expect": item["expect"],
                            "evidence": evidence_block(items),
                            "answer": answer,
                            "seconds": round(seconds, 2),
                        }
                    )
                    shown = "(検索が答えなし)" if answer is None else repr(answer[:60])
                    print(f"[{variant}] {seconds:5.1f}s {query} -> {shown}", flush=True)
        finally:
            engine.close()
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--gold", default=str(SCRIPTS_DIR / "search_qa.jsonl"))
    parser.add_argument("--models", default="neuracpu-qwen2.5-3b,qwen3.5:4b-text",
                        help="Ollama のモデル名の並び")
    parser.add_argument("--styles", default="search,cli",
                        help="答えの作り方の並び: " + ", ".join(f"{k}（{v}）" for k, v in STYLES.items()))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--work-dir", default=str(ROOT / "data" / "bench"))
    parser.add_argument("--answers", default=None, help="答えの保存先。既定は <work-dir>/answer_styles_answers.json")
    parser.add_argument("--output", default=None, help="既定は <work-dir>/answer_styles.json")
    parser.add_argument("--analyze-only", action="store_true", help="保存した答えを数え直すだけ")
    parser.add_argument("--limit", type=int, default=0, help="先頭の質問だけで試す（動作の確認用）")
    args = parser.parse_args(argv)
    unknown = set(args.styles.split(",")) - set(STYLES)
    if unknown:
        parser.error(f"不明な答えの作り方: {', '.join(sorted(unknown))}（{', '.join(STYLES)}）")

    work = Path(args.work_dir)
    answers_path = Path(args.answers) if args.answers else work / "answer_styles_answers.json"
    if args.analyze_only:
        rows = json.loads(answers_path.read_text(encoding="utf-8"))["rows"]
    else:
        questions = load_questions(Path(args.gold))
        rows = generate(args, questions[: args.limit] if args.limit else questions)
        answers_path.parent.mkdir(parents=True, exist_ok=True)
        answers_path.write_text(
            json.dumps({"created": time.strftime("%Y-%m-%d %H:%M:%S"), "corpus_rev": CORPUS_REV,
                        "rows": rows}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    report = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "variants": {}}
    for variant in dict.fromkeys(r["variant"] for r in rows):
        part = [r for r in rows if r["variant"] == variant]
        summary = analyze_variant(part)
        report["variants"][variant] = summary
        print(variant, json.dumps(summary, ensure_ascii=False), flush=True)
    output = Path(args.output) if args.output else work / "answer_styles.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {output}")


if __name__ == "__main__":
    main()
