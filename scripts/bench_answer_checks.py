"""資料回答の後処理（答えの検査）が NeuraCPU の答えでも役に立つかを測る（統合計画の手順2）。

PiCar-X の Agent には、LLM の答えを読み上げる前の検査が3つある（PiCar-X dcdc5d2 の
python/src/agents/neuracpu_agent.py）。NeuraCPU の共通部品にする価値があるかを、PiCar-X の
資料や指示を使わずに、NeuraCPU 自身の評価資料で確かめる。

- is_broken_answer: 中身のない答え（「出典：[1]」だけ、記号だけ）
- ungrounded_numbers: 答えにあって根拠にない数
- best_sentence: 根拠の中で質問に一番合う一文（上の2つが反応した時の差し替えに使う）

評価の対象の関数は、下に PiCar-X から写して置く（評価のためだけ。NeuraCPU の本体からは使わない）。

    uv run python scripts/bench_answer_checks.py                 # 答えを作って測る（Ollama が要る）
    uv run python scripts/bench_answer_checks.py --analyze-only  # 保存した答えを測り直す

質問: scripts/search_qa.jsonl（52問）と qa_data.EXAMPLE_QA（11問）。資料は bench_search_profile.py と
同じく NeuraCPU の文書の決まった版（f47e3db）。正解の判定は bench_qa.py の score（期待する語を含むか。
答えのない質問は「見つかりません」などと答えれば正解）。

答えの作り方（variant = <作り方>_<モデル>）。温度0で、同じ条件なら同じ答えになる:
- search: 検索サーバー（POST /search、既定のプロファイル、max_chars 700、top_k 3）の根拠と、
  bench_qa.py の短い指示。/search が「答えなし」を返した質問は LLM を呼ばない
- cli: NeuraCPU の CLI と同じ根拠（既定の索引、コンテキストの38%）と指示（SYSTEM_BASE）
- search-all・search-cliprompt・cli-shortprompt: しきい値・指示・根拠を1つだけ替えた形（STYLES）

数える前に、答えの引用番号（[1]・[local:12]・[W1]）を外す。PiCar-X の引用の形は [1] だけなので、
CLI の [local:12] の 12 を「根拠にない数」と数えないため。

測るもの（variant ごと）:
- 反応した数と、そのうち元の答えが誤りだった数・正しかった数
- PiCar-X と同じ差し替え（下の apply_policy）をした時の正解数の増減
- best_sentence だけで答えた時（LLM なし）の正解数

移すかどうかの基準（測る前に決めた）: NeuraCPU の variant のどれでも、反応した答えが誤りの方が多く、
差し替えで正解数が減らず、反応が3件以上ある検査だけを NeuraCPU の部品にする。
"""

from __future__ import annotations

import argparse
import json
import re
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

# ---- 評価の対象（PiCar-X dcdc5d2 python/src/agents/neuracpu_agent.py から、そのまま写した）
CITATION = re.compile(r"\s*[\[［]\d+[\]］]")
NUMBER = re.compile(r"\d+(?:\.\d+)?")
QUOTE_MAX_CHARS = 80
KEY_SKIP = set(" 　、。，．,.!！?？「」『』（）()・ー")
SENTENCE = re.compile(r"[^。\n]+[。]?")
NOT_FOUND = "調べましたが、答えは見つかりませんでした。"
NO_SURE_ANSWER = "資料の中に、確かな答えは見つかりませんでした。"


def is_broken_answer(answer: str) -> bool:
    body = CITATION.sub("", answer).strip()
    body = re.sub(r"^(出典|参考|資料)[:：]?", "", body).strip(" 　:：。、[]［］")
    return not re.search(r"[A-Za-z0-9぀-ヿ㐀-鿿]", body)


def ungrounded_numbers(answer: str, evidence: str) -> List[str]:
    found = set(NUMBER.findall(evidence))
    return [number for number in NUMBER.findall(answer) if number not in found]


def best_sentence(question: str, evidence: str) -> str:
    keys = {ch for ch in question if not ("぀" <= ch <= "ゟ") and ch not in KEY_SKIP}
    best, best_score = "", 0
    for sentence in SENTENCE.findall(evidence):
        sentence = sentence.strip()
        if len(sentence) < 4 or sentence.startswith("["):
            continue
        score_ = sum(1 for ch in keys if ch in sentence)
        if score_ > best_score:
            best, best_score = sentence, score_
    return best


# ---- ここまで

# PiCar-X の [1] に加えて、NeuraCPU の CLI の [local:12] と Web の [W1]
ANY_CITATION = re.compile(r"\s*[\[［](?:local:|W)?\d+[\]］]")


def strip_citations(answer: str) -> str:
    return ANY_CITATION.sub("", answer).strip()


def quote(sentence: str) -> str:
    return f"資料には「{sentence}」とあります。"


def apply_policy(question: str, answer: Optional[str], evidence: str, sources_text: str) -> Dict:
    """PiCar-X の _answer と同じ差し替え（Web でない時）。answer が None は /search が答えなしを返した"""
    if answer is None:
        return {"answer": NOT_FOUND, "broken": False, "ungrounded": []}
    answer = answer or NOT_FOUND
    plain = strip_citations(answer)
    broken = is_broken_answer(plain)
    if broken:
        sentence = best_sentence(question, evidence)
        answer = quote(sentence) if sentence else NOT_FOUND
        plain = strip_citations(answer)
    ungrounded = ungrounded_numbers(plain, sources_text)
    if ungrounded:
        sentence = best_sentence(question, evidence)
        if sentence and re.search(r"\d", sentence) and len(sentence) <= QUOTE_MAX_CHARS:
            answer = quote(sentence)
        else:
            answer = NO_SURE_ANSWER
    return {"answer": answer, "broken": broken, "ungrounded": ungrounded}


def ratio(count: int, total: int) -> str:
    return f"{count}/{total}"


def analyze_variant(rows: List[Dict]) -> Dict:
    """1つの variant の答え（generate の rows）を数える。LLM も索引も使わない"""
    before = after = 0
    broken = {"fired": 0, "on_wrong": 0, "on_correct": 0}
    ungrounded = {"fired": 0, "on_wrong": 0, "on_correct": 0, "on_unanswerable": 0}
    wrong_with_numbers = 0
    extractive = {"ok": 0, "total": 0}
    examples = []
    for row in rows:
        original = row["answer"]
        ok_before = score(original if original is not None else NOT_FOUND, row["expect"])
        result = apply_policy(row["query"], original, row["evidence"], row["sources_text"])
        ok_after = score(result["answer"], row["expect"])
        before += ok_before
        after += ok_after
        if original is not None and not ok_before and NUMBER.search(strip_citations(original)):
            wrong_with_numbers += 1
        if result["broken"]:
            broken["fired"] += 1
            broken["on_correct" if ok_before else "on_wrong"] += 1
        if result["ungrounded"]:
            ungrounded["fired"] += 1
            ungrounded["on_correct" if ok_before else "on_wrong"] += 1
            ungrounded["on_unanswerable"] += not row["expect"]
        if row["answer"] is not None and row["expect"]:
            sentence = best_sentence(row["query"], row["evidence"])
            extractive["total"] += 1
            extractive["ok"] += score(quote(sentence) if sentence else NOT_FOUND, row["expect"])
        if result["broken"] or result["ungrounded"]:
            examples.append(
                {
                    "query": row["query"],
                    "answer": (original or "")[:160],
                    "ungrounded": result["ungrounded"],
                    "replaced": result["answer"][:160],
                    "ok_before": ok_before,
                    "ok_after": ok_after,
                }
            )
    total = len(rows)
    return {
        "questions": total,
        "correct_before": ratio(before, total),
        "correct_after_policy": ratio(after, total),
        "broken": broken,
        "ungrounded_numbers": ungrounded,
        "wrong_answers_with_numbers": wrong_with_numbers,
        "best_sentence_only": ratio(extractive["ok"], extractive["total"]),
        "examples": examples,
    }


def load_questions(gold_path: Path) -> List[Dict]:
    questions = [
        {"set": "search_qa", "query": row["query"], "expect": list(row["expected_contains"])}
        for row in load_gold(gold_path)
    ]
    questions += [{"set": "examples", "query": q, "expect": list(e)} for q, e in EXAMPLE_QA]
    return questions


def evidence_block(items: List[Dict]) -> str:
    """PiCar-X の format_evidence と同じ形（[番号] 名前 位置 / 本文）"""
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
    from neuracpu.rag_engine import LocalRAGEngine
    from neuracpu.search_server import DEFAULT_SEARCH_PROFILE, Service, line_range, select_evidence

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
                            "sources_text": "\n".join(i["text"] for i in items),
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
    parser.add_argument("--answers", default=None, help="答えの保存先。既定は <work-dir>/answer_checks_answers.json")
    parser.add_argument("--output", default=None, help="既定は <work-dir>/answer_checks.json")
    parser.add_argument("--analyze-only", action="store_true", help="保存した答えを数え直すだけ")
    parser.add_argument("--limit", type=int, default=0, help="先頭の質問だけで試す（動作の確認用）")
    args = parser.parse_args(argv)
    unknown = set(args.styles.split(",")) - set(STYLES)
    if unknown:
        parser.error(f"不明な答えの作り方: {', '.join(sorted(unknown))}（{', '.join(STYLES)}）")

    work = Path(args.work_dir)
    answers_path = Path(args.answers) if args.answers else work / "answer_checks_answers.json"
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
        called = [r["seconds"] for r in part if r["answer"] is not None]
        summary["median_answer_seconds"] = statistics.median(called) if called else None
        report["variants"][variant] = summary
        brief = {k: v for k, v in summary.items() if k != "examples"}
        print(variant, json.dumps(brief, ensure_ascii=False), flush=True)
    output = Path(args.output) if args.output else work / "answer_checks.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {output}")


if __name__ == "__main__":
    main()
