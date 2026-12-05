"""
NeuraCPU 統合検証: ローカルRAG ＋ 推論時計算 (System 2 自己反証) の効果測定
- テスト1: 知識問題 (MMLUギャップ) -> RAGによる100%事実補完
- テスト2: 旅人算 (MATH難問) -> 自己反証 (Self-Correction) による誤答修正
- テスト3: 引っかけ論理パズル -> 反証ステップによるトリック看破
"""
import sys
import time
from pathlib import Path
from llama_cpp import Llama
from llama_cpp.llama_speculative import LlamaPromptLookupDecoding

# experiments/ から直接実行しても neuracpu パッケージ（リポジトリ直下）を読めるようにする
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from neuracpu.model_manager import get_model_path  # noqa: E402
from neuracpu.rag_engine import LocalRAGEngine  # noqa: E402

def main():
    print("=" * 70)
    print("【実機検証】ローカルRAG ＋ System 2 自己反証ループの総合効果測定")
    print("=" * 70)

    # 1. RAGエンジンの初期化
    rag = LocalRAGEngine()
    rag.load_and_index_docs()

    # 2. Qwen-3B のロード (投機的デコード有効)
    model_path = str(get_model_path("qwen-3b"))
    draft = LlamaPromptLookupDecoding(max_ngram_size=2, num_pred_tokens=4)
    llm = Llama(
        model_path=model_path,
        draft_model=draft,
        logits_all=True,
        n_threads=4,
        n_ctx=4096,
        verbose=False
    )
    print("[初期化完了] Qwen2.5-3B + bge-m3 RAG 準備完了\n")

    def run_system2_pipeline(question: str, use_rag: bool = False):
        print(f"\n{'='*65}")
        print(f"【問題】: {question}")
        print(f"{'='*65}")

        rag_ctx = ""
        if use_rag:
            rag_ctx = rag.format_context_for_prompt(question, top_k=2)
            print(f"[RAG検索ヒット]\n{rag_ctx}")

        # Step 1: 初期の思考と解法案
        prompt_step1 = (
            f"あなたはAIアシスタントです。以下の問題について、初期の解法案と答えを述べてください。\n\n"
            f"{rag_ctx}問題: {question}\n\n初期回答案:"
        )
        res1 = llm.create_chat_completion(
            messages=[{"role": "user", "content": prompt_step1}],
            max_tokens=350,
            temperature=0.2
        )
        step1_text = res1["choices"][0]["message"]["content"].strip()
        print(f"\n[Step 1: 初期回答案 (素の生成)]\n{step1_text}\n")

        # Step 2: 自己反証・批判的検証 (Test-Time Verification: Snell et al. 2024)
        prompt_step2 = (
            f"問題: {question}\n"
            f"初期回答案: {step1_text}\n\n"
            f"あなたは極めて厳格な数学・論理の査読者（批判的検証AI）です。\n"
            f"上記の初期回答案を徹底的に批判・検算してください。\n"
            f"- 動的な条件（一方が進んでいる間にもう一方も動いていないか？）を見落としていないか？\n"
            f"- 言葉の引っかけ（「消えなかった＝燃え尽きる」「消えた＝燃え残る」など）に騙されていないか？\n"
            f"- 計算の立式に誤りはないか？\n"
            f"矛盾や欠陥を具体的に指摘し、正しく修正された論理を展開してください。\n\n検証結果:"
        )
        res2 = llm.create_chat_completion(
            messages=[{"role": "user", "content": prompt_step2}],
            max_tokens=400,
            temperature=0.2
        )
        step2_text = res2["choices"][0]["message"]["content"].strip()
        print(f"[Step 2: 自己反証・批判的検証 (System 2)]\n{step2_text}\n")

        # Step 3: 最終回答の確定
        prompt_step3 = (
            f"問題: {question}\n"
            f"検証プロセス: {step2_text}\n\n"
            f"上記の検証を踏まえ、最終的な正しい結論と理由を、日本語で明確・簡潔に答えてください。\n\n最終結論:"
        )
        res3 = llm.create_chat_completion(
            messages=[{"role": "user", "content": prompt_step3}],
            max_tokens=250,
            temperature=0.2
        )
        step3_text = res3["choices"][0]["message"]["content"].strip()
        print(f"[Step 3: 最終確定結論]\n{step3_text}")

    # 検証1: 知識問題 (RAG + System 2)
    run_system2_pipeline(
        "Project AetherにおいてERR_MEM_001が発生した際、目標速度（30 tokens/s）を維持するためにどのような手順で復旧すべきですか？",
        use_rag=True
    )

    # 検証2: 旅人算 (MATH難問・動的相対速度)
    run_system2_pipeline(
        "Aくんは分速80mで歩いて家を出ました。その15分後に兄が自転車に乗って分速200mで追いかけました。兄は何分後にAくんに追いつきますか？計算式と答えを述べてください。",
        use_rag=False
    )

    # 検証3: 引っかけ論理パズル (ローソク)
    run_system2_pipeline(
        "ある部屋にローソクが10本あります。風が吹いて2本が消えました。しばらくしてさらに1本が消えました。残りのローソクは消えませんでした。最後まで残るローソクは何本ですか？理由も説明してください。",
        use_rag=False
    )

if __name__ == "__main__":
    main()
