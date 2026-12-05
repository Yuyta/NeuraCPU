"""
モデルスケールアップ (Qwen-3B) + ローカルRAG 統合実機検証スクリプト
1. docs/ の新規ドキュメント再インデックス
2. Qwen-3B での推論速度 (tokens/s) 測定
3. 障害対応ナレッジ (ERR_MEM_001) の検索 & 正確な回答精度の確認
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
    print("=" * 65)
    print("【実機検証】Qwen2.5-3B-Instruct + ローカルRAG エンドツーエンド評価")
    print("=" * 65)

    # 1. RAGインデックス更新 (force_rebuild=True で新規追加分を反映)
    rag = LocalRAGEngine()
    t_rag0 = time.time()
    rag.load_and_index_docs(force_rebuild=True)
    print(f"[RAG] 全ドキュメント再インデックス完了 ({time.time() - t_rag0:.2f}秒)\n")

    # 2. Qwen-3B のロード (投機的デコード有効)
    model_path = str(get_model_path("qwen-3b"))
    print(f"[LLM] モデル初期化中: {Path(model_path).name} (CPU AVX2, スレッド=4)")
    t_llm0 = time.time()
    draft = LlamaPromptLookupDecoding(max_ngram_size=2, num_pred_tokens=4)
    llm = Llama(
        model_path=model_path,
        draft_model=draft,
        logits_all=True,
        n_threads=4,
        n_ctx=4096,
        n_batch=512,
        verbose=False
    )
    print(f"[LLM] ロード完了 ({time.time() - t_llm0:.2f}秒)\n")

    # 3. テストクエリ（障害対応プレイブックの内容を問う）
    test_queries = [
        "CPU推論でメモリ帯域が飽和したとき（ERR_MEM_001）、どのような対処をすべきですか？具体的な手順を教えてください。",
        "リンゴが3個あります。そこから2個取ったら、あなたは何個のリンゴを持っていますか？理由も論理的に答えてください。"
    ]

    for q_idx, q in enumerate(test_queries, 1):
        print(f"\n{'='*60}")
        print(f"【テスト {q_idx}】: {q}")
        print(f"{'='*60}")

        # RAG検索 (問1のみナレッジが必要、問2は純粋な論理パズル)
        rag_ctx = ""
        if q_idx == 1:
            rag_ctx = rag.format_context_for_prompt(q, top_k=2)
            print(f"[RAG検索ヒット]\n{rag_ctx}")

        prompt = (
            f"あなたは極めて優秀なAIエンジニアです。"
            f"提供された外部ナレッジがある場合はその事実を最優先し、"
            f"日本語で正確かつ分かりやすく回答してください。\n\n"
            f"{rag_ctx}質問: {q}\n\n回答:"
        )

        t_start = time.time()
        first_token_time = None
        token_count = 0
        collected_tokens = []

        response_stream = llm(
            prompt,
            max_tokens=300,
            temperature=0.3,
            frequency_penalty=0.2,
            stop=["<|im_end|>", "</s>", "質問:"],
            stream=True
        )

        for chunk in response_stream:
            text = chunk["choices"][0]["text"]
            if first_token_time is None:
                first_token_time = time.time()
            print(text, end="", flush=True)
            collected_tokens.append(text)
            token_count += 1
        print()

        t_end = time.time()
        total_time = t_end - t_start
        ttft = (first_token_time - t_start) if first_token_time else total_time
        gen_time = total_time - ttft
        tps = (token_count - 1) / gen_time if gen_time > 0 and token_count > 1 else 0

        print(f"\n[測定結果: {token_count} tokens | 生成速度: {tps:.2f} tokens/s | TTFT: {ttft:.2f}s | 所要時間: {total_time:.2f}s]")

if __name__ == "__main__":
    main()
