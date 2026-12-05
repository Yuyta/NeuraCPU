"""Optional, explicit multi-pass reasoning pipeline for difficult user queries."""
import sys
import time
from pathlib import Path
from typing import Dict, Any, List

from llama_cpp import Llama
from llama_cpp.llama_speculative import LlamaPromptLookupDecoding

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = str(REPO_ROOT / "models" / "qwen2.5-3b-instruct-q4_k_m.gguf")

class NeuraReasoningCore:
    def __init__(self, model_path: str = MODEL_PATH, n_threads: int = 4):
        print(f"[NeuraCPU] 初期化中... (ワーカースレッド数: {n_threads}, CPU-only)")
        draft = LlamaPromptLookupDecoding(max_ngram_size=2, num_pred_tokens=4)
        
        self.llm = Llama(
            model_path=model_path,
            draft_model=draft,
            logits_all=True,
            n_threads=n_threads,
            n_ctx=4096,
            n_batch=512,
            n_gpu_layers=0,
            verbose=False
        )
        print("[NeuraCPU] エンジン準備完了 (投機的デコード有効)\n")

    def call_llm(self, prompt: str, max_tokens: int = 512, temperature: float = 0.6) -> str:
        """安全なストリーミング生成"""
        response_stream = self.llm(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            stop=["<|im_end|>", "</s>", "ユーザー:", "問題:"],
            stream=True
        )
        collected = []
        for chunk in response_stream:
            text = chunk["choices"][0]["text"]
            print(text, end="", flush=True)
            collected.append(text)
        print()
        return "".join(collected).strip()

    def reason(self, question: str) -> Dict[str, Any]:
        """
        System 2 (Test-Time Compute) パイプライン
        1. 思考・初期解生成 (CoT)
        2. 自己検証・引っかけチェック (Verification)
        3. 最終回答の確定 (Final Synthesis)
        """
        print("="*60)
        print(f"【問題】: {question}")
        print("="*60)

        t_start = time.time()

        # Step 1: 初期の思考と解法
        print("\n[Step 1: 初期思考・仮説立案]")
        prompt_step1 = (
            f"あなたは論理的な日本語アシスタントです。問題を解き、前提と計算を簡潔に検算してください。"
            f"内部思考の逐語的な説明はせず、ユーザー向けの回答を示してください。\n\n"
            f"問題: {question}\n\n"
            f"思考プロセスと回答:"
        )
        step1_output = self.call_llm(prompt_step1, max_tokens=300, temperature=0.6)

        # Step 2: 自己検証 (Verifier - Snell et al. の PRM / Self-Correction アプローチ)
        print("\n[Step 2: 自己検証・反証チェック (Test-Time Verification)]")
        prompt_step2 = (
            f"問題: {question}\n"
            f"先ほどの回答案: {step1_output}\n\n"
            f"この回答案を厳密に批判・検証してください。\n"
            f"- 言葉の主語（誰が持っているか等）を取り違えていないか？\n"
            f"- 単純な引き算や足し算の思い込みにとらわれていないか？\n"
            f"- 論理的な欠陥があれば指摘し、真に正しい結論を述べてください。\n\n"
            f"検証結果:"
        )
        step2_output = self.call_llm(prompt_step2, max_tokens=350, temperature=0.3)

        # Step 3: 最終回答の簡潔なまとめ
        print("\n[Step 3: 最終結論]")
        prompt_step3 = (
            f"問題: {question}\n"
            f"検証プロセス: {step2_output}\n\n"
            f"上記を踏まえ、ユーザーに向けた最終的な結論と理由を、日本語で明確・簡潔に1〜3行で答えてください。\n\n"
            f"最終回答:"
        )
        final_answer = self.call_llm(prompt_step3, max_tokens=150, temperature=0.2)

        total_time = time.time() - t_start
        print(f"\n{'-'*60}")
        print(f"System 2 推論総所要時間: {total_time:.2f} 秒")
        print(f"{'-'*60}\n")

        return {
            "question": question,
            "step1": step1_output,
            "verification": step2_output,
            "final_answer": final_answer,
            "time": total_time
        }

if __name__ == "__main__":
    core = NeuraReasoningCore()

    # 引っかけ論理パズルのテスト
    puzzle = "リンゴが3個あります。そこから2個取ったら、あなたは何個のリンゴを持っていますか？"
    core.reason(puzzle)
