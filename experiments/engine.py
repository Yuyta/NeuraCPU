"""GGUF-backed CPU chat engine with optional llama.cpp speculative decoding."""
import sys
import time
import os
from pathlib import Path
from typing import Generator, Optional, Dict, Any

# experiments/ から直接実行しても neuracpu パッケージ（リポジトリ直下）を読めるようにする
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

try:
    from llama_cpp import Llama, LlamaDraftModel
except ImportError:
    from llama_cpp import Llama
    LlamaDraftModel = None

class NeuraCPUEngine:
    def __init__(
        self,
        target_model_path: str,
        draft_model_path: Optional[str] = None,
        n_threads: int = 4,
        n_ctx: int = 4096,
        verbose: bool = False
    ):
        self.target_model_path = target_model_path
        self.draft_model_path = draft_model_path
        self.n_threads = n_threads
        self.n_ctx = n_ctx
        self.verbose = verbose

        print(f"[NeuraCPU] モデル初期化中...")
        print(f" - ターゲットモデル: {Path(target_model_path).name}")
        print(f" - ワーカースレッド数: {n_threads} (割り当てはOSスケジューラーが管理)")
        print(f" - コンテキスト長: {n_ctx}")

        # ドラフトモデルの準備 (投機的デコード用)
        self.draft_model = None
        if draft_model_path and Path(draft_model_path).exists():
            print(f" - ドラフトモデル: {Path(draft_model_path).name} (投機的デコード有効)")
            try:
                # llama-cpp-python の LlamaDraftModel サポート
                if LlamaDraftModel is not None:
                    self.draft_model = LlamaDraftModel(
                        model_path=draft_model_path,
                        n_threads=max(2, n_threads // 2),
                        n_ctx=n_ctx
                    )
            except Exception as e:
                print(f"[NeuraCPU] ドラフトモデル初期化警告: {e}")

        # ターゲットモデル (推論コア) のロード
        t0 = time.time()
        load_kwargs = {
            "model_path": target_model_path,
            "n_threads": n_threads,
            "n_ctx": n_ctx,
            "n_batch": 512,
            "n_ubatch": 512,
            "verbose": verbose,
        }
        if self.draft_model is not None:
            load_kwargs["draft_model"] = self.draft_model

        self.llm = Llama(**load_kwargs)
        t_load = time.time() - t0
        print(f"[NeuraCPU] モデルロード完了 ({t_load:.2f}秒)\n")

    def generate(
        self,
        prompt: str,
        max_tokens: int = 1024,
        temperature: float = 0.6,
        top_p: float = 0.95,
        stream: bool = True,
        system_prompt: str = "あなたは日本語で正確に回答するローカルAIアシスタントです。根拠のない断定は避けてください。",
    ) -> Dict[str, Any]:
        """
        ストリーミング生成を行い、速度と生成内容の統計を返す
        """
        start_time = time.time()
        first_token_time = None
        token_count = 0
        full_text = ""

        response_stream = self.llm.create_chat_completion(
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stream=stream,
        )

        if stream:
            for chunk in response_stream:
                token_text = chunk["choices"][0].get("delta", {}).get("content", "")
                if not token_text:
                    continue
                if first_token_time is None:
                    first_token_time = time.time()
                print(token_text, end="", flush=True)
                full_text += token_text
                token_count += 1
            print() # 改行
        else:
            full_text = response_stream["choices"][0]["message"]["content"]
            token_count = response_stream["usage"]["completion_tokens"]
            print(full_text)

        if stream:
            try:
                token_count = len(self.llm.tokenize(full_text.encode("utf-8"), add_bos=False))
            except Exception:
                token_count = max(1, len(full_text) // 2)

        total_time = time.time() - start_time
        ttft = (first_token_time - start_time) if first_token_time else total_time
        gen_time = total_time - ttft
        tps = (token_count - 1) / gen_time if gen_time > 0 and token_count > 1 else token_count / total_time

        stats = {
            "token_count": token_count,
            "total_time": total_time,
            "ttft": ttft,
            "tokens_per_second": tps,
            "full_text": full_text
        }
        return stats

    def solve_with_system2(self, problem: str, max_tokens: int = 1536) -> Dict[str, Any]:
        """
        Test-Time Compute (System 2 推論):
        深い思考ステップを促し、自己検証を行って最終解を導く
        """
        print(f"\n{'='*60}")
        print(f"【NeuraCPU System 2 推論モード開始】")
        print(f"問題: {problem}")
        print(f"{'='*60}\n")

        system_instruction = (
            "あなたは論理的な日本語アシスタントです。前提、計算、反例を簡潔に確認してから答えてください。"
            "内部思考の逐語的な出力はせず、結論と必要最小限の根拠を示してください。"
        )
        return self.generate(problem, max_tokens=max_tokens, temperature=0.3,
                             stream=True, system_prompt=system_instruction)

if __name__ == "__main__":
    from neuracpu.model_manager import MODELS_DIR, get_model_path
    target = str(get_model_path("qwen-3b"))
    draft = str(MODELS_DIR / "qwen2.5-0.5b-instruct-q4_k_m.gguf")

    if not Path(target).exists():
        print(f"エラー: モデルファイルが見つかりません。scripts/download_models.py を実行してください。")
        sys.exit(1)

    # 投機的デコード対応エンジン起動
    engine = NeuraCPUEngine(
        target_model_path=target,
        draft_model_path=draft if Path(draft).exists() else None,
        n_threads=4 # 実機でスレッド数を比較してください
    )

    test_problem = (
        "ある村に100人の村人がいます。それぞれ正直者（常に真実を言う）か嘘つき（常に嘘を言う）のどちらかです。"
        "ある日、全員が円卓に座り、1人ずつ「私の両隣の2人は両方とも嘘つきだ」と言いました。"
        "この村には正直者は何人いるでしょうか？理由も論理的に説明してください。"
    )

    stats = engine.solve_with_system2(test_problem)
    print(f"\n{'-'*60}")
    print(f"【推論パフォーマンス統計】")
    print(f" - 生成トークン数: {stats['token_count']} tokens")
    print(f" - 総所要時間: {stats['total_time']:.2f} 秒")
    print(f" - 初回トークン応答時間 (TTFT): {stats['ttft']:.2f} 秒")
    print(f" - 生成スループット: {stats['tokens_per_second']:.2f} tokens/秒")
    print(f"{'-'*60}")
