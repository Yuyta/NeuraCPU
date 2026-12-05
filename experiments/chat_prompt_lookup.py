"""
ChatML形式 + Prompt Lookup Decoding (投機的デコード) + 反復ペナルティの検証
"""
import time
from pathlib import Path
from llama_cpp import Llama
from llama_cpp.llama_speculative import LlamaPromptLookupDecoding

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = str(REPO_ROOT / "models" / "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf")

print("=== Llama 初期化 (Prompt Lookup 投機的デコード有効) ===")
draft = LlamaPromptLookupDecoding(max_ngram_size=2, num_pred_tokens=5)

llm = Llama(
    model_path=MODEL_PATH,
    draft_model=draft,
    n_threads=6,  # 実機で 1/2/4/6/8/12 を比べて決める
    n_ctx=4096,
    n_batch=512,
    verbose=False
)

messages = [
    {
        "role": "system",
        "content": "あなたは論理的思考に優れたAIです。思考プロセスを <think> 内で展開し、その後に簡潔な最終結論を出力してください。"
    },
    {
        "role": "user",
        "content": "リンゴが3個あります。そこから2個取ったら、あなたは何個のリンゴを持っていますか？理由も答えてください。"
    }
]

print("=== 生成開始 ===")
t0 = time.time()
first_token_t = None
token_count = 0

response_stream = llm.create_chat_completion(
    messages=messages,
    max_tokens=512,
    temperature=0.6,
    presence_penalty=0.5,
    frequency_penalty=0.5,
    stream=True
)

for chunk in response_stream:
    delta = chunk["choices"][0]["delta"]
    if "content" in delta:
        if first_token_t is None:
            first_token_t = time.time()
        print(delta["content"], end="", flush=True)
        token_count += 1

print("\n")
total_t = time.time() - t0
ttft = (first_token_t - t0) if first_token_t else total_t
gen_t = total_t - ttft
tps = (token_count - 1) / gen_t if gen_t > 0 and token_count > 1 else 0

print("="*50)
print(f"生成トークン数: {token_count} tokens")
print(f"所要時間: {total_t:.2f} 秒 (TTFT: {ttft:.2f} 秒)")
print(f"生成スループット: {tps:.2f} tokens/秒")
print("="*50)
