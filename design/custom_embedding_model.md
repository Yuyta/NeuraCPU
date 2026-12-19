# 設計案: 学習し直した埋め込みモデルを `/embed` で返す

状態: 案（実装していない）。2026-12-19。

## 1. 目的と前提

使う側のアプリが、短い発言を例文の近さで分ける判定器を持つとする。埋め込みに線形の判定を載せるだけでは足りない時、
埋め込みのモデル自体を例文で少し学習し直す（SetFit など）。学習は使う側で行い、NeuraCPU はできたモデルを読み込んで
`/embed` でベクトルを返すだけにする。例文、ラベル、判定の部分（ヘッド）は NeuraCPU に置かない。

作るのは、使う側で線形の判定が足りないと分かってからにする。それまではこの案のまま置く。

## 2. 今できること

- `models/catalog.json` に `path`（手元の GGUF）と `is_embedding: true` を書けば、`serve --embedding-model <キー>` で読める
- この版で、一覧に `tokenizer`（Hugging Face の tokenizer.json）と `document_prefix` を書けるようにした。GGUF の区切り方が元のモデルと違う時も、元と同じベクトルになる（[embedding_models.md](embedding_models.md)）

ただし、これでは**検索の索引と `/embed` が同じモデル**になる。発言を分けるために学習し直したモデルは、資料の検索では
悪くなることがあるので、検索のモデルを替えずに `/embed` だけ別のモデルで返したい。足りないのはこの点である。

## 3. 変更の案

### 3.1 読み込むフォルダの形

学習した側が、1つのフォルダに次を置く。

| ファイル | 中身 |
|---|---|
| `model.onnx`（または `model.gguf`） | 埋め込みのモデル。ONNX を勧める（下の理由） |
| `tokenizer.json` | Hugging Face の tokenizer |
| `neuracpu_embed.json` | `{"pooling": "mean", "normalize": true, "max_tokens": 512, "prefix": "トピック: "}` など。無い時は mean・正規化あり・前置きなし |

- **ONNX を勧める理由**: sentence-transformers は `backend="onnx"` で保存するだけで ONNX を書き出せ、学習した側に変換の道具が要らない。NeuraCPU は onnxruntime と tokenizers を reranker のために任意の依存として持っている（`uv sync --extra rerank`）。GGUF は llama.cpp の変換スクリプトが要り、ruri-v3 のように区切り方が変わる例があった
- 量子化した ONNX（int8）も読めるようにする。130m 級なら 150 MB 前後
- **pickle は読まない。** SetFit が保存する判定のヘッド（`model_head.pkl`）は読み込まず、使う側に置いたままにする。`trust_remote_code` も使わない

### 3.2 起動の指定

```
python -m neuracpu serve ... --embed-model router=C:/path/to/folder [--embed-model other=...]
```

- 名前は英数字と `-`・`_` だけ。何度も書ける。ファイルの場所は HTTP からは決められない（起動する人だけが決める）
- 読み込みは起動の時（準備完了の前）。初めての要求で待たせないため。読めなかった時は、そのモデルだけを `/health` に出さず、検索は続ける

### 3.3 API（API 1.3 の案）

`POST /embed` に任意の `model` を足す。書かなければ今と同じ（検索のモデル）。

```json
{"texts": ["電気を消して"], "model": "router"}
→ {"ok": true, "model": "router", "embedding_id": "router-3f2a9c0d1e2b", "dimensions": 512, "vectors": [[...]]}
```

- 知らない名前は 400 と `{"ok": false, "error": "unknown model"}`
- `embedding_id` は、モデル、tokenizer、`neuracpu_embed.json` の中身のハッシュから作る。学習し直すと変わるので、使う側は保存したベクトルを作り直せる。ファイルの場所は入れない
- 文の数と長さの上限は今の `/embed` と同じ

`GET /health` には、名前のある機能と、使えるモデルの一覧を足す。

```json
{"api": "1.3", "features": [..., "embed", "embed_models"],
 "embedding_id": "<検索のモデル>",
 "embed_models": {"router": {"embedding_id": "router-3f2a9c0d1e2b", "dimensions": 512}}}
```

- `embed_models` の機能は、追加のモデルが1つ以上読めた時だけ出す。今までの使う側は `model` を送らないので、何も変わらない（API 1.2 と同じ進め方）

### 3.4 コードの置き場所

| 場所 | 変更 |
|---|---|
| `neuracpu/onnx_embedder.py`（新規） | ONNX と tokenizer.json を読み、mean pooling と正規化をする。`cpu_reranker.py` と同じ読み込み方（スレッド数、`CPUExecutionProvider` だけ） |
| `neuracpu/search_server.py` | `--embed-model` の解析、`Service.embed(texts, model=None)`、`health_payload` の `embed_models`。追加のモデルにも `FairLock` を使い、検索と同時に CPU を取り合わないようにする |
| `tests/test_search_server.py` | `model` なしで今と同じ答え、知らない名前で 400、`/health` の形、`embedding_id` がファイルの場所を含まない、読めないモデルで検索が続く |
| `SPEC.md` 3.6・4.3 | API 1.3 の説明 |

## 4. 重さ

- メモリ: 検索のモデルに加えて、追加のモデルの分が増える。埋め込みだけのプロセスの最大は、ruri-v3-130m の Q8_0 で約 430 MB、bge-m3 で約 870 MB だった（Python 自体の約 50 MB を含む。[embedding_models.md](embedding_models.md) の表）。ONNX の int8 も同じくらいの見込み（測っていない）
- 速さ: 短い発言1つで ruri-v3-130m は中央値 32 ms（同じ表）。判定のために発言ごとに1回呼ぶなら問題にならない
- 使わない時は `--embed-model` を書かなければ、今と同じメモリのまま

## 5. 決めていないこと

- GGUF のフォルダも受け付けるか（受け付けるなら、`tokenizer.json` を一覧の `tokenizer` と同じ形で使う）
- 追加のモデルを、使われない時に外すか（今は外さない案。外すと次の要求で読み込みの待ちが出る）
- 学習の手順と例文の形は、使う側の文書に書く（NeuraCPU には書かない）
