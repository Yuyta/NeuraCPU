# 設計案: 主張が根拠から言えるかの点数を返す `/verify`

状態: 調査と案（実装していない）。2026-12-19。候補のモデルは取得も計測もしていない。大きさとライセンスは Hugging Face の表記で確かめた。

## 1. 目的

使う側のアプリは、LLM の返事の文ごとに「渡した根拠から言えるか」を確かめたい。今は、文字の重なりや
「数字が根拠のどこかにあるか」で見ていて、言い換えた正しい答えや、資料の語を並べた作り話に弱い。
判定のモデルは検索のモデルと同じくサーバーで動かすものなので、NeuraCPU に API として置く案を考える。

**並べ直しのモデル（`bge-reranker-v2-m3`）は代わりにならない。** あれは「質問と箇所が関係あるか」を採点する。
根拠と同じ話題で、数や結論だけが違う文（「重さは約2キログラム」と「重さは約5キログラム」）にも高い点を付ける。
要るのは「根拠から言える（含意）」「根拠と食い違う（矛盾）」「根拠からは言えない（中立）」を分けるモデルである。

## 2. 候補のモデル

| モデル | 大きさ | ライセンス | 学習の言語 | CPU・16GB で | 見込み |
|---|---|---|---|---|---|
| [MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) | 2.8億。ONNX の int8 が 339 MB | MIT | 26言語の NLI（日本語を含む） | 動く。onnxruntime と tokenizers（今の任意の依存）で足りる | **第一候補。** XNLI で英語以外 0.74〜0.83。日本語の点数は公表されていない |
| [cyberagent/xlm-roberta-large-jnli-jsick](https://huggingface.co/cyberagent/xlm-roberta-large-jnli-jsick) | 5.6億。fp32 で 2.2 GB（ONNX は無く、書き出しが要る） | CC BY 4.0 | 日本語（JNLI、JSICK） | int8 にすれば 600 MB 前後の見込み。fp32 のままは重い | **第二候補。** 日本語で学習した唯一の大きめの候補。JNLI と JSICK は短い文の組なので、長い根拠では未知 |
| [akiFQC/bert-base-japanese-v3_nli-jsnli-jnli-jsick](https://huggingface.co/akiFQC/bert-base-japanese-v3_nli-jsnli-jnli-jsick) | 1.1億、445 MB | CC BY-SA 4.0 | 日本語（JSNLI、JNLI、JSICK） | 軽いが、区切りに MeCab（fugashi、unidic）が要る。tokenizer.json が無い | 依存が増えるので後回し。ライセンスは継承の条件付き |
| [MiniCheck](https://github.com/Liyan06/MiniCheck)（RoBERTa-L・DeBERTa-v3-L 3.55億、Flan-T5-L 7.7億） | 1.4〜3.1 GB | MIT | 英語 | 動く | **日本語には使えない見込み。** Flan-T5 の語彙は日本語の多くを持たない。英語へ訳すには外のサービスか別の大きなモデルが要る |
| [Bespoke-MiniCheck-7B](https://huggingface.co/bespokelabs/Bespoke-MiniCheck-7B) | 7B | CC BY-NC 4.0 | 英語 | 量子化しても約 4.5 GB。1件に数秒 | 商用で使えず、重い。外す |
| [vectara/hallucination_evaluation_model](https://huggingface.co/vectara/hallucination_evaluation_model)（HHEM-2.1-Open） | Flan-T5-base、439 MB | Apache-2.0 | 英語 | 動く | 多言語版は有料。外す |
| [ibm-granite/granite-guardian-3.2-3b-a800m](https://huggingface.co/ibm-granite/granite-guardian-3.2-3b-a800m) | 3B（動くのは約8億） | Apache-2.0 | 主に英語 | GGUF にできれば動くが、LLM と同じ重さ | 生成型の判定。同じ重さなら使う側の LLM に聞く方が素直 |

MiniCheck の論文は、7.7億のモデルで GPT-4 と同じくらいの正しさを、ずっと安く出したと報告している（[MiniCheck](https://arxiv.org/abs/2404.10774)）。
同じ考え方（主張と根拠の組を、含意の判定モデルで採点する）を、日本語を学習した NLI のモデルで行うのがこの案である。

**NLI のモデルが苦手なもの:** 数の取り違え（「13回」と「10回」）は、文の意味が近いので見逃しやすい。数は、使う側が
事実の層から差し込むか、規則で照らす方が確かである。`/verify` は文の中身（何が、どうした）を見る役に絞る。

## 3. API の案（API 1.3 の候補）

```json
POST /verify
{"claims": ["この製品の重さは約2キログラムです。", "..."],
 "evidence": ["根拠の箇所1", "根拠の箇所2"]}
→
{"ok": true, "verifier_id": "mdeberta-nli-0c1d2e3f4a5b",
 "results": [{"supported": 0.91, "contradicted": 0.03, "evidence_index": 1},
             {"supported": 0.12, "contradicted": 0.71, "evidence_index": 0}]}
```

- `results` は `claims` と同じ順。`supported` は含意の確率、`contradicted` は矛盾の確率（中立は残り）
- 根拠が長い時は、モデルの読む量（512 トークン）に収まるよう文の切れ目で分け、組ごとに採点して `supported` の一番高い組を返す（MiniCheck と同じやり方）。`evidence_index` はその組の根拠の番号
- しきい値は返さない。何点で「言える」とするかは使う側が自分の質問で決める（誤りの重さが種類で違うため）
- 上限: `claims` は 16 文、`evidence` は 8 件・合わせて 4000 字。超えたら切り詰めずに 400 で断る（`/embed` と同じ）
- `verifier_id` はモデルのファイルのハッシュから作る。モデルが替わると点数の尺度が変わるので、使う側はしきい値を測り直す

`GET /health` には、`--verifier` で読み込めた時だけ機能の名前を足す。

```json
{"features": [..., "verify"], "verifier_id": "mdeberta-nli-0c1d2e3f4a5b"}
```

- 起動の指定 `python -m neuracpu serve ... --verifier mdeberta-nli`。書かなければ読み込まない（メモリを使わない）
- 今までの使う側は `/verify` を呼ばないので、何も変わらない

## 4. 実装の置き場所（決まった後）

| 場所 | 変更 |
|---|---|
| `neuracpu/nli_verifier.py`（新規） | ONNX の NLI モデルと tokenizer.json を読み、組を採点する。`cpu_reranker.py` と同じ取得（版と SHA-256 を固定して `models/verifier/` へ）とスレッドの扱い |
| `neuracpu/search_server.py` | `--verifier`、`POST /verify`、`/health` の `verify` と `verifier_id`。`FairLock` で検索と順番に使う |
| `tests/test_search_server.py` | 上限、順番、`features` の有無、読めない時に `/verify` が 503 で検索は続くこと |
| `SPEC.md` 3.6・4.3・4.5 | API、モデルの版とライセンス |

## 5. 決める前に測ること

実装の前に、上の第一・第二候補を測って選ぶ。測るのは NeuraCPU の中の小さなスクリプトで、データはリポジトリに入れない。

1. **日本語の NLI の正解率**: JGLUE の JNLI の検証用（公開、CC BY-SA 4.0）で、3つのラベルの正解率
2. **返事の文と根拠の組**: その場で作った架空の 60 組ほど。正しい言い換え、数の違い、否定、主語の取り違え、根拠にない付け足し、無関係、を同じ数ずつ。含意の点数で「言える」と「言えない」を分けた時の AUC と、誤って通す割合を 5% 以下にした時に通る正しい文の割合
3. **重さ**: 読み込んだ後のメモリの増え方（目安 600 MB 以下）と、主張1文・根拠2件で何ミリ秒か（目安 300 ms 以下）。並べ直しのモデルを測った時は、メモリの空きが約 320 MB まで減って採用しなかった。同じ基準で見る

どちらの候補も 2 で使える点数が出なければ、`/verify` は作らず、迷う時だけ使う側の LLM にはい・いいえで聞く道（使う側だけで済む）を勧める。

## 6. 確かめていないこと

- どの候補も、日本語の長い根拠と LLM の返事の組での正しさは公表されていない
- mDeBERTa の 2mil7 は、日本語を機械翻訳した NLI のデータで学習している。訳の癖が判定に出るかは測るまで分からない
- xlm-roberta-large を int8 にした時の正解率の落ち方
