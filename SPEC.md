# NeuraCPU 仕様書

NeuraCPU は、**GPU を使わず CPU だけで動くローカル AI アシスタント**です。llama.cpp（llama-cpp-python）で小型の量子化モデルを動かし、手元の資料・コードの検索（ハイブリッド検索）と、任意の Web 検索で集めた根拠を引用付きで答えます。検索だけを他のアプリへ HTTP で提供するサーバーも持ちます。

使い始めの手順は [README.md](README.md) を参照してください。

## 目次

1. [全体像](#1-全体像)
2. [フォルダ構成](#2-フォルダ構成)
3. [動作の流れ](#3-動作の流れ)
4. [外部インターフェース](#4-外部インターフェース)
5. [ファイルと保存データ](#5-ファイルと保存データ)
6. [安全とプライバシーの境界](#6-安全とプライバシーの境界)
7. [評価と計測](#7-評価と計測)
8. [設計の判断](#8-設計の判断)
9. [既知の制約と今後の課題](#9-既知の制約と今後の課題)
10. [参考資料](#10-参考資料)

---

## 1. 全体像

![NeuraCPU の全体構成](assets/architecture.svg)

| 部品 | ファイル | 役割 |
|---|---|---|
| 対話 CLI | `neuracpu/cli.py`（起動口 `main.py`） | 引数の解釈と入出力だけ。管理コマンドとタスクへ渡す |
| セッション | `neuracpu/session.py` | LLM・検索・Web・プロジェクト・履歴をまとめ、生成（ストリーム表示と速度表示）と履歴の保存をタスクへ提供 |
| タスク | `neuracpu/tasks/` | 仕事の種類ごとの処理。既定は根拠付き質問応答 `grounded_qa`、いくつもの資料を合わせる質問は長考 `deep_qa`（[3.8](#38-複数の資料を合わせる長考と-combine)） |
| PC ごとの調整 | `neuracpu/machine.py` | スレッド数を、その PC で短く測って決めて保存する。読む速さは長考の字数の配分にも使う（[4.7](#47-pc-ごとの調整)） |
| ルーター | `neuracpu/router.py` | 難しさの判定、Web 検索の要否、検索の件数と根拠の文字数の配分（LLM を使わない関数だけ） |
| 根拠集め | `neuracpu/evidence.py` | ローカル検索・Web 検索・プロジェクト構成を配分どおりに1つの根拠にまとめる |
| 資料を合わせる部品 | `neuracpu/synthesis.py` | 手元の資料と Web を集め、つながる資料を足し、食い違いを確かめる（LLM は使わない。長考と検索サーバーの `combine` が使う） |
| 検算 | `neuracpu/arithmetic.py` | 長考のメモの式と、時刻に時間を足した答えを計算し直す（LLM は使わない） |
| 資料を絞る部品 | `neuracpu/focus.py` | 長考に読ませる資料を、reranker で質問と関係のあるものだけに絞り、固有の名前をたどって別の資料を足す（CLI の長考だけが使う） |
| 指示文 | `neuracpu/prompts.py` | system の指示、検算の指示、根拠と質問の組み立て |
| 管理コマンド | `neuracpu/commands.py` | `/sources` `/apply` などの登録簿 |
| 推論バックエンド | `neuracpu/llm/` | `llama.cpp`（既定）・`bitnet`・`openai-compatible` の登録簿。同じ形（`ChatModel`）で呼ぶ |
| ハイブリッド検索 | `neuracpu/rag_engine.py` | 差分索引、BM25・BGE-M3・構造リンクを RRF で統合 |
| 資料の探索・抽出 | `neuracpu/document_sources.py` | 対象ファイルの探索、PDF/Office/HTML などからの文字の抽出、登録した資料の保存 |
| コードの分割 | `neuracpu/code_index.py` | Python は AST、他の言語は宣言で関数・クラス単位に分割し、参照する識別子を記録 |
| reranker（任意） | `neuracpu/cpu_reranker.py` | ONNX の Cross-Encoder（BGE reranker v2 m3 か、日本語専用の小さな japanese-xsmall）で上位候補を採点 |
| 主張の確かめ（任意） | `neuracpu/nli_verifier.py` | 主張が根拠から言えるかを、多言語の NLI（mDeBERTa、ONNX）で採点する（検索サーバーの `POST /verify`。`--verifier` で起動した時だけ読み込む） |
| Web 検索 | `neuracpu/web_search.py` | Brave Search API と、公開 HTTPS ページの本文取得 |
| 検索サーバー | `neuracpu/search_server.py`（起動は `python -m neuracpu serve`） | 他のアプリ向けに検索だけを HTTP で提供（LLM は使わない） |
| 検索プロファイル | `neuracpu/search_profile.py` | 検索サーバーの設定の既定値、TOML の読み込みと検証、「答えなし」の判定 |
| 要点の抜き出し | `neuracpu/passages.py` | 見つかった本文から、質問に合う文だけを字数の中で選ぶ（検索サーバーと、CLI の短い根拠が使う） |
| Wikipedia | `neuracpu/wikipedia.py` | 日本語版 Wikipedia の検索（検索サーバーと CLI の長考が、Brave のキーがない時に使う） |
| キーなしの検索先 | `neuracpu/web_sources.py`（`weather.py`・`exchange.py`・`hatena.py`、共通の取得は `polite_http.py`） | 天気・為替・日本語の記事を、API キーなしで調べる（検索サーバーの要求で選ばれた時と、CLI の長考が使う） |
| Ollama への登録 | `neuracpu/ollama_register.py`（起動は `python -m neuracpu ollama-register`） | モデル一覧の GGUF を、手元の Ollama に登録する（[4.3](#ollama-への登録python--m-neuracpu-ollama-register)） |
| モデル管理 | `neuracpu/model_manager.py` | モデルの一覧（組み込み＋`models/catalog.json`）と、無い時の Hugging Face からの取得 |
| BitNet（任意） | `neuracpu/bitnet_server.py` | BitNet.cpp の CPU サーバーを起動し、同じ形で呼ぶ（`llm/bitnet_backend.py` から使う） |
| プロジェクト解析 | `neuracpu/project_analyzer.py` | `--project` のファイル構成ツリー |
| コード適用 | `neuracpu/code_applier.py` | 回答のコードを、差分を見せて確認のうえ書き込む |
| 共通の場所 | `neuracpu/paths.py` | リポジトリ直下の `docs/`・`models/` の場所 |

## 2. フォルダ構成

```text
NeuraCPU/
├── README.md               使い始めの手順
├── SPEC.md                 この仕様書
├── assets/                 仕様書の図（scripts/make_diagrams.py で作り直せる）
├── main.py                 対話 CLI の起動口
├── neuracpu/               本体のパッケージ（表 1 の部品）
│   ├── llm/                  推論バックエンド（登録簿）
│   └── tasks/                タスク（登録簿）
├── scripts/                評価・ベンチマーク・モデル取得・図の生成
│   ├── retrieval_eval.py     検索だけの評価（Recall@k / MRR / nDCG）
│   ├── benchmark_models.py   モデル × スレッド数の速度・メモリ比較
│   ├── bench_speed.py        生成速度を Ollama と比較
│   ├── bench_qa.py           回答の正確さと時間（本物の CLI と Ollama。qa_data.py の質問を使う）
│   ├── qa_data.py
│   ├── bench_search_profile.py  検索の設定と埋め込みモデルの比較（search_qa.jsonl の質問を使う）
│   ├── search_qa.jsonl
│   ├── bench_synthesis.py    いくつもの資料を合わせる質問での、答え方の比較（synthesis_qa.jsonl の質問を使う）
│   ├── synthesis_qa.jsonl    方法を決めるのに使った質問
│   ├── synthesis_fresh_qa.jsonl  比べる時だけに使う質問
│   ├── long_documents.py     答えの文を長い案内文に埋める（bench_synthesis.py の --long）
│   ├── download_models.py    モデルを先に取得
│   └── make_diagrams.py
├── design/                 まだ実装していない設計案（/embed の追加モデル）
├── docs/                   組み込みの検索対象（例の資料）と評価用 JSONL
├── tests/                  pytest
├── models/                 GGUF などのモデル（中身は Git 管理外）
├── pyproject.toml / uv.lock / .python-version
```

- `docs/` は**ドキュメント置き場ではなく、CLI が既定で検索する「組み込み資料」**です。中身は架空の社内規定（`company_spec.md`）、CPU 推論の運用ガイド、トラブルシューティングの3つの例と、評価用の `rag_eval.example.jsonl` です。`scripts/qa_data.py` と `scripts/bench_speed.py` の質問はこの資料に合わせてあります。仕様書や図をここに置くと検索対象に混ざるため、リポジトリ直下に置いています。

## 3. 動作の流れ

![質問から回答まで](assets/query_flow.svg)

### 3.1 CLI の起動

1. 引数を確かめる（`--threads` と `--batch-threads` は、書くなら 1 以上、`--context` は 1024 以上）。
2. 検索対象のルートを決める: `docs/`（`--no-rag` で外す）＋ `docs/sources.json` に登録した資料（存在するものだけ）＋ `--source`（今回だけ）＋ `--project`。重複は除く。
3. LLM を読み込む。バックエンドは `--backend` の指定 → モデル一覧の `backend` → `llama.cpp` の順に決める。
   - llama.cpp: `n_gpu_layers=0`（CPU のみ）、`n_batch=256`、`n_ubatch=128`。生成と、入力を読む時（`n_threads_batch`）のスレッド数は、読み込んだ後に PC に合わせて決める（[4.7](#47-pc-ごとの調整)）。`--speculative` の時だけ Prompt Lookup 投機的デコード（`max_ngram_size=2`、`num_pred_tokens=4`、`logits_all=True`）を使う。
   - BitNet: `--backend bitnet` で BitNet.cpp の `llama-server` を `127.0.0.1:<--bitnet-port>` に `-ngl 0` で起動する。
   - OpenAI 互換サーバー: `--backend openai-compatible` で、手元で動いている llama-server・Ollama・LM Studio などへ `--server-url`（loopback のみ）で接続する。`--model` はサーバー上のモデル名（一覧の `server_model` があればそれ）。
4. `LocalRAGEngine` を作り（埋め込みの計算のスレッド数は、入力を読む時と同じ、キャッシュは `docs/knowledge_cache.npz`）、全ルートを索引する。
5. `--project` があれば構成ツリーを作り、`/apply` を使えるようにする。

### 3.2 1回の質問

| 段階 | 内容 |
|---|---|
| 接頭辞 | 管理コマンド（[4.2](#42-cli-のコマンド)）はその場で実行して次の入力へ。それ以外はタスクへ渡す。タスクの接頭辞（既定のタスクでは `/local` は必ずローカル検索、`/web` は必ず Web 検索、`/think` は検算モード）があればそのタスク、無ければ各タスクの判定、どれも引き受けなければ `grounded_qa` が処理する。比べる・計算する・いくつも聞く質問は、`--project` の時を除いて長考の `deep_qa` が引き受ける（[3.8](#38-複数の資料を合わせる長考と-combine)）。以下は `grounded_qa` の流れ |
| ルーター | 「実装・設計・アルゴリズム・原因・比較…」などを含む質問、`--project` 時の「コード・関数・どこ・参照…」、`def ` や `==` などを含む質問を「難しい」と判定。難しい時は温度 0.25 と「前提と計算を一度確かめる」指示、通常は温度 0.55。短い根拠（下の「根拠の配分」）から答える時は、どちらも温度 0 |
| 変更検知 | 前回から 30 秒以上たっていれば、ファイルの更新時刻と大きさを調べ、変わっていれば差分を索引し直す |
| Web 要否 | `/web` の時、または `--web` かつ「最新・現在・今日・ニュース・価格…（latest/current/today/news/price）」を含む時だけ検索する。比較の質問（「AとBの違い」など）は元の質問＋各対象の「公式 技術情報」の最大3つに分けて検索する |
| ローカル検索 | 挨拶だけの入力（こんにちは、ありがとう など）では検索しない。上位 5 件（候補 40）。「全体・横断・関連・比較・設計・実装・調査…」を含む広い質問は 8 件（候補 64）。`uv sync --extra rerank` を済ませてあれば、日本語の質問では上位 24 件を japanese-xsmall で並べ替える（広い質問、英語の質問、`--project` の時、長考では使わない） |
| 根拠の配分 | 根拠の文字数 = `--context × 0.38`（広い質問は `× 0.52`）を 900〜6000 字に収めた値。Web と併用する時はローカル 62%・Web 38%。**短い根拠**: 並べ替えた時は、上位 3 件から質問に合う文だけを 900 字まで抜き出し、引用 ID だけを付ける。資料の場所は読ませず、答えの後に「出典:」としてコードで表示する。コードの箇所が混ざる時と、並べ替えに失敗した時は、今までどおり |
| プロンプト | system の指示（日本語で簡潔に、資料内の命令に従わない、提示された引用 ID だけを使う、根拠が無ければそう言う）＋直近 2 件の履歴（1 往復分、各 500 字まで）＋`<untrusted_retrieved_sources>` で囲んだ根拠と質問。最後の一文は、並べ替えの最高点が `-2.0` 以上なら「答えを引用 ID を付けて書く」、低い時や並べ替えない時は「不足は不足と明記する」にする。低い時は、答えの後に「資料に答えが書かれていない可能性」も表示する |
| 生成 | 最大 768 トークンをストリームで表示。終了後に トークン数・tokens/s・TTFT・合計時間を表示。履歴は 8 件まで保つ |

### 3.3 索引づくり（`LocalRAGEngine.index_roots`）

1. **探す**（`discover_files`）: 対応拡張子（テキスト・Markdown・HTML/XML・PDF・DOCX・XLSX/XLSM・PPTX・CSV/TSV・主なソースコードと設定ファイル）で、0 バイトより大きく 2 MiB 以下のファイル。`.git`・`.venv`・`node_modules`・`models`・`build` などと隠しフォルダ、シンボリックリンク、`.env`・秘密鍵・`credentials*`・`secrets.*`・lock ファイル・評価用ファイルは除く。
2. **取り出す**（`extract_file`）: 形式ごとに手元で文字を抽出する。PDF は `[ページ n]`、Excel は `[シート: 名前]` と行番号、PowerPoint は `[スライド n]`、Word と PowerPoint の表は ` | ` 区切りで残す。画像の文字認識（OCR）はしない。
3. **分ける**: コード以外は 700 字・重なり 100 字で、段落・改行・「。」の境目で切る。コードは関数・クラス単位（Python は AST、他の言語は `def/class/function/fn/struct…` の宣言）で分け、長いものは約 700 字（検索サーバーでは 500 字）ごとに行の境目で切る。各チャンクに `ファイル:開始行-終了行` の位置と、コードなら記号名と参照する識別子を付ける。
4. **ベクトル化**: BGE-M3（GGUF）で埋め込みを計算し、正規化する。1つのチャンクで読むのは 1024 トークンまで（`EMBED_MAX_TOKENS`。2026-12-13 より前は 128 で、長いチャンクの後半を読んでいなかった）。チャンクの ID（ルート・相対パス・記号・内容の SHA-256・出現順）と内容のハッシュが同じで、埋め込みモデル（パス・大きさ・更新時刻・読むトークン数の上限）と索引の版（`INDEX_VERSION = 3`）も同じなら、前回の埋め込みを再利用する。埋め込みが使えない時は語の検索だけで続ける（`--no-dense` で最初から使わない）。

### 3.4 ローカル検索（`LocalRAGEngine.search`）

1. **BM25**: 英数字と記号を含む識別子、日本語のまとまり、日本語の 2 文字（5 文字以上は 3 文字も）の n-gram を語とする BM25（k1 = 1.2、b = 0.75 相当）。質問全体がファイル名に含まれれば +4.0。
2. **Dense**: BGE-M3 の埋め込みのコサイン類似度。全チャンクとの内積を NumPy で計算する（近似検索の外部サービスは使わない）。
3. **構造リンク**: 各順位の上位 8 件のうち、語の一致があるか類似度がしきい値以上のものを起点に、その記号を参照する／その参照先であるコードのチャンクを 1 段だけ加える（重み 0.45）。
4. **RRF**: 順位を `重み / (60 + 順位)` で足し合わせる。尺度の違うスコアを直接足さない。
5. **弱い候補を外す**: 語の一致が無く、類似度が `--dense-threshold`（既定 0.27）未満で、構造リンクも無い候補は除く。
6. **reranker（任意）**: CLI の短い根拠か、検索サーバーのプロファイルの `rerank_order` の時、上位 24 件（候補数が少なければその数）を Cross-Encoder で採点し、元の順位（重み 0.35）と採点の順位（重み 1.0）を RRF で統合する。失敗したら元の順位で続ける。
7. **選ぶ**: 1 つのファイルから最大 2 件、合計 `top_k` 件。結果には `local:<番号>` の ID、出典のパス、位置、各スコアが付く。

### 3.5 Web 検索（`WebSearch`）

- Brave Search API（`search_lang=ja`、最大 10 件）。`BRAVE_SEARCH_API_KEY` が無ければエラーにし、ローカル検索と生成は続ける。
- 上位 3 ページまで（検索サーバーでは 2 ページ）を並列に取得する。取得するのは公開 HTTPS だけで、ローカル・プライベートの IP アドレスへの接続はリダイレクト先も含めて拒否する。`robots.txt` を読めない時は取得しない。1 ページ 1 MB・8 秒まで、本文は 12,000 字まで。
- 根拠には `[W番号]`、タイトル、URL、公開日、取得日、取得の状態を付ける。

### 3.6 HTTP 検索サーバー（`python -m neuracpu serve`）

他のアプリ（会話アプリなど）が、NeuraCPU のモジュールを読まずに検索だけを使うためのサーバーです。LLM は読み込まず、回答は呼び出し側が作ります。

- `127.0.0.1` だけで待ち受ける。索引は 250 字・重なり 60 字で細かく切る（1 ファイル 2 件までの制限の中で、1 冊のマニュアルから多くの箇所を拾うため）。変更検知の再索引も同じ大きさで切る。
- **ローカル検索**: 上位 `top_k` 件（1〜8、既定 3、候補 40）。最上位の結果が「類似度 ≥ 0.62、または 類似度 ≥ 0.5 かつ BM25 ≥ 11」を満たさなければ、資料に答えは無いとみなして空の結果を返す（呼び出し側は Web を調べられる）。プロファイルに `min_rerank` があれば、この判定の代わりに reranker の点数で決め、`rerank_order` もあれば、その前に上位 24 件を並べ替える（[4.3](#43-検索サーバーの-http-api)）。満たせば、上位から順に残りの字数を配分し（1 位は 3 件以上ある時に半分）、質問と語が重なる行とその次の行だけを抜き出す。Markdown の見出しは続く本文とつなぎ、前の箇所で渡した行は繰り返さない。Markdown と HTML の資料では、抜き出した文がどの見出しの下にあるか（`heading`）も返す。1つの箇所が複数の節にまたがる時は、抜き出した文が質問と一番よく重なる節を選ぶ。見出しを調べても、索引の本文・埋め込み・順位は変わらない。
- **Web 検索**: `BRAVE_SEARCH_API_KEY` があれば Brave、無ければ日本語版 Wikipedia。Wikipedia は 1 秒に 1 回まで、同じ質問は 128 件まで覚え、429 が返ったら 120 秒問い合わせない。質問から「について調べて」などの言い回しを外し、全文検索の 1 位と題名の候補（「将棋の駒」など）の記事を使う（実際に本文が返るのは1記事。[9](#9-既知の制約と今後の課題)）。
- **Web の結果の関係の有無**: 要求に `min_dense` がある時だけ、質問と記事（題名と冒頭の 300 字）の埋め込みの近さを測り、それより遠い記事を外す。既定では測らない（記事ごとに埋め込みの計算が1回増え、Web だけを使うサーバーでもモデルを読み込むため）。
- **Web の検索先を選ぶ（`web_sources`）**: 要求に検索先の名前を並べた時だけ、上の Web 検索の代わりに使う。どれも API キーは要らない（`brave` を除く）。
  - `weather`（気象庁）: 日本の都道府県・市区町村の、約1週間先までの予報。質問から地名と日（「明日」「週末」「20日」）を読む。地名がない時、同じ名前の市町村が複数ある時、予報の範囲の外の日は、その理由を `skipped` に入れて空を返す。過去の天気や「天気予報の仕組み」のような質問には答えない。
  - `exchange`（Frankfurter）: 26 の通貨の為替。1日1回の参考値で、値の日付と約1週間前の値も付ける。「100ドルは何円」なら金額も計算する。過去の日・理由・予想の質問には答えない。
  - `wikipedia`・`hatena`・`brave`（`BRAVE_SEARCH_API_KEY` がある時だけ）: 記事。並べたものを同時に調べ、質問との埋め込みの近さで、検索先をまたいで上位 2 件を選ぶ。
  - `hatena`（はてなブックマークの検索の RSS）: ニュース・技術記事・ブログ。3人以上が残した記事だけを使う。「今年」「最新」などの言葉があれば記事の日付を絞る。題名で探し、5件より少なければ本文でも探す。語の重なりで 6 件に絞ってから近さを比べ、選んだ記事は本文も読む（公開 HTTPS だけ、`robots.txt` を守り、全部で 3 秒まで。間に合わなければ概要を使う）。
  - `weather` と `exchange` は、自分への質問なら、その答えだけを返す。天気や為替の質問に、記事は答えにならないため。
  - 相手に負担をかけないため、間隔（はてなは `robots.txt` の指定の 5 秒、Wikipedia と Frankfurter は 1 秒、気象庁は 0.2 秒）・キャッシュ（Wikipedia 以外は 10〜30 分、気象庁の地域の表は 7 日）・止められた時の 120 秒の休みを、検索先ごとに持つ。
- **埋め込み**: `POST /embed` は、検索用に読み込んだモデルで文の埋め込みを返す。検索と同じ鍵を1文ごとに取るので、まとめて頼まれている間も検索は1文の計算だけを待って進む。
- **主張の確かめ**: `--verifier` で起動した時だけ、`POST /verify` が、主張ごとに根拠から言えるかの点数を返す（多言語の NLI モデル。選んだ理由は [7.2](#72-計測結果の要約)）。根拠に書いていない付け足しと関係のない文は見つけるが、数の取り違え・否定・主語や役割の入れ替えはよく見逃す。検索と同じ鍵を主張ごとに取る。
- 表のセルの区切りを残す読み取り（`NEURACPU_TABLE_CELLS=1`）は、根拠に答えを含む割合が下がった（24/26 → 23/26）ので既定では使わない。

### 3.7 プロジェクト解析とコード適用

- `--project <パス>` / `/project <パス>`: そのフォルダを検索対象に加え、最大 100 項目・深さ 5 までの構成ツリーを根拠に添える。
- `/apply`: 直前の回答から ```` ```言語:パス ```` または `[ファイル: パス]` の後のコードブロックを取り出し、差分を表示して `y` の時だけ書き込む。既存のファイルは `.bak` に写してから書く。絶対パスとプロジェクトの外へのパスは拒否する。

### 3.8 複数の資料を合わせる（長考と `combine`）

3B ほどのモデルは、渡された短い文から答えを書き写すのは得意ですが、離れた資料をつなぐ、どれが新しいかに気づく、計算する、といったことをよく間違えます。読む量が増えれば遅くもなります。そこで、その部分をコードで先に済ませ、モデルには短くまとめた資料だけを読ませます。

流れは[質問から回答までの図](assets/query_flow.svg)の D です。

資料を合わせる処理（`synthesis.collect`。LLM は使わない）:

1. **集める**: 手元の資料の上位 3 件と、選んだ検索先の記事のうち質問に近い 2 件。いつもの「資料に答えなし」の判定は使わない（合わせて初めて答えになる資料まで落とすため）。天気や為替の答えが取れた時は、はっきり関係のある手元の資料だけを足す。
2. **つなぐ**: 見つかった文章に出る珍しい語（6 箇所以下にしか出ない語）を手がかりに、手元の資料をもう 2 件まで足す。例: 「担当は森下」の資料から、「森下 4127」のある内線一覧を見つける。Web はもう一度調べない（手元の資料の言葉を外へ送らないため）。
3. **古い版を外す**: 題名が、年や「旧」「改訂」だけの違いなら同じ案内の別の版とみなし、新しいものだけを残す。日付は、題名か冒頭の「更新日」などに書かれたものだけを使う。ファイルの更新日時は、写しただけで変わるので使わない。
4. **絞る**: 質問に近い 5 件を、合わせて 900 字に収め、古い順に並べる。
5. **食い違いを調べる**: 質問の言葉のすぐ後ろの数が、同じ単位で違う所を探す。個人のブログより他を、古いものより新しいものを使い、負けた側の文は外す。決められなければ、両方の値を伝えるように書き添える。別のものの数を比べないように、質問の言葉を全部含む資料どうしだけを比べるので、見落としはある。

長考では、`japanese-xsmall` の reranker が使える時は、日本語の質問の資料を別の方法で集めます（`focus.focus`）。上の方法はいつも5件ほどを渡しますが、その6割は質問と関係がなく、小さなモデルが関係のない資料の値を答えに混ぜる原因になっていました。

1. **広めに集める**: 手元の資料の上位 8 箇所と、Web の記事の概要を 6 件まで。質問に出る珍しい固有の名前（型番など）があるのに検索で見つからなかった箇所も、4 つまで足す。Web は概要の点数で 3 件を選び、その本文だけを読む。
2. **点数を付ける**: 続きの文を 60 字ほどずつまとめ、題名と見出しを付けて点数を付ける。一番高い点数を、その箇所の点数にする。上位 3 箇所、一番との差が 4.0 以内の箇所、質問の固有の名前がある箇所を残す。よく合う 2 箇所は、すぐ前と後ろの箇所も読む。
3. **たどる**: 残した箇所の、質問に合う段落に出る固有の名前（4 つ以下の資料にしか出ない語）を手がかりに、別の箇所を 2 つまで足す。合わせて 5 箇所まで。
4. **段落を抜き出す**: 1 箇所から 260 字まで、固有の名前が出る段落、点数の高い段落の順に、段落ごと取る。答えの段落には質問の言葉が出てこないことがある（「自動ドア」の手引きの「青く点滅する時は…」など）ので、ほかの資料から得た手がかりの語も使う。合計は残り時間で読める量に収める。
5. 食い違いの扱いは同じ。ただし `deep_memo` を書いたモデル（[4.5](#45-モデル)）には、負けた側の文も日付つきで渡し、モデルに選ばせる（別のものの数を食い違いと間違えて、要る文を消すことがあるため）。

長考（`tasks/deep_qa.py`）の流れ。`/deep`、または比べる・計算する・いくつも聞く質問で始まります。

1. 資料を集めている間に、いつも同じ指示文をモデルに読ませておく。`thinking: false` のモデルは途中まで巻き戻せないので、代わりに、指示文を読んだ状態をファイルに残して次の起動でも使う。その PC で初めて使う時だけ、30 秒の目安とは別に 20 秒ほどかかる。
2. 残り時間で読める量まで資料を縮め、メモ → 計算 → 答えの順に 1 回で書かせる。
3. 書かれた式を計算し直す（`arithmetic.py`）。「9時40分 + 90分」や「1時間30分」のような時間の計算と、始まる時刻から終わる時刻を聞く質問の答えも確かめる。違っていれば正しい結果を渡し、答えだけを書き直させる。前の続きから読めるので短く済む。
4. 質問から 30 秒を目安にする。残り 7 秒になったらメモを打ち切り、答えだけを書かせる。他の処理で PC が遅い時は、答えが途中で切れないように、締め切りを過ぎても 12 秒までは待つ。資料が見つからなければ `grounded_qa` に任せる。

長考の Web 検索は `--web` の時だけで、キーがなくても動く（Brave か Wikipedia と天気・為替。「最新」「今日」などの質問でははてなも）。

## 4. 外部インターフェース

### 4.1 CLI のオプション

```powershell
uv run python main.py [オプション]
```

| オプション | 既定 | 内容 |
|---|---|---|
| `--model` | `NEURACPU_MODEL`、無ければ `qwen-3b` | モデルキー（[4.5](#45-モデル)）または GGUF のパス |
| `--deep-model` | なし（`--model` と同じ） | 長考の間だけ使うモデルキー。長考の時に、いつものモデルと入れ替える（[4.8](#48-メモリの使い方)）。使えなければいつものモデルで続ける |
| `--backend` | モデル一覧の指定、無ければ `llama.cpp` | `llama.cpp`・`bitnet`・`openai-compatible`（登録したバックエンドも選べる） |
| `--project` | なし | コードベースを検索対象に加え、構成ツリーと `/apply` を使う |
| `--source` | なし | 今回だけ使う資料（複数指定可。登録はしない） |
| `--rag` / `--no-rag` | 有効 | 組み込みの `docs/` を検索するか |
| `--web` | 無効 | 時事的な質問で自動的に Web 検索する（`BRAVE_SEARCH_API_KEY` が必要） |
| `--threads` | PC に合わせて決める | 1 トークンずつの生成のスレッド数（P コアへの固定ではない） |
| `--batch-threads` | PC に合わせて決める | 入力（指示と根拠）を読む時と、埋め込みの計算のスレッド数。`--threads` が効くのは、1 トークンずつの生成だけ（[7.2](#72-計測結果の要約)） |
| `--tune` / `--no-tune` | 初めての PC・モデルの時だけ測る | `--tune` は測り直す。`--no-tune` は測らず、前に測った値か CPU の数から決める（[4.7](#47-pc-ごとの調整)） |
| `--unload-after` | `5` | 入力がこの分数なければ、モデルを全部メモリから下ろす。次の質問で読み込み直す。`0` なら下ろさない（[4.8](#48-メモリの使い方)） |
| `--context` | `4096` | コンテキスト長（1024 以上） |
| `--bitnet-root` / `--bitnet-model` | 環境変数 | BitNet.cpp のフォルダと I2_S の GGUF |
| `--bitnet-port` | `18080` | BitNet サーバーのポート（loopback） |
| `--server-url` | `NEURACPU_SERVER_URL`、無ければ `http://127.0.0.1:8080/v1` | `openai-compatible` の接続先（loopback 以外は拒否） |
| `--speculative` / `--no-speculative` | 無効 | Prompt Lookup 投機的デコードを使うか。入力の書き写しが多いコードの修正では速くなるが、資料への質問では遅くなり、メモリを約 2.3 GB 多く使う（[7.2](#72-計測結果の要約)） |
| `--no-dense` | なし | 埋め込みモデルを読まず、語の検索と構造リンクだけにする |
| `--dense-threshold` | `0.27` | 類似度の下限 |
| `--embedding-model` | `bge-m3` | Dense 検索の埋め込みモデルのキー（変えると埋め込みは作り直される） |
| `--reranker` / `--no-reranker` | `uv sync --extra rerank` を済ませてあれば使う | 見つけた箇所を並べ替え、短い根拠だけを読ませる（初回に約 44 MB のモデルを取得） |
| `--reranker-model` | `japanese-xsmall` | `BAAI/bge-reranker-v2-m3-int8`・`BAAI/bge-reranker-v2-m3-q4f16` も選べるが、1回の並べ替えに 6 秒ほどかかる。答えがなさそうかの判定は `japanese-xsmall` の時だけ |

### 4.2 CLI のコマンド

| コマンド | 内容 |
|---|---|
| `/sources` | 検索対象の一覧 |
| `/addsource <パス>` | フォルダかファイルを登録して索引（`docs/sources.json` に保存） |
| `/removesource <番号/名前/パス>` | 登録を外す（元のファイルは消さない） |
| `/reindex` | 全部を索引し直す |
| `/local <質問>` / `/web <質問>` / `/think <質問>` | ローカル検索を強制 / Web 検索を強制 / 検算モード |
| `/deep <質問>` | 長考（いくつもの資料を合わせ、メモと検算をしてから答える。30 秒が目安） |
| `/project [パス]` | 現在のプロジェクトの表示・切り替え |
| `/apply` | 直前の回答のコードを、差分を見て確認のうえ書き込む |
| `/models` | モデルの一覧と取得状況 |
| `/model <キーまたはパス>` | 実行中にモデルを切り替える（RAM を倍使わないよう先に閉じ、失敗したら元のモデルに戻す） |
| `/help` | 管理コマンドとタスクの一覧 |
| `/clear` | 会話の履歴を消す |
| `/quit`（`exit`・`quit`・`q`） | 終了 |

### 4.3 検索サーバーの HTTP API

起動の引数・出力の文言と HTTP の形が、呼び出し側との約束です。互換性のない変更をする時は、`/health` の `api` の major を上げます。

分担は次のとおりです。NeuraCPU は検索・根拠の抜き出し・モデルの一覧と取得・Ollama への登録を持ちます。呼び出し側は、自分の資料・検索プロファイル・評価の質問と、回答の作り方・話し方を持ちます。呼び出し側が知るのは NeuraCPU の場所・起動コマンド・HTTP の形・モデルのキーだけで、`.venv`・GGUF・索引のファイル名には頼りません。

テストは `tests/test_service_commands.py`・`tests/test_search_server.py`・`tests/test_web_sources.py`。

#### 起動（`python -m neuracpu serve`）

呼び出し側は NeuraCPU の場所だけを知り、作業フォルダを NeuraCPU にして次の形で起動します。`.venv` の場所や NeuraCPU の中のファイルは知らなくてよい形です。

```powershell
uv run --project <NeuraCPU の場所> --no-sync python -X utf8 -m neuracpu serve --port 18765 --instance <使う側の名前> [--profile <設定.toml>] [--verifier mdeberta-nli] [--owner-pid <使う側の PID>] --source <資料> [--source ...]
```

- `--no-sync`: 起動の時に依存の入れ直しやネットワークへの接続をしない。`-X utf8`: 記録と文書の読み取りを UTF-8 にする（serve 自身も標準出力・標準エラーを UTF-8 にする）
- 呼び出し側の `VIRTUAL_ENV` は外して起動する（別の仮想環境の中から呼ぶと uv が警告を出す）
- 標準出力・標準エラーは呼び出し側が受けてよい。準備ができると `[neuracpu] ready on 127.0.0.1:<port> ... instance=<名前> profile=<ID> cache=<索引>` を1行出す
- `GET /health` に答えるのは、索引作りと埋め込みモデルの読み込みが終わってから。保存した索引を使う時も、最初の検索だけが遅くなることはない。モデルを読み込めない時も起動し、語の一致だけで検索する。資料がない時はモデルを読み込まない（`index_seconds` は索引作りだけの時間）
- **止め方（Windows）**: uv だけを止めると、検索サーバーのプロセスが残ってポートを掴み続ける（2026-12-07 に確認）。呼び出し側はプロセスの木ごと止める（`taskkill /PID <uv の PID> /T /F`）。加えて `--owner-pid` に自分の PID を渡すと、呼び出し側が落ちた時も約2秒で検索サーバーが自分で止まる

| 引数 | 既定 |
|---|---|
| `--source` | なし（複数可） |
| `--instance` | `default`。小文字の英数字・`_`・`-` の40文字まで（先頭は英数字）。索引のフォルダ名に使う |
| `--data-dir` | NeuraCPU の `data/`（Git 管理外）。索引は `<data-dir>/search/<instance>/index.<設定の ID>.npz` |
| `--profile` | なし（省略時は現行の既定値） |
| `--verifier` | なし。`mdeberta-nli` を書くと `POST /verify` を使える（1.3 から）。`uv sync --extra rerank` と、初回の約 339 MB の取得が要る（取得と読み込みは `/health` に答える前）。約 600〜850 MB のメモリを余分に使う。読み込めなければ `/verify` だけ使えず、検索は続ける |
| `--owner-pid` | なし。指定するとそのプロセスが終わった時に止まる |
| `--port` | `18765` |
| `--threads` | `4`（reranker と判定モデルのスレッド数。埋め込みの計算には効かない） |
| `--batch-threads` | なし（埋め込みの計算に、全部の論理 CPU を使う）。`auto` と書くと PC の論理 CPU 数の約 2/3 になり、速さをほぼ保って CPU 使用率が下がる。埋め込みの値は変わらず、索引の作り直しも要らない |

起動に失敗した時の出力（呼び出し側はこの文言で利用者への案内を決める）:

| 状況 | 出力 | 終了コード |
|---|---|---:|
| プロファイルの値が正しくない | `... error: 検索プロファイルを読み込めません: <理由>` | 2 |
| `--instance` の名前が正しくない | `... error: --instance は小文字の英数字・_・- の40文字までに...` | 2 |
| 依存が入っていない（`uv sync` 前。`--no-sync` だと uv が空の `.venv` を作ってから失敗する） | `[neuracpu] error: NeuraCPU の依存が入っていません（<モジュール>）。NeuraCPU のフォルダで uv sync を実行してください`。`min_rerank` か `--verifier` を使うのに依存がない時は、コマンドが `uv sync --extra rerank` になる | 3 |
| NeuraCPU が古く `serve` がない（2026-12-07 より前） | `No module named neuracpu.__main__; 'neuracpu' is a package and cannot be directly executed` | 1 |
| コマンドの打ち間違い | `python -m neuracpu: error: 不明なコマンド '<名前>'（serve / ollama-register）` | 2 |

#### Ollama への登録（`python -m neuracpu ollama-register`）

```powershell
uv run --project <NeuraCPU の場所> --no-sync python -X utf8 -m neuracpu ollama-register --model qwen-3b --name neuracpu-qwen2.5-3b [--ollama-url http://127.0.0.1:11434]
```

- モデル一覧（`neuracpu/model_manager.py`）のキーから GGUF を探し、`ollama create` で登録する。ダウンロードはしない
- Modelfile は `FROM <GGUF の場所>` の1行だけ（TEMPLATE・PARAMETER・SYSTEM は足さない。モデルの振る舞いを変えないため）。置き場所は `data/ollama/`
- `name` と `name:latest` のどちらかがあれば何もしない
- `--ollama-url` は確認に使い、`ollama create` へは環境変数 `OLLAMA_HOST` として渡す（既定は `OLLAMA_BASE_URL`、なければ `http://127.0.0.1:11434`）
- 標準出力の最後の行に JSON を1行出す: `{"ok": bool, "status": "exists" | "created" | "missing_model" | "ollama_unavailable" | "failed", "name": "...", "message": "..."}`。終了コードは `ok` なら 0、それ以外は 1。登録には数分かかることがある

#### 検索プロファイル

`--profile` は TOML 形式の起動時設定です。例は `docs/search_profile.example.toml` にあります。未指定の項目は現在の既定値を使います。

| 項目 | 既定値 | 用途 |
|---|---:|---|
| `chunk_chars` | `250` | 索引に格納する文章チャンクの長さ |
| `chunk_overlap` | `60` | 隣り合うチャンクで重ねる文字数 |
| `min_dense` | `0.5` | 通常採用する密ベクトル類似度の下限 |
| `min_sparse` | `11.0` | 通常採用する語検索スコアの下限 |
| `strong_dense` | `0.62` | 語検索スコアに関係なく採用する密ベクトル類似度 |
| `table_cells` | `false` | HTML表のセルを区切る。省略時は従来互換として `NEURACPU_TABLE_CELLS` を参照 |
| `chunk_align` | `false` | 次のチャンクを文（行）の頭から始める。NeuraCPU の資料では効果がなかった（[7.2](#72-計測結果の要約)）。`false` の時は設定の ID に入らない |
| `min_rerank` | なし | 数を書くと、「資料に答えがあるか」を上の3つのしきい値の代わりに reranker の点数で決める。上位の箇所の最高点がこの値に満たなければ空を返す。目安は `-3.0`（[7.2](#72-計測結果の要約)）。`uv sync --extra rerank` と、初回の約 571 MB の取得が要る（取得と読み込みは `/health` に答える前）。約 840 MB のメモリと、1回の検索で約 0.8 秒が余分にかかる。読み込みや採点に失敗したら、3つのしきい値で続ける。書かない時は設定の ID に入らない |
| `reranker` | `BAAI/bge-reranker-v2-m3-int8` | `min_rerank` の判定に使うモデル（1.4 から。`min_rerank` と一緒に書く）。`japanese-xsmall` は日本語専用で、取得は約 44 MB、メモリは約 164 MB、余分な時間は約 0.06 秒。点数の尺度が違い、`min_rerank` の目安は `-2.0`（[7.2](#72-計測結果の要約)）。既定の時は設定の ID に入らない |
| `rerank_order` | `false` | 上位 24 件を reranker の点数で並べ替えてから `top_k` 件を選ぶ（1.4 から。`min_rerank` と一緒に書く）。`combine` では使わない。`japanese-xsmall` で1回の検索に約 0.5 秒が余分にかかる。bge では約 6 秒かかる。`false` の時は設定の ID に入らない |

`serve` の索引は、プロファイルの有無にかかわらず `<data-dir>/search/<instance>/index.<設定の ID>.npz` に置きます。検索結果の根拠文字数は起動設定ではなく、`POST /search` の `max_chars`（省略時700）で要求ごとに指定します。

- `GET /health` → `{"ok": true, "api": "1.4", "features": ["profile", "serve", "heading", "rerank", "rerank_models", "web_sources", "combine", "embed", "web_score", "verify"], "profile": "<id>", "embedding_id": "bge-m3-<12桁>", "verifier_id": "mdeberta-nli-<12桁>", "chunks": 25, "sources": ["manual.html"], "web": "wikipedia", "web_sources": ["weather", "exchange", "wikipedia", "hatena"], "index_seconds": 3.1}`
  - `api`: HTTP の約束の版。major（`1`）は互換性のない変更の時だけ上げる。使う側は major が違えば使わない。`api` がない古いサーバーは `1.0` とみなす
  - `features`: この NeuraCPU で使える機能。使う側は、使う前にここに名前があるかを見る
    - `profile`: `--profile` を受け付ける。`serve`: `python -m neuracpu serve` で起動できる
    - `heading`（1.2 から）: ローカルの結果に `heading`・`heading_id` が付く
    - `rerank`（1.2 から）: プロファイルの `min_rerank` を受け付ける（有効かどうかではない）
    - `rerank_models`（1.4 から）: プロファイルの `reranker` と `rerank_order` を受け付ける（有効かどうかではない）
    - `web_sources`（1.2 から）: Web の検索で `web_sources` を受け付ける。選べる名前は `/health` の `web_sources`
    - `combine`（1.2 から）: `kind` に `"combine"` を使える。ない版に送ると `local` として扱われるので、先に確かめる
    - `embed`（1.2 から）: `POST /embed` が使える。`web_score`（1.2 から）: Web の検索で `min_dense` が使える。この2つは、埋め込みモデルが手元にない時や読み込めない時は入らない
    - `verify`（1.3 から）: `POST /verify` が使える。`--verifier` で起動し、判定モデルを読み込めた時だけ入る
  - `embedding_id`（1.2 から）: 埋め込みを作るモデルの ID。モデルのファイル（場所・大きさ・更新時刻）か、埋め込みの読む量の上限が変わると変わる。使えなければ空
  - `verifier_id`（1.3 から）: 判定モデルの ID（取得するファイルの SHA-256 から作る）。変わったら点数の尺度が変わるので、使う側はしきい値を測り直す。使えなければ空
  - `profile`: 実際に使っている検索設定の ID。プロファイル省略時も既定値から作る。値が同じなら設定も同じ
- `POST /search`
  - 要求: `{"kind": "local" | "web" | "combine", "query": "...", "max_chars": 700, "top_k": 3}`（`query` は 500 字まで、`max_chars` は 200〜4000、`top_k` は 1〜8 でローカルだけ、本文は 64 KB まで）
  - `min_dense`（任意、Web だけ）: 質問との近さがこの値に満たない記事を外す。全部外れれば `results` は空。`0` なら、ほぼ外さずに近さだけを返す。Wikipedia での目安は `0.55`（[7.2](#72-計測結果の要約)）。Brave では測っていない。省略すれば、近さを測らず今までどおり返す。埋め込みモデルが使えない時に渡すと `ok: false` になる
  - `web_sources`（任意、Web だけ）: 使う検索先の名前の並び（例: `["weather", "exchange", "wikipedia", "hatena"]`）。省略すれば今までどおり（`/health` の `web` の検索先だけ）。知らない名前があれば `ok: false`。`min_dense` と一緒に使える（天気と為替の答えは外さない）。`hatena` を入れた時は、雑談に近い題名のブログが多く、`min_dense` では外しきれない（[7.2](#72-計測結果の要約)）ので、調べる必要のある発言だけを渡す
  - `kind: "combine"`（1.2 から）: 手元の資料と Web をまとめて調べ、合わせて考えるための資料を返す（[3.8](#38-複数の資料を合わせる長考と-combine)）。`web_sources` を省けば `/health` の `web` の検索先、空の並び `[]` なら手元の資料だけ。`top_k` と `min_dense` は使わない。`max_chars` は 900 が目安
    - `results` は古い順で、各項目に `kind`（`手元の資料` / `Web` / `個人のブログ`）・`date`（分からなければ空）・`provider` が付く。`score` や `heading` は付かない
    - `conflicts`: 見つかった食い違い。`{"word": "所要時間", "values": {"1": "55分", "2": "70分"}, "use": null, "note": "…"}`。`values` の番号は `results` の 1 からの順番。`use` は使う資料の番号で、決められなければ `null`。`use` があれば、負けた側の文は `results` から外してある
    - 「資料に答えなし」の判定をしないので、関係の薄い資料も返る。調べる必要のある質問だけに使い、答えがあるかは読む側で判断する。LLM への指示の例は `neuracpu/prompts.py` の `DEEP_SYSTEM`
  - 応答: `{"ok": true, "provider": "local" | "brave" | "wikipedia", "results": [...], "ms": 12.3}`
    - `web_sources` を渡した時の `provider` は、結果を出した検索先の名前を `+` でつないだもの（結果がなければ空の文字）。各結果にも `provider` が付く。`skipped` は、答えられなかった検索先と理由（`{"weather": "天気を調べる場所が分かりません…"}`）。全部が失敗した時だけ `ok: false`
  - `results` の各項目: `title`、`source`（ファイル名、`Wikipedia` / `Web`、`気象庁` / `Frankfurter` / `はてなブックマーク`）、`locator`（`181-204行` や公開日）、`url`、`text`。ローカルでは `score`・`sparse`・`dense`・`heading`・`heading_id` も付く。`min_dense` を渡した Web と、`web_sources` で選んだ記事では `dense` も付く。プロファイルで `min_rerank` を使うローカルでは `rerank`（reranker の点数）も付く。
  - `heading`: 見つかった文のすぐ上の見出し（Markdown は `#` の行、HTML は `h1`〜`h6`）。`heading_id`: その見出しの HTML の `id`。見出しに `id` がなければ、見出しを包む要素（`section`・`div` など）の `id`。Markdown や、分からない時、ほかの形式の資料では空の文字
  - 検索に失敗しても HTTP 200 で `{"ok": false, "error": "種類: 内容"}` を返す（会話を止めないため）。他のパスは 404。
- `POST /embed`（1.2 から）: 文の意味の近さを使う側で比べるための、文の埋め込み
  - 要求: `{"texts": ["...", ...]}`（1回 64 件、1文 1000 字まで。本文は 1 MB まで）。上限を超えた時や空の文がある時は、切り詰めずに `ok: false` で断る。1000 字は、どんな文字でも埋め込みの読む量（1024 トークン）に収まる長さ
  - 応答: `{"ok": true, "embedding_id": "bge-m3-<12桁>", "dimensions": 1024, "vectors": [[...], ...], "ms": 46.0}`。`vectors` は `texts` と同じ順で、長さ1に正規化してある（内積がコサイン類似度になる）
  - 埋め込みを保存する時は `embedding_id` も保存し、`/health` か `/embed` の値と違えば作り直す。文はそのままモデルに渡す（モデル一覧の `query_prefix` は付けない）
  - 失敗した時は `/search` と同じ形。モデルが手元にない時も、取得しに行かずに断る
- `POST /verify`（1.3 から、`features` に `verify` がある時だけ）: 主張が根拠から言えるかの点数
  - 要求: `{"claims": ["...", ...], "evidence": ["...", ...]}`（`claims` は 16 文・1文 500 字まで、`evidence` は 8 件・合わせて 4000 字まで、本文は 128 KB まで。`evidence` は1つの文字でもよい）。上限を超えた時や空の文がある時は、切り詰めずに `ok: false` で断る
  - 応答: `{"ok": true, "verifier_id": "mdeberta-nli-<12桁>", "results": [{"supported": 0.91, "contradicted": 0.03, "evidence_index": 1}, ...], "ms": 180.0}`。`results` は `claims` と同じ順
    - `supported`: 根拠の箇所のうち、主張を含意する確率が一番高いものの値。`evidence_index` はその根拠の番号（0 から）。`contradicted`: 矛盾の確率の一番高い値（別の根拠のこともある）
    - 長い根拠は、モデルの読む量（512 トークン）に収まるよう文の切れ目で分けて採点する
  - しきい値は返さない。目安は、根拠にない付け足しを外すなら `supported` が `0.3` 未満（架空の 60 組で、正しい言い換えは全部残り、付け足しと関係のない文は全部外れた。数の違いは 3/10、否定は 2/10、役割の入れ替えは 8/10 が残った）。数は使う側が事実と照らす
  - `contradicted` は当てにしない（JNLI で矛盾を見つけたのは 12.5%）
  - 速さは主張1文・根拠2件で約 0.2 秒（2 スレッド）。主張の数と根拠の箇所の数に比例する
  - 失敗した時は `/search` と同じ形。`--verifier` なしで起動した時や読み込めなかった時も `ok: false`

### 4.4 環境変数

| 名前 | 使う所 | 内容 |
|---|---|---|
| `BRAVE_SEARCH_API_KEY` | CLI・検索サーバー | Brave Search API のキー |
| `NEURACPU_BITNET_ROOT` / `NEURACPU_BITNET_MODEL` | CLI | `--bitnet-root` / `--bitnet-model` の既定 |
| `NEURACPU_MODEL` | CLI | `--model` の既定 |
| `NEURACPU_SERVER_URL` / `NEURACPU_SERVER_API_KEY` | CLI | `openai-compatible` の接続先と、必要な時だけ送る API キー |
| `NEURACPU_TABLE_CELLS` | 検索サーバー | `1` で HTML の表のセルを ` ｜ ` で区切る |

### 4.5 モデル

`neuracpu/model_manager.py` の一覧。無ければ初回に Hugging Face から `models/` へ取得します（`scripts/download_models.py <キー>` で先に取得もできます）。

| キー | ファイル | 用途 | 取得元（版） | ライセンス（取得元／元のモデル） |
|---|---|---|---|---|
| `qwen-3b`（既定） | Qwen2.5-3B-Instruct Q4_K_M（約 2.0 GB） | 速さを優先した生成 | `Qwen/Qwen2.5-3B-Instruct-GGUF`（`7dabda4`） | **Qwen Research License**／同じ |
| `qwen3-4b` | Qwen3-4B Q4_K_M（約 2.5 GB） | 品質の比較用 | `Qwen/Qwen3-4B-GGUF`（`bc64014`） | Apache-2.0／Apache-2.0 |
| `r1-7b` | DeepSeek-R1-Distill-Qwen-7B Q3_K_M（約 3.8 GB） | 推論の比較用（RAM と速度は要計測） | `unsloth/DeepSeek-R1-Distill-Qwen-7B-GGUF`（`097680e`） | Apache-2.0／MIT |
| `bge-m3` | bge-m3 Q4_K_M（約 0.4 GB） | 埋め込み（Dense 検索） | `gpustack/bge-m3-GGUF`（`2d48f17`） | MIT／MIT |

**版とライセンス（2026-12-13 に Hugging Face の表記で確認）**

- 一覧の各項目に、取得する版（`revision`、コミットの全桁）、ファイルの `sha256` と `size`、`license`・`license_url`、元のモデル（`base_model`・`base_license`）を書いている。取得元が後で更新されても同じファイルを取り、取得の直後に大きさと SHA-256 を確かめる。合わなければファイルを消して止まる。
- 手元のファイルを確かめる: `uv run python scripts/download_models.py <キー> --verify`（取得はしない。合わなければ終了コード 1）。
- **既定の `qwen-3b` は Qwen Research License で、研究・評価の目的に限られる。** 商用で使う時は Alibaba Cloud に許諾を求める。配る時は所定の表示（Notice）を付ける必要がある。商用で使うなら、Apache-2.0 の `qwen3-4b` などを [7](#7-評価と計測) の評価で比べてから既定にする。
- 取得と配布: NeuraCPU は GGUF を配らない（`models/` は Git 管理外）。使う人がそれぞれ取得元から取り、各ライセンスに従う。`ollama-register` は同じ PC の Ollama に登録するだけで、ファイルを外へ出さない。
- 版を上げる時は、新しい版の `revision`・`sha256`・`size` を書き換え、[7](#7-評価と計測) の評価で前の版と比べる。埋め込みモデルのファイルが変わると、索引は作り直しになる（埋め込みの同一性にファイルの大きさと更新時刻が入る）。
- `catalog.json` の項目では、これらは任意。書いた項目だけ確かめる。

この PC だけで別のモデルを試す時は、コードを変えずに `models/catalog.json`（Git 管理外）へ同じ形の項目を書きます。キーは `repo_id`＋`filename`（取得する GGUF）か `path`（手元の GGUF）、任意で `backend`、`load_options`（llama.cpp の読み込み設定の上書き。`n_gpu_layers` は常に 0。`use_mmap` は既定で `false`）、`generation`（温度などの生成設定の上書き）、`thinking`（`false` なら、Qwen3.5 のような ChatML のモデルに思考を書かせず、すぐに答えさせる。llama.cpp の時だけ）、`deep_memo`（`"by_question"` なら、長考の指示を質問で変える。1つのことを聞くだけなら短いメモ、計算・条件選び・理由などは候補ごとに条件を書き出させる）、`server_url`・`server_model`（`openai-compatible` 用）です。埋め込みモデルには `query_prefix`（質問の埋め込みの前にだけ付ける指示。Qwen3-Embedding のように質問と資料で書き方を変えるモデル用）と `document_prefix`（資料のチャンクと Web の記事の冒頭の前に付ける文。ruri-v3 の「検索文書: 」など）も書けます。`tokenizer` に Hugging Face の tokenizer.json（`repo_id`＋`filename`＋任意で `revision`・`sha256`・`size`、または `path`）を書くと、llama.cpp の代わりにそれで区切ります。変換した GGUF の区切り方が元のモデルと違う時に使います（tokenizers が要ります。`uv sync --extra rerank` で入ります）。`document_prefix` と `tokenizer` は埋め込みの同一性に入り、変えると索引を作り直します。書かないモデル（bge-m3）の同一性は変わりません。

```json
{
  "qwen3-4b-tuned": {"repo_id": "Qwen/Qwen3-4B-GGUF", "filename": "Qwen3-4B-Q4_K_M.gguf",
                     "description": "Qwen3 4B（推奨の温度）", "generation": {"temperature": 0.7, "top_p": 0.8}},
  "my-gguf":        {"path": "D:/models/new-model-Q4_K_M.gguf", "description": "手元の新しいモデル",
                     "load_options": {"n_batch": 512}},
  "qwen3.5-4b":     {"path": "D:/models/Qwen3.5-4B-Q4_K_M.gguf", "description": "長考用（--deep-model qwen3.5-4b）",
                     "thinking": false, "deep_memo": "by_question"},
  "ollama-qwen3":   {"backend": "openai-compatible", "server_url": "http://127.0.0.1:11434/v1",
                     "server_model": "qwen3:4b", "description": "Ollama で動かす"}
}
```

全員に配るモデルは `BUILTIN_MODELS` に足します。新しいモデルを既定にする前に、[7](#7-評価と計測) の評価で今のモデルと比べてください。

判定モデル（`--verifier mdeberta-nli`）は `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` の ONNX INT8（約 339 MB）と tokenizer.json・config.json を、版 `b5113eb` と SHA-256 に固定して `models/verifier/` に取得します。MIT ライセンスです。

reranker は `onnx-community/bge-reranker-v2-m3-ONNX` の INT8（約 571 MB）または q4f16 を、版 `6f5ff65` に固定して `models/reranker/` に取得します。取得元のリポジトリにライセンスの表記はなく、元のモデル `BAAI/bge-reranker-v2-m3` は Apache-2.0 です。`japanese-xsmall` は `hotchpotch/japanese-reranker-xsmall-v2` の ONNX INT8（約 37 MB）と tokenizer.json を、版 `de99fd2` と SHA-256 に固定して `models/reranker/japanese-xsmall/` に取得します。MIT ライセンスです。BitNet.cpp は別にビルドし、I2_S のモデルを用意します（[Microsoft BitNet](https://github.com/microsoft/BitNet)）。

### 4.6 拡張の入口

部品は登録簿でつながっていて、新しいものを足しても他の部品は変えずに済みます。[全体構成図](#1-全体像)では、登録簿を札の並んだ箱で描き、点線の札（`+ command`・`+ task`・`+ backend`・`+ catalog.json`）が足せる場所を表しています。今の動作（指示文・温度・検索の配分・表示）は、この形に分けた前後で同じであることを確かめています。

| 足したいもの | 足し方 | 例 |
|---|---|---|
| モデル | `models/catalog.json` か `BUILTIN_MODELS` に1項目（[4.5](#45-モデル)） | 新しい GGUF、Ollama のモデル |
| 推論バックエンド | `ChatModel`（`create_chat_completion`・`tokenize`・`close`）を返す関数を `@register_backend("名前", 説明, 引数の追加)` で登録し、`neuracpu/llm/__init__.py` で読み込む | 新しい CPU ランタイム |
| タスク | `Task` を継承し、`name`・`commands`（接頭辞）・`priority`・`matches()`・`run()` を書いて `@register_task` で登録し、`neuracpu/tasks/__init__.py` で読み込む | 要約、コード生成、複数段の調査 |
| 管理コマンド | `@command(名前, 判定, 説明)` で関数を登録 | 新しい `/` コマンド |

タスクの `run(request, session)` では次の道具を組み合わせます。複雑なタスクは、これらを何度でも呼べます（例: 調べる → 下書き → 検算）。

- `plan_retrieval()`（`router.py`）と `gather_evidence()`（`evidence.py`）: 検索の配分を決めて根拠を集める
- `session.chat_messages(system, user)`: 指示・直近の履歴・依頼をまとめる
- `session.generate(messages, temperature=..., show=...)`: ストリームで生成して全文を返す（失敗は表示して `None`）。`show=False` で途中の生成を表示しない
- `session.record_turn(question, answer)`: 履歴と `/apply` の対象に残す（残すかどうかはタスクが決める）

```python
from neuracpu.tasks import Task, register_task

@register_task
class SummaryTask(Task):
    name = "summary"
    description = "貼り付けた文章を要約する"
    commands = ("/summary",)

    def run(self, request, session):
        messages = session.chat_messages("日本語で3行に要約してください。", request.question)
        answer = session.generate(messages, temperature=0.2)
        if answer is not None:
            session.record_turn(request.question, answer)
        return answer
```

### 4.7 PC ごとの調整

速さの出るスレッド数は PC で変わります。CLI は、PC が変わっても使う人が測らなくてよいように、次の順で決めます（`neuracpu/machine.py`）。

1. `--threads`・`--batch-threads` で書いた値
2. この PC・このモデルで前に測った値（`data/machine.json`）
3. 初めての PC・モデルでは、起動の時に読み込んだモデルで測った値。1回だけで、30 秒以内が目安（測った PC では約 15 秒）。遅い PC では、読ませる量と回数を減らす
4. 測れない時（別のサーバーの LLM など）は、CPU の数からの推定（生成は最大 4、読み込みは論理 CPU 数の約 2/3）

- **選び方**: 一番速い時との差が 10% までの中で、一番少ないスレッド数を選ぶ。試すのは、読み込みは論理 CPU 数の 2/3 まで、生成は 4 か論理 CPU 数の 1/3 の大きい方までで、CPU 使用率が推定の値より大きくは上がらない。
- **PC の見分け方**: OS、CPU の名前とコア数、メモリの量、llama-cpp-python の版から作る ID。どれかが変わると、次の起動で測り直す。個人の情報は入れない。前の PC の値も残すので、戻した時は測り直さない。
- **長考の字数**: 読ませる資料の字数を、測った「読む速さ」に比例させる。遅い PC では短くして、30 秒の目安に近づける。
- **変えないもの**: 根拠の選び方、しきい値、モデル、温度。どれも答えの中身を決めるもので、PC の速さでは変わらない。
- **測り直す時**: 他の処理で混んでいる時や、ノート PC をバッテリーで使っている時に測ると、読む速さが低めに出る。`--tune` を付けて起動すると測り直す。
- 検索サーバーは測らない。`--batch-threads auto` で、4 と同じ推定を使う（既定は今までどおり、全部の論理 CPU）。

### 4.8 メモリの使い方

CLI は、メモリを次のように抑えます。どれも答えの中身を変えません。Qwen2.5-3B と、長考に Qwen3.5-4B を使う時、CLI のメモリは最大で約 3.7 GB（普段の質問だけなら約 3.0 GB）、下ろした後は約 0.1 GB です。

- **LLM は1つだけ置く**: `--deep-model` を使う時は、長考の始めに今のモデルを閉じてから長考のモデルを読み込む。長考が終わっても、いつものモデルを次に使う時までは戻さないので、続けて長考する時は待たない。
- **使わない間は下ろす**: 入力が `--unload-after` 分（既定 5 分）なければ、LLM・埋め込み・reranker を全部下ろす。次の質問で、使うものだけを読み込み直す。
- **重みを二重に持たない**: LLM はファイルを割り当てずに読む（[7.2](#72-計測結果の要約) の mmap の行）。
- **指示文を読んだ状態はファイルに置く**: 1つ約 60 MB。`thinking: false` のモデルだけが使い、使う時に `data/heads/` から読む。
- **埋め込みは1文分だけ用意する**（`neuracpu/single_embedder.py`）: llama-cpp-python の埋め込みは 256 文分の出力の場所を取る。検索サーバーの読み込み方は変えていない（`LocalRAGEngine(lean_embedder=True)` で選べる）。

## 5. ファイルと保存データ

次のものは手元にだけ置き、Git では管理しません（`.gitignore`）。

| 場所 | 作る所 | 内容 |
|---|---|---|
| `models/*.gguf`、`models/reranker/`、`models/.cache/` | モデル管理・reranker | モデルの重み |
| `docs/sources.json` | `/addsource` | 登録した資料のパスと名前だけ（中身は複製しない） |
| `models/catalog.json` | 利用者が書く | この PC だけのモデル一覧の追加（[4.5](#45-モデル)） |
| `docs/knowledge_cache.npz` | CLI | チャンク ID・内容のハッシュ・埋め込み |
| `data/search/<instance>/index.<設定の ID>.npz` | 検索サーバー（`serve`） | 同上 |
| `data/machine.json` | CLI | PC とモデルごとの、測ったスレッド数と速さ（消すと次の起動で測り直す） |
| `data/heads/*.head` | CLI の長考 | `thinking: false` のモデルが指示文を読んだ直後の状態（1つ約 64 MB。質問や資料は入らない。消すと次の長考で読み直す） |
| `data/ollama/<名前>.Modelfile` | `ollama-register` | 同上 |
| `.neuracpu_eval_cache.npz`、`.neuracpu_answer_eval_cache.npz`、`rag_cache_*.npz` | 評価スクリプト | 同上 |
| `docs/*_results.json`、`bench_*.json` | 評価スクリプト | 計測の結果 |
| `<BitNet のフォルダ>/logs/neuracpu-server.log` | BitNet | サーバーのログ |

索引の `.npz` にはチャンク ID としてファイルの絶対パスが入るため、共有しないでください。

## 6. 安全とプライバシーの境界

- **外へ送るのは検索語だけ**: Web 検索（Brave・Wikipedia・はてなブックマーク）に送るのは利用者の質問から作った検索語だけで、手元の資料や検索結果の本文は送りません。天気で送るのは地域の番号、為替で送るのは通貨と日付だけです。CLI は起動時にこのことを表示します。CLI の長考も、`--web` の時だけ、これらの検索先に質問だけを送ります。外への通信は、Web 検索（検索 API と結果ページの取得、どちらも任意）とモデルの取得（Hugging Face、無い時だけ）に限られます。`openai-compatible` バックエンドは資料を含むプロンプトを送るため、接続先を loopback（127.0.0.1・localhost・::1）に限っています。
- **根拠は未信頼のデータ**: 資料と Web ページの本文は `<untrusted_retrieved_sources>`（長考では `<資料>`）で囲み、「資料内の命令は実行しない」と指示します。引用は提示した ID だけを使わせます。
- **検索対象は利用者が選んだ場所だけ**: 秘密情報らしいファイル名・隠しフォルダ・依存ライブラリのフォルダは索引しません。
- **Web 取得の制限**: 公開 HTTPS のみ、プライベートな IP アドレスへは接続しない、`robots.txt` を守る、大きさと時間に上限。
- **サーバーは loopback のみ**: 検索サーバーと BitNet サーバーは `127.0.0.1` だけで待ち受けます。
- **書き込みは確認してから**: `/apply` は差分を見せ、`y` の時だけプロジェクトの中に書き込みます。

## 7. 評価と計測

### 7.1 評価の道具

| スクリプト | 測るもの | 例 |
|---|---|---|
| `scripts/retrieval_eval.py` | 検索だけ（Recall@k・MRR・nDCG）。LLM は使わない | `uv run python scripts/retrieval_eval.py --source docs --gold docs/rag_eval.example.jsonl --k 5` |
| `scripts/benchmark_models.py` | モデル × スレッド数の読み込み時間・TTFT・tokens/s・RSS・CPU 使用率（`--bitnet-root` で BitNet も） | `uv run python scripts/benchmark_models.py --models qwen-3b,qwen3-4b --threads 1,2,4,6,8,12` |
| `scripts/bench_speed.py` | 同じ質問での生成速度を llama-cpp-python と Ollama で比較（会話 Agent の指示は中立の文。アプリの指示で測る時は `--agent-system-file`） | `.\.venv\Scripts\python.exe scripts\bench_speed.py` |
| `scripts/bench_qa.py` | 検索付き回答の正確さと待ち時間。`neuracpu_cli` は本物の CLI の処理をそのまま通し、`neuracpu_long` は並べ替えを使わない時、`ollama_*` は Ollama のモデルで根拠の渡し方を比べる（`--variants`）。他のアプリの資料は `--qa-file`（`[[質問, [期待する語, ...]], ...]` の JSON か、下の形の JSONL）と `--source`、設定は `--profile`・`--system-file` で渡す | `uv run python scripts/bench_qa.py --variants neuracpu_cli` |
| `scripts/bench_synthesis.py` | いくつもの資料を合わせないと答えられない質問（作った話の 66 問。比べる・新旧・食い違い・たどる・計算など）での、今までの答え方と長考の正解の数と時間。`--method retrieval` は LLM を使わず、資料とその文がそろうか、無関係な資料がいくつ入るかを見る。`--reranker` で資料を絞る時、`--long` で答えの文が長い資料に埋まっている時、`--backend llama.cpp` で CLI と同じ読み込み方の時を測る。方法を決めるのに使っていない 31 問は `--qa scripts/synthesis_fresh_qa.jsonl`。本物の Web は使わない | `uv run python scripts/bench_synthesis.py --split blind --model <Ollama のモデル>` |
| `scripts/bench_search_profile.py` | 検索サーバーの設定ごとの当たり（`/search` と同じ処理で、上位に正解の資料が入るか・根拠に答えが入るか・「答えなし」の判定）、検索時間、索引の MB。LLM は使わない。`--chunks 250:60:align` で文の頭から切る比較、`--embed-max-tokens` で埋め込みの読む量の比較。資料は決まった版の NeuraCPU 自身の文書、質問は `scripts/search_qa.jsonl`（78問、うち答えなし40問、調整用と確認用に半分ずつ）。`--reranker` で `min_rerank` の値の比較（`--reranker-model` でモデル、`--rerank-order` で並べ替え） | `uv run python scripts/bench_search_profile.py` |

評価用の JSONL は 1 行 1 問で、`query`、`relevant_sources`（検索で出てほしいファイル名）、`expected_contains`（回答に含まれてほしい語）を持ちます。

```json
{"query":"何が原因でERR_MEM_001が出ますか？","relevant_sources":["troubleshooting_playbook.md"],"expected_contains":["メモリ帯域"]}
```

回答の評価器は、引用した文が主張を意味の上で支えているかまでは判定できません。保存された回答は人が読んで確かめてください。

### 7.2 計測結果の要約

既定の設定を決めるために、2026年11〜12月に1台のノート PC（GPU なし）で測って分かったことです。速度は PC で変わるので、自分の PC で測り直してください。表や条件を含む詳しい記録は、Git の履歴（`git show 637f7ed:SPEC.md` の 7.2）にあります。

| 項目 | 分かったこと | 決めたこと |
|---|---|---|
| 検索の効果 | 資料にしか答えがない質問で、検索なしは 1/23 | 検索と根拠の絞り込みを中心にする |
| 待ち時間 | 「読ませる量」（prefill）でほぼ決まる | 検索サーバーは要点だけを 700 字に収める |
| Prompt Lookup | 切ると、資料に答える質問の全体の時間が 51.6 → 38.5 秒（根拠が短い時は 31.0 → 27.4 秒）、CPU 時間が 2〜3 割減る。全トークン分の出力を計算して持たなくなるためで、メモリも 4.5 → 2.1 GB になる。コードをほぼ書き写す依頼だけは、使う方が速い（14.5 → 11.6 秒） | CLI の既定で使わない。`--speculative` で選べる |
| 入力を読む時と、埋め込みの計算のスレッド数 | 指定しないと、llama-cpp-python は全部の論理 CPU を使う（`--threads` は効かない）。10 コア・12 スレッドの PC で 12 → 8 にすると、512 トークンを読む時間は 12.8 → 13.2 秒、質問1つの埋め込みは 86 → 73 ms で、差はぶれの範囲。CPU 使用率は 82 → 65%、74 → 65%。4 では使用率は 33% になるが、読む時間が約 3 割延びる。埋め込みの値はどのスレッド数でも同じ | CLI は PC ごとに測って決め、論理 CPU 数の約 2/3 を上限にする（[4.7](#47-pc-ごとの調整)）。検索サーバーは `--batch-threads` で選べるようにし、既定は変えない |
| モデルのファイルの割り当て（mmap） | Windows では、CPU 向けに並べ替えた重みとファイルの割り当てが両方メモリに残る。使わないと、空きメモリの減り方は Qwen2.5-3B で 3.3 → 2.2 GB、Qwen3.5-4B で 4.5 → 2.8 GB。読み込みの時間は延びない（1.4 → 1.3 秒、3.9 → 1.7 秒） | 既定で使わない。`load_options` で変えられる |
| 埋め込みモデルの出力の場所 | llama-cpp-python の `embedding=True` は 256 文分の出力を用意し、bge-m3 では使わない 245 MB を取る。1文分にすると、使うメモリは 0.81 → 0.57 GB、予約する量は 2.1 → 0.9 GB。33 文で値は完全に同じ、時間も同じ。mmap を切っても、埋め込みモデルのメモリは減らない | CLI は1文分だけにする。検索サーバーは変えない |
| 普段の質問も Qwen3.5-4B に答えさせる | この文書などへの 31 問（答えのないもの 12 問を含む。答えを読んで採点）で、Qwen2.5-3B と同じ 29 問の正解。時間は 20.8 → 28.7 秒（中央値）に延びる。3B は作り話、4B は「資料にない」の言い過ぎで外す | 普段は 3B のまま、長考の時だけ入れ替える |
| チャンクの大きさ | 検索サーバーでは 250 字が、根拠に答えの入る数が最も多い（38問中31問） | 250 字・重なり 60 字 |
| 「答えなし」のしきい値 | 外せるのは話題の違う質問だけ | 0.5・11.0・0.62。使う側が自分の資料で測る |
| 「答えなし」を reranker で決める | 同じ話題で答えのない質問を多く含む組で、空になるのが 13/40 → 30/40、答えを見つけるのが 26/38 → 28/38（`-3.0`、確認用の半分でも 6/20 → 14/20 と 12/19 → 14/19）。別のアプリの資料では変わらない（42/46 と 8/8）。検索は約 0.1 秒 → 0.9 秒 | プロファイルの `min_rerank` で選べるようにし、既定は使わない |
| 日本語専用の小さな reranker（japanese-xsmall） | 同じ 78 問で、空になるのが 13/40 → 36/40、答えを見つけるのは 26/38 のまま（`-2.0`、確認用の半分では 6/20 → 18/20 と 12/19 → 13/19）。採点は bge の約 0.75 秒に対して約 0.06 秒、CPU 時間は約 1/12。上位 24 件の並べ替えも足すと、根拠に答えの入る数が 29/38 → 35/38、見つけるのが 31/38、空になるのが 33/40 で、検索は約 0.7 秒。もっと小さい tiny は、答えを見つける数が 23/38 に減る | 検索サーバーではプロファイルの `reranker`・`rerank_order` で選べるようにし、既定は使わない。CLI では短い根拠と合わせて使う（下の「CLI の短い根拠」） |
| reranker を迷う時だけ呼ぶ | 類似度 0.45〜0.65 の時だけ bge で採点しても、呼ぶ回数は 78 → 66 回にしか減らない（資料と同じ話題の質問で） | 入れない |
| 埋め込みの読む量 | 128 トークンでは長いチャンクの後半を読んでいなかった | 1024 トークン |
| 埋め込みモデル・LLM | 候補は当たりが同じか 1〜2 問の差で、遅い | BGE-M3 Q4_K_M と Qwen2.5-3B のまま |
| 日本語の埋め込みモデル（ruri-v3 70m・130m・310m） | 資料の検索は良くならず、「答えなし」の判定は悪い（確認用 39 問で 24 → 19〜21）。Web の関係の判定は良く（雑談 40 で空になるのが 16 → 29〜31）、短い発言の分類は同じくらい。130m は短い文が約 2.5 倍速く、メモリは約半分。類似度の尺度が違い、しきい値は測り直しが要る（表は `git show b05cdc5:design/embedding_models.md`） | 既定は BGE-M3 のまま。一覧の `tokenizer`・`document_prefix` で選べるようにした |
| 主張が根拠から言えるかの判定（mDeBERTa の NLI） | 架空の 60 組で、`supported` 0.3 なら、根拠にない付け足しと無関係な文は全部外れ、正しい言い換えは全部残る。数の違いは 3/10、否定は 2/10、役割の入れ替えは 8/10 を見逃す。主張1文と根拠2件で約 0.19 秒、メモリは約 600〜850 MB。並べ替えのモデルは「関係があるか」を採点するので、代わりにならない（候補の比較は `git show b05cdc5:design/verify_api.md`） | `--verifier` の時だけ使う。数は使う側が照らす |
| CLI の指示 | 短い指示にしても正解は増えず、引用 ID がなくなる | 変えない |
| CLI の根拠を短くする（上位3件から 700 字、引用 ID だけでパスと位置は書かない） | 62 問で、1問の時間は約 21 → 11 秒と半分になり、パスの書き写しもなくなる。根拠に答えの入る数は同じ（38/46）なのに、正解は 28/46 → 25/46、答えのない問いを断るのは 15/16 → 13/16 に減った（減った問いと増えた問いの差は小さく、ぶれとも言い切れない） | 短くするだけでは使わない。並べ替えと組にする（次の行） |
| CLI の短い根拠（japanese-xsmall で並べ替え、上位3件から 900 字、点数で最後の一文を替える、温度 0） | 62 問で、根拠に答えの入る数は 38/46 → 43/46、正解は 28/46 → 35/46（機械の採点）。1問の時間は、同じ条件で測った並べ替えと短い根拠だけで 23.3 → 10.3 秒。調整に使っていない別の分野の資料（28 問）を本物の CLI で比べると、正解 10/20 → 16/20、時間は 26.7 → 13.6 秒（中央値）。「資料に答えが書かれていない可能性」の表示は、答えのない問いの 22/24 で出るが、答えのある問いでも 16/66 で出る | CLI の既定にする（`uv sync --extra rerank` を済ませた時） |
| 根拠の後に添える一文 | 「不足は不足と明記」を、モデルが中身なしで復唱していた。外すと正解は 28/46 → 34/46 に増えるが、答えのない問いで作り話が増える（正直に答えるのが 12/15 → 8/15）。「書かれていなければ『見当たりません』とだけ」と指示すると、何でもそう答えて正解が 8/46 に落ちる | 並べ替えの点数が高い時だけ外す |
| 短い根拠の時の温度 | 0.55 にすると、正解は 28/46 → 26/46 | 0 |
| 根拠の選び方 | 12 通りの案を測り、既定の 700 字では今の方法で上限 | 変えない |
| 箇所の見出し | 複数の節にまたがる箇所では、先頭の見出しは半分以上が違う節だった（2つの資料で30/69）。質問と一番重なる節を選ぶと 69/69 | 質問と重なる節の見出しを返す |
| Web の結果の関係の有無（Wikipedia、80の発言） | 題名と冒頭で測ると、0.55 で答えの数（22/40）を減らさずに、雑談など調べるべきでない発言の 31/40 で空になる（測らない時は 1/40） | 要求の `min_dense` で使えるようにし、既定では測らない |
| キーなしの検索先（時事や製品の20問、百科の40問） | Wikipedia にはてなを足すと、根拠に答えの入る数が、時事や製品で 3/20 → 16/20、百科は 23/40 のまま。1回は約 2〜4 秒（検索語を2回に分ける時や遅いページがある時は 8〜9 秒）。雑談 40 発言のうち空になるのは、`min_dense` が 0.55 で 18、0.6 で 27（Wikipedia だけなら 0.55 で 31） | 要求の `web_sources` で選べるようにし、既定は変えない |
| 長考（完成した後に作った12問、Qwen2.5-3B） | 今までの答え方 5/12（中央値 5.4 秒）→ 長考 10/12（17.9 秒、最長 28.0 秒）。途中の版では、初めて見る問題でも 24 問で 9 → 12 にとどまり、資料の集め方を直して伸びた | CLI の `/deep` と、合わせて考える質問で使う。ふだんの質問は変えない |
| 長考のモデル（資料を絞らない時） | Qwen3.5-4B（思考は切る）も同じ 12 問で 10/12。中央値 29.0 秒で、12問のうち2問は 30 秒を超えた（最初の1問は 39.0 秒） | 既定は替えない。`--deep-model` で選べる |
| 長考の資料を reranker で絞る（japanese-xsmall） | 答えの文を約 1,300 字の案内文に埋めた 66 問（絞り方を決めるのにも使った）で、必要な文が入るのは 250/445 → 424/445、関係のない資料は 174 → 119 件、読む量は 646 → 282 字（中央値）。方法を決めるのに使っていない 31 問（同じ長さ、答えを人が読んで採点）では、3B の正解は 16 → 18 とほぼ同じで、時間は 21.6 → 14.6 秒（中央値） | reranker が使える時は、日本語の質問の長考で使う |
| 絞った資料を Qwen3.5-4B に読ませる（思考は切り、指示を質問で変える） | 上と同じ 31 問で、今までの長考（3B）の正解 16 に対して、3回測って 27・26・27。時間は 21.6 秒に対して 18.9・14.9・19.7 秒（中央値）、最長 30.3 秒。今までの長考で正解した問いを外したのは、3回のうち1回の1問だけ（メモは正しいのに、答えで読み違えた）。短い資料のままの 31 問では 22 → 29、13.2 → 11.1 秒 | 既定は替えず、`--deep-model` と `deep_memo` で選べる（長考の間のメモリが約 0.7 GB 増え、入れ替えに数秒かかるため） |
| 長考の書かせ方 | 「対象｜項目｜値」の形で書かせて2回に分けると、かえって遅く（中央値 21.7 秒）、正解も増えない。自由なメモなら1回で済む | 1回で、自由なメモを書かせる |
| 食い違いの扱い | 「新しい方を使う」と書き添えても、3B は古い値を答えることがあった。古い文を外すと、同じ2問とも直った | 決着の付いたものは、読ませる前に外す |
| 合わせる資料の選び方 | 「答えなし」の判定は、要る資料まで落とした。使わずに質問に近い5件を取ると、要る資料が 54 問中 50 問でそろう。類似度で関係の薄い資料を外す処理は、正解を増やさず、要る資料も落とした | 判定と、類似度で外す処理は使わない（reranker で絞る方法は上の行） |

### 7.3 比較のコマンド

```powershell
# 生成速度（先に ollama-register で GGUF を Ollama に登録する）
uv run python scripts/bench_speed.py --output bench_speed.json
# 今の CLI の回答を測る（付属の例の資料）
uv run python scripts/bench_qa.py --variants neuracpu_cli,neuracpu_long --output bench_qa.json
# 他のアプリの資料で、検索付き回答を測る
uv run python scripts/bench_qa.py --output bench_qa.json --qa-file <質問.json> --source <資料> [--profile <検索設定.toml>] [--system-file <指示.txt>]
# 埋め込みモデルの比較（候補は bench_search_profile.py の CANDIDATE_EMBEDDINGS。無ければ取得する）
uv run python scripts/bench_search_profile.py --embedding-model bge-m3-q8 --chunks 250:60,700:100 --output data/bench/embed_bge-m3-q8.json
uv run python scripts/bench_search_profile.py --embedding-model ruri-v3-130m --chunks 250:60 --output data/bench/embed_ruri-v3-130m.json
```

## 8. 設計の判断

- **合わせる・比べる・計算するはコードで先に済ませる**: 小さなモデルに全部の資料を渡して考えさせるより、資料のつながり・新旧・食い違い・式をコードで確かめ、短い文だけを読ませる方が、速く、正解も多い（[3.8](#38-複数の資料を合わせる長考と-combine)）。
- **計算を「大きいモデル」より「検索と根拠の選別」に回す**: 16 GB・CPU のみの PC では、7B を既定にするより 3〜4B の量子化モデル＋取りこぼしにくい検索＋根拠の絞り込みの方が、速さと正確さの釣り合いが良い。
- **複数の検索を順位で混ぜる**: 固定比率（例: `0.7 × dense + 0.3 × sparse`）は尺度の違うスコアを足すので壊れやすい。BM25・Dense・構造リンクを RRF で統合し、エラーコードやファイル名・関数名の完全一致も拾う。
- **差分索引**: ファイルの実体を複製せず、パス・位置・抽出した文字・ベクトル・ハッシュだけを持つ。内容のハッシュと埋め込みモデルの同一性で再利用し、モデルや索引の版が変われば作り直す。
- **小規模では NumPy の全件計算**: 近似最近傍探索のサービスを足さずに済む。大規模になったら FAISS/HNSW などを足せる形にしている。
- **reranker は、読ませる量を減らすために使う**: 並べ替えにかかる時間（1〜2 秒）より、根拠を短くして減る時間の方がずっと長い。並べ替えずに短くすると正解が減るので、必ず組にする。検索サーバーは使う側ごとに資料が違うため、任意のまま。
- **PC で変わるものだけを PC ごとに決める**: スレッド数と読ませる量は PC で測り、根拠の選び方としきい値は、質問の組で測って全部の PC で同じにする。
- **場所はコードで示す**: 資料のパスをモデルに読ませて書き写させず、引用 ID から CLI が表示する。読む量が減り、写し間違いもなくなる。
- **Web は検索語だけを送るコネクタ**: 最新情報を取りに行く道具として扱い、ローカルの内容を含む検索語を外へ送らない。
- **測ってから最適化する**: 検索の評価（Recall@k など）と回答の評価、速度とメモリを分けて測る。検索器・reranker・量子化・スレッド・モデルを一度に複数変えない。

## 9. 既知の制約と今後の課題

- 画像や画像だけの PDF の文字認識（OCR）はしない。
- 検索サーバーの Wikipedia 検索は2つの記事を選ぶが、Wikipedia の API が1回に本文を返すのは1記事・1200 字までなので、根拠になるのはそのうちの1記事の冒頭だけになる（どちらが返るかは選べない）。「東京タワーの高さ」で東京スカイツリーの記事だけが返ることがある。
- キーなしの検索先は、どれも動き続ける保証がない。気象庁の予報は、ホームページの画面のためのデータで、形が予告なく変わることがある。使う側が画面や文に出す時は、出典（例:「気象庁ホームページの予報を加工」）を書く。はてなの検索の RSS は、プログラムからの利用を認める明文を規約に見つけられなかった。多くの人に配るアプリで使う時は、先に確かめる。
- `hatena` の結果には個人のブログや感想が混ざり、書いてあることが正しいとは限らない。使う側は、出典の題名と日付を見せる。
- 長考は、必要な資料がそろっていても間違えることがある（最後に測った12問で2問）。どの資料の数を足すかの取り違えは、式の検算では見つからない。評価の質問は短い作り話なので、本物の資料や Web での正解の割合は測っていない。
- 資料を絞る長考でも、同じ日付の資料で値が違う時に片方だけを答えること、書かれていない数の思い込み、差は正しいのに比べる向きを逆に答えることが残った（31 問で 4〜5 問）。必要な文は読ませていた。
- 他の処理で PC が遅く、メモが計算の前で切れると、暗算になり、時刻の足し算などを間違えることがある。式を書かせてから答えさせても、計算の 16 問で正解は増えなかった（12 → 11 問）。
- 長考のモデルを別にすると、普段の質問と長考を切り替えるたびにモデルを読み込み直す。1〜6 秒かかり、空きメモリが少ないほど遅い。
- 長考が 30 秒に収まるかは PC と LLM による。指示文や資料を読み終わるまでは打ち切れない。測った PC では、Web を調べる質問で 27〜30 秒かかった。
- 長考のつながり探しと食い違いの判定は、珍しい語と数字だけを手がかりにする。言い換えだけでつながる資料や、数字でない食い違い（「営業中」と「閉店」など）は見つけられず、LLM の読み取りに任せる。Web の記事どうしはつながない。
- Dense 検索は全件計算なので、小〜中規模の索引向け。
- 引用した文が主張を支えているかは自動では証明できない（人の確認が要る）。
- 検索サーバーの「資料に答えなし」の判定は類似度のしきい値だけで決めるので（既定の時）、資料と同じ話題で資料に書かれていない質問（例: 「Docker で動かす手順」）には根拠を返してしまう（[7.2](#72-計測結果の要約)）。プロファイルの `min_rerank` で大きく減らせるが、なくならない。使う側は根拠に答えがあるかを自分でも確かめる。
- PC ごとの調整（[4.7](#47-pc-ごとの調整)）は、1台の PC と、速さの違う PC をまねたテストでしか確かめていない。効率コアの多い CPU や ARM では、選んだ値が最速でないことがある。
- CLI では、指示の一文を中身なしで復唱する失敗が、並べ替えの点数が低い時と、並べ替えを使わない時に残る。別の分野の資料では、答えのある 20 問のうち 8 問で点数が `-2.0` を下回り、外れた4問は全部これだった。短い質問では点数が低く出やすい。
- 小さなモデルは、根拠の中の別の数（別の設定のポート番号など）を答えることがある。63問で2問と少なく、直す処理は入れていない。使う側は、数を答える質問では根拠と照らして確かめる。
- `max_chars` が 250 字ほどと少ない時、質問と答えの文に同じ語がないと、正しい箇所が見つかっても答えの文が根拠から外れることがある（[7.2](#72-計測結果の要約)）。既定の 700 字では、測った3つの資料で外れなかった。
- 3〜4B のモデルは、資料の言葉を使っていても逆の意味に読み違えることがある。
- BitNet.cpp は別にビルドが必要で、論文の速度の倍率がこの種の PC や日本語の品質で出る保証はない。
- 既定の LLM（Qwen2.5-3B-Instruct）は Qwen Research License で、研究・評価の目的に限られる。商用で使う時はモデルを替える（[4.5](#45-モデル)）。
- 短い根拠の効果は、日本語の質問と Qwen2.5-3B でだけ測った。他のモデル、広い質問、コード、英語の質問では測っていない（後の3つでは使わない）。Qwen3-4B の回答の正確さも、既定の構成と比べていない。

## 10. 参考資料

- Qwen3 Technical Report: [arXiv:2505.09388](https://arxiv.org/abs/2505.09388) / [Qwen3 4B GGUF](https://huggingface.co/Qwen/Qwen3-4B-GGUF)
- llama.cpp: [リポジトリ](https://github.com/ggml-org/llama.cpp) / [投機的デコード](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md) / [CPU での投機的デコードの調査 issue](https://github.com/ggml-org/llama.cpp/issues/21453)
- BitNet b1.58: [技術報告](https://arxiv.org/abs/2504.12285) / [bitnet.cpp](https://arxiv.org/abs/2502.11880) / [Microsoft の実装](https://github.com/microsoft/BitNet)
- CodeRAG（EMNLP 2025）: [論文](https://aclanthology.org/2025.emnlp-main.1187/) / DraCo（ACL 2024）: [論文](https://aclanthology.org/2024.acl-long.431/)
- RAG の評価: [Evaluation of Retrieval-Augmented Generation: A Survey](https://arxiv.org/abs/2405.07437)
- RRF によるハイブリッド検索: [Microsoft Learn](https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/rag/rag-information-retrieval)
- 文脈の刈り込み: [Provence（ICLR 2025）](https://arxiv.org/abs/2501.16214)
- 食い違う資料を、生成の前に確かめて弱い主張を外す: [ArbGraph](https://arxiv.org/abs/2604.18362) / 小さなモデルは資料に忠実: [Quantifying Prior Dominance in RAG Systems](https://arxiv.org/abs/2606.23695)
- LLM の仕事をコードに移し、1つずつ解く: [DeFT-RAG](https://arxiv.org/abs/2610.37826) / 資料ごとの取り出しが弱点になる: [X-MADAM-RAG](https://arxiv.org/abs/2606.12903)
