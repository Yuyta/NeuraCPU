# NeuraCPU × PiCar-X 境界整理計画

更新日: 2026-12-13

## 目的

非LLM検索・回答品質・モデル管理をNeuraCPUで再利用できる形にしつつ、PiCar-Xの対話・音声・車体制御を車体側の責務として保つ。先に責務と契約を固定し、その後に設定、処理、モデル資産を段階的に整理する。

この計画は既存動作を壊さずに境界を整える。HTTP検索契約やモデル経路を一度に作り直さない。

## 現状で確認した結合

NeuraCPU本体とPiCar-X AgentはPythonモジュールを直接importせず、ローカルHTTPで検索結果を受け渡している。検索サーバーは127.0.0.1だけで待ち受け、GET /healthとPOST /searchを提供する。このプロセス分離は維持する。

実際には、次の責務・資産がリポジトリ間で交差している。

1. **NeuraCPUの検索設定がPiCar-Xの評価値に固定されている。** neuracpu/search_server.pyのCHUNK_CHARS=250、CHUNK_OVERLAP=60、MIN_DENSE・MIN_SPARSE・STRONG_DENSEは、PiCar-Xの操作マニュアルを使った計測から入った。HTML表のセル区切り（keep_table_cells）も同じ資料から入ったが、根拠包含率が下がったためNEURACPU_TABLE_CELLS=1の時だけ有効になっている。
2. **回答の汎用候補処理がPiCar-X Agentにある。** is_broken_answer、ungrounded_numbers、best_sentenceは、資料回答の後処理としてneuracpu_agent.pyにある。回答文、引用、聞き返し方針はPiCar-X固有。
3. **評価用データと設定が混在している。** NeuraCPUのscripts/bench_qa.pyとbench_speed.pyには、PiCar-X人格の指示と測定条件が入っている。PiCar-X固有の正解質問と会話評価はPiCarX側にあり、eval_data.py --write-qaでNeuraCPUのbench_qa.pyへ渡せる。
4. **GGUFの所有元と推論実行者が異なる。** GGUFはNeuraCPU/modelsに置き、PiCar-Xのclient.pyがパスを読み、Ollamaへ登録してAgentが使う。
5. **サービスの起動・キャッシュ・ログをPiCar-Xが直接管理する。** client.pyはNeuraCPUの.venvとsearch_server.pyを直接起動し、--source・--cache-file・--portで資料・索引の保存先・ポートを渡す。NeuraCPU形式の索引とサーバーログはPiCar-Xのdata配下に置く。PiCar-X側の索引ファイル名index_v3.npzは、rag_engine.pyのINDEX_VERSION=3に手で合わせている。
6. **Web検索の設定をPiCar-Xが持っている。** /searchのkind=webはBraveかWikipediaへ検索語を送る。BRAVE_SEARCH_API_KEYはPiCar-Xの設定画面で入力し、起動時の環境変数としてNeuraCPUへ渡っている。

## 目標の責務

| 領域 | NeuraCPU | PiCar-X |
|---|---|---|
| 資料処理 | 汎用の抽出、分割、索引、検索、順位付け、根拠の抜粋 | PiCar-X固有の資料・知識ファイルを所有し、検索対象と検索プロファイルを指定 |
| 回答品質 | 複数の中立データで汎用性を確認した選択・根拠検査の部品 | どの返答をするか、引用や聞き返し、声に出す文の方針 |
| 会話Agent | 自分のCLIと汎用タスク | 人格、会話履歴、SQLite記憶、車体状態の統合、音声入出力 |
| 車体 | 関与しない | 意図の分類、行動ポリシー、センサー、走行、安全停止 |
| モデル資産 | モデルカタログ、GGUFの版・ライセンス・取得・配布手順、Ollama登録コマンド | 設定された論理モデル名を選ぶ。NeuraCPU内のファイルパスを読まない |
| Web検索 | 検索プロバイダーの実装、送る検索語の加工、APIキーの読み込み | Web検索を使うかの判断。APIキーの入力欄は持ってよいが、渡し方はNeuraCPUの起動契約に従う |
| 接続 | 検索API、起動コマンド・プロファイル形式・健康状態の仕様 | HTTPクライアントと検索失敗時の会話継続 |

**検索APIは検索と根拠選択を担当し、LLM回答生成は担当しない。** 回答生成APIは別の契約として必要性が示されるまで追加しない。PiCar-Xの安全ループはPi側に置き、NeuraCPUへ移さない。

PiCar-Xが知識として使うOllamaモデル（NEURACPU_KNOWLEDGE_MODEL、既定qwen3.5:4b）はOllamaから取得するもので、NeuraCPUのモデル資産ではない。NeuraCPUが所有するのはNeuraCPU/modelsのGGUF（会話用のqwen2.5-3b、埋め込み用のbge-m3）だけとする。

## 実行順

### 0. 現行契約と基準値を記録する

- /healthと/searchの要求・応答・制限・失敗時の意味を、NeuraCPU側の契約資料に固定する。
- HTTPだけでなく、起動の約束も現行契約として記録する。`<NeuraCPU>/search_server.py`という置き場所、NeuraCPUの.venvのPythonで起動すること、--port・--source・--cache-file・--threadsの意味、BRAVE_SEARCH_API_KEYとNEURACPU_TABLE_CELLSの環境変数。
- PiCar-X側の音声・資料・雑談・操作評価と、NeuraCPU側の一般資料評価を別々の基準値として保存する。
- 検索結果、回答品質、応答時間、索引サイズを分けて比較する。

**完了条件:** 現行クライアントが期待するHTTP応答と起動の約束、検索結果の意味、PiCar-X/NeuraCPU別の評価セットが文章で特定できる。

### 1. 検索設定を外から渡せるようにする

この手順は3段に分け、順番を守る。PiCar-Xが値を明示する前にNeuraCPUの既定値を変えると、PiCar-Xの検索品質が下がるため。

1. **設定を外から渡せるようにする（既定値は変えない）。** チャンク長・重なり・検索しきい値・根拠文字数を、起動時の設定（プロファイル）として渡せるようにする。既定値は現行の250・60・現行しきい値のままにする。手順4の起動コマンドより先に使えるよう、既存の`search_server.py`にも`--profile`を足す（省略時は現行どおり）。
2. **PiCar-Xが値を明示する。** PiCar-X側の計画の手順2で、PiCar-Xの検索プロファイルに250・60・現行しきい値を書き、起動時に渡す。PiCar-Xの評価が基準値と同じであることを確認する。
3. **NeuraCPUの既定値を決め直す。** その後で、NeuraCPU自身の評価資料で既定値を測り直して変える。

あわせて次を整える。

- 索引構築設定（チャンク長・重なり・埋め込みモデル）は起動時のプロファイルに置く。しきい値は埋め込みモデルと資料に依存するので、同じくプロファイルに置く。要求ごとに変えてよいのはtop_kと根拠字数だけとする。
- 索引ファイルはプロファイルごとに分ける（設定から作った短い識別子をファイル名に含める）。チャンクの識別子は本文のハッシュから作るので、別設定のベクトルを誤って使うことはない。ただし同じファイルを別設定で使い回すと、毎回すべて埋め込み直して上書きする。これを防ぐのが目的。
- INDEX_VERSIONを上げた時に使う側がファイル名を手で変えなくて済むよう、索引ファイル名の決め方はNeuraCPUが持つ。使う側は保存先のフォルダだけを指定する。
- 既存の/healthと/searchを維持したまま、API版と利用可能な機能を確認できる形にする。新しい項目は後方互換で追加する。

**完了条件:** NeuraCPUの標準資料とPiCar-Xマニュアルを、それぞれ別のプロファイルで索引・検索でき、索引ファイルが別になる。PiCar-Xの評価は既定値の変更前後で変わらない。

### 2. 汎用処理とアプリ方針を分ける

- 検索順位付け・根拠文の選択・文書構造処理など、NeuraCPU内ですでに検索結果を作る処理を中心に評価する。
- PiCar-Xのis_broken_answer、ungrounded_numbers、best_sentenceは、関数名だけでNeuraCPUへ移さない。NeuraCPU CLIとPiCar-X双方の中立な評価で再利用性を確認する。
- 汎用性が確認できた処理はNeuraCPUの部品またはHTTP機能として一度だけ実装する。PiCar-Xの「どう言い換えるか」「答えがない時どう話すか」はPiCar-X側に残す。
- 新しいHTTP機能を加える場合は、目的・入出力・時間上限・失敗時の扱いを先に仕様化する。/searchに回答生成を混ぜない。

**完了条件:** 各処理に所有者と評価セットがあり、同じロジックの複製がない。PiCar-Xの発話方針は維持される。

### 3. 評価データを所有プロジェクトへ整理する

- NeuraCPUの既定ベンチマークはNeuraCPUの資料・中立的な質問・一般的な回答指示を使う。bench_qa.pyとbench_speed.pyからPiCar-X人格の指示を既定値から外す。
- PiCar-Xの操作マニュアル、PiCar-X人格、行動判断の質問と正解はPiCarXの評価コードに置く。
- NeuraCPUのベンチマークが外部資料・外部質問ファイル・外部の指示を測る機能は保つ。PiCar-Xのeval_data.py --write-qaで書き出した質問をbench_qa.pyで測る経路は残し、この受け渡し形式を契約として記録する。
- ruri-v3-30m、static-embedding-japanese、BM25Sなどの比較は、NeuraCPU側の中立ベンチマークとPiCar-X側の実資料評価を分けて行う。

**完了条件:** NeuraCPU単体の評価からPiCar-X固有文言を外しても既定評価を実行でき、PiCar-Xの測定は従来と同じ条件で再現できる。

### 4. モデル資産・起動・キャッシュの所有を整理する

- GGUFとモデル情報はNeuraCPUが所有する。モデルキーからOllama用の論理名を登録するコマンド（例: `neuracpu ollama-register <モデルキー> --name <論理名>`）をNeuraCPUが提供する。
- PiCar-Xは設定済みモデル名で実行時プロバイダーを呼び、GGUFパスやNeuraCPUのmodelsディレクトリを扱わない。モデルがない時は、NeuraCPUの登録コマンドを呼ぶか、利用者へ手順を案内する。初回に手作業なしで使える現在の使いやすさは保つ。
- 起動はNeuraCPUが定義する1つのコマンドに寄せる（例: `neuracpu serve --profile <設定ファイル> --data-dir <保存先>`）。使う側は「NeuraCPUの場所」と「このコマンド」だけを知り、.venv内のPythonやsearch_server.pyの場所は知らない。
- PC（Windows）は使う時だけ起動し、GUIから使えることを優先するため、常駐サービスを前提にしない。使う側が必要な時に起動コマンドを呼ぶ形を標準とし、すでに起動済みのサービスへURLだけで接続する形も選べるようにする。
- 検索元の文書と検索プロファイルはPiCar-Xが所有し、起動時にプロファイルファイルとして渡す。生成した索引・サービスログはNeuraCPUの実行データとして、--data-dirで保存先を指定できるようにする。どちらもリポジトリへ入れない。
- Web検索のAPIキーは、起動コマンドが環境変数またはプロファイルで受け取る形を契約に書く。使う側の設定画面にキーの入力欄があってもよい。
- 移行期間は既存の`<NeuraCPU>/search_server.py`の起動を残し、新しい起動コマンドが同じ検索結果と失敗時動作を返した後に旧経路を廃止する。

**完了条件:** PiCar-Xが知るのはNeuraCPUの場所・起動コマンド・HTTP契約・論理モデル名だけで、.venv、search_server.py、GGUFパス、索引ファイル名を知らずに検索サービスと設定済みのLLMを使える。

### 5. 対応確認と性能改善を行う

- NeuraCPUでは設定別の検索再現率・根拠包含率・検索時間・索引メモリを測る。
- PiCar-Xでは音声から最初の返答音声まで、各段階のP50/P90、操作正確度、誤動作を測る。
- 検索設定、埋め込み、リランカー、モデルを一度に複数変えない。
- 両側の契約テストと統合確認が通ってから旧設定を削除する。PiCar-XのHTTP APIや40Hz安全系には変更を波及させない。

## 進捗

### 2026-12-07

- 手順1の1段目: `--profile`（TOML）で検索設定を起動時に受け取る。既定値は変えていない（PR #1）。
- 手順0・1: /healthに`api`（"1.1"）・`features`・`profile`（実際に使っている設定のID）を足した。既存の項目は変えていない。プロファイルの読み込みのテストを足した。
- 手順4: 起動コマンド`python -m neuracpu serve`を足した。使う側は`uv run --project <NeuraCPUの場所> --no-sync python -X utf8 -m neuracpu serve --instance <名前> ...`で起動し、.venvやsearch_server.pyの場所を知らない。索引は`data/search/<instance>/index.<設定のID>.npz`（`--data-dir`で変更可）に置き、使う側は索引の名前を持たない。従来の`search_server.py --cache-file`の起動も移行期間は使える。
- 手順4: `--owner-pid`を足した。Windowsでuvだけを止めると検索サーバーが残ってポートを掴み続けたため、使う側が終わったら約2秒で自分で止まる。使う側はプロセスの木ごと止める（`taskkill /T`）。
- 手順4: `python -m neuracpu ollama-register --model <キー> --name <名前>`を足した。FROMの1行だけのModelfileで登録し、結果をJSONの1行で返す。使う側はGGUFのパスを持たない。
- 起動失敗の文言（依存なし・古いNeuraCPU・プロファイルの値・名前）をSPEC.md「4.3」に固定し、使う側が理由を案内できるようにした。
- PiCar-X側の切り替え（launcher.pyとollama_model.py）はPiCar-Xのセッションが行う。
- 手順3: bench_qa.pyの短い指示とbench_speed.pyの会話Agentの指示を、特定のアプリの人格を持たない文にした。アプリの条件で測る時は、bench_qa.pyの`--profile`（検索プロファイル）と`--system-file`（指示）、bench_speed.pyの`--agent-system-file`でアプリ側のファイルを渡す。bench_qa.pyの細かい索引は、検索サーバーの定数ではなくプロファイルの値で切る。

### 2026-12-08（手順1の3段目: NeuraCPUの既定値の決め直し）

- NeuraCPU自身の評価資料を作った: `scripts/search_qa.jsonl`（NeuraCPUのREADME・SPEC・docs/の例について52問、うち答えなし14問、調整用と確認用に半分ずつ）と`scripts/bench_search_profile.py`（`/search`と同じ処理で、設定ごとに根拠の当たりと「答えなし」の判定を測る。LLMは使わない。資料はf47e3dbの版から取り出すので、文書が変わっても同じ条件で測り直せる）。
- 結果: 既定値（250・60・0.5・11.0・0.62）は変えない。250文字は根拠に答えが入る数が最も多かった（31/38）。しきい値は答えのある質問とない質問で類似度が重なり、選び直しても確認用の質問で良くならなかった（数字はSPEC.md「7.2」）。
- これで既定値は「PiCar-Xの資料で決めた値」のままではなく、NeuraCPU自身の評価でも確かめた値になった。PiCar-Xは自分のプロファイルで6つの値をすべて渡しているので、影響はない。
- 分かった制約: 「答えなし」の判定は話題の違う質問しか外せない。同じ話題で資料にない質問には根拠を返す（SPEC.md「9」）。

- 手順3の残り: PiCar-X側が、Agentの実際の指示と質問を書き出してbench_qa.py・bench_speed.pyへ渡す手順をそろえた（PiCar-Xの`eval_data.py --write-system`・`--write-agent-system`、NEURACPU_EVALUATION.md「7. 再現方法」）。

### 2026-12-09（手順2: 答えの検査をどちらが持つか）

- PiCar-Xの3つの検査（`is_broken_answer`・`ungrounded_numbers`・`best_sentence`）を、NeuraCPU自身の評価資料（63問）でNeuraCPUの答えにかけた: `scripts/bench_answer_checks.py`。答えは2つのモデル（Qwen2.5-3B・qwen3.5:4b-text）と2つの形（検索サーバーの根拠・CLIの根拠）で作った。
- 結果: 3つともNeuraCPUの部品にしない。PiCar-Xの発話の方針としてPiCar-Xが持つ（数字はSPEC.md「7.2 答えの検査」）。
  - 中身のない答えは252件で一度も出なかった。
  - 根拠にない数は、正しい答えに反応する方が多かった（CLIの答えに出典のパス・行番号・否定の例が入るため）。誤った数の多くは根拠の中の別の数で、この検査では外せない。
  - 根拠の一文だけで答えると、LLMの答えより正解が少なかった。
- 評価のために3つの関数を評価スクリプトに写したが、NeuraCPUの本体からは使わない。これで手順2の完了条件（所有者と評価セットがあり、同じロジックの複製がない）を満たす。
- 分かった課題（手順5の候補）: 小さなモデルは根拠の中の別の数（別の設定のポート番号など）を答える。根拠の選び方で、質問の語と同じ行にある数を残すなどの改善ができるかを測る。

### 起動待ちの扱い（2026-12-09に決定）

- 設定を変えた直後の索引作りがPiCar-Xの起動待ち（120秒）を超えることがある件は、PiCar-X側で待ち時間を延ばす。NeuraCPUの`/health`に「準備中」を足すには、索引作りの前にポートを開け、`/health`の版と使う側の読み方を両方変える必要があるため、今は行わない。手順5で索引作りが速くならなければ、改めて検討する。

未実施: 手順5。移行期間の互換の起動（`search_server.py --cache-file`）の削除は、PiCar-Xが後戻り経路を消した後。

### 2026-12-13（手順4の残り: モデル資産の版とライセンス）

- 目標の責務（NeuraCPUがGGUFの版・ライセンス・取得・配布手順を持つ）のうち、版とライセンスが一覧になかった。組み込みの4モデルに、取得する版（Hugging Faceのコミット）、SHA-256と大きさ、取得元と元のモデルのライセンスを書いた（`neuracpu/model_manager.py`）。
- 取得は版で固定し、取得の直後に大きさとSHA-256を確かめる。`scripts/download_models.py <キー> --verify`で手元のファイルも確かめられる。手元のqwen-3bとbge-m3は一致した。rerankerの取得も版で固定した。
- 既定の会話モデル`qwen-3b`（Qwen2.5-3B-Instruct）は**Qwen Research License**（研究・評価の目的に限る）だった。PiCar-XがOllamaへ登録して使うのもこのGGUF。商用で使う時は許諾が要る（SPEC.md「4.5」）。
- 配布: NeuraCPUはGGUFを配らない。使う人が取得元から取る。手元のファイルは変えていないので、PiCar-Xの動作と索引は変わらない。

## 全体の完了条件

- NeuraCPUコアにPiCar-Xの行動・車体仕様・固定評価指示・PiCar-X資料で決めた既定値がない。
- PiCar-XにNeuraCPUの内部モジュール、.venv、search_server.py、GGUF、索引ファイル名への依存がない。NeuraCPUの場所と起動コマンドだけを知る。
- PiCar-X固有の資料・検索プロファイル・評価はPiCar-Xが所有し、NeuraCPUの汎用設定とは分けて再現できる。
- /healthと/searchの互換性、エラー処理、検索品質、応答時間が両リポジトリで確認される。
- PiCar-XはNeuraCPU停止時に会話を安全に継続または案内する。NeuraCPUの停止は走行に影響しない。

## 対象外

- PiCar-Xの安全ループや走行モデルをNeuraCPUへ移すこと。
- 検索サーバーをLLM回答APIへ一括変更すること。
- 常駐サービスを前提にすること（必要な時の起動を標準に保つ）。
- 評価で有効性を確認する前に、新しい埋め込み・分類器・リランカーを本番経路へ入れること。
- PiCar-X固有の処理を汎用化の名目で一括移動すること。

対応するPiCar-X側計画: PiCarXリポジトリのNEURACPU_INTEGRATION_PLAN.md
