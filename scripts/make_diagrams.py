r"""仕様書（SPEC.md）の図 assets/architecture.svg と assets/query_flow.svg を作り直す。

    .\.venv\Scripts\python.exe scripts\make_diagrams.py assets
"""
import sys
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
FONT = "'Segoe UI','Hiragino Sans','Yu Gothic UI','Meiryo','Noto Sans JP',sans-serif"
STYLE = {
    "entry": ("#EAF2FF", "#3D7BD9"),
    "orch": ("#E8F6EE", "#2E9E5B"),
    "cap": ("#FFF5E3", "#D4911A"),
    "store": ("#F2F3F5", "#8A919C"),
    "ext": ("#FDEDEC", "#D0504A"),
    "note": ("#FFFFFF", "#B8BEC7"),
}


class SVG:
    def __init__(self, w, h, title, subtitle):
        self.w, self.h = w, h
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'font-family="{FONT}">',
            '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#4B5563"/></marker></defs>',
            f'<rect x="0" y="0" width="{w}" height="{h}" rx="16" fill="#FFFFFF"/>',
            f'<text x="28" y="40" font-size="22" font-weight="700" fill="#111827">{escape(title)}</text>',
            f'<text x="28" y="64" font-size="13" fill="#4B5563">{escape(subtitle)}</text>',
        ]

    def box(self, x, y, w, h, kind, title, lines=(), size=12.5, title_size=14, center=False, dashed=False):
        fill, stroke = STYLE[kind]
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" '
                          f'stroke="{stroke}" stroke-width="1.6"{dash}/>')
        anchor = ' text-anchor="middle"' if center else ""
        tx = x + w / 2 if center else x + 12
        self.parts.append(f'<text x="{tx}" y="{y + 24}" font-size="{title_size}" font-weight="700" '
                          f'fill="#111827"{anchor}>{escape(title)}</text>')
        for i, line in enumerate(lines):
            color = "#374151"
            weight = ""
            if line.startswith("!"):
                line, weight = line[1:], ' font-weight="600"'
            if line.startswith("~"):
                line, color = line[1:], "#6B7280"
            self.parts.append(f'<text x="{tx}" y="{y + 46 + i * (size + 7)}" font-size="{size}" '
                              f'fill="{color}"{weight}{anchor}>{escape(line)}</text>')

    def chips(self, x, y, items, kind, size=11):
        """登録簿の中身を小さな札で並べる。「+」で始まる札は点線で、足せる場所を表す。"""
        _, stroke = STYLE[kind]
        for item in items:
            slot = item.startswith("+")
            width = sum(11.5 if ord(c) > 0x2000 else 6.8 for c in item) + 14
            dash = ' stroke-dasharray="4 3"' if slot else ""
            fill = "none" if slot else "#FFFFFF"
            self.parts.append(f'<rect x="{x}" y="{y}" width="{width:.0f}" height="18" rx="6" fill="{fill}" '
                              f'stroke="{stroke}" stroke-width="1.1"{dash}/>')
            color = "#6B7280" if slot else "#1F2937"
            self.parts.append(f'<text x="{x + 7}" y="{y + 13}" font-size="{size}" fill="{color}" '
                              f'font-weight="600">{escape(item)}</text>')
            x += width + 6

    def registry(self, x, y, w, kind, title, sub, rows):
        """登録簿の箱: 題名、説明、札の行（1行 78px、2行 100px の高さ）。"""
        h = 50 + len(rows) * 23 + 5
        fill, stroke = STYLE[kind]
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" '
                          f'stroke="{stroke}" stroke-width="1.6"/>')
        self.text(x + 12, y + 22, title, size=14)
        self.text(x + 12, y + 40, sub, size=12, weight="400", color="#374151")
        for i, items in enumerate(rows):
            self.chips(x + 12, y + 50 + i * 23, items, kind)
        return h

    def arrow(self, pts, label=None, lx=None, ly=None, dashed=False, anchor="start"):
        d = " ".join(f"{'M' if i == 0 else 'L'}{x},{y}" for i, (x, y) in enumerate(pts))
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        self.parts.append(f'<path d="{d}" fill="none" stroke="#4B5563" stroke-width="1.6"{dash} '
                          f'marker-end="url(#a)"/>')
        if label:
            self.parts.append(f'<text x="{lx}" y="{ly}" font-size="11.5" fill="#1F2937" '
                              f'text-anchor="{anchor}" font-weight="600">{escape(label)}</text>')

    def text(self, x, y, s, size=13, weight="700", color="#111827", anchor="start"):
        self.parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                          f'fill="{color}" text-anchor="{anchor}">{escape(s)}</text>')

    def frame(self, x, y, w, h, label, color="#9CA3AF"):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="none" '
                          f'stroke="{color}" stroke-width="1.4" stroke-dasharray="7 5"/>')
        self.text(x + 14, y + 22, label, size=12.5, color="#4B5563")

    def save(self, name):
        self.parts.append("</svg>")
        (OUT / name).write_text("\n".join(self.parts) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- architecture.svg
# 層ごとのシステム構成図。説明は短い英語にし、細かい役割は SPEC.md の表に任せる。
# 登録簿（コマンド・タスク・バックエンド・モデル）は札を並べた箱で描き、点線の「+」札で足せる場所を示す。
s = SVG(1200, 860, "NeuraCPU architecture",
        "Everything inside the frame runs on the local CPU. Going out: search queries, fetching the Web pages "
        "they find, and first-run model downloads.")
X1, W1 = 150, 240  # 会話の列（登録簿の札が入るよう広め）
X2, W2 = 420, 230  # 検索の列
X3, W3 = 670, 236
MID = [X1 + W1 / 2, X2 + W2 / 2, X3 + W3 / 2]
BH = 72
WC = 186           # 資料を合わせる箱。右に、検索へ直接向かう矢印の通り道を残す


def band(y, h, label):
    s.parts.append(f'<rect x="28" y="{y}" width="888" height="{h}" rx="10" fill="#F9FAFB" '
                   f'stroke="#E5E7EB"/>')
    s.text(44, y + h / 2 + 5, label, size=13.5, color="#4B5563")


# clients (outside the machine boundary of NeuraCPU itself)
s.text(44, 109, "Clients", size=13.5, color="#4B5563")
s.box(X1, 76, W1, 56, "note", "User", ["~terminal"], size=12, center=True)
s.box(X2, 76, W2, 56, "note", "Other apps", ["~over local HTTP"], size=12, center=True)
s.box(X3, 76, W3, 56, "note", "Developer", ["~evaluation"], size=12, center=True)

s.frame(20, 148, 904, 646, "Local PC  ·  CPU only, no GPU")
band(176, 96, "Interface")
band(284, 234, "Core")
band(530, 124, "Inference")
band(666, 100, "Data")

# interface
s.registry(X1, 188, W1, "entry", "CLI", "main.py · commands.py",
           [["/sources", "/model", "+ command"]])
s.box(X2, 188, W2, BH, "entry", "HTTP Search API", ["neuracpu serve · :18765", "~/search /embed /verify · no LLM"],
      size=12, center=True)
s.box(X3, 188, W3, BH, "entry", "Scripts", ["scripts/", "~benchmarks · evaluation"], size=12, center=True)

# core: tasks and the session on the left; combining sources above the two search services on the right
s.registry(X1, 308, W1, "orch", "Tasks", "tasks/ · chosen by prefix or match",
           [["grounded_qa", "deep_qa", "+ task"]])
s.box(X1, 428, W1, BH, "orch", "Session · toolkit", ["session.py · per-PC tuning", "~router · evidence · prompts"],
      size=12, center=True)
s.box(X2, 308, WC, BH, "cap", "Combine sources", ["synthesis.py · no LLM", "~links · dates · conflicts"],
      size=12, center=True)
WV = 200          # 主張の確かめ。右に、Scripts から検索へ向かう矢印の通り道を残す
s.box(X3, 308, WV, BH, "cap", "Claim check (NLI)", ["nli_verifier.py · mDeBERTa", "~opt-in: serve --verifier"],
      size=12, center=True)
s.parts.append(f'<rect x="{X2 - 8}" y="420" width="{X3 + W3 - X2 + 16}" height="88" rx="12" fill="none" '
               'stroke="#D4911A" stroke-width="1.2" stroke-dasharray="5 4"/>')
s.box(X2, 428, W2, BH, "cap", "Retrieval engine", ["BM25 + dense + RRF", "~rag_engine.py"], size=12, center=True)
s.box(X3, 428, W3, BH, "cap", "Web search", ["Brave · web_search.py", "~keyless · web_sources.py"], size=12,
      center=True)

# inference
s.registry(X1, 542, W1, "orch", "LLM backends", "llm/ · same ChatModel interface",
           [["llama.cpp (default)", "bitnet"], ["openai-compatible", "+ backend"]])
s.box(X2, 542, W2, BH, "note", "Local LLM server", ["Ollama · llama-server", "~optional · loopback only"],
      size=12, center=True, dashed=True)
s.box(X3, 542, W3, BH, "orch", "Embeddings", ["BGE-M3 (default) · llama.cpp", "~reranker: JA xsmall · BGE"],
      size=12, center=True)

# data
s.registry(X1, 678, W1, "store", "Models", "model_manager.py · GGUF · ONNX",
           [["built-in", "+ catalog.json"]])
s.box(X2, 678, W2, BH, "store", "Documents", ["docs/ · added folders", "~code (--project)"], size=12, center=True)
s.box(X3, 678, W3, BH, "store", "Index cache", ["*.npz vectors", "~not in Git"], size=12, center=True)

# external services
s.text(950, 336, "External services", size=13.5)
s.text(950, 354, "local documents are never sent", size=12, weight="400", color="#4B5563")
s.box(950, 368, 230, 56, "ext", "Brave Search API", ["~when API key is set"], size=12)
s.box(950, 432, 230, 56, "ext", "Keyless sources", ["~Wikipedia · Hatena · JMA · FX"], size=12)
s.box(950, 496, 230, 56, "ext", "Public Web pages", ["~text of the pages found"], size=12)
s.box(950, 670, 230, 56, "ext", "Hugging Face", ["~model download"], size=12)

# arrows
for x in MID:
    s.arrow([(x, 132), (x, 186)])
CX = X2 + WC / 2
s.arrow([(MID[0], 266), (MID[0], 306)])                      # CLI -> tasks
s.arrow([(CX, 260), (CX, 306)], "combine", CX + 8, 298)      # HTTP -> combine
s.arrow([(X2 + W2 - 22, 260), (X2 + W2 - 22, 418)], "local / web", X2 + W2 - 14, 298)  # HTTP -> search
s.arrow([(X3 + W3 - 16, 260), (X3 + W3 - 16, 418)])          # scripts -> search
s.arrow([(642, 260), (642, 279), (X3 + 40, 279), (X3 + 40, 306)], "verify", X3 + 48, 298)  # HTTP -> claim check
s.arrow([(X1 + W1, 344), (X2 - 2, 344)])                     # tasks (deep_qa) -> combine
s.arrow([(CX, 380), (CX, 418)])                              # combine -> search
s.arrow([(MID[0], 386), (MID[0], 426)])                      # tasks -> session
s.arrow([(X1 + W1, 464), (X2 - 10, 464)])                    # session (evidence) -> search
s.arrow([(MID[0], 500), (MID[0], 540)], "generate", MID[0] + 8, 528)
s.arrow([(X2 + W2 - 20, 500), (X2 + W2 - 20, 514), (MID[2], 514), (MID[2], 540)])     # retrieval -> embeddings
s.arrow([(X2 + W2 - 40, 500), (X2 + W2 - 40, 524), (660, 524), (660, 714), (X2 + W2 + 2, 714)])  # -> documents
s.arrow([(X1 + W1, 578), (X2 - 2, 578)])                     # openai-compatible -> local server
s.arrow([(MID[0], 642), (MID[0], 676)])                      # backends -> models
s.arrow([(MID[2], 614), (MID[2], 676)])                      # embeddings -> index cache
s.arrow([(X3 + W3, 444), (934, 444), (934, 396), (948, 396)])
s.arrow([(X3 + W3, 464), (948, 464)])
s.arrow([(X3 + W3, 484), (934, 484), (934, 524), (948, 524)])
s.arrow([(X1 + W1 - 40, 678), (X1 + W1 - 40, 660), (MID[1], 660), (MID[1], 616)], "ollama-register", X1 + W1 + 8, 655)
s.arrow([(MID[0], 756), (MID[0], 778), (1065, 778), (1065, 728)], "first run only", 1075, 758, dashed=True)
s.text(28, 824, "Solid arrow: call  ·  Dashed arrow: download on first run  ·  "
       "Details of each part: SPEC.md §1", size=12, weight="400", color="#6B7280")
s.chips(28, 836, ["+ …"], "note")
s.text(80, 849, "Registry slot: add a command, task, backend or model without changing the other parts "
       "(SPEC.md §4.6)", size=12, weight="400", color="#6B7280")
s.save("architecture.svg")

# ---------------------------------------------------------------- query_flow.svg
q = SVG(1200, 1190, "質問から回答まで",
        "A: CLI の 1 回の質問 / B: 索引づくり / C: ローカル検索の中身（検索サーバーも同じ検索を使う） / "
        "D: 複数の資料を合わせる（長考と combine）")
q.text(28, 98, "A. CLI の 1 回の質問（既定のタスク neuracpu/tasks/grounded_qa.py）", size=15)
steps = [
    ("1. 入力", ["/local /web /think", "などの接頭辞を外す", "~/sources /reindex 等の", "~管理コマンドは即実行",
                "比較・計算などは D へ"]),
    ("2. ルーター", ["難しい質問", "→ 温度 0.25＋検算指示", "通常 → 温度 0.55", "~短い根拠なら温度 0", "~挨拶だけなら検索しない"]),
    ("3. Web 要否", ["/web なら必ず", "--web 時は「最新・今日", "・価格…」を含む時", "~比較は最大 3 クエリ"]),
    ("4. 検索", ["ローカル: 上位 5 件", "~広い質問は 8 件", "日本語は並べ替える", "Web: Brave（任意）", "~詳しくは下の C"]),
    ("5. 根拠の配分", ["並べ替えたら 3 件から", "要点だけ 900 字", "他は ctx × 0.38 字", "~広い質問は × 0.52", "~Web 併用: 62%:38%"]),
    ("6. プロンプト", ["system の指示", "＋直近の履歴 2 件", "＋未信頼の根拠タグ", "~点数が低い時は", "~「不足と明記」を指示"]),
    ("7. 生成", ["最大 768 トークン", "引用 [local:N] [W1]", "出典はコードで表示", "~TTFT・tokens/s 表示", "~履歴は 8 件まで"]),
]
bw, gap, x0 = 152, 13, 28
for i, (title, lines) in enumerate(steps):
    x = x0 + i * (bw + gap)
    q.box(x, 112, bw, 132, "orch" if i not in (3,) else "cap", title, lines, size=12, title_size=13.5)
    if i:
        q.arrow([(x - gap + 1, 178), (x - 1, 178)])

q.text(28, 292, "B. 索引づくり（起動時・/reindex・ファイル変更の検知時。変わったチャンクだけ埋め込みを計算し直す）", size=15)
idx = [
    ("探す discover_files", ["対応拡張子・2 MiB 以下", "~.git / .venv / models / 隠しフォルダ", "~.env・鍵・lock ファイルは除外"]),
    ("取り出す extract_file", ["PDF・DOCX・XLSX・PPTX", "HTML・CSV/TSV・テキスト", "~ページ / シート / 行の位置を残す"]),
    ("分ける", ["文書: CLI は 700 字・重なり 100", "検索サーバーは 250 字・重なり 60", "コード: 関数・クラス単位", "~（Python は AST、他は宣言）"]),
    ("ベクトル化 BGE-M3", ["チャンク内容の SHA-256 と", "モデルの同一性で再利用", "~→ *.npz に保存（Git 管理外）"]),
]
iw, ig = 268, 22
for i, (title, lines) in enumerate(idx):
    x = 28 + i * (iw + ig)
    q.box(x, 306, iw, 120, "store" if i < 3 else "cap", title, lines, size=12, title_size=13.5)
    if i:
        q.arrow([(x - ig + 1, 366), (x - 1, 366)])

q.text(28, 466, "C. ローカル検索（LocalRAGEngine.search）", size=15)
q.box(28, 560, 140, 116, "entry", "質問", ["~日本語は 2〜3 字", "~の n-gram と", "~識別子に分解"], size=12)
par = [
    ("BM25（語の一致）", ["IDF つき・ファイル名一致を加点"]),
    ("Dense（BGE-M3）", ["埋め込みのコサイン類似度"]),
    ("構造リンク（コード）", ["上位の記号を参照・被参照する 1 ホップ"]),
]
for i, (title, lines) in enumerate(par):
    y = 486 + i * 92
    q.box(204, y, 262, 74, "cap", title, lines, size=12, title_size=13.5)
    q.arrow([(168, 618), (202, y + 37)])
    q.arrow([(466, y + 37), (500, 618)])
pipe = [
    (502, 150, "RRF で統合", ["k = 60", "重み 1 : 1 : 0.45", "~尺度の違うスコアを", "~順位で混ぜる"]),
    (686, 160, "弱い候補を外す", ["語の一致なし かつ", "cos < 0.27 は除外", "~--dense-threshold", "~で調整"]),
    (870, 160, "reranker（任意）", ["CLI: 日本語の質問", "serve: rerank_order", "上位 24 件を採点し再統合", "~失敗時は元の順位で継続"]),
    (1054, 124, "選ぶ", ["1 資料 2 件まで", "上位 k 件", "~[local:N]＋出典", "~パスと行番号"]),
]
prev = None
for x, w, title, lines in pipe:
    q.box(x, 560, w, 116, "orch" if not title.startswith("reranker") else "note", title, lines, size=12, title_size=13.5)
    if prev:
        q.arrow([(prev, 618), (x - 2, 618)])
    prev = x + w
q.text(1116, 712, "→ CLI は根拠として LLM へ", size=12, weight="600", color="#1F2937", anchor="middle")
q.text(28, 770, "検索サーバー（neuracpu serve）の kind: local の場合（他のアプリ向け。LLM は使わない）", size=13.5, color="#374151")
srv = [
    (1010, 168, "関連度ゲート", ["上位 1 件が", "cos ≥ 0.62、または", "cos ≥ 0.5 かつ BM25 ≥ 11", "~min_rerank: 点数で判定"]),
    (790, 190, "要点だけ抽出", ["質問と重なる行＋次の行", "上位から順に字数を配分", "~既定 700 字（200〜4000）"]),
    (570, 190, "JSON で返す", ["title・source・locator・heading", "text・score・sparse・dense", "~満たさなければ results: []"]),
]
for i, (x, w, title, lines) in enumerate(srv):
    q.box(x, 786, w, 114, "orch", title, lines, size=12, title_size=13.5)
    if i:
        q.arrow([(srv[i - 1][0] - 2, 843), (x + w + 2, 843)])
q.arrow([(1116, 722), (1116, 760), (1094, 760), (1094, 784)], None)

q.text(28, 946, "D. 複数の資料を合わせる（neuracpu/synthesis.py。集めて確かめる所まで LLM は使わない）", size=15)
join = [
    ("1. 集める", ["手元の資料: 上位 3 件", "Web: 質問に近い 2 件", "~Web へ送るのは質問だけ", "~C の関連度ゲートは使わない"]),
    ("2. つなぐ", ["見つかった文の珍しい語で", "手元の資料をもう 2 件", "~例: 担当者の名前", "~→ 内線一覧"]),
    ("3. 選ぶ", ["同じ案内の古い版を外す", "質問に近い 5 件に絞る"]),
    ("4. 縮めて並べる", ["質問に合う文だけ", "合わせて 900 字", "古い順に並べる"]),
    ("5. 食い違いを調べる", ["同じ言葉で違う数を探す", "新しい方・個人のブログで", "ない方を残す", "~決められなければ両方"]),
]
jw, jg = 212, 21
for i, (title, lines) in enumerate(join):
    x = 28 + i * (jw + jg)
    q.box(x, 960, jw, 122, "cap", title, lines, size=12, title_size=13.5)
    if i:
        q.arrow([(x - jg + 1, 1021), (x - 1, 1021)])
deep = [
    (960, 212, "combine: JSON で返す", ["results・conflicts・skipped"], "entry"),
    (648, 270, "長考: 1 回で書く", ["メモ → 計算 → 答え（残り時間に合わせて縮める）"], "orch"),
    (338, 270, "検算", ["計算違い・時間切れなら、答えだけ書き直す"], "orch"),
    (28, 270, "答え", ["出典つき・30 秒が目安"], "orch"),
]
for x, w, title, lines, kind in deep:
    q.box(x, 1112, w, 62, kind, title, lines, size=11.5, title_size=13.5)
q.arrow([(1066, 1082), (1066, 1110)])
q.arrow([(1000, 1082), (1000, 1097), (783, 1097), (783, 1110)])
q.arrow([(646, 1143), (610, 1143)])
q.arrow([(336, 1143), (300, 1143)])
q.save("query_flow.svg")
print("ok")
