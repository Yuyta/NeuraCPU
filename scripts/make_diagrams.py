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

    def box(self, x, y, w, h, kind, title, lines=(), size=12.5, title_size=14, center=False):
        fill, stroke = STYLE[kind]
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" '
                          f'stroke="{stroke}" stroke-width="1.6"/>')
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
s = SVG(1200, 800, "NeuraCPU の全体構成",
        "矢印は呼び出しの向き。点線の枠の中はすべてこの PC の CPU だけで動き、外へ出るのは検索語だけ")
s.frame(20, 78, 870, 702, "この PC の中（CPU のみ・GPU は使わない）")
C1, C2, C3, W = 40, 332, 635, 235
WM = 245
# row 1: entry points
s.box(C1, 112, W, 62, "entry", "main.py / cli.py", ["~対話 CLI（人が使う）"], center=True)
s.box(C2, 112, WM, 62, "entry", "scripts/", ["~評価・ベンチマーク・モデル取得"], center=True)
s.box(C3, 112, W, 62, "entry", "search_server.py", ["~HTTP 127.0.0.1:18765（他のアプリ）"], center=True)
# row 2
s.box(C1, 218, W, 222, "orch", "neuracpu/cli.py", [
    "① コマンドを判定",
    "~   /local /web /think /apply …",
    "② ルーター（難しさ・Web 要否）",
    "③ 根拠の文字数を配分",
    "④ 指示＋直近の会話＋根拠",
    "⑤ LLM でストリーム生成",
    "~--project: 構成ツリーとコード適用",
])
s.box(C2, 218, WM, 222, "cap", "neuracpu/rag_engine.py", [
    "!ハイブリッド検索（LocalRAGEngine）",
    "document_sources: 探索・抽出",
    "~  PDF / Office / HTML / CSV / コード",
    "code_index: 関数・クラス単位",
    "BM25 ＋ BGE-M3 ＋ 構造リンク",
    "~  → RRF で統合 → 1 資料 2 件まで",
    "cpu_reranker（任意・ONNX）",
])
s.box(C3, 218, W, 222, "orch", "neuracpu/search_server.py", [
    "LLM なし・答えは呼び出し側",
    "POST /search ・ GET /health",
    "索引は 250 字で細かく分割",
    "関連が弱ければ「該当なし」",
    "要点の行だけ抽出（既定 700 字）",
    "Web: Brave／キーが無ければ",
    "~       日本語版 Wikipedia",
])
# row 3
s.box(C1, 488, W, 116, "cap", "LLM（生成）", [
    "llama.cpp ＋ GGUF",
    "~既定 Qwen2.5-3B Q4_K_M（model_manager）",
    "BitNet.cpp（任意・bitnet_server）",
])
s.box(C2, 488, WM, 116, "cap", "neuracpu/web_search.py", [
    "Brave 検索 → 上位ページを取得",
    "公開 HTTPS のみ・robots.txt 順守",
    "~手元の資料の中身は送らない",
])
# storage
s.text(40, 640, "手元のファイル（索引・モデル・設定は Git 管理外）", size=12.5, color="#4B5563")
s.box(C1, 652, W, 108, "store", "docs/", [
    "組み込み資料（既定の検索対象）",
    "~sources.json（登録した資料の場所）",
    "~knowledge_cache.npz（埋め込み）",
])
s.box(C2, 652, WM, 108, "store", "利用者の資料・コード", [
    "/addsource ・ --source ・ --project",
    "~フォルダかファイルを指定",
    "~30 秒ごとに変更を検知して差分索引",
])
s.box(C3, 652, W, 108, "store", "models/", [
    "GGUF（LLM・BGE-M3）",
    "~reranker の ONNX（任意）",
    "~無ければ初回だけ自動取得",
])
# external
s.text(925, 430, "外部サービス", size=14)
s.text(925, 450, "送るのは利用者の検索語だけ", size=12, weight="400", color="#4B5563")
s.box(925, 470, 250, 62, "ext", "Brave Search API", ["~BRAVE_SEARCH_API_KEY がある時"])
s.box(925, 552, 250, 62, "ext", "日本語版 Wikipedia", ["~サーバーでキーが無い時（1 秒 1 回）"])
s.box(925, 672, 250, 70, "ext", "Hugging Face", ["~モデルが無い時だけ取得"])
# arrows
s.arrow([(C1 + W / 2, 174), (C1 + W / 2, 216)])
s.arrow([(C3 + W / 2, 174), (C3 + W / 2, 216)])
s.arrow([(C2 + WM / 2, 174), (C2 + WM / 2, 216)], "直接利用", C2 + WM / 2 + 8, 200)
s.arrow([(C1 + W, 318), (C2 - 2, 318)], "検索", C1 + W + 12, 310)
s.arrow([(C3, 318), (C2 + WM + 2, 318)], "検索", C3 - 12, 310, anchor="end")
s.arrow([(C1 + W / 2, 440), (C1 + W / 2, 486)], "生成", C1 + W / 2 + 8, 468)
s.arrow([(C1 + W - 10, 440), (C2 - 2, 520)], "Web", C1 + W + 2, 470)
s.arrow([(C3 + 20, 440), (C2 + WM + 2, 520)], "kind=web", C3 + 14, 474)
s.arrow([(C2 + WM, 530), (923, 501)], "検索語", 760, 506)
s.arrow([(C3 + W / 2 - 40, 440), (C3 + W / 2 - 40, 583), (923, 583)], None)
s.arrow([(C3 + W, 706), (923, 706)], "初回", 907, 698, dashed=True, anchor="middle")
s.save("architecture.svg")

# ---------------------------------------------------------------- query_flow.svg
q = SVG(1200, 900, "質問から回答まで",
        "A: CLI の 1 回の質問 / B: 索引づくり / C: ローカル検索の中身（search_server も同じ検索を使う）")
q.text(28, 98, "A. CLI の 1 回の質問（neuracpu/cli.py）", size=15)
steps = [
    ("1. 入力", ["/local /web /think", "などの接頭辞を外す", "~/sources /reindex 等の", "~管理コマンドは即実行"]),
    ("2. ルーター", ["難しい質問", "→ 温度 0.25＋検算指示", "通常 → 温度 0.55", "~挨拶だけなら検索しない"]),
    ("3. Web 要否", ["/web なら必ず", "--web 時は「最新・今日", "・価格…」を含む時", "~比較は最大 3 クエリ"]),
    ("4. 検索", ["ローカル: 上位 5 件", "~広い質問は 8 件", "Web: Brave（任意）", "~詳しくは下の C"]),
    ("5. 根拠の配分", ["ctx × 0.38 字", "~広い質問は × 0.52", "~（900〜6000 字）", "Web 併用: 62%:38%"]),
    ("6. プロンプト", ["system の指示", "＋直近の履歴 2 件", "~（1 往復・各 500 字）", "＋未信頼の根拠タグ"]),
    ("7. 生成", ["最大 768 トークン", "引用 [local:N] [W1]", "~TTFT・tokens/s 表示", "~履歴は 8 件まで"]),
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
    ("分ける", ["文書: 700 字・重なり 100", "コード: 関数・クラス単位", "~（Python は AST、他は宣言）"]),
    ("ベクトル化 BGE-M3", ["チャンク内容の SHA-256 と", "モデルの同一性で再利用", "~→ *.npz に保存（Git 管理外）"]),
]
iw, ig = 268, 22
for i, (title, lines) in enumerate(idx):
    x = 28 + i * (iw + ig)
    q.box(x, 306, iw, 112, "store" if i < 3 else "cap", title, lines, size=12, title_size=13.5)
    if i:
        q.arrow([(x - ig + 1, 362), (x - 1, 362)])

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
    (880, 140, "reranker", ["任意（--reranker）", "上位 24 件を採点", "~RRF で再統合", "~失敗時は外して継続"]),
    (1054, 124, "選ぶ", ["1 資料 2 件まで", "上位 k 件", "~[local:N]＋出典", "~パスと行番号"]),
]
prev = None
for x, w, title, lines in pipe:
    q.box(x, 560, w, 116, "orch" if title != "reranker" else "note", title, lines, size=12, title_size=13.5)
    if prev:
        q.arrow([(prev, 618), (x - 2, 618)])
    prev = x + w
q.text(1116, 712, "→ CLI は根拠として LLM へ", size=12, weight="600", color="#1F2937", anchor="middle")
q.text(28, 770, "search_server.py の場合（他のアプリ向け。LLM は使わない）", size=13.5, color="#374151")
srv = [
    (1010, 168, "関連度ゲート", ["上位 1 件が", "cos ≥ 0.62、または", "cos ≥ 0.5 かつ BM25 ≥ 11"]),
    (790, 190, "要点だけ抽出", ["質問と重なる行＋次の行", "上位から順に字数を配分", "~既定 700 字（200〜4000）"]),
    (570, 190, "JSON で返す", ["title・source・locator", "text・score・sparse・dense", "~満たさなければ results: []"]),
]
for i, (x, w, title, lines) in enumerate(srv):
    q.box(x, 786, w, 96, "orch", title, lines, size=12, title_size=13.5)
    if i:
        q.arrow([(srv[i - 1][0] - 2, 834), (x + w + 2, 834)])
q.arrow([(1116, 722), (1116, 760), (1094, 760), (1094, 784)], None)
q.save("query_flow.svg")
print("ok")
