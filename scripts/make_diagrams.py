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
# 層ごとのシステム構成図。説明は短い英語にし、細かい役割は SPEC.md の表に任せる
s = SVG(1200, 676, "NeuraCPU architecture",
        "Everything inside the frame runs on the local CPU. Only search queries and "
        "first-run model downloads leave the machine.")
X1, X2, X3, BW, BH = 200, 450, 690, 210, 72  # 3 columns, box size
MID = [X1 + BW / 2, X2 + BW / 2, X3 + BW / 2]


def band(y, h, label):
    s.parts.append(f'<rect x="28" y="{y}" width="888" height="{h}" rx="10" fill="#F9FAFB" '
                   f'stroke="#E5E7EB"/>')
    s.text(44, y + h / 2 + 5, label, size=13.5, color="#4B5563")


# clients (outside the machine boundary of NeuraCPU itself)
s.text(44, 109, "Clients", size=13.5, color="#4B5563")
s.box(X1, 76, BW, 56, "note", "User", ["~terminal"], size=12, center=True)
s.box(X2, 76, BW, 56, "note", "Other apps", ["~over local HTTP"], size=12, center=True)
s.box(X3, 76, BW, 56, "note", "Developer", ["~evaluation"], size=12, center=True)

s.frame(20, 148, 904, 484, "Local PC  ·  CPU only, no GPU")
band(176, 96, "Interface")
band(284, 108, "Core")
band(404, 96, "Inference")
band(512, 96, "Data")

# interface
s.box(X1, 188, BW, BH, "entry", "CLI", ["main.py · cli.py", "~interactive chat"], size=12, center=True)
s.box(X2, 188, BW, BH, "entry", "HTTP Search API", ["search_server.py · :18765", "~no LLM, caller answers"],
      size=12, center=True)
s.box(X3, 188, BW, BH, "entry", "Scripts", ["scripts/", "~benchmarks · evaluation"], size=12, center=True)

# core: the two search services are grouped
s.parts.append('<rect x="442" y="294" width="466" height="88" rx="12" fill="none" stroke="#D4911A" '
               'stroke-width="1.2" stroke-dasharray="5 4"/>')
s.box(X1, 302, BW, BH, "orch", "Chat orchestrator", ["router · prompt · citations", "~neuracpu/cli.py"],
      size=12, center=True)
s.box(X2, 302, BW, BH, "cap", "Retrieval engine", ["BM25 + dense + RRF", "~rag_engine.py"],
      size=12, center=True)
s.box(X3, 302, BW, BH, "cap", "Web search", ["Brave · Wikipedia (ja)", "~web_search.py"], size=12, center=True)

# inference
s.box(X1, 416, BW, BH, "orch", "LLM runtime", ["llama.cpp · Qwen2.5-3B", "~BitNet.cpp optional"],
      size=12, center=True)
s.box(X2, 416, BW, BH, "orch", "Embeddings", ["BGE-M3 · llama.cpp", "~ONNX reranker optional"],
      size=12, center=True)

# data
s.box(X1, 524, BW, BH, "store", "Models", ["models/ · GGUF · ONNX", "~not in Git"], size=12, center=True)
s.box(X2, 524, BW, BH, "store", "Index cache", ["*.npz vectors", "~not in Git"], size=12, center=True)
s.box(X3, 524, BW, BH, "store", "Documents", ["docs/ · added folders", "~code (--project)"],
      size=12, center=True)

# external services
s.text(950, 262, "External services", size=13.5)
s.text(950, 280, "query text only", size=12, weight="400", color="#4B5563")
s.box(950, 292, 230, 56, "ext", "Brave Search API", ["~when API key is set"], size=12)
s.box(950, 352, 230, 56, "ext", "Wikipedia (ja)", ["~HTTP API without key"], size=12)
s.box(950, 524, 230, 56, "ext", "Hugging Face", ["~model download"], size=12)

# arrows
for x in MID:
    s.arrow([(x, 132), (x, 186)])
s.arrow([(MID[0], 260), (MID[0], 300)])
s.arrow([(MID[1], 260), (MID[1], 292)])
s.arrow([(MID[2], 260), (MID[2], 292)])
s.arrow([(X1 + BW, 338), (440, 338)])
s.arrow([(MID[0], 374), (MID[0], 414)])
s.arrow([(MID[1], 374), (MID[1], 414)])
s.arrow([(MID[0], 488), (MID[0], 522)])
s.arrow([(MID[1], 488), (MID[1], 522)])
s.arrow([(X2 + BW - 20, 374), (X2 + BW - 20, 398), (MID[2], 398), (MID[2], 522)])
s.arrow([(X3 + BW, 320), (948, 320)])
s.arrow([(X3 + BW, 366), (948, 366)])
s.arrow([(MID[0], 596), (MID[0], 620), (1065, 620), (1065, 582)], "first run only", 1075, 606,
        dashed=True)
s.text(28, 660, "Solid arrow: call  ·  Dashed arrow: download on first run  ·  "
       "Details of each part: SPEC.md §1", size=12, weight="400", color="#6B7280")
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
