"""Sinh sơ đồ so sánh Faster R-CNN / YOLO26 / DETR (slide 16:9, skin mặc định diagram-design)."""
import sys

PAPER, INK, MUTED, SOFT, ACCENT = "#f5f5f5", "#2d3142", "#4f5d75", "#5a6580", "#bf4520"
ACC_TINT = "rgba(191,69,32,0.08)"
SANS, MONO = "'Geist', system-ui, sans-serif", "'Geist Mono', ui-monospace, monospace"
W, H = 1280, 720
BW, BH, GAP, X0 = 132, 64, 90, 220
COL = [X0 + i * (BW + GAP) for i in range(5)]  # 220, 438, 656, 874, 1092 (end 1240)
ROWS = [32, 232, 432]
SLUG = "detector-compare"

arrows, nodes, labels = [], [], []


def line_y(r): return r + 48 + BH // 2


def box(x, y, name, sub, tag, kind="backend", w=BW, h=BH):
    fill, stroke, dash = {"backend": ("#ffffff", INK, ""),
                          "focal": (ACC_TINT, ACCENT, ""),
                          "input": ("rgba(79,93,117,0.10)", SOFT, ""),
                          "store": ("rgba(45,49,66,0.05)", MUTED, "")}[kind]
    cx = x + w / 2
    s = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{PAPER}"/>',
         f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="1"{dash}/>']
    if tag:
        tw = 8 + 6 * len(tag)
        s += [f'<rect x="{x + 8}" y="{y + 6}" width="{tw}" height="12" rx="2" fill="transparent" stroke="{stroke}" stroke-opacity="0.4" stroke-width="0.8"/>',
              f'<text x="{x + 8 + tw / 2}" y="{y + 15}" fill="{stroke}" fill-opacity="0.8" font-size="8" font-family="{MONO}" text-anchor="middle" letter-spacing="0.08em">{tag}</text>']
    if sub:
        s += [f'<text x="{cx}" y="{y + h / 2 + 6}" fill="{INK}" font-size="16" font-weight="600" font-family="{SANS}" text-anchor="middle">{name}</text>',
              f'<text x="{cx}" y="{y + h / 2 + 22}" fill="{SOFT}" font-size="12" font-family="{MONO}" text-anchor="middle">{sub}</text>']
    else:
        s += [f'<text x="{cx}" y="{y + h / 2 + 6}" fill="{INK}" font-size="16" font-weight="600" font-family="{SANS}" text-anchor="middle">{name}</text>']
    nodes.append("\n".join(s))


def arrow_h(x1, x2, y, label=None, accent=False):
    col, mk = (ACCENT, "arrow-accent") if accent else (MUTED, "arrow")
    arrows.append(f'<line x1="{x1}" y1="{y}" x2="{x2 - 2}" y2="{y}" stroke="{col}" stroke-width="1.2" marker-end="url(#{mk})"/>')
    if label:
        mid, tw = (x1 + x2) / 2, 7.4 * len(label) + 8
        labels.append(f'<rect x="{mid - tw / 2:.1f}" y="{y - 26}" width="{tw:.1f}" height="16" rx="2" fill="{PAPER}"/>'
                      f'<text x="{mid}" y="{y - 14}" fill="{col}" font-size="12" font-family="{MONO}" text-anchor="middle" letter-spacing="0.04em">{label}</text>')


def row_head(r, eyebrow, name, sub):
    nodes.append(f'<text x="40" y="{r + 66}" fill="{MUTED}" font-size="8" font-family="{MONO}" letter-spacing="0.14em">{eyebrow}</text>'
                 f'<text x="40" y="{r + 88}" fill="{INK}" font-size="16" font-weight="600" font-family="{SANS}">{name}</text>'
                 f'<text x="40" y="{r + 106}" fill="{SOFT}" font-size="12" font-family="{MONO}">{sub}</text>')


# ---- Hàng 1: Faster R-CNN (hai bước) ----
r = ROWS[0]; y, ly = r + 48, line_y(r)
row_head(r, "HAI BƯỚC · 2015", "Faster R-CNN", "đề xuất → phân loại")
box(COL[0], y, "Backbone", "CNN (ResNet)", "CNN")
box(COL[1], y, "RPN", "đề xuất vùng", "RPN", kind="focal")
box(COL[2], y, "RoI Pooling", "cắt từng vùng", "")
box(COL[3], y, "Head", "lớp + chỉnh box", "")
box(COL[4], y, "NMS", "lọc box trùng", "")
arrow_h(COL[0] + BW, COL[1], ly, "FEATURES")
arrow_h(COL[1] + BW, COL[2], ly, "~300 VÙNG", accent=True)
arrow_h(COL[2] + BW, COL[3], ly)
arrow_h(COL[3] + BW, COL[4], ly)
# feature map dùng chung: backbone đáy -> dưới RPN -> RoI đáy (elbow r=8)
bx, rx, by, py = COL[0] + BW / 2, COL[2] + BW / 2, y + BH, y + BH + 28
arrows.append(f'<path d="M{bx},{by} L{bx},{py - 8} Q{bx},{py} {bx + 8},{py} L{rx - 8},{py} Q{rx},{py} {rx},{py - 8} L{rx},{by + 2}" '
              f'fill="none" stroke="{MUTED}" stroke-width="1.2" stroke-dasharray="5,4" marker-end="url(#arrow)"/>')
mid = (bx + rx) / 2; tw = 7.4 * 21 + 8
labels.append(f'<rect x="{mid - tw / 2:.1f}" y="{py + 8}" width="{tw:.1f}" height="16" rx="2" fill="{PAPER}"/>'
              f'<text x="{mid}" y="{py + 20}" fill="{MUTED}" font-size="12" font-family="{MONO}" text-anchor="middle">feature map dùng chung</text>')

# ---- Hàng 2: YOLO26 (một bước) ----
r = ROWS[1]; y, ly = r + 48, line_y(r)
row_head(r, "MỘT BƯỚC · YOLO26", "YOLO", "đoán thẳng trên lưới")
box(COL[0], y, "Backbone", "P3 · P4 · P5", "CNN")
box(COL[1], y, "Neck", "FPN / PAN", "")
box(COL[2], y, "Detect head", "mọi ô lưới", "", kind="backend")
box(COL[4], y, "Kết quả", "box + lớp", "")
arrow_h(COL[0] + BW, COL[1], ly, "3 TẦNG")
arrow_h(COL[1] + BW, COL[2], ly)
arrow_h(COL[2] + BW, COL[4], ly, "8.400 DỰ ĐOÁN")
nodes.append(f'<text x="{COL[3] + BW / 2}" y="{ly + 22}" fill="{SOFT}" font-size="12" font-family="{MONO}" text-anchor="middle">không cần NMS</text>')

# ---- Hàng 3: DETR / RF-DETR ----
r = ROWS[2]; y, ly = r + 48, line_y(r)
row_head(r, "TRANSFORMER · 2020+", "DETR / RF-DETR", "query + attention")
box(COL[0], y, "Backbone", "CNN / DINOv2", "ViT")
box(COL[1], y, "Encoder", "self-attention", "ATTN")
box(COL[2], y, "Decoder", "1 query → 1 vật", "ATTN")
box(COL[4], y, "Kết quả", "box + lớp", "")
qy = y + BH + 28
box(COL[2] - 14, qy, "300 object query", "", "", kind="input", w=BW + 28, h=36)
arrow_h(COL[0] + BW, COL[1], ly)
arrow_h(COL[1] + BW, COL[2], ly)
arrow_h(COL[2] + BW, COL[4], ly, "≤300 DỰ ĐOÁN")
nodes.append(f'<text x="{COL[3] + BW / 2}" y="{ly + 22}" fill="{SOFT}" font-size="12" font-family="{MONO}" text-anchor="middle">không cần NMS</text>')
qx = COL[2] + BW / 2
arrows.append(f'<line x1="{qx}" y1="{qy}" x2="{qx}" y2="{y + BH + 2}" stroke="{MUTED}" stroke-width="1.2" marker-end="url(#arrow)"/>')
qlabel = "vector học được"
labels.append(f'<rect x="{qx + 10}" y="{y + BH + 6}" width="{7.4 * len(qlabel) + 8:.1f}" height="16" rx="2" fill="{PAPER}"/>'
              f'<text x="{qx + 14}" y="{y + BH + 18}" fill="{MUTED}" font-size="12" font-family="{MONO}">{qlabel}</text>')

# ---- separators + legend ----
seps = "".join(f'<line x1="40" y1="{r}" x2="1240" y2="{r}" stroke="rgba(45,49,66,0.12)" stroke-width="0.8"/>' for r in ROWS[1:])
LY = 660
legend = (f'<line x1="40" y1="{LY - 8}" x2="1240" y2="{LY - 8}" stroke="rgba(45,49,66,0.10)" stroke-width="0.8"/>'
          f'<text x="40" y="{LY + 12}" fill="{MUTED}" font-size="8" font-family="{MONO}" letter-spacing="0.14em">CHÚ THÍCH</text>'
          f'<rect x="140" y="{LY + 2}" width="22" height="14" rx="3" fill="{ACC_TINT}" stroke="{ACCENT}"/>'
          f'<text x="170" y="{LY + 14}" fill="{INK}" font-size="12" font-family="{MONO}">bước đề xuất vùng riêng: chỉ hai bước có (YOLO, DETR không có)</text>'
          f'<rect x="700" y="{LY + 2}" width="22" height="14" rx="3" fill="rgba(79,93,117,0.10)" stroke="{SOFT}"/>'
          f'<text x="730" y="{LY + 14}" fill="{INK}" font-size="12" font-family="{MONO}">tham số học được, không phải ảnh</text>'
          f'<line x1="1000" y1="{LY + 9}" x2="1036" y2="{LY + 9}" stroke="{MUTED}" stroke-width="1.2" stroke-dasharray="5,4"/>'
          f'<text x="1044" y="{LY + 14}" fill="{INK}" font-size="12" font-family="{MONO}">dùng lại đặc trưng</text>')

svg = f'''<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="{SLUG}-title {SLUG}-desc">
<title id="{SLUG}-title">Faster R-CNN, YOLO và DETR: ba cách tìm vật</title>
<desc id="{SLUG}-desc">So sánh luồng xử lý của Faster R-CNN (đề xuất vùng bằng RPN rồi phân loại), YOLO26 (dự đoán thẳng trên lưới, không NMS) và DETR/RF-DETR (300 object query qua transformer decoder, không NMS).</desc>
<defs>
<marker id="arrow" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto"><polygon points="0 0, 8 3, 0 6" fill="{MUTED}"/></marker>
<marker id="arrow-accent" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto"><polygon points="0 0, 8 3, 0 6" fill="{ACCENT}"/></marker>
</defs>
<rect width="100%" height="100%" fill="{PAPER}"/>
{seps}
{chr(10).join(arrows)}
{chr(10).join(labels)}
{chr(10).join(nodes)}
{legend}
</svg>'''

html = f'''<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Faster R-CNN, YOLO và DETR: ba cách tìm vật</title>
<link href="https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Geist:wght@400;500;600&family=Geist+Mono:wght@400;500;600&family=Noto+Serif:ital@0;1&display=swap" rel="stylesheet">
<style>
*,*::before,*::after{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:'Geist',system-ui,sans-serif;background:{PAPER};color:{INK};min-height:100vh;display:flex;align-items:center;justify-content:center;padding:3rem 2rem}}
.frame{{max-width:1320px;width:100%}}
.diagram-container{{width:100%;overflow-x:auto}}
.eyebrow{{font-family:'Geist Mono',ui-monospace,monospace;font-size:.66rem;font-weight:500;letter-spacing:.18em;text-transform:uppercase;color:{MUTED};margin-bottom:.5rem}}
h1{{font-family:'Instrument Serif','Noto Serif',serif;font-size:clamp(1.5rem,2.4vw + .75rem,2rem);font-weight:400;letter-spacing:-.02em;line-height:1.15;margin-bottom:1.5rem}}
svg{{width:100%;min-width:{W}px;display:block}}
@media print{{.diagram-container{{overflow-x:visible}}svg{{min-width:0}}}}
</style>
</head>
<body><div class="frame">
<p class="eyebrow">Object detection · so sánh kiến trúc</p>
<h1>Faster R-CNN, YOLO và DETR: ba cách tìm vật</h1>
<div class="diagram-container">
{svg}
</div></div></body></html>'''

open(sys.argv[1], "w", encoding="utf-8").write(html)
print("written", sys.argv[1])
