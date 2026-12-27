# -*- coding: UTF-8 -*-
"""Build a natively editable single-slide 16:9 PPTX mirroring the Chinese
Nano Banana 1:1 academic schematic (`fig1_architecture.html`).

Pure flat-white paper style: zero shadows, zero gradients, zero SaaS pills.
Every box, dashed frame, icon, text run, formula, and orthogonal connector is
a native editable PowerPoint shape.
"""

from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls, qn
from pptx.util import Inches, Pt


OUT_PATH = Path(__file__).resolve().parent / 'reports' / 'final_figures' / 'fig1_architecture.pptx'
FONT = 'Microsoft YaHei'
MATH_FONT = 'Cambria Math'

# Coordinate helper: 1600x900 SVG px -> 13.333x7.5 in (120 px = 1 in)
PX = 1.0 / 120.0


def px(v):
    return Inches(v * PX)


def rgb(hex_str):
    h = hex_str.lstrip('#')
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def set_dash(line, style='dash'):
    ln = line._get_or_add_ln()
    for old in ln.findall(qn('a:prstDash')):
        ln.remove(old)
    ln.append(parse_xml(f'<a:prstDash {nsdecls("a")} val="{style}"/>'))


def set_arrow(line, end=True, w='med', length='med'):
    ln = line._get_or_add_ln()
    if end:
        ln.append(parse_xml(f'<a:tailEnd {nsdecls("a")} type="triangle" w="{w}" len="{length}"/>'))


def no_shadow(shp):
    shp.shadow.inherit = False
    spPr = shp._element.spPr
    for old in spPr.findall(qn('a:effectLst')):
        spPr.remove(old)
    spPr.append(parse_xml(f'<a:effectLst {nsdecls("a")}/>'))


def add_round_rect(slide, x, y, w, h, fill=None, border=None, border_pt=1.5, adj=0.06, dash=None):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, px(x), px(y), px(w), px(h))
    if fill:
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(fill)
    else:
        shp.fill.background()
    if border:
        shp.line.color.rgb = rgb(border)
        shp.line.width = Pt(border_pt)
        if dash:
            set_dash(shp.line, dash)
    else:
        shp.line.fill.background()
    if shp.adjustments:
        shp.adjustments[0] = adj
    no_shadow(shp)
    return shp


def add_rect(slide, x, y, w, h, fill=None, border=None, border_pt=1.0):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, px(x), px(y), px(w), px(h))
    if fill:
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(fill)
    else:
        shp.fill.background()
    if border and border_pt > 0:
        shp.line.color.rgb = rgb(border)
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    no_shadow(shp)
    return shp


def add_oval(slide, x, y, w, h, fill=None, border=None, border_pt=1.4):
    shp = slide.shapes.add_shape(MSO_SHAPE.OVAL, px(x), px(y), px(w), px(h))
    if fill:
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(fill)
    else:
        shp.fill.background()
    if border:
        shp.line.color.rgb = rgb(border)
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    no_shadow(shp)
    return shp


def add_text(slide, x, y, w, h, text, size=12, color='#1E293B', bold=False,
             align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, font=FONT, line_spacing=1.18,
             word_wrap=True):
    tb = slide.shapes.add_textbox(px(x), px(y), px(w), px(h))
    tf = tb.text_frame
    tf.word_wrap = word_wrap
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.01)
    tf.margin_right = Inches(0.01)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    for i, line in enumerate(text.split('\n')):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.add_run()
        r.text = line
        r.font.name = font
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = rgb(color)
    return tb


def add_rich_text(slide, x, y, w, h, runs, align=PP_ALIGN.CENTER,
                  valign=MSO_ANCHOR.MIDDLE, word_wrap=False, line_spacing=1.15):
    """Add single-paragraph textbox with explicit sub/superscript runs.

    Each run tuple is (text, size, color, bold, font, baseline), where baseline
    is None (normal), '-25000' (subscript), or '30000' (superscript).
    """
    tb = slide.shapes.add_textbox(px(x), px(y), px(w), px(h))
    tf = tb.text_frame
    tf.word_wrap = word_wrap
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.005)
    tf.margin_right = Inches(0.005)
    tf.margin_top = Inches(0.005)
    tf.margin_bottom = Inches(0.005)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    for item in runs:
        txt, size, color, bold, font, baseline = item
        r = p.add_run()
        r.text = txt
        r.font.name = font
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = rgb(color)
        if baseline is not None:
            r._r.get_or_add_rPr().set('baseline', str(baseline))
    return tb


def add_seg(slide, x1, y1, x2, y2, color='#334155', width_pt=1.8, dash=None, arrow=False):
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, px(x1), px(y1), px(x2), px(y2))
    conn.line.color.rgb = rgb(color)
    conn.line.width = Pt(width_pt)
    if dash:
        set_dash(conn.line, dash)
    if arrow:
        set_arrow(conn.line)
    no_shadow(conn)
    return conn


def add_ortho(slide, pts, color='#334155', width_pt=1.8, dash=None, arrow_end=True):
    for i in range(len(pts) - 1):
        is_last = (i == len(pts) - 2)
        add_seg(slide, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1],
                color=color, width_pt=width_pt, dash=dash, arrow=(arrow_end and is_last))


def add_poly(slide, points, fill='#DCE5EE', border='#334155', border_pt=1.4):
    fb = slide.shapes.build_freeform(px(points[0][0]), px(points[0][1]))
    fb.add_line_segments([(px(x), px(y)) for x, y in points[1:]], close=True)
    shp = fb.convert_to_shape()
    if fill:
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(fill)
    else:
        shp.fill.background()
    if border:
        shp.line.color.rgb = rgb(border)
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    no_shadow(shp)
    return shp


def build():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank

    # Pure flat white background
    add_rect(slide, 0, 0, 1600, 900, '#FFFFFF')

    # Main Title
    add_text(slide, 260, 38, 1080, 68, 'SimRec 与 SimRecADG v2 框架总览',
             size=28, color='#0F172A', bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    # ==================== CONTAINER ZONES ====================
    add_round_rect(slide, 62, 166, 404, 612, fill=None, border='#475569', border_pt=1.6, adj=0.04, dash='dash')
    add_text(slide, 62, 184, 404, 40, '离线双塔结构',
             size=18.0, color='#111827', bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    add_round_rect(slide, 546, 166, 508, 624, fill='#F1F5F8', border=None, adj=0.03)
    add_text(slide, 546, 198, 508, 52, '多目标蒸馏与对比损失',
             size=18.0, color='#111827', bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    add_round_rect(slide, 1176, 166, 362, 624, fill=None, border='#B8512A', border_pt=1.6, adj=0.04, dash='dash')
    add_text(slide, 1176, 182, 362, 72, 'SimRecADG v2\n（仅训练阶段）',
             size=17.0, color='#111827', bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.18)

    # ==================== LEFT PANEL CARDS ====================
    add_round_rect(slide, 84, 246, 360, 214, fill='#E9F0F6', border='#5B7C99', border_pt=1.6, adj=0.06)
    add_text(slide, 96, 260, 300, 34, '冻结图教师',
             size=15.0, color='#1E293B', bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    # Padlock icon
    add_round_rect(slide, 402, 261, 14, 15, fill=None, border='#475569', border_pt=1.5, adj=0.5)
    add_round_rect(slide, 398, 271, 22, 16, fill='#CBD5E1', border='#475569', border_pt=1.4, adj=0.2)

    # Bipartite graph
    for y1, y2 in [(326, 326), (326, 368), (326, 410), (368, 326), (368, 368), (410, 368), (410, 410)]:
        add_seg(slide, 136, y1, 206, y2, '#334155', 1.2)
    for cy in (326, 368, 410):
        add_oval(slide, 125.5, cy - 10.5, 21, 21, '#DCE6F0', '#334155', 1.4)
        add_round_rect(slide, 196, cy - 10, 20, 20, '#DCE6F0', '#334155', 1.4, adj=0.1)

    add_seg(slide, 234, 368, 290, 368, '#334155', 1.5, arrow=True)

    # 4 isometric slabs
    for dx, col in [(0, '#E8EEF4'), (15, '#DCE5EE'), (30, '#CFDCE8'), (45, '#C4D4E3')]:
        add_poly(slide, [(304 + dx, 332), (332 + dx, 314), (332 + dx, 390), (304 + dx, 408)],
                 fill=col, border='#334155', border_pt=1.3)
    add_text(slide, 255, 418, 178, 28, 'L 层图传播 + 求和',
             size=11.0, color='#1E293B', align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    # Student card
    add_round_rect(slide, 84, 492, 360, 228, fill='#F3F5F8', border='#64748B', border_pt=1.6, adj=0.06)
    add_text(slide, 96, 507, 336, 34, '无图学生（MLP）',
             size=15.0, color='#1E293B', bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    for sub_lbl, top, hl_row in [('u', 554, 1), ('i', 634, 2)]:
        add_rich_text(slide, 82, top + 16, 44, 30, [
            ('E', 12.0, '#1E293B', True, MATH_FONT, None),
            (sub_lbl, 9.0, '#1E293B', True, MATH_FONT, '-25000'),
        ], align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, word_wrap=False)
        add_rect(slide, 128, top, 34, 62, '#E9EEF4', '#334155', 1.2)
        add_rect(slide, 128, top + hl_row * 15.5, 34, 15.5, '#CBD5E1', '#334155', 0.8)
        for vx in (139.3, 150.7):
            add_seg(slide, vx, top, vx, top + 62, '#526273', 0.8)
        for hy in (15.5, 31.0, 46.5):
            add_seg(slide, 128, top + hy, 162, top + hy, '#526273', 0.8)

    add_ortho(slide, [(162, 585), (186, 585), (186, 665), (162, 665)], '#334155', 1.4, arrow_end=False)
    add_seg(slide, 186, 625, 212, 625, '#334155', 1.4, arrow=True)
    add_ortho(slide, [(186, 585), (186, 558), (340, 558), (340, 611)], '#334155', 1.4, arrow_end=True)

    add_poly(slide, [(214, 578), (296, 599), (296, 651), (214, 672)],
             fill='#DCE4EC', border='#334155', border_pt=1.5)
    add_text(slide, 214, 598, 80, 54, '残差\nMLP',
             size=11.0, color='#1E293B', bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.1)

    add_seg(slide, 296, 625, 326, 625, '#334155', 1.4, arrow=True)
    add_oval(slide, 326, 611, 28, 28, '#FFFFFF', '#334155', 1.4)
    add_text(slide, 326, 611, 28, 28, '+', size=14.0, color='#1E293B', bold=True,
             align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    add_seg(slide, 354, 625, 384, 625, '#334155', 1.4, arrow=True)
    add_oval(slide, 384.5, 612.5, 25, 25, '#DCE4EC', '#334155', 1.4)
    add_rich_text(slide, 344, 644, 104, 28, [
        ('⟨s', 11.0, '#1E293B', True, MATH_FONT, None),
        ('u', 8.5, '#1E293B', True, MATH_FONT, '-25000'),
        (', s', 11.0, '#1E293B', True, MATH_FONT, None),
        ('i', 8.5, '#1E293B', True, MATH_FONT, '-25000'),
        ('⟩', 11.0, '#1E293B', True, MATH_FONT, None),
    ], align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, word_wrap=False)

    # Online Inference box
    add_round_rect(slide, 132, 741, 264, 68, fill='#F8FAFC', border='#334155', border_pt=1.6, adj=0.14)
    add_text(slide, 136, 747, 256, 56, '在线推理：\n仅保留学生模型（无图）',
             size=12.0, color='#111827', bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.22)

    # ==================== CENTER PANEL LOSS CARDS ====================
    cards = [
        (574, 292, 328, 88, '#FCECD7', '#C47E34', 'L1：排序蒸馏\n（Soft CE）'),
        (574, 420, 328, 88, '#E5F4F1', '#268B7A', 'L2：表示蒸馏\n（InfoNCE）'),
        (574, 676, 460, 88, '#ECEAF9', '#6358B5', 'L3：全候选均匀性正则\n（UI + UU + II）'),
    ]
    for x, y, w, h, fill, border, text in cards:
        add_round_rect(slide, x, y, w, h, fill=fill, border=border, border_pt=1.6, adj=0.14)
        add_text(slide, x + 8, y + 6, w - 16, h - 12, text,
                 size=14.5, color='#1E293B', bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.22)

    add_round_rect(slide, 574, 548, 328, 88, fill='#F6F8FA', border='#5A6B7D', border_pt=1.6, adj=0.14)
    add_rich_text(slide, 582, 554, 312, 76, [
        ('L', 14.5, '#1E293B', True, FONT, None),
        ('main', 10.5, '#1E293B', True, FONT, '-25000'),
        ('：正样本对齐', 14.5, '#1E293B', True, FONT, None),
    ], align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, word_wrap=False)

    add_round_rect(slide, 926, 424, 110, 82, fill='#F6F8FA', border='#5A6B7D', border_pt=1.5, adj=0.12)
    add_text(slide, 928, 430, 106, 70, '逐节点\n梯度\n自适应',
             size=12.0, color='#1E293B', bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.16)

    add_ortho(slide, [(902, 362), (981, 362), (981, 424)], '#7B8C9E', 1.4, dash='dash', arrow_end=True)
    add_seg(slide, 902, 464, 926, 464, '#7B8C9E', 1.4, dash='dash', arrow=True)
    add_ortho(slide, [(902, 592), (958, 592), (958, 506)], '#7B8C9E', 1.4, dash='dash', arrow_end=True)

    add_seg(slide, 1002, 506, 1002, 676, '#475569', 1.5, arrow=True)
    add_rect(slide, 912, 614, 134, 30, fill='#F1F5F8', border=None)
    add_rich_text(slide, 912, 614, 134, 30, [
        ('w', 11.5, '#1E293B', True, MATH_FONT, None),
        ('v', 8.5, '#1E293B', True, MATH_FONT, '-25000'),
        (' = 1 ± ε', 11.5, '#1E293B', True, MATH_FONT, None),
    ], align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, word_wrap=False)

    # ==================== RIGHT PANEL: SimRecADG v2 ====================
    add_round_rect(slide, 1196, 274, 322, 188, fill='#E6F4F1', border='#228B7A', border_pt=1.6, adj=0.07)
    add_text(slide, 1204, 290, 306, 48, '1. 均匀用户边界采样',
             size=14.5, color='#1E293B', bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    add_oval(slide, 1226, 368, 24, 24, '#E2E8F0', '#475569', 1.4)
    add_round_rect(slide, 1219, 394, 38, 22, '#E2E8F0', '#475569', 1.4, adj=0.45)
    add_seg(slide, 1264, 391, 1294, 391, '#334155', 1.4, arrow=True)

    add_round_rect(slide, 1298, 358, 60, 60, '#FFFFFF', '#475569', 1.4, adj=0.14)
    add_text(slide, 1298, 358, 60, 60, '(16)', size=14.0, color='#1E293B', bold=True,
             align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, word_wrap=False)
    add_text(slide, 1280, 424, 96, 24, '候选池', size=10.5, color='#334155',
             align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, word_wrap=False)

    add_seg(slide, 1364, 391, 1396, 391, '#334155', 1.4, arrow=True)

    add_round_rect(slide, 1400, 358, 60, 60, '#FFFFFF', '#475569', 1.4, adj=0.14)
    add_round_rect(slide, 1410, 368, 16, 16, '#99D5C9', '#1E293B', 1.1, adj=0.15)
    add_round_rect(slide, 1434, 368, 16, 16, '#99D5C9', '#1E293B', 1.1, adj=0.15)
    add_round_rect(slide, 1410, 392, 16, 16, '#FFFFFF', '#334155', 1.1, adj=0.15)
    add_round_rect(slide, 1434, 392, 16, 16, '#FFFFFF', '#334155', 1.1, adj=0.15)
    add_text(slide, 1374, 424, 112, 24, '教师 Top-2', size=10.0, color='#334155',
             align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, word_wrap=False)

    # Module 2
    add_round_rect(slide, 1196, 492, 322, 278, fill='#FDECE4', border='#B8512A', border_pt=1.6, adj=0.05)
    add_text(slide, 1198, 506, 318, 36, '2. 超越教师触发的 L1 衰减',
             size=13.0, color='#1E293B', bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
             word_wrap=False)

    add_seg(slide, 1278, 664, 1278, 576, '#334155', 1.4, arrow=True)
    add_seg(slide, 1278, 664, 1460, 664, '#334155', 1.4, arrow=True)
    add_text(slide, 1238, 588, 34, 24, '1.0', size=10.5, color='#1E293B', bold=True,
             font=MATH_FONT, align=PP_ALIGN.RIGHT, valign=MSO_ANCHOR.MIDDLE, word_wrap=False)
    add_seg(slide, 1346, 596, 1346, 664, '#64748B', 1.2, dash='dash')
    add_rich_text(slide, 1296, 668, 104, 24, [
        ('V', 10.5, '#1E293B', True, MATH_FONT, None),
        ('S', 7.8, '#1E293B', True, MATH_FONT, '-25000'),
        (' > V', 10.5, '#1E293B', True, MATH_FONT, None),
        ('T', 7.8, '#1E293B', True, MATH_FONT, '-25000'),
    ], align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, word_wrap=False)
    add_seg(slide, 1278, 602, 1346, 602, '#B8512A', 2.4)
    decay_pts = [(1346, 602), (1362, 622), (1382, 638), (1404, 648), (1426, 654), (1446, 658)]
    for i in range(len(decay_pts) - 1):
        add_seg(slide, decay_pts[i][0], decay_pts[i][1], decay_pts[i + 1][0], decay_pts[i + 1][1], '#B8512A', 2.4)

    add_rich_text(slide, 1198, 714, 318, 38, [
        ('γ(e) = max(α', 9.5, '#1E293B', True, MATH_FONT, None),
        ('min', 7.2, '#1E293B', True, MATH_FONT, '-25000'),
        (', exp(−β·[(V', 9.5, '#1E293B', True, MATH_FONT, None),
        ('S', 7.2, '#1E293B', True, MATH_FONT, '-25000'),
        ('−V', 9.5, '#1E293B', True, MATH_FONT, None),
        ('T', 7.2, '#1E293B', True, MATH_FONT, '-25000'),
        (')/V', 9.5, '#1E293B', True, MATH_FONT, None),
        ('T', 7.2, '#1E293B', True, MATH_FONT, '-25000'),
        (']', 9.5, '#1E293B', True, MATH_FONT, None),
        ('+', 7.2, '#1E293B', True, MATH_FONT, '-25000'),
        ('))', 9.5, '#1E293B', True, MATH_FONT, None),
    ], align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, word_wrap=False)

    # ==================== INTER-COLUMN ORTHOGONAL CONNECTORS ====================
    add_seg(slide, 444, 354, 492, 354, '#748BA3', 2.0)
    add_ortho(slide, [(492, 354), (492, 320), (574, 320)], '#748BA3', 2.0, arrow_end=True)
    add_ortho(slide, [(492, 354), (492, 450), (574, 450)], '#748BA3', 2.0, arrow_end=True)

    add_seg(slide, 444, 592, 574, 592, '#1F6362', 2.0, arrow=True)
    add_ortho(slide, [(520, 592), (520, 352), (574, 352)], '#1F6362', 2.0, arrow_end=True)
    add_ortho(slide, [(520, 480), (574, 480)], '#1F6362', 2.0, arrow_end=True)
    add_ortho(slide, [(520, 592), (520, 720), (574, 720)], '#1F6362', 2.0, arrow_end=True)

    add_seg(slide, 1196, 318, 902, 318, '#228B7A', 2.1, arrow=True)
    add_text(slide, 1060, 268, 108, 44, '30%\n边界样本对',
             size=10.5, color='#1E293B', bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.BOTTOM, line_spacing=1.10)

    add_ortho(slide, [(1196, 628), (1092, 628), (1092, 346), (902, 346)], '#B8512A', 2.1, arrow_end=True)
    add_text(slide, 1072, 636, 96, 44, '缩放\nL1 × γ(e)',
             size=10.0, color='#1E293B', bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.TOP, line_spacing=1.14)

    # ==================== BOTTOM LEGEND ====================
    add_seg(slide, 338, 856, 392, 856, '#748BA3', 2.0, arrow=True)
    add_text(slide, 404, 842, 130, 28, '教师输出流', size=12.0, color='#1E293B', valign=MSO_ANCHOR.MIDDLE)

    add_seg(slide, 564, 856, 618, 856, '#1F6362', 2.0, arrow=True)
    add_text(slide, 630, 842, 130, 28, '学生输出流', size=12.0, color='#1E293B', valign=MSO_ANCHOR.MIDDLE)

    add_seg(slide, 790, 856, 844, 856, '#7B8C9E', 1.9, dash='dash', arrow=True)
    add_text(slide, 856, 842, 130, 28, '梯度反馈流', size=12.0, color='#1E293B', valign=MSO_ANCHOR.MIDDLE)

    add_seg(slide, 1016, 856, 1074, 856, '#B8512A', 2.1, arrow=True)
    add_text(slide, 1086, 842, 170, 28, 'ADG v2 调制流', size=12.0, color='#1E293B', valign=MSO_ANCHOR.MIDDLE)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PATH))

    check = Presentation(str(OUT_PATH))
    assert len(check.slides) == 1
    print(f'[SAVED PPTX] {OUT_PATH.name} ({OUT_PATH.stat().st_size // 1024} KB, slides=1, editable_shapes={len(check.slides[0].shapes)})')


if __name__ == '__main__':
    build()
