"""Figure 3: evaluation framework (NLP metrics, clinical efficacy, hallucination, statistics).

Purely schematic: every symbol in the label vectors, the rank lines and the scatter cloud is illustrative
and carries no result. Definitions follow PROTOCOL.md sections 4-5 and pipeline/metrics.py.

    ..\\.venv\\Scripts\\python.exe make_fig3_evaluation.py
"""
from __future__ import annotations

import sys

import numpy as np
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

from diagram_style import INK, MUTED, PAL, arrow, badge, box, elbow, new_canvas, note, panel, save

H = 152.0
FS_NOTE = 5.2       # smallest text in the figure (>= 5 pt)


# ---------------------------------------------------------------------------- local helpers
def doc_icon(ax, x, y, w=6.6, h=8.6, family="data"):
    """Sheet of paper with a folded corner and grey text lines."""
    stroke, fill, _ = PAL[family]
    f = 1.9
    ax.add_patch(Polygon([(x, y), (x + w, y), (x + w, y + h - f), (x + w - f, y + h), (x, y + h)],
                         closed=True, fc="white", ec=stroke, lw=0.7, zorder=5))
    ax.add_patch(Polygon([(x + w - f, y + h), (x + w - f, y + h - f), (x + w, y + h - f)],
                         closed=True, fc=fill, ec=stroke, lw=0.6, zorder=6))
    for i, frac in enumerate((0.55, 0.78, 0.7, 0.45)):
        yy = y + h - 3.0 - i * 1.45
        ax.plot([x + 1.1, x + 1.1 + (w - 2.2) * frac], [yy, yy], color=stroke, lw=0.55, alpha=0.7,
                solid_capstyle="round", zorder=6)


def cell(ax, x, y, w, h, fc, ec="#9AA3A8", lw=0.4, hatch=None, text=None, color=INK, size=FS_NOTE,
         bold=False, z=4):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, hatch=hatch, zorder=z))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color,
                fontweight="bold" if bold else "normal", linespacing=1.0, zorder=z + 1)


def card(ax, x, y, w, h, family="stats"):
    stroke, _, _ = PAL[family]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", lw=0.7,
                                ec=stroke, fc="white", zorder=3))


# ---------------------------------------------------------------------------- figure
def draw():
    fig, ax = new_canvas(H)
    s_nlp, f_nlp, i_nlp = PAL["nlp"]
    s_ce, f_ce, i_ce = PAL["ce"]
    s_h, f_h, i_h = PAL["halluc"]
    s_st, f_st, i_st = PAL["stats"]

    # ---- inputs -----------------------------------------------------------------------------------
    ytop, hin = 134.0, 13.0
    for x0, w0, fam, title, body in (
            (6, 72, "data", "Generated findings",
             "M1 CNN-RNN · M2 Swin-BERT · M3 MedGemma-4B\nB1 / B2 text-only baselines"),
            (92, 72, "data", "Reference findings",
             "radiologist-written FINDINGS section\nofficial MIMIC-CXR test split")):
        box(ax, x0, ytop, w0, hin, "", family=fam)
        doc_icon(ax, x0 + 2.6, ytop + 2.2, family=fam)
        ax.text(x0 + 12, ytop + hin - 2.2, title, ha="left", va="top", fontsize=6.8, fontweight="bold",
                color=PAL[fam][2], zorder=6)
        ax.text(x0 + 12, ytop + hin - 5.6, body, ha="left", va="top", fontsize=5.6, color=INK,
                linespacing=1.3, zorder=6)
    note(ax, 85, ytop + hin / 2, "paired\nby study", size=FS_NOTE, linespacing=1.15)

    # bus that sends every (generated, reference) pair to the three scorers
    ybus = 129.5
    ax.plot([42, 42], [ytop, ybus], color=PAL["data"][0], lw=1.0, zorder=5)
    ax.plot([128, 128], [ytop, ybus], color=PAL["data"][0], lw=1.0, zorder=5)
    ax.plot([26, 138], [ybus, ybus], color=PAL["data"][0], lw=1.0, zorder=5, solid_capstyle="butt")
    ypt = 58 + 64 + 2.4                                  # top of the panel title bars
    for xc in (26, 79, 138):
        arrow(ax, (xc, ybus), (xc, ypt), color=PAL["data"][0], shrink=0)

    # ---- A: NLP metrics -----------------------------------------------------------------------------
    panel(ax, 4, 58, 44, 64, "A  NLP metrics", family="nlp")
    box(ax, 7, 106, 38, 11.5, "Text cleaning", "R2Gen clean_report_mimic_cxr\n+ lower-casing", family="nlp")
    arrow(ax, (26, 106), (26, 102.2), family="nlp", shrink=0)
    box(ax, 7, 79, 38, 23, "pycocoevalcap", "BLEU-1 … BLEU-4\nMETEOR\nROUGE-L\nCIDEr", family="nlp",
        align="left")
    note(ax, 8.6, 81.2, "corpus-level", ha="left", va="bottom")
    # n-gram matching glyph: generated vs reference tokens, shared n-grams in green
    gx, gw, gap = 27.2, 2.6, 0.55
    gen_m = (1, 1, 0, 1, 1)
    ref_m = (1, 1, 1, 1, 1)
    yg, yr = 93.0, 86.0
    for k in range(5):
        xk = gx + k * (gw + gap)
        cell(ax, xk, yg, gw, 2.4, s_nlp if gen_m[k] and k != 2 else "#D5D9DC", ec="none")
        cell(ax, xk, yr, gw, 2.4, s_nlp if k != 2 else "#D5D9DC", ec="none")
        if k != 2:
            ax.plot([xk + gw / 2] * 2, [yr + 2.5, yg - 0.1], color=s_nlp, lw=0.5, ls=(0, (1.2, 0.9)),
                    zorder=4)
    note(ax, gx + 2.5 * (gw + gap) - gap / 2, yg + 4.0, "generated", size=FS_NOTE)
    note(ax, gx + 2.5 * (gw + gap) - gap / 2, yr - 1.7, "reference", size=FS_NOTE)
    box(ax, 7, 64, 38, 12, "RadGraph F1 (partial)", "secondary factuality metric\nentity + relation match",
        family="nlp", dashed=True)
    # cleaned text also feeds RadGraph: skip connector along the right edge
    elbow(ax, [(45, 111.75), (46.4, 111.75), (46.4, 70), (45.1, 70)], family="nlp", lw=0.8, mutation=6)
    note(ax, 26, 61.0, "n-gram overlap: rewards wording", color=i_nlp)

    # ---- B: clinical efficacy -----------------------------------------------------------------------
    panel(ax, 51, 58, 56, 64, "B  Clinical efficacy (CE)", family="ce")
    box(ax, 54, 106, 50, 11.5, "CheXbert labeller",
        "BERT · 13 four-state heads + No Finding head\napplied to each generated and reference text",
        family="ce")
    arrow(ax, (79, 106), (79, 102.2), family="ce", shrink=0)
    note(ax, 79, 100.2, "14-observation label vectors (schematic)", color=i_ce)
    # states: P positive, N negative, U uncertain, B blank
    gen = "PNBPUBNPBBNBBB"
    ref = "PNBBPBNPUBBNBB"
    sym = {"P": "+", "N": "−", "U": "?", "B": ""}
    style = {"P": dict(fc=s_ce, color="white", bold=True), "N": dict(fc=f_ce, color=i_ce),
             "U": dict(fc="white", hatch="//////", color=i_ce, bold=True), "B": dict(fc="white", color=MUTED)}
    cx0, cw, cgap = 63.0, 2.6, 0.38
    rows = (("generated", gen, 93.2), ("reference", ref, 88.6))
    for lab, vec, yy in rows:
        ax.text(cx0 - 0.9, yy + 1.6, lab, ha="right", va="center", fontsize=FS_NOTE, color=INK, zorder=5)
        for k, st in enumerate(vec):
            sd = style[st]
            cell(ax, cx0 + k * (cw + cgap), yy, cw, 3.2, sd["fc"], ec=s_ce, lw=0.35, hatch=sd.get("hatch"),
                 text=sym[st], color=sd["color"], bold=sd.get("bold", False), size=5.6)
    # positive-vs-rest comparison row
    ax.text(cx0 - 0.9, 85.6, "pos. vs rest", ha="right", va="center", fontsize=FS_NOTE, color=INK, zorder=5)
    for k, (a, b) in enumerate(zip(gen, ref)):
        ga, rb = a == "P", b == "P"
        t = "TP" if ga and rb else "FP" if ga else "FN" if rb else "·"
        col = {"TP": s_nlp, "FP": s_h, "FN": s_ce}.get(t, MUTED)
        ax.text(cx0 + k * (cw + cgap) + cw / 2, 85.6, t, ha="center", va="center", fontsize=5.0, color=col,
                fontweight="bold", zorder=5)
    # legend
    lx, ly = 55.0, 80.6
    for st, lab in (("P", "positive"), ("N", "negative"), ("U", "uncertain"), ("B", "blank")):
        sd = style[st]
        cell(ax, lx, ly - 1.2, 2.4, 2.4, sd["fc"], ec=s_ce, lw=0.35, hatch=sd.get("hatch"), text=sym[st],
             color=sd["color"], bold=sd.get("bold", False), size=5.2)
        ax.text(lx + 3.1, ly, lab, ha="left", va="center", fontsize=FS_NOTE, color=INK, zorder=5)
        lx += 3.1 + len(lab) * 0.93 + 2.2
    box(ax, 54, 61, 50, 16.5, "Micro P / R / F1 (primary CE)",
        "pooled over 14 observations, positive vs rest\nalso macro-F1-14 and micro-F1-5*\n"
        "sensitivity analysis: uncertain → positive", family="ce")
    note(ax, 79, 63.2, "*atelectasis, cardiomegaly, consolidation, edema, effusion", size=FS_NOTE)

    # ---- C: hallucination & omission ----------------------------------------------------------------
    panel(ax, 110, 58, 56, 64, "C  Hallucination & omission", family="halluc")
    mx0, mcw, mrh = 127.0, 9.0, 6.4
    note(ax, mx0 + 2 * mcw, 116.0, "reference state", color=i_h, style="normal", fontweight="bold")
    for j, lab in enumerate(("positive", "uncertain", "negative", "blank")):
        ax.text(mx0 + (j + 0.5) * mcw, 112.6, lab, ha="center", va="center", fontsize=FS_NOTE, color=INK,
                zorder=5)
    ax.text(116.0, 103.0, "generated", ha="center", va="center", rotation=90, fontsize=FS_NOTE,
            fontweight="bold", color=i_h, zorder=5)
    grid = (
        ("positive", 103.2, (("TP", "#CDE8C5", s_nlp, None, INK),
                              ("not\ncounted", "#EFEFEF", MUTED, "//////", INK),
                              ("halluc.", s_h, "white", None, "white"),
                              ("halluc.", s_h, "white", None, "white"))),
        ("not\npositive", 96.8, (("omission", "#F7DFA6", s_ce, None, i_ce),
                                  ("other", "#F7F7F7", MUTED, None, MUTED),
                                  ("TN", "#F7F7F7", MUTED, None, MUTED),
                                  ("TN", "#F7F7F7", MUTED, None, MUTED))),
    )
    for lab, yy, cells in grid:
        ax.text(mx0 - 1.0, yy + mrh / 2, lab, ha="right", va="center", fontsize=FS_NOTE, color=INK,
                linespacing=1.05, zorder=5)
        for j, (t, fc, ec, hatch, tc) in enumerate(cells):
            ax.add_patch(Rectangle((mx0 + j * mcw, yy), mcw, mrh, fc=fc, ec="white", lw=0.8, zorder=4))
            if hatch:
                ax.add_patch(Rectangle((mx0 + j * mcw, yy), mcw, mrh, fc="none", ec="#C9CDD0", lw=0,
                                       hatch=hatch, zorder=4))
            ax.text(mx0 + (j + 0.5) * mcw, yy + mrh / 2, t, ha="center", va="center", fontsize=FS_NOTE,
                    color=tc, fontweight="bold" if t in ("TP", "halluc.", "omission") else "normal",
                    linespacing=1.0, zorder=6)
    ax.add_patch(Rectangle((mx0, 96.8), 4 * mcw, 2 * mrh, fc="none", ec=s_h, lw=0.7, zorder=7))
    note(ax, 138, 93.4, "13 observations (No Finding excluded)",
         size=FS_NOTE)
    box(ax, 113, 79.8, 50, 11.4, "Study-level hallucination rate",
        "% of studies with ≥ 1 hallucinated finding", family="halluc", solid=True)
    ax.text(138, 81.4, "PRIMARY SAFETY ENDPOINT", ha="center", va="bottom", fontsize=5.4,
            color="white", fontweight="bold", zorder=6)
    box(ax, 113, 61, 50, 17, "Secondary safety measures",
        "hallucinated findings per 100 studies\nfinding-level FDR = FP / (TP + FP)\n"
        "false-alarm rate in reference-normal studies\nstudy-level omission rate", family="halluc")

    # ---- connectors to D and the validity box -------------------------------------------------------
    ytd = 4 + 46 + 2.4
    for xc, fam, yend in ((26, "nlp", ytd), (79, "ce", 50), (120, "halluc", 50)):
        arrow(ax, (xc, 58), (xc, yend), family=fam, shrink=0)
    arrow(ax, (150, 58), (150, ytd), family="ce", shrink=0, dashed=True)

    # ---- D: statistics & discrepancy ----------------------------------------------------------------
    panel(ax, 4, 4, 126, 46, "D  Statistics & discrepancy analysis", family="stats")
    box(ax, 7, 29.5, 38, 13.5, "Patient-clustered bootstrap",
        "95% CI · 1,000 resamples · seed 42\ncorpus BLEU recomputed per\nresample; others per-study means",
        family="stats")
    box(ax, 7, 7, 38, 20, "Paired comparisons (M1–M3)",
        "3 pairs × 2 endpoints:\nCE micro-F1, hallucination rate\npaired bootstrap Δ + 95% CI\n"
        "exact McNemar (hallucination)\nHolm-adjusted p values", family="stats")
    ax.text(48, 44.4, "Discrepancy analysis", ha="left", va="center", fontsize=6.8, fontweight="bold",
            color=i_st, zorder=5)
    note(ax, 127, 44.4, "glyphs are schematic; no data shown", ha="right")
    cw3, cg3, cy0, ch3 = 25.0, 2.0, 7.0, 34.0
    xs3 = [48 + i * (cw3 + cg3) for i in range(3)]
    titles = ("Model ranking", "Correlation", "Fluent but unsafe")
    caps = ("Kendall τ between NLP\nand CE rankings\n(M1–M3, B1, B2)",
            "Spearman ρ per model,\nbootstrap 95% CI",
            "top ROUGE-L tertile (pooled)\nwith ≥ 1 hallucinated finding")
    for k, (x3, t, c) in enumerate(zip(xs3, titles, caps)):
        card(ax, x3, cy0, cw3, ch3)
        badge(ax, x3 + 2.6, cy0 + ch3 - 2.9, str(k + 1), family="stats", r=1.5, size=5.4)
        ax.text(x3 + cw3 / 2 + 1.6, cy0 + ch3 - 2.0, t, ha="center", va="top", fontsize=5.8, fontweight="bold",
                color=i_st, zorder=5)
        ax.text(x3 + cw3 / 2, cy0 + 1.4, c, ha="center", va="bottom", fontsize=FS_NOTE, color=INK,
                linespacing=1.2, zorder=5)

    # (1) rank-crossing glyph
    x3 = xs3[0]
    lxL, lxR, yt, step = x3 + 7.0, x3 + cw3 - 7.0, cy0 + 25.0, 3.0
    ax.text(lxL, yt + 2.6, "NLP", ha="center", va="center", fontsize=FS_NOTE, color=s_nlp, fontweight="bold",
            zorder=5)
    ax.text(lxR, yt + 2.6, "CE", ha="center", va="center", fontsize=FS_NOTE, color=s_ce, fontweight="bold",
            zorder=5)
    perm = (3, 4, 0, 1, 2)                           # schematic re-ordering
    for i, p in enumerate(perm):
        ax.plot([lxL, lxR], [yt - i * step, yt - p * step], color="#8A96A0", lw=0.6, zorder=4)
    for i in range(5):
        for xx, col in ((lxL, s_nlp), (lxR, s_ce)):
            ax.add_patch(Rectangle((xx - 0.9, yt - i * step - 0.9), 1.8, 1.8, fc=col, ec="white", lw=0.4,
                                   zorder=5))
    note(ax, lxL - 2.6, yt - 2 * step, "rank", size=FS_NOTE, rotation=90)

    # (2) scatter glyph
    x3 = xs3[1]
    axx, axy, aw, ah = x3 + 5.5, cy0 + 10.6, cw3 - 8.5, 15.6
    ax.plot([axx, axx, axx + aw], [axy + ah, axy, axy], color=INK, lw=0.6, zorder=4,
            solid_joinstyle="miter")
    rng = np.random.default_rng(3)
    u = rng.uniform(0.06, 0.92, 26)
    v = np.clip(0.25 + 0.35 * u + rng.normal(0, 0.18, 26), 0.08, 0.88)
    ax.scatter(axx + u * aw, axy + v * ah, s=1.6, color=s_st, alpha=0.75, lw=0, zorder=5)
    ax.text(axx + aw / 2, axy - 1.5, "BLEU-4 / ROUGE-L", ha="center", va="center", fontsize=FS_NOTE,
            color=s_nlp, zorder=5)
    ax.text(axx - 1.6, axy + ah / 2, "CE F1", ha="center", va="center", rotation=90, fontsize=FS_NOTE,
            color=s_ce, zorder=5)

    # (3) tertile x hallucination quadrant glyph
    x3 = xs3[2]
    gx0, gy0, gcw, grh = x3 + 8.6, cy0 + 12.0, 5.2, 5.4
    for r, rlab in enumerate(("none", "≥ 1")):
        ax.text(gx0 - 0.8, gy0 + (r + 0.5) * grh, rlab, ha="right", va="center", fontsize=FS_NOTE, color=INK,
                zorder=5)
        for c in range(3):
            hot = (r == 1 and c == 2)
            cell(ax, gx0 + c * gcw, gy0 + r * grh, gcw, grh, s_h if hot else ("#E9EDF0" if r else "#F5F7F8"),
                 ec="white", lw=0.8, text="!" if hot else None, color="white", size=6.5, bold=True)
    for c in range(3):
        ax.text(gx0 + (c + 0.5) * gcw, gy0 - 1.5, f"T{c + 1}", ha="center", va="center", fontsize=FS_NOTE,
                color=s_nlp, fontweight="bold" if c == 2 else "normal", zorder=5)
    ax.text(gx0 + 1.5 * gcw, gy0 + 2 * grh + 1.4, "ROUGE-L tertile →", ha="center", va="center",
            fontsize=FS_NOTE, color=s_nlp, zorder=5)
    ax.text(x3 + 1.9, gy0 + grh, "halluc.", ha="center", va="center", rotation=90, fontsize=FS_NOTE,
            color=s_h, zorder=5)

    # ---- labeller validity ---------------------------------------------------------------------------
    panel(ax, 133, 4, 33, 46, "Labeller validity", family="ce", title_size=6.8)
    note(ax, 149.5, 44.0, "radiologist-labelled\ntest subset", style="normal", color=i_ce, size=5.4,
         fontweight="bold", linespacing=1.15)
    box(ax, 135.5, 26.0, 28, 13.5, "(i) Agreement",
        "CheXbert on reference\nvs radiologist labels:\nper-obs. F1, Cohen's κ", family="ce",
        title_size=6.2, body_size=5.4)
    box(ax, 135.5, 11.0, 28, 13.0, "(ii) Re-scoring",
        "CE and hallucination\nmetrics recomputed with\nradiologist labels", family="ce",
        title_size=6.2, body_size=5.4)
    note(ax, 149.5, 7.6, "labels made from full report,\nnot findings only", size=FS_NOTE, linespacing=1.15)
    return fig, ax


def check_layout(fig, ax) -> int:
    """Report text-text overlaps, text leaving the canvas, and fonts below 5 pt."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    texts = [t for t in ax.texts if t.get_text().strip()]
    boxes = [t.get_window_extent(r) for t in texts]
    W, Hh = fig.bbox.width, fig.bbox.height
    bad = 0
    for i, (t, b) in enumerate(zip(texts, boxes)):
        if t.get_fontsize() < 5:
            print("SMALL", repr(t.get_text()), t.get_fontsize()); bad += 1
        if b.x0 < 0 or b.y0 < 0 or b.x1 > W or b.y1 > Hh:
            print("CLIPPED", repr(t.get_text())); bad += 1
        for j in range(i + 1, len(texts)):
            if b.overlaps(boxes[j]):
                ov = min(b.x1, boxes[j].x1) - max(b.x0, boxes[j].x0), min(b.y1, boxes[j].y1) - max(b.y0, boxes[j].y0)
                if ov[0] > 0.5 and ov[1] > 0.5:
                    print("OVERLAP", repr(t.get_text()[:30]), "<->", repr(texts[j].get_text()[:30])); bad += 1
    print(f"layout check: {bad} issue(s), {len(texts)} text items")
    return bad


if __name__ == "__main__":
    fig, ax = draw()
    check_layout(fig, ax)
    for p in save(fig, "fig3_evaluation_framework"):
        print(p)
    sys.exit(0)
