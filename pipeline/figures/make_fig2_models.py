"""Figure 2: architectures of the three benchmarked report generators (M1 CNN-RNN, M2 Swin-BERT, M3 MedGemma).

Schematic only: no patient data, no results. Every constant shown was checked against
  - pipeline/config.py, pipeline/run_cnn_rnn.py (M1), pipeline/run_swinbert.py (M2), pipeline/run_medgemma.py (M3)
  - M2 model files: IAMJB/chexpert-mimic-cxr-findings-baseline, revision 5bed2b5 (config.json: Swin-V2
    embed 96, depths 2-2-6-2, heads 3-6-12-24, window 8, output 768; BERT-generation decoder 2 layers,
    hidden 768, 16 heads, FFN 4096, vocabulary 14,662; encoder and decoder widths equal, so no projection);
    PROTOCOL.md section 3 (61.3 M parameters; beam 2, max 128 word pieces); Chambon et al. 2024 (CheXpert Plus)
  - MedGemma technical report (arXiv 2507.05201): MedSigLIP, SigLIP-400M based, 896 x 896 input
  - Gemma 3 technical report (arXiv 2503.19786): decoder-only, image condensed to 256 soft tokens

    ..\\.venv\\Scripts\\python.exe make_fig2_models.py
"""
from __future__ import annotations

import numpy as np
from matplotlib.patches import Arc, Ellipse, FancyBboxPatch, Polygon, Rectangle

from diagram_style import INK, MUTED, PAL, arrow, badge, box, elbow, new_canvas, note, panel, save
import matplotlib as mpl

mpl.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                     "mathtext.bf": "Arial:bold"})

H = 161.5                    # canvas height (mm)
W = 170.0
LABEL_W = 8.0                # left column with the stage labels
GAP = 2.6
PW = (W - LABEL_W - 1.0 - 2 * GAP) / 3       # panel width
PX = [LABEL_W + i * (PW + GAP) for i in range(3)]
PAD = 2.4                    # inner margin of a panel
CW = PW - 2 * PAD            # content width

# Stage rows, measured from the top of the canvas: (name, top, height)
ROWS = {
    "input":    (18.5, 15.0),
    "encoder":  (37.5, 13.0),
    "features": (54.5, 10.5),
    "bridge":   (69.0, 12.5),
    "decoder":  (85.5, 19.0),
    "decoding": (108.5, 8.0),
    "output":   (120.5, 10.0),
}
LABELS = {"input": "Input", "encoder": "Visual encoder", "features": "Image features",
          "bridge": "Bridge", "decoder": "Language decoder", "decoding": "Decoding", "output": "Output"}
PANEL_TOP, PANEL_BOT = 4.0, 144.5
FOOT_TOP = 134.0


def Y(t):                     # top-down coordinate -> axis y
    return H - t


def row(name):
    """(y_bottom, height, y_center) of a stage row in axis units."""
    top, h = ROWS[name]
    return Y(top + h), h, Y(top + h / 2)


# ---------------------------------------------------------------------------------------------- glyphs
def cxr_glyph(ax, x, y, s):
    """Stylised frontal chest radiograph (vector, not an image) in an s x s square at (x, y)."""
    ax.add_patch(FancyBboxPatch((x, y), s, s, boxstyle=f"round,pad=0,rounding_size={s*0.08}",
                                fc="#151515", ec="#151515", lw=0.6, zorder=4))
    cx = x + s / 2
    # soft body silhouette
    ax.add_patch(Ellipse((cx, y + s * 0.42), s * 0.92, s * 0.95, fc="#3a3a3a", ec="none", zorder=4))
    # lungs (dark, air-filled) inside the brighter thorax
    for sgn in (-1, 1):
        ax.add_patch(Ellipse((cx + sgn * s * 0.2, y + s * 0.47), s * 0.3, s * 0.58, fc="#0c0c0c",
                             ec="#6d6d6d", lw=0.35, zorder=5))
        for k in range(4):                                   # ribs
            ax.add_patch(Arc((cx + sgn * s * 0.2, y + s * (0.68 - 0.12 * k)), s * 0.34, s * 0.1,
                             theta1=0 if sgn > 0 else 0, theta2=180, ec="#9a9a9a", lw=0.35,
                             zorder=6, angle=-sgn * 12))
        ax.plot([cx, cx + sgn * s * 0.33], [y + s * 0.82, y + s * 0.86], color="#c9c9c9", lw=0.6,
                zorder=6, solid_capstyle="round")              # clavicles
    # mediastinum, spine and heart (bright)
    ax.add_patch(Rectangle((cx - s * 0.035, y + s * 0.12), s * 0.07, s * 0.75, fc="#b5b5b5", ec="none",
                           zorder=6))
    ax.add_patch(Ellipse((cx + s * 0.07, y + s * 0.3), s * 0.3, s * 0.22, angle=-20, fc="#9c9c9c",
                         ec="none", zorder=6))
    # diaphragm domes
    for sgn in (-1, 1):
        ax.add_patch(Arc((cx + sgn * s * 0.2, y + s * 0.17), s * 0.32, s * 0.14, theta1=0, theta2=180,
                         ec="#d0d0d0", lw=0.5, zorder=6))


def pyramid_glyph(ax, x, y, h, family, n=4):
    """CNN feature hierarchy: shrinking blocks, left to right (x, y = bottom-left)."""
    st, fi, _ = PAL[family]
    cx = x
    for k in range(n):
        hk = h * (1 - 0.2 * k)
        wk = 1.0 + 0.45 * k
        d = 1.2
        yk = y + (h - hk) / 2
        ax.add_patch(Polygon([(cx, yk), (cx + wk, yk), (cx + wk + d, yk + d * 0.7),
                              (cx + wk + d, yk + hk + d * 0.7 - d * 0.7), (cx + wk, yk + hk - 0.0),
                              (cx, yk + hk)], closed=True, fc=fi, ec=st, lw=0.5, zorder=5))
        ax.add_patch(Rectangle((cx, yk), wk, hk, fc=st, ec=st, lw=0.4, alpha=0.25 + 0.15 * k, zorder=6))
        cx += wk + 1.1
    return cx


def blocks_glyph(ax, x, y, h, family, n=4, wk=1.5, gap=0.9):
    """Transformer / ViT: equal-size blocks."""
    st, fi, _ = PAL[family]
    for k in range(n):
        ax.add_patch(FancyBboxPatch((x + k * (wk + gap), y), wk, h, boxstyle="round,pad=0,rounding_size=0.4",
                                    fc=st, ec=st, lw=0.4, alpha=0.35 + 0.15 * k, zorder=5))
    return x + n * (wk + gap) - gap


def grid_glyph(ax, x, y, s, n, family, depth=1.8, alphas=None):
    """n x n feature grid with a depth face (channels). (x, y) = bottom-left of the front face."""
    st, fi, _ = PAL[family]
    d = depth
    ax.add_patch(Polygon([(x, y + s), (x + d, y + s + d * 0.7), (x + s + d, y + s + d * 0.7), (x + s, y + s)],
                         fc=st, alpha=0.35, ec=st, lw=0.4, zorder=5))
    ax.add_patch(Polygon([(x + s, y), (x + s + d, y + d * 0.7), (x + s + d, y + s + d * 0.7), (x + s, y + s)],
                         fc=st, alpha=0.55, ec=st, lw=0.4, zorder=5))
    c = s / n
    for i in range(n):
        for j in range(n):
            a = 0.12 if alphas is None else alphas[i, j]
            ax.add_patch(Rectangle((x + j * c, y + i * c), c, c, fc=st, alpha=a, ec="none", zorder=5))
    for i in range(n + 1):
        ax.plot([x, x + s], [y + i * c] * 2, color=st, lw=0.3, zorder=6)
        ax.plot([x + i * c] * 2, [y, y + s], color=st, lw=0.3, zorder=6)


def tokens_glyph(ax, x, y, family, n=7, w=1.5, h=2.4, gap=0.45, dots_at=None, alpha=0.55):
    st, fi, _ = PAL[family]
    xx = x
    for k in range(n):
        if dots_at is not None and k == dots_at:
            ax.text(xx + w / 2, y + h / 2, "…", ha="center", va="center", fontsize=6, color=st, zorder=6)
        else:
            ax.add_patch(FancyBboxPatch((xx, y), w, h, boxstyle="round,pad=0,rounding_size=0.35",
                                        fc=st, alpha=alpha, ec=st, lw=0.4, zorder=5))
        xx += w + gap
    return xx - gap


def funnel_glyph(ax, x, y, w, h, family):
    st, fi, _ = PAL[family]
    ax.add_patch(Polygon([(x, y), (x + w, y + h * 0.3), (x + w, y + h * 0.7), (x, y + h)],
                         fc=st, alpha=0.35, ec=st, lw=0.5, zorder=5))


def loop_glyph(ax, cx, cy, r, family):
    """Recurrence: a circular arrow around (cx, cy)."""
    st = PAL[family][0]
    ax.add_patch(Arc((cx, cy), 2 * r, 2 * r, theta1=40, theta2=330, ec=st, lw=0.8, zorder=6))
    a = np.deg2rad(40)
    tip = (cx + r * np.cos(a), cy + r * np.sin(a))
    arrow(ax, (tip[0] - 0.5, tip[1] - 0.55), (tip[0] + 0.05, tip[1] + 0.05), color=st, lw=0.8,
          shrink=0, mutation=5)


def swin_glyph(ax, x, y, s, family):
    """Swin windows: s x s patch map split into 2 x 2 local windows (solid) and one shifted window (dashed)."""
    st, fi, _ = PAL[family]
    n = 6
    c = s / n
    ax.add_patch(Rectangle((x, y), s, s, fc=st, alpha=0.12, ec="none", zorder=5))
    for i in range(1, n):                                    # patch grid
        ax.plot([x, x + s], [y + i * c] * 2, color=st, lw=0.25, alpha=0.6, zorder=5)
        ax.plot([x + i * c] * 2, [y, y + s], color=st, lw=0.25, alpha=0.6, zorder=5)
    ax.add_patch(Rectangle((x, y), s / 2, s / 2, fc=st, alpha=0.3, ec="none", zorder=5))
    ax.add_patch(Rectangle((x + s / 2, y + s / 2), s / 2, s / 2, fc=st, alpha=0.3, ec="none", zorder=5))
    ax.add_patch(Rectangle((x, y), s, s, fc="none", ec=st, lw=0.6, zorder=6))
    ax.plot([x + s / 2] * 2, [y, y + s], color=st, lw=0.6, zorder=6)
    ax.plot([x, x + s], [y + s / 2] * 2, color=st, lw=0.6, zorder=6)
    ax.add_patch(Rectangle((x + c, y + c), s / 2, s / 2, fc="none", ec=PAL[family][2], lw=0.6,
                           ls=(0, (1.6, 0.9)), zorder=7))


def kv_glyph(ax, x, y, family, n=4, w=1.3, h=1.7, gap=0.35, rgap=0.7):
    """Image tokens reused twice: a key row (K) above a value row (V); (x, y) = bottom-left."""
    st, _, ink = PAL[family]
    for r, lab in enumerate(("V", "K")):
        yy = y + r * (h + rgap)
        ax.text(x, yy + h / 2, lab, ha="left", va="center", fontsize=5.0, fontweight="bold", color=ink,
                zorder=7)
        tokens_glyph(ax, x + 1.6, yy, family, n=n, w=w, h=h, gap=gap, alpha=0.35 + 0.2 * r)


# ---------------------------------------------------------------------------------------------- nodes
def node(ax, x, y, w, h, title, body, family, tx=None, title_size=6.4, body_size=5.4, dashed=False,
         lw=0.8):
    """Box with left-aligned text starting at tx (leaves room for a glyph on the left)."""
    box(ax, x, y, w, h, "", family=family, dashed=dashed, lw=lw)
    ink = PAL[family][2]
    tx = x + 1.6 if tx is None else tx
    lines = 1 + body.count("\n") if body else 0
    th = title_size * 0.3528 * 1.2
    bh = lines * body_size * 0.3528 * 1.28
    top = y + h / 2 + (th + bh) / 2 + 0.1
    ax.text(tx, top, title, ha="left", va="top", fontsize=title_size, fontweight="bold", color=ink,
            zorder=7)
    if body:
        ax.text(tx, top - th - 0.15, body, ha="left", va="top", fontsize=body_size, color=INK,
                linespacing=1.28, zorder=7)


def free_text(ax, tx, cy, title, body, family, title_size=6.4, body_size=5.4):
    """Unboxed label block, vertically centred on cy."""
    ink = PAL[family][2]
    lines = 1 + body.count("\n") if body else 0
    th = title_size * 0.3528 * 1.2
    bh = lines * body_size * 0.3528 * 1.28
    top = cy + (th + bh) / 2
    ax.text(tx, top, title, ha="left", va="top", fontsize=title_size, fontweight="bold", color=ink, zorder=7)
    if body:
        ax.text(tx, top - th - 0.15, body, ha="left", va="top", fontsize=body_size, color=INK,
                linespacing=1.28, zorder=7)


def pill(ax, x, y, w, h, text, family, solid=False, size=5.6):
    st, fi, ink = PAL[family]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={h/2}",
                                fc=st if solid else "white", ec=st, lw=0.7, zorder=4))
    ax.text(x + w / 2, y + h / 2 - 0.05, text, ha="center", va="center", fontsize=size,
            fontweight="bold", color="white" if solid else ink, zorder=5)


def down(ax, x, frm, to, family, label=None):
    """Vertical flow arrow from the bottom of row `frm` to the top of row `to`."""
    y0 = row(frm)[0]
    y1 = row(to)[0] + row(to)[1]
    arrow(ax, (x, y0), (x, y1), family=family, lw=0.9, shrink=0.35, mutation=6)
    if label:
        note(ax, x + 1.2, (y0 + y1) / 2, label, ha="left", size=5.0)


# ---------------------------------------------------------------------------------------------- panels
def common(ax, i, fam, title, subtitle, tags):
    x = PX[i]
    panel(ax, x, Y(PANEL_BOT), PW, PANEL_BOT - PANEL_TOP, title, family=fam, title_size=7.0)
    note(ax, x + PW - 2.4, Y(PANEL_TOP) - 4.6, subtitle, ha="right", size=5.6, color=PAL[fam][2])
    # paradigm tags
    n0, n1 = len(tags[0]) + 5, len(tags[1]) + 5
    tw = (CW - 1.6) * n0 / (n0 + n1)
    pill(ax, x + PAD, Y(15.6), tw, 4.0, tags[0], fam, solid=True, size=5.3)
    pill(ax, x + PAD + tw + 1.6, Y(15.6), CW - 1.6 - tw, 4.0, tags[1], fam, size=5.3)
    # input row: CXR glyph + label
    yb, h, yc = row("input")
    s = h - 1.0
    cxr_glyph(ax, x + PAD + 0.6, yb + 0.5, s)
    return x, x + PAD + 0.6 + s + 2.4


def output_row(ax, x, fam, title, body):
    yb, h, yc = row("output")
    box(ax, x + PAD, yb, CW, h, "", family=fam, lw=0.8)
    st = PAL[fam][0]
    # page glyph
    gx, gy = x + PAD + 2.0, yb + 1.6
    ax.add_patch(Polygon([(gx, gy), (gx + 5.2, gy), (gx + 5.2, gy + 5.0), (gx + 3.9, gy + 6.6), (gx, gy + 6.6)],
                         fc="white", ec=st, lw=0.6, zorder=5))
    for k in range(4):
        ax.plot([gx + 0.8, gx + (4.4 if k < 3 else 3.0)], [gy + 1.2 + 1.25 * k] * 2, color=st, lw=0.5,
                zorder=6)
    free_text(ax, gx + 7.4, yc, title, body, fam)


def footer(ax, x, fam, text):
    st = PAL[fam][0]
    ax.plot([x + PAD, x + PW - PAD], [Y(FOOT_TOP)] * 2, color=st, lw=0.4, ls=(0, (2, 1.2)), zorder=3)
    ax.text(x + PAD, Y(FOOT_TOP) - 1.3, text, ha="left", va="top", fontsize=5.3, color=INK,
            linespacing=1.3, zorder=6)


def panel_a(ax):
    fam = "cnn"
    x, tx = common(ax, 0, fam, "A   M1 · CNN-RNN", "Show, Attend and Tell",
                   ("Captioning CNN-RNN", "Trained here"))
    cx = x + PW / 2
    yb, h, yc = row("input")
    free_text(ax, tx, yc, "Frontal CXR", "PA preferred, else AP\ncentre crop, 224 × 224 px\ngreyscale", fam)

    yb, h, yc = row("encoder")
    node(ax, x + PAD, yb, CW, h, "DenseNet-121, frozen",
         "torchxrayvision densenet121-\nres224-chex; CheXpert only", fam, tx=x + PAD + 13.4)
    pyramid_glyph(ax, x + PAD + 1.6, yb + 2.2, h - 4.4, fam)

    yb, h, yc = row("features")
    grid_glyph(ax, x + PAD + 2.4, yb + 0.6, 7.6, 7, fam)
    free_text(ax, x + PAD + 13.4, yc, "7 × 7 × 1024 grid", "49 region vectors (ReLU)", fam)

    yb, h, yc = row("bridge")
    node(ax, x + PAD, yb, CW, h, "Soft (additive) attention",
         "α over 49 regions, given $h_{t-1}$;\nsigmoid gate β → context $z_t$", fam, tx=x + PAD + 13.4)
    rng = np.random.default_rng(3)                      # decorative attention map, not data
    yy, xx = np.mgrid[0:7, 0:7]
    alph = 0.08 + 0.7 * np.exp(-((xx - 4.2) ** 2 + (yy - 3.0) ** 2) / 4.0) + 0.04 * rng.random((7, 7))
    grid_glyph(ax, x + PAD + 2.4, yb + 2.2, h - 5.0, 7, fam, depth=0, alphas=np.clip(alph, 0, 0.85))

    yb, h, yc = row("decoder")
    node(ax, x + PAD, yb, CW, h, "LSTM decoder, 1 layer",
         "hidden 512, word embedding 256\ninput [embed($w_{t-1}$); $z_t$]\n$h_0$, $c_0$ from mean of 49 features\ndropout 0.5",
         fam, tx=x + PAD + 13.4)
    st = PAL[fam][0]
    ax.add_patch(FancyBboxPatch((x + PAD + 2.4, yc - 3.0), 7.0, 6.0, boxstyle="round,pad=0,rounding_size=0.8",
                                fc=st, alpha=0.3, ec=st, lw=0.5, zorder=5))
    ax.text(x + PAD + 5.9, yc, "LSTM", ha="center", va="center", fontsize=5.2, fontweight="bold",
            color=PAL[fam][2], zorder=7)
    loop_glyph(ax, x + PAD + 5.9, yc + 4.6, 1.4, fam)
    # h_{t-1} feeds back into the attention (right side)
    yr = x + PW - PAD
    elbow(ax, [(yr, yc + 3.0), (yr + 1.3, yc + 3.0), (yr + 1.3, row("bridge")[2]), (yr, row("bridge")[2])],
          family=fam, lw=0.7, mutation=5)
    ax.text(yr - 0.3, (row("bridge")[0] + row("decoder")[0] + row("decoder")[1]) / 2, "$h_{t-1}$ to attention",
            ha="right", va="center", fontsize=5.0, color=st, style="italic", zorder=7)

    yb, h, yc = row("decoding")
    box(ax, x + PAD, yb, CW, h, "Beam search  k = 3  ·  ≤ 100 tokens", family=fam, title_size=6.0, lw=0.8)

    output_row(ax, x, fam, "Generated FINDINGS", "word by word until end token")
    footer(ax, x, fam, "Trained on train-split studies only (5% of patients\nfor early stopping, patience 3, ≤ 30 epochs);\n"
                       "Adam 4e-4, batch 64; seeds 42, 43, 44")
    return x


def panel_b(ax):
    fam = "swinbert"
    x, tx = common(ax, 1, fam, "B   M2 · Swin-BERT", "Chambon et al., 2024",
                   ("Specialised Transformer", "Published checkpoint"))
    st, fi, ink = PAL[fam]
    yb, h, yc = row("input")
    free_text(ax, tx, yc, "Frontal CXR", "same image as M1\nresized to 224 × 224 px\ngrey → RGB, ImageNet norm.", fam)

    yb, h, yc = row("encoder")
    node(ax, x + PAD, yb, CW, h, "Swin Transformer V2",
         "shifted 8 × 8 windows, embed 96\n4 stages (2-2-6-2), patch merging", fam, tx=x + PAD + 13.4)
    swin_glyph(ax, x + PAD + 2.4, yb + (h - 7.6) / 2, 7.6, fam)

    yb, h, yc = row("features")
    grid_glyph(ax, x + PAD + 2.4, yb + 0.6, 7.6, 7, fam)
    free_text(ax, x + PAD + 13.4, yc, "7 × 7 × 768 tokens", "49 image tokens (last stage)", fam)

    yb, h, yc = row("bridge")
    node(ax, x + PAD, yb, CW, h, "Cross-attention memory",
         "49 tokens as keys and values;\nboth 768-d, no projection", fam, tx=x + PAD + 13.4)
    kv_glyph(ax, x + PAD + 2.0, yc - 2.05, fam)

    # decoder: summary node + one-layer detail
    yb, h, yc = row("decoder")
    dw = CW - 21.0
    node(ax, x + PAD, yb, dw, h, "BERT decoder",
         "BERT-generation\n2 layers, hidden 768\n16 heads, FFN 4096\nWordPiece vocabulary\n14,662 tokens", fam,
         tx=x + PAD + 1.6)
    rx = x + PAD + dw + 3.6
    rw = CW - dw - 3.6
    ax.add_patch(FancyBboxPatch((rx, yb), rw, h, boxstyle="round,pad=0,rounding_size=1.4",
                                fc="white", ec=st, lw=0.8, zorder=3))
    ax.text(rx + rw / 2, yb + h - 1.5, "Each layer", ha="center", va="top", fontsize=5.8,
            fontweight="bold", color=ink, zorder=7)
    subs = ("causal self-attn", "cross-attn", "feed-forward")
    sh, sg = 3.0, 1.15
    sy0 = yb + h - 5.3 - sh                                  # top sub-block
    sub_y = []
    for k, lab in enumerate(subs):
        yy = sy0 - k * (sh + sg)
        ax.add_patch(FancyBboxPatch((rx + 1.3, yy), rw - 2.6, sh, boxstyle="round,pad=0,rounding_size=0.5",
                                    fc=fi, ec=st, lw=0.5 if k != 1 else 0.8, zorder=5))
        ax.text(rx + rw / 2, yy + sh / 2 - 0.05, lab, ha="center", va="center", fontsize=4.9,
                color=ink, fontweight="bold" if k == 1 else "normal", zorder=7)
        sub_y.append(yy)
    for k in range(2):
        arrow(ax, (rx + rw / 2, sub_y[k]), (rx + rw / 2, sub_y[k + 1] + sh), family=fam, lw=0.6, shrink=0,
              mutation=4)
    # main node - detail link (dotted: a zoom, not data flow); the detail repeats twice
    ax.plot([x + PAD + dw, rx], [yc, yc], color=st, lw=0.7, ls=(0, (1.2, 0.9)), zorder=4)
    ax.text(x + PAD + dw + 1.8, yc + 1.5, "×2", ha="center", va="center", fontsize=5.0, color=st,
            fontweight="bold", zorder=7)
    # image keys/values enter every cross-attention block (right-hand route, as in panel A)
    yr = x + PW - PAD
    ycr = sub_y[1] + sh / 2
    elbow(ax, [(yr, row("bridge")[2]), (yr + 1.3, row("bridge")[2]), (yr + 1.3, ycr), (rx + rw - 1.3, ycr)],
          family=fam, lw=0.7, mutation=5)
    ax.text(yr - 0.3, (row("bridge")[0] + row("decoder")[0] + row("decoder")[1]) / 2, "K, V to cross-attention",
            ha="right", va="center", fontsize=5.0, color=st, style="italic", zorder=7)

    yb, h, yc = row("decoding")
    box(ax, x + PAD, yb, CW, h, "Beam search  k = 2  ·  ≤ 128 word pieces", family=fam, title_size=6.0, lw=0.8)

    output_row(ax, x, fam, "Generated FINDINGS", "word pieces until [SEP],\nmerged into words")
    footer(ax, x, fam, "Developers' checkpoint (MIMIC-CXR + CheXpert Plus\nfindings); not retrained here; 61.3 M parameters;\n"
                       "CPU inference (Hugging Face transformers)")
    return x


def panel_c(ax):
    fam = "vlm"
    x, tx = common(ax, 2, fam, "C   M3 · MedGemma-4B-it", "Google, 2025",
                   ("General-purpose VLM", "Off the shelf"))
    yb, h, yc = row("input")
    free_text(ax, tx, yc, "Frontal CXR", "same image as M1\nresized to 896 × 896 px\nby the encoder", fam)

    yb, h, yc = row("encoder")
    node(ax, x + PAD, yb, CW, h, "MedSigLIP image encoder",
         "SigLIP-400M vision Transformer,\ntuned on medical images", fam, tx=x + PAD + 13.4)
    blocks_glyph(ax, x + PAD + 1.6, yb + 2.2, h - 4.4, fam, n=4, wk=1.5, gap=0.8)

    yb, h, yc = row("features")
    grid_glyph(ax, x + PAD + 2.4, yb + 0.6, 7.6, 10, fam, depth=1.8)
    free_text(ax, x + PAD + 13.4, yc, "Patch embeddings", "vision Transformer output", fam)

    yb, h, yc = row("bridge")
    node(ax, x + PAD, yb, CW, h, "Multimodal projector",
         "mmproj (F16): pools to 256\nimage soft tokens", fam, tx=x + PAD + 13.4)
    funnel_glyph(ax, x + PAD + 2.0, yb + 2.0, 4.2, h - 4.0, fam)
    tokens_glyph(ax, x + PAD + 6.8, yb + h / 2 - 1.1, fam, n=3, w=1.2, h=2.2, gap=0.3)

    yb, h, yc = row("decoder")
    dw = CW - 21.0
    node(ax, x + PAD, yb, dw, h, "Gemma 3 4B LLM",
         "decoder-only\nTransformer\ninput: 256 image\ntokens + prompt", fam, tx=x + PAD + 1.6)
    rx = x + PAD + dw + 3.6
    rw = CW - dw - 3.6
    st = PAL[fam][0]
    ax.add_patch(FancyBboxPatch((rx, yb), rw, h, boxstyle="round,pad=0,rounding_size=1.4",
                                fc="white", ec=st, lw=0.8, ls=(0, (3, 1.6)), zorder=3))
    ax.text(rx + rw / 2, yb + h - 1.5, "Fixed prompt", ha="center", va="top", fontsize=5.8,
            fontweight="bold", color=PAL[fam][2], linespacing=1.15, zorder=7)
    ax.text(rx + 1.2, yb + h - 5.3, "system:\nexpert radiologist\nuser: image +\nFINDINGS-only\ninstruction",
            ha="left", va="top", fontsize=5.0, color=INK, linespacing=1.2, zorder=7)
    arrow(ax, (rx, yc), (x + PAD + dw, yc), family=fam, lw=0.8, shrink=0.2, mutation=5)

    yb, h, yc = row("decoding")
    box(ax, x + PAD, yb, CW, h, "Greedy  T = 0  ·  ≤ 300 tokens", family=fam, title_size=6.0, lw=0.8)

    output_row(ax, x, fam, "Generated FINDINGS", "strip “FINDINGS:”; cut at\n“IMPRESSION”", )
    footer(ax, x, fam, "4-bit Q4_K_M GGUF + mmproj F16 on CPU via\nllama.cpp b11887; no fine-tuning, no examples\n"
                       "in the prompt")
    return x


def stage_labels(ax):
    for name, lab in LABELS.items():
        yb, h, yc = row(name)
        ax.plot([LABEL_W - 1.2] * 2, [yb + 0.4, yb + h - 0.4], color="#B9C1C7", lw=0.8, zorder=2,
                solid_capstyle="round")
        ax.text(LABEL_W - 3.4, yc, lab, rotation=90, ha="center", va="center", fontsize=5.4,
                color=MUTED, fontweight="bold", zorder=6)


def flow_arrows(ax):
    for i, fam in enumerate(("cnn", "swinbert", "vlm")):
        cx = PX[i] + PAD + 6.0
        for a, b in (("input", "encoder"), ("encoder", "features"), ("features", "bridge"),
                     ("bridge", "decoder"), ("decoder", "decoding"), ("decoding", "output")):
            down(ax, cx, a, b, fam)


def baselines(ax):
    fam = "base"
    st, fi, ink = PAL[fam]
    top, bot = 147.5, 160.0
    x0, x1 = LABEL_W, W - 1.0
    ax.add_patch(FancyBboxPatch((x0, Y(bot)), x1 - x0, bot - top, boxstyle="round,pad=0,rounding_size=1.8",
                                fc=fi, ec=st, lw=0.8, ls=(0, (3, 1.6)), zorder=1))
    ax.text(x0 + 2.4, Y(top) - 3.2, "Text-only reference\nbaselines", ha="left", va="center",
            fontsize=6.2, fontweight="bold", color=ink, linespacing=1.15, zorder=6)
    ax.text(x0 + 2.4, Y(top) - 7.6, "no image used", ha="left", va="center", fontsize=5.4,
            style="italic", color=MUTED, zorder=6)
    bw = (x1 - x0 - 30.0 - 3 * 2.4) / 2
    bx = x0 + 30.0
    items = [("B1  Normal template", "most frequent findings text among train studies\nlabelled No Finding, issued for every test study"),
             ("B2  Random retrieval", "a random train-split findings text per test study\n(seed 42)")]
    for k, (t, b) in enumerate(items):
        node(ax, bx + k * (bw + 2.4), Y(bot) + 1.6, bw, bot - top - 3.2, t, b, fam, title_size=6.0,
             body_size=5.3, lw=0.7)


def main():
    fig, ax = new_canvas(H, W)
    panel_a(ax)
    panel_b(ax)
    panel_c(ax)
    stage_labels(ax)
    flow_arrows(ax)
    baselines(ax)
    for p in save(fig, "fig2_model_architectures"):
        print(p)


if __name__ == "__main__":
    main()
