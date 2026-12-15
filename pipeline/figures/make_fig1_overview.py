"""Figure 1: whole-study overview (cohort -> report generation -> evaluation).

Panel a draws every count at render time from pipeline_share/testset_summary.json (project rule: every
manuscript number traces to pipeline_share/). Panels b and c show design constants from PROTOCOL.md v1.2
only; no result values appear.

Self-contained on purpose (palette, helpers and save are local), so edits to diagram_style.py cannot
change this figure. Units are millimetres; the y axis runs downwards (y = distance from the top edge).

    pipeline\\.venv\\Scripts\\python.exe pipeline\\figures\\make_fig1_overview.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "pipeline_share" / "testset_summary.json"
OUT_DIR = ROOT / "manuscript" / "figures"
NAME = "fig1_study_overview"

W, H = 170.0, 215.5
MM = 1 / 25.4
PT = 25.4 / 72                    # mm per point

mpl.rcParams.update({
    "font.family": "Arial",
    "font.size": 6.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.facecolor": "white",
    "axes.linewidth": 0,
})

# Colour-blind-safe families, consistent with diagram_style.PAL (stroke, pastel fill)
CNN = ("#C2620A", "#FDEBD9")
SWIN = ("#7A3E9D", "#F0E6F6")
MG = ("#C0306E", "#FBE4EC")
BASE = ("#6B6B6B", "#EFEFEF")
INK = "#1A1A1A"
MUTED = "#55606A"
ARROW_GREY = "#9AA0A6"
STEP = "#3F51B5"                  # numbered step badges
LOCAL = "#1B6F7A"                 # local-only (DUA) box
SLATE = "#37474F"                 # dark badges
PILL = {"TRAINED HERE": "#2E7D32", "FROZEN": "#263238", "PUBLISHED WEIGHTS": "#22406E",
        "OFF THE SHELF": "#5D4037"}

TEXTS: list = []
CHECKS: list[tuple] = []          # (text, x0, x1, y0, y1): text must stay inside this box


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def mix(c, t):
    """Blend colour c toward white by fraction t."""
    r, g, b = to_rgb(c)
    return (r + (1 - r) * t, g + (1 - g) * t, b + (1 - b) * t)


def darken(c, t):
    r, g, b = to_rgb(c)
    return (r * (1 - t), g * (1 - t), b * (1 - t))


def tw(s, size, bold=False):
    """Text width in mm (widest line)."""
    fp = FontProperties(family="Arial", weight="bold" if bold else "normal")
    return max(TextPath((0, 0), ln or " ", size=size, prop=fp).get_extents().width for ln in s.split("\n")) * PT


def T(ax, x, y, s, size=6.0, bold=False, color=INK, ha="left", va="center", box=None, style="normal",
      ls=1.15, z=8, **kw):
    t = ax.text(x, y, s, fontsize=size, fontweight="bold" if bold else "normal", color=color, ha=ha, va=va,
                style=style, linespacing=ls, zorder=z, **kw)
    TEXTS.append(t)
    CHECKS.append((t,) + tuple(box if box is not None else (1.0, W - 1.0, 0.5, H - 0.5)))
    return t


def run(ax, x, y, parts, box=None, gap=1.2):
    """Consecutive text runs on one line: parts = [(text, size, bold, color, style)]."""
    for s, size, bold, color, style in parts:
        T(ax, x, y, s, size=size, bold=bold, color=color, style=style, box=box)
        x += tw(s, size, bold) + gap
    return x


def rbox(ax, x, y, w, h, fc="white", ec="none", lw=0.8, r=1.5, ls="-", z=2, alpha=1.0):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                       ls=ls, zorder=z, alpha=alpha)
    ax.add_patch(p)
    return p


def grad_box(ax, x, y, w, h, c0, c1, r=1.5, z=3):
    p = rbox(ax, x, y, w, h, fc="none", ec="none", r=r, z=z + 0.1)
    a = np.linspace(0, 1, 256)[:, None]
    cols = (np.array(to_rgb(c0)) * (1 - a) + np.array(to_rgb(c1)) * a)[None, :, :]
    im = ax.imshow(cols, extent=(x, x + w, y + h, y), aspect="auto", zorder=z, interpolation="bilinear")
    im.set_clip_path(p)


def arr(ax, p, q, color=ARROW_GREY, lw=0.9, ms=6, z=5, style="-|>", dashed=False):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, lw=lw, color=color, shrinkA=0,
                                 shrinkB=0, zorder=z, joinstyle="miter", capstyle="butt",
                                 ls=(0, (2.5, 1.5)) if dashed else "-"))


def pill(ax, cx, cy, label, h=2.9, size=6.0):
    w = tw(label, size, True) + 2.6
    rbox(ax, cx - w / 2, cy - h / 2, w, h, fc=PILL[label], r=h / 2, z=6)
    T(ax, cx, cy, label, size=size, bold=True, color="white", ha="center",
      box=(cx - w / 2, cx + w / 2, cy - h / 2 - 0.3, cy + h / 2 + 0.3))


def step(ax, x, y, n, r=2.0):
    ax.add_patch(Circle((x, y), r, fc=STEP, ec="white", lw=0.6, zorder=6))
    T(ax, x, y + 0.05, str(n), size=7.0, bold=True, color="white", ha="center", box=(x - r, x + r, y - r, y + r))


def panel_title(ax, y, letter, parts):
    T(ax, 2.0, y, letter, size=11, bold=True)
    run(ax, 8.0, y, parts)


# ---------------------------------------------------------------------------
# icons: drawn in local coordinates u, v in [-1, 1] (v up), half-size s in mm
# ---------------------------------------------------------------------------
def U(cx, cy, s):
    return lambda u, v: (cx + u * s, cy - v * s)


def arc(f, cu, cv, r, a0, a1, n=40):
    return [f(cu + r * np.cos(t), cv + r * np.sin(t)) for t in np.radians(np.linspace(a0, a1, n))]


def poly(ax, pts, z=7, **kw):
    ax.add_patch(Polygon(pts, closed=True, zorder=z, **kw))


def line(ax, pts, color, lw, z=7.2, **kw):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=lw, zorder=z, solid_capstyle="round", solid_joinstyle="round", **kw)


def i_person(ax, f, s, u0, k, col, ec="none", v0=0.0, z=7):
    ax.add_patch(Circle(f(u0, 0.40 * k + v0), 0.25 * k * s, fc=col, ec=ec, lw=0.5, zorder=z))
    pts = [f(u0 - 0.46 * k, -0.62 + v0)] + arc(f, u0, -0.10 * k + v0, 0.46 * k, 180, 0) + [f(u0 + 0.46 * k, -0.62 + v0)]
    poly(ax, pts, fc=col, ec=ec, lw=0.5, z=z)


def i_people(ax, cx, cy, s, c):
    f = U(cx, cy, s)
    i_person(ax, f, s, -0.55, 0.78, mix(c, 0.35), v0=0.10)
    i_person(ax, f, s, 0.55, 0.78, mix(c, 0.35), v0=0.10)
    i_person(ax, f, s, 0.0, 1.0, c, ec="white", z=7.1)


def i_xray(ax, cx, cy, s, ec=None):
    f = U(cx, cy, s)
    x0, y0 = f(-0.8, 0.95)
    rbox(ax, x0, y0, 1.6 * s, 1.9 * s, fc="#2E3338", ec=ec or "#2E3338", lw=0.7 if ec else 0, r=0.25 * s, z=7)
    for u in (-0.36, 0.36):
        ax.add_patch(Ellipse(f(u, 0.02), 0.55 * s, 1.30 * s, fc="#C9D2DA", ec="none", zorder=7.1))
    ax.add_patch(Rectangle(f(-0.05, 0.85), 0.10 * s, 1.6 * s, fc="#F2F4F6", ec="none", zorder=7.2))
    ax.add_patch(Ellipse(f(0.14, -0.38), 0.50 * s, 0.36 * s, fc="#9AA6B1", ec="none", zorder=7.3))


def i_doc(ax, cx, cy, s, ec, fc="white", lw=0.7, lines_c=None, z=7):
    f = U(cx, cy, s)
    k = 0.38
    poly(ax, [f(-0.68, -0.92), f(0.68, -0.92), f(0.68, 0.92 - k), f(0.68 - k, 0.92), f(-0.68, 0.92)],
         fc=fc, ec=ec, lw=lw, z=z)
    poly(ax, [f(0.68 - k, 0.92), f(0.68 - k, 0.92 - k), f(0.68, 0.92 - k)], fc=mix(ec, 0.6), ec=ec, lw=lw * 0.8,
         z=z + 0.1)
    for i, v in enumerate((0.38, 0.10, -0.18, -0.46)):
        line(ax, [f(-0.42, v), f(0.42 if i else 0.10, v)], lines_c or ec, 0.55, z=z + 0.2)


def i_minus(ax, cx, cy, r, c):
    ax.add_patch(Circle((cx, cy), r, fc=c, ec="white", lw=0.6, zorder=7.6))
    line(ax, [(cx - 0.5 * r, cy), (cx + 0.5 * r, cy)], "white", 0.9, z=7.7)


def i_clip_check(ax, cx, cy, s, c):
    f = U(cx, cy, s)
    x0, y0 = f(-0.65, 0.82)
    rbox(ax, x0, y0, 1.3 * s, 1.74 * s, fc="white", ec=c, lw=0.9, r=0.15 * s, z=7)
    x1, y1 = f(-0.30, 1.0)
    rbox(ax, x1, y1, 0.6 * s, 0.32 * s, fc=c, ec=c, lw=0.5, r=0.08 * s, z=7.2)
    line(ax, [f(-0.38, -0.05), f(-0.08, -0.38), f(0.42, 0.30)], c, 1.3, z=7.3)


def i_chip(ax, cx, cy, s, c, inner="white"):
    f = U(cx, cy, s)
    for t in (-0.32, 0.0, 0.32):
        line(ax, [f(t, 0.58), f(t, 0.88)], c, 0.7)
        line(ax, [f(t, -0.58), f(t, -0.88)], c, 0.7)
        line(ax, [f(0.58, t), f(0.88, t)], c, 0.7)
        line(ax, [f(-0.58, t), f(-0.88, t)], c, 0.7)
    x0, y0 = f(-0.6, 0.6)
    rbox(ax, x0, y0, 1.2 * s, 1.2 * s, fc=c, ec=c, lw=0.4, r=0.15 * s, z=7.1)
    x1, y1 = f(-0.28, 0.28)
    rbox(ax, x1, y1, 0.56 * s, 0.56 * s, fc=inner, ec="none", r=0.06 * s, z=7.2)


def i_cloud_no(ax, cx, cy, s, c, slash="#C0392B"):
    f = U(cx, cy, s)
    for (u, v, r) in ((-0.42, -0.10, 0.34), (0.02, 0.14, 0.46), (0.46, -0.12, 0.32)):
        ax.add_patch(Circle(f(u, v), r * s, fc=c, ec="none", zorder=7))
    x0, y0 = f(-0.42, -0.02)
    ax.add_patch(Rectangle((x0, y0), 0.88 * s, 0.42 * s, fc=c, ec="none", zorder=7))
    line(ax, [f(-0.85, -0.80), f(0.85, 0.80)], "white", 2.4, z=7.4)
    line(ax, [f(-0.85, -0.80), f(0.85, 0.80)], slash, 1.2, z=7.5)


def i_bars(ax, cx, cy, s, c, base=None):
    f = U(cx, cy, s)
    for u, hgt in ((-0.55, 0.65), (-0.05, 1.05), (0.45, 1.5)):
        x0, y0 = f(u - 0.18, -0.75 + hgt)
        ax.add_patch(Rectangle((x0, y0), 0.36 * s, hgt * s, fc=c, ec="none", zorder=7))
    line(ax, [f(-0.9, -0.78), f(0.9, -0.78)], base or c, 0.8)


def i_lungs(ax, cx, cy, s, c, bg="white"):
    f = U(cx, cy, s)
    lobe = [(-0.14, 0.32), (-0.34, 0.58), (-0.62, 0.50), (-0.80, 0.12), (-0.88, -0.45), (-0.70, -0.82),
            (-0.36, -0.80), (-0.16, -0.52)]
    poly(ax, [f(u, v) for u, v in lobe], fc=c, ec="none")
    poly(ax, [f(-u, v) for u, v in lobe], fc=c, ec="none")
    line(ax, [f(0, 0.95), f(0, 0.18)], c, 1.4)
    line(ax, [f(0, 0.22), f(-0.30, -0.05)], bg, 0.7, z=7.3)
    line(ax, [f(0, 0.22), f(0.30, -0.05)], bg, 0.7, z=7.3)


def i_warning(ax, cx, cy, s, c, mark="#C0392B"):
    f = U(cx, cy, s)
    poly(ax, [f(0, 0.92), f(-0.98, -0.78), f(0.98, -0.78)], fc=c, ec=c, lw=0.8, joinstyle="round")
    line(ax, [f(0, 0.42), f(0, -0.20)], mark, 1.3, z=7.3)
    ax.add_patch(Circle(f(0, -0.48), 0.10 * s, fc=mark, ec="none", zorder=7.3))


def i_two_docs(ax, cx, cy, s, c, bg):
    i_doc(ax, cx - 0.28 * s, cy - 0.18 * s, 0.82 * s, ec=c, fc=mix(c, 0.35), lw=0.6, lines_c=bg, z=7)
    i_doc(ax, cx + 0.28 * s, cy + 0.18 * s, 0.82 * s, ec=c, fc=c, lw=0.6, lines_c=bg, z=7.4)


def i_person_check(ax, cx, cy, s, c, bg):
    f = U(cx, cy, s)
    i_person(ax, f, s, -0.22, 1.0, c, v0=0.05)
    ax.add_patch(Circle(f(0.50, -0.42), 0.40 * s, fc=c, ec=bg, lw=0.7, zorder=7.5))
    line(ax, [f(0.32, -0.42), f(0.46, -0.58), f(0.70, -0.26)], bg, 0.9, z=7.6)


def i_forest(ax, cx, cy, s, c):
    f = U(cx, cy, s)
    line(ax, [f(0.05, 0.90), f(0.05, -0.90)], c, 0.6, ls=(0, (1.5, 1.0)))
    for v, m, lo, hi in ((0.55, -0.25, -0.75, 0.30), (0.0, 0.30, -0.15, 0.80), (-0.55, -0.10, -0.55, 0.45)):
        line(ax, [f(lo, v), f(hi, v)], c, 0.8)
        x0, y0 = f(m - 0.13, v + 0.13)
        ax.add_patch(Rectangle((x0, y0), 0.26 * s, 0.26 * s, fc=c, ec="none", zorder=7.3))


def i_sliders(ax, cx, cy, s, c, bg):
    f = U(cx, cy, s)
    for v, k in ((0.55, -0.35), (0.0, 0.40), (-0.55, -0.05)):
        line(ax, [f(-0.85, v), f(0.85, v)], c, 0.8)
        ax.add_patch(Circle(f(k, v), 0.20 * s, fc=c, ec=bg, lw=0.6, zorder=7.4))


# ---------------------------------------------------------------------------
# checks and save
# ---------------------------------------------------------------------------
def check(fig, ax) -> int:
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    ext = {id(t): t.get_window_extent(r) for t in TEXTS}
    bad = 0
    for t, x0, x1, y0, y1 in CHECKS:
        bb = ext[id(t)]
        (a, b), (c, d) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        ya, yb = min(b, d), max(b, d)
        if a < x0 - 0.05 or c > x1 + 0.05 or ya < y0 - 0.05 or yb > y1 + 0.05:
            bad += 1
            print(f"OVERFLOW {t.get_text()!r}: text x {a:.1f}-{c:.1f} y {ya:.1f}-{yb:.1f}; "
                  f"box x {x0:.1f}-{x1:.1f} y {y0:.1f}-{y1:.1f}")
    coll = 0
    for i in range(len(TEXTS)):
        A = ext[id(TEXTS[i])]
        for j in range(i + 1, len(TEXTS)):
            B = ext[id(TEXTS[j])]
            if A.x0 < B.x1 - 1 and B.x0 < A.x1 - 1 and A.y0 < B.y1 - 1 and B.y0 < A.y1 - 1:
                coll += 1
                print(f"COLLISION {TEXTS[i].get_text()!r} x {TEXTS[j].get_text()!r}")
    print(f"overflow check: {len(CHECKS)} text items, {bad} overflow, {coll} collisions")
    return bad + coll


def save(fig) -> list[Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext, kw in (("pdf", {}), ("svg", {}), ("png", {"dpi": 600}),
                    ("tiff", {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}})):
        p = OUT_DIR / f"{NAME}.{ext}"
        fig.savefig(p, **kw)
        paths.append(p)
    plt.close(fig)
    return paths


# ---------------------------------------------------------------------------
# panels
# ---------------------------------------------------------------------------
def fmt(n) -> str:
    return f"{int(n):,}"


def panel_a(ax, d):
    tf = d["test_flow"]
    panel_title(ax, 4.6, "a", [
        ("Cohort: official MIMIC-CXR test split", 8.0, True, INK, "normal"),
        ("(reports from MIMIC-CXR 2.1.0, images from MIMIC-CXR-JPG 2.1.0)", 6.8, False, MUTED, "normal")])

    y0, h, w, gap = 9.5, 27.0, 27.5, 6.0
    cols = ["#2F6DB5", "#23867D", "#B07A10", "#3C8D3F"]
    no_rep = tf["excluded_no_report_file"]
    cards = [
        (fmt(tf["test_studies"]), f"test-split studies\n{fmt(tf['test_patients'])} patients\n"
                                  f"{fmt(d['images_by_split']['test'])} JPG images"),
        ("−" + fmt(tf["excluded_no_frontal"]), "no frontal image\n(PA or AP view)"),
        ("−" + fmt(tf["excluded_no_findings"]), f"no FINDINGS section\n(no report file: {fmt(no_rep)})"),
        (fmt(tf["evaluated_studies"]), f"evaluated studies\n{fmt(tf['evaluated_patients'])} patients"),
    ]
    for i, ((count, label), c) in enumerate(zip(cards, cols)):
        x = 2.0 + i * (w + gap)
        rbox(ax, x, y0, w, h, fc=mix(c, 0.93), ec=mix(c, 0.35), lw=1.1, r=2.0)
        cx, iy = x + w / 2, y0 + 6.6
        if i == 0:
            i_people(ax, cx, iy, 3.6, c)
        elif i == 1:
            i_xray(ax, cx, iy, 3.3, ec=c)
            i_minus(ax, cx + 2.9, iy + 2.6, 1.35, c)
        elif i == 2:
            i_doc(ax, cx, iy, 3.4, ec=c, lw=0.9)
            i_minus(ax, cx + 2.6, iy + 2.6, 1.35, c)
        else:
            i_clip_check(ax, cx, iy, 3.4, c)
        bx = (x + 0.6, x + w - 0.6, y0 + 0.5, y0 + h - 0.5)
        T(ax, cx, y0 + 15.0, count, size=11, bold=True, color=INK, ha="center", box=bx)
        T(ax, cx, y0 + 18.4, label, size=6.2, color=INK, ha="center", va="top", box=bx)
        if i < 3:
            arr(ax, (x + w + 0.9, y0 + h / 2), (x + w + gap - 0.9, y0 + h / 2), lw=1.4, ms=7)

    # dashed group: evaluated-set composition
    gx = 2.0 + 4 * w + 3 * gap
    arr(ax, (gx + 0.9, y0 + h / 2), (gx + gap - 1.4, y0 + h / 2), lw=1.4, ms=7)
    gx += gap - 0.5
    gw = W - 2.0 - gx
    rbox(ax, gx, y0, gw, h, fc="none", ec="#9E9E9E", lw=0.9, r=2.0, ls=(0, (3, 1.6)))
    subs = [(fmt(tf["evaluated_view"]["AP"]), "AP frontal view", "#1F5F8B"),
            (fmt(tf["evaluated_view"]["PA"]), "PA frontal view", "#2A7F7A"),
            (fmt(tf["radiologist_labelled_in_eval_set"]), "radiologist-\nlabelled subset", "#A66F00")]
    sh, sg = 7.4, 1.0
    sy = y0 + (h - 3 * sh - 2 * sg) / 2
    for count, label, c in subs:
        sx, sw = gx + 1.3, gw - 2.6
        rbox(ax, sx, sy, sw, sh, fc=mix(c, 0.94), ec=c, lw=1.0, r=1.4, z=3)
        bx = (sx + 0.4, sx + sw - 0.4, sy + 0.3, sy + sh - 0.3)
        T(ax, sx + 1.3, sy + sh / 2, count, size=8.5, bold=True, color=c, box=bx)
        T(ax, sx + sw - 1.2, sy + sh / 2, label, size=6.0, color=INK, ha="right", box=bx, ls=1.05)
        sy += sh + sg

    # training side and leakage checks
    ct = d["cnn_rnn_train"]["studies"]
    T(ax, 2.5, 40.6,
      f"Training side: the CNN-RNN is trained on {fmt(ct)} train-split studies (of {fmt(d['train_studies'])}; "
      f"{fmt(d['train_studies_with_findings'])} with FINDINGS). Swin-BERT and MedGemma use published weights.", size=6.2, color="#3A3A3A")
    by = 45.4
    lab = "LEAKAGE CHECKS"
    bw = tw(lab, 6.3, True) + 3.4
    rbox(ax, 2.5, by - 2.1, bw, 4.2, fc=SLATE, r=2.1, z=4)
    T(ax, 2.5 + bw / 2, by, lab, size=6.3, bold=True, color="white", ha="center",
      box=(2.5, 2.5 + bw, by - 2.1, by + 2.1))
    T(ax, 2.5 + bw + 2.0, by,
      f"official split only  ·  no patient in train and test (n = {fmt(d['n_patients_in_train_and_test'])})"
      f"  ·  one frontal image per study (PA preferred)", size=6.3, color="#3A3A3A")


ROWS = [
    # key, colours, C1 title, C1 lines [(text, italic, muted)], C2, C3 title, C3 body, C3 pill,
    # C4 title, C4 body, C4 pill, C5
    ("M1", CNN, "M1  CNN-RNN", [("Show, Attend and Tell", True, False), ("traditional captioning", False, False)],
     "frontal JPG;\nXRV centre crop,\n224 px",
     "DenseNet-121", "CheXpert weights only\n7 × 7 × 1024 grid", "FROZEN",
     "LSTM decoder", "soft attention\nhidden 512\n3 seeds (42, 43, 44)", "TRAINED HERE",
     "beam 3\n≤ 100 tokens"),
    ("M2", SWIN, "M2  Swin-BERT", [("CheXpert Plus model zoo", False, False),
                                   ("replaces pre-registered", True, True), ("R2Gen (protocol v1.2)", True, True)],
     "same JPG;\nViTImageProcessor,\n224 px, RGB",
     "Swin Transformer V2", "image encoder\n7 × 7 × 768 tokens", "PUBLISHED WEIGHTS",
     "BERT decoder", "2 layers, cross-attention\nweights: MIMIC-CXR\n+ CheXpert Plus", "PUBLISHED WEIGHTS",
     "beam 2\n≤ 128 word pieces"),
    ("M3", MG, "M3  MedGemma-4B-it", [("vision-language model", False, False), ("Google, 2025", True, True)],
     "same JPG;\nresized to\n896 × 896 px",
     "SigLIP-400M", "vision encoder\n256 image tokens", "OFF THE SHELF",
     "Gemma 3 4B LLM", "4-bit GGUF (Q4_K_M)\nvia llama.cpp\nfixed prompt", "OFF THE SHELF",
     "greedy\n≤ 300 tokens"),
]

# column x positions and widths
C1, C1W = 3.0, 32.0
C2, C2W = 38.0, 20.0
C3, C3W = 61.0, 27.0
SX0, SX1 = 89.6, 94.4             # embedding strip
C4, C4W = 97.0, 27.0
C5, C5W = 127.0, 18.0
BAND_X1 = 146.3
CB, CBW = 150.0, 18.0             # CheXbert box


def panel_b(ax):
    panel_title(ax, 52.0, "b", [
        ("Report generation: three model generations and two text-only baselines", 8.0, True, INK, "normal")])

    # ---- task box ----
    ty, th = 56.0, 24.0
    rbox(ax, 2.0, ty, 64.0, th, fc="#FAF8F4", ec="#D8D2C8", lw=1.0, r=2.2)
    T(ax, 4.5, ty + 3.4, "Task", size=7.5, bold=True, box=(2, 66, ty, ty + th))
    T(ax, 13.0, ty + 3.4, "write the FINDINGS section from the image", size=6.2, color=MUTED,
      box=(2, 66, ty, ty + th))
    iy = ty + 10.6
    i_xray(ax, 12.5, iy, 3.0)
    i_doc(ax, 33.5, iy, 3.1, ec=STEP, fc=mix(STEP, 0.9), lw=0.8)
    i_doc(ax, 55.0, iy, 3.1, ec="#4F5B66", fc="#EEF0F2", lw=0.8)
    arr(ax, (16.2, iy), (29.0, iy), color=MUTED, lw=1.0)
    T(ax, 22.6, iy - 2.2, "model", size=6.0, color=MUTED, style="italic", ha="center")
    arr(ax, (38.2, iy), (50.3, iy), color=MUTED, lw=1.0, style="<|-|>")
    T(ax, 44.25, iy - 2.2, "compared", size=6.0, color=MUTED, style="italic", ha="center")
    cap_y = iy + 4.4
    bx = (2.4, 65.6, ty, ty + th - 0.4)
    T(ax, 12.5, cap_y, "one frontal\nchest X-ray", size=6.0, ha="center", va="top", box=bx)
    T(ax, 33.5, cap_y, "generated\nFINDINGS\nparagraph", size=6.0, ha="center", va="top", box=bx)
    T(ax, 55.0, cap_y, "radiologist's\nFINDINGS\n(reference)", size=6.0, ha="center", va="top", box=bx)

    # ---- local-only processing box ----
    lx, lw_ = 69.0, W - 2.0 - 69.0
    rbox(ax, lx, ty, lw_, th, fc=mix(LOCAL, 0.94), ec=mix(LOCAL, 0.45), lw=1.0, r=2.2)
    grad_box(ax, lx + 1.2, ty + 1.2, lw_ - 2.4, 5.0, darken(LOCAL, 0.15), mix(LOCAL, 0.25), r=1.4, z=3)
    T(ax, lx + 3.2, ty + 3.7, "Local-only processing (PhysioNet DUA)", size=7.0, bold=True, color="white",
      box=(lx + 1.2, lx + lw_ - 1.2, ty + 1.2, ty + 6.2))
    items = [("chip", "all inference on the\nlocal CPU\n(Intel i7, no GPU)"),
             ("cloud", "no image or report\nsent to any\nonline service"),
             ("bars", "only aggregate results\nleave the machine\n(share_results guard)")]
    cw = lw_ / 3
    for k, (kind, text) in enumerate(items):
        cx = lx + cw * (k + 0.5)
        icy = ty + 10.4
        if kind == "chip":
            i_chip(ax, cx, icy, 2.5, LOCAL)
        elif kind == "cloud":
            i_cloud_no(ax, cx, icy, 2.6, LOCAL)
        else:
            i_bars(ax, cx, icy, 2.5, LOCAL)
        T(ax, cx, ty + 14.4, text, size=6.0, ha="center", va="top",
          box=(lx + cw * k + 0.5, lx + cw * (k + 1) - 0.5, ty + 6.5, ty + th - 0.4))
        if k:
            line(ax, [(lx + cw * k, ty + 8.0), (lx + cw * k, ty + th - 1.8)], mix(LOCAL, 0.5), 0.6,
                 ls=(0, (1.5, 1.5)))

    # ---- column headers ----
    hy = 84.0
    for n, (x, label) in enumerate([(C1, "Input"), (C2, "Preprocessing"), (C3, "Image encoder"),
                                    (C4, "Text decoder"), (C5, "Output")], start=1):
        step(ax, x + 2.0, hy, n)
        T(ax, x + 4.7, hy, label, size=6.8, bold=True, va="center_baseline")

    # ---- model rows ----
    rh, rg = 17.0, 1.5
    y = 87.5
    centres = []
    for key, (c, fill), t1, l1, t2, t3, b3, p3, t4, b4, p4, t5 in ROWS:
        cy = y + rh / 2
        centres.append((cy, c))
        rbox(ax, 2.0, y, BAND_X1 - 2.0, rh, fc=mix(c, 0.92), ec="none", r=2.2, z=1)
        cyt, ch = y + 1.0, rh - 2.0
        # 1 input / model card
        rbox(ax, C1, cyt, C1W, ch, fc="white", ec=c, lw=1.1, r=1.6, z=3)
        i_xray(ax, C1 + 3.3, cy, 2.2, ec=c)
        bx = (C1 + 0.4, C1 + C1W - 0.6, cyt + 0.3, cyt + ch - 0.3)
        y_t = cy - (3.3 + 2.45 * len(l1)) / 2
        T(ax, C1 + 6.4, y_t, t1, size=6.9, bold=True, color=c, va="top", box=bx)
        yy = y_t + 3.3
        for txt, ital, muted in l1:
            T(ax, C1 + 6.4, yy, txt, size=6.0, color=MUTED if muted else INK, style="italic" if ital else "normal",
              va="top", box=bx)
            yy += 2.45
        # 2 preprocessing
        rbox(ax, C2, cyt, C2W, ch, fc="white", ec=mix(c, 0.35), lw=1.0, r=1.6, z=3)
        T(ax, C2 + C2W / 2, cy, t2, size=6.0, ha="center", box=(C2 + 0.4, C2 + C2W - 0.4, cyt, cyt + ch))
        # 3 encoder (filled)
        grad_box(ax, C3, cyt, C3W, ch, c, mix(c, 0.30), r=1.6, z=3)
        bx = (C3 + 0.6, C3 + C3W - 0.6, cyt + 0.3, cyt + ch - 0.3)
        T(ax, C3 + C3W / 2, cyt + 1.2, t3, size=6.5, bold=True, color="white", ha="center", va="top", box=bx)
        T(ax, C3 + C3W / 2, cyt + 4.0, b3, size=6.0, color="white", ha="center", va="top", box=bx, ls=1.1)
        pill(ax, C3 + C3W / 2, cyt + ch - 2.05, p3)
        # embedding strip
        alphas = (0.95, 0.55, 0.80, 0.40)
        bw_ = (SX1 - SX0) / 4
        for k, a in enumerate(alphas):
            ax.add_patch(Rectangle((SX0 + k * bw_ + 0.12, cy - 4.2), bw_ - 0.24, 8.4, fc=mix(c, 1 - a), ec="none",
                                   zorder=3))
        line(ax, [(C3 + C3W + 0.2, cy), (SX0 - 0.1, cy)], c, 0.8, z=2.5)
        arr(ax, (SX1 + 0.3, cy), (C4 - 0.15, cy), color=c, lw=0.9, ms=5)
        # 4 decoder
        rbox(ax, C4, cyt, C4W, ch, fc=fill, ec=c, lw=1.1, r=1.6, z=3)
        bx = (C4 + 0.6, C4 + C4W - 0.6, cyt + 0.3, cyt + ch - 0.3)
        T(ax, C4 + C4W / 2, cyt + 1.2, t4, size=6.5, bold=True, color=darken(c, 0.25), ha="center", va="top",
          box=bx)
        T(ax, C4 + C4W / 2, cyt + 4.0, b4, size=6.0, ha="center", va="top", box=bx, ls=1.1)
        pill(ax, C4 + C4W / 2, cyt + ch - 2.05, p4)
        # 5 output
        rbox(ax, C5, cyt, C5W, ch, fc="white", ec=mix(c, 0.35), lw=1.0, r=1.6, z=3)
        i_doc(ax, C5 + C5W / 2, cyt + 3.6, 2.4, ec=c, fc=mix(c, 0.88), lw=0.7)
        T(ax, C5 + C5W / 2, cyt + 7.4, t5, size=6.0, ha="center", va="top",
          box=(C5 + 0.4, C5 + C5W - 0.4, cyt, cyt + ch - 0.3))
        for xa, xb in ((C1 + C1W + 0.2, C2 - 0.2), (C2 + C2W + 0.2, C3 - 0.2), (C4 + C4W + 0.2, C5 - 0.2)):
            arr(ax, (xa, cy), (xb, cy), color=c, lw=0.9, ms=5)
        y += rh + rg

    # ---- baselines row ----
    c, fill = BASE
    bh = 13.0
    cy = y + bh / 2
    centres.append((cy, c))
    rbox(ax, 2.0, y, BAND_X1 - 2.0, bh, fc=mix(c, 0.90), ec="none", r=2.2, z=1)
    cyt, ch = y + 1.0, bh - 2.0
    rbox(ax, C1, cyt, C1W, ch, fc="white", ec=c, lw=1.1, r=1.6, z=3)
    i_doc(ax, C1 + 3.3, cy, 2.3, ec=c, fc=mix(c, 0.85), lw=0.7)
    bx = (C1 + 0.4, C1 + C1W - 0.6, cyt + 0.3, cyt + ch - 0.3)
    T(ax, C1 + 6.4, cyt + 1.4, "B1, B2  baselines", size=7.0, bold=True, color=darken(c, 0.15), va="top", box=bx)
    T(ax, C1 + 6.4, cyt + 4.7, "text only, no image", size=6.0, style="italic", color=MUTED, va="top", box=bx)
    sbh, sbg = 5.0, 1.0
    b1y = cyt
    b2y = cyt + sbh + sbg
    for yy, name, desc in ((b1y, "B1  Normal template", "most frequent normal findings text in the train split"),
                           (b2y, "B2  Random retrieval", "a random train-split findings text (seed 42)")):
        rbox(ax, C2, yy, C4 + C4W - C2, sbh, fc="white", ec=mix(c, 0.3), lw=1.0, r=1.4, z=3)
        run(ax, C2 + 1.6, yy + sbh / 2, [(name, 6.3, True, darken(c, 0.25), "normal"),
                                         (desc, 6.0, False, INK, "normal")],
            box=(C2 + 0.4, C4 + C4W - 0.4, yy, yy + sbh), gap=2.0)
        line(ax, [(C1 + C1W + 0.2, cy), (C1 + C1W + 1.4, cy), (C1 + C1W + 1.4, yy + sbh / 2)], c, 0.9, z=4)
        arr(ax, (C1 + C1W + 1.4, yy + sbh / 2), (C2 - 0.2, yy + sbh / 2), color=c, lw=0.9, ms=5)
        line(ax, [(C4 + C4W + 0.2, yy + sbh / 2), (C4 + C4W + 1.4, yy + sbh / 2), (C4 + C4W + 1.4, cy)], c, 0.9,
             z=4)
    arr(ax, (C4 + C4W + 1.4, cy), (C5 - 0.2, cy), color=c, lw=0.9, ms=5)
    rbox(ax, C5, cyt, C5W, ch, fc="white", ec=mix(c, 0.35), lw=1.0, r=1.6, z=3)
    i_doc(ax, C5 + 3.4, cy, 2.3, ec=c, fc=mix(c, 0.85), lw=0.7)
    T(ax, C5 + 6.2, cy, "copied\ntrain text", size=6.0, box=(C5 + 0.4, C5 + C5W - 0.4, cyt, cyt + ch))
    y_end = y + bh

    # ---- CheXbert labeller ----
    A = "#A66F00"
    top, bot = 88.5, y_end - 1.0
    rbox(ax, CB, top, CBW, bot - top, fc=mix(A, 0.93), ec=A, lw=1.2, r=2.0, z=3)
    bx = (CB + 0.5, CB + CBW - 0.5, top + 0.3, bot - 0.3)
    ax.add_patch(Circle((CB + CBW / 2, top + 5.0), 3.4, fc=A, ec="none", zorder=6))
    i_lungs(ax, CB + CBW / 2, top + 5.0, 2.2, "white", bg=A)
    T(ax, CB + CBW / 2, top + 9.6, "CheXbert\nlabeller", size=7.0, bold=True, color=darken(A, 0.2), ha="center",
      va="top", box=bx, ls=1.05)
    T(ax, CB + CBW / 2, top + 17.0, "14 observations,\neach labelled", size=6.0, ha="center", va="top", box=bx)
    states = [("+", "positive", A, "white"), ("−", "negative", "white", A), ("?", "uncertain", mix(A, 0.6), INK),
              ("", "blank", "white", INK)]
    ly = top + 25.2
    for sym, lab, fc, tc in states:
        ax.add_patch(Rectangle((CB + 2.2, ly - 1.1), 2.2, 2.2, fc=fc, ec=A, lw=0.6, zorder=6))
        if sym:
            T(ax, CB + 3.3, ly + 0.05, sym, size=6.0, bold=True, color=tc, ha="center",
              box=(CB + 2.0, CB + 4.6, ly - 1.4, ly + 1.4))
        T(ax, CB + 5.6, ly, lab, size=6.0, box=bx)
        ly += 3.5
    T(ax, CB + CBW / 2, ly + 1.4, "on every\ngenerated and\nreference text", size=6.0, ha="center", va="top",
      box=bx)
    # schematic label vectors: generated vs reference
    gy0 = ly + 11.6
    pattern = [("+", "-", "", "?", "+", ""), ("+", "-", "+", "", "-", "")]
    fills = {"+": A, "-": "white", "?": mix(A, 0.6), "": "white"}
    for r_, (lab, pat) in enumerate(zip(("gen.", "ref."), pattern)):
        yy = gy0 + r_ * 2.9
        T(ax, CB + 1.0, yy, lab, size=6.0, color=MUTED, box=bx)
        for k, sym in enumerate(pat):
            ax.add_patch(Rectangle((CB + 5.6 + k * 2.0, yy - 0.85), 1.7, 1.7, fc=fills[sym], ec=A, lw=0.5,
                                   zorder=6))
    T(ax, CB + CBW / 2, bot - 2.6, "labels → panel c", size=6.0, style="italic", color=darken(A, 0.2),
      ha="center", box=bx)
    for cy, c in centres:
        xs = C5 + C5W + 0.2
        arr(ax, (xs, cy), (CB - 0.2, cy), color=c, lw=0.9, ms=5)
    arr(ax, (CB + CBW / 2, bot + 0.2), (CB + CBW / 2, bot + 5.6), color=A, lw=1.1, ms=6)

    T(ax, (2.0 + BAND_X1) / 2, y_end + 2.6,
      "NLP metrics on R2Gen-cleaned, lower-cased text; clinical metrics on CheXbert labels", size=6.2,
      style="italic", color=MUTED, ha="center")
    return y_end + 2.6


CARDS = [
    ("NLP metrics", "#3C7D2F", "docs",
     ["BLEU-1–4, METEOR, ROUGE-L, CIDEr\n(pycocoevalcap)", "RadGraph F1 (partial): entities and\nrelations"]),
    ("Clinical efficacy", "#A66F00", "lungs",
     ["primary: CheXbert micro precision, recall\nand F1 over 14 observations, positive\nvs rest",
      "macro-F1-14 and micro-F1-5"]),
    ("Hallucination & omission", "#C0392B", "warn",
     ["primary safety endpoint: study-level\nhallucination rate (≥ 1 finding positive in\n"
      "generated, negative or blank in reference)",
      "per 100 studies; false alarms in normal\nstudies; omission rate"]),
    ("Labeller validity", "#2A7F7A", "person",
     ["radiologist-labelled subset (n = {rad})", "CheXbert vs radiologists: F1, Cohen's κ",
      "metrics recomputed with radiologist labels"]),
    ("Statistics & discrepancy", "#34495E", "forest",
     ["patient-clustered bootstrap (1,000): 95% CIs", "paired bootstrap, McNemar, Holm",
      "Kendall τ of NLP vs clinical rankings;\nstudy-level Spearman ρ; “fluent but unsafe” share"]),
    ("Sensitivity analyses", "#1F5F8B", "sliders",
     ["CNN-RNN seeds 42 / 43 / 44", "MedGemma Q8_0 on 200 test studies",
      "uncertain labels counted as positive"]),
]


def panel_c(ax, d, y0):
    tf = d["test_flow"]
    ty = y0 + 5.2
    panel_title(ax, ty, "c", [
        (f"Evaluation: paired by study on the {fmt(tf['evaluated_studies'])} evaluated test studies", 8.0, True,
         INK, "normal"),
        (f"({fmt(tf['evaluated_patients'])} patients; same reference FINDINGS for every model)", 6.8, False, MUTED,
         "normal")])
    gx, gy = 2.5, 2.3
    cw = (W - 4.0 - 2 * gx) / 3
    def need(bullets):
        return 9.0 + sum(2.33 * (b.count("\n") + 1) + 0.55 for b in bullets) + 1.0

    row_h = [max(need(CARDS[i][3]) for i in range(r * 3, r * 3 + 3)) for r in (0, 1)]
    top0 = ty + 4.0
    for k, (title, c, icon, bullets) in enumerate(CARDS):
        x = 2.0 + (k % 3) * (cw + gx)
        y = top0 + (row_h[0] + gy if k >= 3 else 0.0)
        ch = row_h[k // 3]
        rbox(ax, x, y, cw, ch, fc=mix(c, 0.95), ec=mix(c, 0.45), lw=1.1, r=2.0, z=2)
        rbox(ax, x + 1.0, y + 1.0, cw - 2.0, 6.4, fc=mix(c, 0.84), ec="none", r=1.5, z=2.5)
        dx, dy = x + 4.6, y + 4.2
        ax.add_patch(Circle((dx, dy), 2.75, fc=c, ec="white", lw=0.6, zorder=6))
        bg = c
        if icon == "docs":
            i_two_docs(ax, dx, dy, 1.75, "white", bg)
        elif icon == "lungs":
            i_lungs(ax, dx, dy, 1.75, "white", bg=bg)
        elif icon == "warn":
            i_warning(ax, dx, dy + 0.1, 1.75, "white", mark=bg)
        elif icon == "person":
            i_person_check(ax, dx, dy, 1.75, "white", bg)
        elif icon == "forest":
            i_forest(ax, dx, dy, 1.75, "white")
        else:
            i_sliders(ax, dx, dy, 1.75, "white", bg)
        bx = (x + 0.6, x + cw - 0.9, y + 0.5, y + ch - 0.4)
        T(ax, x + 8.6, dy, title, size=7.2, bold=True, color=darken(c, 0.1), box=bx)
        by = y + 9.0
        for b in bullets:
            b = b.format(rad=fmt(tf["radiologist_labelled_in_eval_set"]))
            ax.add_patch(Circle((x + 2.5, by + 1.05), 0.45, fc=c, ec="none", zorder=6))
            T(ax, x + 3.8, by, b, size=6.0, va="top", box=bx, ls=1.1)
            by += 2.33 * (b.count("\n") + 1) + 0.55
    return top0 + sum(row_h) + gy


def main() -> int:
    d = json.loads(SUMMARY.read_text(encoding="utf-8"))
    fig = plt.figure(figsize=(W * MM, H * MM))
    fig.set_dpi(600)                          # measure text at the PNG/TIFF resolution
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    panel_a(ax, d)
    yb = panel_b(ax)
    end = panel_c(ax, d, yb)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_aspect("equal")
    print(f"content ends at {end:.1f} mm of {H:.1f} mm")
    problems = check(fig, ax)
    for p in save(fig):
        print("wrote", p.relative_to(ROOT))
    print(f"size: {W:.0f} x {H:.0f} mm")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
