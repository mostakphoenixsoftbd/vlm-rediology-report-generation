"""Shared style for the schematic (non-data) figures of the paper.

Every diagram script draws on an axis whose units are millimetres, so a box drawn at (10, 20, 40, 12)
is 40 mm x 12 mm on the printed page. Width follows BMC Medical Imaging: double column 170 mm.
Fonts are embedded as TrueType (pdf.fonttype 42) so the PDF/SVG text stays editable.

    from diagram_style import new_canvas, box, arrow, panel, badge, save, PAL
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT_DIR = Path(__file__).resolve().parents[2] / "manuscript" / "figures"
WIDTH_MM = 170.0          # double column (BMC); single column is 80 mm
MM = 1 / 25.4

mpl.rcParams.update({
    "font.family": "Arial",
    "font.size": 6.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.facecolor": "white",
    "axes.linewidth": 0,
})

# Each family: (stroke, fill, text-on-fill). Okabe-Ito-derived hues, so the families stay apart
# for colour-blind readers; fills are light tints so black text keeps >= 7:1 contrast.
PAL = {
    "data":     ("#1F5F8B", "#E3EEF7", "#0E3550"),   # blue    - PhysioNet data, test set
    "prep":     ("#2A7F7A", "#E0F2F0", "#124A46"),   # teal    - preprocessing, parsing
    "cnn":      ("#C2620A", "#FDEBD9", "#6E3404"),   # orange  - M1 CNN-RNN
    "swinbert": ("#7A3E9D", "#F0E6F6", "#44205A"),   # purple  - M2 Swin-BERT
    "vlm":      ("#B8325A", "#FBE4EC", "#691A33"),   # crimson - M3 MedGemma
    "base":     ("#6B6B6B", "#EFEFEF", "#333333"),   # grey    - text-only baselines
    "nlp":      ("#3C7D2F", "#E5F2E1", "#1F4A17"),   # green   - NLP metrics
    "ce":       ("#A66F00", "#FDF2D6", "#5C3D00"),   # amber   - clinical efficacy
    "halluc":   ("#C0392B", "#FBE3E0", "#6E1A12"),   # red     - hallucination / safety
    "stats":    ("#34495E", "#E6EBF0", "#1B2631"),   # slate   - statistics, discrepancy
    "guard":    ("#8E44AD", "#F4ECF8", "#4A235A"),   # violet  - DUA / leakage guards
}
INK = "#1A1A1A"
MUTED = "#5F6B73"


def new_canvas(height_mm: float, width_mm: float = WIDTH_MM):
    fig = plt.figure(figsize=(width_mm * MM, height_mm * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width_mm)
    ax.set_ylim(0, height_mm)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def panel(ax, x, y, w, h, title, family="stats", radius=2.2, title_size=7.5):
    """Large rounded background band that groups a stage; title sits on its top edge."""
    stroke, fill, ink = PAL[family]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                lw=0.8, ec=stroke, fc=fill, alpha=0.55, zorder=0))
    tw = 2.2 + 1.35 * len(title) * title_size / 7.5
    ax.add_patch(FancyBboxPatch((x + 3, y + h - 2.4), tw, 4.8, boxstyle="round,pad=0,rounding_size=1.4",
                                lw=0, fc=stroke, zorder=1))
    ax.text(x + 3 + tw / 2, y + h, title, ha="center", va="center", color="white",
            fontsize=title_size, fontweight="bold", zorder=2)


def box(ax, x, y, w, h, title, body=None, family="data", title_size=6.8, body_size=5.6,
        radius=1.4, lw=0.9, solid=False, dashed=False, align="center"):
    """Rounded node: bold title plus optional smaller body lines (str with \\n)."""
    stroke, fill, ink = PAL[family]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                lw=lw, ec=stroke, fc=stroke if solid else fill,
                                ls=(0, (3, 1.6)) if dashed else "-", zorder=3))
    color = "white" if solid else ink
    tx = x + w / 2 if align == "center" else x + 1.6
    if body:
        ax.text(tx, y + h - 1.6, title, ha=align, va="top", fontsize=title_size, fontweight="bold",
                color=color, zorder=4)
        ax.text(tx, y + h - 1.9 - title_size * 0.42, body, ha=align, va="top", fontsize=body_size,
                color=color if solid else INK, linespacing=1.25, zorder=4)
    else:
        ax.text(tx, y + h / 2, title, ha=align, va="center", fontsize=title_size, fontweight="bold",
                color=color, zorder=4)


def arrow(ax, p, q, family="stats", lw=1.0, style="-|>", rad=0.0, dashed=False, color=None,
          shrink=0.6, mutation=7):
    stroke = color or PAL[family][0]
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=mutation, lw=lw, color=stroke,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=shrink, shrinkB=shrink,
                                 ls=(0, (3, 1.6)) if dashed else "-", zorder=5,
                                 joinstyle="miter", capstyle="butt"))


def elbow(ax, points, family="stats", lw=1.0, dashed=False, color=None, mutation=7):
    """Orthogonal connector through a list of (x, y) points; arrow head on the last segment."""
    stroke = color or PAL[family][0]
    xs, ys = zip(*points[:-1])
    ax.plot(xs, ys, color=stroke, lw=lw, ls=(0, (3, 1.6)) if dashed else "-", zorder=5,
            solid_capstyle="butt", solid_joinstyle="miter")
    arrow(ax, points[-2], points[-1], color=stroke, lw=lw, dashed=dashed, shrink=0, mutation=mutation)


def badge(ax, x, y, label, family="stats", r=2.3, size=7):
    """Circled step number or panel letter."""
    stroke = PAL[family][0]
    ax.add_patch(plt.Circle((x, y), r, fc=stroke, ec="white", lw=0.8, zorder=6))
    ax.text(x, y - 0.05, label, ha="center", va="center", color="white", fontsize=size,
            fontweight="bold", zorder=7)


def note(ax, x, y, text, size=5.4, color=MUTED, ha="center", va="center", style="italic", **kw):
    ax.text(x, y, text, ha=ha, va=va, fontsize=size, color=color, style=style, zorder=6, **kw)


def save(fig, name: str) -> list[Path]:
    """Write <name>.pdf, .svg, .png (600 dpi) and .tiff (600 dpi, LZW) to manuscript/figures/."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext, kw in (("pdf", {}), ("svg", {}), ("png", {"dpi": 600}),
                    ("tiff", {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}})):
        p = OUT_DIR / f"{name}.{ext}"
        fig.savefig(p, **kw)
        paths.append(p)
    plt.close(fig)
    return paths
