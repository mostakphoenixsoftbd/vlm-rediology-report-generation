"""Publication data figures from the shared aggregate results (results.json only; no row-level data).

    python make_result_figures.py               # reads pipeline_share/, writes manuscript/figures/

Fig 4  NLP metric vs clinical metric per model (the thesis in one picture), with 95% CIs.
Fig 5  Hallucinated findings per 100 studies by observation and model (counts below 10 are hatched).
Fig 6  Model rankings across metrics (slope chart): where NLP and clinical rankings disagree.
Same style as the schematic figures (diagram_style); model colours validated for colour-vision
deficiency (dataviz validator, all pairs); every model also has its own marker and a direct label.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
import diagram_style as DS  # noqa: E402

COL = {"cnn_rnn": "#C2620A", "swinbert": "#7A3E9D", "medgemma": "#C0306E", "template": "#6B6B6B",
       "random": "#6B6B6B"}
MARK = {"cnn_rnn": "o", "swinbert": "s", "medgemma": "D", "template": "^", "random": "v"}
HOLLOW = {"template", "random"}
GRID = "#E3E6E8"


def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(0.6)
        ax.spines[s].set_color("#8A949B")
    ax.tick_params(width=0.6, length=2.5, color="#8A949B", labelsize=6)
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def fig_nlp_vs_clinical(R, out):
    src = [s for s in C.MAIN_MODELS + C.BASELINES if s in R["sources"]]
    panels = [("BLEU_4", "BLEU-4", "CE_f1", "CE micro-F1 (14 observations)", 1),
              ("ROUGE_L", "ROUGE-L", "CE_f1", "CE micro-F1 (14 observations)", 1),
              ("BLEU_4", "BLEU-4", "hallucination_rate", "Studies with ≥1 hallucinated finding (%)", 100)]
    fig, axes = plt.subplots(1, 3, figsize=(DS.WIDTH_MM * DS.MM, 62 * DS.MM))
    for ax, (xk, xl, yk, yl, ys), letter in zip(axes, panels, "ABC"):
        for s in src:
            h = R["sources"][s]["headline"]
            if xk not in h or yk not in h:
                continue
            x, y = h[xk], h[yk]
            ax.errorbar(x["value"], ys * y["value"],
                        xerr=[[x["value"] - x["ci"][0]], [x["ci"][1] - x["value"]]],
                        yerr=[[ys * (y["value"] - y["ci"][0])], [ys * (y["ci"][1] - y["value"])]],
                        fmt=MARK[s], ms=4.6, mfc="white" if s in HOLLOW else COL[s], mec=COL[s], mew=0.9,
                        ecolor=COL[s], elinewidth=0.7, capsize=1.6, zorder=3)
            ax.annotate(C.MODEL_NAMES[s], (x["value"], ys * y["value"]), xytext=(4, 3),
                        textcoords="offset points", fontsize=5.4, color=DS.INK)
        ax.set_xlabel(xl, fontsize=6.5)
        ax.set_ylabel(yl, fontsize=6.5)
        style_axes(ax)
        ax.text(-0.2, 1.04, letter, transform=ax.transAxes, fontsize=8, fontweight="bold")
        ax.margins(x=0.25, y=0.2)
    fig.tight_layout(w_pad=1.6)
    return DS.save(fig, "fig4_nlp_vs_clinical") if out is None else _save(fig, out, "fig4_nlp_vs_clinical")


def fig_hallucination_by_label(R, out):
    mains = [s for s in C.MAIN_MODELS if s in R["sources"]]
    n = R["n_studies"]
    labs = C.FINDING_LABELS
    fig, ax = plt.subplots(figsize=(DS.WIDTH_MM * DS.MM, 70 * DS.MM))
    w = 0.8 / len(mains)
    for k, s in enumerate(mains):
        raw = [R["sources"][s]["per_label_hallucinations"][l] for l in labs]
        small = [isinstance(v, str) for v in raw]
        vals = [(C.SMALL_CELL - 1 if sm else v) * 100 / n for v, sm in zip(raw, small)]
        xs = np.arange(len(labs)) + (k - (len(mains) - 1) / 2) * w
        bars = ax.bar(xs, vals, w * 0.92, color=COL[s], label=C.MODEL_NAMES[s], zorder=3, lw=0)
        for b, sm in zip(bars, small):
            if sm:
                b.set_facecolor("white")
                b.set_edgecolor(COL[s])
                b.set_hatch("/////")
                b.set_linewidth(0.6)
    ax.set_xticks(np.arange(len(labs)), labs, rotation=35, ha="right", fontsize=6)
    ax.set_ylabel("Hallucinated findings per 100 studies", fontsize=6.5)
    style_axes(ax)
    ax.grid(axis="x", visible=False)
    from matplotlib.patches import Patch      # solid swatches: bar handles copy the hatch of a first small cell
    ax.legend(handles=[Patch(facecolor=COL[s], label=C.MODEL_NAMES[s]) for s in mains], frameon=False, fontsize=6,
              ncol=len(mains), loc="upper right")
    ax.text(0.0, 1.03, f"Hatched bars: fewer than {C.SMALL_CELL} hallucinated findings (upper bound shown).",
            transform=ax.transAxes, fontsize=5.4, color=DS.MUTED, style="italic")
    fig.tight_layout()
    return _save(fig, out, "fig5_hallucination_by_observation")


def fig_rank_slope(R, out):
    D = R["discrepancy"]["ranking"]
    metrics = [("BLEU_4", "BLEU-4"), ("METEOR", "METEOR"), ("ROUGE_L", "ROUGE-L"), ("CIDEr", "CIDEr"),
               ("CE_f1", "CE F1"), ("hallucination_rate", "Hallucination\nrate (low=best)")]
    metrics = [m for m in metrics if m[0] in D]
    src = D[metrics[0][0]]
    fig, ax = plt.subplots(figsize=(DS.WIDTH_MM * DS.MM, 64 * DS.MM))
    xs = np.arange(len(metrics))
    for s in src:
        ranks = [D[k].index(s) + 1 for k, _ in metrics]
        ax.plot(xs, ranks, color=COL[s], lw=1.4 if s not in HOLLOW else 1.0,
                ls="-" if s not in HOLLOW else (0, (3, 1.6)), zorder=2)
        ax.scatter(xs, ranks, marker=MARK[s], s=26, zorder=3, color="white" if s in HOLLOW else COL[s],
                   edgecolor=COL[s], linewidth=0.9)
        ax.text(xs[-1] + 0.12, ranks[-1], C.MODEL_NAMES[s], va="center", fontsize=5.8, color=DS.INK)
        ax.text(xs[0] - 0.12, ranks[0], C.MODEL_NAMES[s], va="center", ha="right", fontsize=5.8, color=DS.INK)
    split = sum(1 for k, _ in metrics if k not in ("CE_f1", "hallucination_rate")) - 0.5
    ax.axvspan(split, xs[-1] + 0.5, color=DS.PAL["ce"][1], zorder=0)
    ax.text((split + xs[-1] + 0.5) / 2, 0.45, "clinical", ha="center", fontsize=6, color=DS.PAL["ce"][2],
            fontweight="bold")
    ax.text(split / 2, 0.45, "natural-language generation", ha="center", fontsize=6, color=DS.PAL["nlp"][2],
            fontweight="bold")
    ax.set_xticks(xs, [l for _, l in metrics], fontsize=6)
    ax.set_yticks(range(1, len(src) + 1), [f"rank {i}" for i in range(1, len(src) + 1)], fontsize=6)
    ax.set_ylim(len(src) + 0.5, 0.2)
    ax.set_xlim(-1.3, xs[-1] + 1.3)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    return _save(fig, out, "fig6_rank_discordance")


def _save(fig, out: Path | None, name: str):
    if out is None:
        return DS.save(fig, name)
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name}.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    return [p]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--share-dir", type=Path, default=C.SHARE_DIR)
    ap.add_argument("--out-dir", type=Path, default=None, help="default: manuscript/figures (PDF/SVG/PNG/TIFF)")
    args = ap.parse_args(argv)
    rp = args.share_dir / "results.json"
    if not rp.is_file():
        print(f"{rp} not found. Run evaluate.py and share_results.py first.")
        return 1
    R = json.loads(rp.read_text())
    if R.get("partial") and args.out_dir is None:
        print("results.json is from a --partial run; refusing to write manuscript figures (use --out-dir).")
        return 1
    for f in (fig_nlp_vs_clinical, fig_hallucination_by_label, fig_rank_slope):
        for p in f(R, args.out_dir):
            print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
