"""Step 8: manuscript tables from the shared aggregate results (no row-level data).

    python make_tables.py                       # reads pipeline_share/, writes manuscript/tables/

Every number in the tables is copied from results.json / testset_summary.json, so check_numbers.py
passes on them by construction. Metrics are shown to 3 decimals, rates as percentages to 1 decimal,
each with its patient-clustered bootstrap 95% CI.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import config as C

ORDER = C.MAIN_MODELS + C.BASELINES
RATE_KEYS = {"hallucination_rate", "omission_rate", "false_alarm_rate_normal", "finding_fdr"}


def fmt(cell: dict | None, key: str = "") -> str:
    if not cell:
        return "–"
    v, (lo, hi) = cell["value"], cell["ci"]
    if key in RATE_KEYS:
        return f"{100 * v:.1f} ({100 * lo:.1f}–{100 * hi:.1f})"
    if key == "hallucinations_per_100":
        return f"{v:.1f} ({lo:.1f}–{hi:.1f})"
    return f"{v:.3f} ({lo:.3f}–{hi:.3f})"


def pval(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def md_table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def build(R: dict, S: dict | None) -> dict[str, str]:
    src = {s: R["sources"][s] for s in ORDER if s in R["sources"]}
    name = lambda s: src[s]["name"] + ("" if s in C.MAIN_MODELS else " (text-only baseline)")
    T = {}
    n = f"n = {R['n_studies']:,} studies from {R['n_patients']:,} patients"

    cols = [("BLEU_4", "BLEU-4"), ("ROUGE_L", "ROUGE-L"), ("METEOR", "METEOR"), ("CE_precision", "CE precision"),
            ("CE_recall", "CE recall"), ("CE_f1", "CE F1"), ("hallucination_rate", "Hallucination rate, %")]
    T["table2_main"] = (
        f"**Table 2. NLP and clinical-efficacy metrics on the MIMIC-CXR test split** ({n}). Values are point "
        "estimates with patient-clustered bootstrap 95% CIs. CE: CheXbert micro-averaged over 14 observations, "
        "positive vs rest. Hallucination rate: % of studies with at least one hallucinated finding "
        "(13 observations).\n\n"
        + md_table(["Model"] + [c for _, c in cols],
                   [[name(s)] + [fmt(src[s]["headline"].get(k), k) for k, _ in cols] for s in src]))

    cols = [("BLEU_1", "BLEU-1"), ("BLEU_2", "BLEU-2"), ("BLEU_3", "BLEU-3"), ("CIDEr", "CIDEr"),
            ("RadGraph_F1", "RadGraph F1"), ("CE_macro_f1", "CE macro-F1 (14)"), ("CE_micro_f1_5", "CE micro-F1 (5)")]
    T["tableS1_secondary_metrics"] = (
        f"**Table S2. Secondary metrics** ({n}).\n\n"
        + md_table(["Model"] + [c for _, c in cols],
                   [[name(s)] + [fmt(src[s]["headline"].get(k), k) for k, _ in cols] for s in src]))

    cols = [("hallucinations_per_100", "Hallucinated findings per 100 studies"), ("finding_fdr", "Finding-level FDR, %"),
            ("false_alarm_rate_normal", "False-alarm rate in normal studies, %"), ("omission_rate", "Omission rate, %")]
    T["tableS2_safety"] = (
        f"**Table S4. Safety measures** ({n}; reference-normal studies: {R.get('reference_normal_studies', '–')}).\n\n"
        + md_table(["Model"] + [c for _, c in cols],
                   [[name(s)] + [fmt(src[s]["headline"].get(k), k) for k, _ in cols] for s in src]))

    rows = []
    for key, comp in R["comparisons"].items():
        pair, metric = key.split(":")
        a, b = pair.split("_vs_")
        scale = 100 if metric == "hallucination_rate" else 1
        d, (lo, hi) = comp["difference"] * scale, [x * scale for x in comp["ci"]]
        dec = 1 if scale == 100 else 3
        rows.append([f"{C.MODEL_NAMES[a]} − {C.MODEL_NAMES[b]}",
                     "Hallucination rate (percentage points)" if scale == 100 else "CE F1",
                     f"{d:.{dec}f} ({lo:.{dec}f} to {hi:.{dec}f})",
                     pval(comp["p_bootstrap"]), pval(comp["p_holm"]),
                     pval(comp["p_mcnemar"]) if "p_mcnemar" in comp else "–", comp["verdict"]])
    T["table3_comparisons"] = (
        "**Table 3. Pre-specified paired comparisons.** Differences with paired patient-clustered bootstrap 95% CIs; "
        "Holm adjustment of the bootstrap p over 3 pairs × 2 endpoints; exact McNemar p is supplementary.\n\n"
        + md_table(["Comparison", "Endpoint", "Difference (95% CI)", "p (bootstrap)", "p (Holm)", "p (McNemar)",
                    "Verdict"], rows))

    mains = [s for s in C.MAIN_MODELS if s in src]
    T["table4_hallucination_by_observation"] = (
        "**Table 4. Hallucinated findings by observation** (counts; cells below 10 shown as <10).\n\n"
        + md_table(["Observation"] + [src[s]["name"] for s in mains],
                   [[l] + [src[s]["per_label_hallucinations"][l] for s in mains] for l in C.FINDING_LABELS]))

    D = R["discrepancy"]
    rows = [[k.replace("_vs_CE_f1", "").replace("_", "-"), f"{v['tau']:.3f}", pval(v["p"]), v["n_sources"]]
            for k, v in D["kendall_tau"].items()]
    rank_rows = [[k.replace("_", "-").replace("CE-f1", "CE F1").replace("hallucination-rate", "Hallucination rate"),
                  " > ".join(C.MODEL_NAMES[s] for s in v)] for k, v in D["ranking"].items()]
    sp = [[C.MODEL_NAMES[k.split(":")[0]], k.split(":")[1].split("_vs_")[0].replace("bleu4", "BLEU-4").replace("rouge", "ROUGE-L"),
           f"{v['rho']:.3f} ({v['ci'][0]:.3f} to {v['ci'][1]:.3f})"] for k, v in D["study_level_spearman"].items()]
    fbu = [[C.MODEL_NAMES[s], v["top_tertile_studies"],
            "–" if v["share_of_top_tertile_with_hallucination"] is None else f"{100 * v['share_of_top_tertile_with_hallucination']:.1f}",
            f"{100 * v['share_of_all_studies_fluent_and_hallucinated']:.1f}"] for s, v in D["fluent_but_unsafe"].items()]
    mrank = [[r[0], " > ".join(C.MODEL_NAMES[s] for s in v)] for r, v in zip(rank_rows, D["ranking_models"].values())]
    T["table5_discrepancy"] = (
        "**Table 5. Discrepancy between NLP and clinical metrics.**\n\n(a) Model ranking by metric (best first; "
        "hallucination rate: lowest first)\n\n" + md_table(["Metric", "Ranking"], rank_rows)
        + "\n\nModels only (M1–M3)\n\n" + md_table(["Metric", "Ranking"], mrank)
        + "\n\n(b) Kendall τ between each NLP metric and CE F1 across models and baselines\n\n"
        + md_table(["NLP metric", "τ", "p", "Sources"], rows)
        + "\n\n(c) Study-level Spearman correlation with example-level CE F1 (bootstrap 95% CI)\n\n"
        + md_table(["Model", "NLP metric", "ρ (95% CI)"], sp)
        + f"\n\n(d) Fluent but unsafe: studies in the pooled top ROUGE-L tertile (cut-off {D['rouge_top_tertile_cut']:.3f}) "
          "with at least one hallucinated finding\n\n"
        + md_table(["Model", "Top-tertile studies", "% of top tertile hallucinated", "% of all studies"], fbu))

    if "radiologist" in R and "chexbert_vs_radiologist" in R["radiologist"]:
        cv = R["radiologist"]["chexbert_vs_radiologist"]
        rows = [[l, f"{v['f1']:.3f}", f"{v['kappa']:.3f}", v["radiologist_positive"]] for l, v in cv["per_label"].items()]
        mv = R["radiologist"]["models_vs_radiologist"]
        rows2 = [[C.MODEL_NAMES[s], f"{v['CE_f1']:.3f}", f"{100 * v['hallucination_rate']:.1f}"] for s, v in mv.items()]
        T["table6_labeller_validity"] = (
            f"**Table 6. Labeller validity** (radiologist-labelled studies in the evaluation set: "
            f"{R['radiologist']['n_studies']:,}). (a) CheXbert on the reference findings vs radiologist labels "
            f"(micro-F1 {cv['micro_f1']:.3f}).\n\n" + md_table(["Observation", "F1", "Cohen's κ", "Radiologist-positive"], rows)
            + "\n\n(b) Models scored against the radiologist labels\n\n"
            + md_table(["Model", "CE F1", "Hallucination rate, %"], rows2))

    extra = []
    if "cnn_rnn_seeds" in R:
        cs = R["cnn_rnn_seeds"]
        extra.append(["CNN-RNN, " + f"{cs['n_seeds']} seeds (mean ± SD)",
                      f"{cs['BLEU_4']['mean']:.3f} ± {cs['BLEU_4']['sd']:.3f}",
                      f"{cs['CE_f1']['mean']:.3f} ± {cs['CE_f1']['sd']:.3f}",
                      f"{100 * cs['hallucination_rate']['mean']:.1f} ± {100 * cs['hallucination_rate']['sd']:.1f}"])
    if "quantisation_sensitivity" in R:
        q = R["quantisation_sensitivity"]
        for k, lab in (("medgemma", "MedGemma Q4_K_M"), ("medgemma_q8", "MedGemma Q8_0")):
            extra.append([f"{lab} (n = {q['n_studies']})", f"{q[k]['BLEU_4']:.3f}", f"{q[k]['CE_f1']:.3f}",
                          f"{100 * q[k]['hallucination_rate']:.1f}"])
    for block, title in (("prompt_sensitivity", "MedGemma prompt"), ("max_tokens_sensitivity", "MedGemma length")):
        if block in R:
            b = R[block]
            labs = {"medgemma": "primary", "medgemma_p1": "prompt P1", "medgemma_p2": "prompt P2",
                    "medgemma_mt100": "first 100 tokens"}
            for k, lab in labs.items():
                if k in b:
                    extra.append([f"{title}: {lab} (n = {b['n_studies']:,})", f"{b[k]['BLEU_4']:.3f}",
                                  f"{b[k]['CE_f1']:.3f}", f"{100 * b[k]['hallucination_rate']:.1f}"])
    if extra:
        T["tableS3_sensitivity"] = ("**Table S6. Sensitivity analyses.**\n\n"
                                    + md_table(["Analysis", "BLEU-4", "CE F1", "Hallucination rate, %"], extra))

    rows = [[name(s), f"{v['ce_uncertain_positive']['f1']:.3f}",
             fmt(v["hallucination_uncertain_positive"]["hallucination_rate"], "hallucination_rate"),
             f"{100 * v['hallucination_uncertain_positive']['share_with_uncertain_finding']:.1f}",
             f"{v['hallucination_uncertain_positive']['uncertain_labels_per_100']:.1f}"] for s, v in src.items()]
    T["tableS5_uncertain_positive"] = (
        f"**Table S5. Uncertain counted as positive** ({n}).\n\n"
        + md_table(["Model", "CE F1", "Hallucination rate, % (95% CI)", "Studies with an uncertain finding, %",
                    "Uncertain labels per 100 studies"], rows))

    rows = [[l] + [f"{src[s]['per_label'][l][k]:.3f}" for s in mains for k in ("precision", "recall", "f1")]
            + [src[s]["per_label_omissions"].get(l, "–") for s in mains] for l in C.CHEXPERT_LABELS]
    T["tableS3_per_observation"] = (
        "**Table S3. Per-observation precision, recall, F1 and omission counts** (cells below 10 shown as <10).\n\n"
        + md_table(["Observation"] + [f"{src[s]['name']} {k}" for s in mains for k in ("P", "R", "F1")]
                   + [f"{src[s]['name']} omissions" for s in mains], rows))

    rt = R.get("runtime", {})
    trunc = {"medgemma": rt.get("medgemma", {}).get("truncated_at_max_tokens", "–"),
             "swinbert": rt.get("swinbert", {}).get("truncated_at_max_length", "–")}
    T["tableS7_outputs"] = ("**Table S7. Empty and truncated outputs.**\n\n"
                            + md_table(["Model", "Empty outputs", "Truncated at length limit"],
                                       [[src[s]["name"], src[s]["empty_outputs"], trunc.get(s, "–")] for s in mains]))

    if S and "test_flow" in S:
        f = S["test_flow"]
        rows = [["Test-split studies", f["test_studies"]], ["Test-split patients", f["test_patients"]],
                ["Excluded: no frontal image", f["excluded_no_frontal"]],
                ["Excluded: no report file", f["excluded_no_report_file"]],
                ["Excluded: no FINDINGS section", f["excluded_no_findings"]],
                ["Evaluated studies", f["evaluated_studies"]], ["Evaluated patients", f["evaluated_patients"]]]
        rows += [[f"View: {k}", v] for k, v in f["evaluated_view"].items()]
        rows.append(["Reference words, median (IQR)",
                     f"{f['reference_words']['median']:g} ({f['reference_words']['q1']:g}–{f['reference_words']['q3']:g})"])
        T["table1b_study_flow"] = "**Table S1. Study flow (official test split).**\n\n" + md_table(["Item", "n"], rows)
    return T


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--share-dir", type=Path, default=C.SHARE_DIR)
    ap.add_argument("--out-dir", type=Path, default=C.PROJECT_DIR / "manuscript" / "tables")
    args = ap.parse_args(argv)
    rp = args.share_dir / "results.json"
    if not rp.is_file():
        print(f"{rp} not found. Run evaluate.py and share_results.py first.")
        return 1
    R = json.loads(rp.read_text())
    sp = args.share_dir / "testset_summary.json"
    S = json.loads(sp.read_text()) if sp.is_file() else None
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tables = build(R, S)
    for k, v in tables.items():
        (args.out_dir / f"{k}.md").write_text(v + "\n", encoding="utf-8")
    (args.out_dir / "all_tables.md").write_text("\n\n".join(tables.values()) + "\n", encoding="utf-8")
    if R.get("partial"):
        print("WARNING: results.json comes from a --partial run; do not use these tables in the paper.")
    print(f"wrote {len(tables)} tables to {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
