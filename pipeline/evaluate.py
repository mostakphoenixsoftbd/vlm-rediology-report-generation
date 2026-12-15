"""Step 6: all metrics, confidence intervals, paired tests and the NLP-vs-clinical discrepancy analysis.

    python evaluate.py                     # everything (RadGraph takes the longest)
    python evaluate.py --no-radgraph       # skip RadGraph F1
    python evaluate.py --partial           # trial: score only studies every source has generated

Reads OUTPUT_DIR (test set, generations, CheXbert labels, radiologist labels).
Writes OUTPUT_DIR/results.json and figures (aggregate only; copied by share_results.py), and
OUTPUT_DIR/qualitative_examples.json (row-level: IDs and text; stays on this computer).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

import config as C
import metrics as M
from r2gen_text import clean_report_mimic_cxr

NLP_KEYS = ["BLEU_1", "BLEU_2", "BLEU_3", "BLEU_4", "METEOR", "ROUGE_L", "CIDEr", "RadGraph_F1"]
CE_KEYS = ["precision", "recall", "f1", "macro_f1", "micro_f1_5"]
SAFETY_KEYS = ["hallucination_rate", "hallucinations_per_100", "finding_fdr", "omission_rate",
               "false_alarm_rate_normal"]


def small(n) -> int | str:
    n = int(n)
    return f"<{C.SMALL_CELL}" if 0 < n < C.SMALL_CELL else n


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_texts(partial: bool) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    test = pd.read_csv(C.OUTPUT_DIR / "test_set.csv.gz", usecols=["subject_id", "study_id", "findings", "image_rel"])
    base = pd.read_csv(C.OUTPUT_DIR / "baselines.csv.gz").set_index("study_id")
    texts = {b: base[b] for b in C.BASELINES}
    for f in sorted((C.OUTPUT_DIR / "generations").glob("*.jsonl")):
        rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        texts[f.stem] = pd.DataFrame(rows).drop_duplicates("study_id").set_index("study_id")["text"]
    missing = [m for m in C.MAIN_MODELS if m not in texts]
    if missing and not partial:
        sys.exit(f"No generations for {missing}. Run the model scripts first (or use --partial).")
    keep = set(test["study_id"])
    for m in C.MAIN_MODELS:
        if m in texts:
            have = set(texts[m].index)
            if not partial and not keep <= have:
                sys.exit(f"{m}: {len(keep - have)} test studies not generated yet.")
            keep &= have
    test = test[test["study_id"].isin(keep)].reset_index(drop=True)
    texts = {k: v.reindex(test["study_id"]).fillna("") for k, v in texts.items()}
    return test, texts


def load_labels(name: str, study_ids: pd.Series) -> pd.DataFrame:
    lab = pd.read_csv(C.OUTPUT_DIR / "labels" / f"{name}.csv.gz").drop_duplicates("study_id").set_index("study_id")
    missing = set(study_ids) - set(lab.index)
    if missing:
        sys.exit(f"labels/{name}: {len(missing)} studies unlabelled. Run label_reports.py.")
    return lab.reindex(study_ids)[C.CHEXPERT_LABELS].reset_index(drop=True)


def load_radiologist(study_ids: pd.Series) -> pd.DataFrame | None:
    if not C.RADIOLOGIST_FILE.is_file():
        return None
    rad = pd.read_csv(C.RADIOLOGIST_FILE)
    rad.columns = [c.strip() for c in rad.columns]
    cols = {c.lower(): c for c in rad.columns}
    if "airspace opacity" in cols and "lung opacity" not in cols:    # radiologist file's name for this label
        cols["lung opacity"] = cols["airspace opacity"]
    rad = rad.rename(columns={cols[l.lower()]: l for l in C.CHEXPERT_LABELS if l.lower() in cols})
    absent = [l for l in C.CHEXPERT_LABELS if l not in rad.columns]
    if absent:
        print(f"Radiologist file lacks {absent}; labeller validation skipped. Columns: {list(cols.values())}")
        return None
    return rad.drop_duplicates("study_id").set_index("study_id").reindex(study_ids)[C.CHEXPERT_LABELS]


def radiologist_block(rad: pd.DataFrame, ref_lab: pd.DataFrame, gens: dict, sources: list[str]) -> dict:
    """CheXbert against the radiologist labels, and the sources scored against them (PROTOCOL section 4)."""
    have = rad.notna().any(axis=1).to_numpy()
    out = {"n_studies": int(have.sum())}
    if have.sum():
        from sklearn.metrics import cohen_kappa_score
        rr, cb = rad[have].reset_index(drop=True), ref_lab[have].reset_index(drop=True)
        agree = M.ce_scores(cb, rr)
        out["chexbert_vs_radiologist"] = {
            "micro_f1": round(agree["f1"], 4), "micro_precision": round(agree["precision"], 4),
            "micro_recall": round(agree["recall"], 4),
            "per_label": {l: {"f1": round(agree["per_label"][l]["f1"], 4),
                              "kappa": round(float(cohen_kappa_score(M.positive(rr, [l])[:, 0],
                                                                     M.positive(cb, [l])[:, 0])), 4),
                              "radiologist_positive": small(agree["per_label"][l]["support"])}
                          for l in C.CHEXPERT_LABELS}}
        out["models_vs_radiologist"] = {}
        for s in sources:
            g = gens[s][have].reset_index(drop=True)
            ce, sf = M.ce_scores(g, rr), M.safety_scores(g, rr)
            out["models_vs_radiologist"][s] = {
                **{f"CE_{k}": round(ce[k], 4) for k in CE_KEYS}, **{k: round(sf[k], 4) for k in SAFETY_KEYS}}
    return out


# ---------------------------------------------------------------------------
# Per-study NLP scores
# ---------------------------------------------------------------------------
def nlp_per_study(hyps: list[str], refs: list[str], radgraph) -> dict[str, np.ndarray]:
    from pycocoevalcap.cider.cider import Cider
    from meteor_local import Meteor
    from pycocoevalcap.rouge.rouge import Rouge
    gts = {i: [r] for i, r in enumerate(refs)}
    res = {i: [h if h.strip() else "."] for i, h in enumerate(hyps)}
    out = {"bleu_stats": np.stack([M.bleu_stats(h, r) for h, r in zip(hyps, refs)]),
           "sent_bleu4": np.array([M.sentence_bleu4(h, r) for h, r in zip(hyps, refs)])}
    out["ROUGE_L"] = np.asarray(Rouge().compute_score(gts, res)[1], dtype=float)
    out["CIDEr"] = np.asarray(Cider().compute_score(gts, res)[1], dtype=float)
    meteor = Meteor()
    out["METEOR"] = np.asarray(meteor.compute_score(gts, res)[1], dtype=float)
    meteor.close()
    if radgraph is not None:
        out["RadGraph_F1"] = np.asarray(radgraph(hyps=hyps, refs=refs)[1], dtype=float)
    return out


def summary_stats(nlp: dict, gen: pd.DataFrame, ref: pd.DataFrame, idx: np.ndarray) -> np.ndarray:
    """All headline numbers for one bootstrap resample, in the order of headline_keys()."""
    vals = M.corpus_bleu(nlp["bleu_stats"][idx])
    for k in ("METEOR", "ROUGE_L", "CIDEr", "RadGraph_F1"):
        vals.append(float(nlp[k][idx].mean()) if k in nlp else np.nan)
    g, r = gen.iloc[idx], ref.iloc[idx]
    ce = M.ce_scores(g, r)
    vals += [ce[k] for k in CE_KEYS]
    s = M.safety_scores(g, r)
    vals += [s[k] for k in SAFETY_KEYS]
    return np.array(vals, dtype=float)


def headline_keys() -> list[str]:
    return NLP_KEYS + [f"CE_{k}" for k in CE_KEYS] + SAFETY_KEYS


def score_source(nlp, gen, ref, groups, n_boot) -> dict:
    full = summary_stats(nlp, gen, ref, np.arange(len(ref)))
    boot = M.cluster_bootstrap(groups, lambda i: summary_stats(nlp, gen, ref, i), n_boot=n_boot)
    out = {}
    for j, k in enumerate(headline_keys()):
        if np.isnan(full[j]):
            continue
        lo, hi = M.ci(boot[:, j])
        out[k] = {"value": round(float(full[j]), 4), "ci": [round(lo, 4), round(hi, 4)]}
    return out, boot


# ---------------------------------------------------------------------------
def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-radgraph", action="store_true")
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--n-boot", type=int, default=C.N_BOOT)
    args = ap.parse_args(argv)
    if C.JAVA_HOME:
        os.environ["PATH"] = str(C.JAVA_HOME / "bin") + os.pathsep + os.environ["PATH"]

    test, texts = load_texts(args.partial)
    sids, groups = test["study_id"], test["subject_id"].to_numpy()
    sources = [s for s in C.MAIN_MODELS + C.BASELINES if s in texts]
    ref_lab = load_labels("reference", sids)
    refs = [clean_report_mimic_cxr(t) for t in test["findings"]]
    radgraph = None
    if not args.no_radgraph:
        from radgraph import F1RadGraph
        radgraph = F1RadGraph(reward_level="partial", model_type="radgraph")

    R: dict = {"n_studies": len(test), "n_patients": int(test["subject_id"].nunique()),
               "n_boot": args.n_boot, "partial": args.partial, "sources": {}, "comparisons": {}}
    per_study, boots, gens = {}, {}, {}
    for s in sources:
        hyps = [clean_report_mimic_cxr(t) if t else "" for t in texts[s]]
        nlp = nlp_per_study(hyps, refs, radgraph)
        gen = load_labels(s, sids)
        gens[s] = gen
        headline, boots[s] = score_source(nlp, gen, ref_lab, groups, args.n_boot)
        ce, safety = M.ce_scores(gen, ref_lab), M.safety_scores(gen, ref_lab)
        ce_unc = M.ce_scores(gen, ref_lab, uncertain_positive=True)
        words = np.array([len(t.split()) for t in texts[s]])
        h_unc = M.hallucination_matrix(gen, ref_lab, uncertain_positive=True)
        boot_unc = M.cluster_bootstrap(groups, lambda i: h_unc[i].any(1).mean(), n_boot=args.n_boot)
        unc = gen[C.FINDING_LABELS].to_numpy(dtype=float) == -1
        uncertain = {"hallucination_rate": {"value": round(float(h_unc.any(1).mean()), 4),
                                            "ci": [round(x, 4) for x in M.ci(boot_unc)]},
                     "hallucinations_per_100": round(float(100 * h_unc.sum() / len(h_unc)), 4),
                     "share_with_uncertain_finding": round(float(unc.any(1).mean()), 4),
                     "uncertain_labels_per_100": round(float(100 * unc.sum() / len(unc)), 4)}
        R["sources"][s] = {
            "name": C.MODEL_NAMES.get(s, s), "headline": headline,
            "ce_uncertain_positive": {k: round(ce_unc[k], 4) for k in CE_KEYS},
            "hallucination_uncertain_positive": uncertain,
            "per_label": {l: {"precision": round(v["precision"], 4), "recall": round(v["recall"], 4),
                              "f1": round(v["f1"], 4), "reference_positive": small(v["support"]),
                              "generated_positive": small(v["predicted"])} for l, v in ce["per_label"].items()},
            "per_label_hallucinations": {l: small(n) for l, n in safety["per_label_hallucinations"].items()},
            "per_label_omissions": {l: small(n) for l, n in safety["per_label_omissions"].items()},
            "words_median": float(np.median(words)), "words_iqr": [float(np.percentile(words, 25)),
                                                                   float(np.percentile(words, 75))],
            "empty_outputs": small((words == 0).sum()),
        }
        per_study[s] = {"rouge": nlp["ROUGE_L"], "bleu4": nlp["sent_bleu4"], "ex_f1": M.example_f1(gen, ref_lab),
                        "halluc": M.hallucination_matrix(gen, ref_lab).any(1)}
        print(f"  {s}: scored", flush=True)
    R["reference_words_median"] = float(np.median([len(t.split()) for t in test["findings"]]))
    R["reference_normal_studies"] = small((ref_lab["No Finding"] == 1).sum())

    # ---- pre-specified paired comparisons (Holm over 3 pairs x 2 endpoints) -------------------------
    keys = headline_keys()
    jf, jh = keys.index("CE_f1"), keys.index("hallucination_rate")
    raw_p, comps = {}, {}
    mains = [m for m in C.MAIN_MODELS if m in sources]
    for a, b in combinations(mains, 2):
        for key, j in (("CE_f1", jf), ("hallucination_rate", jh)):
            d = boots[a][:, j] - boots[b][:, j]            # same seed -> same patient resamples (paired)
            point = R["sources"][a]["headline"][key]["value"] - R["sources"][b]["headline"][key]["value"]
            p_boot = M.bootstrap_p(d)
            name = f"{a}_vs_{b}:{key}"
            comps[name] = {"difference": round(point, 4), "ci": [round(x, 4) for x in M.ci(d)],
                           "p_bootstrap": round(p_boot, 6)}
            if key == "hallucination_rate":
                comps[name]["p_mcnemar"] = M.mcnemar_exact(per_study[a]["halluc"], per_study[b]["halluc"])
            raw_p[name] = p_boot                                   # v1.3: clustered bootstrap p for both
    for name, p in M.holm(raw_p).items():
        comps[name]["p_holm"] = round(p, 4)
        comps[name]["verdict"] = verdict(comps[name], p, C.SIMILAR_MARGIN[name.split(":")[1]])
    R["comparisons"] = comps

    # ---- discrepancy analysis -----------------------------------------------------------------------
    disc: dict = {"ranking": {}, "ranking_models": {}, "ranking_agreement": {}, "baseline_comparable": {},
                  "kendall_tau": {}, "study_level_spearman": {}, "fluent_but_unsafe": {}}
    for key in ["BLEU_4", "METEOR", "ROUGE_L", "CIDEr", "CE_f1", "hallucination_rate"]:
        vals = {s: R["sources"][s]["headline"][key]["value"] for s in sources}
        rev = key != "hallucination_rate"
        disc["ranking"][key] = sorted(vals, key=vals.get, reverse=rev)
        disc["ranking_models"][key] = [s for s in disc["ranking"][key] if s in C.MAIN_MODELS]
        disc["baseline_comparable"][key] = {
            f"{b}_vs_{m}": bool(abs(vals[b] - vals[m]) <= C.BASELINE_COMPARABLE * abs(vals[m]))
            for b in C.BASELINES if b in vals for m in mains_all(sources)}
    for a in ["BLEU_4", "METEOR", "ROUGE_L", "CIDEr"]:
        for b in ["CE_f1", "hallucination_rate"]:
            disc["ranking_agreement"][f"{a}_vs_{b}"] = agreement(disc["ranking_models"][a], disc["ranking_models"][b])
    ce_vals = [R["sources"][s]["headline"]["CE_f1"]["value"] for s in sources]
    for key in ["BLEU_4", "METEOR", "ROUGE_L", "CIDEr"]:
        tau, p = kendalltau([R["sources"][s]["headline"][key]["value"] for s in sources], ce_vals)
        disc["kendall_tau"][f"{key}_vs_CE_f1"] = {"tau": round(float(tau), 4), "p": round(float(p), 4),
                                                  "n_sources": len(sources)}
    for s in mains:
        ps = per_study[s]
        for key in ("bleu4", "rouge"):
            rho = spearmanr(ps[key], ps["ex_f1"]).statistic
            boot = M.cluster_bootstrap(groups, lambda i: spearmanr(ps[key][i], ps["ex_f1"][i]).statistic,
                                       n_boot=min(args.n_boot, 500))
            disc["study_level_spearman"][f"{s}:{key}_vs_example_f1"] = {
                "rho": round(float(rho), 4), "ci": [round(x, 4) for x in M.ci(boot)],
                "strength": next(w for t, w in C.RHO_BANDS if abs(rho) >= t)}
    pooled = np.concatenate([per_study[s]["rouge"] for s in mains])
    cut = float(np.quantile(pooled, 2 / 3))
    disc["rouge_top_tertile_cut"] = round(cut, 4)
    for s in mains:
        top = per_study[s]["rouge"] >= cut
        h = per_study[s]["halluc"]
        disc["fluent_but_unsafe"][s] = {
            "top_tertile_studies": small(top.sum()),
            "share_of_top_tertile_with_hallucination": round(float(h[top].mean()), 4) if top.any() else None,
            "share_of_all_studies_fluent_and_hallucinated": round(float((top & h).mean()), 4)}
    R["discrepancy"] = disc

    # ---- labeller validity against the radiologist labels --------------------------------------------
    rad = load_radiologist(sids)
    if rad is not None:
        R["radiologist"] = radiologist_block(rad, ref_lab, gens, sources)

    # ---- CNN-RNN seed variability and MedGemma quantisation sensitivity --------------------------------
    seeds = {}
    for name in ("cnn_rnn", "cnn_rnn_s43", "cnn_rnn_s44"):
        if name in texts and (C.OUTPUT_DIR / "labels" / f"{name}.csv.gz").is_file():
            hyps = [clean_report_mimic_cxr(t) if t else "" for t in texts[name]]
            g = load_labels(name, sids)
            st = np.stack([M.bleu_stats(h, r) for h, r in zip(hyps, refs)])
            seeds[name] = {"BLEU_4": M.corpus_bleu(st)[3], "CE_f1": M.ce_scores(g, ref_lab)["f1"],
                           "hallucination_rate": M.safety_scores(g, ref_lab)["hallucination_rate"]}
    if len(seeds) > 1:
        R["cnn_rnn_seeds"] = {k: {"mean": round(float(np.mean([v[k] for v in seeds.values()])), 4),
                                  "sd": round(float(np.std([v[k] for v in seeds.values()], ddof=1)), 4)}
                              for k in ("BLEU_4", "CE_f1", "hallucination_rate")} | {"n_seeds": len(seeds)}
    if "medgemma_q8" in texts and "medgemma" in texts:
        q8_ids = set(pd.read_csv(C.OUTPUT_DIR / "labels" / "medgemma_q8.csv.gz")["study_id"])
        sub = sids.isin(q8_ids).to_numpy()
        quant = {}
        for name in ("medgemma", "medgemma_q8"):
            g = load_labels(name, sids[sub])
            rl = ref_lab[sub].reset_index(drop=True)
            hyps = [clean_report_mimic_cxr(t) for t in texts[name][sub]]
            st = np.stack([M.bleu_stats(h, r) for h, r in zip(hyps, np.array(refs)[sub])])
            quant[name] = {"BLEU_4": round(M.corpus_bleu(st)[3], 4), "CE_f1": round(M.ce_scores(g, rl)["f1"], 4),
                           "hallucination_rate": round(M.safety_scores(g, rl)["hallucination_rate"], 4)}
        R["quantisation_sensitivity"] = {"n_studies": int(sub.sum()), **quant}

    # ---- MedGemma prompt (200 studies) and length (all studies) sensitivity, v1.3 --------------------
    for block, names in (("prompt_sensitivity", ["medgemma_p1", "medgemma_p2"]),
                         ("max_tokens_sensitivity", ["medgemma_mt100"])):
        have = [n for n in names if n in texts and (C.OUTPUT_DIR / "labels" / f"{n}.csv.gz").is_file()]
        if not have or "medgemma" not in texts:
            continue
        ids = set(sids)
        for n in have:
            ids &= set(pd.read_csv(C.OUTPUT_DIR / "labels" / f"{n}.csv.gz")["study_id"])
        sub = sids.isin(ids).to_numpy()
        rl = ref_lab[sub].reset_index(drop=True)
        out = {"n_studies": int(sub.sum())}
        for n in ["medgemma"] + have:
            g = load_labels(n, sids[sub])
            hyps = [clean_report_mimic_cxr(t) if t else "" for t in texts[n][sub]]
            st = np.stack([M.bleu_stats(h, r) for h, r in zip(hyps, np.array(refs)[sub])])
            sf = M.safety_scores(g, rl)
            out[n] = {"BLEU_4": round(M.corpus_bleu(st)[3], 4), "CE_f1": round(M.ce_scores(g, rl)["f1"], 4),
                      "hallucination_rate": round(sf["hallucination_rate"], 4),
                      "omission_rate": round(sf["omission_rate"], 4),
                      "words_median": float(np.median([len(t.split()) for t in texts[n][sub]]))}
        R[block] = out

    # ---- runtimes ---------------------------------------------------------------------------------------
    R["runtime"] = {f.stem.removeprefix("runtime_"): json.loads(f.read_text())
                    for f in C.OUTPUT_DIR.glob("runtime_*.json")}
    (C.OUTPUT_DIR / "results.json").write_text(json.dumps(R, indent=2))
    write_examples(test, texts, per_study, gens, ref_lab, mains)
    make_figures(R, per_study, mains, sources)
    print(f"Done: {C.OUTPUT_DIR / 'results.json'}")


def mains_all(sources: list[str]) -> list[str]:
    return [s for s in C.MAIN_MODELS if s in sources]


def verdict(comp: dict, p_holm: float, margin: float) -> str:
    """PROTOCOL v1.3 wording rules for one pre-specified comparison (a - b)."""
    if p_holm < C.ALPHA:
        return "higher" if comp["difference"] > 0 else "lower"
    lo, hi = comp["ci"]
    return "similar" if -margin <= lo and hi <= margin else "no significant difference"


def agreement(a: list[str], b: list[str]) -> str:
    if a == b:
        return "agree"
    return "broadly agree" if a[:1] == b[:1] else "disagree"


def write_examples(test, texts, per_study, gens, ref_lab, mains) -> None:
    """Rule-based qualitative examples (PROTOCOL section 5). Row-level: stays in OUTPUT_DIR."""
    ex = []
    ref_any = M.positive(ref_lab, C.FINDING_LABELS).any(1)
    for s in mains:
        ps, h = per_study[s], M.hallucination_matrix(gens[s], ref_lab)
        picks = {"fluent_hallucination": np.where(h.any(1), ps["rouge"], -1).argmax(),
                 "correct_abnormal": np.where(ref_any & (ps["ex_f1"] == 1), ps["rouge"], -1).argmax()}
        for kind, i in picks.items():
            ex.append({"model": s, "kind": kind, "study_id": int(test["study_id"][i]),
                       "image": str(C.TEST_IMAGE_ROOT / test["image_rel"][i]),
                       "reference": test["findings"][i], "generated": texts[s].iloc[i],
                       "rouge_l": round(float(ps["rouge"][i]), 4),
                       "hallucinated": [l for l, x in zip(C.FINDING_LABELS, h[i]) if x]})
    (C.OUTPUT_DIR / "qualitative_examples.json").write_text(json.dumps(ex, indent=2))


def make_figures(R, per_study, mains, sources) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir = C.OUTPUT_DIR / "figures"
    fig_dir.mkdir(exist_ok=True)
    colors = {"cnn_rnn": "#4C72B0", "swinbert": "#DD8452", "medgemma": "#55A868", "template": "#8C8C8C",
              "random": "#B0B0B0"}

    # Fig A: NLP score vs clinical score per source (the thesis in one picture)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, ykey, ylab in ((axes[0], "CE_f1", "CE micro-F1 (14 obs.)"),
                           (axes[1], "hallucination_rate", "Hallucination rate (studies)")):
        for s in sources:
            h = R["sources"][s]["headline"]
            x, y = h["BLEU_4"], h[ykey]
            ax.errorbar(x["value"], y["value"], xerr=[[x["value"] - x["ci"][0]], [x["ci"][1] - x["value"]]],
                        yerr=[[y["value"] - y["ci"][0]], [y["ci"][1] - y["value"]]], fmt="o",
                        color=colors.get(s, "k"), capsize=3, label=C.MODEL_NAMES.get(s, s))
        ax.set_xlabel("BLEU-4")
        ax.set_ylabel(ylab)
        ax.grid(alpha=.3)
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_nlp_vs_clinical.png", dpi=300)
    plt.close(fig)

    # Fig B: hallucinations per observation and model (counts, small cells hidden)
    labs = C.FINDING_LABELS
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.8 / len(mains)
    for k, s in enumerate(mains):
        v = [R["sources"][s]["per_label_hallucinations"][l] for l in labs]
        v = [0 if isinstance(x, str) else x for x in v]
        ax.bar(np.arange(len(labs)) + k * w, v, w, label=C.MODEL_NAMES[s], color=colors[s])
    ax.set_xticks(np.arange(len(labs)) + w * (len(mains) - 1) / 2, labs, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Hallucinated findings (n)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_hallucination_by_label.png", dpi=300)
    plt.close(fig)

    # Fig C: study-level ROUGE-L vs example CE F1 (2-D histogram; no individual points)
    fig, axes = plt.subplots(1, len(mains), figsize=(3.3 * len(mains), 3.2), sharey=True)
    for ax, s in zip(np.atleast_1d(axes), mains):
        ax.hist2d(per_study[s]["rouge"], per_study[s]["ex_f1"], bins=[20, 10], range=[[0, 1], [0, 1]],
                  cmap="Blues", cmin=C.SMALL_CELL)
        ax.set_title(C.MODEL_NAMES[s], fontsize=9)
        ax.set_xlabel("ROUGE-L (study)")
    np.atleast_1d(axes)[0].set_ylabel("CE F1 (study)")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_study_level_discrepancy.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
