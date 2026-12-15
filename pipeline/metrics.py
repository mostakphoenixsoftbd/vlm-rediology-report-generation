"""Clinical-efficacy, hallucination and NLP metrics, and the patient-clustered bootstrap.

Label tables are DataFrames with the 14 CHEXPERT_LABELS as columns, one row per study, in the CheXpert
file convention: 1 positive, 0 negative, -1 uncertain, NaN not mentioned (PROTOCOL section 4).
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Callable

import numpy as np
import pandas as pd

import config as C


# ---------------------------------------------------------------------------
# Clinical efficacy
# ---------------------------------------------------------------------------
def positive(labels: pd.DataFrame, cols=None, uncertain_positive: bool = False) -> np.ndarray:
    v = labels[cols or C.CHEXPERT_LABELS].to_numpy(dtype=float)
    return (v == 1) | (uncertain_positive & (v == -1))


def prf(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def ce_scores(gen: pd.DataFrame, ref: pd.DataFrame, uncertain_positive: bool = False) -> dict:
    """Micro P/R/F1 over 14 observations (positive vs rest), macro-F1-14, micro-F1-5, per label."""
    g = positive(gen, uncertain_positive=uncertain_positive)
    r = positive(ref, uncertain_positive=uncertain_positive)
    tp, fp, fn = (g & r).sum(0), (g & ~r).sum(0), (~g & r).sum(0)
    out = dict(zip(("precision", "recall", "f1"), prf(tp.sum(), fp.sum(), fn.sum())))
    per = {lab: dict(zip(("precision", "recall", "f1"), prf(tp[i], fp[i], fn[i])), support=int(r[:, i].sum()),
                     predicted=int(g[:, i].sum()))
           for i, lab in enumerate(C.CHEXPERT_LABELS)}
    out["macro_f1"] = float(np.mean([per[l]["f1"] for l in C.CHEXPERT_LABELS]))
    five = [C.CHEXPERT_LABELS.index(l) for l in C.FIVE_LABELS]
    out["micro_f1_5"] = prf(tp[five].sum(), fp[five].sum(), fn[five].sum())[2]
    out["per_label"] = per
    return out


def example_f1(gen: pd.DataFrame, ref: pd.DataFrame) -> np.ndarray:
    """Per-study F1 between the positive sets of the 14 observations; 1.0 when both sets are empty."""
    g, r = positive(gen), positive(ref)
    tp = (g & r).sum(1)
    denom = g.sum(1) + r.sum(1)
    return np.where(denom == 0, 1.0, 2 * tp / np.maximum(denom, 1))


def hallucination_matrix(gen: pd.DataFrame, ref: pd.DataFrame, uncertain_positive: bool = False) -> np.ndarray:
    """(study, observation) pairs over the 13 findings: generated positive, reference negative or blank.
    A reference 'uncertain' is not a hallucination."""
    g = positive(gen, C.FINDING_LABELS, uncertain_positive)     # v1.3: optionally count generated uncertain
    rv = ref[C.FINDING_LABELS].to_numpy(dtype=float)
    return g & ((rv == 0) | np.isnan(rv))


def omission_matrix(gen: pd.DataFrame, ref: pd.DataFrame) -> np.ndarray:
    g = gen[C.FINDING_LABELS].to_numpy(dtype=float) == 1
    r = ref[C.FINDING_LABELS].to_numpy(dtype=float) == 1
    return r & ~g


def safety_scores(gen: pd.DataFrame, ref: pd.DataFrame) -> dict:
    h, o = hallucination_matrix(gen, ref), omission_matrix(gen, ref)
    g = gen[C.FINDING_LABELS].to_numpy(dtype=float) == 1
    r = ref[C.FINDING_LABELS].to_numpy(dtype=float) == 1
    tp = (g & r).sum()
    normal = ref["No Finding"].to_numpy(dtype=float) == 1
    return {
        "hallucination_rate": float(h.any(1).mean()),
        "hallucinations_per_100": float(100 * h.sum() / len(h)),
        "finding_fdr": float(h.sum() / (tp + h.sum())) if tp + h.sum() else 0.0,
        "omission_rate": float(o.any(1).mean()),
        "false_alarm_rate_normal": float(h[normal].any(1).mean()) if normal.any() else float("nan"),
        "n_normal_reference": int(normal.sum()),
        "per_label_hallucinations": {l: int(h[:, i].sum()) for i, l in enumerate(C.FINDING_LABELS)},
        "per_label_omissions": {l: int(o[:, i].sum()) for i, l in enumerate(C.FINDING_LABELS)},
    }


# ---------------------------------------------------------------------------
# BLEU from per-study n-gram statistics (equals pycocoevalcap's corpus BLEU for one reference;
# checked in tests/test_metrics.py). Storing the counts makes bootstrap resamples cheap.
# ---------------------------------------------------------------------------
def _ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def bleu_stats(hyp: str, ref: str, max_n: int = 4) -> np.ndarray:
    """[hyp_len, ref_len, match_1..4, total_1..4] for one study."""
    h, r = hyp.split(), ref.split()
    out = [len(h), len(r)]
    matches, totals = [], []
    for n in range(1, max_n + 1):
        hc, rc = _ngrams(h, n), _ngrams(r, n)
        matches.append(sum(min(c, rc[g]) for g, c in hc.items()))
        totals.append(max(len(h) - n + 1, 0))
    return np.array(out + matches + totals, dtype=float)


def corpus_bleu(stats: np.ndarray, max_n: int = 4) -> list[float]:
    """BLEU-1..max_n from summed stats, with pycocoevalcap's smoothing constants (tiny, ratio)."""
    s = stats.sum(0)
    hyp_len, ref_len = s[0], s[1]
    tiny, small = 1e-15, 1e-9
    ratio = (hyp_len + tiny) / (ref_len + small)
    out, logsum = [], 0.0
    for k in range(max_n):
        logsum += math.log((s[2 + k] + tiny) / (s[2 + max_n + k] + small))
        b = math.exp(logsum / (k + 1))
        if ratio < 1:
            b *= math.exp(1 - 1 / ratio)
        out.append(b)
    return out


def sentence_bleu4(hyp: str, ref: str) -> float:
    """Smoothed (add-one for n > 1, Lin & Och 2004) sentence BLEU-4 for study-level correlations."""
    st = bleu_stats(hyp, ref)
    hl, rl, m, t = st[0], st[1], st[2:6], st[6:10]
    if hl == 0:
        return 0.0
    logp = sum(math.log((m[k] + (k > 0)) / (t[k] + (k > 0))) if t[k] + (k > 0) and m[k] + (k > 0) else -1e9
               for k in range(4)) / 4
    bp = 1.0 if hl > rl else math.exp(1 - rl / hl)
    return float(bp * math.exp(logp)) if logp > -1e8 else 0.0


# ---------------------------------------------------------------------------
# Bootstrap clustered by patient
# ---------------------------------------------------------------------------
def cluster_bootstrap(groups: np.ndarray, stat: Callable[[np.ndarray], float | np.ndarray],
                      n_boot: int = C.N_BOOT, seed: int = C.SEED) -> np.ndarray:
    """Resample patients with replacement; stat(index array) -> value(s). Returns (n_boot, ...) array."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        out.append(stat(np.concatenate([members[k] for k in pick])))
    return np.asarray(out)


def ci(samples: np.ndarray, alpha: float = C.ALPHA) -> tuple[float, float]:
    lo, hi = np.nanpercentile(samples, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
    return float(lo), float(hi)


def bootstrap_p(diffs: np.ndarray) -> float:
    """Two-sided p from paired bootstrap differences, add-one form (PROTOCOL v1.3)."""
    k = min(int((diffs <= 0).sum()), int((diffs >= 0).sum()))
    return min(1.0, 2 * (k + 1) / (len(diffs) + 1))


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    keys = sorted(pvalues, key=pvalues.get)
    m, running, out = len(keys), 0.0, {}
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (m - i) * pvalues[k]))
        out[k] = running
    return out


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> float:
    """Exact two-sided McNemar p for paired binary indicators."""
    from scipy.stats import binomtest
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    return 1.0 if n01 + n10 == 0 else float(binomtest(n01, n01 + n10, 0.5).pvalue)
