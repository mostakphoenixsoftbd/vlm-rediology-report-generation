"""End-to-end dry run of the scoring half of the pipeline on SYNTHETIC data (no MIMIC data involved).

    python tests\\e2e_synthetic.py [--keep]

Builds a fake OUTPUT_DIR in a temporary folder (made-up studies, template sentences, random CheXbert-
style labels), then runs evaluate.py (no RadGraph, 50 resamples), share_results.py and make_tables.py
against it, and checks that results.json has every key the manuscript placeholders use. Exit code 0 =
the downstream pipeline works end to end. Takes a few minutes (METEOR starts a Java process).
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

SENTENCES = {
    "Cardiomegaly": "the heart is enlarged .",
    "Pleural Effusion": "there is a small right pleural effusion .",
    "Edema": "mild pulmonary edema is present .",
    "Atelectasis": "bibasilar atelectasis is seen .",
    "Consolidation": "focal consolidation in the left lower lobe .",
    "Pneumothorax": "small apical pneumothorax .",
    "Support Devices": "an endotracheal tube is in place .",
}
NORMAL = "the lungs are clear . no pleural effusion or pneumothorax . heart size is normal ."


def fake_report(lab: pd.Series) -> str:
    parts = [s for l, s in SENTENCES.items() if lab[l] == 1]
    return " ".join(parts) if parts else NORMAL


def fake_labels(rng, n: int, base: pd.DataFrame | None = None, flip: float = 0.0) -> pd.DataFrame:
    if base is None:
        df = pd.DataFrame({l: rng.choice([1.0, 0.0, -1.0, np.nan], n, p=[.15, .25, .05, .55])
                           for l in C.CHEXPERT_LABELS})
    else:
        df = base.copy()
        for l in C.FINDING_LABELS:
            m = rng.random(n) < flip
            df.loc[m, l] = rng.choice([1.0, np.nan, 0.0], m.sum(), p=[.4, .5, .1])
    df["No Finding"] = np.where((df[C.FINDING_LABELS] == 1).any(axis=1), np.nan, 1.0)
    return df


def build(root: Path, n: int = 240, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    out = root / "out"
    for d in ("generations", "labels"):
        (out / d).mkdir(parents=True)
    sid = np.arange(1, n + 1)
    subj = rng.integers(1, n // 2, n)
    ref_lab = fake_labels(rng, n)
    test = pd.DataFrame({"subject_id": subj, "study_id": sid, "dicom_id": [f"d{i}" for i in sid],
                         "ViewPosition": "PA", "findings": [fake_report(r) for _, r in ref_lab.iterrows()],
                         "impression": "", "image_rel": [f"files/x/{i}.jpg" for i in sid]})
    test.to_csv(out / "test_set.csv.gz", index=False)
    pd.DataFrame({"study_id": sid, "template": NORMAL,
                  "random": rng.choice(test["findings"].to_numpy(), n)}).to_csv(out / "baselines.csv.gz", index=False)
    ref_lab.assign(study_id=sid).to_csv(out / "labels" / "reference.csv.gz", index=False)

    def emit(name: str, lab: pd.DataFrame, ids=sid) -> None:
        lab = lab.reset_index(drop=True)
        with open(out / "generations" / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for i, s in enumerate(ids):
                f.write(json.dumps({"study_id": int(s), "text": fake_report(lab.iloc[i])}) + "\n")
        lab.assign(study_id=ids).to_csv(out / "labels" / f"{name}.csv.gz", index=False)

    for name, flip in (("cnn_rnn", .5), ("cnn_rnn_s43", .5), ("cnn_rnn_s44", .5), ("swinbert", .35), ("medgemma", .2)):
        emit(name, fake_labels(rng, n, ref_lab, flip))
    q8 = rng.choice(n, 50, replace=False)
    emit("medgemma_q8", fake_labels(rng, 50, ref_lab.iloc[q8].reset_index(drop=True), .25), sid[q8])
    for name in ("medgemma_p1", "medgemma_p2"):
        emit(name, fake_labels(rng, 50, ref_lab.iloc[q8].reset_index(drop=True), .3), sid[q8])
    emit("medgemma_mt100", fake_labels(rng, n, ref_lab, .22))
    for name in C.BASELINES:
        txt = pd.read_csv(out / "baselines.csv.gz")[name]
        lab = ref_lab.copy() if name == "random" else fake_labels(rng, n, ref_lab, 1.0)
        if name == "template":
            lab[C.FINDING_LABELS] = np.nan
            lab["No Finding"] = 1.0
        else:
            lab = lab.sample(frac=1, random_state=1).reset_index(drop=True)
        lab.assign(study_id=sid).to_csv(out / "labels" / f"{name}.csv.gz", index=False)
        del txt
    rad = fake_labels(rng, n, ref_lab, .1).assign(study_id=sid).iloc[:80]
    rad.rename(columns={"Lung Opacity": "Airspace Opacity"}).to_csv(root / "radiologist.csv", index=False)
    (out / "runtime_medgemma.json").write_text(json.dumps({"studies": n, "seconds_total": 1234}))


def main() -> int:
    keep = "--keep" in sys.argv
    root = Path(tempfile.mkdtemp(prefix="vlm_e2e_"))
    try:
        build(root)
        C.OUTPUT_DIR, C.SHARE_DIR = root / "out", root / "share"
        C.RADIOLOGIST_FILE = root / "radiologist.csv"
        import evaluate
        evaluate.main(["--no-radgraph", "--n-boot", "50"])
        import share_results
        rc = share_results.main([])
        if rc:
            print("FAIL: share_results refused a file")
            return 1
        R = json.loads((C.SHARE_DIR / "results.json").read_text())
        need = ["n_studies", "n_patients", "sources", "comparisons", "discrepancy", "radiologist",
                "cnn_rnn_seeds", "quantisation_sensitivity", "prompt_sensitivity", "max_tokens_sensitivity",
                "runtime"]
        missing = [k for k in need if k not in R]
        for s in C.MAIN_MODELS + C.BASELINES:
            h = R["sources"][s]["headline"]
            missing += [f"{s}.{k}" for k in ("BLEU_4", "ROUGE_L", "METEOR", "CE_precision", "CE_recall",
                                             "CE_f1", "hallucination_rate") if k not in h]
        if missing:
            print("FAIL: missing keys", missing)
            return 1
        bad = [k for k, v in R["discrepancy"]["ranking_models"].items() if set(v) - set(C.MAIN_MODELS)]
        if bad or any("verdict" not in c for c in R["comparisons"].values()):
            print("FAIL: v1.3 keys", bad)
            return 1
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figures"))
        import make_tables
        make_tables.main(["--share-dir", str(C.SHARE_DIR), "--out-dir", str(root / "tables")])
        import make_result_figures
        make_result_figures.main(["--share-dir", str(C.SHARE_DIR), "--out-dir", str(root / "figs")])
        print(f"PASS: end-to-end synthetic run OK ({R['n_studies']} studies, {len(R['comparisons'])} comparisons)")
        if keep:
            print(f"kept: {root}")
        return 0
    finally:
        if not keep:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
