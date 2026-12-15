"""Step 2: build the evaluation set, the CNN-RNN training set and the two text-only baselines.

    python build_testset.py

Needs (fetch_files.py --tables): metadata, split and CheXpert tables; the unzipped MIMIC-CXR reports.
Writes to OUTPUT_DIR (row-level; never shared):
    test_set.csv.gz       one row per test study: IDs, chosen frontal image, reference findings
    train_reports.csv.gz  every train-split study: IDs, image counts, findings, impression
    train_local.csv.gz    train studies whose frontal JPG is on disk (CNN-RNN training)
    baselines.csv.gz      B1 normal-template and B2 random-retrieval text per test study
Writes testset_summary.json (aggregate counts only; small cells as "<10").
Stops with LEAKAGE CHECK FAILED if a test patient appears in a training set.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
from r2gen_text import clean_report_mimic_cxr
from sections import split_sections


def report_path(subject_id: int, study_id: int) -> Path:
    s = str(int(subject_id))
    return C.MIMIC_CXR_ROOT / "files" / f"p{s[:2]}" / f"p{s}" / f"s{int(study_id)}.txt"


def image_relpath(subject_id: int, study_id: int, dicom_id: str) -> str:
    s = str(int(subject_id))
    return f"files/p{s[:2]}/p{s}/s{int(study_id)}/{dicom_id}.jpg"


def read_sections(row) -> tuple[str | None, str | None]:
    p = report_path(row.subject_id, row.study_id)
    if not p.is_file():
        return None, None
    sec = split_sections(p.read_text(encoding="utf-8", errors="replace"))
    return sec.get("findings"), sec.get("impression")


def add_sections(studies: pd.DataFrame) -> pd.DataFrame:
    with ThreadPoolExecutor(max_workers=8) as pool:
        out = list(pool.map(read_sections, studies.itertuples(index=False), chunksize=256))
    studies = studies.copy()
    studies["findings"] = [f for f, _ in out]
    studies["impression"] = [i for _, i in out]
    studies["report_found"] = [report_path(r.subject_id, r.study_id).is_file()
                               for r in studies.itertuples(index=False)]
    return studies


def choose_frontal(meta: pd.DataFrame) -> pd.DataFrame:
    """One frontal image per study: PA before AP, then earliest StudyTime, then dicom_id."""
    f = meta[meta["ViewPosition"].isin(C.FRONTAL_VIEWS)].copy()
    f["view_rank"] = f["ViewPosition"].map({v: i for i, v in enumerate(C.FRONTAL_VIEWS)})
    f = f.sort_values(["study_id", "view_rank", "StudyTime", "dicom_id"])
    return f.drop_duplicates("study_id")[["subject_id", "study_id", "dicom_id", "ViewPosition"]]


def small(n: int) -> int | str:
    return f"<{C.SMALL_CELL}" if 0 < n < C.SMALL_CELL else int(n)


def leakage_check(test_subjects: set, train_subjects: set, what: str) -> None:
    both = test_subjects & train_subjects
    if both:
        sys.exit(f"LEAKAGE CHECK FAILED: {len(both)} test patients also in {what}.")


def main() -> None:
    for f in (C.METADATA_FILE, C.SPLIT_FILE, C.CHEXPERT_FILE):
        if not f.is_file():
            sys.exit(f"{f} not found. Run: python fetch_files.py --tables")
    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(C.METADATA_FILE, dtype={"dicom_id": str})
    split = pd.read_csv(C.SPLIT_FILE, dtype={"dicom_id": str})
    meta = meta.merge(split[["dicom_id", "split"]], on="dicom_id", how="inner")
    summary: dict = {"images_by_split": {k: int(v) for k, v in meta["split"].value_counts().items()}}

    # Studies must not straddle splits; patients must not straddle train and test.
    per_study = meta.groupby("study_id")["split"].nunique()
    if (per_study > 1).any():
        sys.exit(f"LEAKAGE CHECK FAILED: {(per_study > 1).sum()} studies span more than one split.")
    subj = {s: set(d["subject_id"]) for s, d in meta.groupby("split")}
    summary["n_patients_in_train_and_test"] = len(subj.get("train", set()) & subj.get("test", set()))
    leakage_check(subj.get("test", set()), subj.get("train", set()), "the official train split")

    # ---- evaluation set ---------------------------------------------------------------------------
    test_meta = meta[meta["split"] == "test"]
    test_studies = test_meta[["subject_id", "study_id"]].drop_duplicates()
    flow = {"test_studies": len(test_studies), "test_patients": test_studies["subject_id"].nunique()}
    frontal = choose_frontal(test_meta)
    t = test_studies.merge(frontal, on=["subject_id", "study_id"], how="left")
    flow["excluded_no_frontal"] = int(t["dicom_id"].isna().sum())
    t = add_sections(t.dropna(subset=["dicom_id"]))
    flow["excluded_no_report_file"] = int((~t["report_found"]).sum())
    flow["excluded_no_findings"] = int((t["report_found"] & t["findings"].isna()).sum())
    t = t[t["findings"].notna()].copy()
    t["image_rel"] = [image_relpath(r.subject_id, r.study_id, r.dicom_id) for r in t.itertuples(index=False)]
    flow["evaluated_studies"] = len(t)
    flow["evaluated_patients"] = t["subject_id"].nunique()
    flow["evaluated_view"] = {k: small(v) for k, v in t["ViewPosition"].value_counts().items()}
    words = t["findings"].str.split().str.len()
    flow["reference_words"] = {"median": float(words.median()), "q1": float(words.quantile(.25)),
                               "q3": float(words.quantile(.75))}
    if C.RADIOLOGIST_FILE.is_file():
        rad = pd.read_csv(C.RADIOLOGIST_FILE)
        flow["radiologist_labelled_studies"] = int(rad["study_id"].nunique())
        flow["radiologist_labelled_in_eval_set"] = int(t["study_id"].isin(rad["study_id"]).sum())
    summary["test_flow"] = flow
    t.drop(columns=["report_found"]).to_csv(C.OUTPUT_DIR / "test_set.csv.gz", index=False)

    # ---- train reports (R2Gen vocabulary, baselines) ---------------------------------------------
    train_meta = meta[meta["split"] == "train"]
    tr = (train_meta.groupby(["subject_id", "study_id"]).size().rename("n_images").reset_index())
    tr = add_sections(tr)
    summary["train_studies"] = len(tr)
    summary["train_studies_with_findings"] = int(tr["findings"].notna().sum())
    tr.drop(columns=["report_found"]).to_csv(C.OUTPUT_DIR / "train_reports.csv.gz", index=False)

    # ---- CNN-RNN training set: train studies with a frontal JPG already on disk -------------------
    loc = choose_frontal(train_meta).merge(tr[["study_id", "findings"]], on="study_id")
    loc = loc[loc["findings"].notna()].copy()
    loc["image_rel"] = [image_relpath(r.subject_id, r.study_id, r.dicom_id) for r in loc.itertuples(index=False)]
    loc = loc[[(C.MIMIC_CXR_JPG_ROOT / p).is_file() for p in loc["image_rel"]]]
    leakage_check(set(t["subject_id"]), set(loc["subject_id"]), "the CNN-RNN training set")
    summary["cnn_rnn_train"] = {"studies": len(loc), "patients": loc["subject_id"].nunique()}
    loc.to_csv(C.OUTPUT_DIR / "train_local.csv.gz", index=False)

    # ---- text-only baselines --------------------------------------------------------------------
    chex = pd.read_csv(C.CHEXPERT_FILE)
    normal = tr.merge(chex[chex["No Finding"] == 1][["study_id"]], on="study_id")
    normal = normal[normal["findings"].notna()]
    cleaned = normal["findings"].map(clean_report_mimic_cxr)
    template_clean = cleaned.value_counts().index[0]
    template = normal.loc[cleaned == template_clean, "findings"].iloc[0]
    pool = tr.loc[tr["findings"].notna(), "findings"].to_numpy()
    rng = np.random.default_rng(C.SEED)
    b = t[["study_id"]].copy()
    b["template"] = template
    b["random"] = pool[rng.integers(0, len(pool), len(b))]
    b.to_csv(C.OUTPUT_DIR / "baselines.csv.gz", index=False)
    summary["template_share_of_normal_train_studies"] = round(float((cleaned == template_clean).mean()), 4)
    summary["template_words"] = len(template.split())

    (C.OUTPUT_DIR / "testset_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
