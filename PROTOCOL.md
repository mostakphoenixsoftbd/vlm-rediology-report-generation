# Study protocol: benchmarking report-generation models on MIMIC-CXR

Working title: *Evaluating Vision-Language Models for Automated Radiology Report Generation and Clinical
Accuracy on the MIMIC-CXR Dataset.* Type: benchmarking and evaluation study (no new model).
Targets: BMC Medical Imaging (primary), Informatics in Medicine Unlocked, Journal of Imaging Informatics
in Medicine. Reporting checklist: CLAIM 2024 (Checklist for Artificial Intelligence in Medical Imaging).

This file is the pre-specified design. `pipeline/config.py` and the manuscript follow it. Change it only
deliberately; log the date and reason at the bottom and update the paper.

## 1. Data

| Source | Version | Used for |
| --- | --- | --- |
| MIMIC-CXR | 2.1.0 | free-text reports (`files/p1x/.../s<study>.txt`) = ground truth |
| MIMIC-CXR-JPG | 2.1.0 | JPG images, `metadata` (view position), `split` (official split), `chexpert` labels (train-set normal template only), `test-set-labeled` (radiologist labels) |

## 2. Evaluation set (decided 26 Oct 2026: full official test split, not a random sample)

- All studies in the **official MIMIC-CXR test split** (`split == "test"`). Published MIMIC-CXR models are
  trained on the official train split, so any other evaluation set would contain training images
  (contamination; for M2 and M3 the developers do not name the split, see section 3). Using the whole split instead of a random sample removes sampling variance and makes
  results comparable with published numbers.
- Reference text = the **FINDINGS** section (the convention of R2Gen and most report-generation
  benchmarks). Sections are parsed with a port adapted from MIT-LCP `mimic-cxr/txt/section_parser`. Studies
  without a findings section are excluded and counted.
- Image: one frontal image per study, PA preferred over AP; ties broken by earliest `StudyTime`, then
  `dicom_id`. Studies with no frontal image are excluded and counted.
- Test images are fetched at full resolution and stored with the shorter side at 1,024 px; each model
  applies its own preprocessing.

## 3. Models

| # | Model | Role | Weights | Inference |
| --- | --- | --- | --- | --- |
| M1 | CNN-RNN (Show, Attend and Tell) | traditional image captioning | trained here | beam 3, max 100 tokens |
| M2 | Swin-BERT (CheXpert Plus model zoo; replaced R2Gen in v1.2) | specialised report generator (Swin-V2 encoder + 2-layer BERT decoder) | `IAMJB/chexpert-mimic-cxr-findings-baseline`, revision `5bed2b5`, trained on MIMIC-CXR + CheXpert Plus findings | beam 2, max 128 word pieces (the model's generation config) |
| M3 | MedGemma-4B-it (Google, 2025) | large vision-language model, off the shelf (not fine-tuned here) | `unsloth/medgemma-4b-it-GGUF` Q4_K_M + mmproj F16, llama.cpp b11887 | greedy (temperature 0), max 300 tokens |

- **M1** encoder: DenseNet-121 `densenet121-res224-chex` (torchxrayvision; trained on CheXpert only,
  never on MIMIC), frozen, 7x7x1024 grid features from 224 px input. Decoder: 1-layer LSTM (hidden 512,
  word embedding 256) with soft attention. Vocabulary: R2Gen's tokenizer and cleaning, words seen >= 10
  times. Training data: train-split studies whose frontal JPG is already on disk (count reported); 5% of
  those patients held out for early stopping (validation loss, patience 3, max 30 epochs). Adam 4e-4,
  batch 64. Seeds 42, 43, 44; seed 42 is the primary model, the others give run-to-run SD.
- **M2** tokenizer: R2Gen requires the vocabulary of its training annotation. It is rebuilt from the
  train-split reports with R2Gen's own cleaning and threshold (10) under four candidate rules (per image
  or per study; findings only, or findings else impression); the first rule whose vocabulary size
  equals the checkpoint's embedding size (4,335 tokens) is used, otherwise the run stops. Decoding as
  published: beam 3 with trigram blocking. **Fallback** if it cannot be matched:
  `IAMJB/chexpert-mimic-cxr-findings-baseline` (Swin + BERT encoder-decoder, RRG24 baseline), recorded
  here as a protocol change. *Outcome (28 Oct 2026):* no rule matched (sizes 4,253 / 3,534 / 5,236 /
  4,410 vs 4,335), so the fallback is M2 (see change log v1.2).
- **M2 (fallback, used)**: Swin-BERT, `IAMJB/chexpert-mimic-cxr-findings-baseline` (MIT licence;
  Stanford-AIMI CheXpert Plus model zoo [Chambon et al. 2024]), pinned to revision
  `5bed2b551d7cadfe08f0757d29cc054dc1adb60d`. Preprocessing: the model's own `ViTImageProcessor`
  (224 x 224, ImageNet mean/std), grayscale JPG converted to RGB (the encoder config lists
  `image_size` 256; we follow the published processor). Architecture: Swin-V2 (embed 96, depths
  2-2-6-2, window 8, 768-d output) and a 2-layer BERT-generation decoder (hidden 768, 16 heads, cross-
  attention, WordPiece vocabulary 14,662); 61.3 M parameters. Decoding: beam search with 2 beams,
  max 128 word pieces, no sampling; the repo's `generation_config.json` gives `"beam_width": 2`, a key
  that transformers ignores, so beam search is set explicitly. The model zoo reports separate
  MIMIC-CXR validation and test results, which implies training on the train split, but the card does
  not name the split: reported as a limitation.
- **M3** prompt (fixed before any test output was seen):
  system "You are an expert radiologist."; user "<image> Describe the findings of this chest X-ray.
  Write only the FINDINGS section of a radiology report, in the style of a MIMIC-CXR report, as one
  paragraph. Do not write an impression." Post-processing: strip a leading "FINDINGS:" header; cut at
  any "IMPRESSION" header. Sensitivity: 200 random test studies (seed 42) also run at Q8_0 to measure the
  effect of 4-bit quantisation.
- **Reference baselines** (no image used; they show what n-gram metrics reward):
  B1 *normal template*: the most frequent cleaned findings text among train studies labelled
  `No Finding = 1` in the MIMIC-CXR-JPG CheXpert file, issued for every test study.
  B2 *random retrieval*: a random train-split findings text per test study (seed 42).

All inference runs locally on the author's computer. No image or report is sent to any online service.

## 4. Metrics

Both texts are lower-cased and cleaned with R2Gen's `clean_report_mimic_cxr` before NLP scoring.

**Natural-language metrics**: BLEU-1 to BLEU-4, METEOR, ROUGE-L, CIDEr (pycocoevalcap; METEOR needs the
portable JRE in `E:\vlm_models\jre`). Corpus-level, as in the literature.

**Clinical efficacy (CE)**: CheXbert (Smit et al. 2020; weights `StanfordAIMI/RRG_scorers/chexbert.pth`)
labels the 14 CheXpert observations in each generated and each reference findings text as positive,
negative, uncertain or blank.
- Primary CE metric: **micro-averaged F1 over the 14 observations, positive vs all other states**
  (the convention of Chen et al. 2020). Also micro precision and recall, macro-F1-14 and micro-F1-5
  (atelectasis, cardiomegaly, consolidation, edema, pleural effusion).
- Sensitivity: uncertain counted as positive.
- Secondary factuality metric: RadGraph F1 (partial reward; `radgraph` package 0.1.18, `model_type="radgraph"`), on the cleaned texts.

**Hallucination and omission** (13 observations = the 14 minus "No Finding"):
- A *hallucinated finding* is a (study, observation) pair labelled positive in the generated report and
  negative or blank in the reference. A reference "uncertain" is not counted as hallucination.
- **Primary safety endpoint: study-level hallucination rate** = % of studies with >= 1 hallucinated
  finding.
- Also: hallucinated findings per 100 studies; finding-level false discovery rate = FP / (TP + FP);
  false-alarm rate in normal studies = % of reference "No Finding" studies with >= 1 hallucinated
  finding; per-observation hallucination counts.
- *Omission*: reference positive, generated not positive. Study-level omission rate, defined the same
  way.

**Labeler validity** (the radiologist-labelled test subset, `mimic-cxr-2.1.0-test-set-labeled.csv`):
(i) agreement of CheXbert-on-reference with the radiologist labels (per-observation F1 and Cohen's
kappa); (ii) all CE and hallucination metrics recomputed with the radiologist labels as the reference.
Note: these labels were made from the full report, not only the findings section.

## 5. Statistics

- 95% CIs: 1,000-resample bootstrap clustered by patient (a patient can have several test studies),
  seed 42. Corpus BLEU is recomputed in every resample. METEOR, ROUGE-L, CIDEr and RadGraph F1 are
  means of per-study scores (CIDEr document frequencies fixed on the full test set). Study-level
  Spearman CIs use 500 resamples.
- Pre-specified primary comparisons: CE micro-F1 and hallucination rate, every pair of M1-M3.
  Paired bootstrap difference with CI. Holm adjustment across the 3 pairs x 2 endpoints of the
  paired patient-clustered bootstrap p (v1.3: two-sided, add-one form, 2 x (k + 1) / (B + 1), where k
  is the smaller count of resampled differences <= 0 or >= 0); the exact McNemar test for the paired
  hallucination indicator is supplementary (it ignores clustering by patient).
- **Discrepancy analysis** (the paper's core thesis):
  1. model ranking by each metric; Kendall tau between NLP and CE rankings (models + baselines);
  2. study-level Spearman correlation between sentence BLEU-4 / ROUGE-L and example-level CE F1, per
     model, with bootstrap CI;
  3. "fluent but unsafe" share: studies in the top tertile of ROUGE-L (tertiles over all model outputs
     pooled) with >= 1 hallucinated finding;
  4. baselines B1/B2 versus models on NLP vs CE metrics.
- Qualitative examples: selected by rule (per model, the highest-ROUGE-L study with >= 1 hallucination,
  and one correct abnormal study), written to a local file only; see section 6.

### Added in v1.3 (fixed before any result was read)

- **Uncertain-as-positive hallucination**: hallucination rate recomputed with a generated "uncertain"
  counted as positive (a reference "uncertain" still excluded), with the share of generated studies with
  at least one uncertain finding and uncertain labels per 100 studies, per source.
- **MedGemma prompt sensitivity** (200 Q8 test studies, Q4_K_M weights, same system prompt, decoding and
  post-processing; the section 3 prompt stays primary; both alternatives are reported):
  P1 "Describe the findings of this chest X-ray."
  P2 "Describe the findings of this chest X-ray, covering in turn the lungs, the pleura, the heart and
  mediastinum, the bones, and any lines or devices. Write only the FINDINGS section of a radiology
  report, as one paragraph. Do not write an impression."
- **MedGemma length sensitivity** (all test studies): the stored greedy output cut at its first 100 model
  tokens, then the section 3 post-processing; the number of outputs longer than 100 tokens is reported.
  Length limits remain unmatched across models (cleaned words, word pieces, model tokens).
- **Models-only ranking** (M1-M3) reported alongside the five-source ranking; statements about "the best
  model" use the models-only ranking.
- **Wording rules** (judgement values, not derived from data): significance = Holm-adjusted p < 0.05;
  "higher/lower" between models only if significant; "similar" if not significant and the whole 95% CI
  of the difference lies within +/-0.03 (CE F1) or +/-5 percentage points (hallucination rate), otherwise
  "no significant difference". Baseline vs model "comparable" = point estimates within 10% of the model's
  value (descriptive only; no significance or CI-overlap claims). |rho| < 0.10 "not", 0.10 to < 0.30
  "weakly", 0.30 to < 0.50 "moderately", >= 0.50 "strongly correlated" (point estimate). Rankings
  "agree" = same M1-M3 order; "broadly agree" = same first model only; otherwise "disagree". "Best" =
  highest point estimate among M1-M3; without a test (BLEU-4, ROUGE-L) write "highest point estimate".
- **Not done, reported as limitations**: CNN-RNN learning curve; blinded clinician audit of
  hallucination flags (no reader available at v1.3). If a credentialed clinician is engaged later, the
  audit samples 50 flagged and 25 unflagged findings per model (225 items, seed 42), read locally and
  blind to flag status, and is reported as added after results were known.

## 6. Data protection (PhysioNet DUA)

- Row-level outputs (IDs, generated reports, labels per study, images) go to
  `E:\physionet\vlm_outputs` only. `pipeline/share_results.py` copies aggregate files to
  `pipeline_share/`; Claude and co-authors read only `pipeline_share/`.
- Qualitative examples (images and report text) are generated locally and reviewed by the author on
  this computer. Whether they go into the paper is the author's decision under the PhysioNet license;
  they are never pasted into an AI chat.
- Model weights are downloaded; no data is uploaded.

## Change log

- 2026-10-26: protocol written (v1). Decisions by the author: full official test split (not a random
  5,000), models CNN-RNN + R2Gen + MedGemma-4B, PhysioNet files fetched by a password-prompt script.
- 2026-10-26 (v1.1, before any test data was fetched): wording aligned with the code (bootstrap of
  METEOR/ROUGE-L/CIDEr as per-study means; Spearman CIs 500 resamples; R2Gen vocabulary rules and
  trigram blocking; RadGraph model type; false-alarm rate counts hallucinated findings). MedGemma
  relabelled "off the shelf" instead of "zero-shot": its technical report (arXiv 2507.05201, Table 1)
  lists MIMIC-CXR (231,483 examples) in its training data without naming the split, so overlap with
  the test split cannot be excluded; reported as a limitation. R2Gen checkpoint verified: loads
  with strict=True, embedding size 4,335 + 1.
- 2026-10-28 (v1.2, after the test set was built and before any model output on test images existed):
  the R2Gen vocabulary check (`run_r2gen.py --vocab-only`) matched none of the four pre-registered
  rules, so R2Gen cannot be run faithfully. As pre-specified, M2 is replaced by the fallback
  `IAMJB/chexpert-mimic-cxr-findings-baseline` (Swin-BERT); decision confirmed by the author.
  Decoding fixed at beam 2 / max 128 word pieces from the model's own configuration. R2Gen's text
  cleaning is still used for NLP scoring and the CNN-RNN vocabulary (it does not depend on the R2Gen
  model). Test set as built: 3,269 test studies, 2,015 evaluated (279 patients); 0 patients shared
  with train.
- 2026-12-03 (v1.3, after generation and sealed scoring of 10 Nov, **before results.json was read or
  shared**): decisions by the author on manuscript/decision_brief_2026-11-10.md. Added the analyses and
  wording rules in section 5; Holm now uses the patient-clustered bootstrap p for both endpoints (McNemar
  supplementary); journal target changed to Journal of Imaging (MDPI), invited submission. Code release:
  label_reports.py (CheXbert re-implementation) and r2gen_text.py (copied R2Gen cleaning) are omitted
  unless the rights holders agree; both stay in use unchanged for this study.
- 2026-12-04 (after results were read): code fix, no design change. evaluate.py skipped the pre-specified labeller-validity analysis because the radiologist label file does not carry a column named "Lung Opacity" (alias "Airspace Opacity" added). The block is added by pipeline/add_radiologist.py using evaluate.py's own function; no other result is recomputed. Counts on how post-processing treated MedGemma prompt outputs were added as a post hoc diagnostic.
- 2026-12-16 (after results were read): reporting decision, no analysis change. The pre-specified qualitative examples (former Table 7) are not reported, because report text derived from credentialed MIMIC-CXR data is not published. Stated in Methods ("Changes after the results were read").
