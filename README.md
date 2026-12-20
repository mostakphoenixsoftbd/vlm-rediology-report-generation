# vlm-cxr-benchmark

Code for the paper *Evaluating Vision-Language Models for Automated Radiology Report Generation and
Clinical Accuracy on the MIMIC-CXR Dataset* (Mostak Ahmed, University of Dhaka).

> Citation: see [CITATION.cff](CITATION.cff). Archived at Zenodo: [10.5281/zenodo.25311237](https://doi.org/10.5281/zenodo.25311237) (v1.0.0; concept DOI for all versions: [10.5281/zenodo.25311236](https://doi.org/10.5281/zenodo.25311236)).

This repository contains **code only**. It contains no MIMIC-CXR data, no generated reports, no
per-study labels and no model weights. To reproduce the results you must obtain MIMIC-CXR yourself
through PhysioNet (see [Data access](#data-access)).

## What the benchmark does

The study compares three ways of generating the FINDINGS section of a chest X-ray report on the
**official MIMIC-CXR test split**, using one frontal image per study:

| # | Model | Role |
| --- | --- | --- |
| M1 | CNN-RNN (Show, Attend and Tell; frozen DenseNet-121 from torchxrayvision + LSTM with attention) | traditional captioning model, trained here on train-split studies only |
| M2 | Swin-BERT, `IAMJB/chexpert-mimic-cxr-findings-baseline` (pinned revision) | specialised report generator |
| M3 | MedGemma-4B-it (GGUF Q4_K_M via llama.cpp) | large vision-language model, used off the shelf |

Two text-only reference baselines (a normal template and random train-report retrieval) show what
n-gram metrics reward without looking at the image.

Every output is scored with

- **NLP metrics**: BLEU-1 to 4, METEOR, ROUGE-L, CIDEr (pycocoevalcap) and RadGraph F1;
- **clinical efficacy**: CheXbert labels for 14 CheXpert observations; micro/macro F1;
- **safety**: study-level hallucination rate (an observation positive in the generated report but
  negative or blank in the reference), omission rate, false alarms in normal studies;
- **labeler validity** against the radiologist-labelled test subset;
- **statistics**: patient-clustered bootstrap CIs, paired comparisons with Holm adjustment, and the
  discrepancy analysis between NLP and clinical rankings.

The complete, pre-specified design (including its change log) is in [PROTOCOL.md](PROTOCOL.md). All
settings are in [`pipeline/config.py`](pipeline/config.py) and follow the protocol.

**MedGemma caveat.** MedGemma's developers trained it on MIMIC-CXR without naming the split, so overlap
with the test split cannot be excluded. Its results are "off the shelf", not "zero-shot".

## Data access

MIMIC-CXR is a credentialed dataset. You need your own PhysioNet account with credentialing,
the required human-subjects training and signed data use agreements for:

- **MIMIC-CXR** v2.1.0 (free-text reports): <https://physionet.org/content/mimic-cxr/2.1.0/>
- **MIMIC-CXR-JPG** v2.1.0 (JPG images, metadata, official split, CheXpert labels, radiologist test
  labels): <https://physionet.org/content/mimic-cxr-jpg/2.1.0/>

Under the PhysioNet licence you must not share the data, and you must not send it (reports, images,
IDs, or reports generated from the images) to online services, including AI chat assistants. The
scripts print counts only; row-level outputs stay in `OUTPUT_DIR`, which should be outside this
repository. `share_results.py` copies only aggregate files and refuses files with ID-like content.

What the scripts need on disk (paths are set by environment variables, see below):

| Item | Where | How |
| --- | --- | --- |
| MIMIC-CXR reports, unzipped (`files/pXX/pSUBJECT/sSTUDY.txt`) | `VLM_MIMIC_CXR_ROOT` | download yourself from PhysioNet |
| MIMIC-CXR-JPG `metadata`, `split`, `chexpert`, `test-set-labeled` tables | `VLM_MIMIC_CXR_JPG_ROOT` | `metadata`: download yourself; the other three: `python fetch_files.py --tables` |
| Train-split frontal JPGs for CNN-RNN training | `VLM_MIMIC_CXR_JPG_ROOT/files/...` | download yourself (the paper used the train-split JPGs already on the author's disk; the count is in `testset_summary.json`) |
| Test-split frontal JPGs | `VLM_TEST_IMAGE_DIR` | `python fetch_files.py --images` (asks for your PhysioNet password; never stored) |

## Models and tools to install

| Item | Where (default under `VLM_MODELS_DIR`) | Source |
| --- | --- | --- |
| Swin-BERT | Hugging Face cache (`HF_HOME`) | downloaded automatically at the pinned revision |
| DenseNet-121 `densenet121-res224-chex` | torchxrayvision cache | downloaded automatically |
| RadGraph | radgraph package cache | downloaded automatically |
| CheXbert weights `chexbert.pth` | `scorers/chexbert.pth` | Hugging Face `StanfordAIMI/RRG_scorers` (check its terms) |
| MedGemma-4B-it GGUF: `medgemma-4b-it-Q4_K_M.gguf`, `medgemma-4b-it-Q8_0.gguf`, `mmproj-F16.gguf` | `medgemma/` | Hugging Face `unsloth/medgemma-4b-it-GGUF`; the MedGemma / Health AI Developer Foundations terms apply |
| llama.cpp server, build b11887 | `llama.cpp/llama-server(.exe)` or `VLM_LLAMA_SERVER` | <https://github.com/ggml-org/llama.cpp/releases> |
| Java 17 runtime (for METEOR) | `jre/jdk-*`, else `java` on PATH | any OpenJDK 17 |

METEOR 1.5 cannot find its data in a path that contains spaces; `meteor_local.py` copies it to
`VLM_METEOR_DIR`, which must not contain spaces.

## Configuration

All paths are in `pipeline/config.py`. Each can be overridden with an environment variable; the
defaults are the author's Windows paths, so set at least the first three:

| Variable | Meaning | Default |
| --- | --- | --- |
| `VLM_PHYSIONET_DIR` | parent folder of the data below | author's data drive |
| `VLM_OUTPUT_DIR` | row-level outputs (never share) | `$VLM_PHYSIONET_DIR/vlm_outputs` |
| `VLM_MODELS_DIR` | weights and tools | author's models folder |
| `VLM_MIMIC_CXR_ROOT` | MIMIC-CXR 2.1.0 | `$VLM_PHYSIONET_DIR/mimic-cxr/2.1.0` |
| `VLM_MIMIC_CXR_JPG_ROOT` | MIMIC-CXR-JPG 2.1.0 | `$VLM_PHYSIONET_DIR/mimic-cxr-jpg/2.1.0` |
| `VLM_TEST_IMAGE_DIR` | stored test images | `$VLM_PHYSIONET_DIR/vlm_test_images` |
| `VLM_LLAMA_SERVER` | llama-server executable | `$VLM_MODELS_DIR/llama.cpp/llama-server.exe` |
| `VLM_METEOR_DIR` | METEOR copy (no spaces) | `$VLM_MODELS_DIR/meteor` |
| `VLM_SHARE_DIR` | aggregate outputs | `pipeline_share/` in the repository root |
| `HF_HOME` | Hugging Face cache | author's cache folder |

## Installation

Python 3.11, CPU only.

```bash
cd pipeline
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r ../requirements.txt
```

`transformers` must stay below version 5.

## Run order

Run every command from `pipeline/`.

**0. Checks (no MIMIC data needed)**

| Command | What it shows | Time |
| --- | --- | --- |
| `python -m pytest tests -q` | section parser, R2Gen cleaning/tokenizer, BLEU = pycocoevalcap, clinical-efficacy and hallucination definitions, Holm, bootstrap, CNN-RNN decoder | < 1 min |
| `python tests/e2e_synthetic.py` | evaluate -> share_results -> make_tables -> make_result_figures on synthetic data | ~10 min |

**1. Data**

| Step | Command | Output |
| --- | --- | --- |
| 1a | `python fetch_files.py --tables` | split, CheXpert and radiologist-label tables |
| 1b | `python build_testset.py` | test set, train reports, CNN-RNN training list, baselines, `testset_summary.json`; stops with `LEAKAGE CHECK FAILED` if a test patient is in a training set |
| 1c | `python fetch_files.py --images` | one frontal JPG per test study (resumable; `--dry-run` shows the count) |

**2. Models**

| Step | Command | Notes |
| --- | --- | --- |
| 2a | `python run_cnn_rnn.py --features` | frozen DenseNet-121 features for train and test |
| 2b | `python run_cnn_rnn.py` | trains seeds 42, 43, 44 and generates (or `--train-only`, then `--generate-only`); resumes after a crash |
| 2c | `python run_swinbert.py` | M2; resumable; trial: `--limit 16` |
| 2d | `python run_medgemma.py` | M3; the long step on a CPU; resumable; trial: `--limit 3` |
| 2e | `python run_medgemma.py --quant q8` | 200-study quantisation sensitivity |
| (2b-2e) | `bash run_generation_queue.sh` | runs 2b, 2d and 2e in sequence with retries (Windows + Git Bash) |

`run_r2gen.py` is kept for the record: protocol v1.2 replaced R2Gen with Swin-BERT after its vocabulary
check failed (see PROTOCOL.md). Its `--vocab-only` check needs the R2Gen code and checkpoint, which are
not part of this repository.

**3. Labels, metrics, outputs**

| Step | Command | Output |
| --- | --- | --- |
| 3a | `python label_reports.py` | CheXbert labels for reference, baselines and every generation |
| 3b | `python evaluate.py` | `results.json`, figures and a local-only `qualitative_examples.json` (contains report text: do not share) |
| 3c | `python share_results.py` | copies aggregate files to `pipeline_share/` |
| 3d | `python make_tables.py` | `manuscript/tables/*.md` |
| 3e | `python figures/make_result_figures.py` | Figures 4-6 in `manuscript/figures/` |
| 3f | `python check_numbers.py <manuscript files>` | checks every number in a manuscript against `pipeline_share/` |

Schematic figures (no MIMIC data): `python figures/make_fig2_models.py`,
`python figures/make_fig3_evaluation.py`; `python figures/make_fig1_overview.py` needs
`pipeline_share/testset_summary.json` from step 1b/3c.

## How the outputs map to the paper

| Paper | Produced by | File |
| --- | --- | --- |
| Figure 1 (study overview and flow) | `figures/make_fig1_overview.py` | `fig1_study_overview` |
| Figure 2 (model architectures) | `figures/make_fig2_models.py` | `fig2_model_architectures` |
| Figure 3 (evaluation framework) | `figures/make_fig3_evaluation.py` | `fig3_evaluation_framework` |
| Figure 4 (NLP vs clinical metrics) | `figures/make_result_figures.py` | `fig4_nlp_vs_clinical` |
| Figure 5 (hallucination by observation) | `figures/make_result_figures.py` | `fig5_hallucination_by_observation` |
| Figure 6 (rank discordance) | `figures/make_result_figures.py` | `fig6_rank_discordance` |
| Table 2 (main results) | `make_tables.py` | `table2_main.md` |
| Table 3 (pairwise comparisons) | `make_tables.py` | `table3_comparisons.md` |
| Table 4 (hallucination by observation) | `make_tables.py` | `table4_hallucination_by_observation.md` |
| Table 5 (NLP vs clinical discrepancy) | `make_tables.py` | `table5_discrepancy.md` |
| Table 6 (labeller validity) | `make_tables.py` | `table6_labeller_validity.md` |
| Table S1 (study flow) | `make_tables.py` | `table1b_study_flow.md` |
| Table S2 (secondary metrics) | `make_tables.py` | `tableS1_secondary_metrics.md` |
| Table S3 (per-observation precision, recall, F1) | `make_tables.py` | `tableS3_per_observation.md` |
| Table S4 (safety measures) | `make_tables.py` | `tableS2_safety.md` |
| Table S5 (uncertain counted as positive) | `make_tables.py` | `tableS5_uncertain_positive.md` |
| Table S6 (sensitivity analyses) | `make_tables.py` | `tableS3_sensitivity.md` |
| Table S7 (empty and truncated outputs) | `make_tables.py` | `tableS7_outputs.md` |

Table 1 (models compared) and Table 7 (published results from the literature) are written by hand in the
paper and are not produced by the code. File names starting with `tableS` do not follow the supplement
numbering; the table above gives the mapping.

Every number in the tables comes from `pipeline_share/results.json` and
`pipeline_share/testset_summary.json`. MedGemma runs greedy decoding, Swin-BERT beam search without
sampling, and the CNN-RNN is reported for seed 42 with seeds 43 and 44 giving run-to-run SD; small
numerical differences can still occur across hardware, library versions and llama.cpp builds.

## Files not distributed

`pipeline/label_reports.py` (CheXbert labelling) and `pipeline/r2gen_text.py` (R2Gen text cleaning) are
not included in this repository: they adapt code whose licence does not allow redistribution (see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). The steps that call them (`label_reports.py`, and
`evaluate.py`, `run_cnn_rnn.py` through the text-cleaning import) therefore need those files; obtain CheXbert
and R2Gen from their original repositories and follow their licences. The other scripts, the protocol and
the tests are provided as they were used.

## Hardware and runtime

The paper's results were produced on Windows 11, CPU only (Intel i7-1165G7, 4 cores, 16 GB RAM), no
GPU. Approximate times on that machine: Swin-BERT ~8 s per image (~4.5 h for the test set);
MedGemma-4B Q4_K_M several days for the test set;
the synthetic end-to-end test ~10 min. Generation steps are run one at a time (16 GB RAM). The code is
CPU-only by design; `run_generation_queue.sh` and the llama.cpp path default assume Windows.

## Licence

Code: MIT, see [LICENSE](LICENSE). Third-party code, models and data keep their
own licences, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
