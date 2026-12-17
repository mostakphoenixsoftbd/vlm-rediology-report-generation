# Third-party notices

This repository's own code is under the licence in [LICENSE](LICENSE). The items below are third-party
code adapted here, or third-party software, models and data that the code uses but that are **not**
distributed in this repository. Each keeps its own licence and terms. Licences were checked on
2026-11-08 from the upstream repositories and package metadata.

## Code adapted in this repository

### `pipeline/r2gen_text.py` (from R2Gen)

`clean_report_mimic_cxr` and the vocabulary rule are copied from `modules/tokenizers.py` of R2Gen,
<https://github.com/cuhksz-nlp/R2Gen> (Chen Z, Song Y, Chang T-H, Wan X. Generating radiology reports
via memory-driven Transformer. EMNLP 2020. doi:10.18653/v1/2020.emnlp-main.112). The upstream
repository has **no licence file** as of 2026-11-08. Copyright remains with the R2Gen authors.
**This file is not distributed in this repository.** Users who need it should take the function from the R2Gen repository and follow its terms.

### `pipeline/sections.py` (adapted from MIT-LCP mimic-cxr)

The section-header pattern and the header normalisation follow `txt/section_parser.py` of
<https://github.com/MIT-LCP/mimic-cxr>, licensed under the MIT License:

```
MIT License

Copyright (c) 2019 MIT Laboratory for Computational Physiology

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### `pipeline/label_reports.py` (re-implementation of the CheXbert labeler)

The CheXbert model head and tokenisation are re-implemented from `src/models/bert_labeler.py` and
`src/label.py` of <https://github.com/stanfordmlgroup/CheXbert> (Smit A, Jain S, Rajpurkar P, et al.
EMNLP 2020. doi:10.18653/v1/2020.emnlp-main.117). CheXbert is distributed under the **Stanford Academic
Software License Agreement (Docket S20-295)**: internal academic non-commercial use; no redistribution
without written permission; programs based on the software are considered derivatives owned by
Stanford. Commercial licensing: <http://techfinder2.stanford.edu/technology_detail.php?ID=43869>.
The CheXbert weights are not included; users download `chexbert.pth` themselves.
**`pipeline/label_reports.py` is not distributed in this repository**, because the CheXbert licence does not allow redistribution without written permission.

### `pipeline/meteor_local.py`

Subclasses pycocoevalcap's METEOR wrapper (used unchanged, imported from the installed package).

## Software used but not distributed here

| Component | Licence | Notes |
| --- | --- | --- |
| pycocoevalcap (BLEU, ROUGE-L, CIDEr, METEOR wrapper) | BSD 2-Clause, Copyright (c) 2015 Xinlei Chen, Hao Fang, Tsung-Yi Lin, Ramakrishna Vedantam | installed from PyPI |
| METEOR 1.5 (`meteor-1.5.jar`, bundled inside pycocoevalcap) | GNU LGPL 2.1 (Denkowski & Lavie) | not redistributed here; copied locally at run time by `meteor_local.py` |
| torchxrayvision and its `densenet121-res224-chex` weights | Apache 2.0 (main library; baseline models vary) | downloaded at run time |
| transformers, tokenizers, huggingface_hub | Apache 2.0 | PyPI |
| radgraph (package) | MIT | the RadGraph model weights it downloads have their own terms |
| PyTorch, torchvision, NumPy, pandas, SciPy, scikit-learn, Matplotlib, Pillow, requests, OpenCV | BSD-style / Apache 2.0 / HPND (Pillow) | PyPI |
| llama.cpp (llama-server, build b11887) | MIT | installed separately by the user |
| R2Gen code and checkpoint (only for `run_r2gen.py`, not used since protocol v1.2) | no licence file upstream | not included |

## Models (not distributed here)

| Model | Licence / terms | Source |
| --- | --- | --- |
| Swin-BERT `IAMJB/chexpert-mimic-cxr-findings-baseline` | MIT (Hugging Face model card) | downloaded at a pinned revision |
| MedGemma-4B-it (GGUF conversion `unsloth/medgemma-4b-it-GGUF`) | Health AI Developer Foundations terms of use (Google) | downloaded by the user, who must accept the terms |
| CheXbert weights (`StanfordAIMI/RRG_scorers/chexbert.pth`) | see the Stanford licence above and the Hugging Face repository terms | downloaded by the user |

## Data (not distributed here)

MIMIC-CXR and MIMIC-CXR-JPG (PhysioNet) are available only under the PhysioNet Credentialed Health Data
License and data use agreement. This repository contains no MIMIC data, no report text, no identifiers
and no outputs derived from the images.
