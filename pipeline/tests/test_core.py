"""Tests on synthetic text and labels only (no MIMIC data)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config as C  # noqa: E402
import metrics as M  # noqa: E402
from r2gen_text import Tokenizer, build_vocab, clean_report_mimic_cxr  # noqa: E402
from sections import findings, split_sections  # noqa: E402

REPORT = """                                 FINAL REPORT
 EXAMINATION:  CHEST (PA AND LAT)

 INDICATION:  ___F with cough

 COMPARISON:  None.

 FINDINGS:

 The lungs are clear.  No pleural effusion
 or pneumothorax.  Heart size is normal.

 IMPRESSION:

 No acute cardiopulmonary process.
"""


def test_findings_section():
    sec = split_sections(REPORT)
    assert sec["findings"] == "The lungs are clear. No pleural effusion or pneumothorax. Heart size is normal."
    assert sec["impression"] == "No acute cardiopulmonary process."
    assert "indication" in sec


def test_combined_header_is_impression_and_no_findings():
    txt = " FINDINGS AND IMPRESSION:  Lungs clear.\n"
    assert findings(txt) is None
    assert split_sections(txt)["impression"] == "Lungs clear."


def test_report_without_headers():
    assert findings("Lungs are clear without effusion.") is None


def test_r2gen_cleaning_and_tokenizer():
    c = clean_report_mimic_cxr("The lungs are clear.  No effusion (small).\n1. Heart normal.")
    assert c == "the lungs are clear . no effusion small . heart normal ."
    vocab = build_vocab(["the lungs are clear."] * 3 + ["rare"], threshold=3)
    assert vocab == sorted(["the", "lungs", "are", "clear", ".", "<unk>"])
    tok = Tokenizer(vocab)
    ids = tok("the lungs are rare.")
    assert ids[0] == 0 and ids[-1] == 0 and tok.decode(ids[1:]) == "the lungs are <unk> ."


def test_bleu_matches_pycocoevalcap():
    pytest.importorskip("pycocoevalcap")
    from pycocoevalcap.bleu.bleu import Bleu
    hyps = ["the lungs are clear .", "small left pleural effusion . no pneumothorax .", "heart is enlarged ."]
    refs = ["the lungs are clear . no effusion .", "small left effusion . no pneumothorax .", "cardiomegaly ."]
    ref_score, _ = Bleu(4).compute_score({i: [r] for i, r in enumerate(refs)}, {i: [h] for i, h in enumerate(hyps)},
                                         verbose=0)
    ours = M.corpus_bleu(np.stack([M.bleu_stats(h, r) for h, r in zip(hyps, refs)]))
    assert np.allclose(ours, ref_score, atol=1e-9)


def labels(rows):
    df = pd.DataFrame(np.nan, index=range(len(rows)), columns=C.CHEXPERT_LABELS)
    for i, d in enumerate(rows):
        for k, v in d.items():
            df.loc[i, k] = v
    return df


def test_hallucination_and_omission_definitions():
    ref = labels([{"No Finding": 1}, {"Edema": 1}, {"Pneumonia": -1}, {"Pleural Effusion": 0}])
    gen = labels([{"Pneumothorax": 1}, {"Edema": 1, "Cardiomegaly": 1}, {"Pneumonia": 1}, {}])
    s = M.safety_scores(gen, ref)
    # study 0: hallucinated pneumothorax (blank in ref); study 1: hallucinated cardiomegaly;
    # study 2: reference uncertain -> not a hallucination; study 3: nothing generated.
    assert s["hallucination_rate"] == 0.5
    assert s["hallucinations_per_100"] == 50.0
    assert s["finding_fdr"] == pytest.approx(2 / 3)     # 1 TP (edema), 2 hallucinated
    assert s["omission_rate"] == 0.0
    assert s["false_alarm_rate_normal"] == 1.0 and s["n_normal_reference"] == 1
    assert s["per_label_hallucinations"]["Pneumothorax"] == 1


def test_ce_micro_and_example_f1():
    ref = labels([{"Edema": 1}, {"No Finding": 1}])
    gen = labels([{"Edema": 1, "Atelectasis": 1}, {"No Finding": 1}])
    ce = M.ce_scores(gen, ref)
    assert ce["precision"] == pytest.approx(2 / 3) and ce["recall"] == 1.0
    assert np.allclose(M.example_f1(gen, ref), [2 / 3, 1.0])
    assert M.example_f1(labels([{}]), labels([{}]))[0] == 1.0


def test_bootstrap_p_add_one():
    assert M.bootstrap_p(np.ones(999)) == pytest.approx(2 / 1000)
    assert M.bootstrap_p(np.array([-1.0, 1.0] * 50)) == 1.0


def test_holm_and_bootstrap():
    adj = M.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03) and adj["c"] == pytest.approx(0.06) and adj["b"] == pytest.approx(0.06)
    groups = np.array([1, 1, 2, 3, 3, 3])
    x = np.arange(6, dtype=float)
    boot = M.cluster_bootstrap(groups, lambda idx: x[idx].mean(), n_boot=50)
    assert boot.shape == (50,) and 0 <= boot.min() <= boot.max() <= 5


def test_cnn_rnn_decoder_learns_and_beams():
    import torch
    import run_cnn_rnn as R
    torch.manual_seed(0)
    tok = Tokenizer(build_vocab(["the heart is enlarged ."] * 12 + ["the lungs are clear ."] * 12, 10))
    seqs = R.encode(tok, ["the heart is enlarged ."] * 8 + ["the lungs are clear ."] * 8)
    feats = np.random.default_rng(0).standard_normal((16, 49, 1024)).astype(np.float16)
    feats[8:, :, :8] += 3                                      # make the two groups separable
    model = R.AttnDecoder(tok.get_vocab_size() + 1)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = None
    for _ in range(40):
        f, seq = next(R.batches(np.arange(16), seqs, feats, 16, False, np.random.default_rng(0)))
        loss, nll = R.loss_fn(model, f, seq)
        first = first if first is not None else nll.item()
        opt.zero_grad(); loss.backward(); opt.step()
    assert nll.item() < 0.5 * first
    model.eval()
    ids = model.beam(torch.from_numpy(feats[:1].astype(np.float32)), 3, C.MAX_TOKENS)
    assert 0 < len(ids) <= C.MAX_TOKENS and 0 not in ids
    assert tok.decode(ids) in {"the heart is enlarged .", "the lungs are clear ."}
