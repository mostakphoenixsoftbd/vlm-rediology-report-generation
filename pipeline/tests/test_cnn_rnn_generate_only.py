"""run_cnn_rnn.py --train-only then --generate-only, on SYNTHETIC data in a temp folder (no MIMIC data).

    python -m pytest tests\\test_cnn_rnn_generate_only.py -q      # ~1 min, 1 CPU thread
    python tests\\test_cnn_rnn_generate_only.py [--timing]         # same; --timing also times beam search
                                                                   # at the real model size (random weights)

Mirrors run_generation_queue.sh: train 3 seeds with resume-state files (as the real run does), simulate a
seed that finished in an earlier process (checkpoint re-saved from its .state.pt), then generate with the
saved checkpoints. Checks file names/format that evaluate.py and label_reports.py read, one line per test
study in test order, no empty reports, and that stdout carries counts only (no report text).
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
import run_cnn_rnn as R  # noqa: E402

# Made-up words that never occur in the code or in counts: if any shows up on stdout, report text leaked.
SENTS = ["zorbic lungs are quixly clear .", "the vantril heart is blemmed .", "frobious pleural effusion .",
         "no glimmox pneumothorax .", "a zentube is in place ."]
TINY = dict(embed_dim=16, hidden_dim=32, attn_dim=16, dropout=0.0, lr=1e-2, batch_size=16)
N_TR, N_TE = 80, 13
TIMING: dict = {}


def _report(rng) -> str:
    return " ".join(rng.choice(SENTS, rng.integers(2, 4), replace=False))


def _build(root: Path) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    (root / "features").mkdir(parents=True)
    train = pd.DataFrame({"subject_id": rng.integers(1000, 1030, N_TR), "study_id": np.arange(5000, 5000 + N_TR),
                          "image_rel": [f"files/t/{i}.jpg" for i in range(N_TR)],
                          "findings": [_report(rng) for _ in range(N_TR)]})
    test = pd.DataFrame({"subject_id": rng.integers(1, 9, N_TE), "study_id": rng.permutation(np.arange(100, 100 + N_TE)),
                         "dicom_id": [f"d{i}" for i in range(N_TE)], "image_rel": [f"files/x/{i}.jpg" for i in range(N_TE)],
                         "findings": [_report(rng) for _ in range(N_TE)]})
    train.to_csv(root / "train_local.csv.gz", index=False)
    test.to_csv(root / "test_set.csv.gz", index=False)
    for name, n in (("cnn_rnn_train", N_TR), ("cnn_rnn_test", N_TE)):      # same dtype/shape as extract_features
        np.save(root / "features" / f"{name}.npy", np.abs(rng.normal(size=(n, 49, 1024))).astype(np.float16))
    return test


@contextlib.contextmanager
def _sandbox():
    """Point config/run_cnn_rnn at a temp OUTPUT_DIR, shrink the decoder, use 1 CPU thread."""
    saved = dict(out=C.OUTPUT_DIR, feat=R.FEAT_DIR, H=dict(R.H), thr=C.VOCAB_THRESHOLD, mt=C.MAX_TOKENS,
                 snt=torch.set_num_threads, nthreads=torch.get_num_threads())
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "vlm_outputs"
        root.mkdir()
        try:
            C.OUTPUT_DIR, R.FEAT_DIR = root, root / "features"
            R.H.update(TINY)
            C.VOCAB_THRESHOLD, C.MAX_TOKENS = 2, 30
            torch.set_num_threads(1)
            torch.set_num_threads = lambda n: None          # main() asks for 4; a training job owns the CPU
            yield root
        finally:
            torch.set_num_threads = saved["snt"]
            torch.set_num_threads(saved["nthreads"])
            C.OUTPUT_DIR, R.FEAT_DIR = saved["out"], saved["feat"]
            R.H.clear()
            R.H.update(saved["H"])
            C.VOCAB_THRESHOLD, C.MAX_TOKENS = saved["thr"], saved["mt"]


def _run(argv) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        R.main(argv)
    return buf.getvalue()


def _assert_counts_only(out: str) -> None:
    low = out.lower()
    for w in {w for s in SENTS for w in s.split() if len(w) > 3}:
        assert w not in low, "report text on stdout"
    for line in out.splitlines():
        if line.startswith("{"):
            assert set(json.loads(line)) <= {"epochs_run", "best_val_nll", "train_s", "generate_s"}
        else:
            assert line.startswith("  seed "), line


def test_train_only_then_generate_only():
    assert C.OUTPUT_DIR != Path("/nonexistent")
    with _sandbox() as root:
        test = _build(root)
        seeds = [str(s) for s in C.CNN_RNN["seeds"]]
        assert seeds == ["42", "43", "44"]

        # 1. --train-only, as the queue runs it: checkpoints + resume states, no test features touched
        (root / "features" / "cnn_rnn_test.npy").rename(root / "features" / "hidden.npy")
        out = _run(["--train-only", "--max-epochs", "12"])
        _assert_counts_only(out)
        (root / "features" / "hidden.npy").rename(root / "features" / "cnn_rnn_test.npy")
        for s in seeds:
            assert (root / f"cnn_rnn_s{s}.pt").is_file() and (root / f"cnn_rnn_s{s}.state.pt").is_file()
        assert not list((root / "generations").glob("*.jsonl"))
        rt = json.loads((root / "runtime_cnn_rnn.json").read_text())
        assert set(rt["seeds"]) == set(seeds)

        # 2. seed 43 "finished in an earlier process": checkpoint lost, rerun re-saves it from the state file
        ref = torch.load(root / "cnn_rnn_s43.pt", map_location="cpu", weights_only=True)
        (root / "cnn_rnn_s43.pt").unlink()
        out = _run(["--train-only", "--max-epochs", "12"])
        _assert_counts_only(out)
        assert out.count("resuming") == 3 and " val NLL " not in out          # no epoch retrained
        again = torch.load(root / "cnn_rnn_s43.pt", map_location="cpu", weights_only=True)
        assert again.keys() == ref.keys() and all(torch.equal(again[k], ref[k]) for k in ref)
        assert json.loads((root / "runtime_cnn_rnn.json").read_text())["seeds"]["43"]["epochs_run"] \
            == rt["seeds"]["43"]["epochs_run"]

        # 3. --generate-only: fresh process state (vocab rebuilt from train reports must fit the checkpoint)
        t0 = time.time()
        out = _run(["--generate-only"])
        gen_s = time.time() - t0
        _assert_counts_only(out)
        files = {p.stem for p in (root / "generations").glob("*.jsonl")}
        assert files == {"cnn_rnn", "cnn_rnn_s43", "cnn_rnn_s44"}          # names evaluate.py line 261 expects
        texts = {}
        for name in files:
            lines = (root / "generations" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
            rows = [json.loads(l) for l in lines]
            assert len(rows) == N_TE and all(set(r) == {"study_id", "text"} for r in rows)
            assert [r["study_id"] for r in rows] == test["study_id"].tolist()
            assert all(isinstance(r["text"], str) and r["text"].strip() for r in rows), "empty report"
            # read back exactly as evaluate.py / label_reports.py do
            s = pd.DataFrame(rows).drop_duplicates("study_id").set_index("study_id")["text"]
            assert not s.reindex(test["study_id"]).isna().any()
            assert list(pd.DataFrame(rows)[["study_id", "text"]].columns) == ["study_id", "text"]
            texts[name] = [r["text"] for r in rows]
        rt2 = json.loads((root / "runtime_cnn_rnn.json").read_text())
        for s in seeds:                    # training info kept, generation time added
            assert rt2["seeds"][s]["epochs_run"] == rt["seeds"][s]["epochs_run"] and "generate_s" in rt2["seeds"][s]

        # 4. deterministic: a retry by the queue rewrites identical files
        _run(["--generate-only", "--seeds", "43"])
        assert (root / "generations" / "cnn_rnn_s43.jsonl").read_text(encoding="utf-8").splitlines() \
            == [json.dumps({"study_id": int(i), "text": t}) for i, t in zip(test["study_id"], texts["cnn_rnn_s43"])]

        # 5. a missing checkpoint stops with a clear message instead of a traceback
        (root / "cnn_rnn_s44.pt").unlink()
        with pytest.raises(SystemExit, match="cnn_rnn_s44.pt not found"):
            _run(["--generate-only"])
        TIMING["generate_s"] = gen_s


def time_real_size_beam(n_images: int = 3) -> None:
    """Beam search at the real decoder size (vocab 1716 + 1, beam 3, max 100 tokens), 1 thread.
    Random weights almost never emit EOS, so each image runs the full 101 steps: an upper bound."""
    torch.set_num_threads(1)
    torch.manual_seed(0)
    model = R.AttnDecoder(1717).eval()
    f = torch.from_numpy(np.abs(np.random.default_rng(0).normal(size=(1, 49, 1024))).astype(np.float32))
    t0 = time.time()
    lens = [len(model.beam(f, C.BEAM_SIZE, C.MAX_TOKENS)) for _ in range(n_images)]
    per = (time.time() - t0) / n_images
    print(f"real-size beam: {per:.2f} s/image at {np.mean(lens):.0f} tokens; "
          f"3 x 2,015 images ~ {3 * 2015 * per / 3600:.1f} h (upper bound, 1 thread)")


if __name__ == "__main__":
    test_train_only_then_generate_only()
    s = TIMING["generate_s"]
    print(f"PASS (generate-only on 3 x {N_TE} synthetic studies: {s:.1f} s)")
    if "--timing" in sys.argv:
        time_real_size_beam()
