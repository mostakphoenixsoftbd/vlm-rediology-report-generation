"""Step 4a: CNN-RNN baseline (Show, Attend and Tell; Xu et al., ICML 2015) trained here.

    python run_cnn_rnn.py --features       # cache frozen DenseNet-121 grid features (train + test)
    python run_cnn_rnn.py --features train # train only (test images not needed); later --features test
    python run_cnn_rnn.py --train-only     # train + save the 3 seeds before test features exist
    python run_cnn_rnn.py --generate-only  # then generate with the saved models
    python run_cnn_rnn.py                  # train seeds 42, 43, 44 and generate for the test set
    python run_cnn_rnn.py --seeds 42 --max-epochs 1 --limit 500   # trial run

Encoder: torchxrayvision densenet121-res224-chex (CheXpert only; never saw MIMIC), frozen, 7x7x1024.
Decoder: LSTM with soft attention. Vocabulary: R2Gen cleaning, words seen >= 10 times in the training
reports. Training studies: train split with a frontal JPG on disk (build_testset.py); 5% of patients
held out for early stopping on validation loss.
Writes OUTPUT_DIR/generations/cnn_rnn[_s43|_s44].jsonl (row-level) and runtime_cnn_rnn.json (aggregate).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

import config as C
from r2gen_text import Tokenizer, build_vocab

FEAT_DIR = C.OUTPUT_DIR / "features"
H = C.CNN_RNN


# ---------------------------------------------------------------------------
# Frozen image features
# ---------------------------------------------------------------------------
def extract_features(paths: list, out: str) -> None:
    import torchxrayvision as xrv
    enc = xrv.models.DenseNet(weights=C.CXR_ENCODER).eval()
    crop, resize = xrv.datasets.XRayCenterCrop(), xrv.datasets.XRayResizer(224, engine="cv2")
    feats = np.lib.format.open_memmap(FEAT_DIR / f"{out}.npy", mode="w+", dtype=np.float16,
                                      shape=(len(paths), 49, 1024))
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(paths), 32):
            batch = []
            for p in paths[s:s + 32]:
                img = np.asarray(Image.open(p).convert("L"), dtype=np.float32)
                img = xrv.datasets.normalize(img, 255)[None]
                batch.append(resize(crop(img)))
            x = torch.from_numpy(np.stack(batch))
            f = F.relu(enc.features(x))                         # (B, 1024, 7, 7)
            feats[s:s + len(batch)] = f.flatten(2).transpose(1, 2).numpy().astype(np.float16)
            if s % 3200 == 0:
                print(f"  {out}: {s + len(batch):,}/{len(paths):,} ({time.time() - t0:,.0f} s)", flush=True)
    feats.flush()


# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------
class AttnDecoder(nn.Module):
    def __init__(self, vocab_size: int, feat_dim: int = 1024):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, H["embed_dim"])
        self.att_feat = nn.Linear(feat_dim, H["attn_dim"])
        self.att_hid = nn.Linear(H["hidden_dim"], H["attn_dim"])
        self.att_out = nn.Linear(H["attn_dim"], 1)
        self.gate = nn.Linear(H["hidden_dim"], feat_dim)
        self.init_h = nn.Linear(feat_dim, H["hidden_dim"])
        self.init_c = nn.Linear(feat_dim, H["hidden_dim"])
        self.lstm = nn.LSTMCell(H["embed_dim"] + feat_dim, H["hidden_dim"])
        self.drop = nn.Dropout(H["dropout"])
        self.out = nn.Linear(H["hidden_dim"], vocab_size)

    def init_state(self, feats):
        m = feats.mean(1)
        return torch.tanh(self.init_h(m)), torch.tanh(self.init_c(m))

    def step(self, word, feats, pf, h, c):
        a = self.att_out(torch.tanh(pf + self.att_hid(h)[:, None])).squeeze(2)     # (B, 49)
        alpha = a.softmax(1)
        ctx = torch.sigmoid(self.gate(h)) * (alpha[..., None] * feats).sum(1)
        h, c = self.lstm(torch.cat([self.embed(word), ctx], 1), (h, c))
        return F.log_softmax(self.out(self.drop(h)), -1), h, c, alpha

    def forward(self, feats, seq):
        """Teacher forcing. seq: (B, T) starting with BOS(0). Returns logprobs for positions 1..T-1."""
        h, c = self.init_state(feats)
        pf = self.att_feat(feats)
        logps, alphas = [], []
        for t in range(seq.size(1) - 1):
            lp, h, c, al = self.step(seq[:, t], feats, pf, h, c)
            logps.append(lp)
            alphas.append(al)
        return torch.stack(logps, 1), torch.stack(alphas, 1)

    @torch.no_grad()
    def beam(self, feats, beam: int, max_len: int) -> list[int]:
        """Beam search for one image (feats: (1, 49, D)). Token 0 is BOS and EOS."""
        h, c = self.init_state(feats)
        pf = self.att_feat(feats)
        beams = [(0.0, [0], h, c)]
        done = []
        for _ in range(max_len + 1):
            cand = []
            for score, toks, h, c in beams:
                lp, h2, c2, _ = self.step(torch.tensor([toks[-1]]), feats, pf, h, c)
                top = lp[0].topk(beam)
                for v, i in zip(top.values.tolist(), top.indices.tolist()):
                    cand.append((score + v, toks + [i], h2, c2))
            cand.sort(key=lambda x: -x[0])
            beams = []
            for cnd in cand:
                (done if cnd[1][-1] == 0 or len(cnd[1]) > max_len else beams).append(cnd)
                if len(beams) == beam:
                    break
            if len(done) >= beam or not beams:
                break
        best = max(done or beams, key=lambda x: x[0] / len(x[1]))
        return [t for t in best[1][1:] if t != 0]


# ---------------------------------------------------------------------------
def encode(tok: Tokenizer, texts) -> list[list[int]]:
    """BOS + at most MAX_TOKENS tokens + EOS (R2Gen truncates the same way)."""
    out = []
    for t in texts:
        ids = tok(t)
        out.append(ids if len(ids) <= C.MAX_TOKENS + 2 else ids[: C.MAX_TOKENS + 1] + [0])
    return out


def batches(idx, seqs, feats, bs, shuffle, rng):
    idx = rng.permutation(idx) if shuffle else idx
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        L = max(len(seqs[i]) for i in b)
        seq = torch.zeros(len(b), L, dtype=torch.long)
        for j, i in enumerate(b):
            seq[j, :len(seqs[i])] = torch.tensor(seqs[i])
        yield torch.from_numpy(np.asarray(feats[b], dtype=np.float32)), seq


def loss_fn(model, f, seq):
    logp, alpha = model(f, seq)
    target = seq[:, 1:]
    mask = torch.zeros_like(target, dtype=torch.bool)
    lengths = (seq[:, 1:] != 0).sum(1) + 1                      # tokens + EOS
    for j, l in enumerate(lengths):
        mask[j, :l] = True
    nll = -logp.gather(2, target[..., None]).squeeze(2)[mask].mean()
    reg = ((1 - alpha.sum(1)) ** 2).mean()                       # doubly stochastic attention
    return nll + reg, nll


def train_seed(seed, tok, seqs, feats, train_idx, val_idx, max_epochs, state_file=None):
    """state_file: after every epoch, save everything needed to resume exactly (None for trial runs)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = AttnDecoder(tok.get_vocab_size() + 1)
    opt = torch.optim.Adam(model.parameters(), lr=H["lr"])
    best, best_state, wait, history, secs, start = float("inf"), None, 0, [], [], 1
    if state_file is not None and state_file.is_file():
        s = torch.load(state_file, map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        rng.bit_generator.state = s["np_rng"]
        torch.set_rng_state(s["torch_rng"])
        best, best_state, wait, history, secs = s["best"], s["best_state"], s["wait"], s["history"], s["secs"]
        start = len(history) + 1
        print(f"  seed {seed}: resuming after epoch {len(history)}", flush=True)
        if s["done"]:
            start = max_epochs + 1
    for ep in range(start, max_epochs + 1):
        model.train()
        t0 = time.time()
        for f, seq in batches(train_idx, seqs, feats, H["batch_size"], True, rng):
            loss, _ = loss_fn(model, f, seq)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = [loss_fn(model, f, s)[1].item() * len(s) for f, s in batches(val_idx, seqs, feats, 256, False, rng)]
        val = sum(vl) / len(val_idx)
        history.append(round(val, 4))
        secs.append(round(time.time() - t0))
        print(f"  seed {seed} epoch {ep}: val NLL {val:.4f} ({secs[-1]:,} s)", flush=True)
        if val < best - 1e-4:
            best, best_state, wait = val, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
        stop = wait >= H["patience"] or ep == max_epochs
        if state_file is not None:
            tmp = state_file.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "np_rng": rng.bit_generator.state,
                        "torch_rng": torch.get_rng_state(), "best": best, "best_state": best_state, "wait": wait,
                        "history": history, "secs": secs, "done": stop}, tmp)
            os.replace(tmp, state_file)
        if stop:
            break
    model.load_state_dict(best_state)
    return model.eval(), {"epochs_run": len(history), "best_val_nll": round(best, 4), "val_history": history,
                          "train_s": sum(secs)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", nargs="?", const="all", choices=["all", "train", "test"],
                    help="cache encoder features; 'train' needs no test images")
    ap.add_argument("--seeds", type=int, nargs="*", default=H["seeds"])
    ap.add_argument("--max-epochs", type=int, default=H["max_epochs"])
    ap.add_argument("--limit", type=int, default=None, help="trial: use only N training and N test studies")
    stage = ap.add_mutually_exclusive_group()
    stage.add_argument("--train-only", action="store_true", help="train and save models; no test features needed")
    stage.add_argument("--generate-only", action="store_true", help="generate with the saved models")
    args = ap.parse_args(argv)
    torch.set_num_threads(4)

    train = pd.read_csv(C.OUTPUT_DIR / "train_local.csv.gz")
    test = pd.read_csv(C.OUTPUT_DIR / "test_set.csv.gz", usecols=["study_id", "subject_id", "image_rel"])
    if set(train["subject_id"]) & set(test["subject_id"]):
        raise SystemExit("LEAKAGE CHECK FAILED: CNN-RNN training patient in the test set.")
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    if args.features:
        if args.features in ("all", "train"):
            extract_features([C.MIMIC_CXR_JPG_ROOT / p for p in train["image_rel"]], "cnn_rnn_train")
        if args.features in ("all", "test"):
            extract_features([C.TEST_IMAGE_ROOT / p for p in test["image_rel"]], "cnn_rnn_test")
        return

    ftr = np.load(FEAT_DIR / "cnn_rnn_train.npy", mmap_mode="r")
    fte = None if args.train_only else np.load(FEAT_DIR / "cnn_rnn_test.npy", mmap_mode="r")
    n_tr, n_te = (args.limit or len(train)), (args.limit or len(test))
    tok = Tokenizer(build_vocab(train["findings"], C.VOCAB_THRESHOLD))
    seqs = encode(tok, train["findings"])
    rng = np.random.default_rng(C.SEED)
    pats = train["subject_id"].unique()
    val_p = set(rng.choice(pats, max(1, round(H["val_fraction"] * len(pats))), replace=False))
    is_val = train["subject_id"].isin(val_p).to_numpy()
    all_idx = np.arange(n_tr)
    train_idx, val_idx = all_idx[~is_val[:n_tr]], all_idx[is_val[:n_tr]]

    tag = "_trial" if args.limit else ""                        # trial runs never touch the real files
    rt_file = C.OUTPUT_DIR / f"runtime_cnn_rnn{tag}.json"
    runtime = json.loads(rt_file.read_text()) if rt_file.is_file() else {}
    runtime.update({"train_studies": int(len(train_idx)), "val_studies": int(len(val_idx)),
                    "vocab_size": tok.get_vocab_size()})
    runtime.setdefault("seeds", {})
    out_dir = C.OUTPUT_DIR / "generations"
    out_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        ckpt = C.OUTPUT_DIR / f"cnn_rnn_s{seed}{tag}.pt"
        info = runtime["seeds"].setdefault(str(seed), {})
        if args.generate_only:
            if not ckpt.is_file():
                raise SystemExit(f"{ckpt.name} not found. Train first: python run_cnn_rnn.py --train-only")
            model = AttnDecoder(tok.get_vocab_size() + 1)
            model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
            model.eval()
        else:
            state = None if args.limit else C.OUTPUT_DIR / f"cnn_rnn_s{seed}.state.pt"
            model, trained = train_seed(seed, tok, seqs, ftr, train_idx, val_idx, args.max_epochs, state)
            torch.save(model.state_dict(), ckpt)
            info.update(trained)
        if not args.train_only:
            t1 = time.time()
            name = ("cnn_rnn" if seed == C.SEED else f"cnn_rnn_s{seed}") + tag
            with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
                for i in range(n_te):
                    ids = model.beam(torch.from_numpy(fte[i:i + 1].astype(np.float32)), C.BEAM_SIZE, C.MAX_TOKENS)
                    f.write(json.dumps({"study_id": int(test["study_id"].iloc[i]), "text": tok.decode(ids)}) + "\n")
            info["generate_s"] = round(time.time() - t1)
        print(json.dumps({k: v for k, v in info.items() if k != "val_history"}), flush=True)
        rt_file.write_text(json.dumps(runtime, indent=2))


if __name__ == "__main__":
    main()
