"""Step 4b: findings generation with the official R2Gen MIMIC-CXR checkpoint (Chen et al., EMNLP 2020).

    python run_r2gen.py --download         # fetch the checkpoint from the authors' Google Drive (once)
    python run_r2gen.py --vocab-only       # rebuild the vocabulary and check it against the checkpoint
    python run_r2gen.py                    # generate for all test studies

R2Gen builds its vocabulary from its training annotation (tokens seen >= 10 times), which is not
distributed with the checkpoint. We rebuild it from the train-split reports under four candidate rules
(per image or per study; findings only, or findings else impression) and accept only a rule whose size
equals the checkpoint's embedding table. If none matches, the run stops (PROTOCOL section 3: fallback).

R2Gen code (E:/vlm_models/r2gen/src, commit 5a2e63f) is used unmodified; its hard-coded .cuda() calls
are made no-ops because this machine has no GPU.
Writes OUTPUT_DIR/generations/r2gen.jsonl (row-level) and runtime_r2gen.json (aggregate).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image
from torchvision import transforms

import config as C
from r2gen_text import Tokenizer, build_vocab

CKPT = C.R2GEN_DIR / "model_mimic_cxr.pth"
EMBED_KEY = "encoder_decoder.model.tgt_embed.0.lut.weight"

ARGS = SimpleNamespace(
    dataset_name="mimic_cxr", max_seq_length=C.MAX_TOKENS, threshold=C.VOCAB_THRESHOLD,
    visual_extractor="resnet101", visual_extractor_pretrained=False,
    d_model=512, d_ff=512, d_vf=2048, num_heads=8, num_layers=3, dropout=0.1, logit_layers=1,
    bos_idx=0, eos_idx=0, pad_idx=0, use_bn=0, drop_prob_lm=0.5,
    rm_num_slots=3, rm_num_heads=8, rm_d_model=512,
    sample_method="beam_search", beam_size=C.BEAM_SIZE, temperature=1.0, sample_n=1, group_size=1,
    output_logsoftmax=1, decoding_constraint=0, block_trigrams=1,
)


def load_state() -> dict:
    if not CKPT.is_file():
        sys.exit(f"{CKPT} not found. Run: python run_r2gen.py --download")
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=True)
    return ckpt.get("state_dict", ckpt)


def candidate_vocabs() -> dict[str, list[str]]:
    tr = pd.read_csv(C.OUTPUT_DIR / "train_reports.csv.gz", usecols=["n_images", "findings", "impression"])
    fi = tr.dropna(subset=["findings"])
    either = tr.assign(text=tr["findings"].fillna(tr["impression"])).dropna(subset=["text"])
    reps = lambda df, col: np.repeat(df[col].to_numpy(), df["n_images"].to_numpy())
    rules = {
        "per_image_findings": reps(fi, "findings"),
        "per_study_findings": fi["findings"].to_numpy(),
        "per_image_findings_else_impression": reps(either, "text"),
        "per_study_findings_else_impression": either["text"].to_numpy(),
    }
    return {k: build_vocab(v, C.VOCAB_THRESHOLD) for k, v in rules.items()}


def match_vocab(state: dict) -> tuple[str, list[str], dict]:
    target = state[EMBED_KEY].shape[0] - 1          # row 0 is padding/BOS/EOS
    sizes, match = {}, None
    for rule, vocab in candidate_vocabs().items():
        sizes[rule] = len(vocab)
        if len(vocab) == target and match is None:
            match = (rule, vocab)
    info = {"checkpoint_vocab": target, "candidate_sizes": sizes}
    print(json.dumps(info, indent=2))
    if match is None:
        sys.exit("No vocabulary rule matches the checkpoint. Use the fallback model (PROTOCOL section 3) "
                 "and log the change.")
    return match[0], match[1], info


def build_model(tokenizer: Tokenizer, state: dict):
    torch.Tensor.cuda = lambda self, *a, **k: self          # CPU only
    orig = torchvision.models.resnet101
    torchvision.models.resnet101 = lambda pretrained=False, **kw: orig(weights=None)
    sys.path.insert(0, str(C.R2GEN_DIR / "src"))
    from models.r2gen import R2GenModel
    model = R2GenModel(ARGS, tokenizer)
    model.load_state_dict(state, strict=True)
    return model.eval()


def download() -> None:
    import gdown
    C.R2GEN_DIR.mkdir(parents=True, exist_ok=True)
    gdown.download(id=C.R2GEN_CHECKPOINT_GDRIVE, output=str(CKPT), quiet=False)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--vocab-only", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args(argv)
    if args.download:
        return download()

    state = load_state()
    rule, vocab, info = match_vocab(state)
    if args.vocab_only:
        return
    torch.manual_seed(C.SEED)
    torch.set_num_threads(4)
    tok = Tokenizer(vocab)
    model = build_model(tok, state)
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                             transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

    test = pd.read_csv(C.OUTPUT_DIR / "test_set.csv.gz", usecols=["study_id", "image_rel"])
    if args.limit:
        test = test.head(args.limit)
    out_dir = C.OUTPUT_DIR / "generations"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    with torch.no_grad():
        for start in range(0, len(test), args.batch_size):
            b = test.iloc[start:start + args.batch_size]
            imgs = torch.stack([tf(Image.open(C.TEST_IMAGE_ROOT / p).convert("RGB")) for p in b["image_rel"]])
            out = model(imgs, mode="sample")
            for sid, ids in zip(b["study_id"], out.cpu().numpy()):
                rows.append({"study_id": int(sid), "text": tok.decode(ids)})
            if (start // args.batch_size) % 25 == 0:
                print(f"  {len(rows):,}/{len(test):,} ({time.time() - t0:,.0f} s)", flush=True)
    with open(out_dir / "r2gen.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary = {**info, "vocab_rule": rule, "studies": len(rows), "seconds_total": round(time.time() - t0),
               "empty": int(sum(not r["text"] for r in rows))}
    (C.OUTPUT_DIR / "runtime_r2gen.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
