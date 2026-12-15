"""Step 4b: findings generation with the Swin-BERT baseline (PROTOCOL section 3, fallback for R2Gen).

    python run_swinbert.py                 # all test studies (resumes where it stopped)
    python run_swinbert.py --limit 16      # trial run

R2Gen was dropped because no pre-registered rule rebuilt its 4,335-token vocabulary (protocol v1.2).
Model: IAMJB/chexpert-mimic-cxr-findings-baseline (Swin-V2 encoder + 2-layer BERT decoder, MIT licence;
Stanford-AIMI CheXpert Plus model zoo), trained on MIMIC-CXR and CheXpert Plus findings, pinned to
SWINBERT_REVISION. Preprocessing is the model's own ViTImageProcessor (224 x 224, ImageNet mean/std).
Decoding: beam 2, max 128 word pieces. The repo's generation_config says "beam_width": 2, a key that
transformers ignores, so beam search is set explicitly.
Writes OUTPUT_DIR/generations/swinbert.jsonl (row-level) and runtime_swinbert.json (aggregate).
"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd
import torch
from PIL import Image

import config as C


def load():
    from transformers import BertTokenizer, GenerationConfig, ViTImageProcessor, VisionEncoderDecoderModel
    kw = dict(revision=C.SWINBERT_REVISION)
    model = VisionEncoderDecoderModel.from_pretrained(C.SWINBERT_REPO, **kw).eval()
    tok = BertTokenizer.from_pretrained(C.SWINBERT_REPO, **kw)
    proc = ViTImageProcessor.from_pretrained(C.SWINBERT_REPO, **kw)
    gen = GenerationConfig(max_length=C.SWINBERT_MAX_LENGTH, num_beams=C.SWINBERT_BEAMS, num_return_sequences=1,
                           do_sample=False, use_cache=True, bos_token_id=model.config.bos_token_id,
                           eos_token_id=model.config.eos_token_id, pad_token_id=model.config.pad_token_id,
                           decoder_start_token_id=tok.cls_token_id)
    return model, tok, proc, gen


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args(argv)

    test = pd.read_csv(C.OUTPUT_DIR / "test_set.csv.gz", usecols=["study_id", "image_rel"])
    if args.limit:
        test = test.head(args.limit)
    out_dir = C.OUTPUT_DIR / "generations"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "swinbert.jsonl"
    done = set()
    if out_file.is_file():
        done = {json.loads(l)["study_id"] for l in out_file.read_text().splitlines() if l.strip()}
    todo = test[~test["study_id"].isin(done)]
    missing = [p for p in todo["image_rel"] if not (C.TEST_IMAGE_ROOT / p).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} test images missing. Run: python fetch_files.py --images")
    print(f"{len(test):,} studies, {len(done):,} already generated, {len(todo):,} to do", flush=True)
    if todo.empty:
        return

    torch.manual_seed(C.SEED)
    torch.set_num_threads(4)
    model, tok, proc, gen = load()
    t0 = time.time()
    with open(out_file, "a", encoding="utf-8") as f, torch.no_grad():
        for start in range(0, len(todo), args.batch_size):
            b = todo.iloc[start:start + args.batch_size]
            imgs = [Image.open(C.TEST_IMAGE_ROOT / p).convert("RGB") for p in b["image_rel"]]
            ids = model.generate(proc(imgs, return_tensors="pt").pixel_values, generation_config=gen)
            for sid, text, row in zip(b["study_id"], tok.batch_decode(ids, skip_special_tokens=True), ids):
                n = int((row != gen.pad_token_id).sum())
                f.write(json.dumps({"study_id": int(sid), "text": " ".join(text.split()),
                                    "truncated": n >= C.SWINBERT_MAX_LENGTH}) + "\n")
            f.flush()
            n_done = start + len(b)
            if (start // args.batch_size) % 25 == 0 or n_done == len(todo):
                left = (len(todo) - n_done) * (time.time() - t0) / n_done / 3600
                print(f"  {n_done:,}/{len(todo):,} ({time.time() - t0:,.0f} s, ~{left:.1f} h left)", flush=True)

    lines = [json.loads(l) for l in out_file.read_text().splitlines() if l.strip()]
    rt_file = C.OUTPUT_DIR / "runtime_swinbert.json"
    before = json.loads(rt_file.read_text()).get("seconds_total", 0) if rt_file.is_file() and done else 0
    summary = {"studies": len(lines), "seconds_total": before + round(time.time() - t0),   # summed over resumed runs
               "empty": int(sum(not l["text"] for l in lines)),
               "truncated_at_max_length": int(sum(l["truncated"] for l in lines)),
               "repo": C.SWINBERT_REPO, "revision": C.SWINBERT_REVISION,
               "beams": C.SWINBERT_BEAMS, "max_length": C.SWINBERT_MAX_LENGTH}
    rt_file.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
