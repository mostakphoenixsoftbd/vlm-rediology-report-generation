"""Step 4c: off-the-shelf findings generation with MedGemma-4B-it (GGUF) through a local llama.cpp server.

    python run_medgemma.py                 # Q4_K_M, all test studies (resumes where it stopped)
    python run_medgemma.py --limit 5       # trial run
    python run_medgemma.py --quant q8      # quantisation sensitivity: QUANT_SENSITIVITY_N studies at Q8_0

The server listens on 127.0.0.1 only; images never leave this computer.
Writes OUTPUT_DIR/generations/medgemma[_q8].jsonl (row-level) and appends timing to
OUTPUT_DIR/runtime_medgemma[_q8].json (aggregate).
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import config as C

HEADER = re.compile(r"^\s*\**\s*findings\s*\**\s*:?\s*\**", re.IGNORECASE)
IMPRESSION = re.compile(r"\**\s*impression\s*\**\s*:", re.IGNORECASE)


def postprocess(text: str) -> str:
    """Strip a leading FINDINGS header, cut at an IMPRESSION header, join lines (PROTOCOL section 3)."""
    text = HEADER.sub("", text.strip(), count=1)
    m = IMPRESSION.search(text)
    if m:
        text = text[: m.start()]
    return " ".join(text.replace("**", "").split())


def start_server(gguf: Path) -> subprocess.Popen:
    cmd = [str(C.LLAMA_SERVER), "-m", str(gguf), "--mmproj", str(C.MEDGEMMA_MMPROJ),
           "--host", "127.0.0.1", "--port", str(C.MEDGEMMA_PORT), "-t", str(C.MEDGEMMA_THREADS),
           "-c", "4096", "-np", "1", "--no-webui"]
    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log = open(C.OUTPUT_DIR / "llama_server.log", "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(600):
        try:
            if requests.get(f"http://127.0.0.1:{C.MEDGEMMA_PORT}/health", timeout=2).status_code == 200:
                return proc
        except requests.RequestException:
            pass
        if proc.poll() is not None:
            sys.exit(f"llama-server exited; see {C.OUTPUT_DIR / 'llama_server.log'}")
        time.sleep(1)
    proc.kill()
    sys.exit("llama-server did not become ready in 10 minutes.")


def generate(image: Path, prompt: str = C.MEDGEMMA_PROMPT) -> dict:
    b64 = base64.b64encode(image.read_bytes()).decode()
    body = {
        "messages": [
            {"role": "system", "content": C.MEDGEMMA_SYSTEM},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                {"type": "text", "text": prompt}]},
        ],
        "temperature": 0, "top_k": 1, "seed": C.SEED, "max_tokens": C.MEDGEMMA_MAX_TOKENS,
        "cache_prompt": False,          # reused KV cache changed greedy output in testing; keep runs independent
    }
    t0 = time.time()
    r = requests.post(f"http://127.0.0.1:{C.MEDGEMMA_PORT}/v1/chat/completions", json=body, timeout=3600)
    r.raise_for_status()
    d = r.json()
    raw = d["choices"][0]["message"]["content"]
    return {"raw": raw, "text": postprocess(raw), "seconds": round(time.time() - t0, 2),
            "completion_tokens": d.get("usage", {}).get("completion_tokens"),
            "finish_reason": d["choices"][0].get("finish_reason")}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant", choices=["q4", "q8"], default="q4")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--prompt", choices=sorted(C.MEDGEMMA_ALT_PROMPTS), default=None,
                    help="v1.3 sensitivity prompt, run with Q4 weights on the same studies as --quant q8")
    args = ap.parse_args(argv)

    test = pd.read_csv(C.OUTPUT_DIR / "test_set.csv.gz", usecols=["study_id", "image_rel"])
    gguf, name = C.MEDGEMMA_GGUF, "medgemma"
    prompt = C.MEDGEMMA_PROMPT
    if args.prompt:
        if args.quant != "q4":
            sys.exit("--prompt uses Q4 weights only (PROTOCOL v1.3).")
        prompt, name = C.MEDGEMMA_ALT_PROMPTS[args.prompt], f"medgemma_{args.prompt}"
    if args.quant == "q8":
        gguf, name = C.MEDGEMMA_GGUF_Q8, "medgemma_q8"
    if args.quant == "q8" or args.prompt:
        rng = np.random.default_rng(C.SEED)
        test = test.iloc[np.sort(rng.choice(len(test), C.QUANT_SENSITIVITY_N, replace=False))]
    if not gguf.is_file():
        sys.exit(f"{gguf} not found.")
    if args.limit:
        test = test.head(args.limit)

    out_dir = C.OUTPUT_DIR / "generations"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{name}.jsonl"
    done = set()
    if out_file.is_file():
        done = {json.loads(l)["study_id"] for l in out_file.read_text().splitlines() if l.strip()}
    todo = test[~test["study_id"].isin(done)]
    missing = [p for p in todo["image_rel"] if not (C.TEST_IMAGE_ROOT / p).is_file()]
    if missing:
        sys.exit(f"{len(missing)} test images missing. Run: python fetch_files.py --images")
    print(f"{len(test):,} studies, {len(done):,} already generated, {len(todo):,} to do", flush=True)
    if todo.empty:
        return

    proc = start_server(gguf)
    secs = []
    try:
        with open(out_file, "a", encoding="utf-8") as f:
            for i, r in enumerate(todo.itertuples(index=False), 1):
                g = generate(C.TEST_IMAGE_ROOT / r.image_rel, prompt)
                f.write(json.dumps({"study_id": int(r.study_id), **g}) + "\n")
                f.flush()
                secs.append(g["seconds"])
                if i % 10 == 0 or i == len(todo):
                    left = (len(todo) - i) * np.mean(secs) / 3600
                    print(f"  {i:,}/{len(todo):,}  {np.mean(secs):.0f} s/study  ~{left:.1f} h left", flush=True)
    finally:
        proc.terminate()

    lines = [json.loads(l) for l in out_file.read_text().splitlines() if l.strip()]
    s = np.array([l["seconds"] for l in lines])
    summary = {"studies": len(lines), "seconds_median": float(np.median(s)), "seconds_total_h": float(s.sum() / 3600),
               "truncated_at_max_tokens": int(sum(l["finish_reason"] == "length" for l in lines)),
               "empty_after_postprocess": int(sum(not l["text"] for l in lines)),
               "gguf": gguf.name, "mmproj": C.MEDGEMMA_MMPROJ.name, "threads": C.MEDGEMMA_THREADS}
    (C.OUTPUT_DIR / f"runtime_{name}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
