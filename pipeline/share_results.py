"""Copy the aggregate outputs (and nothing else) from OUTPUT_DIR to SHARE_DIR.

    python share_results.py            # copy whatever aggregate files exist so far
    python share_results.py --list     # only show what would be copied

OUTPUT_DIR holds everything, including study IDs, generated reports, per-study labels and the
qualitative examples. SHARE_DIR (inside the paper folder) receives only the files named below:
counts, metrics, runtimes and summary figures. It is the only pipeline folder Claude reads.

Each JSON file is checked for identifier-like keys and long integers (MIMIC subject and study IDs are
8-digit numbers); a file that fails is not copied. Adapted from the Q1 project's hf_pipeline.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import config as C

# name pattern -> where it lives under OUTPUT_DIR
SHAREABLE = [
    ("testset_summary.json", ""),
    ("fetch_summary.json", ""),
    ("runtime_*.json", ""),
    ("results.json", ""),
    ("fig_*.png", "figures"),
]
ID_KEYS = re.compile(r"(^(subject|hadm|study|dicom|patient)s?$|_ids?\b|^ids?$|mrn|path|^image(_rel)?$|^text$|^raw$|"
                     r"reference$|generated$)", re.I)
COUNT_KEYS = re.compile(r"^(subject|hadm|study|dicom|patient)s$|^studies$", re.I)
LONG_INT = re.compile(r"(?<![\d.])\d{8,}(?![\d.])")


def safe_json(path: Path) -> tuple[bool, str]:
    text = path.read_text(encoding="utf-8")
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        return False, f"not valid JSON ({e})"

    def keys(o):
        if isinstance(o, dict):
            for k, v in o.items():
                yield k, v
                yield from keys(v)
        elif isinstance(o, list):
            for v in o:
                yield from keys(v)

    # a plural key holding a single number is a count (e.g. "patients": 279); anything else is refused
    is_count = lambda k, v: (COUNT_KEYS.match(str(k)) is not None and isinstance(v, (int, float))
                             and not isinstance(v, bool))
    bad = sorted({k for k, v in keys(obj) if ID_KEYS.search(str(k)) and not is_count(k, v)})
    if bad:
        return False, f"identifier-like keys: {', '.join(bad[:5])}"
    if LONG_INT.search(text):
        return False, "contains an 8+ digit integer (possible MIMIC ID)"
    return True, ""


def candidates() -> list[Path]:
    out = []
    for pattern, sub in SHAREABLE:
        out += sorted((C.OUTPUT_DIR / sub).glob(pattern))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="show what would be copied; copy nothing")
    args = ap.parse_args(argv)
    files = candidates()
    if not files:
        print(f"nothing to share yet in {C.OUTPUT_DIR}")
        return 0
    if not args.list:
        C.SHARE_DIR.mkdir(parents=True, exist_ok=True)
    refused = 0
    for f in files:
        if f.suffix == ".json":
            ok, why = safe_json(f)
            if not ok:
                print(f"  REFUSED  {f.name}: {why}")
                refused += 1
                continue
        print(f"  {'would copy' if args.list else 'copied'}  {f.name}")
        if not args.list:
            shutil.copy2(f, C.SHARE_DIR / f.name)
    print(f"{'Would share' if args.list else 'Shared'} {len(files) - refused} file(s) to {C.SHARE_DIR}")
    return 1 if refused else 0


if __name__ == "__main__":
    sys.exit(main())
