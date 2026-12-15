"""Step 1 and 3: download the MIMIC-CXR-JPG tables and the test-split frontal images.

Run on the credentialed user's own machine:
    python fetch_files.py --tables         # split, CheXpert and radiologist-label tables (small)
    python build_testset.py                # chooses one frontal image per test study
    python fetch_files.py --images --dry-run
    python fetch_files.py --images         # ~3-4k JPGs, stored with the shorter side at 1,024 px

Images go to TEST_IMAGE_ROOT/files/pXX/pSUBJECT/sSTUDY/DICOM.jpg, separate from the 512 px copies
of the Q1 project. Files already present and valid are skipped, so the script can be stopped and rerun.
Writes fetch_summary.json (aggregate counts only).

Your password is read with getpass and kept in memory only; it is never written to disk.
Adapted from the Q1 project's hf_pipeline/fetch_files.py.
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

import config as C


def looks_valid(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    if path.suffix == ".jpg":
        with open(path, "rb") as f:
            head = f.read(2)
            f.seek(-2, os.SEEK_END)
            tail = f.read(2)
        return head == b"\xff\xd8" and tail == b"\xff\xd9"
    if path.name.endswith(".gz"):
        with open(path, "rb") as f:
            return f.read(2) == b"\x1f\x8b"
    return True


def shrink_jpg(path: Path) -> bool:
    """Resize an X-ray in place so its shorter side is TEST_STORE_SIZE. False if unreadable."""
    size = C.TEST_STORE_SIZE
    try:
        with Image.open(path) as im:
            im.load()
            if min(im.size) <= size:
                return True
            scale = size / min(im.size)
            small = im.convert("L").resize((round(im.width * scale), round(im.height * scale)),
                                           Image.LANCZOS)
        tmp = path.with_name(path.name + ".small")
        small.save(tmp, format="JPEG", quality=95)
        os.replace(tmp, path)
        return True
    except Exception:
        return False


_local = threading.local()


def session() -> requests.Session:
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
        # PhysioNet answers 403 to the default python-requests agent, even with valid credentials.
        _local.s.headers["User-Agent"] = "Wget/1.21.4"
    return _local.s


class AuthError(RuntimeError):
    pass


def download(url: str, dest: Path, auth) -> str:
    """Return 'ok', 'missing' (404) or 'failed'. Raises AuthError on 401/403."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f"{dest.name}.{os.getpid()}.part")
    for attempt in range(1, C.FETCH_RETRIES + 1):
        try:
            with session().get(url, auth=auth, stream=True, timeout=60) as r:
                if r.status_code in (401, 403):
                    raise AuthError(f"HTTP {r.status_code}")
                if r.status_code == 404:
                    return "missing"
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 16):
                        f.write(chunk)
                expected = r.headers.get("Content-Length")
                if expected is not None and tmp.stat().st_size != int(expected):
                    raise IOError("incomplete download")
            os.replace(tmp, dest)
            if looks_valid(dest) and (dest.suffix != ".jpg" or shrink_jpg(dest)):
                return "ok"
            dest.unlink(missing_ok=True)
        except AuthError:
            tmp.unlink(missing_ok=True)
            raise
        except (requests.RequestException, IOError):
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
        time.sleep(2 ** attempt)
    return "failed"


def fetch_one(rel: str, root: Path, auth) -> str:
    dest = root / rel
    if looks_valid(dest) and (dest.suffix != ".jpg" or shrink_jpg(dest)):
        return "present"
    return download(f"{C.PHYSIONET_BASE}/{C.CXR_JPG_PROJECT}/{rel}", dest, auth)


def ask_login(user: str | None):
    user = user or input("PhysioNet username: ").strip()
    pw = getpass.getpass("PhysioNet password (not stored): ")
    auth = (user, pw)
    url = f"{C.PHYSIONET_BASE}/{C.CXR_JPG_PROJECT}/{C.SPLIT_FILE.name}"
    try:
        with session().get(url, auth=auth, timeout=60, stream=True) as r:
            pass
    except requests.RequestException as e:
        sys.exit(f"Cannot reach PhysioNet ({e}). Check your internet connection.")
    if r.status_code in (401, 403):
        sys.exit("PhysioNet refused the login for MIMIC-CXR-JPG. Check your username and password, "
                 "and that you have signed the MIMIC-CXR-JPG data use agreement.")
    return auth


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--tables", action="store_true")
    what.add_argument("--images", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=C.FETCH_WORKERS)
    ap.add_argument("--user", default=os.environ.get("PHYSIONET_USERNAME"), help="PhysioNet username")
    args = ap.parse_args(argv)

    if args.tables:
        jobs = [(name, C.MIMIC_CXR_JPG_ROOT) for name in C.TABLE_FILES]
    else:
        test_file = C.OUTPUT_DIR / "test_set.csv.gz"
        if not test_file.is_file():
            sys.exit(f"{test_file} not found. Run build_testset.py first.")
        test = pd.read_csv(test_file, usecols=["image_rel"])
        jobs = [(rel, C.TEST_IMAGE_ROOT) for rel in test["image_rel"]]

    todo = [j for j in jobs if not looks_valid(j[1] / j[0])]
    print(f"{len(jobs):,} files requested, {len(jobs) - len(todo):,} already present, {len(todo):,} to download"
          + (f" (about {len(todo) * 0.35 / 1024:.1f} GB after resizing)" if args.images else ""))
    if args.dry_run or not todo:
        return

    auth = ask_login(args.user)
    results, t0 = [], time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fetch_one, rel, root, auth) for rel, root in jobs]
        try:
            for i, fut in enumerate(as_completed(futures), 1):
                results.append(fut.result())
                if i % 250 == 0 or i == len(futures):
                    print(f"  {i:,}/{len(futures):,} done ({time.time() - t0:,.0f} s)", flush=True)
        except AuthError:
            pool.shutdown(cancel_futures=True)
            sys.exit("PhysioNet refused the login partway through. Rerun to resume.")

    counts = pd.Series(results).value_counts().to_dict()
    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = C.OUTPUT_DIR / "fetch_summary.json"
    prev = json.loads(out.read_text()) if out.is_file() else {}
    prev["tables" if args.tables else "images"] = {k: int(v) for k, v in counts.items()}
    out.write_text(json.dumps(prev, indent=2))
    print(json.dumps(counts, indent=2))
    if counts.get("failed") or counts.get("missing"):
        print("Some downloads failed or were missing; rerun the script to retry.")


if __name__ == "__main__":
    main()
