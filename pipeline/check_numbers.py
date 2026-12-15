"""Check that every number in the manuscript comes from the pipeline's outputs.

    python check_numbers.py ..\\manuscript\\05_results.md
    python check_numbers.py "path/to/manuscript.docx"

Sources of truth (in SHARE_DIR, filled by share_results.py): results.json, testset_summary.json,
fetch_summary.json, runtime_*.json, plus numbers_allowlist.txt next to this script for fixed design
constants (1,000 resamples, 224 px, 14 observations, versions...).

A number passes if some source value, rounded to the same number of decimals the manuscript shows,
equals it; proportions also match as percentages (0.8123 -> 81.2 or 81.23%). Skipped: the reference
list, years, citation brackets like [12] or [3-5], table/figure/section numbers, version strings like
2.1.0, integers up to --min-int (default 10), the level in "95% CI", and [[placeholders]].
Writes check_numbers_report.csv in SHARE_DIR. Exit code 1 if anything is flagged.
Adapted from the Q1 project's hf_pipeline.

Published numbers from other papers (Markdown only). Wrap them in

    <!-- literature-numbers:start -->
    ... table rows / paragraphs quoting published values, each citing [Key] ...
    <!-- literature-numbers:end -->

Inside a region the unit is a table row, a list item or a paragraph. A unit's numbers are exempted only
if the unit cites at least one [Key], every key-like token in its brackets exists in
literature/references.md (--references), and it contains no [[R: ...]] placeholder. A unit that mixes a
[[R: placeholder with a citation, or cites an unknown key, is flagged and its numbers are not exempted.
A unit with no citation (caption, header, our own "This study" row) is checked against the sources like
any other text. Unbalanced or nested markers are flagged. The exempted count is printed per file.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import config as C

ALLOWLIST_FILE = Path(__file__).with_name("numbers_allowlist.txt")
SOURCE_PATTERNS = ("results.json", "testset_summary.json", "fetch_summary.json", "runtime_*.json")

NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?:st|nd|rd|th)?(?![\w])(\s?%)?")
HEADING_NUMBER = re.compile(r"^\s*#*\s*\d+(?:\.\d+)*\.?(?=\s+\S)")
VERSION = re.compile(r"\b\d+\.\d+\.\d+\b")
CITATION = re.compile(r"\[\s*\d+(?:\s*[,–—-]\s*\d+)*\s*\]")
PLACEHOLDER = re.compile(r"\[\[.*?\]\]")
LABEL_BEFORE = re.compile(r"(?:Table|Tables|Figure|Figures|Fig\.|Eq\.|Equation|Section|Step|Phase|"
                          r"Supplementary|Appendix|Algorithm|Prompt|CLAIM item|item)\s*$", re.I)
CI_LEVEL = re.compile(r"\s?%\s*(?:CI|confidence)", re.I)
REFERENCES_HEADING = re.compile(r"^\s*#*\s*(references|bibliography|reference list)\s*$", re.I)
IDENTIFIER = re.compile(r"\b\d{4}-\d{4}-\d{4}-\d{3}[\dX]\b|\b10\.\d{4,9}/\S+|https?://\S+|\S+@\S+"
                        r"|\b(?:PMID|arXiv):?\s*[\d.]+")

REFERENCES_FILE = C.PROJECT_DIR / "literature" / "references.md"
LIT_START = re.compile(r"^\s*<!--\s*literature-numbers:start\s*-->\s*$")
LIT_END = re.compile(r"^\s*<!--\s*literature-numbers:end\s*-->\s*$")
LIT_ANY = re.compile(r"literature-numbers:(?:start|end)")
R_PLACEHOLDER = re.compile(r"\[\[\s*R\s*:")
REF_ENTRY_KEY = re.compile(r"\*\*\[([A-Za-z][A-Za-z0-9]*\d{4}[A-Za-z0-9]*)\]\*\*")
BRACKET = re.compile(r"(?<!\[)\[([^\[\]]+)\](?!\])")
KEY_TOKEN = re.compile(r"\b[A-Z][A-Za-z]*\d{4}[A-Za-z0-9]*\b")
UNIT_START = re.compile(r"^\s*(?:\||[-*+]\s|\d+\.\s)")   # table row or list item starts a new unit


def load_reference_keys(path: Path) -> set[str]:
    """Citation keys defined as **[Key]** entries in literature/references.md."""
    if not path.exists():
        return set()
    return set(REF_ENTRY_KEY.findall(path.read_text(encoding="utf-8")))


def citation_keys(text: str) -> list[str]:
    """Key-like tokens (Author2020Word) inside single [...] brackets, placeholders removed."""
    text = PLACEHOLDER.sub(" ", text)
    return [k for b in BRACKET.findall(text) for k in KEY_TOKEN.findall(b)]


def md_units(path: Path) -> tuple[list[tuple[str, str, bool]], list[tuple[str, str]]]:
    """(location, text, in_literature_region) and marker errors (location, problem).

    Outside regions every non-empty line is its own item (unchanged behaviour). Inside a region the lines
    are grouped into units: a table row, a list item, or a paragraph (up to the next blank line)."""
    items, errors = [], []
    in_region, region_start, unit = False, 0, []

    def flush():
        if unit:
            first, last = unit[0][0], unit[-1][0]
            where = f"line {first}" if first == last else f"lines {first}-{last}"
            items.append((where, "\n".join(t for _, t in unit), True))
            unit.clear()

    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if REFERENCES_HEADING.match(line):
            break
        if LIT_START.match(line):
            if in_region:
                errors.append((f"line {i}", f"NESTED literature-numbers:start (region open since line {region_start})"))
            flush()
            in_region, region_start = True, i
            continue
        if LIT_END.match(line):
            if not in_region:
                errors.append((f"line {i}", "literature-numbers:end WITHOUT start"))
            flush()
            in_region = False
            continue
        if LIT_ANY.search(line):
            errors.append((f"line {i}", "MALFORMED literature-numbers marker (must be alone on its line)"))
        if not line.strip():
            flush()
            continue
        text = HEADING_NUMBER.sub(lambda m: " " * len(m.group()), line) if line.lstrip().startswith("#") else line
        if in_region:
            if UNIT_START.match(line):
                flush()
            unit.append((i, text))
        else:
            items.append((f"line {i}", text, False))
    flush()
    if in_region:
        errors.append((f"line {region_start}", "literature-numbers:start NEVER CLOSED"))
    return items, errors


def flatten_numbers(obj) -> list[float]:
    if isinstance(obj, bool):
        return []
    if isinstance(obj, (int, float)):
        return [float(obj)]
    if isinstance(obj, dict):
        return [x for v in obj.values() for x in flatten_numbers(v)]
    if isinstance(obj, (list, tuple)):
        return [x for v in obj for x in flatten_numbers(v)]
    return []


def load_sources(out_dir: Path, allowlist: Path) -> tuple[list[float], list[str]]:
    values, used = [], []
    for pat in SOURCE_PATTERNS:
        for p in sorted(out_dir.glob(pat)):
            values += flatten_numbers(json.loads(p.read_text()))
            used.append(p.name)
    if allowlist.exists():
        for line in allowlist.read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                values.append(float(line.replace(",", "")))
        used.append(allowlist.name)
    return values, used


def matches(token: str, decimals: int, values: list[float]) -> bool:
    x = float(token)
    tol = 1e-9 + 0.5 * 10 ** -(decimals + 6)
    for v in values:
        if abs(round(v, decimals) - x) < tol or abs(round(abs(v), decimals) - x) < tol:
            return True
        if abs(v) <= 1 and abs(round(abs(v) * 100, decimals) - x) < tol:
            return True
    return False


def manuscript_text(path: Path) -> list[tuple[str, str]]:
    """(location, text) for paragraphs and table cells, stopping at the reference list."""
    items = []
    if path.suffix.lower() == ".md":
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if REFERENCES_HEADING.match(line):
                break
            if line.strip():
                text = HEADING_NUMBER.sub(lambda m: " " * len(m.group()), line) if line.lstrip().startswith("#") else line
                items.append((f"line {i}", text))
        return items
    import docx
    d = docx.Document(str(path))
    for i, p in enumerate(d.paragraphs, 1):
        if REFERENCES_HEADING.match(p.text):
            break
        if p.text.strip():
            text = p.text
            if p.style.name.lower().startswith("heading") or (len(text) < 100 and not text.rstrip().endswith(".")):
                text = HEADING_NUMBER.sub(lambda m: " " * len(m.group()), text)
            items.append((f"paragraph {i}", text))
    for t, table in enumerate(d.tables, 1):
        for r, row in enumerate(table.rows, 1):
            seen = set()
            for c, cell in enumerate(row.cells, 1):
                if id(cell._tc) in seen or not cell.text.strip():
                    continue
                seen.add(id(cell._tc))
                items.append((f"table {t} row {r} col {c}", cell.text))
    return items


def numbers_in(text: str, min_int: int):
    masked = text
    for pat in (PLACEHOLDER, IDENTIFIER, VERSION, CITATION):
        masked = pat.sub(lambda m: " " * len(m.group()), masked)
    for m in NUM.finditer(masked):
        whole, frac, pct = m.group(1), m.group(2) or "", m.group(3) or ""
        if LABEL_BEFORE.search(masked[: m.start()]) or CI_LEVEL.match(masked[m.end(1):]):
            continue
        token = whole.replace(",", "") + frac
        decimals = len(frac) - 1 if frac else 0
        if not frac:
            n = int(token)
            if n <= min_int or (1900 <= n <= 2100 and not pct and "," not in whole):
                continue
        start = max(0, m.start() - 40)
        yield token, decimals, pct.strip(), text[start: m.end() + 40].replace("\n", " ")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manuscript", type=Path, nargs="+")
    ap.add_argument("--min-int", type=int, default=10)
    ap.add_argument("--out-dir", type=Path, default=C.SHARE_DIR)
    ap.add_argument("--allowlist", type=Path, default=ALLOWLIST_FILE)
    ap.add_argument("--references", type=Path, default=REFERENCES_FILE,
                    help="verified reference list; keys cited in literature-numbers regions must exist here")
    args = ap.parse_args(argv)

    values, used = load_sources(args.out_dir, args.allowlist)
    if "results.json" not in used:
        print("note: no results.json yet; every result number will be flagged")
    print(f"sources: {', '.join(used) or 'none'} ({len(values):,} values)")
    ref_keys = load_reference_keys(args.references)
    flagged, checked, exempted = [], 0, {}
    for path in args.manuscript:
        if path.suffix.lower() == ".md":
            units, marker_errors = md_units(path)
            for where, problem in marker_errors:
                flagged.append((f"{path.name} {where}", "", problem, ""))
        else:
            units = [(where, text, False) for where, text in manuscript_text(path)]
        n_exempt, n_regions_units = 0, 0
        for where, text, in_region in units:
            loc = f"{path.name} {where}"
            nums = list(numbers_in(text, args.min_int))
            no_cite_note = ""
            if in_region:
                n_regions_units += 1
                keys = citation_keys(text)
                unknown = sorted({k for k in keys if k not in ref_keys})
                has_r = bool(R_PLACEHOLDER.search(text))
                snippet = text[:80].replace("\n", " ")
                if keys and has_r:
                    flagged.append((loc, "", "LITERATURE UNIT MIXES [[R: PLACEHOLDER AND CITATION", snippet))
                    continue
                if unknown:
                    flagged.append((loc, "", f"UNKNOWN CITATION KEY(S) {', '.join(unknown)} "
                                             f"(not in {args.references.name})", snippet))
                    continue
                if keys:
                    n_exempt += len(nums)
                    continue
                no_cite_note = " (literature region, no [Key] in this unit)"
            for token, dec, pct, context in nums:
                checked += 1
                if not matches(token, dec, values):
                    flagged.append((loc, token + (pct and "%"), "NOT IN RESULTS" + no_cite_note, context))
        exempted[path.name] = n_exempt
        if n_regions_units or n_exempt:
            print(f"{path.name}: exempted {n_exempt:,} literature numbers "
                  f"({n_regions_units:,} units in literature-numbers regions)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = args.out_dir / "check_numbers_report.csv"
    with open(report, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["location", "number", "problem", "context"])
        w.writerows(flagged)
    print(f"checked {checked:,} numbers; exempted {sum(exempted.values()):,} cited literature numbers; "
          f"flagged {len(flagged):,}")
    for where, shown, why, context in flagged[:40]:
        print(f"  [{why}] {shown:>10}  {where}: ...{context}...")
    if len(flagged) > 40:
        print(f"  ... {len(flagged) - 40:,} more in {report}")
    if not flagged:
        print("PASS: every number traces to the pipeline outputs.")
    return 1 if flagged else 0


if __name__ == "__main__":
    sys.exit(main())
