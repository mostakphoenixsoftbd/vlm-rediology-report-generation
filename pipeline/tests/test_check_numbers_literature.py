"""check_numbers.py literature-numbers regions, on synthetic Markdown only (no MIMIC data)."""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import check_numbers as CN  # noqa: E402

START = "<!-- literature-numbers:start -->"
END = "<!-- literature-numbers:end -->"
REFS = """# Verified references

- **[Smith2020Model]** Smith A, et al. A model. 2020. doi:10.1/x
- **[Doe2023Bench]** Doe B, et al. A benchmark. 2023. arXiv:2301.00001
"""


def run(tmp_path, body, results=None, capsys=None):
    out = tmp_path / "share"
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(results or {"bleu": 0.1234, "n": 2845}))
    refs = tmp_path / "references.md"
    refs.write_text(REFS, encoding="utf-8")
    allow = tmp_path / "allow.txt"
    allow.write_text("14\n")
    ms = tmp_path / "ms.md"
    ms.write_text(body, encoding="utf-8")
    code = CN.main([str(ms), "--out-dir", str(out), "--allowlist", str(allow), "--references", str(refs)])
    with open(out / "check_numbers_report.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    printed = capsys.readouterr().out if capsys else ""
    return code, rows, printed


def test_without_markers_literature_numbers_are_flagged(tmp_path):
    code, rows, _ = run(tmp_path, "R2Gen reported BLEU-4 0.103 [Smith2020Model].\n")
    assert code == 1
    assert [r["number"] for r in rows] == ["0.103"]


def test_cited_table_rows_and_paragraphs_are_exempted_and_counted(tmp_path, capsys):
    body = f"""Our BLEU-4 was 0.123 on 2,845 studies.

{START}

Published models reach BLEU-4 23.1 and ROUGE-L 38.4
on 2,461 images [Doe2023Bench].

| Model | BLEU-4 | ROUGE-L |
| --- | --- | --- |
| R2Gen [Smith2020Model] | 0.103 | 0.277 |
| Other [proposed Smith2020Model; values also in Doe2023Bench] | 11.4 | 26.5 |

{END}
"""
    code, rows, out = run(tmp_path, body, capsys=capsys)
    assert code == 0, rows
    assert rows == []
    # 3 numbers in the paragraph + 2 + 2 in the rows
    assert "ms.md: exempted 7 literature numbers" in out
    assert "PASS" in out


def test_region_unit_without_citation_is_checked_normally(tmp_path):
    body = f"""{START}

Caption with 14 observations and a stray 55.5 value.

| Model | BLEU-4 |
| --- | --- |
| R2Gen [Smith2020Model] | 0.103 |
| This study | 0.123 |
| Uncited prior model | 0.999 |

{END}
"""
    code, rows, _ = run(tmp_path, body)
    assert code == 1
    flagged = {r["number"]: r["problem"] for r in rows}
    assert set(flagged) == {"55.5", "0.999"}          # 14 (allowlist) and 0.123 (results) pass
    assert all("no [Key] in this unit" in p for p in flagged.values())


def test_placeholder_mixed_with_citation_is_refused(tmp_path):
    body = f"""{START}

R2Gen reported 0.103 [Smith2020Model], whereas we obtained [[R: sources.m1.BLEU_4]].

{END}
"""
    code, rows, _ = run(tmp_path, body)
    assert code == 1
    assert len(rows) == 1 and "MIXES [[R: PLACEHOLDER AND CITATION" in rows[0]["problem"]


def test_our_row_with_placeholders_but_no_citation_is_not_exempted(tmp_path):
    body = f"""{START}

| Model | BLEU-4 | n |
| --- | --- | --- |
| This study | [[R: sources.m1.BLEU_4]] | 999 |

{END}
"""
    code, rows, _ = run(tmp_path, body)
    assert code == 1
    assert [r["number"] for r in rows] == ["999"]


def test_after_results_exist_our_numbers_in_region_still_need_sources(tmp_path):
    body = f"""{START}

| Model | BLEU-4 |
| --- | --- |
| This study | 0.456 |

{END}
"""
    code, rows, _ = run(tmp_path, body)
    assert code == 1 and rows[0]["number"] == "0.456"


def test_unknown_citation_key_is_refused(tmp_path):
    body = f"""{START}

Model X reached 41.7 [Smith2020Model; Ghost2024Paper].

{END}
"""
    code, rows, _ = run(tmp_path, body)
    assert code == 1
    assert len(rows) == 1 and "Ghost2024Paper" in rows[0]["problem"]


def test_numeric_or_non_key_brackets_do_not_count_as_citations(tmp_path):
    body = f"""{START}

Model X reached 41.7 [12] (see notes [model zoo]).

{END}
"""
    code, rows, _ = run(tmp_path, body)
    assert code == 1 and rows[0]["number"] == "41.7"


def test_unclosed_region_is_flagged(tmp_path):
    code, rows, _ = run(tmp_path, f"{START}\n\nModel X reached 41.7 [Smith2020Model].\n")
    assert code == 1
    assert any("NEVER CLOSED" in r["problem"] for r in rows)


def test_end_without_start_and_nested_start_are_flagged(tmp_path):
    body = f"""{END}

{START}
{START}
Model X reached 41.7 [Smith2020Model].
{END}
"""
    code, rows, _ = run(tmp_path, body)
    problems = " | ".join(r["problem"] for r in rows)
    assert code == 1
    assert "WITHOUT start" in problems and "NESTED" in problems


def test_marker_must_be_alone_on_its_line(tmp_path):
    body = f"Text {START} with 41.7 [Smith2020Model].\n"
    code, rows, _ = run(tmp_path, body)
    problems = " | ".join(r["problem"] for r in rows)
    assert code == 1 and "MALFORMED" in problems and "NOT IN RESULTS" in problems


def test_reference_keys_and_citation_parsing():
    assert CN.citation_keys("x [Chen2020R2Gen; proposed StanfordAIMI2024RRGZoo] [[R: Foo2020Bar]] [3-5]") == [
        "Chen2020R2Gen", "StanfordAIMI2024RRGZoo"]


def test_lines_outside_regions_keep_per_line_locations(tmp_path):
    body = "Intro.\n\nValue 77.7 here.\n"
    code, rows, _ = run(tmp_path, body)
    assert code == 1 and rows[0]["location"] == "ms.md line 3"
