"""Split a MIMIC-CXR free-text report into sections and return the FINDINGS text.

Adapted from MIT-LCP mimic-cxr/txt/section_parser.py (Johnson et al.): same header pattern
(a line starting with one space and an upper-case name followed by a colon) and the same idea of
normalising frequent header variants. Only the findings/impression mapping is needed here.
"""
from __future__ import annotations

import re

P_SECTION = re.compile(r"\n ([A-Z ()/,-]+):\s", re.DOTALL)

# Header variants -> canonical name (lower case keys). Combined findings/impression headers count as
# impression, as in the MIT-LCP parser; such reports therefore have no separate findings section.
NORMALISE = {
    "finding": "findings",
    "findings": "findings",
    "findings and impression": "impression",
    "findings/impression": "impression",
    "findings and impressions": "impression",
    "impression": "impression",
    "impressions": "impression",
    "conclusion": "impression",
    "summary": "impression",
}


def split_sections(text: str) -> dict[str, str]:
    """Return {canonical section name: text}. Repeated sections are concatenated in order."""
    text = "\n" + text.replace("\r\n", "\n")
    names, bodies = [], []
    s = P_SECTION.search(text)
    if s is None:
        return {"full report": text.strip()}
    names.append("preamble")
    bodies.append(text[: s.start(1)])
    while s:
        name = s.group(1).strip().lower()
        start = s.end()
        skip = text[start:].find("\n")
        s = P_SECTION.search(text, start + max(skip, 0))
        end = len(text) if s is None else s.start()
        names.append(NORMALISE.get(name, name))
        bodies.append(text[start:end])
    out: dict[str, str] = {}
    for n, b in zip(names, bodies):
        b = " ".join(b.split())
        if b:
            out[n] = f"{out[n]} {b}" if n in out else b
    return out


def findings(text: str) -> str | None:
    """The findings section, whitespace-normalised, or None if the report has none."""
    return split_sections(text).get("findings") or None
