"""Turn the ELLIPSE rubric (a Word table) into clean text for the grader prompt.

Run from the project folder:
    python3 scripts/make_rubric.py

The wording is copied as it is. Only the layout changes: one block per trait,
with its five levels listed from 5 down to 1, then the key terms.
"""

import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/ellipse/download/ELL_Rubrics.docx"
OUT = ROOT / "prompts/rubric.md"

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def text(el):
    """All the text inside one part of the Word file, with tidy spacing."""
    joined = "".join(t.text or "" for t in el.iter(W + "t"))
    return re.sub(r"\s+", " ", joined).strip()


body = ET.fromstring(zipfile.ZipFile(SRC).read("word/document.xml")).find(W + "body")

table = body.find(W + "tbl")
rows = [[text(c) for c in r.findall(W + "tc")] for r in table.findall(W + "tr")]
traits = rows[1][1:]          # Overall, Cohesion, Syntax, ...
levels = rows[2:]             # one row per score, 5 down to 1

lines = ["# Scoring rubric", ""]
for col, trait in enumerate(traits, start=1):
    lines.append(f"## {trait}")
    for row in levels:
        lines.append(f"- {row[0]}: {row[col]}")
    lines.append("")

# The notes under the table explain the terms the rubric uses.
notes = [text(p) for p in body.findall(W + "p")]
notes = [n for n in notes if n]
start = notes.index("Key Terms and Definitions")
lines.append("## Key terms")
for n in notes[start + 1:]:
    lines.append(f"- {n.lstrip('-')}")

OUT.parent.mkdir(exist_ok=True)
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Wrote {OUT}")
