"""Pick a fixed set of 200 ELLIPSE essays to use as our test set.

Run from the project folder:
    python3 scripts/make_test_set.py

- Takes essays from the official ELLIPSE *test* file, so the official
  *train* file stays free for training later.
- Uses a fixed seed, so the same 200 essays come out every time.
- Keeps only the essay, its prompt, and the human scores. The student
  background columns (gender, race, income) are left out on purpose, so
  they can never reach a model prompt.
"""

import csv
import random
from pathlib import Path

SEED = 224
N = 200

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/ellipse/test_extracted/ELLIPSE_Final_github_test.csv"
OUT = ROOT / "data/ellipse/test_200.csv"

TRAITS = ["Overall", "Cohesion", "Syntax", "Vocabulary", "Phraseology", "Grammar", "Conventions"]
KEEP = ["text_id_kaggle", "prompt", "full_text"] + TRAITS

csv.field_size_limit(10**9)

with open(SRC, newline="", encoding="utf-8", errors="replace") as f:
    rows = list(csv.DictReader(f))

# Sort first so the pick does not depend on the order of the file.
rows.sort(key=lambda r: r["text_id_kaggle"])
picked = random.Random(SEED).sample(rows, N)
picked.sort(key=lambda r: r["text_id_kaggle"])

with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=KEEP)
    w.writeheader()
    for r in picked:
        w.writerow({k: r[k] for k in KEEP})

print(f"Wrote {len(picked)} essays to {OUT}")
