"""Pick 10 essays for trying out design ideas.

Run from the project folder:
    python3 scripts/make_dev_set.py

Why a separate set: the 200 test essays are for the final numbers only. If we
tuned the design on them, those numbers would look better than they are.

- Taken from the official TRAIN file.
- Never one of the six example essays the scorer is shown.
- Two essays at each Overall score of 2, 2.5, 3, 3.5 and 4, so there is room to gain.
- Typical length (250 to 550 words). Fixed seed, so the pick never changes.
"""

import csv
import json
import random
from pathlib import Path

SEED = 2240
LEVELS = ["2", "2.5", "3", "3.5", "4"]
TRAITS = ["Overall", "Cohesion", "Syntax", "Vocabulary", "Phraseology", "Grammar", "Conventions"]
KEEP = ["text_id_kaggle", "prompt", "full_text"] + TRAITS

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/ellipse/download/ELLIPSE_Final_github_train.csv"
OUT = ROOT / "data/ellipse/dev_10.csv"

examples = {ex["id"] for ex in json.loads((ROOT / "prompts/score_examples.json").read_text(encoding="utf-8"))}

csv.field_size_limit(10**9)
with open(SRC, newline="", encoding="utf-8", errors="replace") as f:
    rows = sorted(csv.DictReader(f), key=lambda r: r["text_id_kaggle"])

rng = random.Random(SEED)
picked = []
for level in LEVELS:
    pool = [r for r in rows
            if r["Overall"] == level
            and r["text_id_kaggle"] not in examples
            and 250 <= len(r["full_text"].split()) <= 550]
    picked += rng.sample(pool, 2)

with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=KEEP)
    w.writeheader()
    for r in picked:
        w.writerow({k: r[k] for k in KEEP})

print(f"Wrote {len(picked)} essays to {OUT}")
for r in picked:
    print(f"  Overall {r['Overall']:<4} {len(r['full_text'].split())} words  {r['prompt']}")
