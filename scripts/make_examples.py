"""Pick a few human-scored essays to show the scorer as examples.

Run from the project folder:
    python3 scripts/make_examples.py

Why: with only the rubric, the model gave almost every essay a 2. Showing it
real essays with their human scores teaches it what a 2.5 or a 4 looks like.

Rules for the pick:
- Only from the official TRAIN file, so the 200 test essays stay unseen.
- One essay for each Overall score from 2 to 4.5.
- Shorter essays (150 to 350 words), to keep the prompt small.
- Essays whose six trait scores are not all the same, so the model
  sees that traits can differ.
- A fixed seed, so the same essays are picked every time.
"""

import csv
import json
import random
from pathlib import Path

SEED = 224
LEVELS = ["2", "2.5", "3", "3.5", "4", "4.5"]
SIX = ["Cohesion", "Syntax", "Vocabulary", "Phraseology", "Grammar", "Conventions"]
TRAITS = ["Overall"] + SIX

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/ellipse/download/ELLIPSE_Final_github_train.csv"
OUT = ROOT / "prompts/score_examples.json"

csv.field_size_limit(10**9)
with open(SRC, newline="", encoding="utf-8", errors="replace") as f:
    rows = sorted(csv.DictReader(f), key=lambda r: r["text_id_kaggle"])

rng = random.Random(SEED)
examples = []
for level in LEVELS:
    pool = [
        r for r in rows
        if r["Overall"] == level
        and 150 <= len(r["full_text"].split()) <= 350
        and len({r[t] for t in SIX}) > 1
    ]
    r = rng.choice(pool)
    examples.append({
        "id": r["text_id_kaggle"],
        "topic": r["prompt"],
        "essay": r["full_text"],
        "scores": {t: float(r[t]) for t in TRAITS},
    })

rng.shuffle(examples)   # mixed order, so the model does not just copy the last one
OUT.write_text(json.dumps(examples, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Wrote {len(examples)} examples to {OUT}")
for ex in examples:
    print(f"  Overall {ex['scores']['Overall']}  {len(ex['essay'].split())} words  topic: {ex['topic']}")
