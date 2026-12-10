"""Compare the model's scores with the human scores.

Run from the project folder:
    python3 scripts/compare.py results/scores_base_20.csv

For each trait it prints:
  - the average model score and the average human score
  - the average gap between them (ignoring direction)
  - how often the model is within half a point of the human score
  - QWK, the usual agreement number for essay scoring (1 = perfect, 0 = chance)
"""

import csv
import sys

TRAITS = ["Overall", "Cohesion", "Syntax", "Vocabulary", "Phraseology", "Grammar", "Conventions"]


def qwk(a, b):
    """Quadratic weighted kappa on half-point scores from 1 to 5."""
    a = [round(x * 2) - 2 for x in a]   # 1.0 -> 0, 1.5 -> 1, ... 5.0 -> 8
    b = [round(x * 2) - 2 for x in b]
    k, n = 9, len(a)
    seen = [[0] * k for _ in range(k)]
    for x, y in zip(a, b):
        seen[x][y] += 1
    count_a = [sum(seen[i]) for i in range(k)]
    count_b = [sum(seen[i][j] for i in range(k)) for j in range(k)]
    top = bottom = 0.0
    for i in range(k):
        for j in range(k):
            weight = (i - j) ** 2 / (k - 1) ** 2
            top += weight * seen[i][j]
            bottom += weight * count_a[i] * count_b[j] / n
    return 1 - top / bottom if bottom else float("nan")


path = sys.argv[1]
with open(path, newline="", encoding="utf-8") as f:
    rows = [r for r in csv.DictReader(f) if r["model_Overall"] != ""]

print(f"{len(rows)} essays with usable scores, from {path}\n")
print(f"{'Trait':<12}{'Model avg':>10}{'Human avg':>11}{'Avg gap':>9}{'Within 0.5':>12}{'QWK':>7}")
for t in TRAITS:
    m = [float(r[f"model_{t}"]) for r in rows]
    h = [float(r[f"human_{t}"]) for r in rows]
    gap = sum(abs(x - y) for x, y in zip(m, h)) / len(rows)
    close = sum(abs(x - y) <= 0.5 for x, y in zip(m, h)) / len(rows)
    print(f"{t:<12}{sum(m)/len(m):>10.2f}{sum(h)/len(h):>11.2f}{gap:>9.2f}{close:>11.0%}{qwk(m, h):>8.2f}")

# A lazy grader gives every trait the same score. Count how often that happens.
six = TRAITS[1:]
flat_model = sum(len({r[f"model_{t}"] for t in six}) == 1 for r in rows)
flat_human = sum(len({r[f"human_{t}"] for t in six}) == 1 for r in rows)
print(f"\nEssays where all six trait scores are the same: model {flat_model}/{len(rows)}, human {flat_human}/{len(rows)}")
