"""Does the fine score still grade like a person? Compare both rulers with human scores.

Run from the project folder:
    .venv/bin/python scripts/check_fine_scale.py

It scores 30 essays from the TRAIN file with the half-point ruler and with the
fine ruler, then compares each with the human scores. The essays are not the
six examples, not the 10 design-test essays, and not the 200 test essays.

Saves every score to results/fine_scale_check.csv.
"""

import csv
import json
import random

from common import LLM, ROOT, TRAITS, read_csv, score_essay

SEED = 2241
N = 30


def mean(xs):
    return sum(xs) / len(xs)


def pearson(a, b):
    ma, mb = mean(a), mean(b)
    sa = sum((x - ma) ** 2 for x in a) ** 0.5
    sb = sum((y - mb) ** 2 for y in b) ** 0.5
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb) if sa and sb else float("nan")


used = {ex["id"] for ex in json.loads((ROOT / "prompts/score_examples.json").read_text(encoding="utf-8"))}
used |= {r["text_id_kaggle"] for r in read_csv("data/ellipse/dev_10.csv")}
rows = sorted(read_csv("data/ellipse/download/ELLIPSE_Final_github_train.csv"), key=lambda r: r["text_id_kaggle"])
rows = [r for r in rows if r["text_id_kaggle"] not in used]
essays = random.Random(SEED).sample(rows, N)

llm = LLM()
out = []
for i, r in enumerate(essays, start=1):
    half, _ = score_essay(llm, r["prompt"], r["full_text"], scale="half")
    fine, _ = score_essay(llm, r["prompt"], r["full_text"], scale="fine")
    if half and fine:
        out.append({"id": r["text_id_kaggle"],
                    **{f"human_{t}": float(r[t]) for t in TRAITS},
                    **{f"half_{t}": half[t] for t in TRAITS},
                    **{f"fine_{t}": fine[t] for t in TRAITS}})
    print(f"{i}/{N} done", flush=True)

path = ROOT / "results/fine_scale_check.csv"
with open(path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)

print(f"\n{len(out)} essays scored with both rulers. Saved to {path}")
print("Agreement with human scores (correlation: 1 = same ordering, 0 = none) and average gap:")
print(f"  {'Trait':<12}{'half corr':>10}{'fine corr':>10}{'half gap':>10}{'fine gap':>10}")
for t in TRAITS:
    h = [o[f"human_{t}"] for o in out]
    a = [o[f"half_{t}"] for o in out]
    b = [o[f"fine_{t}"] for o in out]
    print(f"  {t:<12}{pearson(a, h):>10.2f}{pearson(b, h):>10.2f}"
          f"{mean([abs(x - y) for x, y in zip(a, h)]):>10.2f}{mean([abs(x - y) for x, y in zip(b, h)]):>10.2f}")
both = [(o[f"half_{t}"], o[f"fine_{t}"]) for o in out for t in TRAITS]
print(f"\nHalf-point ruler and fine ruler agree with each other: correlation {pearson([x for x, _ in both], [y for _, y in both]):.2f}")
print(f"Different fine scores seen: {len({y for _, y in both})} (half-point ruler: {len({x for x, _ in both})})")
