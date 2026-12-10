"""Report for the design test: which design and scale give the clearest signal?

Run from the project folder:
    python3 scripts/design_report.py results/design_test_10.jsonl

For each score scale and each suggestion design it shows:
  Carried out   suggestions that were fully made and scored again
  Promises      which promised gains the grader used (is it still one fixed number?)
  Real gain     average change in the target trait
  Signal        the real gain measured against the placebo noise (see below)
  Kept word     real gain at least the promise, counted only where the promise was above 0
  Others        average change in the five traits that were not the target

Placebo = three sentences reworded with no fix intended. It gives the noise level
for that scale: how much a trait score moves when nothing was meant to improve.

Signal = (average real gain - average placebo change) / spread of placebo changes.
  About 0 means a real fix moves the score no more than a fake one.
  1 or more means real fixes clearly stand out from the noise.
"Beyond noise" counts revisions whose gain is larger than 9 out of 10 placebo changes.
"""

import json
import sys
from collections import Counter

SIX = ["Cohesion", "Syntax", "Vocabulary", "Phraseology", "Grammar", "Conventions"]


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def spread(xs):
    m = mean(xs)
    return (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5 if xs else float("nan")


def pct(k, n):
    return f"{k}/{n} = {k / n:.0%}" if n else "0/0"


def rounded(counter):
    return dict(sorted((round(k, 1), v) for k, v in Counter(round(x, 1) for x in counter).items()))


path = sys.argv[1]
with open(path, encoding="utf-8") as f:
    records = [json.loads(line) for line in f if line.strip()]

summary = []
for scale in ["half", "fine"]:
    recs = [r for r in records if r["scale"] == scale]
    essays = {r["essay_id"] for r in recs if r["kind"] == "essay_done"}
    if not essays:
        continue
    print(f"\n==================== {scale.upper()} SCALE, {len(essays)} essays ====================")

    # Noise is measured with the sentence-rewording placebo, the one every run has.
    placebo = [r for r in recs if r["kind"] == "placebo" and r["after"] and r.get("placebo_kind", "reword") == "reword"]
    synonym = [r for r in recs if r["kind"] == "placebo" and r["after"] and r.get("placebo_kind") == "synonym"]
    if synonym:
        s_moves = [r["after"][t] - r["before"][t] for r in synonym for t in SIX]
        print(f"SYNONYM PLACEBO (three words swapped), {len(synonym)} essays: average change {mean(s_moves):+.3f}, spread {spread(s_moves):.3f}")
    moves = [r["after"][t] - r["before"][t] for r in placebo for t in SIX]
    noise_mean, noise_spread = mean(moves), spread(moves)
    sizes = sorted(abs(m) for m in moves)
    bar = sizes[int(0.9 * (len(sizes) - 1))] if sizes else float("nan")
    print(f"PLACEBO (noise level), {len(placebo)} essays, {len(moves)} trait scores:")
    print(f"   average change                    {noise_mean:+.3f}")
    print(f"   spread of the changes             {noise_spread:.3f}")
    print(f"   9 out of 10 changes are within    {bar:.2f}")

    for design in ["free", "thorough", "one", "three"]:
        sugg = [r for r in recs if r["kind"] == "suggestion" and r["design"] == design]
        if not sugg:
            continue
        done = [r for r in sugg if r["status"] == "rescored"]
        print(f"\n  Design '{design}': {len(sugg)} suggestions")
        print(f"   carried out and scored again      {pct(len(done), len(sugg))}")
        for why, k in Counter(r.get("why") for r in sugg if r["status"] != "rescored").most_common():
            print(f"        set aside x{k}: {why}")
        print(f"   promises used                     {dict(sorted(Counter(r['promised_gain'] for r in sugg).items()))}")
        if not done:
            continue
        real = [r["after"][r["trait"]] - r["before"][r["trait"]] for r in done]
        prom = [r["promised_gain"] for r in done]
        signal = (mean(real) - noise_mean) / noise_spread if noise_spread else float("nan")
        beyond = sum(g > bar for g in real)
        others = [mean([r["after"][t] - r["before"][t] for t in SIX if t != r["trait"]]) for r in done]
        positive = [(p, g) for p, g in zip(prom, real) if p > 0]
        print(f"   average promised gain             {mean(prom):+.2f}")
        print(f"   average real gain (target trait)  {mean(real):+.3f}")
        print(f"   SIGNAL against placebo noise      {signal:+.2f}")
        print(f"   gain beyond noise                 {pct(beyond, len(real))}")
        print(f"   average gap |promise - real|      {mean([abs(p - g) for p, g in zip(prom, real)]):.2f}")
        print(f"   kept its word (promise above 0)   {pct(sum(g >= p for p, g in positive), len(positive))}")
        print(f"   average change, other five traits {mean(others):+.3f}   (target minus others: {mean(real) - mean(others):+.3f})")
        print(f"   real gains seen (to 0.1)          {rounded(real)}")
        sims = [r["similarity"] for r in done if r.get("similarity") is not None]
        print(f"   words left unchanged              {mean(sims):.1%}")
        if design in ("free", "thorough"):
            print(f"   edits kept / listed per revision  {mean([r['edits_kept'] for r in done]):.1f} / {mean([r['edits_listed'] for r in done]):.1f}"
                  f"   | fully followed: {pct(sum(r['followed'] for r in done), len(done))}")
        summary.append((scale, design, len(done), len(sugg), mean(real), signal, beyond / len(real), mean(real) - mean(others)))

print("\n==================== SIDE BY SIDE ====================")
print(f"{'Scale':<8}{'Design':<8}{'Carried out':>12}{'Real gain':>11}{'Signal':>8}{'Beyond noise':>14}{'Target-others':>15}")
for scale, design, d, n, gain, signal, beyond, spec in summary:
    print(f"{scale:<8}{design:<8}{f'{d}/{n}':>12}{gain:>+11.3f}{signal:>+8.2f}{beyond:>14.0%}{spec:>+15.3f}")
