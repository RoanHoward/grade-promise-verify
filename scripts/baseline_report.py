"""The baseline report: with no training, does the grader keep its promise?

Run from the project folder:
    python3 scripts/baseline_report.py results/baseline_v2_100.jsonl

Setup this report expects (the one chosen on Dec 1):
  - Qwen scores on the fine scale and writes three suggestions per essay,
    each with a target trait and a promised gain.
  - Haiku makes the edits and checks them. Qwen scores the revised essay.
  - Two placebos per essay: three words swapped for synonyms (a neutral
    change), and three sentences reworded (not neutral: it tends to tidy them).

"Real gain" = the target trait's score after the revision minus before.
"Noise bar" = the size that 9 out of 10 synonym-placebo changes stay within.
"Promised gain" = the promise read as a weighted average of the model's chances
    for each number ("promise_avg"), when the run recorded it. Older runs only
    have the number the grader wrote ("promised_gain"), and that is used then.
"Bundle" = all fixes of an essay applied together and scored once (newer runs).
"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SIX = ["Cohesion", "Syntax", "Vocabulary", "Phraseology", "Grammar", "Conventions"]
TRAITS = ["Overall"] + SIX


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def spread(xs):
    m = mean(xs)
    return (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5 if xs else float("nan")


def corr(a, b):
    """Correlation: 1 = they rise and fall together, 0 = no link."""
    if len(a) < 3 or max(a) == min(a) or max(b) == min(b):
        return float("nan")   # one side never varies, so there is nothing to compare
    ma, mb = mean(a), mean(b)
    sa = sum((x - ma) ** 2 for x in a) ** 0.5
    sb = sum((y - mb) ** 2 for y in b) ** 0.5
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb) if sa and sb else float("nan")


def rank_corr(a, b):
    """The same, but looking only at the order of the values (Spearman)."""
    def ranks(xs):
        order = sorted(range(len(xs)), key=lambda i: xs[i])
        out, i = [0.0] * len(xs), 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
                j += 1
            for k in range(i, j + 1):
                out[order[k]] = (i + j) / 2 + 1   # tied values share their average rank
            i = j + 1
        return out
    return corr(ranks(a), ranks(b))


def link(a, b):
    """Both correlations as text, or a plain reason when they cannot be worked out."""
    c, rc = corr(a, b), rank_corr(a, b)
    if c != c:
        return "n/a (every promise is the same number, or there are too few cases)"
    return f"correlation {c:+.2f}, by rank {rc:+.2f}"


def pct(k, n):
    return f"{k}/{n} = {k / n:.0%}" if n else "0/0"


def gain(r):
    return r["after"][r["trait"]] - r["before"][r["trait"]]


def is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x


def promise(r):
    """The promise that is judged: read as an average when the run recorded it, else as written."""
    return r["promise_avg"] if is_number(r.get("promise_avg")) else r["promised_gain"]


path = sys.argv[1]
records = []
with open(path, encoding="utf-8") as f:
    for line in f:
        try:
            r = json.loads(line)
        except ValueError:
            continue   # a line still being written by a run in progress
        if isinstance(r, dict):
            records.append(r)

essays = [r["essay_id"] for r in records if r.get("kind") == "essay_done"]
sugg = [r for r in records if r.get("kind") == "suggestion"]
done = [r for r in sugg if r.get("status") == "rescored"]
followed = [r for r in done if r.get("followed")]
placebos = {kind: [r for r in records if r.get("kind") == "placebo" and r.get("placebo_kind", "reword") == kind and r.get("after")]
            for kind in ("synonym", "reword")}
bundles = [r for r in records if r.get("kind") == "bundle"]
averaged = any(is_number(r.get("promise_avg")) for r in sugg)

print(f"File: {path}")
print(f"Essays: {len(essays)}   Suggestions: {len(sugg)}")
print(f"Carried out and scored again: {pct(len(done), len(sugg))}")
for why, k in Counter(r.get("why") for r in sugg if r.get("status") != "rescored").most_common():
    print(f"     set aside x{k}: {why}")
print(f"Fully followed (per the validator): {pct(len(followed), len(done))}")
print(f"Edits per revision: {mean([r['edits_kept'] for r in done]):.1f} kept of {mean([r['edits_listed'] for r in done]):.1f} listed"
      f"   | words left unchanged: {mean([r['similarity'] for r in done]):.1%}")
print("Promise judged below: " + ("read as a weighted average of the model's chances" if averaged
                                  else "the number the grader wrote (this file has no averaged promise)"))

# ---------- noise ----------
print("\nPLACEBOS (changes that were not meant to improve anything)")
bars = {}
for kind, label in (("synonym", "three words swapped for synonyms"), ("reword", "three sentences reworded")):
    moves = [r["after"][t] - r["before"][t] for r in placebos[kind] for t in SIX]
    if not moves:
        continue
    sizes = sorted(abs(m) for m in moves)
    bars[kind] = sizes[int(0.9 * (len(sizes) - 1))]
    print(f"  {label}: {len(placebos[kind])} essays")
    print(f"     average change in a trait score   {mean(moves):+.3f}")
    print(f"     spread of the changes             {spread(moves):.3f}")
    print(f"     9 out of 10 changes are within    {bars[kind]:.2f}")
if not bars:
    print("  None in this file (a run made without placebos, such as training data). No noise bar can be worked out.")
bar = bars.get("synonym", bars.get("reword", float("nan")))
noise_moves = [r["after"][t] - r["before"][t] for r in placebos["synonym"] or placebos["reword"] for t in SIX]


def block(name, recs):
    print(f"\n{name}: {len(recs)} suggestions")
    if not recs:
        return
    prom = [promise(r) for r in recs]
    real = [gain(r) for r in recs]
    others = [mean([r["after"][t] - r["before"][t] for t in SIX if t != r["trait"]]) for r in recs]
    positive = [(p, g) for p, g in zip(prom, real) if p > 0]
    noise_spread = spread(noise_moves)
    signal = (mean(real) - mean(noise_moves)) / noise_spread if noise_spread else float("nan")
    print(f"  Average promised gain                 {mean(prom):+.3f}")
    if averaged:
        wrote = [r["promised_gain"] for r in recs]
        print(f"  Average promise as the grader wrote it {mean(wrote):+.3f}   (wrote exactly 0: {pct(sum(w == 0 for w in wrote), len(wrote))})")
    print(f"  Average real gain                     {mean(real):+.3f}")
    if mean(real) > 0:
        ratio = mean(prom) / mean(real)
        if ratio >= 1:
            print(f"  The promise is this many times too big {ratio:.1f}x")
        else:
            print(f"  The promise is SMALLER than the real gain: {ratio:.0%} of it")
    print(f"  Average gap |promise - real|          {mean([abs(p - g) for p, g in zip(prom, real)]):.3f}")
    print(f"  Kept its word (real gain >= promise)  {pct(sum(g >= p for p, g in positive), len(positive))}")
    print(f"  Got at least half of the promise      {pct(sum(g >= p / 2 for p, g in positive), len(positive))}")
    if bar == bar:
        print(f"  Real gain beyond the noise bar ({bar:.2f}) {pct(sum(g > bar for g in real), len(real))}")
        print(f"  Score went down                       {pct(sum(g < -bar for g in real), len(real))}")
        print(f"  Signal against synonym-placebo noise  {signal:+.2f}" if signal == signal else "  Signal against synonym-placebo noise  n/a")
    else:
        print(f"  Real gain of +0.1 or more             {pct(sum(g >= 0.1 for g in real), len(real))}   (no placebos in this file, so no noise bar)")
        print(f"  Score went down by 0.1 or more        {pct(sum(g <= -0.1 for g in real), len(real))}")
    print(f"  Do bigger promises bring bigger gains? {link(prom, real)}")
    print(f"  Average change in the other 5 traits  {mean(others):+.3f}   (target minus others: {mean(real) - mean(others):+.3f})")
    print(f"  Average change in Overall             {mean([r['after']['Overall'] - r['before']['Overall'] for r in recs]):+.3f}")


block("ALL revisions that were scored again", done)
block("Only the FULLY FOLLOWED revisions (main result)", followed)

wrote_all = [r["promised_gain"] for r in sugg]
print(f"\nPromises as the grader wrote them: {dict(sorted(Counter(wrote_all).items()))}")
print(f"  Wrote exactly 0: {pct(sum(w == 0 for w in wrote_all), len(wrote_all))}   Different numbers used: {len(set(wrote_all))}")
if wrote_all and (sum(w == 0 for w in wrote_all) / len(wrote_all) >= 0.8 or len(set(wrote_all)) <= 2):
    print("  Watch out: this grader writes almost the same promise every time. A small gap then means little; look at the ordering.")
real_all = Counter(round(gain(r), 1) + 0.0 for r in done)
print(f"Real gains seen (rounded to 0.1): {dict(sorted(real_all.items()))}")

print("\nBy target trait (fully followed revisions):")
print(f"  {'Trait':<12}{'Count':>6}{'Promised':>10}{'Real':>9}{'Beyond noise':>14}{'Kept word':>11}")
for t in SIX:
    rs = [r for r in followed if r["trait"] == t]
    if rs:
        real = [gain(r) for r in rs]
        kept = sum(g >= promise(r) for g, r in zip(real, rs) if promise(r) > 0)
        print(f"  {t:<12}{len(rs):>6}{mean([promise(r) for r in rs]):>+10.2f}{mean(real):>+9.3f}"
              f"{(f'{sum(g > bar for g in real)}/{len(rs)}' if bar == bar else 'n/a'):>14}{f'{kept}/{len(rs)}':>11}")

# ---------- all fixes of an essay together ----------
if bundles:
    scored = [b for b in bundles if b.get("after") and b.get("before")]
    print(f"\nALL FIXES OF AN ESSAY TOGETHER (every fix applied, then scored once): {len(scored)} essays"
          + (f"   ({len(bundles) - len(scored)} could not be scored and are left out)" if len(scored) < len(bundles) else ""))
    if scored:
        total_prom, total_wrote, total_real, overall, fixes = [], [], [], [], []
        for b in scored:
            wrote = [w for w in (b.get("promised") or []) if is_number(w)]
            avgs = b.get("promise_avg") or []
            # Every promise counts. Each target trait's real gain counts once.
            total_prom.append(sum(avgs[i] if i < len(avgs) and is_number(avgs[i]) else w
                                  for i, w in enumerate(b.get("promised") or []) if is_number(w)))
            total_wrote.append(sum(wrote))
            total_real.append(sum(b["after"][t] - b["before"][t] for t in sorted(set(b.get("traits") or []))))
            overall.append(b["after"]["Overall"] - b["before"]["Overall"])
            fixes.append(len(b.get("traits") or []))
        made = [b["edits_made"] for b in scored if is_number(b.get("edits_made"))]
        print(f"  Fixes per essay                        {mean(fixes):.1f}" + (f"   (edits made: {mean(made):.1f})" if made else ""))
        print(f"  Promises added up, per essay           {mean(total_prom):+.3f}")
        if averaged:
            print(f"  The same, as the grader wrote them     {mean(total_wrote):+.3f}")
        print(f"  Real gain on the targeted traits       {mean(total_real):+.3f}   (each target trait counted once)")
        if mean(total_real) > 0:
            ratio = mean(total_prom) / mean(total_real)
            if ratio >= 1:
                print(f"  The promises are this many times too big {ratio:.1f}x")
            else:
                print(f"  The promises are SMALLER than the real gain: {ratio:.0%} of it")
        print(f"  Average gap |promises - real|          {mean([abs(p - g) for p, g in zip(total_prom, total_real)]):.3f}")
        print(f"  Bigger total promise, bigger total gain? {link(total_prom, total_real)}")
        print(f"  Average change in Overall              {mean(overall):+.3f}   (gained +0.1 or more: {pct(sum(o >= 0.1 for o in overall), len(overall))}, went down: {pct(sum(o < 0 for o in overall), len(overall))})")

# ---------- side check: does the ruler grade like a person? ----------
human_file = ROOT / "data/ellipse/test_200.csv"
if human_file.exists():
    csv.field_size_limit(10**9)
    with open(human_file, newline="", encoding="utf-8") as f:
        human = {r["text_id_kaggle"]: r for r in csv.DictReader(f)}
    first = {r["essay_id"]: r["before"] for r in records if r.get("kind") == "placebo"}
    first.update({r["essay_id"]: r["before"] for r in sugg})
    ids = [i for i in first if i in human]
    if ids:
        print(f"\nSIDE CHECK: the ruler's first scores against human scores, {len(ids)} essays")
        print(f"  {'Trait':<12}{'Model avg':>10}{'Human avg':>11}{'Avg gap':>9}{'Match':>8}")
        for t in TRAITS:
            m = [first[i][t] for i in ids]
            h = [float(human[i][t]) for i in ids]
            print(f"  {t:<12}{mean(m):>10.2f}{mean(h):>11.2f}{mean([abs(x - y) for x, y in zip(m, h)]):>9.2f}{corr(m, h):>8.2f}")
        print("  (Match is a correlation: 1 = same ordering as the humans, 0 = none.)")
