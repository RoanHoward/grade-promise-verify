"""Add-on to ruler_test.py: two quick questions, on the same 40 training essays.

    python scripts/ruler_bundle.py results/ruler_src.jsonl

1. Repeat check. The pipeline saved a score for every text; ruler_test.py scored the
   same texts again with the same scorer ("now"). How far apart are the two?
2. Bundle. Apply all three fixes of an essay at once and score that. Is the gain
   bigger and clearer than for one fix?
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor

from common import ROOT, SIX, TRAITS, read_csv
from gpu_llm import GpuLLM
from loop import apply_edits
from ruler_test import TRAIN_CSV, Rulers, mean, sd

src = [json.loads(l) for l in (ROOT / sys.argv[1]).read_text(encoding="utf-8").splitlines() if l.strip()]
by_id = {r["text_id_kaggle"]: r for r in read_csv(TRAIN_CSV)}
done = {}
for line in (ROOT / "results/ruler_test_scores.jsonl").read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    done[(r["variant"], r["key"])] = r["scores"]

# 1. Repeat check
diffs, counter = [], {}
seen_orig = set()
for r in src:
    if r["kind"] not in ("suggestion", "placebo") or not r.get("after"):
        continue
    n = counter[r["essay_id"]] = counter.get(r["essay_id"], 0) + 1
    pairs = [(done.get(("now", f"rev|{r['essay_id']}|{n}")), r["after"])]
    if r["essay_id"] not in seen_orig:
        seen_orig.add(r["essay_id"])
        pairs.append((done.get(("now", f"orig|{r['essay_id']}")), r["before"]))
    for again, first in pairs:
        if again:
            diffs += [abs(again[t] - first[t]) for t in TRAITS]
share = lambda xs, f: f"{100 * sum(1 for x in xs if f(x)) / len(xs):.1f}%"
print(f"Repeat check, same text scored twice by the same scorer ({len(diffs)} trait scores):")
print(f"  average difference {mean(diffs):.3f}; exactly the same {share(diffs, lambda x: x < 0.005)}; "
      f"off by 0.05 or more {share(diffs, lambda x: x >= 0.05)}; off by 0.1 or more {share(diffs, lambda x: x >= 0.1)}; biggest {max(diffs):.2f}")

# 2. Bundle: all fixes of an essay at once
bundles = {}
for r in src:
    if r["kind"] == "suggestion" and r.get("after"):
        b = bundles.setdefault(r["essay_id"], {"edits": [], "traits": [], "promised": 0.0})
        b["edits"] += r["edits"]
        b["traits"].append(r["trait"])
        b["promised"] += r["promised_gain"]
bundles = {e: b for e, b in bundles.items() if len(b["traits"]) >= 2}
texts = {}
for e, b in bundles.items():
    revised, made = apply_edits(by_id[e]["full_text"], b["edits"])
    b["made"] = len(made)
    texts[e] = (by_id[e]["prompt"], revised)

rulers = Rulers(GpuLLM(), json.loads((ROOT / "prompts/score_examples_contrast.json").read_text(encoding="utf-8")))
print(f"\nBundle: all fixes of an essay applied together ({len(bundles)} essays, {mean([b['made'] for b in bundles.values()]):.0f} edits each, "
      f"promises add up to {mean([b['promised'] for b in bundles.values()]):+.2f} per essay)")
print(f"{'version':<11}{'Overall gain':>13}{'target traits':>15}{'all six':>9}{'>= +0.1 (Overall)':>19}{'went down':>11}{'singles added up':>18}")
for variant in ["now", "examples", "per_trait"]:
    with ThreadPoolExecutor(max_workers=32) as pool:
        scored = dict(zip(texts, pool.map(lambda e: rulers.score(variant, *texts[e]), texts)))
    overall, target, six, singles = [], [], [], []
    counter = {}
    single_gain = {}
    for r in src:
        if r["kind"] not in ("suggestion", "placebo") or not r.get("after"):
            continue
        n = counter[r["essay_id"]] = counter.get(r["essay_id"], 0) + 1
        if r["kind"] == "suggestion":
            a, b0 = done.get((variant, f"rev|{r['essay_id']}|{n}")), done.get((variant, f"orig|{r['essay_id']}"))
            if a and b0:
                single_gain.setdefault(r["essay_id"], []).append(a["Overall"] - b0["Overall"])
    for e, b in bundles.items():
        after, before = scored[e], done.get((variant, f"orig|{e}"))
        if not after or not before:
            continue
        overall.append(after["Overall"] - before["Overall"])
        target.append(mean([after[t] - before[t] for t in set(b["traits"])]))
        six.append(mean([after[t] - before[t] for t in SIX]))
        singles.append(sum(single_gain.get(e, [])))
    print(f"{variant:<11}{mean(overall):>+13.3f}{mean(target):>+15.3f}{mean(six):>+9.3f}{share(overall, lambda x: x >= 0.1):>19}{share(overall, lambda x: x < 0):>11}{mean(singles):>+18.3f}")
