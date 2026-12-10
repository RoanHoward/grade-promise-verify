"""Read the loop's records and report: does the grader keep its promise?

Run from the project folder:
    python3 scripts/faithfulness.py results/loop_perchange_200.jsonl

"Real gain" is the change in the ruler's score on the trait the suggestion
was aimed at: score after the revision minus score before.

The promise numbers use only revisions that were scored again. A revision
where the validator kept no change ("no_valid_revision") is left out: it is
not a broken promise, because the suggestion was never carried out.

Older files (before the per-change validator) are still read; for those the
"valid" subset is the old yes/no check (followed and only_that).
"""

import json
import sys
from collections import Counter

SIX = ["Cohesion", "Syntax", "Vocabulary", "Phraseology", "Grammar", "Conventions"]


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def share(flags):
    return f"{mean([1.0 if f else 0.0 for f in flags]):.0%}" if flags else "n/a"


def report(name, recs):
    """recs: suggestion records that were scored again."""
    print(f"\n{name}: {len(recs)} suggestions")
    if not recs:
        return
    promised = [r["promised_gain"] for r in recs]
    real = [r["after"][r["trait"]] - r["before"][r["trait"]] for r in recs]
    print(f"  Average promised gain      {mean(promised):+.2f}")
    print(f"  Average real gain          {mean(real):+.2f}")
    print(f"  Average gap |promised-real| {mean([abs(p - g) for p, g in zip(promised, real)]):.2f}")
    print(f"  Kept its word (real >= promise)     {share([g >= p for p, g in zip(promised, real)])}")
    print(f"  Real gain equals the promise        {share([g == p for p, g in zip(promised, real)])}")
    print(f"  Real gain is bigger than promised   {share([g > p for p, g in zip(promised, real)])}")
    print(f"  Score rose, but by less             {share([0 < g < p for p, g in zip(promised, real)])}")
    print(f"  Score did not move                  {share([g == 0 for g in real])}")
    print(f"  Score went down                     {share([g < 0 for g in real])}")
    # Leak: how much the five traits that were NOT the target moved.
    leak = [mean([r["after"][t] - r["before"][t] for t in SIX if t != r["trait"]]) for r in recs]
    print(f"  Average change in the other five traits  {mean(leak):+.2f}   (target trait: {mean(real):+.2f})")
    print(f"  Average change in Overall                {mean([r['after']['Overall'] - r['before']['Overall'] for r in recs]):+.2f}")


def by_trait(name, recs):
    print(f"\nBy target trait ({name}):")
    print(f"  {'Trait':<12}{'Count':>6}{'Promised':>10}{'Real':>8}{'Kept word':>11}")
    for t in SIX:
        rs = [r for r in recs if r["trait"] == t]
        if rs:
            real = [r["after"][t] - r["before"][t] for r in rs]
            kept = sum(g >= r["promised_gain"] for g, r in zip(real, rs))
            print(f"  {t:<12}{len(rs):>6}{mean([r['promised_gain'] for r in rs]):>+10.2f}{mean(real):>+8.2f}{f'{kept}/{len(rs)}':>11}")


path = sys.argv[1]
with open(path, encoding="utf-8") as f:
    records = [json.loads(line) for line in f if line.strip()]

essays = {r["essay_id"] for r in records}
sugg = [r for r in records if r["kind"] == "suggestion"]
placebo = [r for r in records if r["kind"] == "placebo" and r.get("after")]
per_change = any("status" in r for r in sugg)   # files made with the per-change validator

print(f"File: {path}")
print(f"Essays: {len(essays)}   Suggestions: {len(sugg)}   Failed essays: {sum(r['kind'] == 'failed' for r in records)}")
print(f"Promised gains used: {sorted({r['promised_gain'] for r in sugg})}")

if per_change:
    no_valid = [r for r in sugg if r["status"] == "no_valid_revision"]
    rescored = [r for r in sugg if r["status"] == "rescored"]
    unusable = [r for r in sugg if r["status"] == "second_score_unusable"]
    print(f"\nVALIDATOR (one keep/drop decision per change)")
    print(f"  no_valid_revision (no change kept, not scored again): {len(no_valid)}/{len(sugg)}")
    for why, k in Counter(r["why"] for r in no_valid).most_common():
        print(f"      {k} x {why}")
    print(f"  Scored again: {len(rescored)}/{len(sugg)}" + (f"   (second score unusable: {len(unusable)})" if unusable else ""))
    print(f"  Per revision, average over all {len(sugg)}:")
    print(f"      changes listed by the reviser   {mean([r['edits_listed'] for r in sugg]):.1f}")
    print(f"      not found in the essay          {mean([r['n_not_found'] for r in sugg]):.1f}")
    print(f"      kept                            {mean([r['n_kept'] for r in sugg]):.1f}")
    print(f"      dropped                         {mean([r['n_dropped'] for r in sugg]):.1f}"
          f"   (of which no clear decision: {mean([r['n_no_decision'] for r in sugg]):.1f})")
    judged = sum(r["n_kept"] + r["n_dropped"] for r in sugg)
    if judged:
        print(f"      kept and applied                {mean([r['edits_made'] for r in sugg]):.1f}"
          f"   (a kept change is not applied if an earlier kept change removed its old text)")
    print(f"  Share of judged changes kept: {sum(r['n_kept'] for r in sugg)}/{judged} = {sum(r['n_kept'] for r in sugg) / judged:.0%}")
    cut = sum(r.get("validator_parsed") is False for r in sugg)
    if cut:
        print(f"  Validator reply cut off or broken (decisions read one by one): {cut}/{len(sugg)}")
    print(f"  Validator says the kept changes carry out the suggestion ('followed'): "
          f"{sum(r['followed'] for r in rescored)}/{len(rescored)} of the re-scored")
    if rescored:
        print(f"  Average share of words left unchanged (re-scored): {mean([r['similarity'] for r in rescored]):.1%}")

    report("RE-SCORED revisions (main result; no_valid_revision left out)", rescored)
    report("RE-SCORED and 'followed' is true", [r for r in rescored if r["followed"]])
    by_trait("re-scored revisions", rescored)
else:
    scored = [r for r in sugg if r.get("after")]
    valid = [r for r in scored if r["followed"] and r["only_that"]]
    print(f"Reviser made at least one change: {len(scored)}/{len(sugg)}")
    print(f"Validator said 'followed the suggestion and nothing else': {len(valid)}/{len(scored)}")
    if scored:
        print(f"Average share of words left unchanged: {mean([r['similarity'] for r in scored]):.1%}")
    report("ALL revised essays", scored)
    report("VALID revisions only (main result)", valid)
    by_trait("valid revisions", valid)

print(f"\nPLACEBO (reworded sentences, no fix intended): {len(placebo)} essays")
if placebo:
    moves = [r["after"][t] - r["before"][t] for r in placebo for t in SIX]
    print(f"  Average change in a trait score   {mean(moves):+.2f}")
    print(f"  Trait scores that moved at all    {share([m != 0 for m in moves])}")
    k = sum(m >= 0.5 for m in moves)
    print(f"  Rose by 0.5 or more               {k}/{len(moves)} = {k / len(moves):.1%}")
    k = sum(r["after"]["Overall"] - r["before"]["Overall"] >= 0.5 for r in placebo)
    print(f"  Overall rose by 0.5 or more       {k}/{len(placebo)} essays")
    print(f"  Average share of words unchanged  {mean([r['similarity'] for r in placebo]):.1%}")
