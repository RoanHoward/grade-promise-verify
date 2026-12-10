"""Check the grader on the GPU against the same grader on the Mac.

Run on the rented machine, from the project folder, with the server started:
    python scripts/gpu_check.py

It scores the 10 practice essays on the GPU and puts three numbers side by side
for each: the GPU score, the Mac score from the Dec 1 design test, and the human
score. The GPU runs the full model and the Mac a compressed copy, so the scores
will not be identical, but they should be close and should order the essays the
same way. It also scores one essay twice (the two results should match) and asks
for one set of suggestions, to prove both kinds of request work.
"""

import json
import time

from common import ROOT, TRAITS, read_csv, score_essay
from design_test import suggest
from gpu_llm import GpuLLM


def mean(xs):
    return sum(xs) / len(xs)


def corr(a, b):
    ma, mb = mean(a), mean(b)
    sa = sum((x - ma) ** 2 for x in a) ** 0.5
    sb = sum((y - mb) ** 2 for y in b) ** 0.5
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb) if sa and sb else float("nan")


llm = GpuLLM()
essays = read_csv("data/ellipse/dev_10.csv")

mac = {}
with open(ROOT / "results/design_test_10.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r.get("scale") == "fine" and r.get("kind") == "placebo":
            mac[r["essay_id"]] = r["before"]

t0 = time.time()
gpu = {}
for row in essays:
    scores, raw = score_essay(llm, row["prompt"], row["full_text"], scale="fine")
    if scores is None:
        print("could not read scores from this reply:", raw[:300])
    gpu[row["text_id_kaggle"]] = scores
seconds = (time.time() - t0) / len(essays)

print(f"{'Essay':<14}{'GPU Overall':>12}{'Mac Overall':>12}{'Human Overall':>14}")
for row in essays:
    i = row["text_id_kaggle"]
    g = gpu[i]["Overall"] if gpu[i] else float("nan")
    m = mac[i]["Overall"] if i in mac else float("nan")
    print(f"{i:<14}{g:>12.2f}{m:>12.2f}{float(row['Overall']):>14.1f}")

ok = [row for row in essays if gpu[row["text_id_kaggle"]] and row["text_id_kaggle"] in mac]
g_all = [gpu[r["text_id_kaggle"]][t] for r in ok for t in TRAITS]
m_all = [mac[r["text_id_kaggle"]][t] for r in ok for t in TRAITS]
h_all = [float(r[t]) for r in ok for t in TRAITS]
print(f"\nAll seven traits, {len(ok)} essays:")
print(f"  GPU and Mac scores: average difference {mean([abs(a - b) for a, b in zip(g_all, m_all)]):.2f}, correlation {corr(g_all, m_all):.2f}")
print(f"  GPU and human scores: correlation {corr(g_all, h_all):.2f}   (Mac and human: {corr(m_all, h_all):.2f})")
print(f"  One score took {seconds:.1f} seconds, one essay at a time")

first = essays[0]
again, _ = score_essay(llm, first["prompt"], first["full_text"], scale="fine")
same = gpu[first["text_id_kaggle"]]
biggest = max(abs(again[t] - same[t]) for t in TRAITS) if again and same else float("nan")
print(f"  Same essay scored twice: biggest difference {biggest:.2f}")

ideas = suggest(llm, "free", "fine", first["prompt"], first["full_text"], same)
print(f"\nSuggestions for the first essay: {len(ideas)}")
for s in ideas:
    print(f"  {s['trait']}: +{s['promised_gain']}  {s['changes'][0][:100]}")
