"""How well do very simple rules predict the real gain of a suggestion?

Before training a grader to make honest promises, we want to know the bar it
has to beat. This script tries a few simple ways of guessing the real gain
(after minus before, on the target trait) and reports how close each one gets.

The rules:
  The grader's own promise   what the grader said. If the run recorded "promise_avg"
                             (the promise read as a weighted average of the model's
                             chances), that is used, and the number the grader wrote
                             is shown on its own row as well.
  Always 0                   guess that no fix ever moves the score
  Always the average         guess the average real gain of the training cases
  Average for that trait     the average real gain for the suggestion's trait
  Trait and starting score   the same, split by how high the trait started
  Small linear model         a straight-line fit on trait and starting scores

"Always 0" matters because most real gains are close to 0. A rule that always
says 0 gets a small gap, yet tells the student nothing: it cannot order the
fixes. A trained grader has to beat it on ordering, not only on the gap.

Run from the project folder:
    python3 scripts/simple_baselines.py results/baseline_v2_100.jsonl
    python3 scripts/simple_baselines.py train.jsonl test.jsonl
    python3 scripts/simple_baselines.py train.jsonl --essays data/ellipse/test_200.csv

With one file: 5-fold cross-validation split by essay. The essays are dealt into
5 groups; each group in turn is held out, the rules are fitted on the other 4,
and tested on the held-out one. All suggestions of an essay stay together, so a
rule never sees the essay it is tested on.
With two files: fit on the first, test on the second.
--essays adds essay length (in words) to the small linear model.

Measures (the same words as in compare_runs.py):
  Gap      = mean absolute error, the average size of |prediction - real gain|.
             Smaller is better.
  Ordering = does a bigger prediction go with a bigger real gain? The plain
             correlation. 1 = always, 0 = no link. "n/a" when a rule gives every
             suggestion the same number (then it cannot order anything).
  By rank  = the same question, looking only at the order (Spearman rank correlation).
"""

import argparse
import csv
import json
import random
from collections import defaultdict

FOLDS = 5
SEED = 0
MIN_CELL = 5      # fewest training cases for a (trait, starting score) cell
RIDGE = 1.0       # small penalty that keeps the linear model's weights modest


# ---------- reading ----------

def load(path):
    """Rescored suggestion records from a JSON-lines file. Broken lines are skipped."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue   # a line still being written by a run in progress
            if r.get("kind") == "suggestion" and r.get("status") == "rescored":
                r["real"] = round(r["after"][r["trait"]] - r["before"][r["trait"]], 6)
                out.append(r)
    return out


def load_lengths(path):
    csv.field_size_limit(10**9)
    with open(path, newline="", encoding="utf-8") as f:
        return {row["text_id_kaggle"]: len(row["full_text"].split()) for row in csv.DictReader(f)}


# ---------- small statistics helpers ----------

def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def ranks(xs):
    """Rank of each value (1 = smallest). Tied values share their average rank."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    out = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return out


def spearman(a, b):
    """Rank correlation; None when either list has no variation."""
    ra, rb = ranks(a), ranks(b)
    ma, mb = mean(ra), mean(rb)
    sa = sum((x - ma) ** 2 for x in ra) ** 0.5
    sb = sum((y - mb) ** 2 for y in rb) ** 0.5
    if not sa or not sb:
        return None
    return sum((x - ma) * (y - mb) for x, y in zip(ra, rb)) / (sa * sb)


def pearson(a, b):
    """Plain correlation; None when either list has no variation."""
    if not a or max(a) == min(a) or max(b) == min(b):
        return None
    ma, mb = mean(a), mean(b)
    sa = sum((x - ma) ** 2 for x in a) ** 0.5
    sb = sum((y - mb) ** 2 for y in b) ** 0.5
    if not sa or not sb:
        return None
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb)


def bucket(score):
    """Starting score of the target trait, in three bands."""
    return "low" if score < 2.75 else ("high" if score > 3.25 else "mid")


def solve(A, b):
    """Solve A x = b by Gaussian elimination (with row swaps for stability)."""
    n = len(A)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[pivot] = M[pivot], M[col]
        for r in range(n):
            if r != col and M[r][col]:
                f = M[r][col] / M[col][col]
                M[r] = [x - f * y for x, y in zip(M[r], M[col])]
    return [M[i][n] / M[i][i] for i in range(n)]


# ---------- the predictors ----------
# Each one is fitted on training records and returns a function: record -> guess.

def has_avg(r):
    p = r.get("promise_avg")
    return isinstance(p, (int, float)) and not isinstance(p, bool) and p == p


def fit_promise(train):
    """The promise read as a weighted average when the run recorded it, else the written number."""
    return lambda r: r["promise_avg"] if has_avg(r) else r["promised_gain"]


def fit_written(train):
    return lambda r: r["promised_gain"]


def fit_zero(train):
    return lambda r: 0.0


def fit_average(train):
    m = mean([r["real"] for r in train])
    return lambda r: m


def fit_trait(train):
    overall = mean([r["real"] for r in train])
    by = defaultdict(list)
    for r in train:
        by[r["trait"]].append(r["real"])
    means = {t: mean(v) for t, v in by.items()}
    return lambda r: means.get(r["trait"], overall)


def fit_trait_start(train):
    trait_guess = fit_trait(train)
    by = defaultdict(list)
    for r in train:
        by[(r["trait"], bucket(r["before"][r["trait"]]))].append(r["real"])
    cells = {k: mean(v) for k, v in by.items() if len(v) >= MIN_CELL}

    def guess(r):
        key = (r["trait"], bucket(r["before"][r["trait"]]))
        return cells.get(key, trait_guess(r))
    return guess


def make_fit_linear(lengths):
    """Least squares with a small ridge penalty, on simple facts about each suggestion."""
    def fit(train):
        traits = sorted({r["trait"] for r in train})

        def inputs(r):
            x = [1.0]                                          # the constant term
            x += [1.0 if r["trait"] == t else 0.0 for t in traits]   # which trait
            x.append(r["before"][r["trait"]])                  # starting score of the target trait
            x.append(r["before"]["Overall"])                   # starting Overall score
            if lengths is not None:
                x.append(lengths.get(r["essay_id"], avg_len) / 100)   # length, in hundreds of words
            return x

        if lengths is not None:
            known = [lengths[r["essay_id"]] for r in train if r["essay_id"] in lengths]
            avg_len = mean(known) if known else 0.0   # used for essays missing from the CSV
        X = [inputs(r) for r in train]
        y = [r["real"] for r in train]
        k = len(X[0])
        # Normal equations: (X'X + penalty) w = X'y. The constant term is not penalised.
        A = [[sum(row[i] * row[j] for row in X) for j in range(k)] for i in range(k)]
        for i in range(1, k):
            A[i][i] += RIDGE
        b = [sum(row[i] * yi for row, yi in zip(X, y)) for i in range(k)]
        w = solve(A, b)
        return lambda r: sum(wi * xi for wi, xi in zip(w, inputs(r)))
    return fit


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("train")
    ap.add_argument("test", nargs="?")
    ap.add_argument("--essays", help="CSV with text_id_kaggle and full_text, to add essay length")
    args = ap.parse_args()

    lengths = load_lengths(args.essays) if args.essays else None
    linear_name = "Small linear model" + (" (with length)" if lengths else "")

    train = load(args.train)
    tested = load(args.test) if args.test else train
    # Did the tested run record the promise read as an average? Then show both readings.
    if any(has_avg(r) for r in tested):
        promise_rows = [("The grader's own promise (read as an average)", fit_promise),
                        ("The grader's own promise (as written)", fit_written)]
    else:
        promise_rows = [("The grader's own promise", fit_promise)]
    predictors = promise_rows + [
        ("Always 0", fit_zero),
        ("Always the average", fit_average),
        ("Average for that trait", fit_trait),
        ("Trait and starting score", fit_trait_start),
        (linear_name, make_fit_linear(lengths)),
    ]

    if args.test:
        test = tested
        rounds = [(train, test)]
        how = f"fitted on {args.train}, tested on {args.test}"
    else:
        # Deal the essays into folds at random (fixed seed), so results repeat.
        essays = sorted({r["essay_id"] for r in train})
        random.Random(SEED).shuffle(essays)
        fold_of = {e: i % FOLDS for i, e in enumerate(essays)}
        rounds = [([r for r in train if fold_of[r["essay_id"]] != f],
                   [r for r in train if fold_of[r["essay_id"]] == f]) for f in range(FOLDS)]
        test = [r for _, part in rounds for r in part]   # every record is tested exactly once
        how = f"{FOLDS}-fold cross-validation by essay on {args.train} (seed {SEED})"

    # Collect each predictor's guesses for every test record, round by round.
    # The ordering is measured inside each round and then averaged. Pooling the
    # rounds would let "always the average" seem to order things, only because
    # its single number differs a little from round to round.
    real = [r["real"] for _, part in rounds for r in part]
    guesses = {name: [] for name, _ in predictors}
    round_rhos = {name: [] for name, _ in predictors}
    round_cors = {name: [] for name, _ in predictors}
    for fit_part, test_part in rounds:
        part_real = [r["real"] for r in test_part]
        for name, fit in predictors:
            g = fit(fit_part)
            part_guess = [g(r) for r in test_part]
            guesses[name] += part_guess
            rho = spearman(part_guess, part_real)
            if rho is not None:
                round_rhos[name].append(rho)
            cor = pearson(part_guess, part_real)
            if cor is not None:
                round_cors[name].append(cor)

    print(how)
    print(f"Suggestions tested: {len(test)}   Essays: {len({r['essay_id'] for r in test})}")
    print(f"Mean real gain: {mean(real):+.3f}   Middle real gain (half are below it): {sorted(real)[len(real) // 2]:+.3f}"
          if real else "No rescored suggestions to test on.")
    if not real:
        return
    written = [r["promised_gain"] for _, part in rounds for r in part]
    zeros = sum(1 for w in written if w == 0)
    print(f"Promises the grader wrote as exactly 0: {zeros}/{len(written)} = {zeros / len(written):.0%}"
          f"   Different numbers it wrote: {len(set(written))}")
    print()
    width = max(len(n) for n in guesses) + 2
    print(f"{'Predictor':<{width}}{'Gap (MAE)':>10}{'Ordering':>10}{'By rank':>10}")
    results = {}
    for name, g in guesses.items():
        gap = mean([abs(p - y) for p, y in zip(g, real)])
        rho = mean(round_rhos[name]) if round_rhos[name] else None
        cor = mean(round_cors[name]) if round_cors[name] else None
        results[name] = (gap, cor)
        print(f"{name:<{width}}{gap:>10.3f}{('n/a' if cor is None else f'{cor:+.2f}'):>10}{('n/a' if rho is None else f'{rho:+.2f}'):>10}")
    print()
    print("Gap: average size of |prediction - real gain|, smaller is better.")
    print("Ordering: correlation with the real gain, 1 = bigger guess always means bigger gain, 0 = no link.")
    print("By rank: the same, looking only at the order (Spearman rank correlation).")
    if len(rounds) > 1:
        print(f"         (measured within each of the {FOLDS} held-out groups, then averaged)")
    print()

    best_gap = min(results, key=lambda n: results[n][0])
    ordered = {n: v[1] for n, v in results.items() if v[1] is not None}
    print(f"The smallest gap comes from \"{best_gap}\" ({results[best_gap][0]:.3f}).")
    if results[best_gap][1] is None:
        print("  But that rule gives every suggestion the same number, so it cannot say which fix helps more.")
        print("  Its small gap only shows that most real gains are close to that number.")
    if ordered:
        best_ord = max(ordered, key=ordered.get)
        print(f"The best ordering comes from \"{best_ord}\" ({ordered[best_ord]:+.2f}).")
    else:
        print("No predictor could order the suggestions.")


if __name__ == "__main__":
    main()
