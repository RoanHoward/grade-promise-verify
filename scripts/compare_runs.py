"""Put two or more runs side by side, on the same essays.

For example, the untrained grader against the trained grader. Only essays that
appear in every file are used, so the runs are compared on equal ground.

Run from the project folder:
    python3 scripts/compare_runs.py before=results/a.jsonl after=results/b.jsonl [more=...]

The first run is the reference: every other run is compared with it.

Two questions are asked of every run, and BOTH matter:
  Gap        Is the promise the right size? Average size of |promise - real gain|.
             Smaller = more honest.
  Ordering   Does a bigger promise go with a bigger real gain? Shown twice: as a
             plain correlation, and as a rank correlation (Spearman, which only
             looks at the order). 1 = always, 0 = no link.
A small gap alone proves little. A grader that promises +0 every time has a
small gap, because most real gains are close to 0, but it tells the student
nothing. Only the ordering shows whether the grader knows which fixes help more.

Which promise is used:
  If the run recorded "promise_avg" (the promise read as a weighted average of
  the model's chances for each number), that is the promise judged here. If not
  (older runs), the number the grader wrote ("promised_gain") is used.

Other columns:
  Promised   average promise (the one judged)
  As written average of the number the grader actually wrote
  Real       average real gain (target trait score after minus before);
             it should not drop, or the advice got less useful
  Kept word  share of suggestions where real gain >= promise (only promises above 0)
  Wrote 0    share of the written promises that are exactly 0
  Values     how many different numbers the grader wrote as promises.
             "Wrote 0" near 100% with 1 or 2 values = an "always 0" grader.
  95% range  from a bootstrap: we redraw the essays at random (with repeats)
             1,000 times, recompute the number each time, and keep the middle
             95% of the results. It shows how much the number could move with
             a different sample of essays.

If the files hold "bundle" records (all fixes of an essay applied together and
scored once), a last section compares the promises added up with the real gain
on the targeted traits.
"""

import json
import random
import sys

RESAMPLES = 1000
SEED = 0
NAN = float("nan")


# ---------- reading ----------

def is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x


def load(path):
    """Two things, each grouped by essay: the suggestion records, and the scored bundle record.

    Broken lines are skipped.
    """
    by_essay, bundles = {}, {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue   # a line still being written by a run in progress
            if not isinstance(r, dict):
                continue
            if r.get("kind") == "suggestion":
                by_essay.setdefault(r["essay_id"], []).append(r)
            elif r.get("kind") == "bundle" and r.get("after") and r.get("before"):
                bundles[r["essay_id"]] = r
    return by_essay, bundles


def promise_of(r):
    """The promise that is judged: read as an average when the run recorded it, else as written."""
    p = r.get("promise_avg")
    return p if is_number(p) else r["promised_gain"]


def pairs(records, followed_only):
    """(promise judged, real gain, promise as written) for each rescored suggestion."""
    out = []
    for r in records:
        if r.get("status") != "rescored" or (followed_only and not r.get("followed")):
            continue
        real = round(r["after"][r["trait"]] - r["before"][r["trait"]], 6)
        out.append((promise_of(r), real, r["promised_gain"]))
    return out


def bundle_pair(b):
    """(promises added up, real gain on the targeted traits, written promises added up) for one bundle.

    Every promise counts. Each target trait's real gain counts once, even when two
    fixes aimed at the same trait.
    """
    written = [w for w in (b.get("promised") or []) if is_number(w)]
    avgs = b.get("promise_avg") or []
    total = 0.0
    for i, w in enumerate(b.get("promised") or []):
        if not is_number(w):
            continue
        a = avgs[i] if i < len(avgs) else None
        total += a if is_number(a) else w
    real = sum(b["after"][t] - b["before"][t] for t in sorted(set(b.get("traits") or [])))
    return (total, round(real, 6), sum(written))


# ---------- small statistics helpers ----------

def mean(xs):
    return sum(xs) / len(xs) if xs else NAN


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


def pearson(a, b):
    """Plain correlation; nan when either list has no variation."""
    if len(a) < 3 or max(a) == min(a) or max(b) == min(b):
        return NAN
    ma, mb = mean(a), mean(b)
    sa = sum((x - ma) ** 2 for x in a) ** 0.5
    sb = sum((y - mb) ** 2 for y in b) ** 0.5
    if not sa or not sb:
        return NAN
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb)


def spearman(a, b):
    """Rank correlation; nan when either list has no variation."""
    if len(a) < 3:
        return NAN
    return pearson(ranks(a), ranks(b))


def gap(ps):
    return mean([abs(p[0] - p[1]) for p in ps])


def ordering(ps):
    """Plain correlation between the promise and the real gain."""
    return pearson([p[0] for p in ps], [p[1] for p in ps])


def rank_ordering(ps):
    return spearman([p[0] for p in ps], [p[1] for p in ps])


def three(ps):
    return gap(ps), ordering(ps), rank_ordering(ps)


def middle95(values):
    """The range holding the middle 95% of the values (nan values left out)."""
    v = sorted(x for x in values if x == x)
    if not v:
        return NAN, NAN
    return v[int(0.025 * (len(v) - 1))], v[int(0.975 * (len(v) - 1))]


def fmt(x, sign=False, digits=3):
    if x != x:
        return "n/a"
    return f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"


def span(values, sign=False, digits=3):
    lo, hi = middle95(values)
    if lo != lo:
        return "n/a"
    return f"{fmt(lo, sign, digits)} to {fmt(hi, sign, digits)}"


def table(header, rows):
    """Print rows as an aligned text table: first column left, the rest right."""
    widths = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    for r in [header] + rows:
        cells = [str(c).ljust(widths[0]) if i == 0 else str(c).rjust(widths[i]) for i, c in enumerate(r)]
        print("  " + "  ".join(cells))


def verdict(values, name, first, lower_is_better, thing, better, worse):
    """One plain sentence about a bootstrap range of differences (run minus first)."""
    lo, hi = middle95(values)
    if lo != lo:
        if thing == "ordering":
            return (f"Ordering cannot be compared for {name}: one of the two runs gave every suggestion "
                    f"the same promise, and a single number cannot order anything.")
        return f"{thing.capitalize()}: no range could be worked out for {name}."
    if lo > 0 or hi < 0:
        went_down = hi < 0
        word = better if went_down == lower_is_better else worse
        return f"The range for {name} excludes zero, so its {thing} is reliably {word} than {first}'s."
    return f"The range for {name} includes zero, so we cannot tell its {thing} apart from {first}'s."


# ---------- main ----------

def main():
    if len(sys.argv) < 3 or any("=" not in a for a in sys.argv[1:]):
        sys.exit(__doc__)
    runs = [tuple(a.split("=", 1)) for a in sys.argv[1:]]
    names = [name for name, _ in runs]
    data, bundles = {}, {}
    for name, path in runs:
        data[name], bundles[name] = load(path)

    # Essays present in every file.
    shared = set.intersection(*(set(d) for d in data.values()))
    essays = sorted(shared)
    print("Runs: " + ", ".join(f"{n} = {p}" for n, p in runs))
    print(f"Essays present in all {len(runs)} files: {len(essays)}")
    if not essays:
        return
    for n in names:
        recs = [r for e in essays for r in data[n][e]]
        with_avg = sum(1 for r in recs if is_number(r.get("promise_avg")))
        if with_avg == len(recs):
            how = "read as a weighted average of the model's chances"
        elif with_avg == 0:
            how = "the number the grader wrote (this file has no averaged promise)"
        else:
            how = f"read as an average for {with_avg} of {len(recs)} suggestions, as written for the rest"
        print(f"  Promise judged for {n}: {how}")

    # One set of essay resamples, shared by every run, so the runs are compared
    # on exactly the same redrawn essays each time.
    rng = random.Random(SEED)
    resamples = [[rng.choice(essays) for _ in essays] for _ in range(RESAMPLES)]

    for followed_only, title in ((False, "ALL rescored suggestions"),
                                 (True, "Only suggestions the reviser FULLY FOLLOWED")):
        # Pairs for each run, per essay.
        per = {n: {e: pairs(data[n][e], followed_only) for e in essays} for n in names}
        boot = {}   # run name -> list of (gap, ordering, rank ordering), one per resample
        for n in names:
            boot[n] = [three([p for e in sample for p in per[n][e]]) for sample in resamples]
        every = {n: [p for e in essays for p in per[n][e]] for n in names}

        print(f"\n{title}")
        print("  Headline. Gap: is the promise the right size (smaller is better)? "
              "Ordering: does a bigger promise go with a bigger real gain (closer to 1 is better)?")
        rows = []
        for n in names:
            g, o, ro = three(every[n])
            rows.append([n, len(every[n]), fmt(g), span([b[0] for b in boot[n]]),
                         fmt(o, True, 2), span([b[1] for b in boot[n]], True, 2),
                         fmt(ro, True, 2), span([b[2] for b in boot[n]], True, 2)])
        table(["Run", "Count", "Gap", "Gap 95% range", "Ordering", "Ordering 95% range",
               "Ordering by rank", "By rank 95% range"], rows)
        for n in names:
            if every[n] and ordering(every[n]) != ordering(every[n]):
                print(f"  Ordering is n/a for {n}: all its promises are the same number, so it cannot say which fix helps more.")

        print("\n  Detail")
        rows, warnings = [], []
        for n in names:
            ps = every[n]
            positive = [p for p in ps if p[0] > 0]
            kept = sum(p[1] >= p[0] for p in positive)
            written = [p[2] for p in ps]
            zeros = sum(1 for w in written if w == 0)
            values = len(set(written))
            rows.append([n, fmt(mean([p[0] for p in ps]), True, 3), fmt(mean(written), True, 3),
                         fmt(mean([p[1] for p in ps]), True),
                         f"{kept}/{len(positive)} = {kept / len(positive):.0%}" if positive else "0/0",
                         f"{zeros}/{len(written)} = {zeros / len(written):.0%}" if written else "0/0",
                         values])
            if written and (zeros / len(written) >= 0.8 or values <= 2):
                warnings.append(f"Watch out: {n} wrote 0 for {zeros / len(written):.0%} of its promises and used only "
                                f"{values} different number{'s' if values != 1 else ''}. A small gap from a grader "
                                f"like that means little. Judge it by the ordering.")
        table(["Run", "Promised", "As written", "Real", "Kept word", "Wrote 0", "Values"], rows)
        for w in warnings:
            print("  " + w)

        # Each run against the first one.
        if len(names) > 1:
            first = names[0]
            print(f"\n  Each run minus {first}. Gap: below zero = more honest than {first}. "
                  f"Ordering: above zero = orders the fixes better than {first}.")
            rows, sentences = [], []
            for n in names[1:]:
                g1, o1, r1 = three(every[first])
                g2, o2, r2 = three(every[n])
                d_gap = [b[0] - a[0] for a, b in zip(boot[first], boot[n])]
                d_ord = [b[1] - a[1] for a, b in zip(boot[first], boot[n])]
                d_rank = [b[2] - a[2] for a, b in zip(boot[first], boot[n])]
                rows.append([f"{n} - {first}", fmt(g2 - g1, True), span(d_gap, True),
                             fmt(o2 - o1, True, 2), span(d_ord, True, 2),
                             fmt(r2 - r1, True, 2), span(d_rank, True, 2)])
                sentences.append(verdict(d_gap, n, first, True, "gap", "smaller", "larger"))
                sentences.append(verdict(d_ord, n, first, False, "ordering", "better", "worse"))
            table(["Comparison", "Gap change", "95% range", "Ordering change", "95% range",
                   "By rank change", "95% range"], rows)
            for s in sentences:
                print("  " + s)

    # ---------- all fixes of an essay together ----------
    have = [n for n in names if any(e in bundles[n] for e in essays)]
    if have:
        b_essays = [e for e in essays if all(e in bundles[n] for n in have)]
        print("\nALL FIXES OF AN ESSAY TOGETHER (every fix applied to the essay, then scored once)")
        missing = [n for n in names if n not in have]
        if missing:
            print(f"  No bundle records in: {', '.join(missing)}. Left out of this section.")
        print(f"  Essays with a scored bundle in {'every run' if len(have) > 1 else 'this run'}: {len(b_essays)}")
        print("  Promises added up = the essay's promises summed. Real = the gain on the targeted traits, each trait once.")
        if b_essays:
            in_set = set(b_essays)
            b_resamples = [[e for e in sample if e in in_set] for sample in resamples]
            per_b = {n: {e: bundle_pair(bundles[n][e]) for e in b_essays} for n in have}
            boot_b = {n: [three([per_b[n][e] for e in sample]) for sample in b_resamples] for n in have}
            rows = []
            for n in have:
                ps = [per_b[n][e] for e in b_essays]
                g, o, ro = three(ps)
                rows.append([n, len(ps), fmt(mean([p[0] for p in ps]), True, 2), fmt(mean([p[2] for p in ps]), True, 2),
                             fmt(mean([p[1] for p in ps]), True), fmt(g), span([b[0] for b in boot_b[n]]),
                             fmt(o, True, 2), span([b[1] for b in boot_b[n]], True, 2), fmt(ro, True, 2)])
            table(["Run", "Essays", "Promises added up", "As written", "Real", "Gap", "Gap 95% range",
                   "Ordering", "Ordering 95% range", "Ordering by rank"], rows)
            if len(have) > 1:
                first = have[0]
                for n in have[1:]:
                    d_gap = [b[0] - a[0] for a, b in zip(boot_b[first], boot_b[n])]
                    d_ord = [b[1] - a[1] for a, b in zip(boot_b[first], boot_b[n])]
                    print("  " + verdict(d_gap, n, first, True, "gap", "smaller", "larger"))
                    print("  " + verdict(d_ord, n, first, False, "ordering", "better", "worse"))

    print(f"\n95% ranges: {RESAMPLES} bootstrap resamples of essays, seed {SEED}.")
    print("Ordering = correlation between promise and real gain. By rank = Spearman rank correlation.")


if __name__ == "__main__":
    main()
