import json, math, random, collections, sys
import numpy as np
random.seed(0); np.random.seed(0)
TRAITS = ["Cohesion","Syntax","Vocabulary","Phraseology","Grammar","Conventions"]

def load(path):
    sug, plc = [], []
    for line in open(path):
        r = json.loads(line)
        if r.get("kind") == "suggestion" and r.get("status") == "rescored":
            t = r["trait"]
            if t not in r["before"] or t not in r["after"]: continue
            r["gain"] = r["after"][t] - r["before"][t]
            r["p"] = r.get("promise_avg", r.get("promised_gain"))
            if r["p"] is None: continue
            sug.append(r)
        elif r.get("kind") == "placebo" and "after" in r and "before" in r:
            plc.append(r)
    return sug, plc

def rank(x):
    x = np.asarray(x, float); o = x.argsort(); r = np.empty(len(x)); 
    r[o] = np.arange(len(x)); 
    # average ties
    vals, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    s = np.zeros(len(vals)); np.add.at(s, inv, r); return (s / cnt)[inv]
def pear(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if a.std() == 0 or b.std() == 0: return float("nan")
    return float(np.corrcoef(a, b)[0, 1])
def spear(a, b): return pear(rank(a), rank(b))

def feats(rs, extra=False):
    X = []
    for r in rs:
        row = [1.0] + [1.0 if r["trait"] == t else 0.0 for t in TRAITS[1:]]
        row += [r["before"][r["trait"]], r["before"]["Overall"]]
        if extra: row += [r.get("edits_made", 0) or 0, 1 - (r.get("similarity") or 1)]
        X.append(row)
    return np.array(X)

def describe(name, rs):
    g = np.array([r["gain"] for r in rs]); p = np.array([r["p"] for r in rs])
    print(f"\n=== {name}: {len(rs)} rescored fixes")
    print(f" real gain: mean {g.mean():+.3f}  sd {g.std():.3f}  median {np.median(g):+.3f}  10%..90% {np.quantile(g,.1):+.3f}..{np.quantile(g,.9):+.3f}")
    print(f" share |gain|<0.025: {np.mean(np.abs(g)<0.025):.0%}   share gain>=0.10: {np.mean(g>=0.10):.0%}   share gain>=0.25: {np.mean(g>=0.25):.0%}   share gain<0: {np.mean(g<0):.0%}")
    print(f" promise (weighted): mean {p.mean():+.3f}  sd {p.std():.3f}")
    em = np.array([r.get("edits_made", 0) or 0 for r in rs]); sim = np.array([1-(r.get("similarity") or 1) for r in rs])
    print(f" edits made per fix: mean {em.mean():.1f}  median {np.median(em):.0f};  text changed (1-similarity): mean {sim.mean():.3f}")
    print(f" real gain vs edits made: r {pear(em,g):+.2f};  vs text changed: r {pear(sim,g):+.2f}")
    return g, p

train, _ = load("results/gpu_train.jsonl")
base, base_plc = load("results/gpu_base.jsonl")
trn, trn_plc = load("results/gpu_trained.jsonl")
describe("TRAIN essays (untrained grader)", train)
gb, pb = describe("TEST, untrained", base)
gt, pt = describe("TEST, trained", trn)

print("\n=== noise floor: placebo edits on the test essays (change on each trait)")
for kind in sorted({r.get("placebo_kind") for r in base_plc}):
    d = np.array([r["after"][t] - r["before"][t] for r in base_plc if r.get("placebo_kind") == kind for t in TRAITS])
    print(f" {kind}: n {len(d)}  mean {d.mean():+.3f}  sd {d.std():.3f}  mean |change| {np.abs(d).mean():.3f}")

# simple rule learned on the training essays
Xtr = feats(train); ytr = np.array([r["gain"] for r in train])
w = np.linalg.lstsq(Xtr, ytr, rcond=None)[0]
Xtr2 = feats(train, True); w2 = np.linalg.lstsq(Xtr2, ytr, rcond=None)[0]
print(f"\n=== how much of the real gain a rule can explain (fit on {len(train)} training fixes)")
print(f" trait + starting scores: R2 on train {1 - ((Xtr@w-ytr)**2).sum()/((ytr-ytr.mean())**2).sum():.3f}")
print(f" + size of the fix (edits, text changed): R2 on train {1 - ((Xtr2@w2-ytr)**2).sum()/((ytr-ytr.mean())**2).sum():.3f}")

def block(name, rs):
    g = np.array([r["gain"] for r in rs]); p = np.array([r["p"] for r in rs])
    rule = feats(rs) @ w; rule2 = feats(rs, True) @ w2
    ids = [r["essay_id"] for r in rs]; uniq = sorted(set(ids)); idx = {e: [i for i, x in enumerate(ids) if x == e] for e in uniq}
    def stats(sel):
        gg, pp, rr, rr2 = g[sel], p[sel], rule[sel], rule2[sel]
        # does the promise add to the rule? partial correlation, and gain in fit
        A = np.c_[np.ones(len(sel)), rr]; B = np.c_[A, pp]
        ra = gg - A @ np.linalg.lstsq(A, gg, rcond=None)[0]
        pa = pp - A @ np.linalg.lstsq(A, pp, rcond=None)[0]
        rp = rr - np.c_[np.ones(len(sel)), pp] @ np.linalg.lstsq(np.c_[np.ones(len(sel)), pp], rr, rcond=None)[0]
        gp = gg - np.c_[np.ones(len(sel)), pp] @ np.linalg.lstsq(np.c_[np.ones(len(sel)), pp], gg, rcond=None)[0]
        return dict(mae_p=np.abs(pp-gg).mean(), mae_rule=np.abs(rr-gg).mean(), mae_rule2=np.abs(rr2-gg).mean(),
                    r_p=pear(pp,gg), r_rule=pear(rr,gg), r_rule2=pear(rr2,gg), s_p=spear(pp,gg), s_rule=spear(rr,gg),
                    partial_p=pear(pa,ra), partial_rule=pear(rp,gp), r_p_rule=pear(pp,rr))
    full = stats(np.arange(len(rs)))
    boots = collections.defaultdict(list)
    for _ in range(1000):
        sel = np.array([i for e in np.random.choice(uniq, len(uniq)) for i in idx[e]])
        for k, v in stats(sel).items(): boots[k].append(v)
    print(f"\n=== {name}")
    lab = dict(mae_p="gap, promise", mae_rule="gap, rule (trait + start)", mae_rule2="gap, rule + fix size",
               r_p="ordering, promise", r_rule="ordering, rule", r_rule2="ordering, rule + fix size", s_p="by rank, promise", s_rule="by rank, rule",
               r_p_rule="promise vs rule (how alike)", partial_p="promise AFTER taking out the rule", partial_rule="rule AFTER taking out the promise")
    for k in lab:
        lo, hi = np.nanquantile(boots[k], [.025, .975])
        print(f" {lab[k]:36s} {full[k]:+.3f}   ({lo:+.3f} to {hi:+.3f})")
    # within-trait ordering
    print(" ordering inside each trait:", "  ".join(f"{t[:4]} {pear(p[[i for i,r in enumerate(rs) if r['trait']==t]], g[[i for i,r in enumerate(rs) if r['trait']==t]]):+.2f} (n={sum(r['trait']==t for r in rs)})" for t in TRAITS if sum(r['trait']==t for r in rs) >= 15))
    # pairs inside one essay
    conc = tot = 0; rc = rt = 0
    for e in uniq:
        ii = idx[e]
        for a in range(len(ii)):
            for b in range(a+1, len(ii)):
                i, j = ii[a], ii[b]
                if abs(g[i]-g[j]) < 0.02: continue
                if p[i] != p[j]: tot += 1; conc += (p[i]-p[j])*(g[i]-g[j]) > 0
                if rule[i] != rule[j]: rt += 1; rc += (rule[i]-rule[j])*(g[i]-g[j]) > 0
    print(f" pairs of fixes in the same essay, bigger promise = bigger gain: promise {conc}/{tot} = {conc/max(tot,1):.0%};  rule {rc}/{rt} = {rc/max(rt,1):.0%}")

block("TEST, untrained grader", base)
block("TEST, trained grader", trn)
