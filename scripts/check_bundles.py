import json, collections
import numpy as np
np.random.seed(0)
TRAITS = ["Cohesion","Syntax","Vocabulary","Phraseology","Grammar","Conventions"]
def pear(a,b):
    a=np.asarray(a,float); b=np.asarray(b,float)
    return float('nan') if a.std()==0 or b.std()==0 else float(np.corrcoef(a,b)[0,1])
def load(path):
    rows=[]; n=0
    for line in open(path):
        r=json.loads(line)
        if r.get("kind")!="bundle" or "after" not in r or "before" not in r: continue
        if not r.get("traits"): continue
        n+=1
        pa=r.get("promise_avg") or r.get("promised")
        for t,p in zip(r["traits"],pa):
            if p is None or t not in r["after"]: continue
            rows.append(dict(essay_id=r["essay_id"],trait=t,p=p,gain=r["after"][t]-r["before"][t],b=r["before"][t],bo=r["before"]["Overall"],em=r.get("edits_made",0) or 0))
    return rows,n
def X(rs): return np.array([[1.0]+[1.0 if r["trait"]==t else 0.0 for t in TRAITS[1:]]+[r["b"],r["bo"]] for r in rs])
train,ntr=load("results/gpu_train.jsonl"); base,nb=load("results/gpu_base.jsonl"); trn,nt=load("results/gpu_trained.jsonl")
print(f"bundles: train {ntr} essays ({len(train)} trait rows), test untrained {nb}, test trained {nt}")
ytr=np.array([r["gain"] for r in train]); w=np.linalg.lstsq(X(train),ytr,rcond=None)[0]
print(f"train bundle gain per target trait: mean {ytr.mean():+.3f} sd {ytr.std():.3f} median {np.median(ytr):+.3f}  share |gain|<0.025 {np.mean(np.abs(ytr)<0.025):.0%}  share >=0.10 {np.mean(ytr>=0.10):.0%}")
def block(name,rs):
    g=np.array([r["gain"] for r in rs]); p=np.array([r["p"] for r in rs]); rule=X(rs)@w
    ids=[r["essay_id"] for r in rs]; uniq=sorted(set(ids)); idx={e:[i for i,x in enumerate(ids) if x==e] for e in uniq}
    def st(s):
        gg,pp,rr=g[s],p[s],rule[s]
        A=np.c_[np.ones(len(s)),rr]; ra=gg-A@np.linalg.lstsq(A,gg,rcond=None)[0]; pa=pp-A@np.linalg.lstsq(A,pp,rcond=None)[0]
        return dict(mae_p=np.abs(pp-gg).mean(),mae_0=np.abs(gg).mean(),mae_mean=np.abs(gg-ytr.mean()).mean(),mae_rule=np.abs(rr-gg).mean(),r_p=pear(pp,gg),r_rule=pear(rr,gg),partial=pear(pa,ra),d0=np.abs(gg).mean()-np.abs(pp-gg).mean())
    full=st(np.arange(len(rs))); bs=collections.defaultdict(list)
    for _ in range(1000):
        s=np.array([i for e in np.random.choice(uniq,len(uniq)) for i in idx[e]])
        for k,v in st(s).items(): bs[k].append(v)
    print(f"\n=== {name}: {len(rs)} trait rows, {len(uniq)} essays;  real gain mean {g.mean():+.3f} sd {g.std():.3f};  promise mean {p.mean():+.3f}")
    lab=dict(mae_p="gap, promise",mae_0="gap, always 0",mae_mean="gap, always the train average",mae_rule="gap, rule (trait + start)",d0="always-0 gap minus promise gap",r_p="ordering, promise",r_rule="ordering, rule",partial="promise AFTER taking out the rule")
    for k in lab:
        lo,hi=np.nanquantile(bs[k],[.025,.975]); print(f" {lab[k]:34s} {full[k]:+.3f}   ({lo:+.3f} to {hi:+.3f})")
block("TEST bundles, untrained grader",base); block("TEST bundles, trained grader",trn)
