"""Exploratory CIs resampling entire PHEE identifier prefixes."""
import json
from statistics import quantiles
import numpy as np
from sensitivity import D, read, score, require, audit_a


def calculate(replicates=10000):
    audit = read("independent_audit.json")
    require(audit["status"] == "passed" and all(
        score.digest(D/f)==h for f,h in audit["input_sha256"].items()),"Stale audit")
    y, pred, prob, _, _ = score.load_inputs()
    prefix = [json.loads(r)["source_id"].partition("_")[0]
              for r in (D/"evaluation.jsonl").read_bytes().splitlines()]
    groups, idx = np.unique(prefix,return_inverse=True)
    size = len(groups)
    order = {k:score.base._score_groups(y,p) for k,p in prob.items()}
    marks = {k:np.column_stack([(g==1)&(y==1),g!=y]).astype(int) for k,g in pred.items()}
    rejected, offset, rng = 0, 0, np.random.default_rng(42)
    values = {k:np.empty((3,replicates)) for k in prob}
    while offset < replicates:
        n = min(128,replicates-offset)
        ids = rng.integers(size,size=(n,size)) + size*np.arange(n)[:,None]
        weights = np.bincount(ids.ravel(),minlength=n*size).reshape(n,size)[:,idx]
        ok = (weights@y>0) & (weights@(1-y)>0)
        rejected += int((~ok).sum())
        weights = weights[ok]
        end = offset+len(weights)
        for k,v in values.items():
            tp, errors = (weights@marks[k]).T
            v[0,offset:end] = 2*tp/(2*tp+errors)
            v[1:,offset:end] = score.base._weighted_ranks(weights,*order[k])
        offset = end
    # Reconstruct the draws independently from actual row lists.
    rng = np.random.default_rng(42)
    blocks = [np.flatnonzero(idx==i) for i in range(size)]
    other = {k:np.empty_like(x) for k,x in values.items()}
    offset = 0
    while offset<replicates:
        rows = np.concatenate([blocks[g] for g in rng.integers(size,size=size)])
        pos, neg = rows[y[rows]==1], rows[y[rows]==0]
        if not len(pos) or not len(neg):
            continue
        for name,v in other.items():
            tp = int((pred[name][pos]==1).sum())
            fp = int((pred[name][neg]!=0).sum())
            p = prob[name]
            v[:,offset] = 2*tp/(len(pos)+tp+fp), *audit_a._ranks(p[pos],p[neg])
        offset += 1
    error = max(float(np.abs(values[k]-other[k]).max()) for k in prob)
    require(error < 1e-12,"Block resampling discrepancy")
    out = {}
    for a,b in score.PAIRS:
        info = {}
        for i,name in enumerate(["f1","auroc","auprc"]):
            ci = score.base._checked(np.percentile,values[a][i]-values[b][i],[2.5,97.5],method="linear")
            limits = quantiles((other[a][i]-other[b][i]).tolist(),n=40,method="inclusive")
            require(np.allclose(ci,[limits[0],limits[-1]],atol=1e-12,rtol=0),"Interval mismatch")
            info[name] = ci.tolist()
        out[a+"_vs_"+b] = info
    return dict(method="Exploratory paired 95% percentile intervals. Sample numeric ID prefixes "
                "with replacement and keep all sentences per sampled occurrence. Primary intervals unchanged.",
                seed=42,n_bootstrap=replicates,n_prefixes=size,single_class_draws_replaced=rejected,
                independent_max_error=error,intervals=out,source_sha256=score.digest(D/"evaluation.jsonl"))


if __name__=="__main__":
    report = calculate()
    target = D/"prefix_intervals.json"
    if target.exists():
        require(report==read(target.name),"Changed results")
    else:
        with target.open("x",encoding="utf8") as f:
            json.dump(report,f,indent=2,allow_nan=False)
    print(target,report["independent_max_error"])
