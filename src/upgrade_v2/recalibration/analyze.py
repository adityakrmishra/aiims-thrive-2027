"""Offline evaluation. All cutoffs use score >= threshold. Run with Python -B."""
import csv
import inspect
import json
from io import StringIO
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold

from estimation import bayes, estimate_em

D = Path(__file__).resolve().parents[3]/"data/upgrade_v2/recalibration_audit"
METRICS = ("tn","fp","fn","tp","precision","recall","specificity","fpr","f1","accuracy",
           "balanced_accuracy","brier","ece","auroc","auprc")


def save(name, text):
    D.mkdir(parents=True, exist_ok=True)
    path = D/name
    payload = text.encode("utf-8")
    if path.exists():
        if path.read_bytes()!=payload:
            raise RuntimeError("Different output already saved at "+str(path))
        return
    with path.open("xb") as stream:
        stream.write(payload)


def dump(name, obj):
    save(name, json.dumps(obj, indent=2, allow_nan=False)+"\n")


def export(name, rows):
    buf = StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    save(name,buf.getvalue())


def call(fn,*args,**kw):
    inspect.signature(fn).bind(*args,**kw)
    return fn(*args,**kw)


def folds(y):
    split = call(StratifiedKFold,n_splits=5,shuffle=True,random_state=42)
    ids = np.full(len(y),-1,dtype=int)
    for f,(train,test) in enumerate(call(split.split, np.zeros(len(y)), y)):
        if np.any(ids[test]!=-1) or np.intersect1d(train,test).size:
            raise ValueError("Overlapping folds")
        ids[test] = f
    if set(ids)!=set(range(5)):
        raise ValueError("Missing fold")
    return ids


def threshold(y,p,task):
    """Use full tie groups. Break exact F1 ties at the most stringent cutoff."""
    if len(y)!=len(p) or not np.any(y==1):
        raise ValueError("Unpaired inputs or no positives")
    npos = int(y.sum())
    if task in ("r80","r85","r90"):
        rank = (int(task[1:])*npos+99)//100
        return float(np.sort(p[y==1])[-rank])
    if task!="f1":
        raise ValueError(task)
    order = np.argsort(-p, kind="stable")
    sorted_scores = p[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores)),len(y)-1]
    tps = np.cumsum(y[order])[ends]
    best,denom,tau = -1,1,None
    for end,pos in zip(ends,tps,strict=True):
        num,den = 2*int(pos),npos+int(end)+1
        if num*denom>best*den:
            best,denom,tau = num,den,float(sorted_scores[end])
    return tau


def crossfit(y,p,ids,task):
    cuts = [threshold(y[ids!=i],p[ids!=i],task) for i in range(5)]
    return p>=np.asarray(cuts)[ids], cuts


def quality(y,p):
    bins = np.searchsorted(np.arange(1,10)/10.0,p,side="right")
    residuals = np.bincount(bins,weights=p-y,minlength=10)
    return dict(auroc=float(call(roc_auc_score,y,p)),auprc=float(call(average_precision_score,y,p)),
                brier=float(np.mean((p-y)**2)),ece=float(np.abs(residuals).sum()/len(p)))


def classify(y,pred):
    pred = np.where(pred==-1,1-y,pred)
    tn,fp,fn,tp = np.bincount(2*y+pred.astype(int),minlength=4).tolist()
    recall,specificity = tp/(tp+fn),tn/(tn+fp)
    return dict(tn=tn,fp=fp,fn=fn,tp=tp,precision=tp/max(1,tp+fp),recall=recall,
                specificity=specificity,fpr=fp/(fp+tn),f1=2*tp/(2*tp+fn+fp),
                accuracy=(tp+tn)/len(y),balanced_accuracy=(recall+specificity)/2)


def evaluate(dataset, model, y, raw, greedy, pi, ids, transfer):
    # Only prediction inputs and a training prevalence enter the unsupervised estimator.
    em_scores,em = estimate_em(raw,pi)
    target = float(y.mean())
    adj = bayes(raw, pi, target)
    scores = dict(raw=raw,bayes=adj,em=em_scores)
    quality_by_score = {k:quality(y,p) for k,p in scores.items()}
    for key in ("auroc","auprc"):
        if quality_by_score["raw"][key] != quality_by_score["bayes"][key]:
            raise ValueError("Known-prior transformation changed ranking")
    methods = {}
    def record(label,scale="raw",*,tau=None,decision=None,cuts=None):
        vals = scores[scale]
        if tau is not None:
            decision = vals>=tau
        row = dict(score=scale,**classify(y,decision),**quality_by_score[scale])
        if tau is not None:
            row["threshold"] = tau
        if cuts is not None:
            row["thresholds"] = cuts
        methods[label] = row

    record("greedy",decision=greedy)
    record("raw_05",tau=0.5)
    record("bayes","bayes",tau=0.5)
    record("em","em",tau=0.5)
    oof,taus = crossfit(y,raw,ids,"f1")
    record("cf_f1",decision=oof,cuts=taus)
    if dataset=="ADE":
        origin = {}
        for scale,p in (("raw",raw),("bayes",adj)):
            for task in ("f1","r90"):
                pred,cuts = crossfit(y,p,ids,task)
                origin[scale+"_"+task] = dict(thresholds=cuts, median=sorted(cuts)[2],
                                                pooled=classify(y,pred))
        transfer[model] = origin
    else:
        for task in ("r80","r85","r90"):
            record("oracle_"+task,tau=threshold(y,raw,task))
            preds,cuts = crossfit(y,raw,ids,task)
            record("cf_"+task,decision=preds,cuts=cuts)
        for task in ("f1","r90"):
            tau = transfer[model]["raw_"+task]["median"]
            record("transfer_raw_"+task,tau=tau)
            record("transfer_bayes_"+task,"bayes",tau=tau)
            record("transfer_refit_bayes_"+task,"bayes",tau=transfer[model]["bayes_"+task]["median"])
    em["error"] = em["pi_hat"]-target
    em["true_prior"] = target
    summary = dict(pi_train=pi,pi_target=target,em=em,methods=methods,
                   invalid=int((greedy==-1).sum()),greedy_diff_raw_05=int((greedy!=(raw>=0.5)).sum()))
    rows = [dict(dataset=dataset,model=model,id=i,fold=int(ids[i]),gold=int(y[i]),
                 greedy=int(greedy[i]),p_yes=float(raw[i]),p_bayes=float(adj[i]),
                 p_em=float(em_scores[i]),cf_f1_decision=int(oof[i])) for i in range(len(y))]
    return summary,rows


def main():
    from inputs import load,NAMES
    priors,data = load()
    training = json.loads((D/"inputs.json").read_bytes())["training"]
    if set(NAMES)!=set(priors) or len(NAMES)!=8:
        raise ValueError("Expected eight priors")
    results,transfer,flat,em_table,ordered = {},{},{},[],[]
    for dataset,n,positive in (("ADE",3135,641),("PHEE",634,444)):
        y,scores,greedy = data[dataset]
        y = y.astype(int)
        if len(y)!=n or int(y.sum())!=positive or set(y)!={0,1}:
            raise ValueError("Label mismatch")
        ids = folds(y)
        results[dataset]={}
        for model in NAMES:
            pi = float(priors[model])
            source = training[model]
            if pi!=source["positives"]/source["n"]:
                raise ValueError("Incorrect source prevalence")
            m,details = evaluate(dataset, model, y, scores[model], greedy[model], pi, ids, transfer)
            results[dataset][model] = m
            ordered.extend(details)
            em_table.append(dict(dataset=dataset,model=model,train_n=source["n"],
                                 train_positive=source["positives"], pi_train=pi,
                                 **{k:v for k,v in m["em"].items() if k!="trace"}))
            for method,r in m["methods"].items():
                flat[(dataset,model,method)] = dict(dataset=dataset,model=model,method=method,
                    score=r["score"],threshold=r.get("threshold",""),
                    **{f"fold_{i}":t for i,t in enumerate(r.get("thresholds",[""]*5))},
                    **{k:r[k] for k in METRICS})
    dump("results.json",results)
    dump("transfer_thresholds.json",transfer)
    dump("settings.json",dict(numpy=np.__version__,sklearn=sklearn.__version__,folds=5,seed=42,
         fold_rule="StratifiedKFold, shuffled. Shared across all models within a dataset. Zero-indexed.",
         thresholds="Inclusive. Highest score satisfying recall, ceil(k*n_pos). Maximal F1 then highest cutoff.",
         transfer="Median of five training-fold cutoffs. Reuse raw numeric cutoffs on raw and adjusted PHEE. "
                  "Separate refit_bayes transfers adjusted ADE cutoffs to adjusted PHEE.",
         calibration="10 equal-width bins, left inclusive, 1 in last. Greedy and threshold-only rows use p_yes.",
         precision="Zero if there are no positive predictions. FPR uses all negative rows.",
         shift="Known target prevalence is oracle information. EM uses p_yes and training prevalence only. "
               "Clip inputs [1e-6, 1-1e-6], update until absolute change < 1e-7, max 200."))
    export("all_methods.csv",list(flat.values()))
    export("em_estimates.csv",em_table)
    export("predictions.csv",ordered)
    export("matched_sensitivity.csv",[r for (d,k,t),r in flat.items()
             if d=="PHEE" and t.startswith(("cf_r","oracle_r"))])
    export("transfer.csv",[r for (d,k,t),r in flat.items() if t.startswith("transfer_")])
    print("Scored",len(flat),"method rows on",len(ordered),"saved predictions")
    for row in em_table:
        print(row["dataset"],row["model"],row["pi_train"],row["pi_hat"],row["converged"])


if __name__=="__main__":
    main()
