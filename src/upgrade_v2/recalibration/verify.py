"""Independent CPU-only reconstruction from saved prompts, labels and raw forecasts.

No imports from the scoring pipeline. Invoke with python -B after results.json exists.
"""
from collections import Counter
from datetime import datetime
import csv
from io import StringIO
import hashlib
import inspect
import json
import math
from pathlib import Path
from statistics import median

import numpy as np
from sklearn.model_selection import StratifiedKFold

DATA = Path(__file__).resolve().parents[3] / "data"
V2 = DATA / "upgrade_v2"
PHEE = V2 / "external_phee_github"
OUT = V2 / "recalibration_audit"
A = ("clean", "noisy", "random_control", "verified")
B = ("prior_matched_noisy", "cleanlab_verified", "asymmetric_fn_noisy", "asymmetric_fn_cleanlab")
TOL = 1e-12


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def call(func, *args, **kwargs):
    inspect.signature(func).bind(*args, **kwargs)
    return func(*args, **kwargs)


def probabilities(p, train, target):
    """Rescale the likelihood ratio, independently of the submitted posteriors."""
    odds = (p / (1.0 - p)) * ((1.0 - train) / train)
    numerator = odds * target
    return numerator / (numerator + (1.0 - target))


def estimate(p, train):
    # EM has no gold, target prior, fold assignment or dataset argument.
    x = np.clip(p, 1e-6, 1-1e-6)
    q = train
    trace = [train]
    for step in range(1, 201):
        nxt = math.fsum(probabilities(x, train, q)) / len(x)
        trace.append(nxt)
        change = abs(nxt - q)
        done = change < 1e-7
        q = nxt
        if done:
            break
    return probabilities(x, train, q), dict(pi_hat=q, iterations=step, converged=done,
                                              final_step=change, trace=trace, clipped=int((x!=p).sum()))


def cutoffs(y, prob):
    """Search each distinct score from high to low, including all ties."""
    pos = np.sort(prob[y == 1])
    neg = np.sort(prob[y == 0])
    levels = np.unique(prob)[::-1]
    npos = len(pos) - np.searchsorted(pos, levels, side="left")
    nneg = len(neg) - np.searchsorted(neg, levels, side="left")
    thresholds = {}
    best_n, best_d = -1, 1
    for tau, a, b in zip(levels, npos, nneg, strict=True):
        num = 2 * int(a)
        den = int(a) + int(b) + len(pos)
        if num * best_d > den * best_n:
            best_n, best_d = num, den
            thresholds["f1"] = float(tau)
        for pct in (80, 85, 90):
            if 100 * int(a) >= pct * len(pos):
                thresholds.setdefault(f"r{pct}", float(tau))
    require(len(thresholds) == 4, "No positive training rows for a cutoff")
    return thresholds


def ranks(y, p):
    """Pairwise wins with half credit for ties and AP over inclusive cutoffs."""
    pos = np.sort(p[y == 1])
    neg = np.sort(p[y == 0])
    ties_or_below = np.searchsorted(neg, pos, side="right")
    below = np.searchsorted(neg, pos, side="left")
    auc = int((ties_or_below + below).sum()) / (2*len(pos)*len(neg))
    tp = len(pos) - np.searchsorted(pos, pos, side="left")
    ap = math.fsum(tp/(tp+len(neg)-below)) / len(pos)
    return auc, ap


def calibration(y, p):
    # Bin-wise accumulated residuals give the weighted absolute calibration error.
    residuals = p - y
    ece = math.fsum(abs(math.fsum(residuals[(p >= b/10) & ((p < (b+1)/10) | (b == 9))]))
                    for b in range(10))/len(y)
    brier = math.fsum(residuals**2)/len(y)
    roc, ap = ranks(y, p)
    return dict(ece=ece,brier=brier,auroc=roc,auprc=ap)


def classification(y, answers):
    positive = answers == 1
    tp = int(positive[y == 1].sum())
    fp = int(positive[y == 0].sum())
    fn = int((~positive)[y == 1].sum())
    tn = int((~positive)[y == 0].sum())
    tpr = tp / (tp + fn)
    tnr = tn / (tn + fp)
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, precision=tp/(tp+fp) if tp+fp else 0.0,
                recall=tpr, specificity=tnr, fpr=fp/(tn+fp), f1=2*tp/(2*tp+fp+fn),
                accuracy=(tp+tn)/len(y), balanced_accuracy=(tnr+tpr)/2)


def splits(y):
    cv = call(StratifiedKFold, n_splits=5, shuffle=True, random_state=42)
    folds = list(call(cv.split, np.arange(len(y)), y))
    for fit, held in folds:
        require(len(fit)+len(held)==len(y) and not np.intersect1d(fit,held).size, "Fold overlap")
    require(np.array_equal(np.sort(np.concatenate([h for _,h in folds])),np.arange(len(y))),
            "Fold omissions or repeats")
    return folds


def fit(y, p, folds):
    train_cuts = [cutoffs(y[fit],p[fit]) for fit,_ in folds]
    return {name:[c[name] for c in train_cuts] for name in train_cuts[0]}


def reconstruct(y, p, parsed, train, folds, transferred=None):
    target = int(y.sum()) / len(y)
    known = probabilities(p, train, target)
    estimated, em = estimate(p, train)
    cal = [calibration(y, prob) for prob in (p, known, estimated)]
    require(cal[0]["auroc"] == cal[1]["auroc"] and cal[0]["auprc"] == cal[1]["auprc"],
            "Known prior adjustment changed ranking")
    rows = dict(greedy={**classification(y, parsed), **cal[0]})

    def fixed(name, prob, tau, index):
        rows[name] = {**classification(y,prob >= tau), **cal[index], "threshold":tau}

    fixed("raw_05",p,0.5,0)
    fixed("bayes",known,0.5,1)
    fixed("em",estimated,0.5,2)
    raw_cuts = fit(y,p,folds)
    for key, thresholds in raw_cuts.items():
        if key != "f1" and transferred is None:
            continue
        selected = np.zeros(len(y),dtype=bool)
        for (_,held),tau in zip(folds,thresholds,strict=True):
            selected[held] = p[held] >= tau
        rows["cf_"+key] = {**classification(y,selected), **cal[0], "thresholds":thresholds}
    if transferred is None:
        adjusted_cuts = fit(y,known,folds)
        transfer = {key:(median(raw_cuts[key]),median(adjusted_cuts[key])) for key in ("f1","r90")}
    else:
        transfer = None
        for key, tau in cutoffs(y,p).items():
            if key != "f1":
                fixed("oracle_"+key,p,tau,0)
        for key,(tau,refit) in transferred.items():
            fixed("transfer_raw_"+key,p,tau,0)
            fixed("transfer_bayes_"+key,known,tau,1)
            fixed("transfer_refit_bayes_"+key,known,refit,1)
    em.update(error=em["pi_hat"]-target, true_prior=target)
    details = None
    if transferred is None:
        details = {}
        for scale, values, cuts in (("raw",p,raw_cuts),("bayes",known,adjusted_cuts)):
            for key in ("f1","r90"):
                decisions = np.empty(len(y),bool)
                for (_,held),tau in zip(folds,cuts[key],strict=True):
                    decisions[held] = values[held] >= tau
                details[scale+"_"+key] = dict(thresholds=cuts[key],median=median(cuts[key]),
                                             pooled=classification(y,decisions))
    for key,row in rows.items():
        row["score"] = "bayes" if "bayes" in key else "em" if key=="em" else "raw"
    summary = dict(pi_train=train,pi_target=target,em=em,methods=rows,invalid=0,
                   greedy_diff_raw_05=int((parsed!=(p>=0.5)).sum()))
    return summary,transfer,details,known,estimated


def audit():
    digests,errors={},[]

    def read(path):
        data = path.read_bytes()
        digests[path.relative_to(DATA.parent).as_posix()] = hashlib.sha256(data).hexdigest()
        return data

    def compare(a,b,key):
        if isinstance(a,dict):
            require(type(b) is dict and set(a)==set(b), key+" fields differ")
            for k,v in a.items():
                compare(v,b[k],key+"."+k)
        elif isinstance(a,list):
            require(type(b) is list and len(a)==len(b),key+" list length differs")
            for i,v in enumerate(a):
                compare(v,b[i],f"{key}[{i}]")
        elif isinstance(a,(float,np.floating)):
            require(type(b) in (int,float) and math.isclose(a,b,rel_tol=0,abs_tol=TOL),
                    f"{key} expected {a} saw {b}")
            errors.append(float(abs(a-b)))
        else:
            require(type(a) is type(b) and a==b, f"{key} expected {a} saw {b}")
            if type(a) is int:
                errors.append(0)

    def csv_rows(name):
        return csv.DictReader(StringIO(read(OUT/name).decode("utf8")))

    def compare_csv(expect,obs,key):
        require(set(expect)==set(obs),key+" CSV columns differ")
        typed = {k:({"True":True,"False":False}[obs[k]] if type(x) is bool
                    else int(obs[k]) if type(x) is int else float(obs[k]) if isinstance(x,(float,np.floating))
                    else obs[k]) for k,x in expect.items()}
        compare(expect,typed,key)

    prior = {}
    for k in A+B:
        name = "baseline" if k=="noisy" else k
        path = DATA/f"{name}_train_pc.jsonl" if k in A else V2/"phase_b_datasets"/f"{k}.jsonl"
        counts = Counter(row["completion"] for row in map(json.loads,read(path).splitlines()))
        require(set(counts)=={"Yes","No"},k+" labels")
        prior[k] = dict(n=counts.total(), positives=counts["Yes"], pi_train=counts["Yes"]/counts.total())
    saved = json.loads(read(OUT/"results.json"))
    origin = json.loads(read(OUT/"transfer_thresholds.json"))
    predfile = csv_rows("predictions.csv")
    require(set(saved)=={"ADE","PHEE"} and set(origin)==set(A+B),"Dataset or transfer model mismatch")
    source,all_rows,em_rows={},{},{}
    count=0
    for dataset,label_path,n,positives in (("ADE",DATA/"held_out_test.jsonl",3135,641),
                                           ("PHEE",PHEE/"evaluation.jsonl",634,444)):
        gold = list(map(json.loads, read(label_path).splitlines()))
        y = np.asarray([x["label"] for x in gold],dtype=int)
        require(len(y)==n and set(y)=={0,1} and int(y.sum())==positives,dataset+" gold mismatch")
        if dataset=="PHEE":
            require(all(x["id"]==i for i,x in enumerate(gold)), "Unordered PHEE labels")
        folds = splits(y)
        ids = np.empty(n,dtype=int)
        for i,(_,held) in enumerate(folds):
            ids[held]=i
        require(set(saved[dataset])==set(A+B),dataset+" models")
        for name in saved[dataset]:
            key = dataset+"."+name
            where = V2/("logits_four" if name in A else "kaggle_phase_b") if dataset=="ADE" else PHEE/"kaggle/raw"
            rows = list(map(json.loads,read(where/(name+".jsonl")).splitlines()))
            require(len(rows)==n and all(r["id"]==i and r["gold"]==(int(y[i]) if dataset=="ADE" else None)
                                         for i,r in enumerate(rows)),key+" label join failure")
            answers = np.asarray([{"Yes":1,"No":0}[r["raw"]] for r in rows])
            require(all(a==r["greedy_pred"] for a,r in zip(answers,rows,strict=True)),key+" greedy mismatch")
            p = np.asarray([r["p_yes"] for r in rows],dtype=float)
            require(all(math.isclose(s,1/(1+math.exp(r["no_logit"]-r["yes_logit"])),rel_tol=0,abs_tol=TOL)
                        for r,s in zip(rows,p,strict=True)),key+" logit mismatch")
            train=prior[name]
            out,transfer,details,known,em = reconstruct(y,p,answers,train["pi_train"],folds,source.get(name))
            compare(out,saved[dataset][name],key)
            if dataset=="ADE":
                source[name]=transfer
                compare(details,origin[name],key+".source_cutoffs")
            fold_cutoffs = out["methods"]["cf_f1"]["thresholds"]
            for i in range(n):
                record = dict(dataset=dataset,model=name,id=i,fold=int(ids[i]),gold=int(y[i]),
                              greedy=int(answers[i]),p_yes=float(p[i]),p_bayes=float(known[i]),
                              p_em=float(em[i]),cf_f1_decision=int(p[i]>=fold_cutoffs[ids[i]]))
                compare_csv(record,next(predfile),f"{key}[{i}]")
                count+=1
            em_rows[dataset,name]=dict(dataset=dataset,model=name,train_n=train["n"],
                                       train_positive=train["positives"],pi_train=train["pi_train"],
                                       **{k:v for k,v in out["em"].items() if k!="trace"})
            for method,row in out["methods"].items():
                flat = dict(dataset=dataset,model=name,method=method,threshold=row.get("threshold",""))
                flat.update({f"fold_{j}":v for j,v in enumerate(row.get("thresholds",[""]*5))})
                flat.update({k:v for k,v in row.items() if k!="thresholds"})
                all_rows[dataset,name,method]=flat
    require(next(predfile,None) is None,"Extra predictions")
    sizes={}
    for filename,reference in (
        ("all_methods.csv",all_rows),
        ("transfer.csv",{k:v for k,v in all_rows.items() if k[2].startswith("transfer_")}),
        ("matched_sensitivity.csv",{k:v for k,v in all_rows.items() if k[2].startswith(("cf_r","oracle_r"))}),
        ("em_estimates.csv",em_rows)):
        seen=set()
        for row in csv_rows(filename):
            key=(row["dataset"],row["model"])
            if "method" in row:
                key+= (row["method"],)
            require(key in reference and key not in seen, filename+" unexpected row "+repr(key))
            seen.add(key)
            compare_csv(reference[key],row,filename+str(key))
        require(seen==set(reference),filename+" missing rows")
        sizes[filename]=len(seen)
    return dict(status="passed",audited_at=datetime.now().astimezone().isoformat(),
                n_predictions=count, method_rows=len(all_rows),csv_rows=sizes,
                numeric_checks=len(errors),max_absolute_error=max(errors),absolute_tolerance=TOL,
                sources=prior,sha256=digests,
                checks=["Counted original training completions and read both gold datasets directly.",
                        "Reread raw text predictions and checked score reconstruction from logits.",
                        "Verified all fold assignments, predictions, method rows, CSV exports and transferred cutoffs.",
                        "Searched all observed score levels using inclusive class counts and exact F1 comparisons.",
                        "Rebuilt prior-adjusted scores via likelihood ratios, EM trajectories via compensated sums, "
                        "AUROC via pairwise wins, AP via precision at each positive, and Brier/ECE via residuals."])


if __name__=="__main__":
    result=audit()
    target=OUT/"independent_audit.json"
    if target.exists():
        saved=json.loads(target.read_bytes())
        require({k:v for k,v in saved.items() if k!="audited_at"} ==
                {k:v for k,v in result.items() if k!="audited_at"},"Changed audit results")
    else:
        with target.open("x",encoding="utf8") as stream:
            json.dump(result,stream,indent=2,allow_nan=False)
            stream.write("\n")
    print(target)
    print({k:v for k,v in result.items() if k not in ("sources","sha256","checks")})
