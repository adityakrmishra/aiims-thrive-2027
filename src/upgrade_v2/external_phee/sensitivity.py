"""Descriptive sensitivity checks on frozen predictions, after the primary audit."""
import json
import numpy as np
import score_external as score
from audit_external import audit_a, compare, require

D = score.ROOT


def read(filename):
    return json.loads((D/filename).read_bytes())


def build():
    dataset = read("dataset_manifest.json")
    audited = read("independent_audit.json")
    require(audited["status"] == "passed" and
            all(score.digest(D/f) == h for f, h in audited["input_sha256"].items()),
            "Primary audit missing or stale")
    require(score.digest(D/"selection_audit.jsonl") == dataset["selection_audit_sha256"],
            "Selection ledger changed")
    y, greedy, scores, flags, hashes = score.load_inputs()
    ledger = list(map(json.loads, (D/"selection_audit.jsonl").read_bytes().splitlines()))
    kept = [r for r in ledger if r["disposition"] == "retained"]
    gold = list(map(json.loads, (D/"evaluation.jsonl").read_bytes().splitlines()))
    require(all(r["id"] == t["id"] and r["source_id"] == t["source_id"]
                and (r["kind"] == "adverse_only") == bool(t["label"])
                for r,t in zip(kept, gold, strict=True)), "Order or label mismatch")
    prefix = lambda r: r["source_id"].partition("_")[0]
    dropped = {prefix(r) for r in ledger if r["normalized"]["all"]}
    masks = {"brat_"+key: np.array([r["brat"][key] for r in kept]) for key in flags}
    masks["excluding_shared_prefix"] = np.array([prefix(r) not in dropped for r in kept])
    require(masks["excluding_shared_prefix"].tolist() ==
            [not r["shared_prefix"]["all"] for r in kept], "Prefix mismatch")
    subsets, errors = {}, []
    for key, mask in masks.items():
        g = y[mask]
        result = {}
        require(set(g) == {0,1}, "Insufficient subgroup classes")
        for name in score.NAMES:
            p, pred = scores[name][mask], greedy[name][mask]
            classification = score.base._classification(g, pred)
            expected = audit_a._confusion(g, np.asarray([None if a == -1 else int(a) for a in pred]))
            compare(expected, classification, errors, name+"."+key)
            row = {"greedy": classification}
            if key == "excluding_shared_prefix":
                row.update(auroc=float(score.base._checked(score.roc_auc_score,g,p)),
                           auprc=float(score.base._checked(score.average_precision_score,g,p)))
                compare(list(audit_a._ranks(p[g==1],p[g==0])), [row["auroc"],row["auprc"]],
                        errors, name+".rank")
            result[name] = row
        subsets[key] = dict(n=len(g), positives=int(g.sum()), negatives=int((g==0).sum()),
                            conditions=result)
    return dict(description="Exploratory checks only. Unchanged labels and predictions. Raw BRAT attribute "
                "subsets replace processed flags. A separate subset excludes retained rows sharing a numeric "
                "ID prefix with any excluded ADE match. Prefixes are proxies, not a guarantee of independence.",
                selection_ledger_sha256=dataset["selection_audit_sha256"], inputs=hashes, subsets=subsets,
                checks=dict(compared=len(errors), max_absolute_difference=float(max(errors))))


if __name__ == "__main__":
    report = build()
    target = D/"sensitivity.json"
    if target.exists():
        require(report == read(target.name), "Sensitivity results differ")
    else:
        with target.open("x",encoding="utf8") as f:
            json.dump(report,f,indent=2,allow_nan=False)
    print(report["checks"])
    for k,v in report["subsets"].items():
        print(k, v["n"], v["positives"], v["negatives"])
