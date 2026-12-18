"""Local extraction and checks of the original PHEE estimates, before recalibration.

Uses only standard-library code and the frozen PHEE results. The percentile
limits are taken from the original audited paired bootstrap without resampling.
"""
import csv
from hashlib import sha256
from itertools import groupby
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "data" / "upgrade_v2"
PHEE = DATA / "external_phee_github"
OUT = DATA / "recalibration_audit"
MODELS = ("clean", "noisy", "random_control", "verified", "prior_matched_noisy",
          "cleanlab_verified", "asymmetric_fn_noisy", "asymmetric_fn_cleanlab")
FLAGS = {"negated": "Processed JSON negation", "speculative": "Processed JSON speculation",
         "brat_negated": "BRAT negation", "brat_speculative": "BRAT speculation"}
RANK = ("auroc", "auprc")
PAIRS = [("cleanlab_verified", b) for b in
         ("noisy", "random_control", "prior_matched_noisy", "verified", "clean")]
PAIRS.append(("asymmetric_fn_cleanlab", "asymmetric_fn_noisy"))


def check(ok, label):
    if not ok:
        raise ValueError(label)


def read(name):
    return json.loads((PHEE / name).read_bytes())


def lines(name):
    return list(map(json.loads, (PHEE / name).read_bytes().splitlines()))


def rows(name):
    with (PHEE / name).open("r", encoding="utf8", newline="") as handle:
        return list(csv.DictReader(handle))


def digest(name):
    return sha256((PHEE / name).read_bytes()).hexdigest()


def counts(indices, gold, answers):
    # Validate the original all-valid greedy decisions before taking subsets.
    tp = sum(gold[i] == 1 and answers[i] == 1 for i in indices)
    tn = sum(gold[i] == 0 and answers[i] == 0 for i in indices)
    fp = sum(gold[i] == 0 and answers[i] == 1 for i in indices)
    fn = sum(gold[i] == 1 and answers[i] == 0 for i in indices)
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return dict(n=len(indices), tn=tn, fp=fp, fn=fn, tp=tp, invalid_count=0,
                invalid_by_true_label={"0": 0, "1": 0}, accuracy=(tp+tn)/len(indices),
                precision=tp/max(1, tp+fp), recall=sensitivity, specificity=specificity,
                fpr=fp/(fp+tn), balanced_accuracy=(sensitivity+specificity)/2,
                f1=2*tp/(2*tp+fp+fn))


def ranks(indices, gold, scores):
    # Equal scores share one precision threshold and contribute half a ROC win.
    order = sorted(indices, key=scores.__getitem__, reverse=True)
    positives = sum(gold[i] for i in order)
    negatives = len(order) - positives
    tp = fp = twice_wins = 0
    ap_terms = []
    for _, group in groupby(order, key=scores.__getitem__):
        labels = [gold[i] for i in group]
        pos = sum(labels)
        neg = len(labels) - pos
        twice_wins += neg * (2*tp + pos)
        tp += pos
        fp += neg
        ap_terms.append(pos * tp / (tp + fp))
    return dict(auroc=twice_wins/(2*positives*negatives),
                auprc=math.fsum(ap_terms)/positives)


def extract():
    paired = rows("paired.csv")
    source = read("comparisons.json")
    flat = rows("subgroups.csv")
    sensitivity = read("sensitivity.json")
    full = read("metrics.json")
    manifest = read("dataset_manifest.json")
    layers = read("annotation_layers.json")
    audit = read("independent_audit.json")
    check(audit["status"] == "passed" and audit["n_predictions"] == 8 * 634, "Prior audit")
    check(source["n_bootstrap"] == audit["n_bootstrap"] == 10_000 and
          source["seed"] == audit["seed"] == 42, "Bootstrap parameters")
    files = set(audit["input_sha256"]) | {
        "comparisons.json", "paired.csv", "subgroups.csv", "sensitivity.json",
        "selection_audit.jsonl", "annotation_layers.json", "independent_audit.json"}
    hashes = {name: digest(name) for name in sorted(files)}
    for name, saved in audit["input_sha256"].items():
        check(hashes[name] == saved, "Stale audit for "+name)
    check(hashes["selection_audit.jsonl"] == sensitivity["selection_ledger_sha256"] ==
          manifest["selection_audit_sha256"] == layers["ledger_sha256"], "Ledger hash")
    check(sensitivity["inputs"] == full["input_sha256"] and
          all(hashes[p] == d for p, d in sensitivity["inputs"].items()), "Input hashes")

    ledger = lines("selection_audit.jsonl")
    kept = [r for r in ledger if r["disposition"] == "retained"]
    records = lines("evaluation.jsonl")
    gold = [r["label"] for r in records]
    check(len(records) == len(kept) == 634 and sum(gold) == 444, "Gold counts")
    for i, (r, t) in enumerate(zip(records, kept, strict=True)):
        check(i == r["id"] == t["id"] and r["source_id"] == t["source_id"] and
              r["label"] == int(t["kind"] == "adverse_only") and
              all(r[k] is t[k] for k in ("negated","speculative")), "Gold join")

    def prefix(row):
        return row["source_id"].partition("_")[0]

    shared = {prefix(r) for r in ledger if r["normalized"]["all"]}
    excluded = [prefix(r) in shared for r in kept]
    check(excluded == [r["shared_prefix"]["all"] for r in kept], "ID prefixes")
    indices = {"full": list(range(len(gold))),
               "excluding_shared_prefix": [i for i, drop in enumerate(excluded) if not drop]}
    for k in ("negated", "speculative"):
        indices[k] = [i for i,r in enumerate(records) if r[k]]
        indices["brat_"+k] = [i for i,r in enumerate(kept) if r["brat"][k]]
        both = len(set(indices[k]) & set(indices["brat_"+k]))
        json_only = len(indices[k]) - both
        attr_only = len(indices["brat_"+k]) - both
        check(layers["retained"][k] == dict(both=both, cue_only=json_only,
              attribute_only=attr_only, neither=len(gold)-both-json_only-attr_only), k+" overlap")
    subsets = sensitivity["subsets"]
    trimmed = subsets["excluding_shared_prefix"]
    check(trimmed["n"] == len(indices["excluding_shared_prefix"]) == 616 and
          trimmed["positives"] == sum(gold[i] for i in indices["excluding_shared_prefix"]) == 430
          and trimmed["negatives"] == 186, "Prefix exclusion counts")
    csv_sub = {(row["flag"], row["condition"]): row for row in flat}
    check(len(csv_sub) == len(flat) == len(FLAGS)*len(MODELS), "CSV subgroup count")
    subgroups = {key: {} for key in FLAGS}
    raw_rows = {}
    error = []
    for model in MODELS:
        observations = lines("kaggle/raw/"+model+".jsonl")
        check(len(observations) == len(records) and all(
            r["id"] == i and r["gold"] is None and r["greedy_pred"] in (0, 1) and
            r["raw"].strip().casefold() == ("yes" if r["greedy_pred"] else "no") and
            0 <= r["p_yes"] <= 1 for i,r in enumerate(observations)), model+" prediction rows")
        raw_rows[model] = answers = [r["greedy_pred"] for r in observations]
        scores = [r["p_yes"] for r in observations]
        original = full["conditions"][model]
        for group, index in indices.items():
            if group in FLAGS:
                saved = (subsets[group]["conditions"][model]["greedy"] if group.startswith("brat_")
                         else original["subgroups"][group])
                subgroups[group][model] = saved
                row = csv_sub[group,model]
                for key,value in saved.items():
                    if key != "invalid_by_true_label":
                        check(float(row[key]) == value, f"{model} {group} CSV {key}")
            else:
                target = original if group == "full" else trimmed["conditions"][model]
                saved = target["greedy"]
                for k,v in ranks(index, gold, scores).items():
                    error.append(abs(target[k]-v))
            check(counts(index, gold, answers) == saved, f"{model} {group} classification")
    check(max(error) < 1e-12, "Rank metrics")
    check(len(paired) == len(PAIRS) == len(source["comparisons"]) == 6, "Pair count")
    check({(r["first"],r["second"]) for r in paired} == set(PAIRS), "Pair names")
    for row in paired:
        a,b = row["first"],row["second"]
        pair = source["comparisons"][a+"_vs_"+b]
        for metric in ("f1",*RANK):
            values = pair[metric]
            for key, x in values.items():
                check(float(row[metric+"_"+key]) == x, "Paired CSV mismatch")
            def get(name):
                item = full["conditions"][name]
                return (item["greedy"] if metric == "f1" else item)[metric]
            check(get(a)-get(b) == values["delta"], "Paired difference")
            lo, hi = values["ci_95_lower"], values["ci_95_upper"]
            check(-1 <= lo <= hi <= 1, "Invalid limits")
            if metric in RANK:
                values["excludes_zero"] = lo > 0 or hi < 0
        for key, x in pair["mcnemar"].items():
            check(float(row[key]) == x,"McNemar CSV mismatch")
        for first,second,key in [(a,b,"first_only_correct"), (b,a,"second_only_correct")]:
            check(sum(x == y != z for x,y,z in zip(raw_rows[first], gold, raw_rows[second], strict=True))
                  == pair["mcnemar"][key], "Discordances")
    full_order = sorted(MODELS,key=lambda k:full["conditions"][k]["greedy"]["f1"],reverse=True)
    reduced_order = sorted(MODELS,key=lambda k:trimmed["conditions"][k]["greedy"]["f1"],reverse=True)
    return dict(**source, subgroups=subgroups, excluding_shared_prefix=trimmed,
                flag_overlap=layers["retained"], greedy_f1_order_preserved=full_order==reduced_order,
                source_directory=PHEE.relative_to(REPO).as_posix(), input_sha256=hashes,
                checks=dict(previous_audit_hashes_verified=True, rows_per_model=len(gold),
                            profiles_checked=len(indices)*len(MODELS), max_rank_absolute_error=max(error),
                            paired_limits="Extracted from previous audited bootstrap and compared to paired.csv."))


def table(head, data):
    return "\n".join("| " + " | ".join(map(str,row)) + " |" for row in
                     [head,["---"]*len(head),*data])


def markdown(evidence):
    def citations(*names):
        return " · ".join(f"[{name}](../external_phee_github/{name})" for name in names)

    output = ["# PHEE evidence before recalibration",
              "All input paths below are relative to the project root under "
              + chr(96)+evidence["source_directory"]+"/"+chr(96)+". "
              "The [machine-readable appendix](phee_evidence.json) contains full precision and input SHA-256 hashes.",
              "## Paired differences in ranking",
              "First minus second on 634 sentences. Each estimate and 95% interval is shown at the precision "
              "saved in the original results. AUPRC is average precision. The original paired sentence bootstrap "
              "used 10,000 draws with seed 42 and no multiple-comparison correction. "
              "The limits were extracted from the audited results and checked against the CSV. "
              + citations("paired.csv","comparisons.json","independent_audit.json")]
    for metric in RANK:
        ranking = []
        for a,b in PAIRS:
            c = evidence["comparisons"][a+"_vs_"+b][metric]
            ranking.append([a,b,c["delta"],c["ci_95_lower"],c["ci_95_upper"],
                            "Yes" if c["excludes_zero"] else "No"])
        output.append(table(["First","Second","Δ"+metric.upper(),"Lower 95%","Upper 95%","Excludes zero"],ranking))
    output += ["## Greedy predictions by annotation layer",
               "The processed JSON flags follow cue spans. The BRAT flags refer to explicit event attributes. "
               "Each subgroup includes a sentence if any event matches the flag. Event type still determines "
               "the positive class. Small negative denominators limit subgroup specificity and FPR estimates. "
               "All predictions parsed successfully. Precision and F1 are scored as zero if no positives "
               "are predicted. Values below are proportions rounded to four decimals. "
               + citations("subgroups.csv","metrics.json","sensitivity.json","annotation_layers.json")]
    for flag, title in FLAGS.items():
        data = evidence["subgroups"][flag]
        example = data[MODELS[0]]
        output.append(f"### {title} ({example['tp']+example['fn']} positive, {example['fp']+example['tn']} negative)")
        keys = ["precision","recall","specificity","fpr","f1","accuracy","balanced_accuracy"]
        output.append(table(["Model","TP","FP","FN","TN","Precision","Recall","Specificity","FPR","F1",
                             "Accuracy","Balanced accuracy"],
            [[k,*[g[x] for x in ("tp","fp","fn","tn")],*[f"{g[x]:.4f}" for x in keys]]
             for k,g in data.items()]))
    reduced = evidence["excluding_shared_prefix"]
    change = "unchanged" if evidence["greedy_f1_order_preserved"] else "different"
    output += ["## Excluding shared source-ID prefixes",
               "Removing 18 sentences with a numeric ID prefix also present among ADE matches leaves 430 "
               "positive and 186 negative sentences. The greedy F1 ordering is "+change+". Prefixes are "
               "proxies. This screen cannot establish document independence. "
               + citations("sensitivity.json","selection_audit.jsonl","evaluation.jsonl","kaggle/raw/")]
    body = []
    for model, result in reduced["conditions"].items():
        g=result["greedy"]
        body.append([model,*[f"{g[k]:.6f}" for k in ("f1","precision","recall","specificity","accuracy","balanced_accuracy")],
                     *[f"{result[k]:.6f}" for k in RANK]])
    output.append(table(["Model","F1","Precision","Recall","Specificity","Accuracy","Balanced accuracy","AUROC","AUPRC"],body))
    return "\n\n".join(output)+"\n"


def main():
    evidence = extract()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, content in [("phee_evidence.json", json.dumps(evidence, indent=2, allow_nan=False)+"\n"),
                          ("phee_evidence.md", markdown(evidence))]:
        path = OUT/name
        payload = content.encode("utf8")
        if not path.exists():
            with path.open("xb") as fh:
                fh.write(payload)
        check(path.read_bytes() == payload, "Existing output differs "+name)
        print(path, len(payload), sha256(payload).hexdigest())
    print(evidence["checks"], "F1 order preserved", evidence["greedy_f1_order_preserved"])


if __name__ == "__main__":
    main()
