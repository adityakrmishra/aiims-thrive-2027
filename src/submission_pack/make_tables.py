"""Format audited values for THRIVE. stdlib only. No training, sampling or inference."""
from pathlib import Path
import hashlib
import json
import math
import os
import re


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/submission_pack/MASTER_TABLES.md"
DATA = ROOT / "data"
V2 = DATA / "upgrade_v2"
ADE = V2 / "kaggle_phase_b"
BERT = V2 / "biomedbert_four"
PHASE_A = V2 / "logits_four"
FILTER = V2 / "phase_b_datasets"
PHEE = V2 / "external_phee_github"
RECAL = V2 / "recalibration_audit"
FOUR = DATA / "kaggle_four"
TWO = DATA / "kaggle_evaluation"
LABEL = {
    "clean": "Clean", "noisy": "Noisy", "random_control": "Random removal",
    "verified": "Oracle verified", "prior_matched_noisy": "Prior-matched noisy",
    "cleanlab_verified": "Cleanlab", "asymmetric_fn_noisy": "FN-heavy noisy",
    "asymmetric_fn_cleanlab": "FN-heavy Cleanlab",
}
NAMES = tuple(LABEL)
BOTH = NAMES[:4]
TAGS = ("f1", "precision", "recall", "specificity", "accuracy", "balanced_accuracy")
COUNTS = ("tp", "fp", "fn", "tn")
RANK = ("auroc", "auprc", "brier", "ece")


def require(ok, what):
    if not ok:
        raise ValueError(what)


def read(path, expected=None):
    blob = path.read_bytes()
    if expected is not None:
        require(hashlib.sha256(blob).hexdigest() == expected, f"Audit digest mismatch for {path}")
    return json.loads(blob)


def audited(folder, file="metrics.json"):
    audit = read(folder / "independent_audit.json")
    require(audit["status"] == "passed", folder)
    return read(folder / file, audit["input_sha256"][file])


def source(*files):
    links = []
    for f in files:
        require(f.is_file(), f)
        label = f.relative_to(ROOT).as_posix()
        href = Path(os.path.relpath(f, OUT.parent)).as_posix()
        links.append(f"[{label}]({href})")
    return "**Sources**  " + " · ".join(links)


def grid(head, rows, left=1):
    def line(cols):
        require(len(head) == len(cols), "Table column count")
        return "| " + " | ".join(map(str, cols)) + " |"
    return "\n".join([line(head), line(["---"]*left + ["---:"]*(len(head)-left)), *map(line, rows)])


def vals(row, fields, precision=4):
    return [f"{row[k]:.{precision}f}" for k in fields]


def ints(row):
    return [f"{row[k]:,}" for k in COUNTS]


def ci(r):
    return f"{r['delta']:+.5f} [{r['ci_95_lower']:+.5f}, {r['ci_95_upper']:+.5f}]"


def contrasts(pairs, scores):
    rows = []
    for pair, values in pairs.items():
        a, b = pair.split("_vs_")
        for metric in ("f1", "auroc", "auprc"):
            l, r = scores[a], scores[b]
            if metric == "f1":
                l, r = l["greedy"], r["greedy"]
            require(math.isclose(l[metric]-r[metric],values[metric]["delta"],abs_tol=1e-12), pair)
        mc = values["mcnemar"]
        rows.append([f"{LABEL[a]} − {LABEL[b]}", *[ci(values[m]) for m in ("f1","auroc","auprc")],
                     f"{mc['first_only_correct']} / {mc['second_only_correct']}", f"{mc['p_value']:.5g}"])
    return grid(["First − second","ΔF1 [95% CI]","ΔAUROC [95% CI]","ΔAUPRC [95% CI]",
                 "Only correct, first / second","McNemar p"],rows)


def original_pairs():
    record = read(FOUR/"local_audit.json")
    four = read(FOUR/"final_results.json",record["files"]["final_results.json"])
    original = read(TWO/"local_audit.json")
    primary = read(TWO/"final_results.json",original["files"]["final_results.json"])
    a = audited(PHASE_A)["bootstrap"]
    require((a["seed"],a["n_bootstrap"])==(42,10000), "Original draws")
    result = {}
    for key,v in four["comparisons"].items():
        require(all(math.isclose(x,record["comparisons"][key][field],rel_tol=1e-12,abs_tol=0)
                    for field,x in v.items()), "Unverified pair "+key)
        result[key] = dict(f1=dict(delta=v["delta_f1"],ci_95_lower=v["ci_95_lower"],ci_95_upper=v["ci_95_upper"]),
                           mcnemar=dict(first_only_correct=v["candidate_only_correct"],
                                        second_only_correct=v["reference_only_correct"],p_value=v["mcnemar_p"]),
                           **a["comparisons"][key])
    old = primary["paired_bootstrap_f1_diff"]
    new = result["verified_vs_noisy"]["f1"]
    require([new[k] for k in ("delta","ci_95_lower","ci_95_upper")]==
            [old[k] for k in ("observed_delta_f1","ci_95_lower","ci_95_upper")], "Primary change")
    return result


def build():
    ade, bert, ph = (audited(x) for x in (ADE,BERT,PHEE))
    q, b, p = [r["conditions"] for r in (ade,bert,ph)]
    check = read(RECAL/"independent_audit.json")
    require(check["status"]=="passed", "Recalibration audit")
    def receipt(file):
        path = RECAL/file
        return read(path,check["sha256"][path.relative_to(ROOT).as_posix()])
    rec = receipt("results.json")
    integrity = read(RECAL/"integrity.json")
    def previous(file):
        path = RECAL/file
        return read(path,integrity["sha256"][path.relative_to(ROOT).as_posix()])
    training = previous("inputs.json")["training"]
    ev = previous("phee_evidence.json")
    f_audit = read(FILTER/"independent_audit.json")
    filters = read(FILTER/"filter_audit.json",f_audit["filter_audit_sha256"])["candidates"]
    require(not f_audit["pending"] and f_audit["status"].startswith("passed"),"Filter evidence")
    for k,r in filters.items():
        for field,value in f_audit["reconstructed"][k].items():
            require(r[field]==value,(k,field))
    require(set(q)==set(p)==set(training)==set(NAMES) and set(b)==set(BOTH), "Model names")
    for group,size,pos in ((ade,3135,641),(bert,3135,641),(ph,634,444)):
        require(group["n"]==size and group["positives"]==pos and group["negatives"]==size-pos,"Cohort")
        for model,row in group["conditions"].items():
            g = row["greedy"]
            require(g["invalid_count"]==0 and g["tp"]+g["fn"]==pos and g["tn"]+g["fp"]==size-pos,"Counts")
            if group is bert:
                continue
            ref = rec["ADE" if group is ade else "PHEE"][model]["methods"]["greedy"]
            for key in COUNTS+TAGS+RANK:
                require(math.isclose(ref[key],(row if key in RANK else g)[key],abs_tol=1e-12),model+" "+key)

    out=[]
    add=out.append
    add("# THRIVE 2027 · Adverse drug event detection")
    add("**Master tables for poster, oral presentation and manuscript**  \n"
        "The prespecified primary endpoint was positive-class F1 for oracle verification versus noisy "
        "training on held-out ADE Corpus V2 sentences. Additional controls, ranking analyses, PHEE "
        "validation and recalibration are exploratory. All results refer to fixed trained models.")
    add("**Reading the tables.** Rates use the 0–1 scale unless marked %. Recall means sensitivity. "
        "FP and FN count false positives and false negatives. AUPRC is non-interpolated average precision. "
        "Expected calibration error (ECE) uses ten equal-width bins. Lower Brier score and ECE indicate "
        "smaller probability errors. Links display paths relative to the project root.")
    add("## 1. Training conditions")
    add("Counts refer to submitted labels before any internal provider split. The first four conditions "
        "also have BiomedBERT comparators. Oracle verification uses agreement between the two corpus "
        "annotations. The prior-matched sample controls size and observed class distribution, while "
        "sentence membership differs. FN-heavy corruption flips 30% of positive and 2% of negative labels.")
    add(grid(["Condition","Saved key","Positive","Negative","Total","Positive %"],
             [[LABEL[k],chr(96)+k+chr(96),f"{r['positives']:,}",f"{r['negatives']:,}",f"{r['n']:,}",
               f"{r['pi_train']:.3%}"] for k in NAMES for r in [training[k]]],2))
    add(source(RECAL/"inputs.json",FILTER/"filter_audit.json",BERT/"manifest.json"))
    add("## 2. Held-out ADE Corpus V2")
    add("**3,135 sentences · 641 adverse events · 2,494 negatives.** Qwen3.5-2B uses the saved greedy "
        "Yes/No answer. BiomedBERT uses the class with the highest score. All outputs were valid. "
        "Differences in training protocol and decision rules preclude attributing differences solely to model architecture.")
    ade_models = [(label,LABEL[k],rows[k]) for label,rows,keys in
                  (("Qwen",q,NAMES),("BiomedBERT",b,BOTH)) for k in keys]
    add("### 2a. Classification and error counts")
    add(grid(["Family","Condition","F1","Precision","Recall","Specificity","Accuracy","Balanced accuracy",
              "TP","FP","FN","TN"],
             [[fam,name,*vals(r["greedy"],TAGS),*ints(r["greedy"])] for fam,name,r in ade_models],2))
    add(source(ADE/"metrics.json",BERT/"metrics.json",BERT/"manifest.json"))
    add("### 2b. Ranking and probability calibration")
    add("Qwen probabilities renormalize the first-token Yes and No logits. The BiomedBERT probabilities "
        "come from its classification head. Ranking metrics do not use the greedy decision threshold.")
    add(grid(["Family","Condition","AUROC","AUPRC","Brier","ECE"],
             [[fam,name,*vals(r,RANK,5)] for fam,name,r in ade_models],2))
    add(source(ADE/"metrics.json",BERT/"metrics.json",PHASE_A/"metrics.json"))
    add("### 2c. Cross-fitted sensitivity targets")
    add("Cells give **precision / observed recall**. Each fold uses cutoffs selected on the other four "
        "stratified folds. A dagger denotes a missed target. The final columns show error counts at "
        "the 90% target. These cutoffs use local labels.")
    def point(r,t):
        return " / ".join(vals(r,("precision","recall"))) + (" †" if r["recall"]<float(t) else "")
    add(grid(["Family","Condition","80% target","85% target","90% target","Specificity at 90%","FP at 90%","FN at 90%"],
        [[fam,name,*[point(r["oof"][t],t) for t in ("0.80","0.85","0.90")],
          f"{high['specificity']:.4f}",high["fp"],high["fn"]] for fam,name,r in ade_models for high in [r["oof"]["0.90"]]],2))
    add(source(ADE/"metrics.json",ADE/"thresholds.csv",BERT/"metrics.json"))
    add("## 3. Paired ADE comparisons")
    add("Differences are first minus second. Percentile confidence intervals use 10,000 paired sentence "
        "resamples with seed 42. Exact two-sided McNemar tests compare discordant correctness. The p-values "
        "do not test F1 or ranking. All intervals and tests are unadjusted. They omit training variability "
        "and possible within-report dependence. These conventions also apply to the PHEE comparisons.")
    add("### 3a. Original comparison and four additional exploratory contrasts")
    add("Only the oracle verified minus noisy F1 contrast was the primary endpoint. Ranking was added later.")
    add(contrasts(original_pairs(),q))
    add(source(TWO/"final_results.json",FOUR/"final_results.json",PHASE_A/"metrics.json"))
    add("### 3b. Exploratory Phase B comparisons")
    add(contrasts(audited(ADE,"comparisons.json")["comparisons"],q))
    add("The causal-evidence subsets and an asymmetric oracle adapter were never trained. "
        "Their comparisons remain unavailable.")
    add(source(ADE/"comparisons.json",ADE/"independent_audit.json"))
    add("## 4. Training filters without oracle labels")
    add("Cleanlab used five-fold out-of-fold BiomedBERT probabilities from noisy labels. "
        "A frozen Qwen model assessed the drug, effect and explicit link for causal evidence. "
        "The audit uses known injected flips to score removal decisions. True positives here are "
        "removed flips. False positives are removed unflipped examples. Residual noise uses retained rows.")
    filt = [("Symmetric","Cleanlab","cleanlab_verified"),("Symmetric","Causal evidence","causal_evidence_verified"),
            ("FN-heavy","Cleanlab","asymmetric_fn_cleanlab"),("FN-heavy","Causal evidence","asymmetric_fn_causal")]
    add(grid(["Noise","Filter","Kept","Dropped","Flips removed / injected","Unflipped lost","Flips left",
              "Residual %","Precision","Recall","F1"],
        [[reg,label,f"{r['rows_retained']:,}",f"{r['rows_dropped']:,}",f"{r['filter_confusion']['tp']:,} / {r['injected_flips']:,}",
          f"{r['filter_confusion']['fp']:,}",r["corrupted_retained"],f"{r['residual_noise_rate']:.3%}",
          *vals(r,("filter_precision","filter_recall","filter_f1"),5)] for reg,label,k in filt for r in [filters[k]]],2))
    add("The same 1,162 contradictory verdicts among 17,761 causal-evidence responses were retained "
        "as abstentions in each noise regime. No downstream performance estimate exists for those subsets. "
        "The prior-matched control retained 2,111 flips among 14,209 rows and shared 12,098 texts with oracle verification.")
    add(source(FILTER/"filter_audit.json",FILTER/"independent_audit.json",V2/"causal/response_audit.json",
               V2/"PHASE_A_AND_ZERO_ORACLE_FILTER_BRIEF.md"))

    add("## 5. PHEE external evaluation")
    m = audited(PHEE,"dataset_manifest.json")
    require(m["source"]["exclusive_disposition"]==dict(ade_exact=4179,ade_normalized_only=1,mixed_only=13,retained=634),
            "PHEE exclusions")
    add("We pooled 4,827 sentences from the public GitHub release. Excluding 4,180 normalized ADE matches "
        "(including 4,179 exact matches) and 13 additional mixed sentences left 634 unique rows. "
        "The 444 positives contain adverse events only. All 190 negatives are potential therapeutic events. "
        "Trap FPR equals FP divided by 190. The evaluation used existing adapters with no PHEE fine-tuning. "
        "The original BiomedBERT jobs did not persist reusable weights for PHEE inference.")
    add(grid(["Qwen","F1","Precision","Recall","Specificity","Accuracy","Balanced accuracy","Trap FPR","TP","FP","FN","TN"],
        [[LABEL[k],*vals(r,TAGS+("fpr",)),*ints(r)] for k in NAMES for r in [p[k]["greedy"]]]))
    add(source(PHEE/"dataset_manifest.json",PHEE/"metrics.json",PHEE/"biomedbert_inventory.json"))
    add("### 5a. Ranking, calibration and shared-source sensitivity")
    subset = ev["excluding_shared_prefix"]
    require((subset["n"],subset["positives"],subset["negatives"])==(616,430,186), "Sensitivity counts")
    add("Removing 18 rows sharing a numeric ID prefix with an excluded ADE match left 616 sentences "
        "(430 positive, 186 negative). This excluded all eight high word-overlap pairs from the "
        "exploratory Jaccard screen. Prefixes are proxies. Document independence remains uncertain.")
    add(grid(["Qwen","AUROC","AUPRC","Brier","ECE","616 F1","616 AUROC","616 AUPRC"],
             [[LABEL[k],*vals(p[k],RANK,5),*vals(r["greedy"],("f1",),5),*vals(r,("auroc","auprc"),5)]
              for k in NAMES for r in [subset["conditions"][k]]]))
    add(source(PHEE/"metrics.json",PHEE/"sensitivity.json",PHEE/"near_overlap.json",RECAL/"phee_evidence.json"))
    add("### 5b. Exploratory paired PHEE contrasts")
    add(contrasts(audited(PHEE,"comparisons.json")["comparisons"],p))
    add("The ranking intervals exclude zero for both metrics only for Cleanlab versus prior-matched noisy "
        "and FN-heavy Cleanlab versus FN-heavy noisy. These comparisons use the original greedy responses "
        "and raw rankings, before recalibration.")
    add(source(PHEE/"comparisons.json",PHEE/"independent_audit.json"))
    add("### 5c. Negation and speculation")
    add("Processed JSON flags correspond to cue spans. BRAT flags refer to explicit event attributes. "
        "Rows can belong to both subgroups. Event type determines the binary label even when a cue is present. "
        "Tiny negative denominators limit interpretation. Precision is scored as zero if no positives were predicted.")
    for title,flags in (("Negation",("negated","brat_negated")),("Speculation",("speculative","brat_speculative"))):
        add("**"+title+"**")
        add(grid(["Definition","Qwen","N","TP","FP","FN","TN","F1","Precision","Recall","Specificity","FPR"],
            [[label,LABEL[k],r["n"],*ints(r),*vals(r,("f1","precision","recall","specificity","fpr"))]
             for flag,label in zip(flags,("JSON cue","BRAT attribute"),strict=True)
             for k in NAMES for r in [ev["subgroups"][flag][k]]],2))
        add(source(PHEE/"subgroups.csv",PHEE/"annotation_layers.json",RECAL/"phee_evidence.json"))

    add("## 6. Post-hoc probability and threshold analyses")
    add("The Bayes adjustment uses the true target prevalence, an oracle benchmark. Expectation maximization (EM) "
        "uses unlabeled target probabilities and the submitted training prior. Both use a 0.5 cutoff. "
        "F1 cross-fitting (CF) uses labeled folds to choose thresholds. Its Brier score and ECE remain "
        "unchanged because thresholds alter decisions only. These are exploratory results.")
    add("### 6a. EM target-prior estimates")
    add("True target prevalence was 641/3,135 for ADE and 444/634 for PHEE. Signed errors are estimated "
        "minus true prevalence. EM clipped inputs to [0.000001, 0.999999]. A dagger marks a last iterate "
        "that failed to reach absolute change below 10⁻⁷ at 200 iterations.")
    def em_triplet(x):
        return [f"{x['pi_hat']:.8f}",f"{x['error']:+.6f}",str(x["iterations"])+("" if x["converged"] else " †")]
    add(grid(["Qwen","Training prior","ADE estimate","Error","Steps","PHEE estimate","Error","Steps"],
        [[LABEL[k],f"{training[k]['pi_train']:.6f}",*em_triplet(rec["ADE"][k]["em"]),
          *em_triplet(rec["PHEE"][k]["em"])] for k in NAMES]))
    add(source(RECAL/"inputs.json",RECAL/"em_estimates.csv",RECAL/"results.json"))
    for letter,d in (("b","ADE"),("c","PHEE")):
        add(f"### 6{letter}. {d} decision rules")
        n_ties = sum(rec[d][k]["greedy_diff_raw_05"] for k in NAMES)
        add(f"The raw ≥0.5 decision differed from greedy at {n_ties} tied scores across all adapters. "
            "The first four columns after the rule describe classification. A dagger marks nonconverged EM.")
        rows = []
        for k in NAMES:
            for method,caption in [("greedy","Greedy"),("raw_05","Raw ≥0.5"),("bayes","Bayes"),
                                   ("em","EM"),("cf_f1","CF F1")]:
                r=rec[d][k]["methods"][method]
                if method=="em" and not rec[d][k]["em"]["converged"]:
                    caption+=" †"
                rows.append([LABEL[k],caption,*vals(r,("f1","precision","recall","specificity")),
                             r["fp"],r["fn"],*vals(r,("brier","ece"))])
        add(grid(["Qwen","Rule","F1","Precision","Recall","Specificity","FP","FN","Brier","ECE"],rows,2))
        if d=="PHEE":
            all_yes = {k for k in NAMES if rec[d][k]["methods"]["em"]["fp"]==190 and rec[d][k]["methods"]["em"]["tp"]==444}
            require(all_yes=={"noisy","random_control","prior_matched_noisy","asymmetric_fn_noisy"}, "EM specificity")
            add("EM led to all-positive decisions for noisy, random removal, prior-matched noisy and "
                "FN-heavy noisy. All four therefore attained F1 of 0.8237 with zero specificity. "
                "For Cleanlab, EM reduced misses from 159 to 29 while raising false positives from 7 to 57.")
        add(source(RECAL/"results.json",RECAL/"all_methods.csv",RECAL/"independent_audit.json"))
    add("### 6d. PHEE cross-fitted recall targets")
    add("Each cell gives **precision / achieved recall / trap FPR**. A dagger marks a missed recall target.")
    def sensitivity(r,t):
        return " / ".join(vals(r,("precision","recall","fpr")))+(" †" if r["recall"]<t/100 else "")
    add(grid(["Qwen","80% target","85% target","90% target","FP at 90%","FN at 90%"],
             [[LABEL[k],*[sensitivity(ms[f"cf_r{t}"],t) for t in (80,85,90)],
               ms["cf_r90"]["fp"],ms["cf_r90"]["fn"]] for k in NAMES for ms in [rec["PHEE"][k]["methods"]]]))
    add(source(RECAL/"results.json",RECAL/"matched_sensitivity.csv"))
    add("### 6e. ADE threshold transfer to PHEE")
    add("Cells show **F1 / observed recall / trap FPR**. The median ADE training-fold cutoff was applied "
        "unchanged to raw or known-prior-adjusted PHEE scores. The raw transfer used no PHEE labels. "
        "The source CSV also reports a sensitivity analysis with adjusted ADE cutoffs.")
    def transfer(r):
        return " / ".join(vals(r,("f1","recall","fpr")))
    add(grid(["Qwen","F1 rule, raw","F1 rule, Bayes","90% rule, raw","90% rule, Bayes"],
        [[LABEL[k],*[transfer(rec["PHEE"][k]["methods"][f"transfer_{scale}_{rule}"])
                     for rule in ("f1","r90") for scale in ("raw","bayes")]] for k in NAMES]))
    add("None of the raw 90% ADE cutoffs reached 90% recall on PHEE. All eight reached the target "
        "after adjustment, but four misclassified every therapeutic negative.")
    add(source(RECAL/"transfer.csv",RECAL/"transfer_thresholds.json",RECAL/"results.json"))
    add("## Reporting limits")
    add("Each training condition has one fitted model. Confidence intervals describe sentence sampling "
        "conditional on those fits. Reuse of the same evaluation sets, related source material, synthetic "
        "label corruption and potentially changing class-conditional score distributions limit inference. "
        "A positive sentence is a text classification result. The counts do not establish patient outcomes, "
        "drug causality or clinical alert rates.")
    return "\n\n".join(out)+"\n"


if __name__=="__main__":
    text=build()
    links=re.findall(r"\]\(([^)]+)\)",text)
    require(all((OUT.parent/link).is_file() for link in links),"Source link")
    OUT.parent.mkdir(parents=True,exist_ok=True)
    payload=text.encode("utf-8")
    if not OUT.exists():
        with OUT.open("xb") as fp:
            fp.write(payload)
    require(OUT.read_bytes()==payload,"Different master tables already present")
    print(OUT,len(payload),"bytes",len(links),"source links",hashlib.sha256(payload).hexdigest())
