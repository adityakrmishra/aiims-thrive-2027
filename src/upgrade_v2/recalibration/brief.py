"""Render only audited results. No evaluation or external data access."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
D = ROOT/"data/upgrade_v2/recalibration_audit"
PHEE = D.parent/"external_phee_github"


def read(name):
    return json.loads((D/name).read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def write(name,sections):
    content = ("\n\n".join(sections)+"\n").encode()
    target = D/name
    if target.exists():
        check(target.read_bytes()==content,"Existing report differs: "+name)
    else:
        with target.open("xb") as f:
            f.write(content)
    print(name,len(content),sha(target))


def table(head, rows):
    def line(cells):
        check(len(cells)==len(head),"Table width")
        return "| "+" | ".join(map(str,cells))+" |"
    return "\n".join([line(head),line(["---"]*len(head)),*map(line,rows)])


def fmt(row, keys):
    return " / ".join(f"{row[k]:.4f}" for k in keys)


def limits(row):
    return f"{row['delta']:+.5f} [{row['ci_95_lower']:+.5f}, {row['ci_95_upper']:+.5f}]"


def operating(rows):
    sections = ["# PHEE operating points",
        "The denominators are 444 adverse-only positives and 190 therapeutic-only negatives. "
        "All cutoffs are inclusive. Retrospective thresholds use the full set. Each cross-fitted cutoff "
        "uses the other four folds. Performance is pooled across held-out decisions. "
        "Caution: rounded cutoffs can change tied decisions. For computation use the "
        "[full-precision thresholds](matched_sensitivity.csv) and [fold IDs and probabilities](predictions.csv)."]
    for method,title in [("oracle","Retrospective full PHEE"),("cf","Five-fold cross-fitting")]:
        body = []
        for k,v in rows.items():
            for pct in (80,85,90):
                r = v["methods"][f"{method}_r{pct}"]
                cuts = r["thresholds"] if method=="cf" else [r["threshold"]]
                body.append([k,pct," · ".join(f"{t:.6f}" for t in cuts),
                    *[f"{r[q]:.5f}" for q in ("precision","recall","specificity","fpr")],
                    r["fp"],r["fn"],"yes" if r["recall"]>=pct/100 else "no"])
        sections.extend(["## "+title,table(["Model","Target %","Thresholds in fold order" if method=="cf" else "Threshold",
                  "Precision","Recall","Specificity","Trap FPR","FP","FN","Met"],body)])
    sections.extend(["## ADE cutoff transfer",
        "Raw and Bayes apply the same numeric raw ADE threshold to PHEE. Refit Bayes first transforms ADE scores using "
        "the ADE oracle prior and selects cutoffs on that scale. In each case, the median across the five ADE "
        "training folds becomes the single cutoff. Both adjusted variants use the PHEE oracle prior. "
        "[ADE cutoffs](transfer_thresholds.json) · [PHEE transfer metrics](transfer.csv)"])
    for task,title in [("f1","Maximum training-fold F1"),("r90","90% training-fold recall")]:
        body=[]
        for k,v in rows.items():
            for method in ("raw","bayes","refit_bayes"):
                r=v["methods"]["transfer_"+method+"_"+task]
                body.append([k,method,f"{r['threshold']:.6f}",
                       *[f"{r[q]:.5f}" for q in ("f1","precision","recall","specificity","fpr","brier","ece")],
                       r["fp"],r["fn"]])
        sections.extend(["### "+title,table(["Model","Scale","Cutoff","F1","Precision","Recall","Specificity",
                                            "FPR","Brier","ECE","FP","FN"],body)])
    write("operating_points.md",sections)


def main():
    audit = read("independent_audit.json")
    inputs = read("inputs.json")
    ev = read("phee_evidence.json")
    check(audit["status"]=="passed" and audit["method_rows"]==176 and audit["n_predictions"]==30152,"Audit")
    for base,hashes in [(ROOT,audit["sha256"]),(ROOT,inputs["input_sha256"]),(PHEE,ev["input_sha256"])]:
        for file,h in hashes.items():
            check(sha(base/file)==h,"Stale audit for "+file)
    data = read("results.json")
    names = list(data["ADE"])
    for k,counts in inputs["training"].items():
        for field in ("pi_train","n","positives"):
            check(counts[field]==audit["sources"][k][field],"Prior mismatch")
    def row(d,k,m):
        return data[d][k]["methods"][m]
    def phe(k,m):
        return row("PHEE",k,m)
    misses = sum(phe(k,f"cf_r{pct}")["recall"]<pct/100 for k in names for pct in (80,85,90))
    check(misses==9 and not any(phe(k,"transfer_raw_r90")["recall"]>=0.90 for k in names),"Recall review")
    check(all(phe(k,f"oracle_r{pct}")["recall"]>=pct/100 for k in names for pct in (80,85,90)),
          "Oracle recall not met")
    operating(data["PHEE"])
    body=[]
    say=body.append
    say("# Recalibration and final synthesis")
    say("**Prior correction helped selectively.** On PHEE, Cleanlab went from 0.7745 greedy F1 to 0.9061 "
        "with either known priors or label-free EM. The same known-prior adjustment classified every sentence "
        "as positive for three other adapters. On ADE, the strongest recovery from collapsed recall came from "
        "choosing thresholds with labeled folds. [Full results](all_methods.csv)")
    say("This post-hoc analysis used fixed Qwen3.5-2B predictions from [ADE Phase A](../logits_four/), "
        "[ADE Phase B](../kaggle_phase_b/) and [blinded PHEE outputs](../external_phee_github/kaggle/raw/). "
        "All new files are under `data/upgrade_v2/recalibration_audit/`. [Source files and SHA-256](inputs.json)")
    say("## 1. Existing PHEE ranking evidence")
    say("First minus second, with 95% paired sentence-bootstrap intervals from 10,000 resamples, seed 42. "
        "AUPRC is average precision. Only two comparisons exclude zero for both measures. "
        "No multiplicity adjustment. [Exact intervals and subgroup tables](phee_evidence.md) · "
        "[Paired CSV](../external_phee_github/paired.csv) · [Original estimates](../external_phee_github/comparisons.json)")
    pairs=[]
    for key,c in ev["comparisons"].items():
        flags=[c[k]["excludes_zero"] for k in ("auroc","auprc")]
        pairs.append([key.replace("_vs_"," − "),limits(c["auroc"]),limits(c["auprc"]),
                      "Yes" if all(flags) else "No" if not any(flags) else "Mixed"])
    say(table(["Contrast","ΔAUROC [95% CI]","ΔAUPRC [95% CI]","Both exclude zero"],pairs))
    say("For negation, the highest greedy recall was 5/21 with JSON cues and 4/12 with explicit BRAT attributes. "
        "For speculation, Cleanlab detected 60/117 and 33/57 versus noisy 77/117 and 41/57. "
        "Only two BRAT speculation negatives were available. Removing 18 shared source-ID-prefix rows left "
        "430 positives and 186 negatives. The F1 ordering held, led by random control 0.8538, noisy 0.8177 "
        "and Cleanlab 0.7707. [Subgroups](../external_phee_github/subgroups.csv) · "
        "[616-row sensitivity](../external_phee_github/sensitivity.json)")
    say("## 2. PHEE matched sensitivity")
    say("Each cell gives **precision / achieved recall / therapeutic false-positive rate**. "
        "A dagger marks a missed target. Each training fold used the highest inclusive cutoff reaching its "
        "target. All 24 full-sample retrospective settings reached target, but 9 of 24 held-out settings "
        "fell short. The denominator for false positives is 190. [Both analyses, cutoffs and counts](operating_points.md) "
        "· [Full-precision CSV](matched_sensitivity.csv)")
    cells=[]
    for name in names:
        values=[]
        for pct in (80,85,90):
            r=phe(name,"cf_r"+str(pct))
            values.append(fmt(r,("precision","recall","fpr"))+(" †" if r["recall"]<pct/100 else ""))
        cells.append([name]+values)
    say(table(["Model","80% target","85% target","90% target"],cells))
    say("At the 90% target, asymmetric FN Cleanlab reached 0.9009 recall with 0.9132 precision and 38/190 "
        "false positives. Ordinary Cleanlab reached 0.8986 recall with 43/190 false positives. "
        "[Decision counts](matched_sensitivity.csv)")

    say("## 3. Priors and decision rules")
    say("Training fractions count the labels actually submitted, before any hidden provider split. "
        "True target prevalence was 641/3,135 (0.204466) on ADE and 444/634 (0.700315) on PHEE. "
        "EM used only the submitted prior and unlabeled target scores, initialized at the training prior, "
        "clipped input probabilities to [0.000001, 0.999999] and stopped at absolute change below 1e−7 "
        "or 200 iterations. A dagger marks a nonconverged final iterate. "
        "[Counts](inputs.json) · [Estimates, errors and iterations](em_estimates.csv) · [Trajectories](results.json)")
    priors=[]
    for name in names:
        src=inputs["training"][name]
        estimates=[]
        for d in data:
            em=data[d][name]["em"]
            estimates.append(f"{em['pi_hat']:.8f}"+("" if em["converged"] else " †"))
        priors.append([name,f"{src['positives']}/{src['n']}",f"{src['pi_train']:.6f}",*estimates])
    say(table(["Model","Positive / submitted","Training prior","ADE EM","PHEE EM"],priors))
    say("Each cell shows **F1 / recall / Brier / ECE**. Lower Brier and ECE are better. "
        "Bayes uses the true target prevalence as an oracle benchmark. Knowing the prior gives an information "
        "advantage without guaranteeing an upper bound on F1. EM is target-label-free. Both apply a 0.5 cutoff. "
        "Cross-fitting (CF) maximizes F1 on four labeled folds and scores the fifth, pooling held-out decisions. "
        "Five shuffled stratified folds with seed 42 were shared across models. Ties favor the highest threshold.")
    say("Greedy and CF use identical raw probabilities for calibration, so their Brier and ten-bin ECE agree. "
        "The saved greedy answer differed from the raw 0.5 rule at 71 ADE and 12 PHEE ties. "
        "[All methods, including the raw 0.5 control](all_methods.csv) · [Fold predictions](predictions.csv) · "
        "[Analysis rules](settings.json)")
    for d in data:
        say("### "+d)
        methods=("greedy","bayes","em","cf_f1")
        say(table(["Model","Greedy","Bayes, known prior","EM","CF threshold"],
                  [[name]+[fmt(row(d,name,m),("f1","recall","brier","ece")) for m in methods] for name in names]))
    say("## 4. ADE threshold transfer to PHEE")
    say("The median of five ADE training-fold cutoffs gives one threshold per objective and model. "
        "Each cell gives **F1 / recall** on PHEE. The Bayes columns apply the same numeric threshold to "
        "PHEE probabilities adjusted using the known PHEE prior. Raw transfer needs no PHEE labels. "
        "A separate sensitivity check refits on adjusted ADE probabilities before transfer. "
        "[Thresholds](transfer_thresholds.json) · [All three variants](transfer.csv) · "
        "[Detailed results](operating_points.md)")
    say(table(["Model","F1 cutoff, raw","F1 cutoff, Bayes","90% cutoff, raw","90% cutoff, Bayes"],
              [[name]+[fmt(phe(name,"transfer_"+scale+"_"+task),("f1","recall"))
                       for task in ("f1","r90") for scale in ("raw","bayes")] for name in names]))
    say("None of the raw 90% ADE cutoffs achieved 90% recall on PHEE. Applying those cutoffs after Bayes adjustment "
        "reached the recall target for all eight, but four labeled every therapeutic negative as adverse. "
        "[Transferred operating points](transfer.csv)")
    say("## 5. Interpretation and verification")
    say("- **ADE.** Known priors left prior-matched noisy recall at 0.0109 and raised asymmetric noisy recall "
        "only to 0.0546. Label-tuned CF raised those recalls to 0.6973 and 0.7098, with 330 and 273 false "
        "positives. Asymmetric Cleanlab improved from 0.2746 greedy recall to 0.4165 with Bayes and 0.7332 "
        "with CF. EM missed 640 of 641 positives for that model. [Counts](all_methods.csv)\n"
        "- **PHEE.** Cleanlab EM estimated 0.7033 against the true 0.7003. Its false negatives fell from 159 "
        "to 29, while false positives rose from 7 to 57. Bayes classified every row as positive for noisy, "
        "random control and prior-matched noisy. Their 0.8237 F1 equals the always-positive score with "
        "zero specificity. [Estimates](em_estimates.csv) · [Errors](all_methods.csv)\n"
        "- **Ranking.** Bayes preserved AUROC and AUPRC for all 16 model–dataset pairs. The PHEE greedy "
        "F1 leader was random control. With CF, verified led at 0.9050 and noisy and Cleanlab tied at 0.8970. "
        "Asymmetric Cleanlab had the highest PHEE AUROC (0.9261), yet its CF F1 was 0.8980. "
        "Threshold choice explains much of the gap, without establishing identical model order or a universal "
        "filtering benefit. [Metrics](all_methods.csv)")
    say("These are exploratory analyses on fixed predictions. Synthetic training-label corruption and different "
        "negative definitions make pure prior shift uncertain. Cross-fitting uses local labels. It cannot substitute "
        "for a prospective evaluation. Source-prefix overlap limits independence, and the existing ranking intervals "
        "do not test adjusted F1 differences. [Overlap audit](../external_phee_github/near_overlap.json)")
    say(f"**Independent audit passed.** Rebuilt {audit['n_predictions']:,} predictions, {audit['method_rows']} "
        f"method rows and {audit['numeric_checks']:,} numeric checks with a maximum absolute difference of "
        f"{audit['max_absolute_error']:.3g}. The protected-file check covers the original 53 files and additional "
        "source and result files. All analysis ran locally on CPU using saved predictions. "
        "[Audit](independent_audit.json) · [Integrity](integrity.json) · [Tests](tests.txt) · [Log](PROGRESS.md)")
    write("RECALIBRATION_AND_FINAL_SYNTHESIS_BRIEF.md",body)


if __name__=="__main__":
    main()
