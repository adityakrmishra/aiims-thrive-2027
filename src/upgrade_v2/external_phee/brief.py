"""Publish tables only from checked, frozen PHEE predictions and score files."""
import csv
from io import StringIO
import json
from pathlib import Path
from build_dataset import ROOT, check, sha, write

def read(name):
    return json.loads((ROOT/name).read_bytes())


def dec(x):
    return f"{x:.4f}" if x is not None else "NA"


def interval(x):
    return f"{x['delta']:+.5f} [{x['ci_95_lower']:+.5f}, {x['ci_95_upper']:+.5f}]"


def table(head, body):
    def line(row):
        check(len(head)==len(row), "Column mismatch")
        return "| " + " | ".join(str(x) for x in row) + " |"
    return "\n".join([line(head),line(["---"]*len(head)),*map(line,body)])


def export_csv(name, rows):
    buf = StringIO(newline="")
    writer = csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write(ROOT/name,buf.getvalue().encode())


def main():
    aud = read("independent_audit.json")
    check(aud["status"] == "passed" and all(sha(ROOT/k)==v for k,v in aud["input_sha256"].items()),
          "Stale primary audit")
    m = read("metrics.json")
    s = read("sensitivity.json")
    near = read("near_overlap.json")
    ci = read("prefix_intervals.json")
    a = read("annotation_layers.json")
    data = read("dataset_manifest.json")
    check(sha(ROOT/"evaluation.jsonl")==data["evaluation_sha256"]==near["dataset_sha256"]==ci["source_sha256"]
          and sha(ROOT/"selection_audit.jsonl")==a["ledger_sha256"]==s["selection_ledger_sha256"]
          and s["inputs"]==m["input_sha256"], "Different source data")
    rows = m["conditions"]
    pairs = read("comparisons.json")
    kg = read("kaggle/manifest.json")
    check(kg["loaded_adapter_sha256"]==read("staging/plan.json")["weights"]
          and not read("biomedbert_inventory.json")["saved_trained_weights"], "Checkpoint status changed")
    check((m["n"],m["positives"],m["negatives"])==(634,444,190)
          and near["unique_matched"]==8 and near["pairs_outside_shared_prefix"]==0
          and ci["n_prefixes"]==235 and aud["n_predictions"]==5072, "Review narrative")
    out = []
    say = out.append
    say("# EXTERNAL PHEE VALIDATION BRIEF")
    say("**Main finding.** " + (
        "The random-removal control had the highest observed F1. Against the noisy baseline, "
        "Cleanlab produced five fewer false positives and 30 more false negatives. Its F1 fell, while "
        "both ranking intervals for that comparison included zero. Under predominantly false-negative noise, "
        "Cleanlab improved F1 but still identified only 101 of 444 adverse-event sentences. "
        "These findings support a trade-off between sensitivity and specificity. "
        "A consistent advantage from filtering was absent. "
        "[Counts and scores](metrics.json) · [Paired estimates](comparisons.json)"))
    check(max(rows,key=lambda k:rows[k]["greedy"]["f1"])=="random_control" and
          rows["noisy"]["greedy"]["fp"]-rows["cleanlab_verified"]["greedy"]["fp"]==5 and
          rows["cleanlab_verified"]["greedy"]["fn"]-rows["noisy"]["greedy"]["fn"]==30 and
          rows["asymmetric_fn_cleanlab"]["greedy"]["tp"]==101,"Result text changed")
    say("## Data and exclusions")
    say("The [original PHEE release]("+data["repository"]+"/tree/"+data["commit"]+"/data) "
        "contains processed JSON and raw BRAT files. The repository carries an "
        "[MIT license](official/LICENSE). The [README](official/README.md) links a separate V2 release. "
        "This analysis used the files in the requested repository. "
        "We pooled the three splits only for zero-shot inference, with no fitting or threshold selection on PHEE. "
        "[Source tree](source_tree.json) · [Dataset manifest](dataset_manifest.json) · [Selection by row](selection_audit.jsonl)")
    splitrows=[]
    for key,g in list(data["by_split"].items())+[("Total",data["source"])]:
        counts=g["exclusive_disposition"]
        splitrows.append([key,g["sentences"],g["adverse_only"],g["therapeutic_only"],g["mixed"],
                          g["overlap"]["all"]["exact"],g["overlap"]["all"]["normalized"],
                          counts["mixed_only"],counts["retained"]])
    say(table(["Split","Source","Adverse only","Therapeutic only","Mixed","ADE exact","ADE normalized incl. exact",
               "Further mixed excluded","Kept"],splitrows))
    say("Across the source splits there were 4,485 Adverse_event and 534 Potential_therapeutic_event annotations. "
        "The official multi-event flag covered 813 rows including treatment structures. BRAT included 660 Combination "
        "structures. Only 183 sentences carried multiple events of the two target types. Of 110 mixed sentences, "
        "97 already matched ADE. All three excess normalized duplicates were already excluded. "
        "[Schema, event and duplicate counts](dataset_manifest.json)")
    say("We compared the complete 17,761 training and 3,135 held-out ADE texts. Exact matches numbered 3,542 "
        "and 637 respectively. Collapsing whitespace and case-folding gave 3,542 and 638. "
        "Among the 634 remaining unique sentences there were zero normalized matches. The positive class "
        "comprised 444 adverse-only sentences and all 190 negatives described potential therapeutic events. "
        "The label follows event type even for a negated or speculative mention. It does not establish drug causality. "
        "[Manifest](dataset_manifest.json) · [Frozen set](evaluation.jsonl)")
    say("## Inference and integrity")
    say(f"All eight existing LoRA adapters used {kg['model']} at revision {kg['revision']} on {kg['gpu']}, "
        "FP16, batch size 16, the original ADE chat prompt with thinking disabled, greedy generation, "
        "temperature 0.0 and at most eight new tokens. Only sentence IDs and text went into the PHEE input. "
        "Gold labels and subgroup flags were joined locally. The job checked distinct loaded FP16 fingerprints "
        "against the prior runs, unloaded each model and cleared the CUDA cache. "
        "[Checkpoint hashes and settings](staging/plan.json) · [Remote manifest](kaggle/raw/manifest.json) · "
        "[Execution log](kaggle/raw/thrive-phee-0b2ec991af14.log) · [Download hashes](kaggle/download_receipt.json)")
    say("**BiomedBERT unavailable.** The original clean, noisy, random_control and verified jobs left predictions "
        "and a manifest, with no reusable fine-tuned weights found in the local or Kaggle outputs. These models "
        "were omitted. No model was retrained and no Adaption calls were made. [Inventory](biomedbert_inventory.json)")
    say("## All eight Qwen adapters")
    say("Greedy Yes/No answers determine classification. Invalid answers count as incorrect. Trap FPR is the "
        "false-positive fraction among all 190 therapeutic-only negatives, equal to one minus specificity here. "
        "AUPRC is average precision. AUROC, AUPRC, Brier score and ten-bin equal-width ECE use the first-token "
        "Yes probability normalized over Yes and No. Scores are fractions. "
        "[Full scores](metrics.json) · [CSV](overall.csv) · [Raw responses, logits and label mass](kaggle/raw/)")
    overall=[]
    csvrows=[]
    for name,row in rows.items():
        g=row["greedy"]
        metrics=["f1","precision","recall","specificity","accuracy","balanced_accuracy"]
        ranking=["auroc","auprc","brier","ece"]
        overall.append([name,*[dec(g[k]) for k in metrics],*[dec(row[k]) for k in ranking],
                        g["invalid_count"],f"{g['fp']}/190 ({dec(g['fpr'])})"])
        csvrows.append(dict(condition=name,**{k:v for k,v in g.items() if k!="invalid_by_true_label"},
                            **{k:row[k] for k in ranking}))
    export_csv("overall.csv",csvrows)
    say(table(["Condition","F1","Precision","Recall","Specificity","Accuracy","Balanced accuracy",
               "AUROC","AUPRC","Brier","ECE","Invalid","Trap FPR"],overall))
    say("Zero trap false positives can coincide with almost no positive predictions. The prior-matched "
        "and asymmetric noisy adapters identified just 7 and 6 positives respectively. "
        "High ranking scores alone did not translate to high recall. [Confusion counts](metrics.json)")
    say("## Paired comparisons")
    say("First minus second. Each cell gives the observed difference and its 95% percentile interval from 10,000 "
        "paired sentence resamples with seed 42. The discordant counts show first-only and second-only correct. "
        "Exact two-sided McNemar p-values test paired correctness. They do not test F1 or AUROC. "
        "No multiplicity adjustment. [Full precision](comparisons.json) · [CSV](paired.csv)")
    pairs_table=[]
    paircsv=[]
    stats=["f1","auroc","auprc"]
    for key,c in pairs["comparisons"].items():
        first,second=key.split("_vs_")
        mc=c["mcnemar"]
        pairs_table.append([first,second,*[interval(c[k]) for k in stats],
                            f"{mc['first_only_correct']} / {mc['second_only_correct']}",format(mc["p_value"],".8g")])
        paircsv.append(dict(first=first,second=second,**{k+"_"+sub:x for k in stats for sub,x in c[k].items()},**mc))
    export_csv("paired.csv",paircsv)
    say(table(["First","Second","ΔF1 [95% CI]","ΔAUROC [95% CI]","ΔAUPRC [95% CI]","Discordant","McNemar p"],pairs_table))

    say("## Negation and speculation")
    say("The JSON flags match annotated cue spans in all 4,827 sentences. There were 76 negated and 633 "
        "speculative event flags, spanning 76 and 630 sentences respectively, with 11 sentences in both. "
        "In the retained set 27 have negation cues and 128 have speculation cues, including six with both. "
        "Explicit BRAT event attributes differ on 17 negation and 69 speculation flags in the retained set. "
        "The first two columns below use the primary JSON definition. The last two use BRAT event attributes "
        "as a sensitivity check. Small negative counts limit subgroup FPR interpretation. "
        "[Flag evidence](annotation_layers.json) · [Source counts](dataset_manifest.json) · "
        "[Primary](metrics.json) · [Sensitivity](sensitivity.json) · [CSV](subgroups.csv)")
    subrows=[]
    subgroupcsv=[]
    for k,row in rows.items():
        groups={flag:row["subgroups"][flag] for flag in ["negated","speculative"]}
        for flag in ("brat_negated","brat_speculative"):
            groups[flag]=s["subsets"][flag]["conditions"][k]["greedy"]
        cells=[]
        for label,g in groups.items():
            cells.append(f"{g['tp']}/{g['tp']+g['fn']} · {g['fp']}/{g['tn']+g['fp']}")
            subgroupcsv.append(dict(condition=k,flag=label,**{k:v for k,v in g.items() if k!="invalid_by_true_label"}))
        subrows.append([k]+cells)
    export_csv("subgroups.csv",subgroupcsv)
    say("Each cell shows **true positives / positives · false positives / negatives**.")
    say(table(["Condition","JSON negation","JSON speculation","BRAT negation","BRAT speculation"],subrows))
    say("## Residual similarity and uncertainty")
    say("Eighteen retained sentences share a numeric PHEE ID prefix with at least one row excluded for "
        "ADE overlap. An exploratory word-set Jaccard screen at 0.80 identified eight near-matches, "
        "all against ADE training sentences and all within those 18. Excluding all 18 leaves 430 positives "
        "and 186 negatives. The F1 ordering remains unchanged. This is an overlap-screened, related corpus. "
        "Independence by document or patient cannot be established. [Pairs](near_overlap.json) · "
        "[ID-prefix screen](dataset_manifest.json) · [Subset metrics](sensitivity.json)")
    subset = s["subsets"]["excluding_shared_prefix"]["conditions"]
    check(sorted(rows,key=lambda k:rows[k]["greedy"]["f1"])==sorted(subset,key=lambda k:subset[k]["greedy"]["f1"]),
          "F1 rank statement changed")
    say(table(["Condition on 616 sentences","F1","AUROC","AUPRC"],
              [[k,dec(r["greedy"]["f1"]),dec(r["auroc"]),dec(r["auprc"])] for k,r in subset.items()]))
    say("Sentence-level intervals and tests may understate uncertainty because 154 of 235 prefixes occur "
        "more than once. As an exploratory check, the following 95% intervals resample whole prefixes "
        "10,000 times with seed 42. Prefixes are proxies. Uncertainty is conditional on the fixed trained "
        "adapters. This exercise does not measure training variability or validate clinical deployment. "
        "[Prefix counts](annotation_layers.json) · [Paired intervals and reconstruction](prefix_intervals.json)")
    say(table(["First minus second","ΔF1 interval","ΔAUROC interval","ΔAUPRC interval"],
              [[k.replace("_vs_"," − "),*[f"[{v[j][0]:+.5f}, {v[j][1]:+.5f}]" for j in stats]]
               for k,v in ci["intervals"].items()]))
    say("## Independent verification")
    say(f"**Passed.** Reconstructed {aud['n_predictions']:,} raw answers, gold joins, binary probabilities, "
        f"label mass, classification, subgroup, ranking and calibration metrics plus all {len(pairs['comparisons'])} "
        f"paired comparisons. Across {aud['checked_numeric_values']:,} numeric checks, maximum absolute discrepancy "
        f"was {aud['max_absolute_error']:.4g}. A separate implementation recomputed intervals from sampled "
        "row indices and exact McNemar probabilities from binomial sums. "
        "[Audit](independent_audit.json) · [Joined outputs](kaggle/manifest.json) · "
        "[Tests and timestamped record](PROGRESS.md) · [Protected file inventory](protected.json)")
    name = ROOT/"EXTERNAL_PHEE_VALIDATION_BRIEF.md"
    write(name,("\n\n".join(out)+"\n").encode("utf8"))
    print(name,name.stat().st_size,sha(name))


if __name__=="__main__":
    main()
