"""Validate the THRIVE draft offline. Run with -B. No training or inference imports."""
from pathlib import Path
import csv
import hashlib
import json
import re
import sys
import difflib

ROOT=Path(__file__).resolve().parents[1]
V=ROOT/"data/upgrade_v2"
PACK=ROOT/"data/submission_pack"
HEADINGS=("Background","Objectives","Methods","Results","Conclusion")
FIELDS=("Track","Title","Author","Affiliation",*HEADINGS,"Keywords")
APPROVED_TITLE="Zero-oracle label verification and probability calibration for adverse drug event detection under controlled noise and prevalence shift"
BYLINE="Aditya Kumar Mishra"
ADDRESS="Department of Electronics Engineering, Chhatrapati Shahu Ji Maharaj Government Polytechnic, Balrampur, Uttar Pradesh, India"
# MS Word approximation: keep internally hyphenated or apostrophized words and decimal/
# grouped numbers intact, split spaced punctuation, slashes and mathematical symbols.
WORD=re.compile(r"[^\W_]+(?:[,.](?=\d)\d+|[-‐‑'’][^\W_]+)*",re.UNICODE)
STRICT=re.compile(r"[^\W_]+(?:[,.](?=\d)\d+)*",re.UNICODE)
PROHIBITED={
    "formal ethics exemption":r"\b(?:iec|irb|ethics?|ethical|exempt(?:ion|ed)?|waiver|approval)\b",
    "statistical equivalence":r"\b(?:equivalen\w*|non[- ]?inferior\w*|statistically identical|no significant difference|as good as)\b",
    "universal superiority":r"\b(?:universal\w*|always|invariably|everywhere|superior to all|all settings|all datasets|consistently superior)\b",
    "deployment readiness":r"\b(?:ready for|deployment[- ]ready|clinically (?:safe|ready|validated)|clinical (?:deployment|use)|safe to deploy|deployable|ready to deploy)\b",
    "natural-error generalization":r"\b(?:generaliz\w*|generalis\w*|real[- ]world|naturally occurring|natural (?:clinical |label )?(?:errors|noise)|routine clinical)\b"
}


def require(check,msg):
    if not check:
        raise ValueError(msg)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def parse(text):
    parts=[p.partition(":") for p in re.split(r"\n\s*\n",text.strip())]
    require(tuple(k for k,sep,value in parts)==FIELDS and all(sep and value.strip() for k,sep,value in parts),
            "Expected ordered metadata, five labeled sections and keywords")
    return {k:" ".join(v.split()) for k,_,v in parts}


def lengths(fields):
    with_heads=" ".join(k+": "+fields[k] for k in HEADINGS)
    without=" ".join(fields[k] for k in HEADINGS)
    return {k:dict(excluding_headings=fn(without),including_headings=fn(with_heads))
            for k,fn in [("whitespace",lambda s:len(s.split())),
                         ("word_style",lambda s:len(WORD.findall(s))),
                         ("hyphens_split_stress_test",lambda s:len(STRICT.findall(s)))]}


def lint(fields):
    title=fields["Title"]
    words=WORD.findall(title)
    require(0<len(words)<=25 and len(title.split())<=25,"Title exceeds 25 words")
    require(title[:1].isupper() and title[1:]==title[1:].lower(),"Title must use sentence case")
    require(not re.search(r"\d|[A-Z]{2,}|(?:\b[A-Za-z]\.){2,}",title),"Unapproved abbreviation")
    # Limit title vocabulary to the reviewed fully spelled-out study title.
    require(title==APPROVED_TITLE,"Unreviewed title or abbreviation")
    require(fields["Author"]==BYLINE and fields["Affiliation"]==ADDRESS,"Incorrect author or affiliation")
    require(fields["Track"]=="Artificial Intelligence in Healthcare","Wrong track")
    for issue,pattern in PROHIBITED.items():
        require(not re.search(pattern," ".join(fields.values()),re.I),"Prohibited claim or language needing review: "+issue)


def scientific(value):
    mantissa,exponent=f"{value:.2e}".split("e")
    return mantissa+"×10"+str(int(exponent)).translate(str.maketrans("-0123456789","⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))


def evidence():
    # Bind each claim to its model, denominator and metric. Require the audited
    # source digest and check the independently exported CSV where available.
    b=V/"kaggle_phase_b"
    e=V/"external_phee_github"
    c=V/"recalibration_audit"
    filters=V/"phase_b_datasets"
    sources={}
    def verified(path,digest=None):
        key=path.relative_to(ROOT).as_posix()
        sources[key]=sha(path)
        if digest is not None:
            require(sources[key]==digest,"Audit digest mismatch "+key)
        return read(path)
    def audited(folder,files):
        a=verified(folder/"independent_audit.json")
        require(a["status"]=="passed",str(folder)+" audit failed")
        return [verified(folder/f,a["input_sha256"][f]) for f in files]
    ade,contrast,manifest=audited(b,["metrics.json","comparisons.json","manifest.json"])
    external,design,epairs=audited(e,["metrics.json","dataset_manifest.json","comparisons.json"])
    audit=verified(c/"independent_audit.json")
    require(audit["status"]=="passed","Recalibration audit")
    def audit_digest(file):
        return audit["sha256"][file.relative_to(ROOT).as_posix()]
    post=verified(c/"results.json",audit_digest(c/"results.json"))
    train=audit["sources"]
    filter_check=verified(filters/"independent_audit.json")
    require(filter_check["status"].startswith("passed"),"Filter audit failed")
    candidate=verified(filters/"filter_audit.json",filter_check["filter_audit_sha256"])["candidates"]
    flagger=verified(V/"oof_noise/manifest.json")
    folds=flagger["cv"]["n_splits"]
    require(folds==len(flagger["runs"])==5 and "BiomedBERT" in flagger["model"],"Unexpected OOF design")
    require(manifest["model"]=="Qwen/Qwen3.5-2B","Model")
    def csv_rows(file):
        sources[file.relative_to(ROOT).as_posix()]=sha(file)
        with file.open(encoding="utf-8-sig",newline="") as stream:
            return list(csv.DictReader(stream))
    paired={(r["first"],r["second"]):r for r in csv_rows(b/"paired_contrasts.csv")}
    ade_csv={r["condition"]:r for r in csv_rows(b/"ade_metrics.csv")}
    ph_csv={r["condition"]:r for r in csv_rows(e/"overall.csv")}
    recal_csv={(r["dataset"],r["model"],r["method"]):r for r in csv_rows(c/"all_methods.csv")}
    require(sha(c/"all_methods.csv")==audit_digest(c/"all_methods.csv"),"Recalibration CSV")
    A=ade["conditions"]
    E=external["conditions"]
    require(len(A)==8 and set(A)==set(E)==set(train)==set(ade_csv)==set(ph_csv),"Condition coverage")
    for k in A:
        for ds,raw,flat in [("ADE",A,ade_csv),("PHEE",E,ph_csv)]:
            for metric in ("f1","recall","specificity","fpr","fn","fp","auroc","auprc","ece"):
                item=raw[k]["greedy"] if metric in raw[k]["greedy"] else raw[k]
                csv_value=(int(flat[k]["fp"])/(int(flat[k]["fp"])+int(flat[k]["tn"]))
                           if metric=="fpr" and ds=="ADE" else float(flat[k][metric]))
                # Require the primary JSON and its CSV export to agree exactly. The
                # independent recalculation sums calibration residuals in a different order.
                replay=post[ds][k]["methods"]["greedy"][metric]
                require(item[metric]==csv_value and abs(item[metric]-replay)<=1e-12,
                        f"Inconsistent {ds} {k} {metric}")
    def contrast_for(first,second):
        r=contrast["comparisons"][first+"_vs_"+second]
        src=paired[first,second]
        for metric in ("f1","auprc"):
            for k,v in r[metric].items():
                require(float(src[metric+"_"+k])==v,metric+" "+k)
        require(float(src["p_value"])==r["mcnemar"]["p_value"],"Paired p-value")
        return r
    main=contrast_for("cleanlab_verified","noisy")
    asym=contrast_for("asymmetric_fn_cleanlab","asymmetric_fn_noisy")
    require("2.5%" in contrast["method"] and "97.5%" in contrast["method"] and
            contrast["n_bootstrap"]==epairs["n_bootstrap"]==10000,"Bootstrap design")
    original=train["clean"]
    n=original["n"]
    positives=original["positives"]
    kept=train["cleanlab_verified"]["n"]
    sym=candidate["cleanlab_verified"]
    fn=candidate["asymmetric_fn_noisy"]
    require(n==design["ade_files"]["train"]["sentences"]==train["noisy"]["n"]
            and ade["n"]==design["ade_files"]["test"]["sentences"]
            and n+ade["n"]==design["ade_distinct_texts"] and sym["rows_retained"]==kept,
            "ADE counts")
    flips=sym["injected_flips"]
    fn_rate=fn["retained_positive_to_negative"]/positives
    fp_rate=fn["retained_negative_to_positive"]/(n-positives)
    ext=design["source"]
    overlap=ext["overlap"]["all"]["normalized"]
    mixed=ext["exclusive_disposition"]["mixed_only"]
    require(ext["sentences"]-overlap-mixed==external["n"]==design["final"]["sentences"]
            and external["positives"]==design["final"]["adverse_only"],"PHEE exclusion accounting")
    cl=A["cleanlab_verified"]
    for metric in ("auroc","auprc","ece"):
        best=min if metric=="ece" else max
        require(cl[metric]==best(x[metric] for x in A.values()),"Wrong rank on "+metric)
    noisy=A["noisy"]["greedy"]
    random=A["random_control"]["greedy"]
    collapsed=A["prior_matched_noisy"]
    under=A["asymmetric_fn_noisy"]
    ac=A["asymmetric_fn_cleanlab"]["greedy"]
    for k in ("recall","f1"):
        require(collapsed["greedy"][k]==under["greedy"][k],"Collapsed conditions differ")
    ep=E["cleanlab_verified"]["greedy"]
    en=E["noisy"]["greedy"]
    em=post["PHEE"]["cleanlab_verified"]["methods"]["em"]
    em_noisy=post["PHEE"]["noisy"]["methods"]["em"]
    for name,metrics in [("cleanlab_verified",em),("noisy",em_noisy)]:
        for k in ("fp","fn","specificity","f1"):
            require(metrics[k]==float(recal_csv["PHEE",name,"em"][k]),"EM claim mismatch")
    require(ep["f1"]<en["f1"] and ep["fpr"]<en["fpr"] and em["fn"]<ep["fn"] and em["fp"]>ep["fp"]
            and em["f1"]>ep["f1"] and cl["ece"]<A["noisy"]["ece"],"Direction changed")
    delta=main["f1"]

    # Freeze the context as well as each displayed value. This catches swapped
    # denominators, reversed comparisons and new unverified claims.
    expected_methods=(
        f"Public, deidentified ADE Corpus V2 (no human subjects or hospital records) provided {n+ade['n']:,} unique MEDLINE sentences "
        f"({n:,} training, {ade['n']:,} test, {ade['positives']/ade['n']:.1%} test positives). "
        f"We flipped labels symmetrically ({flips/n:.0%}, {flips:,}) or asymmetrically "
        f"({fn_rate:.0%} of positives, {fp_rate:.0%} of negatives). "
        "Cleanlab filtered rows using five-fold cross-fitted BiomedBERT predictions. "
        f"We trained eight matched {manifest['model'].split('/')[-1]} low-rank adapters once "
        f"(clean, noisy, random removal, prior-matched noisy, oracle verification, Cleanlab [{kept:,} "
        f"rows], and asymmetric conditions). Analyses used {contrast['n_bootstrap']:,} paired bootstrap "
        f"resamples and exact McNemar tests of correctness. Exploratory external evaluation retained "
        f"{external['n']} PHEE sentences ({external['positives']/external['n']:.1%} positive) after excluding "
        f"{overlap:,}/{ext['sentences']:,} ADE overlaps and {mixed} mixed sentences. "
        "Post hoc expectation-maximization (EM) recalibrated unlabeled scores.")
    expected_results=(
        f"On ADE, Cleanlab had the highest AUROC ({cl['auroc']:.4f}) and AUPRC ({cl['auprc']:.4f}) "
        f"and lowest ECE ({cl['ece']:.4f}) among adapters. Versus noisy training, greedy F1 rose from "
        f"{noisy['f1']:.2%} to {cl['greedy']['f1']:.2%} (ΔF1 {100*delta['delta']:+.2f} percentage points, "
        f"95% CI {100*delta['ci_95_lower']:+.2f} to {100*delta['ci_95_upper']:+.2f}, "
        f"p={scientific(main['mcnemar']['p_value'])}, ΔAUPRC {100*main['auprc']['delta']:+.2f} points). "
        f"Random removal yielded {random['f1']:.2%} F1. Prior-matched and asymmetric noisy models had "
        f"{collapsed['greedy']['recall']:.2%} recall and {collapsed['greedy']['f1']:.2%} F1 despite AUROCs of "
        f"{collapsed['auroc']:.2f} and {under['auroc']:.2f}. Asymmetric Cleanlab reached {ac['f1']:.2%} F1 "
        f"(p={scientific(asym['mcnemar']['p_value'])}) but missed {ac['fn']}/{ade['positives']} ADEs. "
        f"On PHEE, Cleanlab trailed noisy training in F1 ({ep['f1']:.2%} versus {en['f1']:.2%}) "
        f"but reduced therapeutic false positives ({ep['fpr']:.2%} versus {en['fpr']:.2%}). "
        f"EM raised Cleanlab F1 to {em['f1']:.2%}, reducing false negatives from {ep['fn']} to {em['fn']} "
        f"while increasing false positives from {ep['fp']} to {em['fp']}. After EM, noisy model specificity fell to "
        f"{em_noisy['specificity']:.0%}.")
    return {"Methods":expected_methods,"Results":expected_results},sources


def check(text):
    fields=parse(text)
    counts=lengths(fields)
    for k,v in counts.items():
        require(max(v.values())<=300,f"FAIL. Exceeds 300 under {k}: {counts}")
        require(max(v.values())<=295,f"REVIEW. Tighten above 295 under {k}: {counts}")
    lint(fields)
    claims,sources=evidence()
    for k,expected in claims.items():
        if expected!=fields[k]:
            difference=" ".join(x for x in difflib.ndiff(expected.split(),fields[k].split()) if x.startswith(("+ ","- ")))
            raise ValueError(f"{k} differs from auditable numeric context: {difference}")
    for k in ("Background","Objectives","Conclusion","Keywords"):
        require(not re.search(r"\d|[%⁰¹²³⁴⁵⁶⁷⁸⁹]",fields[k]),"Unexpected quantitative claim in "+k)
    require("synthetic" in fields["Conclusion"] and "independent validation" in fields["Conclusion"],
            "Missing limits on inference")
    return dict(status="PASS",title_words=len(fields["Title"].split()),body_counts=counts,
                count_note="Word-style is a local punctuation-aware approximation, not a native Word count.",
                title_review="Sentence case. Matches the approved title without non-standard abbreviations.",
                numeric_context_checked=claims,source_sha256=sources,
                prohibited_claim_categories=list(PROHIBITED),abstract_sha256=hashlib.sha256(text.encode()).hexdigest())


def main():
    text=(ROOT/"ABSTRACT_DRAFT.md").read_text(encoding="utf-8-sig")
    receipt=check(text)
    prev=(PACK/"qa/author_supplied_body.txt").read_text(encoding="utf8")
    receipt["before_tightening"]=lengths({s.partition(":")[0]:s.partition(":")[2].strip()
                                        for s in prev.strip().split("\n\n")})
    print("REVIEW. Author-supplied body exceeded 295, tightened before release.",receipt["before_tightening"])
    print("PASS. Title",receipt["title_words"],"words. Numeric claims, source digests, title and claim lint passed.")
    print(receipt["body_counts"])
    if "--receipt" in sys.argv:
        (PACK/"abstract_checks.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    try:
        main()
    except (OSError,KeyError,ValueError,TypeError) as exc:
        sys.exit("FAIL. "+str(exc))
