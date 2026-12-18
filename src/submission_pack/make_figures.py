"""Build publication figures from frozen local files. Run with Python -B; no inference."""
from pathlib import Path
import hashlib
import inspect
import csv
import json
import math
import os
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "upgrade_v2"
OUT = ROOT / "data" / "submission_pack" / "figures"
QA = OUT.parent / "qa" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
QA.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(QA / "matplotlib")
os.environ["MPLBACKEND"] = "Agg"

import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
from matplotlib.text import Text
import numpy as np
from PIL import Image
from sklearn.metrics import precision_recall_curve

INK, SOFT, GRID = "#142936", "#415765", "#DEE6EB"
BLUE, GREEN, VERMILION, AMBER, PINK = "#0072B2", "#009E73", "#D55E00", "#E69F00", "#CC79A7"
mpl.rcParams.update({
    "figure.facecolor":"white", "font.family":"DejaVu Sans", "font.size":11,
    "text.color":INK, "axes.labelcolor":INK, "axes.labelsize":11,
    "xtick.color":SOFT, "ytick.color":SOFT, "xtick.labelsize":11, "ytick.labelsize":11,
    "axes.edgecolor":"#899AA3", "axes.linewidth":0.8, "lines.solid_capstyle":"round",
    "axes.spines.top":False, "axes.spines.right":False, "svg.fonttype":"path",
    "svg.hashsalt":"thrive2027", "path.simplify":False, "axes.unicode_minus":True,
})
LABELS = {
    "clean":"Clean", "noisy":"Noisy", "random_control":"Random control",
    "verified":"Oracle verified", "prior_matched_noisy":"Prior-matched noisy",
    "cleanlab_verified":"Cleanlab verified", "asymmetric_fn_noisy":"Asymmetric FN noisy",
    "asymmetric_fn_cleanlab":"Asymmetric FN Cleanlab",
}
NAMES = list(LABELS)
PR = ["clean","noisy","random_control","verified","cleanlab_verified","asymmetric_fn_cleanlab"]
B = DATA / "kaggle_phase_b"
A = DATA / "logits_four"
BER = DATA / "biomedbert_four"
P = DATA / "external_phee_github"
R = DATA / "recalibration_audit"
sources, details = {}, {}


def check(state, message):
    if not state:
        raise ValueError(message)


def data(path, expected=None):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    check(expected is None or digest==expected, f"Unexpected SHA-256 of {path}")
    sources[path.relative_to(ROOT).as_posix()] = digest
    return raw


def audited(folder, filename):
    audit = json.loads(data(folder / "independent_audit.json"))
    check(audit["status"]=="passed", f"No passing audit in {folder}")
    path = folder / filename
    digest = (audit["sha256"][path.relative_to(ROOT).as_posix()] if folder==R else
              audit["input_sha256"][filename])
    return data(path,digest)


def get_inputs():
    q = json.loads(audited(B,"metrics.json"))
    bert = json.loads(audited(BER,"metrics.json"))
    phe = json.loads(audited(P,"metrics.json"))
    dataset = json.loads(audited(P,"dataset_manifest.json"))
    table = csv.DictReader(audited(R,"all_methods.csv").decode().splitlines())
    values = {(row["dataset"],row["model"],row["method"]):row for row in table}
    em = list(csv.DictReader(audited(R,"em_estimates.csv").decode().splitlines()))
    check(len(values)==176 and len(em)==16,"Method tables changed")
    failed = {row["model"] for row in em if row["dataset"]=="PHEE" and row["converged"]=="False"}
    check(failed=={"asymmetric_fn_noisy"},"Check footnote for nonconvergence")
    check((q["n"],q["positives"])==(bert["n"],bert["positives"])==(3135,641),"Check ADE sample")
    check((phe["n"],phe["positives"],phe["negatives"])==(634,444,190),"Check external sample")
    for group,metric in (("ADE",q),("PHEE",phe)):
        check(set(metric["conditions"])==set(LABELS),"Unexpected adapters")
        for name, rec in metric["conditions"].items():
            for k in ("f1","recall","specificity","fpr"):
                check(math.isclose(rec["greedy"][k],float(values[group,name,"greedy"][k]),abs_tol=1e-12),
                      f"Results conflict for {group} {name} {k}")
    return q,bert["conditions"]["verified"]["greedy"],phe["conditions"],dataset,values


def canvas(w,h,title,sub):
    fig = plt.figure(figsize=(w,h),dpi=120)
    fig.w,fig.h = w,h
    txt(fig,.30,.30,title,17,True)
    txt(fig,.30,.66,sub,11,False,SOFT)
    rule(fig,.30,.92,w-.30,.92)
    return fig


def txt(fig,x,y,s,size=11,bold=False,color=INK,align="left"):
    return fig.text(x/fig.w,1-y/fig.h,s,ha=align,va="center",fontsize=size,color=color,
                    fontweight="bold" if bold else "normal")


def rule(fig,x1,y1,x2,y2,color=GRID,lw=1,z=-2):
    fig.add_artist(Line2D([x1/fig.w,x2/fig.w],[1-y1/fig.h,1-y2/fig.h],
                   transform=fig.transFigure,lw=lw,color=color,zorder=z))


def block(fig,x,y,w,h,color):
    fig.add_artist(Rectangle((x/fig.w,1-(y+h)/fig.h),w/fig.w,h/fig.h,
                            transform=fig.transFigure,fc=color,ec="none",zorder=-4))


def heading(fig,x,y,letter,title):
    txt(fig,x,y,letter,13,True,BLUE)
    txt(fig,x+.32,y,title,13,True)


def axes(fig,x,y,w,h):
    ax=fig.add_axes([x/fig.w,1-(y+h)/fig.h,w/fig.w,h/fig.h])
    ax.set_facecolor("none")
    ax.tick_params(length=0,pad=7)
    ax.set_axisbelow(True)
    return ax


def key(fig,x,y,color,style,marker,label):
    for a,b in [(x,x+.36)]:
        fig.add_artist(Line2D([a/fig.w,b/fig.w],[1-y/fig.h]*2,transform=fig.transFigure,
                             linestyle=style,color=color,lw=1.8))
    if marker:
        fig.add_artist(Line2D([(x+.18)/fig.w],[1-y/fig.h],transform=fig.transFigure,
                             linestyle="none",color=color,marker=marker,ms=8 if marker!="*" else 12,
                             markeredgewidth=.7,markeredgecolor="white"))
    txt(fig,x+.46,y,label)


def rows_axis(fig,x,y,w,pitch,xmax,ticks):
    ax=axes(fig,x,y,w,pitch*len(NAMES))
    ax.set_xlim(0,xmax)
    ax.set_ylim(len(NAMES)-.5,-.5)
    ax.set_xticks(ticks)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x",color=GRID,lw=.8)
    return ax


def export(fig,slug,source_notes):
    # Check the canvas in display units, including manual legends, labels and tick labels.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes, collisions = [], []
    for item in fig.findobj(Text):
        if not item.get_visible() or not item.get_text().strip():
            continue
        bbox = item.get_window_extent(renderer)
        if bbox.width<=0 or bbox.height<=0:
            continue
        check(fig.bbox.contains(bbox.x0,bbox.y0) and fig.bbox.contains(bbox.x1,bbox.y1),
              f"{slug} clipped {item.get_text()}")
        for previous,other in boxes:
            if bbox.overlaps(other):
                collisions.append((previous,item.get_text(),str(other),str(bbox)))
        boxes.append((item.get_text(),bbox))
    check(not collisions,f"{slug} text overlap: {collisions}")
    png,svg = OUT/(slug+".png"),OUT/(slug+".svg")
    fig.savefig(png,dpi=300,metadata={"Description":source_notes})
    fig.savefig(svg,metadata={"Description":source_notes,"Date":None})
    plt.close(fig)
    ns = "{http://www.w3.org/2000/svg}"
    tree=ElementTree.parse(svg)
    check(not list(tree.iter(ns+"image")) and len(list(tree.iter(ns+"path")))>10,"Rasterized SVG")
    with Image.open(png) as image:
        check(image.size==(round(300*fig.w),round(300*fig.h)),f"Unexpected size {image.size}")
        check(all(abs(v-300)<.1 for v in image.info["dpi"]),"Wrong DPI")
        pixels=image.size
        image.thumbnail((1550,1100),Image.Resampling.LANCZOS)
        image.save(QA/(slug+".png"))
    details[slug]=dict(source=source_notes,pixels=pixels,dpi=300,text_boxes_checked=len(boxes),
                       hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [png,svg]})
    print(slug,pixels,len(boxes),"labels",flush=True)


def fig1(q,bert):
    fig = canvas(14.8,8.4,"Precision–recall and calibration on ADE Corpus V2",
                 "3,135 held-out sentences, including 641 positive sentences. Curves represent Qwen3.5-2B adapters.")
    heading(fig,.30,1.23,"A","Precision–recall curves")
    heading(fig,7.68,1.23,"B","Reliability by predicted probability")
    ax = axes(fig,1.04,1.60,5.96,4.30)
    rel = axes(fig,8.42,1.60,5.96,4.30)
    rule(fig,7.36,1.12,7.36,8.10)
    for panel,xlabel,ylabel in [(ax,"Recall","Precision"),(rel,"Mean predicted probability","Observed positive fraction")]:
        panel.set(xticks=np.arange(0,1.01,.2),yticks=np.arange(0,1.01,.2),xlim=(0,1),ylim=(0,1.015))
        panel.set_xlabel(xlabel,labelpad=6)
        panel.set_ylabel(ylabel,labelpad=6)
        panel.grid(color=GRID,lw=.8)
    # Discrete score ties are kept together. Draw descending recall with steps-post.
    style={"clean":(INK,(0,(5,2)), "s"),"noisy":(VERMILION,"-", "^"),
           "random_control":(AMBER,(0,(4,1.5)),None),"verified":(GREEN,(0,(4,1.5,1.2,1.5)),"D"),
           "cleanlab_verified":(BLUE,"-","o"),"asymmetric_fn_cleanlab":(PINK,(0,(2.5,1.4)),None)}
    identical_y=None
    for name in ("random_control","noisy","asymmetric_fn_cleanlab","clean","verified","cleanlab_verified"):
        raw=data((A if name in NAMES[:4] else B)/(name+".jsonl"),q["input_sha256"][name+".jsonl"])
        lines=list(map(json.loads,raw.splitlines()))
        check([row["id"] for row in lines]==list(range(q["n"])),"Row order mismatch")
        y=np.array([row["gold"] for row in lines])
        check(y.sum()==q["positives"] and (identical_y is None or np.array_equal(identical_y,y)),
              "Unpaired PR inputs")
        identical_y=y
        scores=np.array([row["p_yes"] for row in lines])
        inspect.signature(precision_recall_curve).bind(y,scores)
        precision,recall,_=precision_recall_curve(y,scores)
        check(abs(-np.sum(np.diff(recall)*precision[:-1])-q["conditions"][name]["auprc"])<1e-12,
              "PR integral differs from audited average precision")
        c,ls,_=style[name]
        ax.step(recall,precision,where="post",lw=1.40,color=c,ls=ls,alpha=.93)
    ax.scatter([bert["recall"]],[bert["precision"]],marker="*",s=240,color=INK,ec="white",lw=1.1,zorder=15)
    rel.plot([0,1],[0,1],color="#82929B",ls=(0,(3,3)),lw=1.3)
    calibrators=["clean","noisy","verified","cleanlab_verified"]
    for name in calibrators:
        c,ls,marker=style[name]
        bins=q["conditions"][name]["bins"]
        check(len(bins)==10 and sum(e["n"] for e in bins)==q["n"],"Missing reliability bin")
        x=[e["mean_p_yes"] if e["n"] else np.nan for e in bins]
        y=[e["positive_rate"] if e["n"] else np.nan for e in bins]
        rel.plot(x,y,color=c,ls=ls,lw=1.9,marker=marker,ms=6.4,mec="white",mew=.7,clip_on=False,zorder=3)
    txt(fig,.30,6.71,"Adapter and AUPRC",11,True)
    txt(fig,7.68,6.71,"Adapter and expected calibration error",11,True)
    for i,name in enumerate(PR):
        c,ls,_=style[name]
        key(fig,.30+3.18*(i//3),7.02+.325*(i%3),c,ls,None,
            f"{LABELS[name]}   {q['conditions'][name]['auprc']:.4f}")
    for i,name in enumerate(calibrators):
        key(fig,7.68+3.33*(i//2),7.02+.325*(i%2),*style[name],
            f"{LABELS[name]}   {q['conditions'][name]['ece']:.4f}")
    key(fig,7.68,7.67,"#82929B",(0,(3,3)),None,"Perfect calibration")
    key(fig,.30,8.05,INK,"none","*",
        f"BiomedBERT, oracle verified     Precision {bert['precision']:.4f}     Recall {bert['recall']:.4f}")
    txt(fig,7.68,8.05,"Ten equal-width bins. Empty bins are omitted.",11,color=SOFT)
    export(fig,"fig1_ade_pr_calibration",
           "PR from data/upgrade_v2/{logits_four,kaggle_phase_b}/*.jsonl. AUPRC and reliability from "
           "data/upgrade_v2/kaggle_phase_b/metrics.json. BiomedBERT marker from "
           "data/upgrade_v2/biomedbert_four/metrics.json, conditions.verified.greedy.")


def fig2(q,values):
    fig=canvas(14.8,6.8,"Two adapters showed low recall despite high AUROC",
               "ADE Corpus V2, 3,135 held-out sentences. Each cross-fitted F1 cutoff was selected on four folds and evaluated on the fifth.")
    top,pitch=1.61,.53
    metrics=[("Greedy F1",VERMILION,"o"),("Cross-fitted F1",BLUE,"D"),("AUROC",INK,"^")]
    columns=[11.02,12.76,14.08]
    txt(fig,.30,1.27,"Qwen adapter",11,True)
    for (label,c,marker),x,xlegend in zip(metrics,columns,[2.55,4.66,7.13],strict=True):
        key(fig,xlegend,1.27,c,"none",marker,label)
        txt(fig,x,1.27,label,11,True,align="center")
    ax=rows_axis(fig,2.60,top,7.43,pitch,1.0,np.arange(0,1.01,.2))
    ax.set_xlabel("Score",labelpad=5)
    for i,name in enumerate(NAMES):
        y=top+(i+.5)*pitch
        focus=name in ("prior_matched_noisy","asymmetric_fn_noisy")
        if focus:
            block(fig,.2,y-pitch/2,14.4,pitch,"#FFF1E4")
            block(fig,.2,y-pitch/2,.035,pitch,VERMILION)
        txt(fig,.30,y,LABELS[name])
        scores=[q["conditions"][name]["greedy"]["f1"],float(values["ADE",name,"cf_f1"]["f1"]),
                q["conditions"][name]["auroc"]]
        for j,(val,x,(_,c,marker)) in enumerate(zip(scores,columns,metrics,strict=True)):
            ax.scatter([val],[i+(.27*(j-1))],marker=marker,color=c,s=66,ec="white",lw=.75,zorder=5)
            txt(fig,x,y,f"{val:.2%}" if j!=2 else f"{val:.4f}",11,focus and j==0,INK,"center")
        if focus:
            check(q["conditions"][name]["greedy"]["tp"]==7,"Check shaded rows")
        rule(fig,.20,y-pitch/2,14.60,y-pitch/2,z=-3)
    rule(fig,.20,top+pitch*8,14.60,top+pitch*8,z=-3)
    txt(fig,.30,6.52,"Both shaded adapters detected just 7 of 641 positive sentences with greedy decoding (1.09% recall). FN denotes false negative.",11,color=SOFT)
    export(fig,"fig2_recall_collapse_vs_ranking",
           "Greedy F1 and AUROC from data/upgrade_v2/kaggle_phase_b/metrics.json. Cross-fitted F1 from "
           "data/upgrade_v2/recalibration_audit/all_methods.csv, ADE cf_f1. AUROC is reported on the 0 to 1 scale.")


def fig3(p,dataset,values):
    fig=canvas(16,7.4,"External validation on PHEE after overlap exclusion",
               "Post-hoc expectation–maximization (EM) used unlabeled target scores and each adapter’s training prevalence.")
    heading(fig,.30,1.22,"A","Sentence selection")
    heading(fig,4.58,1.22,"B","F1 and specificity before and after EM")
    rule(fig,4.29,1.12,4.29,6.73)
    src=dataset["source"]
    n=src["sentences"]
    match=src["overlap"]["all"]["normalized"]
    drop=src["exclusive_disposition"]["mixed_only"]
    retained=dataset["final"]["sentences"]
    pos=dataset["final"]["adverse_only"]
    neg=dataset["final"]["therapeutic_only"]
    check(n-match-drop==retained==634 and pos==444 and neg==190,"Recheck PHEE selection")
    # Bars keep a common scale of 4,827 records, including the narrow final bars.
    for i,(step,amount) in enumerate([("Original PHEE",n),("After ADE exclusions",n-match),("Final evaluation set",retained)]):
        y=1.93+1.52*i
        txt(fig,.30,y,step,11,True)
        txt(fig,4.00,y,f"{amount:,}",12,True,align="right")
        block(fig,.30,y+.20,3.70,.23,"#E8EEF1")
        block(fig,.30,y+.20,3.70*amount/n,.23,BLUE if i==2 else INK)
    txt(fig,.30,2.73,f"−{match:,} ADE matches ({match/n:.1%})",11,True)
    txt(fig,.30,3.01,"After case and whitespace normalization",11,color=SOFT)
    txt(fig,.30,4.25,f"−{drop:,} additional mixed sentences",11,True)
    txt(fig,.30,4.53,"Both target event types present",11,color=SOFT)
    txt(fig,.30,5.79,f"{pos} adverse only ({pos/retained:.1%})",11,True)
    txt(fig,.30,6.11,f"{neg} therapeutic only ({neg/retained:.1%})",11,color=SOFT)
    key(fig,4.58,1.70,INK,"none","o","Greedy")
    key(fig,6.14,1.70,BLUE,"none","D","After EM")
    txt(fig,12.59,1.70,"F1",11,True,align="center")
    txt(fig,14.72,1.70,"Specificity",11,True,align="center")
    for x1,x2 in ((11.66,13.52),(13.78,15.66)):
        rule(fig,x1,1.88,x2,1.88)
    xx=[12.07,13.11,14.20,15.24]
    for j,x in enumerate(xx):
        txt(fig,x,2.08,("Greedy","EM")[j%2],11,True,INK if j%2==0 else BLUE,"center")
    txt(fig,4.58,2.08,"Qwen adapter",11,True)
    top,pitch=2.31,.484
    ax=rows_axis(fig,6.91,top,4.49,pitch,1.0,np.arange(0,1.01,.2))
    ax.set_xlabel("F1 score",labelpad=6)
    count=0
    for i,name in enumerate(NAMES):
        y=top+(i+.5)*pitch
        focus=name=="cleanlab_verified"
        if focus:
            block(fig,4.48,y-pitch/2,11.26,pitch,"#E4F3FA")
            block(fig,4.48,y-pitch/2,.035,pitch,BLUE)
        txt(fig,4.58,y,LABELS[name]+(" †" if name=="asymmetric_fn_noisy" else ""))
        a=p[name]["greedy"]
        b=values["PHEE",name,"em"]
        vals=[a["f1"],float(b["f1"]),a["specificity"],float(b["specificity"])]
        # Separate nearly coincident markers vertically, keeping both x coordinates exact.
        offset=.17 if abs(vals[0]-vals[1])<.04 else 0
        levels=[i-offset,i+offset]
        ax.plot(vals[:2],levels,color="#91A6B2",lw=2,zorder=2)
        for j,(x,v) in enumerate(zip(xx,vals,strict=True)):
            zero=(j==3 and v==0)
            if zero:
                count+=1
            if j<2:
                ax.scatter([v],[levels[j]],s=75,marker=("o","D")[j],color=(INK,BLUE)[j],ec="white",lw=.9,zorder=3+j)
            txt(fig,x,y,f"{v:.2%}" if j<2 else f"{v:.1%}",11,focus or zero,"#AA4300" if zero else INK,"center")
        rule(fig,4.48,y-pitch/2,15.74,y-pitch/2,z=-3)
    check(count==4,"Review caption on specificity")
    rule(fig,4.48,top+pitch*8,15.74,top+pitch*8,z=-3)
    txt(fig,.30,7.09,"† EM reached its 200-iteration limit for asymmetric FN noisy. All four adapters with zero specificity classified every sentence as positive.",11,color=SOFT)
    export(fig,"fig3_phee_shift_and_recalibration",
           "Selection from data/upgrade_v2/external_phee_github/dataset_manifest.json. Greedy metrics from "
           "data/upgrade_v2/external_phee_github/metrics.json. EM results and convergence from "
           "data/upgrade_v2/recalibration_audit/all_methods.csv and em_estimates.csv.")


def fig4(q,p):
    fig=canvas(15.2,7.0,"False-positive burden in adverse-event screening",
               "Qwen3.5-2B adapters. ADE uses cross-fitted thresholds, while PHEE uses the original greedy decisions.")
    heading(fig,.30,1.23,"A","ADE at a 90% sensitivity target")
    heading(fig,9.08,1.23,"B","Therapeutic indications flagged as adverse")
    rule(fig,8.79,1.10,8.79,6.39)
    txt(fig,.30,1.68,"Qwen adapter",11,True)
    txt(fig,2.65,1.68,"False positives in 3,135 test sentences",11,True)
    txt(fig,8.07,1.68,"Recall",11,True,align="center")
    txt(fig,9.08,1.68,"PHEE false-positive rate",11,True)
    txt(fig,14.35,1.68,"FP / negatives",11,True,align="center")
    top,pitch=1.94,.48
    left=rows_axis(fig,2.65,top,4.84,pitch,1200,[0,250,500,750,1000])
    right=rows_axis(fig,9.08,top,4.43,pitch,.092,np.array([0,.02,.04,.06,.08]))
    left.set_xlabel("False positives",labelpad=5)
    right.xaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
    right.set_xlabel("False-positive rate",labelpad=5)
    for i,name in enumerate(NAMES):
        y=top+(i+.5)*pitch
        txt(fig,.30,y,LABELS[name])
        l=q["conditions"][name]["oof"]["0.90"]
        check(l["n"]==3135 and len(l["tau_by_fold"])==5,"Unexpected cross-fitting protocol")
        left.barh(i,l["fp"],height=.40,color=BLUE,zorder=2)
        left.text(l["fp"]+23,i,f"{l['fp']:,}",va="center")
        txt(fig,8.07,y,f"{l['recall']:.2%}",11,False,INK,"center")
        g=p[name]["greedy"]
        check(g["fp"]+g["tn"]==190 and g["fp"]==p[name]["subgroups"]["indication_trap"]["fp"],
              "Check therapeutic subgroup")
        right.barh(i,g["fpr"],height=.40,color=GREEN,zorder=2)
        right.text(g["fpr"]+.002,i,f"{g['fpr']:.2%}",va="center")
        txt(fig,14.35,y,f"{g['fp']} / 190",11,False,INK,"center")
        rule(fig,.20,y-pitch/2,8.55,y-pitch/2,z=-3)
        rule(fig,9.08,y-pitch/2,14.95,y-pitch/2,z=-3)
    rule(fig,.20,top+pitch*8,8.55,top+pitch*8,z=-3)
    rule(fig,9.08,top+pitch*8,14.95,top+pitch*8,z=-3)
    txt(fig,.30,6.68,"The two adapters with zero PHEE false positives identified only 7 and 6 of 444 positive sentences, respectively.",11,color=SOFT)
    check([p[k]["greedy"]["tp"] for k in NAMES if p[k]["greedy"]["fp"]==0]==[7,6],"Check caption")
    export(fig,"fig4_clinical_alert_burden",
           "ADE out-of-fold predictions targeting recall 0.90 from data/upgrade_v2/kaggle_phase_b/metrics.json, "
           "conditions.*.oof.0.90. PHEE greedy false positives from data/upgrade_v2/external_phee_github/metrics.json, "
           "conditions.*.subgroups.indication_trap. Counts represent sentences, not patient outcomes.")


def main():
    q,bert,p,dataset,values=get_inputs()
    fig1(q,bert)
    fig2(q,values)
    fig3(p,dataset,values)
    fig4(q,p)
    info = {"matplotlib":mpl.__version__,"source_sha256":sources,"figures":details}
    (OUT/"figure_sources.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
