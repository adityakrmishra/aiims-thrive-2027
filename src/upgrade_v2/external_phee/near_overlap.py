"""Secondary overlap screen against both ADE partitions. Does not change the primary set."""
import json
import re
from collections import Counter, defaultdict
import build_dataset as ds


def words(s):
    return set(re.findall(r"[^\W_]+",s.casefold()))


def scan():
    manifest = ds.read(ds.ROOT/"dataset_manifest.json")
    gold = ds.lines(ds.ROOT/"evaluation.jsonl")
    ledger = [r for r in ds.lines(ds.ROOT/"selection_audit.jsonl") if r["disposition"]=="retained"]
    matches = []
    for split, name in (("train","baseline_train"),("test","held_out_test")):
        f = ds.DATA/(name+".jsonl")
        ds.check(ds.sha(f)==manifest["ade_files"][split]["sha256"], "ADE changed")
        ref = [words(r["text"]) for r in ds.lines(f)]
        index = defaultdict(list)
        for i,w in enumerate(ref):
            for token in w:
                index[token].append(i)
        for r,l in zip(gold,ledger,strict=True):
            ds.check(r["source_id"]==l["source_id"], "Ordering")
            w = words(r["text"])
            counts = Counter(i for token in w for i in index[token])
            for i,inter in sorted(counts.items()):
                union = len(w)+len(ref[i])-inter
                if inter*5>=4*union:
                    ratio = len(w & ref[i])/len(w | ref[i])
                    ds.check(ratio == inter/union, "Check Jaccard calculation")
                    matches.append(dict(id=r["id"],source_id=r["source_id"],ade_split=split,
                                        ade_line=i+1, jaccard=ratio, shared_prefix=l["shared_prefix"]["all"]))
    return dict(method="Exploratory Jaccard >= 0.80 over unique casefolded alphanumeric words. "
                "All ADE train and held-out sentences screened. Lines are one-based. "
                "Word overlap does not prove semantic equivalence.",n=len(gold),
                unique_matched=len({x["id"] for x in matches}),pairs=matches,
                pairs_outside_shared_prefix=sum(not x["shared_prefix"] for x in matches),
                dataset_sha256=ds.sha(ds.ROOT/"evaluation.jsonl"))


if __name__=="__main__":
    result=scan()
    ds.write(ds.ROOT/"near_overlap.json",(json.dumps(result,indent=2)+"\n").encode())
    print(result)
