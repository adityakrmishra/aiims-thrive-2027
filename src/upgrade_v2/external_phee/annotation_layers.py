"""Check what the official JSON subgroup flags encode, without changing the dataset."""
from collections import Counter
from zipfile import ZipFile
import json
import build_dataset as ds


def inspect_layers():
    ledger = ds.lines(ds.ROOT/"selection_audit.jsonl")
    documents = {row["id"]: row for split in ds.SPLITS
                 for row in ds.lines(ds.OFFICIAL/(split+".json"))}
    ds.check(len(documents) == len(ledger), "Unexpected identifiers")
    groups = {"all": ledger, "retained":[r for r in ledger if r["disposition"] == "retained"]}
    fields = {"negated":("Negated","Negation_cue"), "speculative":("Speculated","Speculation_cue")}
    with ZipFile(ds.OFFICIAL/"clean.zip") as raw:
        for r in ledger:
            key = r["source_id"]
            events = documents[key]["annotations"][0]["events"]
            lines = raw.read(f'data/clean/{r["split"]}/{key}.ann').decode("utf8").splitlines()
            for flag, (attr,cue) in fields.items():
                ids = {t for e in events for t in e.get(attr,{}).get("entity_id",[])}
                spans = {s.split()[0] for s in lines if s.startswith("T") and s.split()[1] == cue}
                attrs = any(s.split()[1] == attr for s in lines if s.startswith(("A","M")))
                ds.check(ids == spans and bool(ids) == r[flag], "Check cue IDs for "+key)
                ds.check(attrs == r["brat"][flag], "Check raw attributes for "+key)
    out = {"verification":"All JSON attribute entity IDs per sentence equal the corresponding raw cue IDs. "
           "Explicit BRAT event attributes are checked separately. Sentence flags use any event.",
           "ledger_sha256":ds.sha(ds.ROOT/"selection_audit.jsonl")}
    for group,rows in groups.items():
        prefixes = Counter(r["source_id"].partition("_")[0] for r in rows)
        result = dict(n=len(rows),distinct_prefixes=len(prefixes),
                      repeated_prefixes=sum(v>1 for v in prefixes.values()), max_per_prefix=max(prefixes.values()))
        for flag in fields:
            result[flag] = dict(Counter({k:sum((r[flag],r["brat"][flag]) == pair for r in rows)
                                for pair,k in zip([(True,True),(True,False),(False,True),(False,False)],
                                                  ["both","cue_only","attribute_only","neither"],strict=True)}))
        out[group] = result
    return out


if __name__ == "__main__":
    payload = json.dumps(inspect_layers(), indent=2)+"\n"
    ds.write(ds.ROOT/"annotation_layers.json",payload.encode())
    print(payload)
