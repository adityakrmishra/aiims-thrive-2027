"""Freeze packaging inputs and verify the only three authorized in-place edits."""
import hashlib
import json
from datetime import datetime
from pathlib import Path
import sys

R=Path(__file__).resolve().parents[2]
V=R/"data/upgrade_v2"
P=R/"data/submission_pack"
B=P/"qa"
HISTORY=V/"recalibration_audit/protected_before.json"
CHANGES={"ABSTRACT_DRAFT.md":"ABSTRACT_DRAFT_v1_backup.md",
         "EXPERIMENT_PROTOCOL.md":"qa/EXPERIMENT_PROTOCOL_v1_backup.md",
         "src/check_abstract.py":"qa/check_abstract_v1_backup.txt"}
FOLDERS=("data/kaggle_evaluation","data/kaggle_four","data/checkpoints",
         *("data/upgrade_v2/"+k for k in ("logits_four","biomedbert_four","phase_b_datasets",
        "kaggle_phase_b","external_phee_github","recalibration_audit")))


def sha(f):
    with f.open("rb") as fp:
        return hashlib.file_digest(fp,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def need(cond,text):
    if not cond:
        raise ValueError(text)


def protected():
    files=[R/"data/trained_models.json"]+[p for k in FOLDERS for p in (R/k).rglob("*") if p.is_file()]
    return {p.relative_to(R).as_posix():[sha(p),p.stat().st_mtime_ns] for p in sorted(files)}


def start():
    B.mkdir(parents=True,exist_ok=True)
    old=read(HISTORY)
    need(len(old)==163 and set(CHANGES)<=old.keys(),"Prior inventory mismatch")
    now=protected()
    for k,v in old.items():
        need(sha(R/k)==v[0],"Changed before packaging: "+k)
    for k,dest in CHANGES.items():
        if not (P/dest).exists():
            with (P/dest).open("xb") as f:
                f.write((R/k).read_bytes())
        need(sha(P/dest)==old[k][0],"Original backup mismatch")
    file=B/"protected_at_start.json"
    if not file.exists():
        with file.open("x",encoding="utf8") as fp:
            json.dump(dict(time=datetime.now().astimezone().isoformat(),previous=old,protected=now),fp,indent=2)
    need(read(file)["protected"]==now,"Changed input inventory")
    print("Initial historical SHA-256 checks",len(old),"protected current files",len(now),"backups",len(CHANGES))


def finish():
    record=read(B/"protected_at_start.json")
    old=record["previous"]
    need(read(HISTORY)==old,"Changed history")
    now=protected()
    need(now==record["protected"],"Protected data inventory, digest or modification time changed")
    changed=[k for k,s in old.items() if sha(R/k)!=s[0]]
    need(set(changed)==set(CHANGES),"Unexpected historical differences "+str(changed))
    originals={k:sha(P/dest) for k,dest in CHANGES.items()}
    need(all(originals[k]==old[k][0] for k in CHANGES),"Historical backups")
    prev=(P/CHANGES["EXPERIMENT_PROTOCOL.md"]).read_bytes()
    current=(R/"EXPERIMENT_PROTOCOL.md").read_bytes()
    need(current.startswith(prev) and current.count("## Addendum — Upgrade V2".encode())==1,"Protocol prefix")
    checks=dict(checked_at=datetime.now().astimezone().isoformat(),protected_files_checked=len(now),
                protected_hash_and_mtime_mismatches=[],historical_sha256_checked=len(old),
                historical_unchanged_in_place=len(old)-len(changed),
                original_digests_available_including_backups=len(old),
                intentional_updates={k:dict(old_sha256=originals[k],new_sha256=sha(R/k),backup=CHANGES[k])
                                     for k in changed},original_protocol_bytes_preserved=len(prev))
    (P/"integrity.json").write_text(json.dumps(checks,indent=2)+"\n",encoding="utf8")
    print(json.dumps(checks,indent=2))


if __name__=="__main__":
    {"start":start,"finish":finish}[sys.argv[1]]()
