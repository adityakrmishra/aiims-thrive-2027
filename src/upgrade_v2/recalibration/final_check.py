"""Run the local test suite and check all earlier fingerprints and report links."""
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
D = ROOT / "data/upgrade_v2/recalibration_audit"
OLD = D.parent / "external_phee_github"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def check(ok,text):
    if not ok:
        raise ValueError(text)


def main():
    tests = subprocess.run([sys.executable,"-B",str(HERE/"tests/test_recalibration.py"),"-v"],
                           cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,check=False)
    output=tests.stdout.decode("utf-8")
    print(output)
    check(tests.returncode==0 and "Ran 7 tests" in output,"Unit test failure")
    if not (D/"tests.txt").exists():
        (D/"tests.txt").write_bytes(tests.stdout)
    else:
        check("OK" in (D/"tests.txt").read_text(encoding="utf8"),"Original test output")
    baseline = read(D/"protected_before.json")
    old = read(OLD/"protected.json")
    check(all(baseline[k]==v for k,v in old.items()),"Old snapshot mismatch")
    for name,before in baseline.items():
        p = ROOT/name
        check([sha(p),p.stat().st_mtime_ns]==before,"Protected file changed: "+name)
    for rel in ("data/kaggle_evaluation","data/kaggle_four","data/kaggle_smoke",
                "data/upgrade_v2/logits_four","data/upgrade_v2/kaggle_phase_b",
                "data/upgrade_v2/biomedbert_four","data/upgrade_v2/external_phee_github",
                "data/upgrade_v2/phase_b_datasets","src/upgrade_v2/external_phee"):
        check(all(p.relative_to(ROOT).as_posix() in baseline for p in (ROOT/rel).rglob("*")
                  if p.is_file()),"Unexpected file in "+rel)
    audit = read(D/"independent_audit.json")
    check(audit["status"]=="passed" and all(sha(ROOT/k)==h for k,h in audit["sha256"].items()),"Audit stale")
    result = read(D/"results.json")
    ph = result["PHEE"]
    check(all(v["methods"]["transfer_bayes_r90"]["recall"]>=0.90 for v in ph.values())
          and sum(v["methods"]["transfer_bayes_r90"]["fpr"]==1 for v in ph.values())==4,
          "Bayes transfer narrative")
    check([sum(v["greedy_diff_raw_05"] for v in result[d].values()) for d in ["ADE","PHEE"]]==[71,12],
          "Greedy ties")
    counts = {}
    for path in D.glob("*.csv"):
        with path.open("r",encoding="utf8",newline="") as f:
            counts[path.name] = sum(1 for row in csv.DictReader(f))
    check(counts==dict(audit["csv_rows"],**{"predictions.csv":30152}),"CSV record counts")
    links = []
    for name in ["RECALIBRATION_AND_FINAL_SYNTHESIS_BRIEF.md","operating_points.md","phee_evidence.md"]:
        for ref in re.findall(r"\]\(([^)]+)\)",(D/name).read_text(encoding="utf8")):
            check(ref=="integrity.json" or (D/ref).exists(),"Missing "+ref)
            links.append(ref)
    capsule=dict(status="passed",protected_before_sha256=sha(D/"protected_before.json"),
                 protected_files_checked=len(baseline), previous_files_checked=len(old),
                 protected_mismatches=[],csv_rows=counts,links_checked=len(links),unit_tests_passed=7,
                 sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(
                     list(HERE.rglob("*.py"))+[p for p in D.iterdir() if p.is_file() and
                                              p.name not in ("integrity.json","PROGRESS.md")])})
    path = D/"integrity.json"
    if path.exists():
        saved = read(path)
        saved.pop("checked_at")
        check(saved==capsule,"Different result from earlier check")
    else:
        with path.open("x",encoding="utf8") as fp:
            json.dump(dict(checked_at=datetime.now().astimezone().isoformat(),**capsule),fp,indent=2)
    print({k:v for k,v in capsule.items() if k!="sha256"})


if __name__=="__main__":
    main()
