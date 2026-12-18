"""Read-only public snapshot check. Requires Python 3.11+, no external dependencies."""
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
V2 = DATA / "upgrade_v2"
PHEE = V2 / "external_phee_github"
RECAL = V2 / "recalibration_audit"
FIRST = ("clean", "noisy", "random_control", "verified")
MODELS = FIRST + ("prior_matched_noisy", "cleanlab_verified", "asymmetric_fn_noisy", "asymmetric_fn_cleanlab")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_csv(path, delimiter=","):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream, delimiter=delimiter)


def records(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def inventory():
    seen = set()
    for row in read_csv(ROOT / "docs/ARTIFACTS.tsv", "\t"):
        path = ROOT / row["path"]
        require(path.resolve().is_relative_to(ROOT) and path not in seen, f"Invalid path {path}")
        seen.add(path)
        require(path.stat().st_size == int(row["bytes"]) <= 45_000_000, f"Size mismatch {path}")
        with path.open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == row["sha256"], f"Digest mismatch {path}")
    require({ROOT / "ABSTRACT_DRAFT.md", ROOT / "EXPERIMENT_PROTOCOL.md", DATA / "trained_models.json"} <= seen,
            "Missing study records")
    print(f"Matched sizes and SHA-256 for {len(seen)} published files.")


def text_set(rows):
    return {" ".join(row["text"].lower().split()) for row in rows}


def check_counts(gold, predictions, reference, label):
    pairs = Counter(zip(gold, predictions, strict=True))
    tn, fp, fn, tp = (pairs[k] for k in ((0, 0), (0, 1), (1, 0), (1, 1)))
    require(tn + fp + fn + tp == len(gold), f"Invalid decision in {label}")
    require([tn, fp, fn, tp] == [int(reference[k]) for k in ("tn", "fp", "fn", "tp")], label)
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    require(math.isclose(f1, float(reference["f1"]), abs_tol=1e-12, rel_tol=0), f"F1 mismatch {label}")
    return f1


def main():
    inventory()
    train = records(DATA / "baseline_train.jsonl")
    test = records(DATA / "held_out_test.jsonl")
    external = records(PHEE / "evaluation.jsonl")
    require(len(train) == 17761 and len(test) == 3135 and len(external) == 634, "Split sizes")
    require(not text_set(train) & text_set(test), "ADE split overlap")
    require(not text_set(train + test) & text_set(external), "ADE/PHEE overlap")
    require(len(text_set(external)) == 634, "Repeated normalized external sentence")
    print("Zero normalized ADE train/test and ADE/PHEE matches.")
    em = defaultdict(list)
    for row in read_csv(RECAL / "predictions.csv"):
        em[row["dataset"], row["model"]].append(row)
    adjusted = {(r["dataset"], r["model"]): r for r in read_csv(RECAL / "all_methods.csv") if r["method"] == "em"}
    for dataset, rows, report in (("ADE", test, V2 / "kaggle_phase_b/ade_metrics.csv"),
                                   ("PHEE", external, PHEE / "overall.csv")):
        y = [r["label"] for r in rows]
        require(sum(y) == (641 if dataset == "ADE" else 444), "Class counts")
        expected = {r["condition"]: r for r in read_csv(report)}
        for name in MODELS:
            if dataset == "ADE":
                base = V2 / ("logits_four" if name in FIRST else "kaggle_phase_b")
            else:
                base = PHEE / "kaggle/raw"
            raw = records(base / (name + ".jsonl"))
            saved = em[dataset, name]
            label = f"{dataset} {name}"
            for i, (r, rec, truth) in enumerate(zip(raw, saved, y, strict=True)):
                require(r["id"] == int(rec["id"]) == i and int(rec["gold"]) == truth, f"Order {label}")
                require(r["gold"] == (truth if dataset == "ADE" else None), f"Gold field {label}")
                require(r["greedy_pred"] == int(rec["greedy"]) and
                        r["raw"].strip() == ("No", "Yes")[r["greedy_pred"]], f"Answer {label}")
                require(math.isclose(r["p_yes"], float(rec["p_yes"]), abs_tol=1e-12, rel_tol=0),
                        f"Probability {label}")
            score = check_counts(y, [r["greedy_pred"] for r in raw], expected[name], label)
            rescored = check_counts(y, [int(float(r["p_em"]) >= .5) for r in saved], adjusted[dataset, name], label)
            print(f"{label}: greedy F1 {score:.4f}, saved EM F1 {rescored:.4f}")
    bert = V2 / "biomedbert_four"
    metrics = json.loads((bert / "metrics.json").read_bytes())["conditions"]
    y = [r["label"] for r in test]
    for name in FIRST:
        rows = records(bert / (name + ".jsonl"))
        require(all(r["id"] == i and r["gold"] == y[i] for i, r in enumerate(rows)), f"Pairing {name}")
        score = check_counts(y, [r["greedy_pred"] for r in rows], metrics[name]["greedy"], name)
        print(f"ADE BiomedBERT {name}: F1 {score:.4f}")
    print("PASS. Reconstructed 36 confusion matrices and F1 scores from saved decisions and probabilities.")


if __name__ == "__main__":
    main()
