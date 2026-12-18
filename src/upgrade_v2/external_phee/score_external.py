"""Offline paired evaluation of frozen Qwen predictions on the external PHEE set."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import scipy
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import metrics as base
import phase_b_stats as paired

ROOT = HERE.parents[2] / "data" / "upgrade_v2" / "external_phee_github"
NAMES = ("clean", "noisy", "random_control", "verified", "prior_matched_noisy",
         "cleanlab_verified", "asymmetric_fn_noisy", "asymmetric_fn_cleanlab")
PAIRS = (
    ("cleanlab_verified", "noisy"),
    ("cleanlab_verified", "random_control"),
    ("cleanlab_verified", "prior_matched_noisy"),
    ("cleanlab_verified", "verified"),
    ("cleanlab_verified", "clean"),
    ("asymmetric_fn_cleanlab", "asymmetric_fn_noisy"),
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_inputs(root=ROOT):
    gold = root / "evaluation.jsonl"
    kg = root / "kaggle"
    manifest = json.loads((kg / "manifest.json").read_bytes())
    records = [json.loads(line) for line in gold.read_bytes().splitlines()]
    if (digest(gold) != manifest["test_sha256"] or len(records) != manifest["test_rows"]
            or sorted(manifest["conditions"]) != sorted(NAMES)
            or any(type(r["id"]) is not int or r["id"] != i or type(r["label"]) is not int
                   for i, r in enumerate(records))):
        raise ValueError("Wrong evaluation set, ID order, labels or conditions")
    labels = [r["label"] for r in records]
    if set(labels) != {0, 1}:
        raise ValueError("PHEE ranking and bootstrap require positives and negatives")
    flags = {}
    for flag in ("negated", "speculative"):
        if not all(type(r.get(flag)) is bool for r in records):
            raise ValueError(f"Missing or invalid source subgroup flag {flag}")
        flags[flag] = [r[flag] for r in records]
    y = np.array(labels, dtype=np.int8)
    greedy, scores = {}, {}
    hashes = {gold.name: digest(gold), "kaggle/manifest.json": digest(kg / "manifest.json")}
    for name in NAMES:
        path = kg / (name + ".jsonl")
        h = digest(path)
        if h != manifest["outputs"][path.name]:
            raise ValueError(name + " prediction hash differs from manifest")
        hashes["kaggle/" + path.name] = h
        g, pred, p, supplied = base._read(path)
        if not np.array_equal(g, y) or flags != supplied:
            raise ValueError(name + " gold or subgroup mismatch")
        greedy[name], scores[name] = pred, p
    return y, greedy, scores, flags, hashes


def summarize(y, greedy, scores, flags, hashes):
    """Score unmodified greedy decisions and binary probabilities, with no threshold tuning."""
    if set(greedy) != set(NAMES) or set(scores) != set(NAMES) or set(y) != {0, 1}:
        raise ValueError("Eight model outputs with both evaluation classes are required")
    masks = {"indication_trap": y == 0}
    for k, values in flags.items():
        mask = np.asarray(values)
        if k not in ("negated", "speculative") or mask.dtype != bool or mask.shape != y.shape:
            raise ValueError("Invalid PHEE subgroup")
        masks[k] = mask
    result = {}
    for name in NAMES:
        p, pred = scores[name], greedy[name]
        if (p.shape != y.shape or pred.shape != y.shape or not np.isin(pred, [-1, 0, 1]).all()
                or not np.all((p >= 0) & (p <= 1))):
            raise ValueError(name + " malformed scores")
        result[name] = {
            "greedy": base._classification(y, pred),
            "auroc": float(base._checked(roc_auc_score, y, p)),
            "auprc": float(base._checked(average_precision_score, y, p)),
            **base._calibration(y, p),
            "subgroups": {k: base._classification(y[mask], pred[mask]) for k, mask in masks.items()},
        }
    return {
        "n": len(y), "positives": int(y.sum()), "negatives": int((y == 0).sum()),
        "input_sha256": hashes, "conditions": result,
        "methods": {
            "numpy": np.__version__, "scikit_learn": sklearn.__version__, "scipy": scipy.__version__,
            "dataset": "Deduplicated external PHEE. No thresholds fitted on PHEE.",
            "greedy": "Use decoded answers. Invalid predictions count as incorrect on every row.",
            "auprc": "Non-interpolated average precision.",
            "ece": "Positive-class calibration in ten equal-width bins, left inclusive and 1 in bin ten.",
            "subgroups": "Indication traps are all Potential_therapeutic_event-only negatives. "
                         "Their FPR is FP divided by all negatives. Negation and speculation are "
                         "reported only for explicit boolean source flags.",
        },
    }


def contrasts(y, greedy, scores, summary, replicates=10_000):
    if set(y) != {0, 1} or replicates < 2:
        raise ValueError("Two evaluation classes and at least two paired draws are required")
    draws, replaced = paired.paired_draws(y, greedy, scores, replicates)
    result = {}
    for first, second in PAIRS:
        row = {"mcnemar": paired.mcnemar(y, greedy[first], greedy[second])}
        for metric, draws_delta in zip(paired.STAT_KEYS, draws[first] - draws[second], strict=True):
            lo, hi = base._checked(np.percentile, draws_delta, [2.5, 97.5], method="linear")
            a, b = (summary["conditions"][name] for name in (first, second))
            if metric == "f1":
                a, b = a["greedy"], b["greedy"]
            row[metric] = dict(delta=a[metric] - b[metric], ci_95_lower=float(lo), ci_95_upper=float(hi))
        result[first + "_vs_" + second] = row
    return {
        "seed": paired.SEED, "n_bootstrap": replicates, "single_class_draws_replaced": replaced,
        "comparisons": result,
        "method": "First minus second. Paired sentence bootstrap with replacement using seed 42. "
                  "Linear 2.5th and 97.5th percentiles. Replace draws lacking either class. Exact "
                  "two-sided McNemar tests on greedy correctness. No multiplicity adjustment.",
    }


def main():
    y, greedy, scores, flags, hashes = load_inputs()
    summary = summarize(y, greedy, scores, flags, hashes)
    pairs = contrasts(y, greedy, scores, summary)
    outputs = {ROOT / fname: (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")
               for fname, value in [("metrics.json", summary), ("comparisons.json", pairs)]}
    for path, payload in outputs.items():
        if path.exists() and path.read_bytes() != payload:
            raise FileExistsError(f"Different analysis already saved in {path}")
    for path, payload in outputs.items():
        if not path.exists():
            with path.open("xb") as f:
                f.write(payload)
        print(path, digest(path))
    print(len(y), "paired rows,", len(PAIRS), "comparisons. Independent checks pending.")


if __name__ == "__main__":
    main()
