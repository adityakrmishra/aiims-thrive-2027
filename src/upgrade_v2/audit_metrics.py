"""Read-only reconstruction of the local probability analysis from individual rows."""

import hashlib
import inspect
import json
import math
from pathlib import Path
from statistics import quantiles

import numpy as np
from sklearn import metrics as sk
from sklearn.model_selection import StratifiedKFold


def _call(fn, *args, **kwargs):
    inspect.signature(fn).bind(*args, **kwargs)
    return fn(*args, **kwargs)


def _ranks(positive, negative):
    """Recompute directly from sampled observations, including duplicate rows."""
    negative = np.sort(negative)
    below = np.searchsorted(negative, positive, side="left")
    at_or_below = np.searchsorted(negative, positive, side="right")
    # Mann-Whitney wins over negatives, with half credit for a tied pair.
    auc = (below + at_or_below).mean() / (2 * len(negative))
    # Average the precision for each positive's own inclusive score cutoff.
    tp = len(positive) - np.searchsorted(np.sort(positive), positive, side="left")
    fp = len(negative) - below
    return float(auc), float(np.mean(tp / (tp + fp)))


def _bootstrap(y, scores, observed):
    names = list(scores)
    runs = {name: np.empty((10_000, 2)) for name in names}
    rng = np.random.default_rng(42)
    rejected = 0
    for run in range(10_000):
        while True:
            sample = rng.integers(len(y), size=len(y))
            mask = y[sample] == 1
            if mask.any() and not mask.all():
                break
            rejected += 1
        pos, neg = sample[mask], sample[~mask]
        for name in names:
            p = scores[name]
            runs[name][run] = _ranks(p[pos], p[neg])

    comparisons = {}
    for a, b in (("verified", "clean"), ("verified", "noisy"), ("verified", "random_control"),
                 ("clean", "noisy"), ("random_control", "noisy")):
        pair = {}
        for i, metric in enumerate(["auroc", "auprc"]):
            cuts = quantiles((runs[a][:, i] - runs[b][:, i]).tolist(), n=40, method="inclusive")
            pair[metric] = {"delta": observed[a][metric] - observed[b][metric],
                            "ci_95_lower": cuts[0], "ci_95_upper": cuts[-1]}
        comparisons[f"{a}_vs_{b}"] = pair
    return {"seed": 42, "n_bootstrap": 10_000, "single_class_draws_replaced": rejected,
            "comparisons": comparisons}


def _confusion(y, predictions):
    invalid = [int(label) for label, pred in zip(y, predictions, strict=True) if pred is None]
    scored = [1 - int(label) if pred is None else int(pred)
              for label, pred in zip(y, predictions, strict=True)]
    tn, fp, fn, tp = _call(sk.confusion_matrix, y, scored, labels=[0, 1]).ravel().tolist()
    specificity = float(_call(sk.recall_score, y, scored, pos_label=0)) if tn + fp else None
    return {
        "n": len(y), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "invalid_count": len(invalid),
        "invalid_by_true_label": {"0": invalid.count(0), "1": invalid.count(1)},
        "accuracy": float(_call(sk.accuracy_score, y, scored)) if len(y) else None,
        "precision": float(_call(sk.precision_score, y, scored, zero_division=0)) if len(y) else None,
        "recall": float(_call(sk.recall_score, y, scored)) if tp + fn else None,
        "specificity": specificity, "fpr": 1 - specificity if tn + fp else None,
        "balanced_accuracy": (float(_call(sk.balanced_accuracy_score, y, scored))
                              if tp + fn and tn + fp else None),
        "f1": float(_call(sk.f1_score, y, scored, zero_division=0)) if len(y) else None,
    }


def _calibration(y, p):
    bins = []
    total_error = 0.0
    for i in range(10):
        lower, upper = i / 10, (i + 1) / 10
        in_bin = (p >= lower) & ((p < upper) if i < 9 else (p <= 1))
        n = int(in_bin.sum())
        total_error += abs(math.fsum(p[in_bin] - y[in_bin]))
        bins.append({"n": n, "lower": lower, "upper": upper,
                     "positive_rate": int(y[in_bin].sum()) / n if n else None,
                     "mean_p_yes": math.fsum(p[in_bin]) / n if n else None})
    return {"bins": bins, "ece": total_error / len(y), "brier": float(_call(sk.brier_score_loss, y, p))}


def _cutoffs(y, p):
    _, recall, thresholds = _call(sk.precision_recall_curve, y, p, drop_intermediate=False)
    return {target: float(thresholds[recall[:-1] >= float(target)].max())
            for target in ("0.80", "0.85", "0.90")}


def _operating_points(y, p, splits):
    oracle, oof = {}, {}
    fitted = [_cutoffs(y[train], p[train]) for train, _ in splits]
    for target, tau in _cutoffs(y, p).items():
        oracle[target] = {"tau": tau, **_confusion(y, p >= tau)}
        decisions = np.empty(len(y), dtype=int)
        for fold, (_, held) in enumerate(splits):
            decisions[held] = p[held] >= fitted[fold][target]
        oof[target] = {"tau_by_fold": [fit[target] for fit in fitted], **_confusion(y, decisions)}
    return {"oracle": oracle, "oof": oof}


def _compare(expected, actual, errors, path="metrics"):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or expected.keys() != actual.keys():
            raise ValueError(f"Unexpected fields at {path}")
        for k in expected:
            _compare(expected[k], actual[k], errors, f"{path}.{k}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            raise ValueError(f"Unexpected list length at {path}")
        for i, value in enumerate(expected):
            _compare(value, actual[i], errors, f"{path}[{i}]")
    elif expected is None:
        if actual is not None:
            raise ValueError(f"Expected null at {path}")
    else:
        if (type(actual) not in (int, float)
                or not math.isclose(expected, actual, rel_tol=0, abs_tol=1e-12)):
            raise ValueError(f"{path} reconstructed {expected}, recorded {actual}")
        errors.append(abs(actual - expected))


def audit(folder: Path, bootstrap=True, prefix=""):
    """Check every numeric result against raw data, returning a JSON-ready summary."""
    folder = Path(folder)
    digests = {}

    def read(suffix):
        path = folder / (prefix + suffix)
        raw = path.read_bytes()
        digests[path.name] = hashlib.sha256(raw).hexdigest()
        return raw.decode("utf-8")

    recorded = json.loads(read("metrics.json"))
    # Ignore only prose and package versions. Neither supplies reconstruction inputs.
    recorded.pop("methods")
    if bootstrap:
        recorded["bootstrap"].pop("method")
    rows = {name: [json.loads(line) for line in read(name + ".jsonl").splitlines()]
            for name in ("verified", "clean", "random_control", "noisy")}
    y = np.asarray([row["gold"] for row in rows["verified"]])
    if not np.isin(y, (0, 1)).all() or min(sum(y == 1), sum(y == 0)) < 5:
        raise ValueError("Invalid counts for a stratified binary evaluation")
    splitter = _call(StratifiedKFold, 5, shuffle=True, random_state=42)
    splits = list(_call(splitter.split, np.arange(len(y)), y))
    folds = {int(i): f for f, (_, held) in enumerate(splits) for i in held}
    masks = {}
    if "phee" in folder.name.lower() or "phee" in prefix.lower():
        masks["indication_trap"] = y == 0
    for flag in ("negated", "speculative"):
        if any(flag in row for batch in rows.values() for row in batch):
            masks[flag] = np.array([row[flag] for row in rows["verified"]], dtype=bool)

    conditions, scores = {}, {}
    for name, batch in rows.items():
        if len(batch) != len(y):
            raise ValueError(f"Unpaired row count for {name}")
        for i, row in enumerate(batch):
            if (type(row["id"]) is not int or row["id"] != i
                    or type(row["gold"]) is not int or row["gold"] != y[i]
                    or (row["greedy_pred"] is not None and
                        (type(row["greedy_pred"]) is not int or row["greedy_pred"] not in (0, 1)))
                    or type(row["p_yes"]) not in (float, int) or not 0 <= row["p_yes"] <= 1):
                raise ValueError(f"Invalid or unpaired prediction for {name} at row {i}")
            for flag in ("negated", "speculative"):
                if flag in masks and row[flag] is not bool(masks[flag][i]):
                    raise ValueError(f"Unpaired {flag} status for {name} at row {i}")
        greedy = np.array([r["greedy_pred"] for r in batch], dtype=object)
        p = scores[name] = np.array([r["p_yes"] for r in batch], dtype=float)
        auc, ap = _ranks(p[y == 1], p[y == 0])
        conditions[name] = {
            "greedy": _confusion(y, greedy), "auroc": auc, "auprc": ap,
            **_operating_points(y, p, splits), **_calibration(y, p),
            "subgroups": {k: _confusion(y[mask], greedy[mask]) for k, mask in masks.items()},
        }
    check = {
        "n": len(y), "positives": int(sum(y == 1)), "negatives": int(sum(y == 0)),
        "fold_by_id": [folds[i] for i in range(len(y))], "conditions": conditions,
        "bootstrap": _bootstrap(y, scores, conditions) if bootstrap else None,
    }
    errors = []
    _compare(check, recorded, errors)
    return {
        "status": "passed", "n": len(y), "n_bootstrap": 10_000 if bootstrap else 0,
        "checked_numeric_values": len(errors), "max_absolute_error": max(errors),
        "absolute_tolerance": 1e-12, "input_sha256": digests,
        "methods": [
            "Raw paired observations, Mann-Whitney comparisons and precision at each positive rank",
            "Explicit calibration intervals and sums of signed residuals within each bin",
            "Independent scikit-learn classification scores and precision-recall curve cutoffs",
            "Rebuilt stratified folds and pooled held-out predictions",
        ] + (["Independent row resampling with seed 42 and inclusive quantiles"] if bootstrap else []),
    }
