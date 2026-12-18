"""Local analysis of paired binary predictions. No model loading or inference."""

import inspect
import json
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold


CONDITIONS = ("clean", "noisy", "random_control", "verified")
CONTRASTS = (("verified", "noisy"), ("verified", "random_control"),
             ("verified", "clean"), ("random_control", "noisy"), ("clean", "noisy"))
TARGET_PCT = (80, 85, 90)
SEED = 42
FOLDS = 5
REPLICATES = 10_000


def _checked(fn, *args, **kwargs):
    inspect.signature(fn).bind(*args, **kwargs)
    return fn(*args, **kwargs)


def _read(path):
    """Require complete pairing by sequential id, gold label and subgroup status."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    flags = {k: [] for k in ("negated", "speculative") if any(k in r for r in rows)}
    for i, row in enumerate(rows):
        if type(row.get("id")) is not int or row["id"] != i:
            raise ValueError(f"{path} expected id {i}")
        if type(row.get("gold")) is not int or row["gold"] not in (0, 1):
            raise ValueError(f"{path} invalid gold at id {i}")
        pred = row["greedy_pred"]
        if pred is not None and (type(pred) is not int or pred not in (0, 1)):
            raise ValueError(f"{path} invalid greedy_pred at id {i} (use null for a parse failure)")
        if type(row.get("p_yes")) not in (int, float) or not 0 <= row["p_yes"] <= 1:
            raise ValueError(f"{path} invalid p_yes at id {i}")
        for k, values in flags.items():
            if type(row.get(k)) is not bool:
                raise ValueError(f"{path} expected boolean {k} at id {i}")
            values.append(row[k])
    y = np.array([r["gold"] for r in rows], dtype=np.int8)
    greedy = np.array([-1 if r["greedy_pred"] is None else r["greedy_pred"] for r in rows])
    scores = np.array([r["p_yes"] for r in rows], dtype=float)
    return y, greedy, scores, flags


def _classification(y, pred):
    """Preserve the v4 all-row error convention, including for subgroup FPR."""
    invalid = pred == -1
    scored = np.where(invalid, 1 - y, pred)
    tn, fp, fn, tp = np.bincount(2 * y + scored, minlength=4).tolist()
    recall = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    return {
        "n": len(y), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "invalid_count": int(invalid.sum()),
        "invalid_by_true_label": {str(i): int((invalid & (y == i)).sum()) for i in (0, 1)},
        "accuracy": (tn + tp) / len(y) if len(y) else None,
        "precision": tp / max(1, tp + fp) if len(y) else None,
        "recall": recall, "specificity": specificity,
        "fpr": fp / (tn + fp) if tn + fp else None,
        "balanced_accuracy": (recall + specificity) / 2 if tp + fn and tn + fp else None,
        "f1": 2 * tp / max(1, 2 * tp + fp + fn) if len(y) else None,
    }


def _calibration(y, p):
    index = np.digitize(p, np.arange(1, 10) / 10.0)
    bins = []
    error = 0.0
    for b in range(10):
        mask = index == b
        n = int(mask.sum())
        predicted = float(p[mask].mean()) if n else None
        observed = float(y[mask].mean()) if n else None
        if n:
            error += n * abs(predicted - observed)
        bins.append({"lower": b / 10, "upper": (b + 1) / 10, "n": n,
                     "mean_p_yes": predicted, "positive_rate": observed})
    return {"brier": float(np.mean((p - y) ** 2)), "ece": error / len(y), "bins": bins}


def _folds(y):
    if np.bincount(y, minlength=2).min() < FOLDS:
        raise ValueError("Five-fold analysis requires at least five rows of each class.")
    splitter = _checked(StratifiedKFold, n_splits=FOLDS, shuffle=True, random_state=SEED)
    assignment = np.full(len(y), -1, dtype=int)
    for fold, (_, held) in enumerate(_checked(splitter.split, y, y)):
        assignment[held] = fold
    return assignment


def _thresholds(positive_scores):
    # The kth largest positive score is the highest inclusive threshold covering
    # at least k positives. Integer arithmetic keeps the ceiling exact.
    descending = np.sort(positive_scores)[::-1]
    return {f"{target / 100:.2f}": float(descending[(target * len(descending) + 99) // 100 - 1])
            for target in TARGET_PCT}


def _operating_points(y, p, folds):
    positive = y == 1
    oracle, oof = {}, {}
    fitted = [_thresholds(p[positive & (folds != f)]) for f in range(FOLDS)]
    for target, tau in _thresholds(p[positive]).items():
        oracle[target] = {"tau": tau, **_classification(y, p >= tau)}
        taus = [thresholds[target] for thresholds in fitted]
        oof[target] = {"tau_by_fold": taus, **_classification(y, p >= np.asarray(taus)[folds])}
    return {"oracle": oracle, "oof": oof}


def _score_groups(y, p):
    order = np.argsort(-p, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(p[order])) + 1]
    return order, starts, y[order]


def _weighted_ranks(weights, order, starts, sorted_y):
    """One row per bootstrap draw. Include each tied score group all at once."""
    ordered = weights[:, order]
    total = np.add.reduceat(ordered, starts, axis=1)
    pos = np.add.reduceat(ordered * sorted_y, starts, axis=1)
    tp = pos.cumsum(axis=1)
    selected = total.cumsum(axis=1)
    n_pos = tp[:, -1]
    n_neg = selected[:, -1] - n_pos
    # Area of each ROC trapezoid, giving half credit for equal scores.
    auroc = ((total - pos) * (tp - 0.5 * pos)).sum(axis=1) / (n_pos * n_neg)
    # AP weights precision at a threshold by its incremental recall. Groups
    # with no sampled rows have zero weight, even if the denominator is zero.
    ap = (pos * tp / np.maximum(selected, 1)).sum(axis=1) / n_pos
    return auroc, ap


def _bootstrap(y, scores, conditions):
    """Reuse each row resample across both statistics and all four conditions."""
    rng = np.random.default_rng(SEED)
    n = len(y)
    groups = {name: _score_groups(y, p) for name, p in scores.items()}
    draws = {name: np.empty((2, REPLICATES)) for name in scores}
    done = rejected = 0
    while done < REPLICATES:
        batch = min(128, REPLICATES - done)
        ids = rng.integers(0, n, size=(batch, n))
        # A single bincount gives multinomial multiplicities per replicate.
        ids += n * np.arange(batch)[:, None]
        weights = np.bincount(ids.ravel(), minlength=batch * n).reshape(batch, n)
        n_pos = weights @ y
        valid = (n_pos > 0) & (n_pos < n)
        if not valid.all():
            weights = weights[valid]
            rejected += batch - len(weights)
        stop = done + len(weights)
        for name, group in groups.items():
            draws[name][:, done:stop] = _weighted_ranks(weights, *group)
        done = stop

    comparisons = {}
    for a, b in CONTRASTS:
        comparison = {}
        for metric, differences in zip(("auroc", "auprc"), draws[a] - draws[b], strict=True):
            lower, upper = _checked(np.percentile, differences, [2.5, 97.5], method="linear")
            comparison[metric] = {
                "delta": conditions[a][metric] - conditions[b][metric],
                "ci_95_lower": float(lower), "ci_95_upper": float(upper),
            }
        comparisons[f"{a}_vs_{b}"] = comparison
    return {
        "seed": SEED, "n_bootstrap": REPLICATES, "single_class_draws_replaced": rejected,
        "method": "Paired row draws via NumPy default_rng(seed).integers(0, n, size=(128, n)) "
                  "in batches of up to 128. Replace single-class draws. First minus second. "
                  "Linear 2.5th and 97.5th percentiles of the paired differences.",
        "comparisons": comparisons,
    }


def analyze(folder: Path, prefix="", bootstrap=True):
    """Analyze four aligned JSONL files. Enable bootstrap only for the ADE Qwen run."""
    folder = Path(folder)
    if any(c in prefix for c in "/\\:"):
        raise ValueError("Expected a filename prefix.")
    phee = "phee" in folder.name.lower() or "phee" in prefix.lower()
    inputs = {name: _read(folder / f"{prefix}{name}.jsonl") for name in CONDITIONS}
    y, _, _, flags = inputs["clean"]
    folds = _folds(y)
    masks = {key: np.asarray(values) for key, values in flags.items()}
    if phee:
        masks["indication_trap"] = y == 0
    conditions, scores = {}, {}
    for name, (labels, pred, p, subgroup_flags) in inputs.items():
        if not np.array_equal(labels, y) or subgroup_flags != flags:
            raise ValueError(f"Unpaired rows or subgroup labels for {name}")
        scores[name] = p
        conditions[name] = {
            "greedy": _classification(y, pred),
            "auroc": float(_checked(roc_auc_score, y, p)),
            "auprc": float(_checked(average_precision_score, y, p)),
            **_calibration(y, p), **_operating_points(y, p, folds),
            "subgroups": {k: _classification(y[mask], pred[mask]) for k, mask in masks.items()},
        }
    result = {
        "n": len(y), "positives": int(y.sum()), "negatives": int((y == 0).sum()),
        "fold_by_id": folds.tolist(),
        "methods": {
            "numpy": np.__version__, "scikit_learn": sklearn.__version__,
            "greedy": "Invalid answers count as errors. Undefined precision and F1 score zero. "
                      "Rates with absent true classes are null.",
            "auprc": "Average precision (non-interpolated)",
            "ece": "Positive-class ECE with 10 equal-width bins [a,b), last closed at 1.",
            "rule": "Predict positive for p_yes >= tau. Highest tau attaining target recall.",
            "oracle": "Fit and evaluate on the entire labeled evaluation set.",
            "oof": "StratifiedKFold(5, shuffle=True, random_state=42). Fit tau on the four "
                   "other folds. Pool held-out predictions. Achieved recall can miss target.",
            "subgroups": "Greedy predictions. PHEE indication traps are gold negatives. "
                         "Negation and speculation require explicit boolean annotations.",
        },
        "conditions": conditions,
        "bootstrap": _bootstrap(y, scores, conditions) if bootstrap else None,
    }
    (folder / f"{prefix}metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result
