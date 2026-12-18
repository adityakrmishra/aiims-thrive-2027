"""Offline ADE Phase B score audit from logits and raw answers. Never invokes training.

Only imports the independent Phase A audit helpers, not the scoring pipeline.
The caller separately verifies the adapter archives and Kaggle download receipts.
"""
import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import quantiles

import numpy as np
from sklearn.model_selection import StratifiedKFold

if __package__:
    from . import audit_metrics as independent
else:
    import audit_metrics as independent


DATA = Path(__file__).resolve().parents[2] / "data"
UPGRADE = DATA / "upgrade_v2"
DEST = UPGRADE / "kaggle_phase_b"
TEST_SHA256 = "a974e2868d9f1077b6b5e30f90b64a03a4bcab41c313977e18b81fb02335f1ae"
REFERENCE = ("clean", "noisy", "random_control", "verified")
NEW = ("prior_matched_noisy", "cleanlab_verified", "causal_evidence_verified",
       "asymmetric_fn_noisy", "asymmetric_fn_cleanlab", "asymmetric_fn_causal",
       "asymmetric_fn_verified")
REPLICATES = 10_000
TOLERANCE = 1e-12


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def parse(raw):
    """Independent counterpart of the v4 first-word parser, including ambiguity."""
    words = re.findall(r"\w+", raw.lower())
    if not raw.strip():
        return None, "empty"
    if {"yes", "no"}.issubset(words):
        return None, "ambiguous_both"
    if words and words[0] in {"yes", "no"}:
        return int(words[0] == "yes"), "valid_" + words[0]
    return None, "unrecognized"


def verify_rows(name, rows, y):
    require(len(rows) == len(y), f"{name} incomplete prediction count")
    pred = []
    scores = []
    other = 0
    for i, r in enumerate(rows):
        where = f"{name} row {i}"
        require(type(r["id"]) is int and r["id"] == i and type(r["gold"]) is int
                and r["gold"] == y[i], where + " unpaired ID or gold label")
        require(isinstance(r["raw"], str), where + " missing decoded text")
        label, status = parse(r["raw"])
        require((r["greedy_pred"] is None or type(r["greedy_pred"]) is int)
                and (label, status) == (r["greedy_pred"], r["parse_status"]),
                where + " raw answer disagreement")
        token = r["first_token"]
        require(type(token) is int and token >= 0, where + " invalid token ID")
        fields = ("yes_logit", "no_logit", "log_z", "p_yes", "raw_yes_no_mass", "logit_margin")
        require(all(type(r[k]) in (int, float) and math.isfinite(r[k]) for k in fields),
                where + " invalid numeric field")
        yes, no, z, p, mass, margin = (r[k] for k in fields)
        require(0 <= p <= 1 and 0 < mass <= 1 + TOLERANCE and z >= max(yes, no) - TOLERANCE,
                where + " invalid probability or normalizer")
        a, b = math.exp(yes - z), math.exp(no - z)
        require(math.isclose(margin, yes - no, rel_tol=0, abs_tol=TOLERANCE)
                and math.isclose(mass, a + b, rel_tol=2e-12, abs_tol=0)
                and math.isclose(p, a / (a + b), rel_tol=0, abs_tol=TOLERANCE),
                where + " logit reconstruction mismatch")
        if token in (9175, 2665):
            # In a tie greedy argmax chooses No, the lower token ID.
            require(token == (9175 if yes > no else 2665), where + " non-greedy token")
            require(r["raw"].startswith("Yes" if token == 9175 else "No"),
                    where + " token/decoded-text mismatch")
        else:
            # A different greedy token must have at least the larger label's mass.
            require(1 - mass + TOLERANCE >= max(a, b), where + " impossible non-label token")
            other += 1
        pred.append(label)
        scores.append(p)
    return np.array(pred, dtype=object), np.array(scores), other


def contrasts(selected):
    pairs = [("verified", "prior_matched_noisy")]
    for a in ("causal_evidence_verified", "cleanlab_verified"):
        for b in ("noisy", "random_control", "prior_matched_noisy", "cleanlab_verified", "verified"):
            if a != b:
                pairs.append((a, b))
    if any(s.startswith("asymmetric_fn_") for s in selected):
        pairs.append(("asymmetric_fn_noisy", "clean"))
        for a in ("asymmetric_fn_verified", "asymmetric_fn_cleanlab", "asymmetric_fn_causal"):
            if a.endswith("_verified") or a in selected:
                pairs.extend([(a, "asymmetric_fn_noisy"), (a, "clean")])
    available = set(selected) | set(REFERENCE)
    skipped = {f"{a}_vs_{b}": [n for n in (a, b) if n not in available]
               for a, b in pairs if a not in available or b not in available}
    return [(a, b) for a, b in pairs if {a, b} <= available], skipped


def exact_mcnemar(first, second):
    """Two-sided Binomial(n, 1/2) via integer sums, even for zero discordances."""
    a = int(np.count_nonzero(first & ~second))
    b = int(np.count_nonzero(second & ~first))
    n = a + b
    numerator = 2 * sum(math.comb(n, k) for k in range(min(a, b) + 1))
    return dict(first_only_correct=a, second_only_correct=b, p_value=min(1.0, numerator / (1 << n)))


def compare_pairs(y, scored, scores, selected, repeats=REPLICATES):
    pairs, skipped = contrasts(selected)
    rng = np.random.default_rng(42)
    names = {k for pair in pairs for k in pair}
    draws = {name: np.empty((repeats, 3)) for name in names}
    replaced = 0

    def stats(name, positives, negatives):
        tp = int(np.count_nonzero(scored[name][positives]))
        fp = int(np.count_nonzero(scored[name][negatives]))
        f1 = 2 * tp / (len(positives) + tp + fp)
        p = scores[name]
        return f1, *independent._ranks(p[positives], p[negatives])

    # Draw actual sentence indices independently, not frequency weights.
    for j in range(repeats):
        while True:
            ids = rng.integers(len(y), size=len(y))
            positive = y[ids] == 1
            if positive.any() and not positive.all():
                break
            replaced += 1
        pos, neg = ids[positive], ids[~positive]
        for name in names:
            draws[name][j] = stats(name, pos, neg)
    observed = {k: stats(k, np.flatnonzero(y == 1), np.flatnonzero(y == 0)) for k in names}
    comparisons = {}
    for a, b in pairs:
        entry = {"mcnemar": exact_mcnemar(scored[a] == y, scored[b] == y)}
        for j, metric in enumerate(("f1", "auroc", "auprc")):
            cuts = quantiles((draws[a][:, j] - draws[b][:, j]).tolist(), n=40, method="inclusive")
            entry[metric] = dict(delta=observed[a][j] - observed[b][j],
                                 ci_95_lower=cuts[0], ci_95_upper=cuts[-1])
        comparisons[f"{a}_vs_{b}"] = entry
    return dict(seed=42, n_bootstrap=repeats, single_class_draws_replaced=replaced,
                comparisons=comparisons, skipped=skipped)


def compare(expected, actual, errors, path):
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and expected.keys() == actual.keys(),
                f"{path} missing or unexpected fields")
        for key, value in expected.items():
            compare(value, actual[key], errors, f"{path}.{key}")
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), path + " list length")
        for i, (x, y) in enumerate(zip(expected, actual)):
            compare(x, y, errors, f"{path}[{i}]")
    elif isinstance(expected, (float, np.floating)):
        # Tiny p-values must never silently pass as zero. Inclusive cutoffs must be exact.
        relative = path.endswith(".p_value")
        exact = path.endswith(".tau") or ".tau_by_fold[" in path
        require(type(actual) in (float, int) and math.isfinite(actual) and
                math.isclose(expected, actual, rel_tol=TOLERANCE if relative else 0,
                             abs_tol=0 if relative or exact else TOLERANCE),
                f"{path} expected {expected}, received {actual}")
        errors.append(abs(expected - actual))
    else:
        require(type(actual) is type(expected) and expected == actual,
                f"{path} expected {expected}, received {actual}")
        if type(actual) is int:
            errors.append(0)


def check_manifests(original, manifest, selected, hashes, signals, errors):
    for field in ("model", "revision", "prompt_mode", "batch_size", "dtype", "generation",
                  "prompt_template", "enable_thinking"):
        require(original[field] == manifest[field], "Phase A setting changed: " + field)
    require(manifest["conditions"] == selected and manifest["finished"] and
            "T4" in manifest["gpu"] and manifest["synthetic_only"] is False and
            manifest["test_sha256"] == TEST_SHA256 and manifest["test_rows"] == 3135,
            "Phase B conditions, GPU or test input changed")
    old = original["loaded_adapter_sha256"]
    loaded = manifest["loaded_adapter_sha256"]
    require(set(loaded) == set(selected) and
            len(set(old.values()).union(loaded.values())) == len(REFERENCE) + len(selected),
            "Adapter fingerprint reuse")
    expected = {k + ".jsonl": hashes[k + ".jsonl"] for k in selected}
    require(manifest["outputs"] == expected, "Phase B raw download digests differ")
    compare({k: signals[k] for k in selected}, manifest["mass_checks"], errors, "manifest.mass_checks")
    compare({k: signals[k] for k in REFERENCE}, original["mass_checks"], errors, "reference.mass_checks")


def audit(selected):
    selected = list(selected)
    require(selected and len(set(selected)) == len(selected) and set(selected) <= set(NEW),
            "Expected one or more distinct Phase B condition names")
    hashes = {}

    def read(path):
        raw = path.read_bytes()
        hashes[path.name] = hashlib.sha256(raw).hexdigest()
        return raw

    archive = json.loads((UPGRADE / "handoff_checks.json").read_bytes())["jobs"]["logits"]["files"]
    gold = [json.loads(r) for r in read(DATA / "held_out_test.jsonl").splitlines()]
    require(hashes["held_out_test.jsonl"] == TEST_SHA256, "Held-out test bytes differ from v4")
    y = np.array([r["label"] for r in gold])
    require(len(y) == 3135 and np.sum(y == 1) == 641 and np.sum(y == 0) == 2494,
            "Held-out class counts")
    cv = independent._call(StratifiedKFold, 5, shuffle=True, random_state=42)
    splits = list(independent._call(cv.split, np.arange(len(y)), y))
    folds = np.empty(len(y), dtype=int)
    for k, (_, held) in enumerate(splits):
        folds[held] = k

    conditions, scored, scores, other, signals = {}, {}, {}, {}, {}
    for name in [*REFERENCE, *selected]:
        base = UPGRADE / "logits_four" if name in REFERENCE else DEST
        path = base / (name + ".jsonl")
        rows = [json.loads(line) for line in read(path).splitlines()]
        if name in REFERENCE:
            require(archive[path.name] == hashes[path.name], name + " archived prediction hash changed")
        pred, p, other[name] = verify_rows(name, rows, y)
        mass = [float(row["raw_yes_no_mass"]) for row in rows]
        signals[name] = dict(mass_min=min(mass), mass_max=max(mass),
                             mass_mean=math.fsum(mass) / len(mass), first_other=other[name],
                             token_ids={"Yes": 9175, "No": 2665, " Yes": 7179, " No": 2233})
        scores[name] = p
        scored[name] = np.array([1 - int(label) if x is None else x
                                 for x, label in zip(pred, y, strict=True)])
        auc, ap = independent._ranks(p[y == 1], p[y == 0])
        conditions[name] = dict(greedy=independent._confusion(y, pred), auroc=auc, auprc=ap,
                                **independent._calibration(y, p),
                                **independent._operating_points(y, p, splits), subgroups={})

    expected = dict(n=len(y), positives=int(y.sum()), negatives=int((y == 0).sum()),
                    fold_by_id=folds.tolist(), selected_conditions=selected,
                    input_sha256=hashes.copy(), conditions=conditions)
    errors = []
    original = (UPGRADE / "logits_four" / "manifest.json").read_bytes()
    require(hashlib.sha256(original).hexdigest() == archive["manifest.json"], "Phase A manifest changed")
    check_manifests(json.loads(original), json.loads(read(DEST / "manifest.json")), selected,
                    hashes, signals, errors)
    recorded = json.loads(read(DEST / "metrics.json"))
    recorded.pop("methods")  # Explanatory prose and library versions only.
    compare(expected, recorded, errors, "metrics")
    paired = json.loads(read(DEST / "comparisons.json"))
    paired.pop("method")
    compare(compare_pairs(y, scored, scores, selected), paired, errors, "comparisons")
    return dict(status="passed", audited_at=datetime.now().astimezone().isoformat(),
                selected_conditions=selected, n=len(y), n_predictions=len(conditions) * len(y),
                n_bootstrap=REPLICATES, seed=42, comparisons_checked=list(paired["comparisons"]),
                skipped=paired["skipped"], non_label_first_tokens=other, input_sha256=hashes,
                checked_numeric_values=len(errors), max_absolute_error=float(max(errors)),
                absolute_tolerance=TOLERANCE, p_value_relative_tolerance=TOLERANCE,
                methods=["Independent decoded answer parse and first-token logit reconstruction",
                         "Exact threshold replay and scikit-learn classification metrics",
                         "Mann-Whitney AUROC and precision at tied positive ranks",
                         "Paired sentence index resampling with inclusive percentile intervals",
                         "Exact McNemar test using integer binomial coefficients"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conditions", nargs="+", required=True, choices=NEW)
    result = audit(parser.parse_args().conditions)
    path = DEST / "independent_audit.json"
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    temp.replace(path)
    print(path, result["status"], result["checked_numeric_values"], "numeric fields")
