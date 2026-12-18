"""Offline Phase B ADE analysis. Reads four fixed Phase A controls and selected new rows.

Run with --conditions followed by the actual new adapter names only. Never substitute
another filtered dataset for a missing oracle or synthesize a missing evaluation.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import binomtest
from sklearn import __version__ as sklearn_version
from sklearn.metrics import average_precision_score, roc_auc_score

if __package__:
    from . import metrics as phase_a
else:
    import metrics as phase_a


DATA = Path(__file__).resolve().parents[2] / "data"
UPGRADE = DATA / "upgrade_v2"
A_DIR = UPGRADE / "logits_four"
B_DIR = UPGRADE / "kaggle_phase_b"
TEST = DATA / "held_out_test.jsonl"
PRIOR = "prior_matched_noisy"
CAUSAL = "causal_evidence_verified"
CLEANLAB = "cleanlab_verified"
ASYM = "asymmetric_fn_noisy"
ORACLE = "asymmetric_fn_verified"
ASYM_FILTERS = ("asymmetric_fn_cleanlab", "asymmetric_fn_causal")
CANDIDATES = (PRIOR, CAUSAL, CLEANLAB, ASYM, ORACLE, *ASYM_FILTERS)
STAT_KEYS = ("f1", "auroc", "auprc")
SEED = 42
REPLICATES = 10_000


def check_selection(selected):
    names = tuple(selected)
    if not names or len(names) != len(set(names)) or set(names) - set(CANDIDATES):
        raise ValueError("Expected distinct Phase B names from " + ", ".join(CANDIDATES))
    return names


def plan(selected):
    """List the requested contrasts and explicitly identify unavailable conditions."""
    selected = check_selection(selected)
    names = set(phase_a.CONDITIONS).union(selected)
    controls = ("noisy", "random_control", PRIOR)
    pairs = [("verified", PRIOR)]
    pairs.extend((CAUSAL, other) for other in (*controls, CLEANLAB, "verified"))
    pairs.extend((CLEANLAB, other) for other in (*controls, "verified"))
    if any(name.startswith("asymmetric_fn_") for name in selected):
        pairs.extend([(ORACLE, ASYM), (ORACLE, "clean"), (ASYM, "clean")])
        for name in ASYM_FILTERS:
            if name in selected:
                pairs.extend([(name, ASYM), (name, "clean")])
    ready, skipped = [], {}
    for a, b in pairs:
        missing = [k for k in (a, b) if k not in names]
        if missing:
            skipped[f"{a}_vs_{b}"] = missing
        else:
            ready.append((a, b))
    return ready, skipped


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_inputs(selected):
    """Enforce pairing to the held-out file used for the archived Qwen logits."""
    names = check_selection(selected)
    reference = json.loads((A_DIR / "manifest.json").read_bytes())
    prior_audit = json.loads((A_DIR / "independent_audit.json").read_bytes())
    hashes = {TEST.name: digest(TEST)}
    if (hashes[TEST.name] != reference["inputs"]["verified"][TEST.name]
            or reference["synthetic_only"] or prior_audit["status"] != "passed"):
        raise ValueError("Missing or changed Phase A reference")
    labels = [json.loads(row)["label"] for row in TEST.read_bytes().splitlines()]
    if (len(labels) != 3135 or sum(labels) != 641 or
            any(type(x) is not int or x not in (0, 1) for x in labels)):
        raise ValueError("Unexpected held-out labels")
    y = np.asarray(labels, dtype=np.int8)
    scores, greedy = {}, {}
    for name in (*phase_a.CONDITIONS, *names):
        archived = name in phase_a.CONDITIONS
        path = (A_DIR if archived else B_DIR) / f"{name}.jsonl"
        hashes[path.name] = digest(path)
        if archived and hashes[path.name] != prior_audit["input_sha256"][path.name]:
            raise ValueError(f"Archived raw predictions changed for {name}")
        gold, answers, p_yes, flags = phase_a._read(path)
        if flags or not np.array_equal(y, gold):
            raise ValueError(f"Unpaired ADE rows for {name}")
        scores[name] = p_yes
        greedy[name] = answers
    return y, greedy, scores, hashes


def summarize(y, greedy, scores, selected, hashes):
    """Use the Phase A decision, calibration and cross-fitting functions unchanged."""
    folds = phase_a._folds(y)
    result = {}
    for name, p in scores.items():
        result[name] = {
            "greedy": phase_a._classification(y, greedy[name]),
            "auroc": float(phase_a._checked(roc_auc_score, y, p)),
            "auprc": float(phase_a._checked(average_precision_score, y, p)),
            **phase_a._calibration(y, p),
            **phase_a._operating_points(y, p, folds),
            "subgroups": {},
        }
    return {
        "n": len(y), "positives": int(y.sum()), "negatives": int((y == 0).sum()),
        "selected_conditions": list(selected), "input_sha256": hashes, "fold_by_id": folds.tolist(),
        "methods": {
            "numpy": np.__version__, "scikit_learn": sklearn_version, "scipy": scipy.__version__,
            "dataset": "ADE held-out sentences only. Phase A supplied the four controls.",
            "greedy": "Positive-class F1 uses decoded labels. Count invalid outputs as errors.",
            "auprc": "Average precision, non-interpolated.",
            "ece": "Ten equal-width positive-probability bins, left inclusive with 1 in bin ten.",
            "oracle": "Highest inclusive cutoff attaining target recall on the full labeled test set.",
            "oof": "Stratified five-fold split with shuffle and seed 42. Select each cutoff "
                   "on the four other folds. Pooled recall may fall below target.",
        },
        "conditions": result,
    }


def paired_draws(y, greedy, scores, replicates=REPLICATES):
    """One set of sampled row multiplicities per replicate across every statistic and model."""
    rng = np.random.default_rng(SEED)
    n = len(y)
    groups = {k: phase_a._score_groups(y, p) for k, p in scores.items()}
    # Invalid outputs count as false positives on negatives, false negatives on positives.
    # F1 = 2 TP / (2 TP + number of errors), also for draws that repeat the same row.
    counts = {k: np.column_stack(((y == 1) & (g == 1), y != g)).astype(np.int64)
              for k, g in greedy.items()}
    draws = {k: np.empty((3, replicates)) for k in scores}
    accepted = rejected = 0
    while accepted < replicates:
        batch = min(128, replicates - accepted)
        ids = rng.integers(0, n, size=(batch, n))
        ids += n * np.arange(batch)[:, None]
        weights = np.bincount(ids.ravel(), minlength=batch * n).reshape(batch, n)
        positives = weights @ y
        valid = (positives > 0) & (positives < n)
        if not valid.all():
            weights = weights[valid]
            rejected += batch - len(weights)
        stop = accepted + len(weights)
        for name, group in groups.items():
            true_pos, errors = (weights @ counts[name]).T
            draws[name][0, accepted:stop] = 2 * true_pos / (2 * true_pos + errors)
            draws[name][1:, accepted:stop] = phase_a._weighted_ranks(weights, *group)
        accepted = stop
    return draws, rejected


def mcnemar(y, first, second):
    ok1, ok2 = first == y, second == y
    n10 = int((ok1 & ~ok2).sum())
    n01 = int((~ok1 & ok2).sum())
    n = n10 + n01
    p = phase_a._checked(binomtest, n10, n, p=0.5, alternative="two-sided").pvalue if n else 1.0
    return {"first_only_correct": n10, "second_only_correct": n01, "p_value": float(p)}


def contrasts(y, greedy, scores, summary, replicates=REPLICATES):
    pairs, skipped = plan(summary["selected_conditions"])
    rows = summary["conditions"]
    draws, rejected = paired_draws(y, greedy, scores, replicates)
    out = {}
    for a, b in pairs:
        pair = {"mcnemar": mcnemar(y, greedy[a], greedy[b])}
        for metric, delta in zip(STAT_KEYS, draws[a] - draws[b], strict=True):
            lower, upper = phase_a._checked(np.percentile, delta, [2.5, 97.5], method="linear")
            key = "greedy" if metric == "f1" else None
            first, second = (rows[k][key] if key else rows[k] for k in (a, b))
            pair[metric] = {
                "delta": first[metric] - second[metric],
                "ci_95_lower": float(lower), "ci_95_upper": float(upper),
            }
        out[f"{a}_vs_{b}"] = pair
    return {
        "seed": SEED, "n_bootstrap": replicates, "single_class_draws_replaced": rejected,
        "method": "First minus second. Shared sentence resamples with replacement using "
                  "NumPy default_rng and linear percentile intervals (2.5%, 97.5%). "
                  "Resample single-class draws. McNemar uses the exact two-sided binomial "
                  "test on discordant greedy correctness. No multiplicity adjustment. "
                  "Skipped contrasts list missing adapters.",
        "comparisons": out, "skipped": skipped,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conditions", nargs="+", required=True, choices=CANDIDATES)
    selected = check_selection(parser.parse_args().conditions)
    y, greedy, scores, hashes = load_inputs(selected)
    summary = summarize(y, greedy, scores, selected, hashes)
    result = contrasts(y, greedy, scores, summary)
    outputs = {
        B_DIR / filename: (json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf8")
        for filename, data in [("metrics.json", summary), ("comparisons.json", result)]
    }
    for path, content in outputs.items():
        if path.exists() and path.read_bytes() != content:
            raise FileExistsError(f"Refusing to replace different results in {path}")
    for path, content in outputs.items():
        if not path.exists():
            with path.open("xb") as out:
                out.write(content)
        print(path, digest(path))
    print(len(y), "paired ADE rows,", len(result["comparisons"]), "completed contrasts,",
          len(result["skipped"]), "unavailable. Independent audit pending.")


if __name__ == "__main__":
    main()
