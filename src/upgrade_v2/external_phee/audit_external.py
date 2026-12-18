"""Independent offline audit of the PHEE outputs. Never imports the scoring script."""
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from statistics import quantiles
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import audit_metrics as audit_a
import phase_b_audit as audit_b
from phase_b_audit import compare, require

ROOT = HERE.parents[2] / "data" / "upgrade_v2" / "external_phee_github"
NAMES = ("clean", "noisy", "random_control", "verified", "prior_matched_noisy",
         "cleanlab_verified", "asymmetric_fn_noisy", "asymmetric_fn_cleanlab")


def compare_pairs(y, scored, scores, repeats=10_000):
    """Bootstrap by indexing the individual paired rows, independently of weighted ranks."""
    require(set(y) == {0, 1} and repeats > 1, "Both labels and multiple paired draws required")
    pairs = [("cleanlab_verified", key) for key in
             ("noisy", "random_control", "prior_matched_noisy", "verified", "clean")]
    pairs.append(("asymmetric_fn_cleanlab", "asymmetric_fn_noisy"))
    rng = np.random.default_rng(42)
    draws = {k: np.empty((repeats, 3)) for k in NAMES}
    rejected = 0

    def estimate(name, pos, neg):
        tp = int(np.count_nonzero(scored[name][pos]))
        fp = int(np.count_nonzero(scored[name][neg]))
        return 2 * tp / (len(pos) + tp + fp), *audit_a._ranks(scores[name][pos], scores[name][neg])

    for j in range(repeats):
        while True:
            sample = rng.integers(len(y), size=len(y))
            positive = y[sample] == 1
            if positive.any() and not positive.all():
                break
            rejected += 1
        pos, neg = sample[positive], sample[~positive]
        for name in NAMES:
            draws[name][j] = estimate(name, pos, neg)
    observed = {k: estimate(k, np.flatnonzero(y), np.flatnonzero(y == 0)) for k in NAMES}
    results = {}
    for a, b in pairs:
        row = {"mcnemar": audit_b.exact_mcnemar(scored[a] == y, scored[b] == y)}
        for i, metric in enumerate(("f1", "auroc", "auprc")):
            limits = quantiles((draws[a][:, i] - draws[b][:, i]).tolist(), n=40, method="inclusive")
            row[metric] = dict(delta=observed[a][i] - observed[b][i],
                               ci_95_lower=limits[0], ci_95_upper=limits[-1])
        results[f"{a}_vs_{b}"] = row
    return dict(seed=42, n_bootstrap=repeats, single_class_draws_replaced=rejected, comparisons=results)


def check_job(manifest, raw_manifest, source):
    require(sorted(manifest["conditions"]) == sorted(raw_manifest["conditions"]) == sorted(NAMES),
            "Expected exactly the eight Qwen adapters")
    require(manifest["test_rows"] == raw_manifest["test_rows"] == len(source)
            and raw_manifest["finished"] and "T4" in raw_manifest["gpu"]
            and raw_manifest["label_access"] is False and raw_manifest["synthetic_only"] is False,
            "External completion, hardware or zero-shot status mismatch")
    blind = b"".join((json.dumps({"id": r["id"], "text": r["text"]}, ensure_ascii=False) + "\n")
                     .encode("utf8") for r in source)
    require(hashlib.sha256(blind).hexdigest() == raw_manifest["blind_sha256"] == manifest["blind_sha256"],
            "Unlabeled PHEE input identifiers or text changed")
    expected = {}
    for folder in ("logits_four", "kaggle_phase_b"):
        original = json.loads((ROOT.parent / folder / "manifest.json").read_bytes())
        for key in ("model", "revision", "batch_size", "dtype", "prompt_mode",
                    "prompt_template", "generation", "enable_thinking"):
            require(raw_manifest[key] == manifest[key] == original[key], f"Changed inference setting {key}")
        for key, h in original["loaded_adapter_sha256"].items():
            expected["noisy" if key == "baseline" else key] = h
    require(len(set(expected.values())) == 8 and set(expected) == set(NAMES)
            and manifest["loaded_adapter_sha256"] == raw_manifest["loaded_adapter_sha256"] == expected,
            "Wrong or repeated FP16 weight fingerprint")
    require(all(raw_manifest["cuda_allocated_after_unload"][k] >= 0 for k in NAMES),
            "Missing unload records")


def audit(root=ROOT):
    root = Path(root)
    kg = root / "kaggle"
    hashes = {}

    def read(p):
        data = p.read_bytes()
        hashes[p.relative_to(root).as_posix()] = hashlib.sha256(data).hexdigest()
        return data

    gold = list(map(json.loads, read(root / "evaluation.jsonl").splitlines()))
    require(all(type(r["id"]) is int and r["id"] == i and type(r["label"]) is int
                and isinstance(r["text"], str) and r["text"].strip() for i,r in enumerate(gold)),
            "Gold identifiers, labels or input text invalid")
    y = np.array([r["label"] for r in gold])
    require(set(y) == {0, 1}, "External test set must include both binary labels")
    masks = {"indication_trap": y == 0}
    for flag in ("negated", "speculative"):
        require(all(type(r.get(flag)) is bool for r in gold), "Invalid subgroup field " + flag)
        masks[flag] = np.array([r[flag] for r in gold])

    manifest = json.loads(read(kg / "manifest.json"))
    remote = json.loads(read(kg / "raw" / "manifest.json"))
    require(hashes["evaluation.jsonl"] == manifest["test_sha256"], "Evaluation file changed")
    check_job(manifest, remote, gold)
    rows_by_model, scores, scored, signals = {}, {}, {}, {}
    for name in NAMES:
        filename = name + ".jsonl"
        paired = list(map(json.loads, read(kg / filename).splitlines()))
        raw = list(map(json.loads, read(kg / "raw" / filename).splitlines()))
        require(hashes["kaggle/raw/" + filename] == remote["outputs"][filename] ==
                manifest["raw_outputs"][filename] and
                hashes["kaggle/" + filename] == manifest["outputs"][filename],
                name + " raw or joined prediction digest mismatch")
        require(len(paired) == len(raw) == len(y) and all(
            before["gold"] is None and not ({"negated", "speculative"} & before.keys())
            and dict(before, gold=int(y[i]), negated=gold[i]["negated"],
                     speculative=gold[i]["speculative"]) == after
            and all(after[f] is gold[i][f] for f in ("negated", "speculative"))
            for i, (before, after) in enumerate(zip(raw, paired, strict=True))),
            name + " gold join changed model outputs")
        pred, p, other = audit_b.verify_rows(name, paired, y)
        mass = [s["raw_yes_no_mass"] for s in paired]
        signals[name] = dict(mass_min=min(mass), mass_max=max(mass), mass_mean=math.fsum(mass)/len(y),
                             first_other=other, token_ids={"Yes":9175, "No":2665, " Yes":7179, " No":2233})
        scores[name] = p
        scored[name] = np.array([1 - int(label) if a is None else a for label, a in zip(y, pred, strict=True)])
        auroc, ap = audit_a._ranks(p[y == 1], p[y == 0])
        rows_by_model[name] = dict(
            greedy=audit_a._confusion(y, pred), auroc=auroc, auprc=ap, **audit_a._calibration(y, p),
            subgroups={k:audit_a._confusion(y[mask], pred[mask]) for k, mask in masks.items()})
        trap_fp = np.count_nonzero(scored[name][y == 0])
        require(math.isclose(trap_fp / np.count_nonzero(y == 0),
                             rows_by_model[name]["subgroups"]["indication_trap"]["fpr"], abs_tol=1e-12),
                "Therapeutic-indication FPR mismatch")
    errors = []
    compare(signals, manifest["mass_checks"], errors, "manifest.mass_checks")
    compare(signals, remote["mass_checks"], errors, "remote.mass_checks")
    inputs = {k:v for k,v in hashes.items() if not k.startswith("kaggle/raw/")}
    read(root / "dataset_manifest.json")
    require(hashes["dataset_manifest.json"] == manifest["dataset_manifest_sha256"],
            "Dataset manifest changed")
    expected = dict(n=len(y), positives=int(y.sum()), negatives=int(len(y)-y.sum()),
                    conditions=rows_by_model, input_sha256=inputs)
    reported = json.loads(read(root / "metrics.json"))
    reported.pop("methods")
    compare(expected, reported, errors, "metrics")
    pairs = json.loads(read(root / "comparisons.json"))
    pairs.pop("method")
    compare(compare_pairs(y, scored, scores), pairs, errors, "comparisons")
    return dict(status="passed", audited_at=datetime.now().astimezone().isoformat(),
                n=len(y), n_predictions=len(y)*len(NAMES), n_bootstrap=10_000, seed=42,
                comparisons_checked=list(pairs["comparisons"]), input_sha256=hashes,
                checked_numeric_values=len(errors), max_absolute_error=float(max(errors)),
                absolute_tolerance=audit_b.TOLERANCE, p_value_relative_tolerance=audit_b.TOLERANCE,
                methods=["Reparse all answers and rebuild probabilities and raw label mass from logits.",
                         "Check all eight loaded fingerprints against the original two inference manifests.",
                         "Compare blind and labeled rows with the evaluation data and SHA-256 receipts.",
                         "Rebuild calibration and confusion counts, including all therapeutic-indication negatives.",
                         "Rank individual resampled positives and negatives with tie handling and inclusive quantiles.",
                         "Recalculate two-sided McNemar p-values by binomial coefficient sums."])


if __name__ == "__main__":
    result = audit()
    target = ROOT / "independent_audit.json"
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(target)
    print(target, result["status"], result["checked_numeric_values"], "numeric entries")
