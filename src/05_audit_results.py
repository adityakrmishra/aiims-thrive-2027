"""Offline verification of the original pair or the four-condition Kaggle outputs.

Rebuild metrics from raw strings and the original ordered JSONL. Independent
counting and exact integer binomial tails avoid reusing the scoring functions.
"""
import argparse
import hashlib
import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "kaggle_evaluation"
TEST = DATA / "held_out_test.jsonl"
TEST_SHA = "a974e2868d9f1077b6b5e30f90b64a03a4bcab41c313977e18b81fb02335f1ae"
PAIR = ("baseline", "verified")
COMPARISONS = {
    # Each pair is (candidate, reference). "baseline" is the noisy condition.
    "verified_vs_noisy": ("verified", "baseline"),
    "verified_vs_random_control": ("verified", "random_control"),
    "verified_vs_clean": ("verified", "clean"),
    "random_control_vs_noisy": ("random_control", "baseline"),
    "clean_vs_noisy": ("clean", "baseline"),
}
# Independently downloaded twice, as recorded in audit/kaggle_v2/retrieval.json.
# Pin these here so changes to the archived files and a local report cannot cancel out.
ORIGINAL_FILES = {
    "run_manifest.json": "104e57485f0215e351a4ad1553b55256ef7a94e645a929358b2edb497cbb2ec0",
    "baseline_raw.json": "ed62c2def28fb86ecc87fe34f6ea5ca8ce9280ff406e9b0ca388d90e7c7fce25",
    "verified_raw.json": "12676f70cfea8d7a95d33106a270936ab9dcbf09c62ef7b2d919261868db9d45",
    "eval_predictions.jsonl": "d21e1a31397123e38ab561838ca993692c98da36de304491f230184712c67cad",
    "final_results.json": "46df9b0401f69526c1206c9369cf4611701e1c158005a0f1c78d857ace47462c",
}
# The original manifest recorded chat mode but the exact template is in the archived script.
ORIGINAL_PROMPT = (
    "Does the following sentence from a medical case report describe a "
    "drug-related adverse event? Answer with exactly one word: Yes or No.\n\n"
    "Sentence: {text}"
)
REPLICATES, SEED = 10000, 42


def require(flag, label):
    if not flag:
        raise ValueError("Audit failed: " + label)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    return [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()]


def close(x, y, label):
    # A fixed absolute tolerance could accept zero in place of a small exact p.
    require(type(y) is float and math.isclose(x, y, rel_tol=1e-12), label)


def check_fields(expected, actual, label):
    """Check the complete record, distinguishing booleans, counts and real numbers."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and expected.keys() == actual.keys(), label + " fields")
        for key, value in expected.items():
            check_fields(value, actual[key], f"{label}.{key}")
    elif isinstance(expected, float):
        close(expected, actual, label)
    else:
        require(type(expected) is type(actual) and expected == actual, label)


def counts(truth, answers):
    pairs = Counter(zip(truth, answers, strict=True))
    tn, fp, fn, tp = (pairs[i, j] for i in (0, 1) for j in (0, 1))
    recall = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    return {"confusion_matrix": dict(tn=tn, fp=fp, fn=fn, tp=tp),
            "f1": 2 * tp / max(2 * tp + fp + fn, 1),
            "accuracy": (tp + tn) / max(len(truth), 1),
            "precision": tp / max(tp + fp, 1), "recall": recall, "specificity": spec,
            "balanced_accuracy": (recall + spec) / 2}


def parse_answer(output):
    """Apply the frozen first-token rule independently of the evaluator."""
    if not output.strip():
        return None, "empty"
    words = re.findall(r"\w+", output.lower())
    if {"yes", "no"} <= set(words):
        return None, "ambiguous_both"
    if words and words[0] in ("yes", "no"):
        return int(words[0] == "yes"), "valid_" + words[0]
    return None, "unrecognized"


def check_rows(name, test, rows, raw, summary):
    require(isinstance(raw, list) and len(raw) == len(rows) == len(test),
            name + " raw answer count")
    invalid = Counter()
    answers, valid_gold, valid_answers = [], [], []
    for i, (item, audit, output) in enumerate(zip(test, rows, raw, strict=True)):
        truth = item["label"]
        require(type(audit["index"]) is int and type(audit["true_label"]) is int and
                (i, item["text"], truth) == (audit["index"], audit["text"], audit["true_label"]),
                f"test order or label at {i}")
        require(isinstance(output, str), f"{name} raw output at {i}")
        pred, status = parse_answer(output)
        if pred is None:
            invalid[str(truth)] += 1
        else:
            valid_gold.append(truth)
            valid_answers.append(pred)
        scored = 1 - truth if pred is None else pred
        check_fields({"raw_output": output, "parsed_pred": pred, "parse_status": status,
                      "conservative_eval_pred": scored}, audit[name], f"{name} row {i}")
        answers.append(scored)
    stats = counts([r["label"] for r in test], answers)
    stats.update(total=len(test), valid_count=len(valid_answers), invalid_count=sum(invalid.values()),
                 invalid_rate=sum(invalid.values()) / max(len(test), 1),
                 invalid_by_true_label={k: invalid[k] for k in ("0", "1")},
                 valid_only_diagnostic={"count": len(valid_answers), **counts(valid_gold, valid_answers)})
    check_fields(stats, summary, name)
    return answers


def bootstrap_scores(y, predictions):
    """Observed F1 at index 0, followed by 10,000 row-paired replicates per model."""
    y = np.asarray(y, dtype=np.int8)
    arrays = {key: np.asarray(values, dtype=np.int8) for key, values in predictions.items()}
    require(y.ndim == 1 and y.size and all(a.shape == y.shape for a in arrays.values()),
            "bootstrap pairing")

    def f1(gold, pred):
        # Twice the intersection size divided by the sum of the positive counts.
        return 2 * (gold * pred).sum(axis=-1) / np.maximum(1, (gold + pred).sum(axis=-1))

    scores = {key: np.empty(REPLICATES + 1) for key in arrays}
    for key, pred in arrays.items():
        scores[key][0] = f1(y, pred)
    rng = np.random.default_rng(SEED)
    for start in range(1, REPLICATES + 1, 100):
        stop = min(start + 100, REPLICATES + 1)
        ids = rng.integers(0, len(y), size=(stop - start, len(y)))
        gold = y[ids]
        for key, pred in arrays.items():
            scores[key][start:stop] = f1(gold, pred[ids])
    return scores


def paired_statistics(y, reference, candidate, differences):
    correct_a = np.asarray(reference) == y
    correct_b = np.asarray(candidate) == y
    n01 = int((~correct_a & correct_b).sum())
    n10 = int((correct_a & ~correct_b).sum())
    total = n01 + n10
    numer = 2 * sum(math.comb(total, k) for k in range(min(n01, n10) + 1))
    exact = min(numer / (1 << total), 1.0)
    deltas = differences[1:]
    low, high = np.quantile(deltas, [0.025, 0.975])
    return {
        "both_correct": int((correct_a & correct_b).sum()),
        "both_wrong": int((~correct_a & ~correct_b).sum()),
        "reference_only_correct": n10, "candidate_only_correct": n01, "mcnemar_p": exact,
        "n_bootstrap": len(deltas), "seed": SEED, "delta_f1": float(differences[0]),
        "bootstrap_mean_delta_f1": float(np.mean(deltas)),
        "bootstrap_std_delta_f1": float(np.std(deltas, ddof=1)),
        "ci_95_lower": float(low), "ci_95_upper": float(high),
    }


def paired_audit(y, a, b, summary, *, scores=None):
    if scores is None:
        scores = bootstrap_scores(y, {"baseline": a, "verified": b})
    stats = paired_statistics(y, a, b, scores["verified"] - scores["baseline"])
    check_fields({
        "both_correct": stats["both_correct"], "both_wrong": stats["both_wrong"],
        "baseline_wrong_verified_right_n01": stats["candidate_only_correct"],
        "baseline_right_verified_wrong_n10": stats["reference_only_correct"],
        "exact_two_sided_p_value": stats["mcnemar_p"],
    }, summary["mcnemar"], "McNemar")
    boot = {key: stats[key] for key in ("n_bootstrap", "seed", "bootstrap_mean_delta_f1",
                                        "bootstrap_std_delta_f1", "ci_95_lower", "ci_95_upper")}
    boot["observed_delta_f1"] = stats["delta_f1"]
    check_fields(boot, summary["paired_bootstrap_f1_diff"], "paired bootstrap")
    return {"baseline_only_correct": stats["reference_only_correct"],
            "verified_only_correct": stats["candidate_only_correct"], "exact_p": stats["mcnemar_p"],
            "replicates": stats["n_bootstrap"], "interval": [stats["ci_95_lower"], stats["ci_95_upper"]]}


def comparison_audit(y, predictions, parsed, summary, *, scores=None):
    """Check every candidate-minus-reference contrast, including parsed answer direction."""
    if scores is None:
        scores = bootstrap_scores(y, predictions)
    comparisons = {}
    for key, (candidate, reference) in COMPARISONS.items():
        stats = paired_statistics(y, predictions[reference], predictions[candidate],
                                  scores[candidate] - scores[reference])
        result = {k: stats[k] for k in ("delta_f1", "ci_95_lower", "ci_95_upper", "n_bootstrap",
                                       "seed", "mcnemar_p", "reference_only_correct",
                                       "candidate_only_correct")}
        transitions = Counter(zip(parsed[reference], parsed[candidate], strict=True))
        require(sum(transitions.values()) == len(y), key + " answer count")
        result.update(yes_to_no=transitions[1, 0], no_to_yes=transitions[0, 1],
                      invalid_pairs=sum(n for pair, n in transitions.items() if None in pair))
        comparisons[key] = result
    check_fields(comparisons, summary.get("comparisons"), "comparisons")
    return comparisons


def fp16_sha256(path):
    """Reconstruct the loaded LoRA digest from the verified F32 safetensors export."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        header_size = int.from_bytes(stream.read(8), "little")
        tensors = json.loads(stream.read(header_size))
        tensors.pop("__metadata__", None)
        # verify_checkpoints already checked the tensor layout and every archive member.
        for name, spec in sorted(tensors.items()):
            start, stop = spec["data_offsets"]
            stream.seek(8 + header_size + start)
            weights = np.frombuffer(stream.read(stop - start), dtype="<f4").astype("<f2")
            require(np.isfinite(weights).all(), f"nonfinite FP16 tensor {path} {name}")
            digest.update(name.encode("utf-8") + b"\0")
            digest.update(weights.tobytes())
    return digest.hexdigest()


def checked_outputs(folder, test, names, summary):
    rows = lines(folder / "eval_predictions.jsonl")
    require(len(rows) == len(test) == summary["n_test"], "row count")
    fields = {"index", "text", "true_label", *names}
    require(all(row.keys() == fields for row in rows), "prediction row fields")
    predictions = {}
    for name in names:
        raw = read(folder / (name + "_raw.json"))
        predictions[name] = check_rows(name, test, rows, raw, summary[name])
    return rows, predictions


def original_pair(test, manifest):
    """Authenticate the archived pair and rescore it without writing to its directory."""
    for filename, digest in ORIGINAL_FILES.items():
        require(sha(OUT / filename) == digest, "original " + filename)
    original = read(OUT / "run_manifest.json")
    require(original["inputs"] == {key: manifest["inputs"][key] for key in PAIR},
            "original pair inputs")
    for key in ("model", "revision", "batch_size", "prompt_mode", "generation", "dtype"):
        check_fields(original[key], manifest[key], "original " + key)
    require(manifest["prompt_template"] == ORIGINAL_PROMPT and manifest["enable_thinking"] is False,
            "original non-thinking chat prompt")
    summary = read(OUT / "final_results.json")
    rows, predictions = checked_outputs(OUT, test, PAIR, summary)
    paired_audit([row["label"] for row in test], predictions["baseline"], predictions["verified"], summary)
    return rows


def answer_changes(name, archived_rows, current_rows):
    """Compare checked rows in original-to-current order, preserving each mismatch."""
    changes = dict(changed_raw=0, changed_parsed=0, changed_eval=0, yes_to_no=0, no_to_yes=0,
                   valid_to_invalid=0, invalid_to_valid=0, mismatches=[])
    for i, (old, new) in enumerate(zip(archived_rows, current_rows, strict=True)):
        require(old["index"] == new["index"] == i and old["text"] == new["text"] and
                old["true_label"] == new["true_label"], f"original order or label at {i}")
        before, after = old[name], new[name]
        if before == after:
            continue
        a, b = before["parsed_pred"], after["parsed_pred"]
        changes["changed_raw"] += before["raw_output"] != after["raw_output"]
        changes["changed_parsed"] += a != b
        changes["changed_eval"] += before["conservative_eval_pred"] != after["conservative_eval_pred"]
        changes["yes_to_no"] += (a, b) == (1, 0)
        changes["no_to_yes"] += (a, b) == (0, 1)
        changes["valid_to_invalid"] += a is not None and b is None
        changes["invalid_to_valid"] += a is None and b is not None
        changes["mismatches"].append({"index": i, "true_label": old["true_label"],
                                      "original": before, "current": after})
    return changes


def audit(out, four=False):
    require(sha(TEST) == TEST_SHA, "test set SHA-256")
    test = lines(TEST)
    gold = [row["label"] for row in test]
    require(Counter(gold) == {0: 2494, 1: 641}, "test class counts")
    summary = read(out / "final_results.json")
    manifest = read(out / "run_manifest.json")
    state = read(DATA / "trained_models.json")
    require(manifest.get("finished") and manifest["synthetic_only"] is False and
            manifest["model"] == state["shared_protocol"]["base_model"], "completed evaluation")
    require(manifest["inputs"]["verified"]["held_out_test.jsonl"] == TEST_SHA, "remote test file")
    require(summary["primary_outcome"] == "f1", "primary outcome")
    check_fields(manifest["generation"], summary["generation_config"], "generation config")
    report = {"audited_utc": datetime.now(timezone.utc).isoformat(),
              "test_sha256": TEST_SHA, "n_paired": len(test), "files": {}}
    sizes = {"baseline": 17761, "verified": 14209}
    if four:
        sizes = {"clean": 17761, "baseline": 17761, "random_control": 14209, "verified": 14209}
        require(manifest["conditions"] == list(sizes) and manifest["condition_aliases"] == {"noisy": "baseline"} and
                summary["paired_comparison"] == "verified_minus_baseline", "comparison identity")
        require("T4" in manifest["gpu"], "inference hardware")
        loaded = manifest.get("loaded_adapter_sha256")
        require(isinstance(loaded, dict) and loaded.keys() == sizes.keys() and
                all(isinstance(d, str) and re.fullmatch("[a-f0-9]{64}", d) for d in loaded.values()) and
                len(set(loaded.values())) == len(sizes), "distinct loaded adapter SHA-256s")
        archived_rows = original_pair(test, manifest)
        from verify_checkpoints import verify
        verify("random_control", DATA)
    require(set(manifest["inputs"]) == set(sizes), "expected condition set")
    configs = []
    for name, expected in sizes.items():
        run = state[name]
        require(run["status"] == "succeeded" and run["iterations_completed"] == 1 and
                run["dataset_row_count"] == expected and run["requested_config"]["hyperparams"] ==
                state["shared_protocol"]["shared_hyperparams"], name + " experiment")
        configs.append({k: v for k, v in run["requested_config"].items() if k != "dataset_id"})
        require(sha(ROOT / run["checkpoint_archive"]) == run["checkpoint_sha256"], name + " archive")
        ckpt = DATA / "checkpoints" / ("ade-" + name.replace("_", "-"))
        inputs = manifest["inputs"][name]
        for filename in ("adapter_model.safetensors", "adapter_config.json", "config.json",
                         "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json"):
            require(sha(ckpt / filename) == inputs[filename], name + " " + filename)
        report[name] = {"experiment_id": run["experiment_id"], "archive_sha256": run["checkpoint_sha256"],
                        "optimizer_steps": read(ckpt / "trainer_state.json")["global_step"],
                        "adapter_sha256": inputs["adapter_model.safetensors"]}
        if four:
            require(fp16_sha256(ckpt / "adapter_model.safetensors") == loaded[name],
                    name + " loaded FP16 adapter SHA-256")
            report[name]["loaded_adapter_sha256"] = loaded[name]
    require(all(cfg == configs[0] for cfg in configs), "matched training settings")
    require(len({report[name]["adapter_sha256"] for name in sizes}) == len(sizes), "distinct weights")
    rows, predictions = checked_outputs(out, test, sizes, summary)
    scores = bootstrap_scores(gold, predictions)
    report["paired"] = paired_audit(gold, predictions["baseline"], predictions["verified"],
                                    summary, scores=scores)
    if four:
        # Every parsed value has now been checked independently against its raw output.
        parsed = {name: [row[name]["parsed_pred"] for row in rows] for name in sizes}
        report["comparisons"] = comparison_audit(gold, predictions, parsed, summary, scores=scores)
        report["reproducibility"] = {"original_files": ORIGINAL_FILES}
        for name in PAIR:
            changes = answer_changes(name, archived_rows, rows)
            report["reproducibility"][name] = changes
            report[name]["changed_raw_answers_since_original"] = changes["changed_raw"]
    for filename in ("eval_predictions.jsonl", "final_results.json", "run_manifest.json",
                     *(name + "_raw.json" for name in sizes)):
        report["files"][filename] = sha(out / filename)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--four", action="store_true", help="Audit data/kaggle_four only.")
    args = parser.parse_args()
    out = DATA / "kaggle_four" if args.four else OUT
    report = audit(out, args.four)
    (out / "local_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Audit passed", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
