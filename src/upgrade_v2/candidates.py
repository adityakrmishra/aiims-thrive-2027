"""Build Phase B upload files locally, then score the frozen selections.

Run with no arguments before staging and again after downloading model outputs.
The asymmetric OOF job gets asymmetric_input.jsonl alone. No audit file,
clean labels, other conditions or relations are inputs to any filter.
"""
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data"
UPGRADE = DATA / "upgrade_v2"
OUT = UPGRADE / "phase_b_datasets"
PRIOR = {1: 2923, 0: 11286}
PROMPT = (
    "Does the following sentence from a medical case report describe a "
    "drug-related adverse event? Answer with exactly one word: Yes or No.\n\n"
    "Sentence: {text}"
)


def read(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_rows(name, rows):
    temp = OUT / (name + ".tmp")
    with temp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(OUT / name)


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_rows(rows):
    require(all(set(r) == {"text", "label"} and type(r["label"]) is int
                and r["label"] in (0, 1) and isinstance(r["text"], str) and r["text"].strip()
                for r in rows), "Expected only text and binary integer label")
    require(len({r["text"] for r in rows}) == len(rows), "Duplicate source sentence")


def draw(rows, counts, seed):
    """Without replacement, one RNG stream, positives first, preserve source order."""
    check_rows(rows)
    rng = np.random.RandomState(seed)
    selected = set()
    for label in (1, 0):
        ids = [i for i, row in enumerate(rows) if row["label"] == label]
        selected.update(rng.choice(ids, size=counts[label], replace=False).tolist())
    return selected


def prior_matched_ids(noisy):
    return draw(noisy, PRIOR, seed=777)


def asymmetric_noise(clean):
    require(Counter(r["label"] for r in clean) == {1: 3630, 0: 14131}, "Clean counts")
    changed = draw(clean, {1: round(3630 * .30), 0: round(14131 * .02)}, seed=42)
    asymmetric = [{"text": r["text"], "label": r["label"] ^ int(i in changed)}
                  for i, r in enumerate(clean)]
    audit = [{"id": i, **r, "original_label": clean[i]["label"], "was_flipped": i in changed}
             for i, r in enumerate(asymmetric)]
    return asymmetric, audit


def upload(row):
    return {"prompt": PROMPT.format(text=row["text"]),
            "completion": "Yes" if row["label"] else "No"}


def indexed(records, n, required):
    """Validate a one-to-one join to zero-based source IDs. Never trust line order."""
    by_id = {}
    for row in records:
        require(set(row) == required, f"Unexpected model fields: {set(row) ^ required}")
        i = row["id"]
        require(type(i) is int and 0 <= i < n and i not in by_id, f"Invalid/duplicate ID {i}")
        by_id[i] = row
    require(len(by_id) == n, f"Incomplete model output: {len(by_id)}/{n}")
    return [by_id[i] for i in range(n)]


def oof_flags(noisy, oof):
    """Consume the decision emitted by Cleanlab after it has seen all OOF scores."""
    check_rows(noisy)
    rows = indexed(oof, len(noisy), {"id", "label", "p_yes", "fold", "flagged", "token_sha256"})
    flagged = set()
    group_folds = {}
    for i, r in enumerate(rows):
        require(type(r["label"]) is int and r["label"] == noisy[i]["label"],
                f"OOF noisy label mismatch at {i}")
        require(type(r["p_yes"]) in (int, float) and 0 <= r["p_yes"] <= 1,
                f"Invalid OOF probability at {i}")
        require(type(r["fold"]) is int and type(r["flagged"]) is bool,
                f"Invalid fold or flag at {i}")
        group = r["token_sha256"]
        require(isinstance(group, str) and re.fullmatch("[0-9a-f]{64}", group)
                and group_folds.setdefault(group, r["fold"]) == r["fold"],
                f"Bad token digest or cross-fold token leakage at {i}")
        if r["flagged"]:
            flagged.add(i)
    folds = {r["fold"] for r in rows}
    require(folds == set(range(5)) and all({r["label"] for r in rows if r["fold"] == k} == {0, 1}
                                          for k in folds), "Expected five folds with both classes")
    return flagged


def causal_flags(noisy, verdicts):
    """Only drop a contradiction. Invalid responses abstain and stay in the data."""
    check_rows(noisy)
    rows = indexed(verdicts, len(noisy),
                   {"id", "raw", "drug", "effect", "link", "verdict", "valid"})
    flagged, invalid = set(), set()
    for i, r in enumerate(rows):
        require(type(r["valid"]) is bool and isinstance(r["raw"], str), f"Bad parse fields at {i}")
        if not r["valid"]:
            invalid.add(i)
            continue
        require(r["verdict"] in ("ADE", "NON_ADE")
                and all(type(r[k]) is bool for k in ("drug", "effect", "link")),
                f"Malformed valid verdict at {i}")
        if (r["verdict"] == "ADE") != noisy[i]["label"]:
            flagged.add(i)
    return flagged, invalid


def prepare():
    noisy = read(DATA / "noisy_train.jsonl")
    require(Counter(r["label"] for r in noisy) == {1: 5768, 0: 11993}, "Noisy counts")
    keep = prior_matched_ids(noisy)
    clean = read(DATA / "baseline_train.jsonl")
    asymmetric, audit = asymmetric_noise(clean)
    test = read(DATA / "held_out_test.jsonl")
    require([r["text"] for r in noisy] == [r["text"] for r in clean], "Source order mismatch")
    require(len(test) == 3135 and not {normalize(r["text"]) for r in noisy}.intersection(
        normalize(r["text"]) for r in test), "Test count or train-test overlap")
    require([upload(r) for r in noisy] == read(DATA / "baseline_train_pc.jsonl"),
            "Upload schema or prompt differs from baseline")
    return noisy, keep, clean, asymmetric, audit, test


def decisions(noisy, keep, asymmetric):
    """All decisions use only observed training labels and one job's output at a time."""
    all_ids = set(range(len(noisy)))
    drops = {"prior_matched_noisy": all_ids - keep, "asymmetric_fn_noisy": set()}
    invalid, pending, files = {}, {}, []
    jobs = [
        ("cleanlab_verified", "oof_noise/oof.jsonl", noisy),
        ("asymmetric_fn_cleanlab", "oof_asym/oof.jsonl", asymmetric),
        ("causal_evidence_verified", "causal/verdicts.jsonl", noisy),
        ("asymmetric_fn_causal", "causal/verdicts.jsonl", asymmetric),
    ]
    for name, path, source in jobs:
        if not (UPGRADE / path).is_file():
            pending[name] = path
            continue
        records = read(UPGRADE / path)
        if "causal" in name:
            drops[name], invalid[name] = causal_flags(source, records)
        else:
            drops[name] = oof_flags(source, records)
        files.append(UPGRADE / path)
    return drops, invalid, pending, files


def validate_audit(clean, source, audit):
    require(len(source) == len(audit) == len(clean), "Audit row count")
    for i, (gold, observed, a) in enumerate(zip(clean, source, audit)):
        require(a.get("id", i) == i and a["text"] == gold["text"] == observed["text"]
                and a["original_label"] == gold["label"] and a["label"] == observed["label"]
                and a["was_flipped"] is (gold["label"] != observed["label"]),
                f"Source/audit discrepancy at {i}")
    return {i for i, r in enumerate(audit) if r["was_flipped"]}


def quality(source, flips, dropped, invalid=None, unfiltered=False):
    """Positive event = a truly flipped label. Positive decision = dropped row."""
    retained = set(range(len(source))) - dropped
    n = len(retained)
    require(n > 0, "Refusing to write an empty training candidate")
    positives = sum(source[i]["label"] for i in retained)
    tp, fp, fn, tn = (len(dropped & flips), len(dropped - flips),
                      len(retained & flips), len(retained - flips))
    missed_fn = sum(source[i]["label"] == 0 for i in retained & flips)
    return {
        "rows_retained": n, "rows_dropped": len(dropped),
        "positives": positives, "negatives": n - positives, "positive_prevalence": positives / n,
        "injected_flips": len(flips), "corrupted_retained": fn, "residual_noise_rate": fn / n,
        "fraction_of_flips_retained": fn / len(flips),
        "retained_positive_to_negative": missed_fn, "retained_negative_to_positive": fn - missed_fn,
        "filter_confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "filter_precision": tp / len(dropped) if dropped else None,
        "filter_recall": tp / len(flips) if not unfiltered else None,
        "filter_f1": 2 * tp / (2 * tp + fp + fn) if not unfiltered else None,
        "invalid_parses": len(invalid) if invalid is not None else None,
        "invalid_parse_rate": len(invalid) / len(source) if invalid is not None else None,
    }


def overlap(rows, reference):
    left, right = ({r["text"]: r["label"] for r in group} for group in (rows, reference))
    common = left.keys() & right.keys()
    same = sum(left[t] == right[t] for t in common)
    return {
        "exact_text": len(common), "exact_text_label": same, "label_disagreements": len(common) - same,
        "only_candidate": len(left) - len(common), "only_reference": len(right) - len(common),
        "jaccard_text": len(common) / len(left.keys() | right.keys()),
        "normalized_text": len({normalize(t) for t in left}.intersection(normalize(t) for t in right)),
    }


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    noisy, keep, clean, asymmetric, audit, test = prepare()
    drops, invalid, pending, inputs = decisions(noisy, keep, asymmetric)

    # The integrity checks and quality estimates below happen after selection.
    truth = read(DATA / "noise_injection_audit.jsonl")
    flips = validate_audit(clean, noisy, truth)
    asymmetric_flips = validate_audit(clean, asymmetric, audit)
    require(len(flips) == 3552 and len(asymmetric_flips) == 1372, "Flip counts")
    verified = read(DATA / "verified_train.jsonl")
    random_control = read(DATA / "random_control_train.jsonl")
    require(Counter(r["label"] for r in verified) == PRIOR, "Verified distribution changed")
    require(verified == [r for i, r in enumerate(noisy) if i not in flips], "Verified mismatch")
    references = {"clean": clean, "noisy": noisy, "verified": verified,
                  "random_control": random_control, "held_out_test": test}
    inputs.extend(DATA / (name + ".jsonl") for name in (
        "baseline_train", "baseline_train_pc", "noisy_train", "verified_train",
        "random_control_train", "held_out_test", "noise_injection_audit"))
    summary = {
        "sampling": {"rng": "numpy.random.RandomState", "numpy": np.__version__,
                     "order": "Sample positive then negative IDs without replacement, preserve source order.",
                     "prior_seed": 777, "prior_target": PRIOR, "asymmetric_seed": 42,
                     "asymmetric_rule": "Nearest integer per class, 30% positives and 2% negatives."},
        "notes": [
            "All rate fields are proportions. Overlaps count distinct texts.",
            "Normalized matches use NFKC, casefold and collapsed whitespace.",
            "Filter positives are dropped rows. True positives are dropped injected flips.",
            "Prior sampling is a control. Its removal metrics are descriptive.",
            "The unfiltered asymmetric condition has no filter metrics.",
            "Invalid causal responses are retained. Invalid rate uses all input rows.",
            "A missing job produces no substitute subset. See pending for required inputs.",
        ],
        "source_sha256": {p.relative_to(DATA).as_posix(): sha(p) for p in inputs},
        "pending": pending, "candidates": {},
    }
    retained = {}
    for name, dropped in drops.items():
        asym = name.startswith("asymmetric_fn_")
        source, errors = (asymmetric, asymmetric_flips) if asym else (noisy, flips)
        retained[name] = [r for i, r in enumerate(source) if i not in dropped]
        summary["candidates"][name] = quality(
            source, errors, dropped, invalid.get(name), unfiltered=name == "asymmetric_fn_noisy")

    OUT.mkdir(parents=True, exist_ok=True)
    write_rows("asymmetric_input.jsonl", asymmetric)
    write_rows("asymmetric_fn_noise_injection_audit.jsonl", audit)
    write_rows("selection_audit.jsonl", (
        {"id": i, "retained": {name: i not in dropped for name, dropped in drops.items()}}
        for i in range(len(noisy))))
    for name, rows in retained.items():
        result = summary["candidates"][name]
        result["overlap"] = {k: overlap(rows, ref) for k, ref in {**references, **retained}.items()
                             if k != name}
        write_rows(name + ".jsonl", map(upload, rows))
        result["upload_sha256"] = sha(OUT / (name + ".jsonl"))
        print(name, "rows", len(rows), "retained flips", result["corrupted_retained"])
    summary["audit_sha256"] = {f: sha(OUT / f) for f in (
        "asymmetric_input.jsonl", "asymmetric_fn_noise_injection_audit.jsonl",
        "selection_audit.jsonl")}
    (OUT / "filter_audit.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if pending:
        print("No model output yet for", ", ".join(pending))


if __name__ == "__main__":
    main()
