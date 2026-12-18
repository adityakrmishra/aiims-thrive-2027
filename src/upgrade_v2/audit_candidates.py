"""Read back the Phase B uploads independently of candidates.py.

Use exact prompt matching to recover source IDs. Recompute errors from clean and
observed labels, never from the builder's masks or its recorded flip counts.
"""
import hashlib
import inspect
import re
import json
import unicodedata
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data"
UPGRADE = DATA / "upgrade_v2"
OUT = UPGRADE / "phase_b_datasets"


def load(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def verify(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sample(labels, seed, pos, neg):
    rng = np.random.RandomState(seed)
    mask = np.zeros(labels.size, dtype=bool)
    for label, n in [(1, pos), (0, neg)]:
        eligible = np.flatnonzero(labels == label)
        mask[rng.permutation(eligible)[:n]] = True
    return mask


def reconstruct(clean, source, selected, unfiltered, invalid):
    wrong = clean != source
    tp = int((~selected & wrong).sum())
    fp = int((~selected & ~wrong).sum())
    fn = int((selected & wrong).sum())
    tn = int((selected & ~wrong).sum())
    n = int(selected.sum())
    pos = int(source[selected].sum())
    retained_fn = int(((clean > source) & selected).sum())
    return dict(
        rows_retained=n, rows_dropped=clean.size - n, positives=pos, negatives=n - pos,
        positive_prevalence=pos / n, injected_flips=tp + fn, corrupted_retained=fn,
        residual_noise_rate=fn / n, fraction_of_flips_retained=fn / (tp + fn),
        retained_positive_to_negative=retained_fn, retained_negative_to_positive=fn - retained_fn,
        filter_confusion=dict(tp=tp, fp=fp, fn=fn, tn=tn),
        filter_precision=tp / (tp + fp) if tp + fp else None,
        filter_recall=None if unfiltered else tp / (tp + fn),
        filter_f1=None if unfiltered else 2 * tp / (tp + fp + tp + fn),
        invalid_parses=invalid,
        invalid_parse_rate=None if invalid is None else invalid / clean.size,
    )


def oof_mask(job, source):
    records = sorted(load(UPGRADE / job / "oof.jsonl"), key=lambda r: r["id"])
    verify([r["id"] for r in records] == list(range(source.size)), job + " IDs")
    verify(np.array_equal([r["label"] for r in records], source), job + " source labels")
    folds = [set() for _ in range(5)]
    for r in records:
        folds[r["fold"]].add(r["token_sha256"])
    verify(all(folds) and sum(map(len, folds)) == len(set.union(*folds)), job + " CV leakage")
    flags = np.array([r["flagged"] for r in records])
    verify(flags.dtype == bool, job + " flag type")
    info = {"unique_token_groups": sum(map(len, folds)), "cross_fold_overlap": 0}
    try:
        installed = version("cleanlab")
    except PackageNotFoundError:
        installed = None
    if installed == "2.9.0":
        from cleanlab.filter import find_label_issues
        p = np.array([r["p_yes"] for r in records])
        kwargs = dict(labels=source, pred_probs=np.stack([1 - p, p], axis=1), n_jobs=1)
        inspect.signature(find_label_issues).bind(**kwargs)
        replay = find_label_issues(**kwargs)
        verify(np.array_equal(flags, replay), job + " Cleanlab replay disagreement")
        info["cleanlab_replay"] = "Passed with cleanlab 2.9.0"
    else:
        info["cleanlab_replay"] = "Used saved flags. Local cleanlab 2.9.0 unavailable."
    return ~flags, info


def as_sets(pairs):
    exact = {text for text, _ in pairs}
    normalized = {" ".join(unicodedata.normalize("NFKC", s).casefold().split()) for s in exact}
    return exact, set(pairs), normalized


def compare(a, b):
    common = len(a[0] & b[0])
    same = len(a[1] & b[1])
    return dict(exact_text=common, exact_text_label=same, label_disagreements=common - same,
                only_candidate=len(a[0] - b[0]), only_reference=len(b[0] - a[0]),
                jaccard_text=common / len(a[0] | b[0]), normalized_text=len(a[2] & b[2]))


def main():
    manifest = json.loads((DATA / "kaggle_four/run_manifest.json").read_text(encoding="utf-8"))
    claim = json.loads((OUT / "filter_audit.json").read_text(encoding="utf-8"))
    for base, hashes in [(DATA, claim["source_sha256"]), (OUT, claim["audit_sha256"])]:
        for filename, sha in hashes.items():
            verify(digest(base / filename) == sha, "Hash mismatch: " + filename)

    refs = {}
    for name, file in [("clean", "baseline_train"), ("noisy", "noisy_train"),
                       ("verified", "verified_train"), ("random_control", "random_control_train"),
                       ("held_out_test", "held_out_test")]:
        refs[name] = [(r["text"], r["label"]) for r in load(DATA / (file + ".jsonl"))]
    texts, labels = zip(*refs["clean"])
    clean = np.array(labels)
    prompts = {manifest["prompt_template"].format(text=t): i for i, t in enumerate(texts)}
    verify(len(prompts) == len(texts) == 17761 and clean.sum() == 3630, "Clean corpus")
    verify(len(refs["held_out_test"]) == 3135, "Test corpus")
    noisy = np.array([y for _, y in refs["noisy"]])
    verify(tuple(t for t, _ in refs["noisy"]) == texts, "Noisy order")
    asym = clean ^ sample(clean, 42, 1089, 283)
    verify(load(OUT / "asymmetric_input.jsonl") == [
        dict(text=t, label=int(y)) for t, y in zip(texts, asym)], "Asymmetric sampling or schema")
    for path, labels in [(DATA / "noise_injection_audit.jsonl", noisy),
                         (OUT / "asymmetric_fn_noise_injection_audit.jsonl", asym)]:
        audit = load(path)
        verify(len(audit) == clean.size and all(
            row["text"] == texts[i] and row["label"] == labels[i] and row["original_label"] == clean[i]
            and row["was_flipped"] is bool(labels[i] != clean[i]) and row.get("id", i) == i
            for i, row in enumerate(audit)), "Full audit disagreement: " + path.name)

    masks = {"prior_matched_noisy": sample(noisy, 777, 2923, 11286),
             "asymmetric_fn_noisy": np.ones(clean.size, dtype=bool)}
    result = {"filter_audit_sha256": digest(OUT / "filter_audit.json"),
              "pending": claim["pending"], "oof": {}, "reconstructed": {}}
    for name, job, source in [("cleanlab_verified", "oof_noise", noisy),
                              ("asymmetric_fn_cleanlab", "oof_asym", asym)]:
        if (UPGRADE / job / "oof.jsonl").is_file():
            masks[name], result["oof"][job] = oof_mask(job, source)
    causal = UPGRADE / "causal/verdicts.jsonl"
    invalid = {}
    if causal.is_file():
        rows = sorted(load(causal), key=lambda r: r["id"])
        verify([r["id"] for r in rows] == list(range(clean.size)), "Causal IDs")
        for r in rows:
            fields = [s.strip() for s in r["raw"].split(",")]
            consistent = False
            if (len(fields)==4 and all(f in ("0","1") for f in fields[:3])
                    and fields[-1] in ("ADE","NON_ADE")):
                flags = [v=="1" for v in fields[:3]]
                consistent = (fields[-1]=="ADE") == all(flags) and (not flags[2] or all(flags))
                verify([r[k] for k in ("drug","effect","link")]==flags and r["verdict"]==fields[-1],
                       "Causal parser disagreement")
            verify(r["valid"] is consistent, "Causal validity mismatch")
        verify(sum(not r["valid"] for r in rows) ==
               json.loads((causal.parent/"manifest.json").read_bytes())["invalid"], "Causal invalid count")
        for name, source in [("causal_evidence_verified", noisy), ("asymmetric_fn_causal", asym)]:
            invalid[name] = sum(not r["valid"] for r in rows)
            masks[name] = np.array([not r["valid"] or r["verdict"] == ("ADE" if y else "NON_ADE")
                                    for r, y in zip(rows, source)])
    verify(masks.keys() == claim["candidates"].keys(), "Candidate set incomplete or stale")
    verify(load(OUT / "selection_audit.jsonl") == [
        {"id": i, "retained": {k: bool(mask[i]) for k, mask in masks.items()}}
        for i in range(clean.size)], "Selection audit disagreement")

    for name, expected in masks.items():
        path = OUT / (name + ".jsonl")
        recorded = claim["candidates"][name]
        verify(recorded["upload_sha256"] == digest(path), name + " upload hash")
        rows = load(path)
        verify(all(set(r) == {"prompt", "completion"} for r in rows), name + " upload schema")
        ids = [prompts[r["prompt"]] for r in rows]
        verify(ids == np.flatnonzero(expected).tolist(), name + " row membership or order")
        source = asym if name.startswith("asymmetric_fn_") else noisy
        observed = [{"Yes": 1, "No": 0}[r["completion"]] for r in rows]
        verify(np.array_equal(source[ids], observed), name + " relabeled rows")
        refs[name] = [(texts[i], y) for i, y in zip(ids, observed)]
        selected = np.zeros(clean.size, dtype=bool)
        selected[ids] = True
        values = reconstruct(clean, source, selected, name == "asymmetric_fn_noisy", invalid.get(name))
        for metric, v in values.items():
            verify(recorded[metric] == v, f"{name} {metric} differs from {v}")
        result["reconstructed"][name] = values

    sets = {name: as_sets(data) for name, data in refs.items()}
    for name in masks:
        overlaps = {k: compare(sets[name], other) for k, other in sets.items() if k != name}
        verify(overlaps == claim["candidates"][name]["overlap"], name + " overlap discrepancy")
        verify(overlaps["held_out_test"]["normalized_text"] == 0, name + " test leakage")
    result["overlaps_verified"] = True
    result["normalized_held_out_matches"] = 0
    result["status"] = "passed for available candidates"
    (OUT / "independent_audit.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(result["status"], sorted(masks))


if __name__ == "__main__":
    main()
