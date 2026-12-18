"""Read-only verification and loading of existing training labels and inference records.

Only the explicit CLI entry point writes a receipt in recalibration_audit.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[3]
DATA = PROJECT / "data"
V2 = DATA / "upgrade_v2"
A = V2 / "logits_four"
B = V2 / "kaggle_phase_b"
PHEE = V2 / "external_phee_github"
RAW = PHEE / "kaggle" / "raw"
OUT = V2 / "recalibration_audit"
NAMES = ("clean", "noisy", "random_control", "verified", "prior_matched_noisy",
         "cleanlab_verified", "asymmetric_fn_noisy", "asymmetric_fn_cleanlab")
SOURCE_A = dict(clean="baseline", noisy="noisy", random_control="random_control", verified="verified")


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def rel(p):
    return p.relative_to(PROJECT).as_posix()


def key(name):
    return "baseline" if name == "noisy" else name


class Reader:
    """Track the exact bytes consumed, including all supporting local manifests."""
    def __init__(self):
        self.hashes = {}

    def read(self, path, *expected, lines=False):
        content = path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        require(digest == self.hashes.setdefault(rel(path), digest)
                and all(h == digest for h in expected), f"SHA-256 mismatch for {path}")
        if lines:
            return [json.loads(line) for line in content.splitlines()]
        return json.loads(content)


def training(reader, protected, manifest):
    source = reader.read(V2 / "phase_b_datasets" / "filter_audit.json")["source_sha256"]
    phase_b = V2 / "trained_models_phase_b.json"
    b = reader.read(phase_b, protected[rel(phase_b)][0])
    phase_a = DATA / "trained_models.json"
    a = reader.read(phase_a, protected[rel(phase_a)][0], b["original_sha256"])
    template = manifest["prompt_template"]
    result = {}
    for name in NAMES:
        tag = key(name)
        if name in SOURCE_A:
            run = a[tag]
            src = DATA / (SOURCE_A[name] + "_train.jsonl")
            uploaded = DATA / (tag + "_train_pc.jsonl")
            require(run["source_file"] == rel(src) and run["prompt_completion_file"] == rel(uploaded),
                    f"Wrong training paths for {name}")
            rows = reader.read(src, source[src.name], lines=True)
            saved = reader.read(uploaded, *([source[uploaded.name]] if uploaded.name in source else []),
                                lines=True)
            require(all(type(x["label"]) is int and x["label"] in (0, 1)
                        and y == dict(prompt=template.format(text=x["text"]),
                                      completion=("No", "Yes")[x["label"]])
                        for x, y in zip(rows, saved, strict=True)), f"Training row mismatch for {name}")
            archive = run["checkpoint_sha256"]
        else:
            run = b["runs"][name]
            meta = b["inputs"][name]
            src = uploaded = V2 / "phase_b_datasets" / (name + ".jsonl")
            require(run["source_file"] == meta["file"] == src.relative_to(V2).as_posix(),
                    f"Wrong training path for {name}")
            saved = reader.read(uploaded, meta["sha256"], lines=True)
            require(all(set(r) == {"prompt", "completion"} and isinstance(r["prompt"], str)
                        and r["prompt"].startswith(template.partition("{text}")[0])
                        and r["completion"] in ("Yes", "No") for r in saved), f"Bad records for {name}")
            archive = run["archive_sha256"]
        positives = sum(x["completion"] == "Yes" for x in saved)
        n = len(saved)
        require(0 < positives < n == run["dataset_row_count"] == run["num_rows"]
                and run["status"] == "succeeded" and archive == manifest["archive_sha256"][name],
                f"Training provenance mismatch for {name}")
        if name not in SOURCE_A:
            require(n == meta["rows"] and positives == meta["positives"], f"Phase B counts for {name}")
        result[name] = dict(n=n, positives=positives, negatives=n - positives, pi_train=positives/n,
                            source=rel(src), submitted_file=rel(uploaded),
                            submitted_sha256=reader.hashes[rel(uploaded)],
                            archive_sha256_from_metadata=archive)
    return result, b["held_out_sha256"]


def verify_scores(rows, y, blind, checks, label):
    """Rebuild p_yes and label mass from stored logits. Preserve actual decoded tie-breaking."""
    require(len(rows) == len(y), f"Row count for {label}")
    masses = []
    ids = checks["token_ids"]
    ties = 0
    for i, r in enumerate(rows):
        gold_ok = r["gold"] is None if blind else type(r["gold"]) is int and r["gold"] == y[i]
        require(type(r["id"]) is int and r["id"] == i and gold_ok, f"Unpaired row {label} {i}")
        answer = r["raw"]
        require(answer in ("Yes", "No") and r["first_token"] == ids[answer]
                and r["parse_status"] == "valid_" + answer.lower()
                and type(r["greedy_pred"]) is int and r["greedy_pred"] == int(answer == "Yes"),
                f"Decode mismatch {label} {i}")
        yes, no, z = (r[k] for k in ("yes_logit", "no_logit", "log_z"))
        p = r["p_yes"]
        mass = r["raw_yes_no_mass"]
        require(0 < p < 1 and 0 < mass <= 1 and r["logit_margin"] == yes-no
                and abs(p - 1 / (1 + math.exp(no-yes))) < 1e-12
                and abs(mass - (math.exp(yes-z) + math.exp(no-z))) < 1e-12
                and (yes == no or (answer == "Yes") == (yes > no)), f"Logits mismatch {label} {i}")
        masses.append(mass)
        ties += (p == 0.5 and answer == "No")
    require(checks["first_other"] == 0 and checks["mass_min"] == min(masses)
            and checks["mass_max"] == max(masses)
            and abs(checks["mass_mean"] - math.fsum(masses)/len(masses)) < 1e-12,
            f"Label mass mismatch for {label}")
    return (np.array([r["p_yes"] for r in rows], dtype=np.float64),
            np.array([r["greedy_pred"] for r in rows], dtype=int), ties)


def verified():
    reader = Reader()
    protected = reader.read(PHEE / "protected.json")

    def original(path):
        return reader.read(path, protected[rel(path)][0])

    aa = original(A / "independent_audit.json")
    ab = original(B / "independent_audit.json")
    ap = reader.read(PHEE / "independent_audit.json")
    require(all(a["status"] == "passed" for a in (aa, ab, ap)), "Previous audit missing")
    ha, hb, hp = (a["input_sha256"] for a in (aa, ab, ap))
    ma, mb = (original(folder / "manifest.json") for folder in (A, B))
    mp = reader.read(RAW / "manifest.json", hp["kaggle/raw/manifest.json"])
    require(all(m["finished"] and not m["synthetic_only"] for m in (ma, mb, mp))
            and mp["label_access"] is False and mp["model"] == "Qwen/Qwen3.5-2B"
            and all(ma[k] == mb[k] == mp[k] for k in ("model", "revision", "generation", "prompt_mode",
                   "dtype", "prompt_template", "enable_thinking", "batch_size"))
            and ma["condition_aliases"] == {"noisy": "baseline"}
            and set(mp["conditions"]) == set(NAMES)
            and len(set(mp["loaded_adapter_sha256"].values())) == len(NAMES),
            "Inference metadata mismatch")
    for name in NAMES:
        m = ma if name in SOURCE_A else mb
        require(m["loaded_adapter_sha256"][key(name)] == mp["loaded_adapter_sha256"][name],
                f"Different adapter on ADE and PHEE for {name}")

    train, held_hash = training(reader, protected, mp)
    ade = reader.read(DATA / "held_out_test.jsonl", held_hash, mb["test_sha256"],
                      hb["held_out_test.jsonl"], lines=True)
    dataset = reader.read(PHEE / "dataset_manifest.json", hp["dataset_manifest.json"])
    phe = reader.read(PHEE / "evaluation.jsonl", hp["evaluation.jsonl"], dataset["evaluation_sha256"],
                      lines=True)
    blind = b"".join((json.dumps({"id": i, "text": r["text"]}, ensure_ascii=False) + "\n").encode()
                     for i, r in enumerate(phe))
    require(all(type(r["id"]) is int and r["id"] == i for i, r in enumerate(phe))
            and hashlib.sha256(blind).hexdigest() == mp["blind_sha256"], "PHEE input ordering changed")
    data, evaluations = {}, {}
    for which, gold, total, pos in (("ADE", ade, 3135, 641), ("PHEE", phe, 634, 444)):
        require(len(gold) == total and all(type(x["label"]) is int and x["label"] in (0, 1)
                for x in gold) and sum(x["label"] for x in gold) == pos, f"{which} gold mismatch")
        y = np.array([x["label"] for x in gold], dtype=int)
        scores, greedy, summary = {}, {}, {}
        for name in NAMES:
            f = name + ".jsonl"
            if which == "PHEE":
                folder, m = RAW, mp
                expected = [hp["kaggle/raw/"+f], mp["outputs"][f]]
            elif name in SOURCE_A:
                folder, m = A, ma
                expected = [ha[f], hb[f], protected[rel(A / f)][0]]
            else:
                folder, m = B, mb
                expected = [hb[f], mb["outputs"][f], protected[rel(B / f)][0]]
            rows = reader.read(folder / f, *expected, lines=True)
            scores[name], greedy[name], ties = verify_scores(rows, y, which=="PHEE", m["mass_checks"][name],
                                                             f"{which}/{name}")
            summary[name] = dict(file=rel(folder/f), n=len(rows), greedy_yes=int(greedy[name].sum()),
                                 ties_decoded_no=ties)
        data[which] = (y, scores, greedy)
        evaluations[which] = dict(n=total, positives=pos, pi_target=pos/total, predictions=summary)
    priors = {k: v["pi_train"] for k, v in train.items()}
    receipt = dict(training=train, evaluations=evaluations, input_sha256=reader.hashes,
                   loaded_adapter_sha256=mp["loaded_adapter_sha256"],
                   notes=["Training prevalence is the positive fraction in each submitted file, "
                          "before any internal platform split. It is not an estimate from target labels.",
                          "Verified Phase A source hashes and every saved prompt/completion against "
                          "the source labels. Phase B files match the digests in the training ledger.",
                          "Checked all prediction hashes, answer tokens, probability and mass reconstructions, "
                          "matching adapter fingerprints and order. PHEE raw rows are blinded, joined by "
                          "sequential ID after reconstructing the blind input hash."])
    return priors, data, receipt


def load():
    """Return (priors, {'ADE': (y, scores, greedy), 'PHEE': (y, scores, greedy)})."""
    priors, data, _ = verified()
    return priors, data


if __name__ == "__main__":
    priors, data, receipt = verified()
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "inputs.json"
    payload = (json.dumps(receipt, indent=2, allow_nan=False)+"\n").encode()
    if dest.exists():
        require(dest.read_bytes() == payload, f"Different receipt exists at {dest}")
    else:
        with dest.open("xb") as file:
            file.write(payload)
    for name, tr in receipt["training"].items():
        print(name, tr["positives"], "/", tr["n"], tr["pi_train"])
    print("Verified", sum(len(y)*len(scores) for y, scores, _ in data.values()), "predictions")
    print(dest)
