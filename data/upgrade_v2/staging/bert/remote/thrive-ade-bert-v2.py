JOB='bert'
EXPECTED={'clean.jsonl': 'f3aa046f997ce74cd34e08c47e365a40083ec9e0fea99bde7339e3861a75f06c', 'noisy.jsonl': '750728d98947475f2a43f6920eb83ba4953aac4676df299e69d31685588c8c2d', 'random_control.jsonl': 'dbdada2a96864193b96eb4ff308c9c50c4ace6e8f8e58d7abce73f0a82d0b143', 'verified.jsonl': 'a1ba063915725e15e498ca9f6d79e3358b6353ce5f9af21a896c05b69859beaa', 'test.jsonl': 'a974e2868d9f1077b6b5e30f90b64a03a4bcab41c313977e18b81fb02335f1ae'}

import os,hashlib
from pathlib import Path
os.environ.update(HF_HOME='/kaggle/temp/adehf',HF_HUB_DISABLE_XET='1',HF_HUB_DOWNLOAD_TIMEOUT='300',TOKENIZERS_PARALLELISM='false')
found=list(Path('/kaggle/input').rglob(next(iter(EXPECTED))))
if len(found)!=1:raise RuntimeError('missing or duplicate private inputs')
INPUT=found[0].parent
for fname,digest in EXPECTED.items():
    if hashlib.sha256((INPUT/fname).read_bytes()).hexdigest()!=digest:raise ValueError('wrong input '+fname)
print('Validated private inputs', JOB,EXPECTED,flush=True)
"""Private Kaggle T4 entry point. Staging prepends JOB and the validated INPUT path."""
import gc
import hashlib
import inspect
import json
import os
import platform
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


MODEL = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
REVISION = "e1354b7a3a09615f6aba48dfad4b7a613eef7062"
WEIGHTS = "ad7bbb66376cfd6b2db3447192b034efe016337cbef135c35c411fd61b13c193"
OUT = Path("/kaggle/working")
SEED, EPOCHS, LR, BATCH, MAX_LENGTH = 42, 2, 2e-5, 32, 512
CONDITIONS = ("clean", "noisy", "random_control", "verified")


def checked(fn, *args, **kwargs):
    inspect.signature(fn).bind(*args, **kwargs)
    return fn(*args, **kwargs)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def setup(job):
    if job not in ("bert", "oof_noise", "oof_asym") or not OUT.is_dir():
        raise ValueError("Expected a staged Kaggle BiomedBERT job")
    os.environ.update(HF_HOME="/kaggle/temp/bert-hf", HF_HUB_DISABLE_XET="1",
                      HF_HUB_DOWNLOAD_TIMEOUT="300", TOKENIZERS_PARALLELISM="false",
                      CUBLAS_WORKSPACE_CONFIG=":4096:8")
    # As in the v4 Kaggle image, the stale torchao package is incompatible with PEFT.
    try:
        if version("torchao") == "0.10.0":
            subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], check=True)
    except PackageNotFoundError:
        pass
    dependencies = ["transformers==5.13.0"]
    if job != "bert":
        dependencies.append("cleanlab==2.9.0")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *dependencies], check=True)


def read_input(path, n, *, oof=False):
    texts, labels = [], []
    with path.open(encoding="utf-8-sig") as src:
        for line in src:
            row = json.loads(line)
            if oof and set(row) != {"text", "label"}:
                raise ValueError("OOF permits only text and the observed label")
            x, y = row["text"], row["label"]
            if not isinstance(x, str) or not x.strip() or type(y) is not int or y not in (0, 1):
                raise ValueError(f"Invalid example in {path.name} at {len(texts)}")
            texts.append(x)
            labels.append(y)
    if not texts or (n is not None and len(texts) != n):
        raise ValueError(f"Unexpected row count for {path.name}: {len(texts)}")
    return texts, labels


def encode(folder, name, n, tokenizer, report, *, oof=False):
    path = folder / (name + ".jsonl")
    texts, labels = read_input(path, n, oof=oof)
    ids = checked(tokenizer.__call__, texts, padding=False, truncation=False,
                  return_attention_mask=False, return_token_type_ids=False)["input_ids"]
    if len(ids) != len(texts) or max(map(len, ids)) > MAX_LENGTH:
        raise ValueError(f"Cannot encode all {name} examples without truncation")
    report["inputs"][path.name] = dict(sha256=digest(path), rows=len(labels),
                                       positives=sum(labels), max_tokens=max(map(len, ids)))
    return ids, np.asarray(labels, dtype=np.int64)


def batches(ids, indices, rng=None):
    # Sort within shuffled windows and shuffle the resulting batches. This keeps
    # padding low without assigning examples a fixed order across epochs.
    order = list(indices)
    if rng is not None:
        rng.shuffle(order)
    width = 32 * BATCH if rng is not None else len(order)
    groups = []
    for start in range(0, len(order), width):
        window = sorted(order[start:start + width], key=lambda i: len(ids[i]))
        groups.extend(window[i:i + BATCH] for i in range(0, len(window), BATCH))
    if rng is not None:
        rng.shuffle(groups)
    for group in groups:
        tokens = [ids[i] for i in group]
        length = (max(map(len, tokens)) + 7) // 8 * 8
        x = torch.tensor([s + [0] * (length - len(s)) for s in tokens],
                         device="cuda", dtype=torch.long)
        yield group, {"input_ids": x, "attention_mask": x.ne(0).long()}


def train(checkpoint, ids, labels, train_idx, name, report):
    from transformers import AutoModelForSequenceClassification

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    model = checked(AutoModelForSequenceClassification.from_pretrained, str(checkpoint),
                    local_files_only=True, use_safetensors=False, weights_only=True,
                    num_labels=2, attn_implementation="eager").cuda()
    trace = dict(name=name, train_rows=len(train_idx), train_positives=int(labels[train_idx].sum()),
                 epochs=[], initial_head_sha256=hashlib.sha256(
                     model.classifier.weight.detach().cpu().numpy().tobytes()).hexdigest())
    if report["runs"] and trace["initial_head_sha256"] != report["runs"][0]["initial_head_sha256"]:
        raise ValueError("Classification head initialization changed")
    report["runs"].append(trace)
    optimizer = checked(torch.optim.AdamW, model.parameters(), lr=LR, weight_decay=0.01, fused=True)
    scaler = checked(torch.amp.GradScaler, "cuda", init_scale=1024.0)
    print("Starting", name, len(train_idx), "examples", flush=True)
    model.train()
    for epoch in range(EPOCHS):
        start = time.monotonic()
        total = torch.zeros((), device="cuda")
        steps = rows = 0
        for group, x in batches(ids, train_idx, rng):
            y = torch.as_tensor(labels[group], device="cuda")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = checked(model, **x).logits
                loss = torch.nn.functional.cross_entropy(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total += loss.detach() * len(group)
            steps += 1
            rows += len(group)
            if steps % 200 == 0:
                print(name, epoch + 1, steps, "batches", flush=True)
        if rows != len(train_idx) or not torch.isfinite(total):
            raise RuntimeError("Incomplete or non-finite training epoch")
        entry = dict(epoch=epoch + 1, batches=steps, examples=rows, mean_loss=total.item() / rows,
                     amp_scale=scaler.get_scale(), elapsed_seconds=time.monotonic() - start)
        trace["epochs"].append(entry)
        print(name, entry, flush=True)
    trace["final_head_sha256"] = hashlib.sha256(
        model.classifier.weight.detach().cpu().numpy().tobytes()).hexdigest()
    if trace["final_head_sha256"] == trace["initial_head_sha256"]:
        raise RuntimeError("No parameter update detected")
    optimizer.zero_grad(set_to_none=True)
    return model.eval()


def predict(model, ids, indices):
    # No evaluation labels enter the forward pass. Restore the row order after batching.
    scores = np.full(len(ids), np.nan)
    preds = np.full(len(ids), -1, dtype=np.int64)
    with torch.inference_mode():
        for group, x in batches(ids, indices):
            with torch.autocast("cuda", dtype=torch.float16):
                logits = checked(model, **x).logits.float()
            scores[group] = logits.softmax(dim=-1)[:, 1].cpu().numpy()
            preds[group] = logits.argmax(dim=-1).cpu().numpy()
    if not np.isfinite(scores[indices]).all() or np.isfinite(scores).sum() != len(indices):
        raise ValueError("Invalid or incomplete inference")
    return scores[indices], preds[indices]


def save(name, rows, report):
    dest = OUT / (name + ".jsonl")
    with dest.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, allow_nan=False) + "\n")
    report["outputs"][dest.name] = digest(dest)


def benchmark(folder, tokenizer, checkpoint, report):
    evaluations = {"": encode(folder, "test", 3135, tokenizer, report)}
    if (folder / "phee.jsonl").is_file():
        evaluations["phee_"] = encode(folder, "phee", None, tokenizer, report)
    for name, n in zip(CONDITIONS, (17761, 17761, 14209, 14209)):
        ids, labels = encode(folder, name, n, tokenizer, report)
        model = train(checkpoint, ids, labels, np.arange(n), name, report)
        for prefix, (test_ids, gold) in evaluations.items():
            scores, preds = predict(model, test_ids, np.arange(len(gold)))
            save(prefix + name, (dict(id=i, gold=int(y), greedy_pred=int(preds[i]),
                                      p_yes=float(scores[i])) for i, y in enumerate(gold)), report)
        del model
        gc.collect()
        torch.cuda.empty_cache()


def folds(ids, labels):
    from sklearn.model_selection import StratifiedGroupKFold

    keys = [hashlib.sha256(np.asarray(x, dtype="<u4").tobytes()).hexdigest() for x in ids]
    # Shuffle group IDs instead of shuffling class counts independently of group IDs.
    unique, codes = np.unique(keys, return_inverse=True)
    groups = np.random.default_rng(SEED).permutation(len(unique))[codes]
    cv = checked(StratifiedGroupKFold, n_splits=5, shuffle=False)
    splits = list(checked(cv.split, np.arange(len(labels)), labels, groups))
    for a, b in splits:
        if (set(groups[a]) & set(groups[b]) or len(np.unique(labels[b])) != 2
                or len(a) + len(b) != len(labels)):
            raise ValueError("Invalid stratified grouping")
    if not np.array_equal(np.sort(np.concatenate([b for _, b in splits])), np.arange(len(labels))):
        raise ValueError("Each row must be held out exactly once")
    return keys, splits


def oof(folder, tokenizer, checkpoint, report):
    from cleanlab.filter import find_label_issues

    if {p.name for p in folder.rglob("*.jsonl")} != {"train.jsonl"}:
        raise ValueError("Only one noisy training file is permitted in an OOF run")
    ids, labels = encode(folder, "train", 17761, tokenizer, report, oof=True)
    keys, splits = folds(ids, labels)
    report["cv"] = dict(method="StratifiedGroupKFold", n_splits=5,
                        grouping="sha256 of unpadded input_ids as little-endian uint32",
                        group_id_permutation_seed=SEED, unique_groups=len(set(keys)))
    scores = np.full(len(ids), np.nan)
    held_out = np.full(len(ids), -1, dtype=int)
    for fold, (a, b) in enumerate(splits):
        model = train(checkpoint, ids, labels, a, f"fold_{fold}", report)
        scores[b], _ = predict(model, ids, b)
        held_out[b] = fold
        report["runs"][-1].update(held_out_rows=len(b), held_out_positives=int(labels[b].sum()))
        del model
        gc.collect()
        torch.cuda.empty_cache()
    if (held_out < 0).any() or not np.isfinite(scores).all():
        raise ValueError("Missing OOF predictions")
    probs = np.column_stack((1.0 - scores, scores))
    flags = checked(find_label_issues, labels=labels, pred_probs=probs, n_jobs=1)
    if flags.shape != labels.shape or flags.dtype != np.bool_:
        raise ValueError("Expected a Boolean mask from Cleanlab")
    report["cleanlab"] = dict(signature=str(inspect.signature(find_label_issues)),
                              n_jobs=1, flagged=int(flags.sum()))
    save("oof", (dict(id=i, label=int(y), fold=int(held_out[i]), p_yes=float(scores[i]),
                      flagged=bool(flags[i]), token_sha256=keys[i])
                 for i, y in enumerate(labels)), report)


def main(job, folder):
    started = datetime.now(timezone.utc)
    setup(job)
    global torch, np
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("This protocol requires a Kaggle T4")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    packages = ["torch", "transformers", "huggingface-hub", "tokenizers", "numpy",
                "pandas", "scikit-learn", "scipy"]
    if job != "bert":
        packages.append("cleanlab")
    report = dict(started=started.isoformat(), job=job, model=MODEL, revision=REVISION,
                  platform=platform.platform(), python=sys.version, gpu=torch.cuda.get_device_name(0),
                  cuda=torch.version.cuda, packages={p: version(p) for p in packages},
                  seed=SEED, epochs=EPOCHS, optimizer="AdamW", lr=LR, weight_decay=0.01,
                  scheduler="constant", max_grad_norm=1.0, batch_size=BATCH, fp16_amp=True,
                  max_length=MAX_LENGTH, truncation=False, deterministic_algorithms=True,
                  inputs={}, outputs={}, runs=[])
    files = ["config.json", "tokenizer_config.json", "vocab.txt", "pytorch_model.bin"]
    checkpoint = Path(checked(snapshot_download, repo_id=MODEL, revision=REVISION,
                              allow_patterns=files))
    report["checkpoint"] = {f: digest(checkpoint / f) for f in files}
    if report["checkpoint"]["pytorch_model.bin"] != WEIGHTS:
        raise RuntimeError("Unexpected BiomedBERT checkpoint")
    tokenizer = checked(AutoTokenizer.from_pretrained, str(checkpoint), local_files_only=True)
    if tokenizer.pad_token_id != 0 or tokenizer.vocab_size != 30522:
        raise ValueError("Unexpected BiomedBERT tokenizer")
    report["tokenizer"] = type(tokenizer).__name__
    (benchmark if job == "bert" else oof)(folder, tokenizer, checkpoint, report)
    report["finished"] = datetime.now(timezone.utc).isoformat()
    (OUT / "manifest.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("Completed", job, report["outputs"], flush=True)


if __name__ == "__main__":
    main(JOB, INPUT)
