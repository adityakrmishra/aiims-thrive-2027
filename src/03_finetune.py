"""
Step 3 (Staged Execution): independently upload, fine-tune, download, and
inspect ONE experimental condition at a time. Each paid run needs separate approval.

Controlled comparison design:
  1. All conditions use the identical prompt/completion formatting, base model
     ("Qwen/Qwen3.5-2B"), training_method ("instruction"), data_format
     ("instruction"), augmentation settings (0 synthetic rows), raw ingestion
     mode, max_iterations=1, and ONE shared hyperparameter dict derived once
     during the baseline stage via recommend_hyperparams(baseline_dataset_id).
  2. The baseline alone derives settings. Every other condition reuses them:
       - `--condition baseline` runs ONLY noisy_train.jsonl (17,761 rows) and
         persists shared_hyperparams in data/trained_models.json.
       - `--condition verified` uses verified_train.jsonl (14,209 rows).
       - `--condition clean` uses baseline_train.jsonl (17,761 original rows).
       - `--condition random_control` uses random_control_train.jsonl (14,209 noisy rows).
  3. Duplicate-spending protection:
       - Local atomic state persistence before & after every API step.
       - Server-side reconciliation via datasets.list(q=run_name) before
         datasets.upload_file and autoscientist.list(dataset_id=...) before
         autoscientist.create (critical because SDK idempotency_key only
         deduplicates while a run is non-terminal).
       - Connection/timeout errors during submission reconcile server state
         before exiting rather than blindly retrying create().
  4. Downloads each completed .tgz into data/checkpoints/<run_name>.tgz, safely
     extracts into data/checkpoints/<run_name>/, and prints/saves a structural
     checkpoint inspection report (pure Python stdlib, zero local GPU use).

For command syntax without submitting anything: python src/03_finetune.py --help
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from utils import DATA_DIR, ROOT, get_adaption_client, save_jsonl

BASE_MODEL = "Qwen/Qwen3.5-2B"
TRAINING_METHOD = "instruction"
DATA_FORMAT = "instruction"
PROCESSING_MODE = "raw"
COLUMN_MAPPING = {"prompt": "prompt", "completion": "completion"}
AUGMENTATION_DOMAIN_ROWS = 0
AUGMENTATION_GENERAL_ROWS = 0
MAX_ITERATIONS = 1

ALIGNMENT_ONLY_HP_FIELDS = frozenset(
    {"dpo_beta", "dpo_normalize_logratios_by_length", "rpo_alpha", "simpo_gamma"}
)

WEIGHT_EXTENSIONS = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf")
TOKENIZER_FILENAMES = frozenset(
    {
        "tokenizer.json",
        "tokenizer_config.json",
        "tokenizer.model",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "added_tokens.json",
        "chat_template.jinja",
    }
)
METADATA_FILENAMES = frozenset(
    {
        "trainer_state.json",
        "training_args.bin",
        "generation_config.json",
        "all_results.json",
        "eval_results.json",
        "train_results.json",
        "README.md",
    }
)

POLL_INTERVAL_SECONDS = 30.0
POLL_TIMEOUT_SECONDS = 14400.0
TERMINAL_RUN_STATUSES = frozenset({"succeeded", "failed", "cancelled"})
DOWNLOAD_TIMEOUT_SECONDS = 900.0
STATE_PATH = DATA_DIR / "trained_models.json"
CHECKPOINTS_DIR = DATA_DIR / "checkpoints"

PROMPT_TEMPLATE = (
    "Does the following sentence from a medical case report describe a "
    "drug-related adverse event? Answer with exactly one word: Yes or No.\n\n"
    "Sentence: {text}"
)

CONDITIONS = {
    "baseline": {
        "key": "baseline",
        "run_name": "ade-baseline",
        "source_file": DATA_DIR / "noisy_train.jsonl",
        "pc_file": DATA_DIR / "baseline_train_pc.jsonl",
    },
    "verified": {
        "key": "verified",
        "run_name": "ade-verified",
        "source_file": DATA_DIR / "verified_train.jsonl",
        "pc_file": DATA_DIR / "verified_train_pc.jsonl",
    },
    "clean": {
        "key": "clean",
        "run_name": "ade-clean",
        "source_file": DATA_DIR / "baseline_train.jsonl",
        "pc_file": DATA_DIR / "clean_train_pc.jsonl",
    },
    "random_control": {
        "key": "random_control",
        "run_name": "ade-random-control",
        "source_file": DATA_DIR / "random_control_train.jsonl",
        "pc_file": DATA_DIR / "random_control_train_pc.jsonl",
    },
}


def rel_to_root(path: Path) -> str:
    """Return POSIX path relative to project root when possible."""
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def load_state(path: Path = STATE_PATH) -> dict:
    """Load persisted run metadata if present."""
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_state(state: dict, path: Path = STATE_PATH) -> None:
    """Atomically write persisted run metadata to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, default=str)
    os.replace(tmp_path, path)


def to_prompt_completion(path_in: Path, path_out: Path) -> int:
    """Format raw {text, label} JSONL into identical {prompt, completion} rows."""
    df = pd.read_json(path_in, lines=True)
    records = [
        {
            "prompt": PROMPT_TEMPLATE.format(text=row["text"]),
            "completion": "Yes" if row["label"] == 1 else "No",
        }
        for _, row in df.iterrows()
    ]
    save_jsonl(records, path_out)
    return len(records)


def extract_sft_hyperparams(rec_hyperparams) -> dict:
    """Extract non-None instruction-tuning Hyperparams fields from recommend_hyperparams output."""
    raw = rec_hyperparams.model_dump() if hasattr(rec_hyperparams, "model_dump") else dict(rec_hyperparams)
    cleaned = {k: v for k, v in raw.items() if v is not None and k not in ALIGNMENT_ONLY_HP_FIELDS}
    if not cleaned:
        raise RuntimeError("recommend_hyperparams returned no usable SFT hyperparameters.")
    return cleaned


def build_create_kwargs(dataset_id: str, idempotency_key: str, shared_hyperparams: dict) -> dict:
    """Use identical training settings for every experimental condition."""
    if not shared_hyperparams:
        raise ValueError("shared_hyperparams must be non-empty before calling autoscientist.create.")
    return {
        "dataset_id": dataset_id,
        "model": BASE_MODEL,
        "training_method": TRAINING_METHOD,
        "data_format": DATA_FORMAT,
        "hyperparams": dict(shared_hyperparams),
        "augmentation_domain_rows": AUGMENTATION_DOMAIN_ROWS,
        "augmentation_general_rows": AUGMENTATION_GENERAL_ROWS,
        "max_iterations": MAX_ITERATIONS,
        "idempotency_key": idempotency_key,
    }


def _make_idempotency_key(run_name: str, dataset_id: str) -> str:
    digest = hashlib.sha256(f"{run_name}:{dataset_id}".encode("utf-8")).hexdigest()[:12]
    return f"{run_name}-{digest}"


def _format_dataset_error(ds_status) -> str:
    err = getattr(ds_status, "error_data", None)
    if err is None:
        return "None"
    if hasattr(err, "model_dump"):
        return json.dumps(err.model_dump())
    return str(err)


def _reconcile_server_dataset(client, run_name: str) -> str | None:
    """Check server-side datasets matching exact `run_name` to prevent duplicate uploads."""
    page = client.datasets.list(q=run_name, limit=50)
    matches = [
        d
        for d in getattr(page, "datasets", [])
        if getattr(d, "name", None) == run_name and getattr(d, "status", None) in ("pending", "running", "succeeded")
    ]
    if not matches:
        return None
    if len(matches) > 1:
        ids = [d.dataset_id for d in matches]
        raise RuntimeError(
            f"[{run_name}] Ambiguous server state: found {len(matches)} active/succeeded datasets "
            f"named {run_name!r} ({ids}). Inspect and resolve before continuing."
        )
    return matches[0].dataset_id


def ensure_dataset(client, entry: dict, pc_path: Path, run_name: str, state: dict, state_path: Path) -> str:
    """Upload prompt/completion JSONL once or reconcile/resume existing server dataset_id."""
    dataset_id = entry.get("dataset_id")
    if dataset_id:
        print(f"  reusing locally recorded dataset_id = {dataset_id}, checking status...")
        ds_status = client.datasets.get_status(dataset_id)
    else:
        reconciled_id = _reconcile_server_dataset(client, run_name)
        if reconciled_id:
            print(f"  reconciled existing server dataset_id = {reconciled_id} for {run_name!r}...")
            dataset_id = reconciled_id
            entry["dataset_id"] = dataset_id
            entry["dataset_upload_state"] = "reconciled"
            save_state(state, state_path)
            ds_status = client.datasets.get_status(dataset_id)
        else:
            if entry.get("dataset_upload_state"):
                raise RuntimeError(
                    f"[{run_name}] Prior upload unresolved. No server match. Refusing a duplicate upload."
                )
            entry["dataset_upload_state"] = "uploading"
            save_state(state, state_path)
            no_retry_client = client.with_options(max_retries=0)
            try:
                upload = no_retry_client.datasets.upload_file(
                    str(pc_path),
                    name=run_name,
                    processing_mode=PROCESSING_MODE,
                    column_mapping=COLUMN_MAPPING,
                )
            except Exception:
                entry["dataset_upload_state"] = "uncertain"
                reconciled_id = _reconcile_server_dataset(client, run_name)
                if reconciled_id:
                    entry["dataset_id"] = reconciled_id
                    entry["dataset_upload_state"] = "reconciled_after_error"
                save_state(state, state_path)
                raise

            dataset_id = upload.dataset_id
            entry["dataset_id"] = dataset_id
            entry["dataset_status"] = upload.status
            entry["dataset_upload_state"] = "uploaded"
            save_state(state, state_path)
            print(f"  uploaded dataset_id = {dataset_id}, waiting for completion...")
            ds_status = client.datasets.wait_for_completion(dataset_id)

    if ds_status.status in ("pending", "running"):
        print(f"  dataset status={ds_status.status}, waiting for completion...")
        ds_status = client.datasets.wait_for_completion(dataset_id)

    entry["dataset_status"] = ds_status.status
    entry["dataset_row_count"] = getattr(ds_status, "row_count", None)
    if ds_status.status != "succeeded":
        err_msg = _format_dataset_error(ds_status)
        entry["error"] = f"Dataset status={ds_status.status}: {err_msg}"
        save_state(state, state_path)
        raise RuntimeError(f"[{run_name}] Dataset {dataset_id} failed (status={ds_status.status}): {err_msg}")

    save_state(state, state_path)
    print(f"  dataset ready (status={ds_status.status}, rows={entry['dataset_row_count']}).")
    return dataset_id


def ensure_shared_protocol_for_baseline(client, state: dict, state_path: Path, baseline_ds_id: str) -> dict:
    """
    During the baseline stage, derive ONE shared hyperparameter configuration via
    recommend_hyperparams(baseline_ds_id) once and persist it in data/trained_models.json.
    """
    existing = state.get("shared_protocol", {}).get("shared_hyperparams")
    if existing:
        print("\nReusing persisted shared_hyperparams from data/trained_models.json.")
        return existing

    print("\nFetching shared baseline-derived hyperparameters via recommend_hyperparams...")
    rec_base = client.autoscientist.recommend_hyperparams(
        dataset_id=baseline_ds_id,
        model=BASE_MODEL,
        augmentation_domain_rows=AUGMENTATION_DOMAIN_ROWS,
        augmentation_general_rows=AUGMENTATION_GENERAL_ROWS,
    )
    shared_hp = extract_sft_hyperparams(rec_base.hyperparams)

    state["shared_protocol"] = {
        "base_model": BASE_MODEL,
        "training_method": TRAINING_METHOD,
        "data_format": DATA_FORMAT,
        "processing_mode": PROCESSING_MODE,
        "augmentation_domain_rows": AUGMENTATION_DOMAIN_ROWS,
        "augmentation_general_rows": AUGMENTATION_GENERAL_ROWS,
        "max_iterations": MAX_ITERATIONS,
        "hyperparams_source": f"recommend_hyperparams(dataset_id={baseline_ds_id}, model={BASE_MODEL})",
        "shared_hyperparams": shared_hp,
    }
    save_state(state, state_path)
    print("  persisted shared_hyperparams:", json.dumps(shared_hp))
    return shared_hp


def require_persisted_shared_protocol(state: dict) -> dict:
    """Require the original shared settings before preparing any follow-up run."""
    shared_hp = state.get("shared_protocol", {}).get("shared_hyperparams")
    if not shared_hp:
        raise RuntimeError(
            "shared_hyperparams not found in data/trained_models.json. "
            "Run `--condition baseline` first so shared hyperparameters are derived once and persisted."
        )
    requested = state.get("baseline", {}).get("requested_config", {})
    if requested and requested.get("hyperparams") != shared_hp:
        raise RuntimeError("Saved shared_hyperparams differ from the original baseline request.")
    print("\nReusing persisted shared_hyperparams from baseline stage:", json.dumps(shared_hp))
    return shared_hp


def _record_run_fields(entry: dict, run) -> None:
    best_hp = getattr(run, "best_hyperparams", None)
    if best_hp is not None and hasattr(best_hp, "model_dump"):
        best_hp = best_hp.model_dump()
    entry.update(
        {
            "experiment_id": run.id,
            "model": run.model,
            "status": run.status,
            "best_win_rate": getattr(run, "best_win_rate", None),
            "iterations_completed": getattr(run, "iterations_completed", None),
            "max_iterations": getattr(run, "max_iterations", None),
            "target_win_rate": getattr(run, "target_win_rate", None),
            "training_method": getattr(run, "training_method", TRAINING_METHOD),
            "best_hyperparams": best_hp,
            "download_available": getattr(run, "download_available", False),
            "created_at": getattr(run, "created_at", None),
            "completed_at": getattr(run, "completed_at", None),
            "error": getattr(run, "error", None),
        }
    )


def _check_hyperparam_drift(requested: dict, actual: dict | None) -> dict:
    """Compare requested shared_hyperparams against AutoscientistRun.best_hyperparams."""
    if not actual:
        return {"missing_actual": True}
    diffs = {}
    for k, req_val in requested.items():
        act_val = actual.get(k)
        if act_val != req_val:
            diffs[k] = {"requested": req_val, "actual": act_val}
    return diffs


def _reconcile_server_experiment(client, dataset_id: str, run_name: str):
    """
    Query server-side AutoScientist runs scoped to `dataset_id` to prevent duplicate
    submissions across dropped connections, terminal runs, or process restarts.
    """
    page = client.autoscientist.list(dataset_id=dataset_id, limit=50)
    runs = list(getattr(page, "runs", []))
    if not runs:
        return None
    if len(runs) > 1:
        ids = [(r.id, r.status) for r in runs]
        raise RuntimeError(
            f"[{run_name}] Ambiguous server state: found {len(runs)} AutoScientist runs for "
            f"dataset_id={dataset_id} ({ids}). Inspect before launching another run."
        )
    return runs[0]


def _compute_duration_seconds(run) -> float | None:
    start = getattr(run, "created_at", None)
    end = getattr(run, "completed_at", None)
    if start is not None and end is not None and hasattr(end, "__sub__"):
        try:
            return round((end - start).total_seconds(), 2)
        except Exception:
            return None
    return None


def _poll_experiment_with_history(
    client,
    run,
    entry: dict,
    state: dict,
    state_path: Path,
    poll_interval: float = POLL_INTERVAL_SECONDS,
    timeout: float = POLL_TIMEOUT_SECONDS,
):
    """Poll AutoScientist run, recording status and iteration transitions persistently."""
    history = entry.setdefault("status_history", [])
    last_marker = (run.status, getattr(run, "iterations_completed", None), getattr(run, "best_win_rate", None))
    now_iso = datetime.now(timezone.utc).isoformat()
    if not history or history[-1].get("status") != run.status or history[-1].get("iterations_completed") != last_marker[1]:
        history.append(
            {
                "timestamp_utc": now_iso,
                "status": run.status,
                "iterations_completed": last_marker[1],
                "best_win_rate": last_marker[2],
            }
        )
        save_state(state, state_path)

    start_mono = time.monotonic()
    while run.status not in TERMINAL_RUN_STATUSES:
        elapsed = time.monotonic() - start_mono
        if elapsed >= timeout:
            raise TimeoutError(f"AutoScientist run {run.id} timed out after {timeout:.0f}s (last status={run.status}).")
        time.sleep(poll_interval)
        try:
            run = client.autoscientist.get(run.id)
        except Exception as poll_exc:
            print(f"  [poll warning] transient error checking {run.id}: {poll_exc}")
            continue

        marker = (run.status, getattr(run, "iterations_completed", None), getattr(run, "best_win_rate", None))
        if marker != last_marker:
            now_iso = datetime.now(timezone.utc).isoformat()
            print(
                f"  [{now_iso}] status={run.status}  "
                f"iter={marker[1]}/{getattr(run, 'max_iterations', '?')}  best_win_rate={marker[2]}"
            )
            history.append(
                {
                    "timestamp_utc": now_iso,
                    "status": run.status,
                    "iterations_completed": marker[1],
                    "best_win_rate": marker[2],
                }
            )
            _record_run_fields(entry, run)
            save_state(state, state_path)
            last_marker = marker
    return run


def ensure_experiment(
    client,
    entry: dict,
    dataset_id: str,
    run_name: str,
    shared_hyperparams: dict,
    state: dict,
    state_path: Path,
):
    """
    Submit one AutoScientist run or reconcile/resume an existing run for `dataset_id`.
    Never submits a second training job if a server-side run already exists (even failed).
    """
    experiment_id = entry.get("experiment_id")
    if experiment_id:
        print(f"  reusing locally recorded experiment_id = {experiment_id}, checking status...")
        run = client.autoscientist.get(experiment_id)
    else:
        existing_run = _reconcile_server_experiment(client, dataset_id, run_name)
        if existing_run is not None:
            print(
                f"  reconciled existing server experiment_id = {existing_run.id} "
                f"(status={existing_run.status}); skipping duplicate submission."
            )
            run = existing_run
            entry["submission_state"] = "reconciled"
            _record_run_fields(entry, run)
            save_state(state, state_path)
        else:
            if entry.get("submission_state"):
                raise RuntimeError(
                    f"[{run_name}] Prior submission unresolved. No server match. Refusing a paid retry."
                )
            idem_key = _make_idempotency_key(run_name, dataset_id)
            entry["idempotency_key"] = idem_key
            create_kwargs = build_create_kwargs(dataset_id, idem_key, shared_hyperparams)
            entry["requested_config"] = {k: v for k, v in create_kwargs.items() if k != "idempotency_key"}
            entry["submission_state"] = "submitting"
            entry["submitted_at_utc"] = datetime.now(timezone.utc).isoformat()
            save_state(state, state_path)

            no_retry_client = client.with_options(max_retries=0)
            print(f"  launching AutoScientist run (model={BASE_MODEL}, max_iterations={MAX_ITERATIONS}, max_retries=0)...")
            try:
                run = no_retry_client.autoscientist.create(**create_kwargs)
            except Exception as exc:
                entry["submission_state"] = "uncertain_after_error"
                entry["submission_error"] = str(exc)
                try:
                    reconciled = _reconcile_server_experiment(client, dataset_id, run_name)
                    if reconciled is not None:
                        _record_run_fields(entry, reconciled)
                        entry["submission_state"] = "reconciled_after_error"
                except Exception as recon_exc:
                    entry["reconciliation_error"] = str(recon_exc)
                save_state(state, state_path)
                raise

            entry["submission_state"] = "submitted"
            _record_run_fields(entry, run)
            save_state(state, state_path)
            print(f"  experiment_id = {run.id}, status = {run.status}, created_at = {run.created_at} -- polling...")

    if run.status not in TERMINAL_RUN_STATUSES:
        run = _poll_experiment_with_history(client, run, entry, state, state_path)

    _record_run_fields(entry, run)
    entry["duration_seconds"] = _compute_duration_seconds(run)
    entry["hyperparam_drift"] = _check_hyperparam_drift(shared_hyperparams, entry.get("best_hyperparams"))
    save_state(state, state_path)
    print(
        f"  finished: status={run.status}  model={run.model}  "
        f"iter={run.iterations_completed}/{run.max_iterations}  "
        f"best_win_rate={run.best_win_rate}  duration_seconds={entry['duration_seconds']}  "
        f"download_available={run.download_available}"
    )
    if entry["hyperparam_drift"]:
        print(f"  NOTE: hyperparam_drift observed: {entry['hyperparam_drift']}")

    if run.status != "succeeded":
        raise RuntimeError(
            f"[{run_name}] AutoScientist run {run.id} did not succeed "
            f"(status={run.status}, error={run.error!r})."
        )
    if not run.download_available:
        raise RuntimeError(f"[{run_name}] Run {run.id} succeeded but download_available is False.")
    return run


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_archive_compression(archive_path: Path) -> str:
    """Detect archive compression from file magic bytes."""
    with open(archive_path, "rb") as f:
        magic = f.read(4)
    if magic == b"\x28\xb5\x2f\xfd":
        return "zstd"
    if magic[:2] == b"\x1f\x8b":
        return "gzip"
    return "unknown"


def _find_tar_binary() -> str:
    tar_bin = shutil.which("tar") or shutil.which("tar.exe")
    if not tar_bin:
        raise RuntimeError("System `tar` binary is required to verify/extract Zstandard (.tar.zst) archives.")
    return tar_bin


def _validate_member_paths(names: list[str]) -> None:
    """Reject absolute paths, drive prefixes, and parent-directory traversal in archive paths."""
    for raw_name in names:
        norm = raw_name.replace("\\", "/")
        if norm.startswith("/") or (len(norm) >= 2 and norm[1] == ":"):
            raise RuntimeError(f"Unsafe absolute archive member rejected: {raw_name!r}")
        parts = [p for p in norm.split("/") if p not in ("", ".")]
        if ".." in parts:
            raise RuntimeError(f"Unsafe path traversal member rejected: {raw_name!r}")


def _list_zstd_tar_members(archive_path: Path) -> list[str]:
    tar_bin = _find_tar_binary()
    proc = subprocess.run([tar_bin, "-tf", str(archive_path)], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"tar -tf failed on {archive_path}: {proc.stderr.strip()}")
    names = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    _validate_member_paths(names)
    return names


def _is_valid_archive(archive_path: Path) -> bool:
    if not archive_path.exists() or archive_path.stat().st_size == 0:
        return False
    comp = detect_archive_compression(archive_path)
    if comp == "zstd":
        try:
            _list_zstd_tar_members(archive_path)
            return True
        except Exception:
            return False
    return tarfile.is_tarfile(archive_path)


def _verify_tgz_integrity(archive_path: Path) -> str:
    """Verify full compressed stream readability across every archived member."""
    if not archive_path.exists() or archive_path.stat().st_size == 0:
        raise RuntimeError(f"Archive {archive_path} is missing or empty.")

    comp = detect_archive_compression(archive_path)
    if comp == "zstd":
        _list_zstd_tar_members(archive_path)
        tar_bin = _find_tar_binary()
        proc = subprocess.run(
            [tar_bin, "-xOf", str(archive_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=False,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="ignore").strip()
            raise RuntimeError(f"Zstd archive integrity check failed for {archive_path}: {err}")
        return comp

    if not tarfile.is_tarfile(archive_path):
        raise RuntimeError(f"Archive {archive_path} is not a valid tar archive (magic={comp}).")
    with tarfile.open(archive_path, "r:*") as tf:
        _validate_member_paths([m.name for m in tf.getmembers()])
        for member in tf.getmembers():
            if member.isfile():
                f = tf.extractfile(member)
                if f is None:
                    raise RuntimeError(f"Could not read archived member {member.name} in {archive_path}")
                while f.read(1024 * 1024):
                    pass
    return comp


def download_checkpoint(
    client,
    experiment_id: str,
    dest_path: Path,
    timeout_seconds: float = DOWNLOAD_TIMEOUT_SECONDS,
) -> Path:
    """Stream AutoScientist checkpoint to dest_path atomically, validating tar/zstd/gzip integrity."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if _is_valid_archive(dest_path):
        _verify_tgz_integrity(dest_path)
        print(f"  checkpoint already present and valid: {dest_path} ({dest_path.stat().st_size} B)")
        return dest_path

    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    if _is_valid_archive(part_path):
        print(f"  found intact existing .part download: {part_path} ({part_path.stat().st_size} B)")
        _verify_tgz_integrity(part_path)
        os.replace(part_path, dest_path)
        print(f"  promoted checkpoint -> {dest_path} ({dest_path.stat().st_size} B)")
        return dest_path

    if part_path.exists():
        part_path.unlink()

    print(f"  streaming checkpoint for {experiment_id} -> {dest_path} ...")
    with client.autoscientist.with_streaming_response.download(experiment_id, timeout=timeout_seconds) as resp:
        resp.stream_to_file(part_path)

    _verify_tgz_integrity(part_path)
    os.replace(part_path, dest_path)
    print(f"  saved checkpoint -> {dest_path} ({dest_path.stat().st_size} B)")
    return dest_path


def _safe_extract_tar(tf: tarfile.TarFile, extract_dir: Path) -> None:
    extract_dir.mkdir(parents=True, exist_ok=True)
    try:
        tf.extractall(path=extract_dir, filter="data")
    except TypeError:
        dest_root = extract_dir.resolve()
        for member in tf.getmembers():
            target = (extract_dir / member.name).resolve()
            if not str(target).startswith(str(dest_root)):
                raise RuntimeError(f"Unsafe tar member path rejected: {member.name}")
        tf.extractall(path=extract_dir)


def _read_json_if_exists(paths: list[Path]) -> dict | None:
    for p in paths:
        if p.exists() and p.is_file():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception as exc:
                return {"_parse_error": str(exc), "_path": str(p)}
    return None


def extract_and_inspect_checkpoint(archive_path: Path, extract_dir: Path) -> dict:
    """
    Extract a downloaded AutoScientist checkpoint archive (.tar.zst or .tar.gz)
    and inspect its exact contents without assuming adapter vs. merged format
    or loading GPU/model weights.
    """
    compression = _verify_tgz_integrity(archive_path)
    archive_size_bytes = archive_path.stat().st_size
    members_info = []

    if compression == "zstd":
        member_names = _list_zstd_tar_members(archive_path)
        extract_dir.mkdir(parents=True, exist_ok=True)
        tar_bin = _find_tar_binary()
        proc = subprocess.run(
            [tar_bin, "-xf", str(archive_path), "-C", str(extract_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"tar -xf failed on {archive_path}: {proc.stderr.strip()}")
        members_info = [{"name": n, "size_bytes": None, "is_dir": n.endswith("/")} for n in member_names]
    else:
        with tarfile.open(archive_path, "r:*") as tf:
            for m in tf.getmembers():
                members_info.append({"name": m.name, "size_bytes": m.size, "is_dir": m.isdir()})
            _safe_extract_tar(tf, extract_dir)

    extracted_files = sorted(p for p in extract_dir.rglob("*") if p.is_file())
    rel_files = [p.relative_to(extract_dir).as_posix() for p in extracted_files]
    basenames = {p.name: p for p in extracted_files}

    weight_files = []
    tokenizer_files = []
    metadata_files = []
    for p in extracted_files:
        rel = p.relative_to(extract_dir).as_posix()
        low = p.name.lower()
        if any(low.endswith(ext) for ext in WEIGHT_EXTENSIONS):
            ext = next(ext for ext in WEIGHT_EXTENSIONS if low.endswith(ext))
            weight_files.append({"path": rel, "size_bytes": p.stat().st_size, "format": ext.lstrip(".")})
        if p.name in TOKENIZER_FILENAMES or "tokenizer" in low:
            tokenizer_files.append(rel)
        if p.name in METADATA_FILENAMES:
            metadata_files.append(rel)

    has_adapter_cfg = "adapter_config.json" in basenames
    has_adapter_weights = any("adapter_model" in w["path"].lower() for w in weight_files)
    has_full_cfg = "config.json" in basenames
    has_full_weights = any(
        any(tok in w["path"].lower() for tok in ("model", "pytorch_model", "consolidated"))
        and "adapter_model" not in w["path"].lower()
        for w in weight_files
    )

    if has_adapter_cfg and has_adapter_weights and not has_full_weights:
        structure_type = "peft_adapter"
    elif has_full_cfg and has_full_weights and not has_adapter_cfg:
        structure_type = "merged_or_full_model"
    elif has_adapter_cfg and has_full_weights:
        structure_type = "mixed_adapter_and_full"
    else:
        structure_type = "unknown"

    base_model_config = {}
    adapter_cfg_data = _read_json_if_exists([p for p in extracted_files if p.name == "adapter_config.json"])
    if adapter_cfg_data is not None:
        base_model_config["adapter_config"] = {
            k: adapter_cfg_data.get(k)
            for k in (
                "base_model_name_or_path",
                "peft_type",
                "task_type",
                "r",
                "lora_alpha",
                "lora_dropout",
                "target_modules",
                "bias",
            )
            if k in adapter_cfg_data
        } or adapter_cfg_data

    model_cfg_data = _read_json_if_exists([p for p in extracted_files if p.name == "config.json"])
    if model_cfg_data is not None:
        base_model_config["model_config"] = {
            k: model_cfg_data.get(k)
            for k in ("model_type", "architectures", "_name_or_path", "vocab_size", "torch_dtype")
            if k in model_cfg_data
        } or model_cfg_data

    tok_cfg_data = _read_json_if_exists([p for p in extracted_files if p.name == "tokenizer_config.json"])
    gen_cfg_data = _read_json_if_exists([p for p in extracted_files if p.name == "generation_config.json"])
    trainer_state_data = _read_json_if_exists([p for p in extracted_files if p.name == "trainer_state.json"])
    chat_template_jinja = None
    for p in extracted_files:
        if p.name == "chat_template.jinja":
            chat_template_jinja = p.read_text(encoding="utf-8", errors="ignore")
            break

    chat_template_text = None
    if isinstance(tok_cfg_data, dict) and isinstance(tok_cfg_data.get("chat_template"), str):
        chat_template_text = tok_cfg_data["chat_template"]
    elif chat_template_jinja is not None:
        chat_template_text = chat_template_jinja

    kaggle_metadata = {
        "tokenizer_class": tok_cfg_data.get("tokenizer_class") if isinstance(tok_cfg_data, dict) else None,
        "has_chat_template": bool(chat_template_text),
        "chat_template_mentions_think": ("<think>" in chat_template_text or "enable_thinking" in chat_template_text)
        if chat_template_text
        else None,
        "generation_config": gen_cfg_data,
        "trainer_state_summary": (
            {
                k: trainer_state_data.get(k)
                for k in ("global_step", "epoch", "best_metric", "best_model_checkpoint")
                if k in trainer_state_data
            }
            if isinstance(trainer_state_data, dict)
            else None
        ),
    }

    report = {
        "archive_path": rel_to_root(archive_path),
        "archive_compression": compression,
        "archive_size_bytes": archive_size_bytes,
        "archive_size_mib": round(archive_size_bytes / (1024 * 1024), 2),
        "archive_sha256": compute_sha256(archive_path),
        "extract_dir": rel_to_root(extract_dir),
        "archive_contents": members_info,
        "extracted_files": rel_files,
        "weight_files": weight_files,
        "structure_type": structure_type,
        "base_model_config": base_model_config,
        "tokenizer_files": sorted(set(tokenizer_files)),
        "metadata_files": sorted(set(metadata_files)),
        "kaggle_metadata": kaggle_metadata,
    }

    print("\n--- Checkpoint Inspection Report ---")
    print(f"  Archive:           {report['archive_path']} ({report['archive_size_bytes']} B / {report['archive_size_mib']} MiB, compression={report['archive_compression']})")
    print(f"  SHA-256:           {report['archive_sha256']}")
    print(f"  Extracted to:      {report['extract_dir']}")
    print(f"  Detected structure:{report['structure_type']}")
    print(f"  Archive contents ({len(rel_files)} files): {rel_files}")
    print(f"  Weight files:      {weight_files}")
    print(f"  Base model config: {base_model_config}")
    print(f"  Tokenizer files:   {report['tokenizer_files']}")
    print(f"  Metadata files:    {report['metadata_files']}")
    print(f"  Kaggle metadata:   {kaggle_metadata}")
    return report


def run_single_condition(
    client,
    condition_key: str,
    conditions_map: dict = CONDITIONS,
    state_path: Path = STATE_PATH,
    checkpoints_dir: Path = CHECKPOINTS_DIR,
) -> dict:
    """
    Execute exactly one selected condition without submitting any others.
    """
    if condition_key not in conditions_map:
        raise ValueError(f"Unknown condition {condition_key!r}; expected one of {tuple(conditions_map)}")

    condition = conditions_map[condition_key]
    run_name = condition["run_name"]
    state = load_state(state_path)

    if condition_key != "baseline":
        shared_hyperparams = require_persisted_shared_protocol(state)
    else:
        shared_hyperparams = None

    print(f"\n=== Staged Phase 2 Run: {run_name} ({condition_key}) ===")
    entry = state.setdefault(condition_key, {})
    entry["run_name"] = run_name
    entry["source_file"] = rel_to_root(condition["source_file"])
    entry["prompt_completion_file"] = rel_to_root(condition["pc_file"])
    entry["num_rows"] = to_prompt_completion(condition["source_file"], condition["pc_file"])
    save_state(state, state_path)

    dataset_id = ensure_dataset(client, entry, condition["pc_file"], run_name, state, state_path)

    if condition_key == "baseline":
        shared_hyperparams = ensure_shared_protocol_for_baseline(client, state, state_path, dataset_id)

    run = ensure_experiment(client, entry, dataset_id, run_name, shared_hyperparams, state, state_path)

    archive_path = checkpoints_dir / f"{run_name}.tgz"
    download_checkpoint(client, run.id, archive_path)
    entry["checkpoint_archive"] = rel_to_root(archive_path)
    entry["checkpoint_size_bytes"] = archive_path.stat().st_size
    entry["checkpoint_sha256"] = compute_sha256(archive_path)
    save_state(state, state_path)

    extract_dir = checkpoints_dir / run_name
    entry["checkpoint_inspection"] = extract_and_inspect_checkpoint(archive_path, extract_dir)
    save_state(state, state_path)
    return entry


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Staged Phase 2 AutoScientist fine-tuning & checkpoint download.")
    parser.add_argument(
        "--condition",
        required=True,
        choices=tuple(CONDITIONS),
        help="Run one condition only. All follow-ups require the saved baseline hyperparameters.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None):
    args = parse_args(argv)
    client = get_adaption_client()

    models_resp = client.autoscientist.list_models()
    available_ids = {m.id for m in models_resp.models}
    print("Available AutoScientist base models:")
    for m in models_resp.models:
        print(f" - {m.id} ({m.display_name}, methods={m.methods})")

    if BASE_MODEL not in available_ids:
        raise RuntimeError(f"Configured BASE_MODEL={BASE_MODEL!r} is not in GET /autoscientist/models.")

    run_single_condition(client, args.condition, CONDITIONS, STATE_PATH, CHECKPOINTS_DIR)

    print(f"\nSaved metadata & checkpoint inspection -> {STATE_PATH}")
    print(f"Completed {args.condition}. No other condition was submitted.")


if __name__ == "__main__":
    main()
