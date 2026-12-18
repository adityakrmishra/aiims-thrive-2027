"""Transfer only the approved ADE inputs to a private Kaggle workspace.

Use the Kaggle CLI's Python environment. Its normal credential store is used
only on the host. No authentication material belongs in a kernel or dataset.
"""
import argparse
import ast
import hashlib
import inspect
import json
from pathlib import Path
import shutil
import tempfile
from datetime import datetime
import time

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FILES = ("adapter_model.safetensors", "adapter_config.json", "config.json",
         "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
         "special_tokens_map.json")
HELD_HASH = "a974e2868d9f1077b6b5e30f90b64a03a4bcab41c313977e18b81fb02335f1ae"
SLUG = "thrive-ade-"
FOUR = ("clean", "baseline", "random_control", "verified")
PHASES = {"smoke": ("baseline",), "evaluation": ("baseline", "verified"), "four": FOUR}


def slug(name):
    return SLUG + name.replace("_", "-")


def call(fn, *args, **kwargs):
    inspect.signature(fn).bind(*args, **kwargs)
    return fn(*args, **kwargs)


def log_watch(message):
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    print(stamp, message, flush=True)
    with (ROOT.parent / "PROGRESS.md").open("a", encoding="utf-8") as log:
        log.write(f"- **{stamp}** — {message}\n")


def watch_status(api, ref):
    """Reconnect only on read-only status calls. Never re-submit a kernel."""
    from requests.exceptions import ConnectionError, Timeout, SSLError
    for attempt, delay in enumerate((15, 30, 60, 90, 120, None)):
        try:
            result = call(api.kernels_status, ref)
        except (ConnectionError, Timeout) as error:
            if isinstance(error, SSLError) and "UNEXPECTED_EOF" not in str(error):
                raise
            if delay is None:
                log_watch(f"Kaggle {ref} status unavailable after six reads. Stopping local watcher.")
                raise
            log_watch(f"Kaggle {ref} status read failed ({type(error).__name__}). Retrying in {delay}s.")
            time.sleep(delay)
        else:
            if attempt:
                log_watch(f"Kaggle {ref} status connection restored. State {result.status}.")
            return result


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def input_files(condition):
    info = json.loads((DATA / "trained_models.json").read_text())[condition]
    if info["status"] != "succeeded" or info["checkpoint_inspection"]["structure_type"] != "peft_adapter":
        raise ValueError("A completed, inspected adapter is required.")
    name = "ade-" + condition.replace("_", "-")
    if info["run_name"] != name:
        raise ValueError("Unexpected checkpoint identity for " + condition)
    folder = DATA / "checkpoints" / name
    if sha(folder.with_suffix(".tgz")) != info["checkpoint_sha256"]:
        raise ValueError("Original archive digest changed.")
    files = [folder / name for name in FILES]
    if condition == "verified":
        test = DATA / "held_out_test.jsonl"
        if sha(test) != HELD_HASH:
            raise ValueError("Unexpected test set.")
        files.append(test)
    return files


def check_comparison():
    """Validate paired training inputs and checkpoints before remote inference."""
    state = json.loads((DATA / "trained_models.json").read_text())
    b, v = [state[k] for k in ("baseline", "verified")]
    configs = [{k: val for k, val in run["requested_config"].items() if k != "dataset_id"}
               for run in (b, v)]
    if configs[0] != configs[1] or configs[1]["hyperparams"] != state["shared_protocol"]["shared_hyperparams"]:
        raise ValueError("The requested settings diverged.")
    if b["dataset_id"] == v["dataset_id"] or b["experiment_id"] == v["experiment_id"]:
        raise ValueError("Expected distinct experiments and datasets.")
    if b["dataset_row_count"] != 17761 or v["dataset_row_count"] != 14209:
        raise ValueError("Server dataset sizes differ from the frozen study.")
    if any(r["iterations_completed"] != 1 or r["status"] != "succeeded" for r in (b, v)):
        raise ValueError("Both jobs must have succeeded after one iteration.")
    paths = [DATA / "checkpoints" / run["run_name"] for run in (b, v)]
    for filename in ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json"):
        if sha(paths[0] / filename) != sha(paths[1] / filename):
            raise ValueError("Review differing tokenizers before evaluation: " + filename)
    if sha(paths[0] / FILES[0]) == sha(paths[1] / FILES[0]):
        raise ValueError("The two weight files are identical.")
    smoke = json.loads((DATA / "kaggle_smoke" / "run_manifest.json").read_text())
    answers = smoke["probe_outputs"]["chat"]
    if (not smoke.get("finished") or not smoke["synthetic_only"] or len(answers) != 2
            or any(answer.strip() not in ("Yes", "No") for answer in answers)):
        raise ValueError("Review Kaggle smoke results before proceeding.")
    if smoke["inputs"]["baseline"] != {p.name: sha(p) for p in input_files("baseline")}:
        raise ValueError("The baseline changed after the smoke test.")
    for name, run, path in zip(("baseline", "verified"), (b, v), paths):
        trainer = json.loads((path / "trainer_state.json").read_text())
        print(name, "steps", trainer["global_step"], "epoch", trainer["epoch"],
              "adapter", sha(path / FILES[0]), "drift", run["hyperparam_drift"])
    print("Resolved settings identical:", b["best_hyperparams"] == v["best_hyperparams"])


def stage_dataset(ref, condition, folder):
    for path in input_files(condition):
        shutil.copyfile(path, folder / path.name)
    meta = {"id": ref, "title": "THRIVE ADE " + condition.replace("_", " ").title(),
            "licenses": [{"name": "other"}]}
    (folder / "dataset-metadata.json").write_text(json.dumps(meta))


def upload(api, ref, condition, folder):
    stage_dataset(ref, condition, folder)
    result = call(api.dataset_create_new, str(folder), public=False, quiet=True, convert_to_csv=False)
    print(ref, result.status, result.error or "")
    if result.error or str(result.status).lower() == "error":
        raise RuntimeError("Kaggle did not confirm creation.")


def check_four_parity(script, original):
    """Compare against the executed pair, including the exact prompt and decoding code."""
    archived = ROOT / "audit" / "kaggle_v2"
    retrieval = json.loads((archived / "retrieval.json").read_text())
    for name, entry in retrieval["outputs"].items():
        if sha(DATA / "kaggle_evaluation" / name) != entry["sha256"]:
            raise ValueError("Archived result changed: " + name)
    before = ast.parse((archived / "evaluate.py").read_text(encoding="utf-8-sig"))
    after = ast.parse(script)

    def settings(tree):
        return {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
                if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                and n.targets[0].id in {"PROMPT_TEMPLATE", "TEST_SHA256", "MODEL_ID",
                                         "MODEL_REVISION", "PROMPT_MODE", "GENERATION_CONFIG",
                                         "BOOTSTRAP_REPLICATES", "BOOTSTRAP_SEED"}}

    def functions(tree):
        return {n.name: ast.dump(n) for n in tree.body if isinstance(n, ast.FunctionDef)}

    cfg = settings(after)
    if cfg != settings(before) or len(cfg) != 8:
        raise ValueError("Evaluator settings differ from the paired kernel")
    old, new = functions(before), functions(after)
    for key in ("format_inputs", "generate_predictions", "parse_prediction", "compute_metrics",
                "_specificity_from_cm", "exact_mcnemar_test", "_batch_f1", "paired_bootstrap_f1_diff"):
        if old[key] != new[key]:
            raise ValueError("Paired implementation changed: " + key)
    for field, parameter in (("model", "MODEL_ID"), ("revision", "MODEL_REVISION"),
                             ("generation", "GENERATION_CONFIG"), ("prompt_mode", "PROMPT_MODE")):
        if original[field] != cfg[parameter]:
            raise ValueError("Paired manifest mismatch: " + field)
    if (original["batch_size"], original["dtype"], original["gpu"]) != (16, "float16", "Tesla T4"):
        raise ValueError("Unexpected reference runtime")
    test = DATA / "held_out_test.jsonl"
    labels = [json.loads(line)["label"] for line in test.read_text(encoding="utf-8").splitlines()]
    if (sha(test) != cfg["TEST_SHA256"] or
            (len(labels), labels.count(1), labels.count(0)) != (3135, 641, 2494)):
        raise ValueError("Test set changed")
    print("Paired kernel settings, scoring, archived outputs and held-out file match.", flush=True)


def stage_kernel(owner, phase, folder):
    """Build the same private kernel for offline validation and an explicit push."""
    if phase == "four":
        from verify_checkpoints import verify
        verify("random_control", DATA)
    if phase != "smoke":
        check_comparison()
    inputs = PHASES[phase]
    refs = [owner + "/" + slug(name) for name in inputs]
    hashes = {c: {p.name: sha(p) for p in input_files(c)} for c in inputs}
    if phase == "four":
        original = json.loads((DATA / "kaggle_evaluation" / "run_manifest.json").read_text())
        if not original.get("finished") or original["inputs"] != {
                key: hashes[key] for key in PHASES["evaluation"]}:
            raise ValueError("Inputs differ from the original paired evaluation.")
    script = (ROOT / "src" / "04_evaluate_kaggle.py").read_text(encoding="utf-8")
    if phase == "four":
        check_four_parity(script, original)
    bootstrap = (ROOT / "src" / "kaggle_bootstrap.py").read_text(encoding="utf-8")
    source = f"PHASE = {phase!r}\nHASHES = {hashes!r}\n" + bootstrap + "\n" + script
    compile(source, "evaluate.py", "exec")
    (folder / "evaluate.py").write_text(source, encoding="utf-8")
    metadata = {"id": owner + "/" + slug(phase), "title": "THRIVE ADE " + phase.title(),
                "code_file": "evaluate.py", "language": "python", "kernel_type": "script",
                "is_private": True, "enable_internet": True, "enable_gpu": True, "dataset_sources": refs}
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata))
    return metadata


def push(api, owner, phase, folder, after_complete=False):
    metadata = stage_kernel(owner, phase, folder)
    for ref in metadata["dataset_sources"]:
        if str(call(api.dataset_status, ref)).lower() != "ready":
            raise RuntimeError(f"Input pending: {ref}")
    if phase == "four":
        state = str(watch_status(api, metadata["id"]).status).split(".")[-1].lower()
        if state == "complete" and after_complete:
            print("Submitting a new version after preserving the completed run.", flush=True)
        elif state not in {"cancel_acknowledged", "canceled", "cancelled", "error", "failed"}:
            raise RuntimeError("Refusing to supersede an active, complete or unknown job: " + state)
        if (DATA / "kaggle_four").exists():
            raise FileExistsError("Four-model results directory already exists")
        print("Prepared source SHA-256", hashlib.sha256(
            (folder / metadata["code_file"]).read_text(encoding="utf-8").strip().encode()).hexdigest(),
            flush=True)
    result = call(api.kernels_push, str(folder), acc="NvidiaTeslaT4")
    print(result.url, result.versionNumber, result.error, result.invalidDatasetSources)
    if result.error or result.invalidDatasetSources:
        raise RuntimeError("Kaggle rejected the kernel.")
    if phase == "four":
        log_watch(f"Kaggle accepted private {metadata['id']}/{result.versionNumber}. Awaiting execution.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "upload", "check", "push", "status", "fetch", "watch", "stream"])
    p.add_argument("name", choices=[*FOUR, *PHASES])
    p.add_argument("--version", type=int, help="Pin status, stream, watch or fetch to a specific version")
    p.add_argument("--after-complete", action="store_true",
                   help="Allow a fresh four-model version after separately saving the previous outputs")
    args = p.parse_args()
    if args.after_complete and (args.name != "four" or args.action != "push"):
        p.error("--after-complete only applies to push four")
    if args.version is not None and (args.version < 1 or args.action not in {"status", "watch", "fetch", "stream"}):
        p.error("Use a positive version for status, watch, fetch or stream")
    if (args.action in ("upload", "check")) != (args.name in FOUR):
        p.error("upload/check take dataset names. All other actions take kernel names.")
    if args.action == "prepare":
        with tempfile.TemporaryDirectory() as tmp:
            metadata = stage_kernel("offline", args.name, Path(tmp))
            print("Offline assembly passed. No upload or launch.", metadata["dataset_sources"])
        return
    from kaggle import api
    owner = call(api.get_config_value, "username")
    if not owner:
        raise RuntimeError("Authenticate the Kaggle CLI before using it.")
    ref = owner + "/" + slug(args.name)
    if args.version is not None:
        ref += "/" + str(args.version)
    with tempfile.TemporaryDirectory() as tmp:
        if args.action == "upload":
            upload(api, ref, args.name, Path(tmp))
        elif args.action == "push":
            push(api, owner, args.name, Path(tmp), args.after_complete)
        elif args.action == "check":
            print(ref, call(api.dataset_status, ref))
        elif args.action == "stream":
            for event in call(api.kernels_logs_stream, ref):
                print(event.get("data", "").encode("ascii", "replace").decode()[:800], flush=True)
        elif args.action == "status":
            result = call(api.kernels_status, ref)
            print(ref, result.status, getattr(result, "failure_message", ""), flush=True)
            print(call(api.kernels_logs, ref)[-4000:])
        else:
            if args.action == "watch":
                previous = None
                while True:
                    result = watch_status(api, ref)
                    state = str(result.status).split(".")[-1].lower()
                    if state != previous:
                        log_watch(f"Kaggle {ref} status {state}.")
                        previous = state
                    if state == "complete":
                        break
                    if state not in ("running", "queued", "starting", "pending"):
                        print(call(api.kernels_logs, ref)[-5000:])
                        raise RuntimeError(f"Kernel ended in state {state}")
                    time.sleep(35)
            dest = DATA / ("kaggle_" + args.name)
            if args.name == "four":
                if args.action == "fetch" and str(watch_status(api, ref).status).split(".")[-1].lower() != "complete":
                    raise RuntimeError("Cannot fetch an incomplete four-model evaluation")
                if dest.exists():
                    raise FileExistsError("Refusing to overwrite " + str(dest))
                with tempfile.TemporaryDirectory(dir=DATA, prefix=".fetch-four-") as staging:
                    scratch = Path(staging) / "outputs"
                    scratch.mkdir()
                    call(api.kernels_output, ref, path=str(scratch), quiet=True, file_pattern=r".*\.jsonl?$")
                    required = {"run_manifest.json", "final_results.json", "eval_predictions.jsonl",
                                *(key + "_raw.json" for key in FOUR)}
                    if any(not (scratch / name).is_file() or not (scratch / name).stat().st_size
                           for name in required):
                        raise RuntimeError("Incomplete four-model output download")
                    manifest = json.loads((scratch / "run_manifest.json").read_text())
                    if not manifest.get("finished") or manifest.get("conditions") != list(FOUR):
                        raise RuntimeError("Wrong or unfinished four-model run")
                    scratch.rename(dest)
                log_watch(f"Retrieved {ref} into {dest}. Pending independent audit.")
                return
            dest.mkdir(exist_ok=True)
            print(call(api.kernels_output, ref, path=str(dest), quiet=True, file_pattern=r".*\.jsonl?$"))


if __name__ == "__main__":
    main()
