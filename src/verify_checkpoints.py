"""Read-only local check of ADE training state, downloaded archives and PEFT adapters."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np


DATA = Path(__file__).resolve().parents[1] / "data"
SOURCE = {
    "baseline": ("ade-baseline", "noisy_train.jsonl", 17761, "750728d98947475f2a43f6920eb83ba4953aac4676df299e69d31685588c8c2d"),
    "verified": ("ade-verified", "verified_train.jsonl", 14209, "a1ba063915725e15e498ca9f6d79e3358b6353ce5f9af21a896c05b69859beaa"),
    "clean": ("ade-clean", "baseline_train.jsonl", 17761, "f3aa046f997ce74cd34e08c47e365a40083ec9e0fea99bde7339e3861a75f06c"),
    "random_control": ("ade-random-control", "random_control_train.jsonl", 14209, "dbdada2a96864193b96eb4ff308c9c50c4ace6e8f8e58d7abce73f0a82d0b143"),
}
TEST_SHA = "a974e2868d9f1077b6b5e30f90b64a03a4bcab41c313977e18b81fb02335f1ae"
ORIGINAL = {
    "baseline": "8ddb2e409861c74411d4e8626b52f7812810bae7b847f81fdccf1083102fad37",
    "verified": "686b8546e701cdee41e7d5c4162e00899b1b0da84bab2a74557ff5935bda8208",
}
COMMON = ("config.json", "tokenizer_config.json", "tokenizer.json", "chat_template.jinja",
          "special_tokens_map.json", "preprocessor_config.json", "processor_config.json")
WEIGHTS = "adapter_model.safetensors"
FILES = {*COMMON, "adapter_config.json", WEIGHTS, "README.md", "trainer_state.json"}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_archive(archive, directory):
    """Read every member from the archive and compare it to the local extraction."""
    def tar(mode, *args):
        return subprocess.run(["tar", mode, str(archive), *args], check=True,
                              stdout=subprocess.PIPE).stdout

    names = tar("-tf").decode().splitlines()
    files = [n for n in names if n not in (".", "./")]
    require(len(files) == len(FILES) and {n.removeprefix("./") for n in files} == FILES,
            f"{archive}: unexpected members {names}")
    require({p.name for p in directory.iterdir()} == FILES, f"{directory}: extracted inventory")
    for name in files:
        path = directory / name.removeprefix("./")
        require(path.is_file() and not path.is_symlink() and path.stat().st_size, str(path))
        require(hashlib.sha256(tar("-xOf", name)).hexdigest() == sha(path),
                f"{path}: archive and extraction differ")


def tensor_layout(path):
    """Inspect the safetensors header and contiguous F32 payload without loading a model."""
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        require(0 < n < path.stat().st_size - 8, f"{path}: header length")
        header = json.loads(f.read(n))
        header.pop("__metadata__", None)
        require(len(header) == 192, f"{path}: tensor count {len(header)}")
        offset = 0
        layout = {}
        for key, spec in sorted(header.items(), key=lambda item: item[1]["data_offsets"][0]):
            start, end = spec["data_offsets"]
            shape = spec["shape"]
            require(spec["dtype"] == "F32" and len(shape) == 2 and min(shape) > 0 and
                    start == offset and end - start == 4 * math.prod(shape), f"{path}: {key}")
            require(key.endswith((".lora_A.weight", ".lora_B.weight")), f"not LoRA: {key}")
            payload = f.read(end - start)
            require(len(payload) == end - start and np.isfinite(np.frombuffer(payload, "<f4")).all(),
                    f"{path}: incomplete or nonfinite tensor {key}")
            layout[key] = (spec["dtype"], shape)
            offset = end
        require(not f.read(1), f"{path}: extra bytes after tensors")
        return layout


def settings(entry):
    requested = dict(entry["requested_config"])
    require(requested.pop("dataset_id") == entry["dataset_id"], "dataset ID mismatch")
    actual = dict(entry["best_hyperparams"])
    actual["lora_trainable_modules"] = sorted(actual["lora_trainable_modules"].split(","))
    return requested, actual


def verify(through, data=DATA):
    state = json.loads((data / "trained_models.json").read_bytes())
    require(sha(data / "held_out_test.jsonl") == TEST_SHA, "held-out set changed")
    expected = settings(state["baseline"])
    require(expected[0]["hyperparams"] == state["shared_protocol"]["shared_hyperparams"],
            "shared training settings differ from original request")
    seen_runs, seen_weights, seen_datasets = set(), set(), set()
    reference = None
    for key, (name, filename, count, source_hash) in SOURCE.items():
        entry = state[key]
        require(entry["status"] == entry["dataset_status"] == "succeeded" and
                entry["iterations_completed"] == entry["max_iterations"] == 1, f"{key}: run status")
        require(entry["source_file"] == f"data/{filename}" and sha(data / filename) == source_hash
                and entry["num_rows"] == entry["dataset_row_count"] == count, f"{key}: data")
        require(settings(entry) == expected, f"{key}: different requested or returned settings")
        directory = data / "checkpoints" / name
        archive = directory.with_suffix(".tgz")
        digest = sha(archive)
        info = entry["checkpoint_inspection"]
        require(entry["run_name"] == name and entry["checkpoint_archive"] == f"data/checkpoints/{name}.tgz"
                and info["structure_type"] == "peft_adapter", f"{key}: checkpoint identity")
        require(digest == entry["checkpoint_sha256"] == info["archive_sha256"] == ORIGINAL.get(key, digest)
                and archive.stat().st_size == entry["checkpoint_size_bytes"], f"{key}: archive hash or size")
        check_archive(archive, directory)
        cfg = json.loads((directory / "adapter_config.json").read_bytes())
        for field in ("exclude_modules", "target_modules"):
            cfg[field] = sorted(cfg[field])
        require((cfg["peft_type"], cfg["task_type"], cfg["r"], cfg["lora_alpha"]) ==
                ("LORA", "CAUSAL_LM", 16, 32), f"{key}: adapter config")
        layout = tensor_layout(directory / WEIGHTS)
        current = (cfg, layout, {p: sha(directory / p) for p in COMMON})
        if reference is None:
            reference = current
        for component, a, b in zip(("PEFT config", "tensor layout", "base/tokenizer files"),
                                   current, reference, strict=True):
            require(a == b, f"{key}: {component} differs from baseline")
        weights = sha(directory / WEIGHTS)
        for seen, value in ((seen_runs, entry["experiment_id"]), (seen_datasets, entry["dataset_id"]),
                            (seen_weights, weights)):
            require(value and value not in seen, f"{key}: missing or duplicate identifier/weights")
            seen.add(value)
        trainer = json.loads((directory / "trainer_state.json").read_bytes())
        print(f"{key} OK  {entry['experiment_id']}  {count} rows  {archive.stat().st_size} bytes")
        print(f"  archive SHA-256 {digest}\n  adapter SHA-256 {weights}")
        print(f"  {len(FILES)} files matched, {len(layout)} finite F32 tensors, LoRA r=16 alpha=32,"
              f" epoch={trainer.get('epoch')} steps={trainer.get('global_step')}"
              f" batch={trainer.get('train_batch_size')}")
        if key == through:
            break
    print("Matched archive contents:", ", ".join(sorted(FILES)))
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", required=True, choices=("verified", "clean", "random_control"))
    verify(parser.parse_args().through)
