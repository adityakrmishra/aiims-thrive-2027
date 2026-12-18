"""Prepended to the evaluator for private Kaggle runs only."""
import hashlib
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys


def input_arguments(phase, hashes, root):
    expected = {"smoke": ("baseline",), "evaluation": ("baseline", "verified"),
                "four": ("clean", "baseline", "random_control", "verified")}
    if tuple(hashes) != expected[phase]:
        raise ValueError(f"Wrong input set or order for {phase}")
    args = ["ade", "--output-dir", "/kaggle/working"]
    configs = list(root.rglob("adapter_config.json"))
    for condition, files in hashes.items():
        slug = condition.replace("_", "-")
        folders = [p.parent for p in configs if p.parent.name == "thrive-ade-" + slug]
        if len(folders) != 1:
            raise RuntimeError(f"Expected one {condition} adapter, got {folders}")
        folder = folders[0]
        for name, digest in files.items():
            if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"Input digest mismatch in {condition}/{name}")
        args.extend(["--" + slug + "-checkpoint", str(folder)])
        if condition == "verified":
            args.extend(["--test-file", str(folder / "held_out_test.jsonl")])
    if phase == "smoke":
        args.append("--smoke-only")
    elif phase == "four":
        args.append("--four")
    return args


def prepare_kaggle(phase, hashes):
    root = Path("/kaggle/input")
    if not root.is_dir():
        raise RuntimeError("Run this entry point on Kaggle only.")
    args = input_arguments(phase, hashes, root)
    print("Validated private inputs for", phase, flush=True)
    os.environ.update(HF_HOME="/kaggle/temp/ade-hf", HF_HUB_DISABLE_XET="1",
                      HF_HUB_DOWNLOAD_TIMEOUT="300", TOKENIZERS_PARALLELISM="false")
    # Kaggle's preinstalled torchao 0.10 fails PEFT's version check even
    # for nonquantized weights. Remove it only in this ephemeral kernel.
    try:
        if importlib.metadata.version("torchao") == "0.10.0":
            subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], check=True)
    except importlib.metadata.PackageNotFoundError:
        pass
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "transformers==5.13.0", "peft==0.19.1", "accelerate>=1.10,<2"],
                   check=True)
    return args


if __name__ == "__main__":
    sys.argv = prepare_kaggle(PHASE, HASHES)
