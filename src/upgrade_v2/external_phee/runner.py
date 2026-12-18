"""Appended to the pinned v4 inference helpers by stage_external.py."""


def input_arguments(phase, hashes, root):
    """Locate exact private mounts. No ADE file or PHEE annotations are used."""
    import shutil
    global CHECKPOINTS, TEST_INPUT
    matches = list(root.rglob("pheesentences.jsonl"))
    if len(matches) != 1 or hashlib.sha256(matches[0].read_bytes()).hexdigest() != PLAN["blind_sha256"]:
        raise ValueError("Wrong PHEE sentence input")
    TEST_INPUT = matches[0]
    CHECKPOINTS = {}
    for name, files in hashes.items():
        loc = PLAN["mounts"][name]
        marker = loc["files"]["adapter_model.safetensors"]
        candidates = [p.parent for p in root.rglob(marker) if p.parent.name == loc["slug"]]
        if len(candidates) != 1:
            raise ValueError("Expected a single mount for " + name + " at " + loc["slug"])
        dest = Path("/kaggle/temp/phee-adapters") / name
        dest.mkdir(parents=True, exist_ok=False)
        for key, digest in files.items():
            src = candidates[0] / loc["files"][key]
            shutil.copyfile(src, dest/key)
            if hashlib.sha256((dest/key).read_bytes()).hexdigest() != digest:
                raise ValueError("Checkpoint mismatch " + name + "/" + key)
        CHECKPOINTS[name] = dest
    return ["external-phee"]


def run_external():
    import torch
    from types import SimpleNamespace

    out = Path("/kaggle/working")
    records = list(map(json.loads, TEST_INPUT.read_bytes().splitlines()))
    if not records or len(records) != PLAN["n"] or any(
        set(r) != {"id", "text"} or type(r["id"]) is not int or r["id"] != i
        or not isinstance(r["text"], str) or not r["text"].strip() for i,r in enumerate(records)
    ):
        raise ValueError("Expected ordered ID and text only")
    settings = SimpleNamespace(base_model=MODEL_ID, batch_size=16, smoke_only=False, four=True)
    report = manifest(settings)
    if any(report[k] != v for k,v in PLAN["parity"].items()):
        raise ValueError("Model, prompt, tokenizer or generation drift")
    if not torch.cuda.is_available() or "T4" not in report["gpu"]:
        raise RuntimeError("Expected a Kaggle T4")
    for key in ("peft", "accelerate", "transformers"):
        if report["packages"][key] != PLAN["packages"][key]:
            raise ValueError("Changed package " + key)
    report.update(test_rows=len(records), blind_sha256=PLAN["blind_sha256"],
                  archive_sha256=PLAN["archives"], mass_checks={}, outputs={},
                  cuda_allocated_after_unload={}, label_access=False,
                  evaluation="Official PHEE, frozen checkpoint inference")
    texts = [r["text"] for r in records]
    loaded = report["loaded_adapter_sha256"]
    for name in FOUR:
        print("Starting", name, flush=True)
        bundle = load_model_for_inference(CHECKPOINTS[name], MODEL_ID)
        try:
            fingerprint = bundle[0].ade_weight_digest
            if fingerprint != PLAN["weights"][name] or fingerprint in loaded.values():
                raise ValueError("Wrong or repeated loaded FP16 weights for " + name)
            loaded[name] = fingerprint
            print(name, "FP16 adapter SHA-256", fingerprint, flush=True)
            report["mass_checks"][name] = score(bundle, texts, [None]*len(texts), name, out)
            p = out / (name+".jsonl")
            report["outputs"][p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
        finally:
            del bundle
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            report["cuda_allocated_after_unload"][name] = torch.cuda.memory_allocated()
            print(name, "released", report["cuda_allocated_after_unload"][name], flush=True)
    report["finished"] = datetime.now(timezone.utc).isoformat()
    with (out/"manifest.json").open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print("Completed", list(loaded), flush=True)


if __name__ == "__main__":
    FOUR = tuple(PLAN["conditions"])
    HASHES = PLAN["inputs"]
    ALIASES = {}
    prepare_kaggle("external_phee", HASHES)
    run_external()
