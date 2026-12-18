"""Private PHEE inference. Run prepare, upload, push, watch, verify once in order.

Only prepare and verify are offline. A disconnected watcher can be resumed by
running watch again. The program refuses duplicate submission. No optimizer,
training client, ADE examples or external gold labels participate in inference.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from phase_b_stage import (ADAPTER, APPROVED, COMMON, PARITY, fp16_digest, normalized_config,
                           now, reference)
from stage import DATA, OUT, OWNER, call, read, rows, sha, write
from verify_checkpoints import WEIGHTS, check_archive, require, tensor_layout

ROOT = OUT/"external_phee_github"
TEST = ROOT/"evaluation.jsonl"
STAGING = ROOT/"staging"
DATASET = STAGING/"dataset"
KERNEL = STAGING/"kernel"
RESULTS = ROOT/"kaggle"
BLIND = "pheesentences.jsonl"
PHASE_A = ("clean","noisy","random_control","verified")
NAMES = PHASE_A + tuple(APPROVED)


def log(message):
    ROOT.mkdir(parents=True, exist_ok=True)
    line = f"- **{now()}** External PHEE. {message}"
    print(line, flush=True)
    with (ROOT/"PROGRESS.md").open("a", encoding="utf8") as f:
        f.write(line+"\n")


def blind_records(records):
    require(records and all(type(r["id"]) is int and r["id"] == i
            and isinstance(r["text"], str) and r["text"].strip()
            and type(r["label"]) is int and r["label"] in (0,1)
            for i,r in enumerate(records)), "Invalid evaluation data")
    require({r["label"] for r in records} == {0,1}, "External set must contain both classes")
    unique = {" ".join(r["text"].casefold().split()) for r in records}
    require(len(unique) == len(records), "Duplicate normalized sentences")
    return b"".join((json.dumps(dict(id=i,text=r["text"]), ensure_ascii=False)+"\n").encode()
                    for i,r in enumerate(records))


def checkpoint_plan(deep=False):
    a = reference()
    b_dir = OUT/"kaggle_phase_b"
    receipt = read(b_dir/"download_receipt.json")
    require(sha(b_dir/"manifest.json") == receipt["files"]["manifest.json"], "Changed Phase B manifest")
    b = read(b_dir/"manifest.json")
    require(all(a[k] == b[k] for k in PARITY), "Phase A and B inference settings differ")
    require(a["generation"] == dict(do_sample=False,temperature=0.0,max_new_tokens=8)
            and a["dtype"] == "float16" and not a["enable_thinking"] and not a["synthetic_only"],
            "Unexpected original inference settings")
    old = read(DATA/"trained_models.json")
    recent = read(OUT/"trained_models_phase_b.json")
    b_audit = read(OUT/"phase_b_checkpoint_audit.json")
    require(sha(OUT/"trained_models_phase_b.json") == b_audit["metadata_sha256"]
            and sha(DATA/"trained_models.json") == recent["original_sha256"],
            "Training provenance mismatch")
    a_ds = read(OUT/"staging/logits/kernel/kernel-metadata.json")["dataset_sources"]
    b_ds = read(OUT/"staging_phase_b/kernel/kernel-metadata.json")["dataset_sources"]
    require(len(set(a_ds)) == 4 and len(b_ds) == 1 and
            all(d.startswith(OWNER+"/") for d in a_ds+b_ds), "Prior mount references changed")
    root = DATA/"checkpoints/ade-baseline"
    reference_layout = tensor_layout(root/WEIGHTS)
    params = normalized_config(root)
    packages = {k:a["packages"][k] for k in ("transformers","peft","accelerate")}
    require(all(b["packages"][k] == v for k,v in packages.items()), "Package drift")
    plan = dict(conditions=list(NAMES), archives={}, inputs={}, weights={}, mounts={},
                sources=a_ds+b_ds, parity={k:a[k] for k in PARITY}, packages=packages)
    for name in NAMES:
        alias = "baseline" if name == "noisy" else name
        if name in PHASE_A:
            run = old[alias]
            archive = DATA.parent/run["checkpoint_archive"]
            digest = run["checkpoint_sha256"]
            require(digest == run["checkpoint_inspection"]["archive_sha256"], name+" training check")
            slug = "thrive-ade-"+alias.replace("_","-")
            require(OWNER+"/"+slug in a_ds, name+" original dataset missing")
            ref = a
        else:
            run = recent["runs"][name]
            archive = OUT/"checkpoints_phase_b"/(name+".tgz")
            digest = run["archive_sha256"]
            require(digest == b["archive_sha256"][name] == b_audit["phase_b"][name]["archive_sha256"],
                    name+" training check")
            slug = b_ds[0].split("/")[1]
            ref = b
        folder = archive.with_suffix("")
        require(run["status"] == "succeeded" and sha(archive) == digest, name+" archive SHA-256 mismatch")
        if deep:
            check_archive(archive,folder)
        require(normalized_config(folder) == params and tensor_layout(folder/WEIGHTS) == reference_layout,
                name+" PEFT or LoRA tensor layout drift")
        files = {k:sha(folder/k) for k in (*ADAPTER,*COMMON)}
        require(all(ref["inputs"][alias][k] == v for k,v in files.items()), name+" changed inference input")
        fingerprint = fp16_digest(folder/WEIGHTS)
        require(fingerprint == ref["loaded_adapter_sha256"][alias]
                and fingerprint not in plan["weights"].values(), name+" FP16 fingerprint changed or reused")
        plan["archives"][name] = digest
        plan["weights"][name] = fingerprint
        plan["inputs"][name] = files
        plan["mounts"][name] = dict(slug=slug, files={
            k:name+"--"+k if name not in PHASE_A and k in ADAPTER else k for k in files})
    return plan


def kernel_source(plan):
    bootstrap = (HERE.parents[1]/"kaggle_bootstrap.py").read_text(encoding="utf8")
    setup = bootstrap[:bootstrap.index("def input_arguments")] + bootstrap[
        bootstrap.index("def prepare_kaggle"):bootstrap.index('if __name__ == "__main__"')]
    setup = setup.replace("accelerate>=1.10,<2", "accelerate==1.15.0")
    v4 = (HERE.parents[1]/"04_evaluate_kaggle.py").read_text(encoding="utf8").split("def main():")[0]
    score = (HERE.parent/"logits_job.py").read_text(encoding="utf8").split("def run_logits():")[0]
    prior = OUT/"staging/logits/kernel/run.py"
    phase_b = OUT/"staging_phase_b/kernel/run.py"
    require(sha(prior) == read(prior.parents[1]/"push_started.json")["sha"]
            and sha(phase_b) == read(OUT/"kaggle_phase_b/download_receipt.json")["kernel_sha256"],
            "Archived source digest mismatch")
    for p in (prior,phase_b):
        source = p.read_text(encoding="utf8")
        require(score in source and v4 in source, "Inference code differs from "+str(p))
    require(setup in phase_b.read_text(encoding="utf8"), "Changed dependencies")
    code = "\n".join([f"PLAN={plan!r}", setup, v4, score, (HERE/"runner.py").read_text(encoding="utf8")])
    compile(code, "run.py", "exec")
    return code


def stage_or_check(action):
    records = rows(TEST)
    blob = blind_records(records)
    plan = checkpoint_plan(deep=action in ("prepare","verify"))
    plan.update(n=len(records), blind_sha256=hashlib.sha256(blob).hexdigest())
    code = kernel_source(plan)
    slug = "thrive-phee-"+hashlib.sha256(code.encode()).hexdigest()[:12]
    ds = dict(id=OWNER+"/"+slug+"-input",title=slug.replace("-"," ").title()+" Input",
              licenses=[{"name":"other"}])
    kernel = dict(id=OWNER+"/"+slug,title=slug.replace("-"," ").title(),code_file="run.py",
                  language="python",kernel_type="script",is_private=True,enable_gpu=True,
                  enable_internet=True,dataset_sources=[ds["id"], *plan["sources"]])
    local = dict(test_sha256=sha(TEST), dataset_manifest_sha256=sha(ROOT/"dataset_manifest.json"),
                 kernel_sha256=hashlib.sha256(code.encode()).hexdigest(), **plan)
    if action == "prepare":
        require(not (STAGING/"upload_started.json").exists(), "Upload already requested")
        for path in (KERNEL,DATASET):
            path.mkdir(parents=True,exist_ok=True)
        for file,obj in [(DATASET/"dataset-metadata.json",ds),(KERNEL/"kernel-metadata.json",kernel),
                         (STAGING/"plan.json",local)]:
            if not file.exists():
                write(file,obj)
        for file,payload in ((DATASET/BLIND,blob),(KERNEL/"run.py",code.encode())):
            if not file.exists():
                with file.open("xb") as f:
                    f.write(payload)
    require(read(STAGING/"plan.json") == local and read(KERNEL/"kernel-metadata.json") == kernel
            and read(DATASET/"dataset-metadata.json") == ds, "Changed staged metadata")
    require({p.name for p in DATASET.iterdir()} == {BLIND,"dataset-metadata.json"} and
            {p.name for p in KERNEL.iterdir()} == {"kernel-metadata.json","run.py"}, "Unexpected staging file")
    require((DATASET/BLIND).read_bytes() == blob and sha(KERNEL/"run.py") == local["kernel_sha256"],
            "Changed input bytes")
    return local, kernel


def private_ready(api,sources):
    """Confirm all active input mounts still belong to this private workspace."""
    for trial in range(30):
        try:
            status = call(api.dataset_status,sources[0])
        except Exception as e:
            if trial >= 4 or getattr(getattr(e,"response",None),"status_code",None) != 403:
                raise
            status = "pending"
        require(status not in ("failed","error"),"PHEE dataset preparation failed")
        if status == "ready":
            remaining = set(sources)
            for page in range(1,11):
                datasets = call(api.dataset_list,mine=True,page=page)
                if not datasets:
                    break
                for d in datasets:
                    if d and d.ref in remaining:
                        require(d.is_private,"Public input refused "+d.ref)
                        remaining.remove(d.ref)
                if not remaining:
                    log("Kaggle reports PHEE ready and all six inputs private")
                    return
        time.sleep(10)
    raise TimeoutError("Kaggle has not confirmed input readiness and privacy")


def remote_matches(kernel):
    folder = STAGING/"remote"
    info = read(folder/"kernel-metadata.json")
    require(info["id"] == kernel["id"] and info["is_private"] and info["machine_shape"]=="NvidiaTeslaT4"
            and sorted(info["dataset_sources"]) == sorted(kernel["dataset_sources"]),
            "Unexpected Kaggle mounts, visibility or machine")
    require((folder/info["code_file"]).read_text(encoding="utf8") ==
            (KERNEL/"run.py").read_text(encoding="utf8"),"Remote source changed")


def join_rows(records,predictions):
    """Maintain byte-preserved raw downloads, adding labels and metadata only on the local copy."""
    joined = []
    for i,(item,pred) in enumerate(zip(records,predictions,strict=True)):
        require(type(pred["id"]) is int and item["id"] == pred["id"] == i and
                pred["gold"] is None and "negated" not in pred and "speculative" not in pred,
                "Unpaired or unblinded record "+str(i))
        row = {**pred, "gold":item["label"]}
        for field in ("negated","speculative"):
            if field in item:
                require(type(item[field]) is bool, "Invalid annotation "+field)
                row[field] = item[field]
        joined.append(row)
    return joined


def check_or_join(plan,ref,create=False):
    raw = RESULTS/"raw"
    manifest = read(raw/"manifest.json")
    require(manifest["finished"] and "T4" in manifest["gpu"]
            and all(manifest[k] == v for k,v in plan["parity"].items())
            and manifest["label_access"] is False and manifest["blind_sha256"] == plan["blind_sha256"]
            and manifest["test_rows"] == plan["n"] and manifest["archive_sha256"] == plan["archives"]
            and manifest["loaded_adapter_sha256"] == plan["weights"]
            and manifest["inputs"] == plan["inputs"] and manifest["conditions"] == list(NAMES),
            "Inference metadata mismatch")
    require(any(p.stat().st_size for p in raw.glob("*.log")), "Missing Kaggle log")
    gold = rows(TEST)
    hashes = {}
    for name in NAMES:
        path = raw/(name+".jsonl")
        require(sha(path) == manifest["outputs"][path.name],name+" raw hash mismatch")
        samples = join_rows(gold,rows(path))
        checks = manifest["mass_checks"][name]
        masses = [r["raw_yes_no_mass"] for r in samples]
        require(checks["token_ids"] == {"Yes":9175,"No":2665," Yes":7179," No":2233}
                and checks["mass_min"] == min(masses) and checks["mass_max"] == max(masses)
                and 0 < min(masses) <= max(masses) <= 1+1e-12
                and manifest["cuda_allocated_after_unload"][name] >= 0, name+" mass or unload check")
        dest = RESULTS/path.name
        payload = b"".join((json.dumps(r,allow_nan=False)+"\n").encode() for r in samples)
        if create and not dest.exists():
            with dest.open("xb") as f:
                f.write(payload)
        require(dest.read_bytes() == payload,name+" local join differs")
        hashes[path.name] = sha(dest)
    joined = dict(manifest, test_sha256=plan["test_sha256"], dataset_manifest_sha256=plan["dataset_manifest_sha256"],
                  raw_outputs=manifest["outputs"], outputs=hashes,
                  local_join="Only gold and annotated subgroup flags added locally by ID",ref=ref)
    target = RESULTS/"manifest.json"
    if create and not target.exists():
        write(target,joined)
    require(read(target) == joined,"Joined manifest differs")
    receipt = dict(ref=ref,kernel_sha256=plan["kernel_sha256"],
                   files={str(p.relative_to(RESULTS).as_posix()):sha(p)
                          for p in RESULTS.rglob("*") if p.is_file() and p.name!="download_receipt.json"})
    target = RESULTS/"download_receipt.json"
    if create and not target.exists():
        write(target,receipt)
    require(read(target) == receipt,"Output inventory or hash differs")


def watch(api,action,ref,kernel,plan):
    if action == "stream":
        for event in call(api.kernels_logs_stream,ref):
            line = event.get("data","").strip()
            if ("Decoded" in line or "FP16 adapter" in line or "released" in line or
                    line.startswith(("Starting","Validated","Completed","RuntimeError","Traceback","ValueError"))):
                print(line[:300],flush=True)
        return
    if action == "watch":
        call(api.kernels_pull,ref,path=str(STAGING/"remote"),metadata=True,quiet=True)
        remote_matches(kernel)
        log("Checked remote script, mounts, T4 and privacy for "+ref)
    prev = None
    while True:
        from requests.exceptions import ConnectionError, Timeout
        for n in range(5):
            try:
                status = call(api.kernels_status,ref)
                break
            except (ConnectionError,Timeout):
                if n == 4:
                    raise
                log("Read interrupted. Checking existing version only.")
                time.sleep(10*(n+1))
        state = str(status.status).split(".")[-1].lower()
        if state != prev:
            log(f"{ref} {state} {getattr(status,'failure_message','') or ''}")
            prev = state
        if action == "status":
            return
        if state == "complete":
            break
        if state not in ("running","queued","pending","starting"):
            error = call(api.kernels_logs,ref)
            (STAGING/"failed.log").write_text(error,encoding="utf8")
            raise RuntimeError(state+" "+error[-2000:])
        time.sleep(35)
    require(not (RESULTS/"download_receipt.json").exists(),"Already downloaded. Run verify instead")
    raw = RESULTS/"raw"
    raw.mkdir(parents=True,exist_ok=True)
    call(api.kernels_output,ref,path=str(raw),file_pattern=r"\.jsonl?$",quiet=True)
    if not any(p.stat().st_size for p in raw.glob("*.log")):
        (raw/"kaggle.log").write_text(call(api.kernels_logs,ref),encoding="utf8")
    check_or_join(plan,ref,create=True)
    log(f"Verified original downloads from {ref} and aligned {plan['n']} local labels per model. Score audit pending.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","upload","push","watch","stream","status","verify"))
    action = parser.parse_args().action
    plan,kernel = stage_or_check(action)
    if action=="prepare":
        log(f"All eight archive contents, digests and distinct FP16 fingerprints match prior runs. "
            f"Prepared {plan['n']} blinded rows. Kernel SHA-256 {plan['kernel_sha256']}. No submission.")
        return
    if action not in ("upload","push"):
        ref = read(STAGING/"version.json")["ref"]
        require(ref.rsplit("/",1)[0]==kernel["id"] and ref.rsplit("/",1)[1].isdigit()
                and read(STAGING/"push_started.json")["sha256"]==plan["kernel_sha256"],"Wrong version")
    if action=="verify":
        remote_matches(kernel)
        check_or_join(plan,ref)
        log("Rechecked all eight checkpoint archives, private remote source and local output hashes for "+ref)
        return
    from kaggle import api
    require(call(api.get_config_value,"username")==OWNER,"Unexpected Kaggle account")
    refs = kernel["dataset_sources"]
    if action=="upload":
        write(STAGING/"upload_started.json",dict(time=now(),ref=refs[0]))
        result = call(api.dataset_create_new,str(DATASET),public=False,quiet=True,convert_to_csv=False)
        log(f"Private dataset {refs[0]} response {result.status} {result.error or ''}")
        if result.error:
            raise RuntimeError(result.error)
        private_ready(api,refs)
    elif action=="push":
        require(read(STAGING/"upload_started.json")["ref"]==refs[0],"Dataset changed")
        private_ready(api,refs)
        gpu = call(api.quota_view).gpu_quota
        require(not gpu.is_pay_to_scale_enabled and gpu.time_used+gpu.time_reserved<gpu.total_time_allowed,
                "No free Kaggle GPU quota or pay-to-scale enabled")
        log(f"Free T4 quota checked before submission {gpu}")
        write(STAGING/"push_started.json",dict(time=now(),sha256=plan["kernel_sha256"]))
        result = call(api.kernels_push,str(KERNEL),acc="NvidiaTeslaT4")
        log(f"Private Kaggle evaluation {result.url} version {result.versionNumber}, "
            f"errors {result.error or ''} {result.invalidDatasetSources}")
        if result.error or result.invalidDatasetSources or not result.versionNumber:
            raise RuntimeError("Submission rejected")
        write(STAGING/"version.json",dict(ref=kernel["id"]+"/"+str(result.versionNumber)))
    else:
        watch(api,action,ref,kernel,plan)


if __name__=="__main__":
    main()
