"""Run all original pytest modules offline. Use the project's .venv with -B.

Default: check the actual live tree, including the historic pre-submission guard.
--phase-b-fixture: separately replay that guard's five tests against their original
pre-submission inputs in an ephemeral fixture. Never overwrite live artifacts.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import site
import sys
import tempfile
from datetime import datetime


ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "data/upgrade_v2"
PACK = ROOT / "data/submission_pack"
QA = PACK / "qa/pytest"
HISTORIC = Path("src/upgrade_v2/test_phase_b_train.py")


def guard(event, args):
    if event in ("socket.connect", "socket.sendto", "socket.getaddrinfo",
                 "socket.gethostbyname", "socket.gethostbyaddr", "socket.bind",
                 "subprocess.Popen", "os.system"):
        raise PermissionError(f"Offline test runner blocked {event}")
    if event == "open":
        path, _, flags = args
        if not flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
            return
        paths = [path]
    elif event in ("os.remove", "os.rmdir", "os.utime", "os.chmod", "os.truncate", "os.mkdir"):
        paths = [args[0]]
        if event == "os.mkdir" and Path(os.fsdecode(paths[0])).is_dir():
            return  # utils.py calls mkdir(exist_ok=True) on the existing data folder.
    elif event == "os.rename":
        paths = args[:2]
    else:
        return
    for item in paths:
        if isinstance(item, int) or os.fsdecode(item).lower() in (os.devnull.lower(), r"\\.\nul"):
            continue
        path = Path(os.fsdecode(item)).resolve()
        if str(path).lower() == r"\\.\nul":
            continue
        if not path.is_relative_to(QA):
            raise PermissionError(f"Test write outside QA directory: {event}, {path}")


def configure():
    sys.dont_write_bytecode = True
    if sys.prefix != str(ROOT / ".venv"):
        raise SystemExit("Use .venv/Scripts/python.exe -B for the project's dependency versions.")
    QA.mkdir(parents=True, exist_ok=True)
    for key in ("ADAPTION_API_KEY", "KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN",
                "PYTEST_ADDOPTS", "PYTEST_PLUGINS"):
        os.environ.pop(key, None)
    os.environ.update(PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHON_DOTENV_DISABLED="1",
                      HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="", TMP=str(QA), TEMP=str(QA))
    sys.path.append(site.getusersitepackages())  # Local pytest follows all project dependencies.
    sys.addaudithook(guard)
    tempfile.tempdir = str(QA)
    original = tempfile.mkdtemp

    def in_qa(suffix=None, prefix=None, dir=None):
        # Two suites explicitly request TemporaryDirectory(dir=data/upgrade_v2).
        if dir is not None and Path(dir).resolve() == V2:
            dir = QA
        return original(suffix=suffix, prefix=prefix, dir=dir)

    tempfile.mkdtemp = in_qa


def fixture(root):
    """Copy exact source bytes and prerequisite artifacts. No post-launch checkpoints."""
    reference = json.loads((V2/"immutable_reference.json").read_bytes())["files"]
    backups = {"ABSTRACT_DRAFT.md": PACK/"ABSTRACT_DRAFT_v1_backup.md",
               "EXPERIMENT_PROTOCOL.md": PACK/"qa/EXPERIMENT_PROTOCOL_v1_backup.md"}
    for name, (digest, mtime) in reference.items():
        src = backups.get(name, ROOT/name)
        if not (ROOT/name).is_file() or name not in backups and (ROOT/name).stat().st_mtime_ns != mtime:
            raise RuntimeError(f"Live data changed: {name}")
        if hashlib.sha256(src.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Archive source mismatch: {name}")
        target = root/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(src, target)
        if name in backups:  # Only restore recorded metadata inside this temporary fixture.
            os.utime(target, ns=(target.stat().st_atime_ns, mtime))
    paths = [ROOT/HISTORIC, ROOT/"src/verify_checkpoints.py", ROOT/"data/held_out_test.jsonl",
             V2/"immutable_reference.json", V2/"handoff_checks.json"]
    paths.extend(ROOT/"src/upgrade_v2"/f"{name}.py"
                 for name in ("stage", "report", "check_run", "phase_b_train"))
    paths.extend(p for p in (V2/"phase_b_datasets").iterdir() if p.is_file())
    for source in paths:
        target = root/source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        if source.read_bytes() != target.read_bytes():
            raise RuntimeError(f"Fixture copy mismatch: {source.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase-b-fixture", action="store_true")
    historical = parser.parse_args().phase_b_fixture
    os.chdir(ROOT)
    configure()
    import pytest
    label = "historical_phase_b_fixture" if historical else "live"
    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%f%z")
    xml = QA / f"{label}_{stamp}.xml"
    with tempfile.TemporaryDirectory(prefix="fixture_") as tmp:
        if historical:
            project = Path(tmp)
            fixture(project)
            modules = [project/HISTORIC]
        else:
            project = ROOT
            modules = sorted(p for folder in (ROOT/"tests", ROOT/"src") for p in folder.rglob("*.py")
                             if p.name.startswith("test_") or p.stem.endswith("_test"))
            if len(modules)<8:
                raise RuntimeError("Some historical test modules are missing")
        print(label, len(modules), "test modules", xml, flush=True)
        code = pytest.main(["-p","no:cacheprovider","--tb=short","-ra","--rootdir",str(project),
                            "--junitxml",str(xml), *map(str, modules)])
    return int(code)


if __name__=="__main__":
    raise SystemExit(main())
