"""Free, non-submitting preflight checks for the staged ADE verified-pipeline."""
import ast
import importlib.util
import inspect
import io
import json
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
DATA_DIR = ROOT / "data"

sys.path.insert(0, str(SRC_DIR))


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SRC_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


finetune_mod = _load_module("finetune_mod", "03_finetune.py")
eval_mod = _load_module("eval_mod", "04_evaluate_kaggle.py")
audit_mod = _load_module("audit_mod", "05_audit_results.py")


class DataIntegrityPreflightTests(unittest.TestCase):
    """[REAL DATA] Validate Phase 1 datasets, prevalences, audit trail, and zero leakage."""

    @classmethod
    def setUpClass(cls):
        cls.baseline = pd.read_json(DATA_DIR / "baseline_train.jsonl", lines=True)
        cls.noisy = pd.read_json(DATA_DIR / "noisy_train.jsonl", lines=True)
        cls.verified = pd.read_json(DATA_DIR / "verified_train.jsonl", lines=True)
        cls.test = pd.read_json(DATA_DIR / "held_out_test.jsonl", lines=True)
        cls.audit = pd.read_json(DATA_DIR / "noise_injection_audit.jsonl", lines=True)

    def test_expected_row_counts_and_prevalences(self):
        self.assertEqual(len(self.baseline), 17761)
        self.assertEqual(self.baseline["label"].value_counts().to_dict(), {0: 14131, 1: 3630})
        self.assertAlmostEqual(3630 / 17761, 0.20438038, places=6)

        self.assertEqual(len(self.noisy), 17761)
        self.assertEqual(self.noisy["label"].value_counts().to_dict(), {0: 11993, 1: 5768})
        self.assertAlmostEqual(5768 / 17761, 0.32475649, places=6)

        self.assertEqual(len(self.verified), 14209)
        self.assertEqual(self.verified["label"].value_counts().to_dict(), {0: 11286, 1: 2923})
        self.assertAlmostEqual(2923 / 14209, 0.20571469, places=6)

        self.assertEqual(len(self.test), 3135)
        self.assertEqual(self.test["label"].value_counts().to_dict(), {0: 2494, 1: 641})
        self.assertAlmostEqual(641 / 3135, 0.20446571, places=6)

        self.assertEqual(len(self.baseline) + len(self.test), 20896)
        combined = pd.concat([self.baseline, self.test], ignore_index=True)
        self.assertEqual(combined["label"].value_counts().to_dict(), {0: 16625, 1: 4271})

    def test_audit_matches_flips_and_removal(self):
        self.assertEqual(len(self.audit), 17761)
        self.assertTrue((self.audit["was_flipped"] == (self.audit["label"] != self.audit["original_label"])).all())
        self.assertEqual(int(self.audit["was_flipped"].sum()), 3552)
        self.assertEqual(int(self.audit["flagged"].sum()), 3552)
        self.assertTrue((self.audit["was_flipped"] == self.audit["flagged"]).all())

        kept = self.audit[~self.audit["flagged"]].reset_index(drop=True)
        self.assertTrue(self.verified[["text", "label"]].equals(kept[["text", "label"]]))
        self.assertEqual(int((kept["label"] != kept["original_label"]).sum()), 0)

    def test_random_control_is_the_seeded_noisy_sample(self):
        control = pd.read_json(DATA_DIR / "random_control_train.jsonl", lines=True)
        expected = self.noisy.sample(n=len(self.verified), random_state=777).reset_index(drop=True)
        pd.testing.assert_frame_equal(control, expected)
        self.assertTrue(control["text"].is_unique)
        self.assertEqual(control["label"].value_counts().to_dict(), {0: 9523, 1: 4686})
        original = self.baseline.set_index("text")["label"].loc[control["text"]]
        self.assertEqual(int((control["label"].to_numpy() != original.to_numpy()).sum()), 2877)

    def test_no_train_test_leakage_or_internal_duplicates(self):
        for name, df in (
            ("baseline_train", self.baseline),
            ("noisy_train", self.noisy),
            ("verified_train", self.verified),
            ("held_out_test", self.test),
        ):
            self.assertEqual(df["text"].nunique(), len(df), f"Duplicate raw texts in {name}")

        test_raw = set(self.test["text"])
        test_norm = {" ".join(t.lower().split()) for t in self.test["text"]}
        for name, df in (
            ("baseline_train", self.baseline),
            ("noisy_train", self.noisy),
            ("verified_train", self.verified),
        ):
            self.assertEqual(len(set(df["text"]) & test_raw), 0, f"Exact overlap with test in {name}")
            train_norm = {" ".join(t.lower().split()) for t in df["text"]}
            self.assertEqual(len(train_norm & test_norm), 0, f"Normalized overlap with test in {name}")

    def test_prompt_completion_formatting_in_tempdir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            for src_name, expected_df in (("noisy_train.jsonl", self.noisy), ("verified_train.jsonl", self.verified)):
                out_path = tmp / f"pc_{src_name}"
                n_rows = finetune_mod.to_prompt_completion(DATA_DIR / src_name, out_path)
                self.assertEqual(n_rows, len(expected_df))
                rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(rows), len(expected_df))
                for raw_row, pc_row in zip(expected_df.itertuples(), rows):
                    self.assertEqual(set(pc_row.keys()), {"prompt", "completion"})
                    self.assertEqual(pc_row["prompt"], finetune_mod.PROMPT_TEMPLATE.format(text=raw_row.text))
                    self.assertEqual(pc_row["completion"], "Yes" if raw_row.label == 1 else "No")


class SdkAndWorkflowPreflightTests(unittest.TestCase):
    """[LOCAL + SDK SIGNATURES] Verify SDK signatures, staged CLI, comparability, and no hosted eval."""

    def test_sdk_signatures_match_script_arguments(self):
        from adaption import Adaption
        from adaption.resources.autoscientist import AutoscientistResource
        from adaption.resources.datasets.datasets import DatasetsResource

        upload_sig = inspect.signature(DatasetsResource.upload_file)
        for p in ("name", "processing_mode", "column_mapping"):
            self.assertIn(p, upload_sig.parameters)

        ds_list_sig = inspect.signature(DatasetsResource.list)
        for p in ("q", "limit"):
            self.assertIn(p, ds_list_sig.parameters)

        as_list_sig = inspect.signature(AutoscientistResource.list)
        for p in ("dataset_id", "limit"):
            self.assertIn(p, as_list_sig.parameters)

        sample_hp = {
            "training_type": "lora",
            "n_epochs": 3.0,
            "learning_rate": 1e-4,
            "batch_size": "max",
            "lora_r": 16.0,
            "lora_alpha": 32.0,
        }
        create_sig = inspect.signature(AutoscientistResource.create)
        create_kwargs = finetune_mod.build_create_kwargs("ds_dummy", "idem_dummy", sample_hp)
        for kw in create_kwargs:
            self.assertIn(kw, create_sig.parameters, f"Unexpected create() kwarg: {kw}")
        self.assertEqual(create_kwargs["max_iterations"], 1)

        self.assertIn("experiment_id", inspect.signature(AutoscientistResource.get).parameters)
        self.assertIn("experiment_id", inspect.signature(AutoscientistResource.wait_for_completion).parameters)
        self.assertIn("dataset_id", inspect.signature(DatasetsResource.get_status).parameters)
        self.assertIn("dataset_id", inspect.signature(DatasetsResource.wait_for_completion).parameters)
        rec_sig = inspect.signature(AutoscientistResource.recommend_hyperparams)
        for p in ("dataset_id", "model", "augmentation_domain_rows", "augmentation_general_rows"):
            self.assertIn(p, rec_sig.parameters)

        dummy_client = Adaption(api_key="dummy-preflight-only")
        self.assertIn("max_retries", inspect.signature(dummy_client.with_options).parameters)
        self.assertEqual(dummy_client.with_options(max_retries=0).max_retries, 0)
        dl_sig = inspect.signature(dummy_client.autoscientist.with_streaming_response.download)
        self.assertIn("experiment_id", dl_sig.parameters)
        self.assertIn("timeout", dl_sig.parameters)

    def test_staged_cli_requires_explicit_condition(self):
        with self.assertRaises(SystemExit):
            finetune_mod.parse_args([])
        for key in ("baseline", "verified", "clean", "random_control"):
            self.assertEqual(finetune_mod.parse_args(["--condition", key]).condition, key)

    def test_training_configurations_and_prompts_are_identical(self):
        self.assertEqual(finetune_mod.PROMPT_TEMPLATE, eval_mod.PROMPT_TEMPLATE)
        self.assertEqual(finetune_mod.MAX_ITERATIONS, 1)
        sample_hp = {"training_type": "lora", "n_epochs": 2.0, "learning_rate": 1e-4}
        kw_a = finetune_mod.build_create_kwargs("ds_a", "k_a", sample_hp)
        kw_b = finetune_mod.build_create_kwargs("ds_b", "k_b", sample_hp)
        kw_a.pop("dataset_id")
        kw_b.pop("dataset_id")
        kw_a.pop("idempotency_key")
        kw_b.pop("idempotency_key")
        self.assertEqual(kw_a, kw_b)

    def test_no_hosted_chat_completions_left_in_src(self):
        self.assertFalse((SRC_DIR / "04_evaluate.py").exists(), "Obsolete 04_evaluate.py should be removed")
        for py_file in SRC_DIR.glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr == "completions":
                    self.fail(f"Found `.completions` attribute usage in {py_file.name}:{node.lineno}")


def _make_tgz_bytes(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, payload in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


def _make_sample_adapter_tgz_bytes() -> bytes:
    return _make_tgz_bytes(
        {
            "adapter_config.json": json.dumps(
                {
                    "base_model_name_or_path": "Qwen/Qwen3.5-2B",
                    "peft_type": "LORA",
                    "task_type": "CAUSAL_LM",
                    "r": 16,
                    "lora_alpha": 32,
                    "target_modules": ["q_proj", "v_proj"],
                }
            ).encode("utf-8"),
            "adapter_model.safetensors": b"SAFETENSORS_HEADER_BYTES",
            "tokenizer.json": b"{}",
            "tokenizer_config.json": json.dumps({"tokenizer_class": "Qwen2Tokenizer", "chat_template": "{{...}}"}).encode("utf-8"),
            "trainer_state.json": json.dumps({"global_step": 100, "epoch": 1.0}).encode("utf-8"),
        }
    )


class _FakeStreamCtx:
    def __init__(self, payload: bytes):
        self._payload = payload

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def stream_to_file(self, file_path, chunk_size=None):
        Path(file_path).write_bytes(self._payload)


class _FakeClient:
    def __init__(
        self,
        fail_condition: str | None = None,
        payload: bytes | None = None,
        raise_on_create_after_server_accept: bool = False,
        raise_on_upload_after_server_accept: bool = False,
    ):
        self.uploads = []
        self.recommends = []
        self.creates = []
        self.downloads = []
        self.with_options_calls = []
        self.fail_condition = fail_condition
        self.payload = payload if payload is not None else _make_sample_adapter_tgz_bytes()
        self.raise_on_create_after_server_accept = raise_on_create_after_server_accept
        self.raise_on_upload_after_server_accept = raise_on_upload_after_server_accept
        self.ds_counter = 0
        self.exp_counter = 0
        self._datasets = {}
        self._dataset_meta = {}
        self._runs = {}

        outer = self

        class _Datasets:
            def list(self, *, q=None, limit=50):
                items = [
                    d
                    for d in outer._dataset_meta.values()
                    if q is None or q in (d.name or "")
                ]
                return SimpleNamespace(datasets=items[: int(limit)])

            def upload_file(self, path, *, name=None, processing_mode=None, column_mapping=None):
                outer.ds_counter += 1
                ds_id = f"ds_{outer.ds_counter}"
                outer.uploads.append((name, processing_mode, column_mapping))
                outer._datasets[ds_id] = SimpleNamespace(
                    dataset_id=ds_id, status="succeeded", row_count=10, error_data=None
                )
                outer._dataset_meta[ds_id] = SimpleNamespace(
                    dataset_id=ds_id, name=name, status="succeeded", row_count=10
                )
                if outer.raise_on_upload_after_server_accept:
                    outer.raise_on_upload_after_server_accept = False
                    raise ConnectionError("Simulated network drop after upload")
                return SimpleNamespace(dataset_id=ds_id, status="running")

            def get_status(self, dataset_id):
                return outer._datasets[dataset_id]

            def wait_for_completion(self, dataset_id):
                return outer._datasets[dataset_id]

        class _Streaming:
            def download(self, experiment_id, *, timeout=None):
                outer.downloads.append(experiment_id)
                return _FakeStreamCtx(outer.payload)

        class _Autoscientist:
            with_streaming_response = _Streaming()

            def list(self, *, dataset_id=None, limit=50):
                runs = [
                    r
                    for r in outer._runs.values()
                    if dataset_id is None or r.dataset_id == dataset_id
                ]
                return SimpleNamespace(runs=runs[: int(limit)])

            def recommend_hyperparams(self, *, dataset_id, model=None, augmentation_domain_rows=0, augmentation_general_rows=0):
                outer.recommends.append(dataset_id)
                return SimpleNamespace(
                    model=model,
                    hyperparams={
                        "training_type": "lora",
                        "n_epochs": 3.0,
                        "learning_rate": 1e-4,
                        "batch_size": "max",
                        "lora_r": 16.0,
                        "lora_alpha": 32.0,
                        "dpo_beta": None,
                    },
                )

            def create(self, **kwargs):
                outer.exp_counter += 1
                exp_id = f"exp_{outer.exp_counter}"
                outer.creates.append(kwargs)
                should_fail = outer.fail_condition and outer.fail_condition in kwargs.get("idempotency_key", "")
                run = SimpleNamespace(
                    id=exp_id,
                    dataset_id=kwargs["dataset_id"],
                    model=kwargs["model"],
                    status="failed" if should_fail else "succeeded",
                    best_win_rate=None if should_fail else 0.75,
                    iterations_completed=1.0,
                    max_iterations=float(kwargs["max_iterations"]),
                    target_win_rate=0.7,
                    training_method=kwargs["training_method"],
                    best_hyperparams=dict(kwargs["hyperparams"]),
                    download_available=not should_fail,
                    created_at="2026-12-13T00:00:00Z",
                    completed_at="2026-12-13T00:10:00Z",
                    error="Simulated OOM failure" if should_fail else None,
                )
                outer._runs[exp_id] = run
                if outer.raise_on_create_after_server_accept:
                    outer.raise_on_create_after_server_accept = False
                    raise ConnectionError("Simulated timeout after server accepted create()")
                return run

            def get(self, experiment_id):
                return outer._runs[experiment_id]

            def wait_for_completion(self, experiment_id):
                return outer._runs[experiment_id]

        self.datasets = _Datasets()
        self.autoscientist = _Autoscientist()

    def with_options(self, *, max_retries=None, **kwargs):
        self.with_options_calls.append(max_retries)
        return self


class MockedStagedExecutionAndProtectionTests(unittest.TestCase):
    """[MOCKED] Validate condition isolation, duplicate protection, and checkpoint inspection."""

    def _make_conditions(self, tmp: Path):
        noisy = tmp / "noisy.jsonl"
        ver = tmp / "verified.jsonl"
        noisy.write_text('{"text": "Drug A caused rash.", "label": 1}\n', encoding="utf-8")
        ver.write_text('{"text": "Drug A caused rash.", "label": 1}\n', encoding="utf-8")
        return {
            "baseline": {"key": "baseline", "run_name": "ade-baseline", "source_file": noisy, "pc_file": tmp / "b_pc.jsonl"},
            "verified": {"key": "verified", "run_name": "ade-verified", "source_file": ver, "pc_file": tmp / "v_pc.jsonl"},
        }

    def test_mocked_baseline_only_never_launches_verified_and_verified_reuses_persisted_hp(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            conditions = self._make_conditions(tmp)
            state_path = tmp / "trained_models.json"
            ckpt_dir = tmp / "checkpoints"
            client = _FakeClient()

            # 1. Verified before baseline must fail loudly BEFORE any upload or create.
            with self.assertRaises(RuntimeError) as ctx:
                finetune_mod.run_single_condition(client, "verified", conditions, state_path, ckpt_dir)
            self.assertIn("shared_hyperparams", str(ctx.exception))
            self.assertEqual(len(client.uploads), 0)
            self.assertEqual(len(client.creates), 0)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            conditions = self._make_conditions(tmp)
            state_path = tmp / "trained_models.json"
            ckpt_dir = tmp / "checkpoints"
            client = _FakeClient()

            # Baseline stage only
            finetune_mod.run_single_condition(client, "baseline", conditions, state_path, ckpt_dir)
            self.assertEqual(client.with_options_calls, [0, 0])
            self.assertEqual(len(client.uploads), 1)
            self.assertEqual(len(client.recommends), 1)
            self.assertEqual(len(client.creates), 1)
            self.assertEqual(len(client.downloads), 1)
            saved = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertIn("baseline", saved)
            self.assertNotIn("verified", saved)
            self.assertIn("checkpoint_sha256", saved["baseline"])
            self.assertEqual(saved["baseline"]["checkpoint_inspection"]["structure_type"], "peft_adapter")

            # Verified stage only: reuses persisted shared_hyperparams, ZERO second recommend_hyperparams call
            finetune_mod.run_single_condition(client, "verified", conditions, state_path, ckpt_dir)
            self.assertEqual(len(client.uploads), 2)
            self.assertEqual(len(client.recommends), 1)
            self.assertEqual(len(client.creates), 2)
            self.assertEqual(client.creates[0]["hyperparams"], client.creates[1]["hyperparams"])
            self.assertEqual(client.creates[1]["max_iterations"], 1)

    def test_mocked_controls_reuse_baseline_settings_and_resume_separately(self):
        hp = {"training_type": "lora", "n_epochs": 1, "learning_rate": 1e-5}
        saved = {"baseline": {"requested_config": {"hyperparams": hp}},
                 "shared_protocol": {"shared_hyperparams": hp}}
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            state_path = tmp / "trained_models.json"
            finetune_mod.save_state(saved, state_path)
            client = _FakeClient()
            for idx, (key, source, name, n) in enumerate((
                ("clean", "baseline_train.jsonl", "ade-clean", 17761),
                ("random_control", "random_control_train.jsonl", "ade-random-control", 14209),
            ), start=1):
                cfg = finetune_mod.CONDITIONS[key]
                self.assertEqual(cfg["source_file"], DATA_DIR / source)
                self.assertEqual(cfg["pc_file"], DATA_DIR / f"{key}_train_pc.jsonl")
                pc = tmp / cfg["pc_file"].name
                conditions = {key: {**cfg, "pc_file": pc}}
                args = (client, key, conditions, state_path, tmp / "checkpoints")
                entry = finetune_mod.run_single_condition(*args)
                self.assertEqual(entry["num_rows"], n)
                self.assertEqual(Path(entry["checkpoint_archive"]).name, f"{name}.tgz")
                with cfg["source_file"].open(encoding="utf-8") as src, pc.open(encoding="utf-8") as out:
                    for original, formatted in zip(src, out, strict=True):
                        row = json.loads(original)
                        self.assertEqual(json.loads(formatted), {
                            "prompt": finetune_mod.PROMPT_TEMPLATE.format(text=row["text"]),
                            "completion": "Yes" if row["label"] == 1 else "No",
                        })
                resumed = finetune_mod.run_single_condition(*args)
                self.assertEqual(resumed["experiment_id"], entry["experiment_id"])
                self.assertEqual(len(client.uploads), idx)
                self.assertEqual(client.uploads[-1][0], name)
                self.assertEqual(len(client.creates), idx)
                self.assertEqual(client.creates[-1]["hyperparams"], hp)
                self.assertEqual(client.creates[-1]["max_iterations"], 1)
                self.assertEqual(client.recommends, [])
                self.assertEqual(client.with_options_calls, [0, 0] * idx)
            self.assertEqual(len({x["idempotency_key"] for x in client.creates}), 2)
            state = finetune_mod.load_state(state_path)
            self.assertEqual(state["baseline"], saved["baseline"])
            self.assertEqual(set(state), {*saved, "clean", "random_control"})

    def test_controls_stop_before_upload_if_shared_settings_missing_or_inconsistent(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            client = _FakeClient()
            path = tmp / "state.json"
            for key in ("clean", "random_control"):
                conditions = {key: {**finetune_mod.CONDITIONS[key], "pc_file": tmp / "unused.jsonl"}}
                for state in ({}, {"baseline": {"requested_config": {"hyperparams": {"n_epochs": 1}}},
                                   "shared_protocol": {"shared_hyperparams": {"n_epochs": 2}}}):
                    finetune_mod.save_state(state, path)
                    with self.assertRaisesRegex(RuntimeError, "shared_hyperparams"):
                        finetune_mod.run_single_condition(client, key, conditions, path, tmp)
            self.assertFalse((tmp / "unused.jsonl").exists())
            self.assertEqual((client.uploads, client.creates, client.recommends), ([], [], []))

    def test_uncertain_submissions_with_no_server_match_do_not_retry(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            client = _FakeClient()
            path = tmp / "state.json"
            entry = {"dataset_upload_state": "uncertain"}
            with self.assertRaisesRegex(RuntimeError, "duplicate upload"):
                finetune_mod.ensure_dataset(client, entry, tmp / "unused", "ade-clean", {}, path)
            entry = {"submission_state": "uncertain_after_error"}
            with self.assertRaisesRegex(RuntimeError, "paid retry"):
                finetune_mod.ensure_experiment(client, entry, "ds", "ade-random-control",
                                               {"n_epochs": 1}, {}, path)
            self.assertEqual((client.uploads, client.creates), ([], []))

    def test_mocked_duplicate_protection_across_dropped_create_and_upload(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            conditions = self._make_conditions(tmp)
            state_path = tmp / "trained_models.json"
            ckpt_dir = tmp / "checkpoints"
            client = _FakeClient(
                raise_on_upload_after_server_accept=True,
                raise_on_create_after_server_accept=True,
            )

            # First run fails right after server accepts upload -> reconciles dataset_id into state
            with self.assertRaises(ConnectionError):
                finetune_mod.run_single_condition(client, "baseline", conditions, state_path, ckpt_dir)
            saved = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["baseline"]["dataset_id"], "ds_1")
            self.assertEqual(len(client.uploads), 1)

            # Restart: must NOT re-upload ds_1; fails right after server accepts create -> reconciles exp_1
            with self.assertRaises(ConnectionError):
                finetune_mod.run_single_condition(client, "baseline", conditions, state_path, ckpt_dir)
            saved = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["baseline"]["experiment_id"], "exp_1")
            self.assertEqual(len(client.uploads), 1)
            self.assertEqual(len(client.creates), 1)

            # Restart again: adopts exp_1 and downloads checkpoint WITHOUT creating exp_2
            finetune_mod.run_single_condition(client, "baseline", conditions, state_path, ckpt_dir)
            self.assertEqual(len(client.uploads), 1)
            self.assertEqual(len(client.creates), 1)
            self.assertEqual(len(client.downloads), 1)

    def test_mocked_server_reconciliation_prevents_resubmitting_terminal_failed_run(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            conditions = self._make_conditions(tmp)
            state_path = tmp / "trained_models.json"
            ckpt_dir = tmp / "checkpoints"
            client = _FakeClient(fail_condition="ade-baseline")

            with self.assertRaises(RuntimeError) as ctx:
                finetune_mod.run_single_condition(client, "baseline", conditions, state_path, ckpt_dir)
            self.assertIn("Simulated OOM failure", str(ctx.exception))
            self.assertEqual(len(client.creates), 1)

            # Simulate lost local experiment_id while server holds terminal 'failed' run
            state = json.loads(state_path.read_text(encoding="utf-8"))
            del state["baseline"]["experiment_id"]
            state_path.write_text(json.dumps(state), encoding="utf-8")

            with self.assertRaises(RuntimeError) as ctx2:
                finetune_mod.run_single_condition(client, "baseline", conditions, state_path, ckpt_dir)
            self.assertIn("Simulated OOM failure", str(ctx2.exception))
            # Must still be 1 create() total -- reconciled terminal failed run instead of resubmitting
            self.assertEqual(len(client.creates), 1)
            self.assertEqual(len(client.downloads), 0)

    def test_checkpoint_inspection_detects_adapter_merged_and_unknown_without_assuming(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # 1. PEFT adapter
            adapter_tgz = tmp / "adapter.tgz"
            adapter_tgz.write_bytes(_make_sample_adapter_tgz_bytes())
            rep_a = finetune_mod.extract_and_inspect_checkpoint(adapter_tgz, tmp / "adapter_out")
            self.assertEqual(rep_a["structure_type"], "peft_adapter")
            self.assertEqual(rep_a["base_model_config"]["adapter_config"]["base_model_name_or_path"], "Qwen/Qwen3.5-2B")
            self.assertEqual(rep_a["weight_files"][0]["format"], "safetensors")
            self.assertIn("tokenizer.json", rep_a["tokenizer_files"])
            self.assertIn("trainer_state.json", rep_a["metadata_files"])

            # 2. Merged full model
            merged_tgz = tmp / "merged.tgz"
            merged_tgz.write_bytes(
                _make_tgz_bytes(
                    {
                        "config.json": json.dumps({"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"]}).encode("utf-8"),
                        "model.safetensors": b"FULL_WEIGHTS",
                        "tokenizer.json": b"{}",
                    }
                )
            )
            rep_m = finetune_mod.extract_and_inspect_checkpoint(merged_tgz, tmp / "merged_out")
            self.assertEqual(rep_m["structure_type"], "merged_or_full_model")
            self.assertEqual(rep_m["base_model_config"]["model_config"]["model_type"], "qwen2")

            # 3. Unknown structure
            unk_tgz = tmp / "unk.tgz"
            unk_tgz.write_bytes(_make_tgz_bytes({"weights.custom": b"123"}))
            rep_u = finetune_mod.extract_and_inspect_checkpoint(unk_tgz, tmp / "unk_out")
            self.assertEqual(rep_u["structure_type"], "unknown")


class KaggleEvalScaffoldTests(unittest.TestCase):
    """[LOCAL UNIT TESTS] Verify parsing, invalid penalization, metrics, bootstrap CI, and pending loader."""

    def test_parse_prediction_strict(self):
        self.assertEqual(eval_mod.parse_prediction("Yes"), (1, "valid_yes"))
        self.assertEqual(eval_mod.parse_prediction("yes."), (1, "valid_yes"))
        self.assertEqual(eval_mod.parse_prediction("No\n"), (0, "valid_no"))
        self.assertEqual(eval_mod.parse_prediction(""), (None, "empty"))
        self.assertEqual(eval_mod.parse_prediction("Yes or No"), (None, "ambiguous_both"))
        self.assertEqual(eval_mod.parse_prediction("Unclear"), (None, "unrecognized"))

    def test_compute_metrics_specificity_balanced_accuracy_and_invalid_penalization(self):
        y_true = [1, 0, 1, 0]
        raw = ["Yes", "No", "Maybe", ""]
        metrics, rows = eval_mod.compute_metrics(y_true, raw)
        self.assertEqual(metrics["total"], 4)
        self.assertEqual(metrics["valid_count"], 2)
        self.assertEqual(metrics["invalid_count"], 2)
        self.assertEqual(metrics["invalid_by_true_label"], {"0": 1, "1": 1})
        self.assertEqual(metrics["confusion_matrix"], {"tn": 1, "fp": 1, "fn": 1, "tp": 1})
        self.assertAlmostEqual(metrics["accuracy"], 0.5)
        self.assertAlmostEqual(metrics["specificity"], 0.5)
        self.assertAlmostEqual(metrics["balanced_accuracy"], 0.5)
        self.assertAlmostEqual(metrics["f1"], 0.5)
        self.assertAlmostEqual(metrics["valid_only_diagnostic"]["f1"], 1.0)
        self.assertEqual(len(rows), 4)

    def test_batch_f1_matches_sklearn_and_bootstrap_ci_is_deterministic(self):
        rng = np.random.default_rng(7)
        y = rng.integers(0, 2, size=80).tolist()
        b = rng.integers(0, 2, size=80).tolist()
        v = rng.integers(0, 2, size=80).tolist()

        batch_val = float(eval_mod._batch_f1(np.asarray([y]), np.asarray([b]))[0])
        sk_val = float(f1_score(y, b, zero_division=0))
        self.assertAlmostEqual(batch_val, sk_val, places=12)

        res1 = eval_mod.paired_bootstrap_f1_diff(y, b, v, n_bootstrap=500, seed=42)
        res2 = eval_mod.paired_bootstrap_f1_diff(y, b, v, n_bootstrap=500, seed=42)
        self.assertEqual(res1, res2)
        self.assertLessEqual(res1["ci_95_lower"], res1["ci_95_upper"])
        self.assertAlmostEqual(
            res1["observed_delta_f1"],
            f1_score(y, v, zero_division=0) - f1_score(y, b, zero_division=0),
            places=12,
        )

    def test_evaluate_from_raw_outputs_writes_json_and_audit(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            df = pd.DataFrame({"text": ["s1", "s2", "s3", "s4"], "label": [1, 0, 1, 0]})
            res = eval_mod.evaluate_from_raw_outputs(
                df,
                ["Yes", "Yes", "No", "No"],
                ["Yes", "No", "Yes", "No"],
                out_dir,
                n_bootstrap=200,
                bootstrap_seed=42,
            )
            self.assertEqual(res["n_test"], 4)
            self.assertEqual(res["primary_outcome"], "f1")
            self.assertAlmostEqual(res["baseline"]["f1"], 0.5)
            self.assertAlmostEqual(res["verified"]["f1"], 1.0)
            self.assertAlmostEqual(res["verified"]["specificity"], 1.0)
            self.assertAlmostEqual(res["verified"]["balanced_accuracy"], 1.0)
            self.assertIn("paired_bootstrap_f1_diff", res)
            self.assertTrue((out_dir / "final_results.json").exists())
            self.assertTrue((out_dir / "eval_predictions.jsonl").exists())

    def test_checkpoint_loader_rejects_incomplete_adapter_before_importing_torch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "ade-baseline"
            ckpt.mkdir()
            (ckpt / "placeholder.txt").write_text("dummy", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Incomplete PEFT"):
                eval_mod.load_model_for_inference(ckpt, "Qwen/Qwen3.5-2B")
            with self.assertRaises(ValueError):
                eval_mod.generate_predictions(None, ["test"])

    def test_exact_mcnemar_large_and_degenerate_pairs(self):
        mc = eval_mod.exact_mcnemar_test
        self.assertEqual(mc([0] * 2400, [1, 0] * 1200, [0, 1] * 1200)["exact_two_sided_p_value"], 1.0)
        self.assertEqual(mc([1], [1], [1])["exact_two_sided_p_value"], 1.0)
        self.assertAlmostEqual(mc([0] * 6, [1] * 6, [0] * 6)["exact_two_sided_p_value"], 0.03125)
        with self.assertRaises(ValueError):
            mc([0, 1], [0], [0, 1])
        with self.assertRaises(ValueError):
            eval_mod.paired_bootstrap_f1_diff([1], [], [0])

    def test_synthetic_chat_template_uses_only_the_frozen_user_prompt(self):
        calls = []
        def fake_chat(messages, tokenize, add_generation_prompt, enable_thinking):
            calls.append((messages, tokenize, add_generation_prompt, enable_thinking))
            return messages[0]["content"]
        tok = SimpleNamespace(apply_chat_template=fake_chat)
        expected = [finetune_mod.PROMPT_TEMPLATE.format(text=t) for t in eval_mod.SYNTHETIC]
        self.assertEqual(eval_mod.format_inputs(tok, eval_mod.SYNTHETIC, "raw"), expected)
        self.assertEqual(eval_mod.format_inputs(tok, eval_mod.SYNTHETIC, "chat"), expected)
        self.assertEqual(calls, [([{"role": "user", "content": p}], False, True, False) for p in expected])
        self.assertTrue(set(eval_mod.SYNTHETIC).isdisjoint(pd.read_json(DATA_DIR / "held_out_test.jsonl", lines=True).text))

    def test_input_manifest_excludes_test_from_smoke(self):
        import kaggle_stage
        self.assertNotIn("held_out_test.jsonl", kaggle_stage.FILES)
        self.assertNotIn("trained_models.json", kaggle_stage.FILES)
        self.assertEqual(kaggle_stage.sha(DATA_DIR / "held_out_test.jsonl"), eval_mod.TEST_SHA256)
        self.assertEqual(kaggle_stage.HELD_HASH, eval_mod.TEST_SHA256)

    def test_private_four_input_command_and_mounts_offline(self):
        import kaggle_stage as stage
        import kaggle_bootstrap as bootstrap
        import verify_checkpoints
        # The standalone prepare command performs full archive checks. Exercise
        # the remaining staging and Kaggle argument binding here without a client.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kernel = root / "kernel"
            kernel.mkdir()
            with patch.object(verify_checkpoints, "verify") as check:
                metadata = stage.stage_kernel("offline", "four", kernel)
                check.assert_called_once_with("random_control", DATA_DIR)
            self.assertEqual(metadata["id"], "offline/thrive-ade-four")
            self.assertTrue(metadata["is_private"] and metadata["enable_gpu"])
            self.assertEqual(stage.FOUR, eval_mod.FOUR)
            self.assertEqual(metadata["dataset_sources"], [
                "offline/thrive-ade-clean", "offline/thrive-ade-baseline",
                "offline/thrive-ade-random-control", "offline/thrive-ade-verified"])
            tree = ast.parse((kernel / "evaluate.py").read_text(encoding="utf-8"))
            hashes = ast.literal_eval(tree.body[1].value)
            for name, ref in zip(stage.FOUR, metadata["dataset_sources"], strict=True):
                folder = root / ref
                folder.mkdir(parents=True)
                stage.stage_dataset(ref, name, folder)
                expected = set(stage.FILES)
                if name == "verified":
                    expected.add("held_out_test.jsonl")
                self.assertEqual(set(hashes[name]), expected)
                self.assertEqual({p.name for p in folder.iterdir()}, expected | {"dataset-metadata.json"})
            args = eval_mod.parse_args(bootstrap.input_arguments("four", hashes, root)[1:])
            self.assertTrue(args.four)
            self.assertEqual(args.batch_size, 16)
            self.assertEqual(args.test_file.parent, args.verified_checkpoint)
            for key in stage.FOUR:
                self.assertEqual(getattr(args, key + "_checkpoint").name, stage.slug(key))
            with self.assertRaisesRegex(ValueError, "Wrong input set"):
                bootstrap.input_arguments("four", {"baseline": hashes["baseline"]}, root)
            (args.random_control_checkpoint / "adapter_config.json").write_text("{}")
            with self.assertRaisesRegex(RuntimeError, "digest mismatch"):
                bootstrap.input_arguments("four", hashes, root)

    def test_four_condition_synthetic_pairs_and_invalid_outputs(self):
        gold = np.array([1, 0, 1, 0, 1, 0])
        df = pd.DataFrame({"text": list("abcdef"), "label": gold})
        outputs = {"clean": ["Yes", "No"] * 3, "baseline": ["Yes"] * 6,
                   "random_control": ["Yes or No", "No", "No", "", "Yes", "No"],
                   "verified": ["Yes", "Yes", "No", "No", "Yes", "No"]}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pair = eval_mod.evaluate_from_raw_outputs(df, outputs["baseline"], outputs["verified"],
                                                      folder / "pair")
            summary = eval_mod.evaluate_from_raw_outputs(
                df, output_dir=folder, **{k + "_raw": v for k, v in outputs.items()})
            for key, value in pair.items():
                self.assertEqual(summary[key], value)
            self.assertEqual(summary["clean"]["f1"], 1.0)
            self.assertEqual(summary["random_control"]["invalid_by_true_label"], {"0": 1, "1": 1})
            rows = audit_mod.lines(folder / "eval_predictions.jsonl")
            for name, raw in outputs.items():
                audit_mod.check_rows(name, df.to_dict("records"), rows, raw, summary[name])
            with self.assertRaisesRegex(ValueError, "Both control"):
                eval_mod.evaluate_from_raw_outputs(df, outputs["baseline"], outputs["verified"],
                                                   folder, clean_raw=outputs["clean"])
            with self.assertRaisesRegex(ValueError, "Length mismatch"):
                eval_mod.evaluate_from_raw_outputs(df, outputs["baseline"], outputs["verified"],
                                                   folder, clean_raw=[], random_control_raw=outputs["random_control"])

    def test_independent_rescoring_rejects_shuffled_outputs(self):
        gold = np.array([1, 0, 0, 1, 0, 1])
        dummy = pd.DataFrame({"text": list("abcdef"), "label": gold})
        a = ["No", "No", "Yes", "Yes", "Yes or No", "Yes"]
        b = ["Yes", "No", "No", "No", "No", ""]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            report = eval_mod.evaluate_from_raw_outputs(dummy, a, b, folder)
            rows = audit_mod.lines(folder / "eval_predictions.jsonl")
            test = dummy.to_dict("records")
            first = audit_mod.check_rows("baseline", test, rows, a, report["baseline"])
            second = audit_mod.check_rows("verified", test, rows, b, report["verified"])
            audited = audit_mod.paired_audit(gold, first, second, report)
            self.assertEqual(audited["replicates"], 10000)
            with self.assertRaisesRegex(ValueError, "order or label"):
                audit_mod.check_rows("verified", test, rows[::-1], b, report["verified"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
