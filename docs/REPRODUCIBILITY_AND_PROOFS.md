# Reproducing the THRIVE 2027 analysis

Start with the [protocol and dated addenda](../EXPERIMENT_PROTOCOL.md), [master tables](../data/submission_pack/MASTER_TABLES.md) and [timeline](TIMELINE_PROGRESS.md). The original comparison was **greedy positive-class F1 for relation-verified versus noisy training**. The added controls, probability analyses, external cohort and recalibration are exploratory.

Reviewers can recalculate the reported scores from saved predictions on a CPU. This checks the analysis conditional on the fitted checkpoints. Repeating training or inference would require additional resources and would answer a different question.

## 1. Prepare an isolated review copy

Use a fresh checkout. Preserve file bytes, including line endings. Keep the reference checkout unchanged and work in a disposable copy because some CLI entry points rewrite audit receipts or append progress logs. The examples use PowerShell and Python 3.13. Dependencies can come from a local wheel cache. No service credentials are needed.

```powershell
git -c core.autocrlf=false clone https://github.com/adityakrmishra/aiims-thrive-2027.git thrive-review
Set-Location thrive-review
py -3.13 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt pytest cleanlab==2.9.0
$env:PYTHON_DOTENV_DISABLED = "1"
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
$env:HF_HUB_OFFLINE = "1"
$env:CUDA_VISIBLE_DEVICES = ""
& $py -B src/submission_pack/verify_publication.py
& $py -B src/check_abstract.py
```

On Linux, use `python3.13` to create the environment and `.venv/bin/python` as the interpreter. The local analysis environment used Python 3.13.7, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1 and scikit-learn 1.10.0. [Requirements](../requirements.txt) specify ranges for several libraries. The inference manifests record separate Kaggle environments. Compare hashes before regenerating any artifacts. Git does not preserve the filesystem modification times recorded in historical integrity checks.

The [artifact inventory](ARTIFACTS.tsv) records exact byte counts and SHA-256 digests for the public snapshot, excluding the inventory itself. The standard-library checker compares those bytes, checks normalized sentence overlap, joins the blinded external predictions by row ID and recomputes 36 confusion matrices and F1 scores. The EM check thresholds saved probabilities. The independent replay below also reconstructs the adjustment.

The [official form generator](../src/submission_pack/build_official_form.py) uses python-docx 1.2.0 and the original local integrity snapshot, including modification times and excluded artifacts. Its private DOCX and rendered preview stay outside Git. Contact fields use the environment variables `THRIVE_EMAIL` and `THRIVE_MOBILE` or placeholders. The [form receipt](../data/submission_pack/qa/official_form_verification.json) contains the verified word counts and proof URL. Use the [portal text](../data/submission_pack/PORTAL_COPY_PASTE.txt) to inspect the submission wording.

## 2. Trace the datasets

The [ADE loader](../src/01_load_and_split.py) deduplicates exact classification text, then splits 20,896 sentences by label with a 15% test fraction and seed 42. The held-out set contains 641 positives and 2,494 negatives. [Preflight tests](../tests/test_preflight.py) check label counts, repeated text and train/test disjointness after case and whitespace normalization. [Candidate tests](../tests/test_upgrade_v2.py) cover additional controls. Zero shared sentences cannot rule out related sentences from the same paper.

| File | Rows | SHA-256 of file bytes |
|---|---:|---|
| [Clean ADE training](../data/baseline_train.jsonl) | 17,761 | `f3aa046f997ce74cd34e08c47e365a40083ec9e0fea99bde7339e3861a75f06c` |
| [Noisy ADE training](../data/noisy_train.jsonl) | 17,761 | `750728d98947475f2a43f6920eb83ba4953aac4676df299e69d31685588c8c2d` |
| [ADE held out](../data/held_out_test.jsonl) | 3,135 | `a974e2868d9f1077b6b5e30f90b64a03a4bcab41c313977e18b81fb02335f1ae` |
| [PHEE evaluation](../data/upgrade_v2/external_phee_github/evaluation.jsonl) | 634 | `e2120d83d24c86a41a12381cc47136166779e3b50dfb1c043efcf9614913437a` |

- **Naming matters.** The clean text file is `baseline_train.jsonl`. The run named `baseline` used `baseline_train_pc.jsonl` generated from **noisy** labels. The [provenance check](../audit/baseline_provenance.json) and [eight submitted-file hashes and class counts](../data/upgrade_v2/recalibration_audit/inputs.json) resolve the aliases.
- **Symmetric noise.** [Label reversals](../data/noise_injection_audit.jsonl) cover 3,552 sampled training rows, seed 42. The [relation check](../src/02_build_verified_subset.py) removed precisely those rows because the original annotations agree. It is an oracle here. [Random removal](../src/05_build_random_control.py) sampled 14,209 noisy rows with seed 777 and retained 2,877 errors. The prior-matched control kept 14,209 rows with 2,923 observed positives and 2,111 errors.
- **Asymmetric noise.** The [second audit](../data/upgrade_v2/phase_b_datasets/asymmetric_fn_noise_injection_audit.jsonl) tracks reversals of 1,089 positives and 283 negatives. Inspect the [selection ledger](../data/upgrade_v2/phase_b_datasets/selection_audit.jsonl) and [filter audit](../data/upgrade_v2/phase_b_datasets/filter_audit.json) for every candidate's membership, residual corruption, overlap and upload digest.
- **Filters.** [Symmetric](../data/upgrade_v2/oof_noise/manifest.json) and [asymmetric](../data/upgrade_v2/oof_asym/manifest.json) five-fold BiomedBERT scores grouped identical token sequences. Cleanlab retained 13,826 and 16,073 rows respectively without changing their labels. The [causal filter](../data/upgrade_v2/causal/response_audit.json) kept invalid verdicts as abstentions. Its subsets were audited only. [Independent reconstruction](../data/upgrade_v2/phase_b_datasets/independent_audit.json) checks prompt membership, observed labels, zero normalized test overlap and zero token-group overlap across folds. Install Cleanlab 2.9.0 for flag replay. Other versions use the saved flags.
- **External validation.** The [PHEE manifest](../data/upgrade_v2/external_phee_github/dataset_manifest.json) pins the upstream commit and source digests. Pooling all three splits yielded 4,827 rows. Excluding 4,180 normalized matches to either ADE split (4,179 exact) and 13 further mixed rows left 444 adverse-only and 190 therapeutic-only sentences. The [row ledger](../data/upgrade_v2/external_phee_github/selection_audit.jsonl) records exclusion order. The [616-row sensitivity check](../data/upgrade_v2/external_phee_github/sensitivity.json) removed shared ID prefixes, a proxy for possible document overlap. [Annotation layers](../data/upgrade_v2/external_phee_github/annotation_layers.json) distinguish JSON cues from explicit BRAT attributes.

## 3. Match each model to its evaluation

[Original training records](../data/trained_models.json) and [Phase B settings and runs](../data/upgrade_v2/trained_models_phase_b.json) contain the submitted and resolved training settings. All eight Qwen3.5-2B runs used Adaption 0.21.0, raw instruction data, completion-only training, one epoch, one iteration and zero synthetic augmentation. LoRA used rank 16, alpha 32 and dropout 0. The resolved projections were q, k, v, o, gate, up and down. Learning rate was 1e-5 with cosine decay, 0.1 minimum ratio, 0.5 cycles, warmup fraction 0.1, gradient norm cap 1 and no weight decay. The requested batch size was `max`. The service controlled internal sampling, splitting and initialization.

Keep three digests separate. The [archive ledger](EXCLUDED_LARGE_ARTIFACTS.md) identifies each compressed archive. The [four-model audit](../data/kaggle_four/local_audit.json) and [Phase B checkpoint audit](../data/upgrade_v2/phase_b_checkpoint_audit.json) identify the extracted adapter files. [Checkpoint verification](../src/verify_checkpoints.py) compares archive members and checks 192 finite, contiguous F32 LoRA tensors per adapter. The manifests' `loaded_adapter_sha256` values identify the sorted tensor names and FP16 values used at inference. Without the excluded weights, reviewers can cross-check records and predictions but cannot regenerate the weight fingerprints.

| Stage | Evidence to inspect |
|---|---|
| Initial pair and four-way replay | [Pair](../data/kaggle_evaluation/local_audit.json), [four-way manifest](../data/kaggle_four/run_manifest.json) and [five contrasts](../data/kaggle_four/final_results.json). The repeated noisy and verified answers had zero raw or parsed changes. |
| Phase A | [Logits manifest](../data/upgrade_v2/logits_four/manifest.json) and [audit](../data/upgrade_v2/logits_four/independent_audit.json). The separate [BiomedBERT benchmark](../data/upgrade_v2/biomedbert_four/manifest.json) used four full fine-tunes, two epochs, AdamW, 2e-5 learning rate, batch 32 and seed 42. [BiomedBERT audit](../data/upgrade_v2/biomedbert_four/independent_audit.json) |
| Phase B | [Manifest](../data/upgrade_v2/kaggle_phase_b/manifest.json), [eight-condition audit](../data/upgrade_v2/kaggle_phase_b/independent_audit.json) and [paired contrasts](../data/upgrade_v2/kaggle_phase_b/paired_contrasts.csv). Combine four new files with the four Phase A prediction files for 25,080 paired model-sentence observations. |
| External PHEE | Compare the [blind manifest](../data/upgrade_v2/external_phee_github/kaggle/raw/manifest.json), [labeled join](../data/upgrade_v2/external_phee_github/kaggle/manifest.json) and [independent audit](../data/upgrade_v2/external_phee_github/independent_audit.json). The raw files contain null gold labels. The eight FP16 fingerprints match ADE. BiomedBERT weights were unavailable for this step. |
| Recalibration | [Settings](../data/upgrade_v2/recalibration_audit/settings.json), [EM estimates](../data/upgrade_v2/recalibration_audit/em_estimates.csv), [method results](../data/upgrade_v2/recalibration_audit/all_methods.csv) and [audit](../data/upgrade_v2/recalibration_audit/independent_audit.json) cover 30,152 predictions and 176 method rows. |

Qwen inference used the public base revision `15852e8c16360a2fea060d615a32b45270f8a8fc`, FP16 on a T4, batches of 16, the same non-thinking chat prompt, greedy decoding, temperature 0 and up to eight new tokens. Invalid responses count as errors. `p_yes` is the sigmoid of the first-token Yes minus No logit. It normalizes only those two labels. Ties can decode No even when an inclusive 0.5 threshold predicts Yes. AUPRC denotes average precision. ECE uses ten equal-width positive-class probability bins.

## 4. Replay the audits without model access

Run this block from the repository root with the interpreter above. The Python calls read the archived evidence and derive new values in memory. They avoid the CLI wrappers that replace audit receipts. The bootstrap calculations can take several minutes on a CPU.

```powershell
@'
from pathlib import Path
import importlib, sys
sys.path[:0] = ["src", "src/upgrade_v2", "src/upgrade_v2/external_phee"]
import audit_metrics, phase_b_audit, audit_external, report, check_run
from recalibration import inputs, verify
a = importlib.import_module("05_audit_results")
d = Path("data/kaggle_four")
assert a.sha(a.TEST) == a.TEST_SHA
test = a.lines(a.TEST)
summary = a.read(d / "final_results.json")
manifest = a.read(d / "run_manifest.json")
original = a.original_pair(test, manifest)
rows, predictions = a.checked_outputs(d, test, manifest["conditions"], summary)
gold = [r["label"] for r in test]
parsed = {k: [row[k]["parsed_pred"] for row in rows] for k in predictions}
scores = a.bootstrap_scores(gold, predictions)
print(a.paired_audit(gold, predictions["baseline"], predictions["verified"], summary, scores=scores))
print(a.comparison_audit(gold, predictions, parsed, summary, scores=scores))
for name in a.PAIR:
    assert not a.answer_changes(name, original, rows)["mismatches"]
for job in ("logits", "bert", "oof_noise", "oof_asym", "causal"):
    directory, metadata = check_run.verify_job(job)
    if job in ("logits", "bert"):
        print(job, audit_metrics.audit(directory, bootstrap=(job == "logits"))["status"])
print("Operating points", report.verify_cutoffs())
selected = ["prior_matched_noisy", "cleanlab_verified", "asymmetric_fn_noisy", "asymmetric_fn_cleanlab"]
print("ADE", phase_b_audit.audit(selected)["status"])
print("PHEE", audit_external.audit()["status"])
inputs.verified()
print("Recalibration", verify.audit()["status"])
'@ | & $py -B -
if ($LASTEXITCODE -ne 0) { throw "Audit failed. Inspect the first discrepancy." }
```

The original pair is checked against five fixed file hashes. In the four-condition replay, the prespecified verified-minus-noisy F1 difference should be +2.85 percentage points (95% CI +0.70 to +4.96). The combined ADE analysis checks all eight sets of logits, tied scores, label mass, paired row IDs and answers. The external audit additionally checks the blind-to-labeled join. For the candidate selection check below, use the disposable copy **after** the other checks. It writes [the candidate audit receipt](../data/upgrade_v2/phase_b_datasets/independent_audit.json).

```powershell
& $py -B src/upgrade_v2/audit_candidates.py
```

If the original eight archives and complete extracted directories are available locally, verify each against the ledger before running these additional checks in another disposable copy. The two greedy evaluation commands rewrite their respective receipts. The final command checks Phase B archives directly without initiating a training workflow. A public checkout alone lacks the required weights.

```powershell
& $py -B src/verify_checkpoints.py --through random_control
& $py -B src/05_audit_results.py --four
& $py -B src/05_audit_results.py
& $py -B -c "import sys; sys.path.insert(0, 'src/upgrade_v2'); import phase_b_train as b; state=b.read(b.STATE); print([b.archive_validate(state,k) for k in b.SELECTED])"
```

## 5. Run tests and interpret the results

```powershell
# Portable subset, excluding only the original pre-submission state guard
& $py -B -m pytest -q -p no:cacheprovider tests src/upgrade_v2 --ignore=src/upgrade_v2/test_phase_b_train.py

# Full original suite with network and subprocess guards, including the historical check
& $py -B src/submission_pack/run_tests.py
```

The [recorded test summary](../data/submission_pack/verification.json) reports **58 passed and 5 setup errors** on the submission tree. The five mocked submission tests share a [preflight](../src/upgrade_v2/test_phase_b_train.py) that checks the earlier protocol and abstract digests plus original file modification times. The documents changed during submission preparation. All five passed separately in the historical fixture. The fixture command `& $py -B src/submission_pack/run_tests.py --phase-b-fixture` requires the original Windows filesystem metadata. A new clone cannot reproduce that metadata. The [packaging integrity record](../data/submission_pack/integrity.json) documents the intentional revisions.

### Reading the statistics

The [ADE comparisons](../data/upgrade_v2/kaggle_phase_b/comparisons.json) and [PHEE comparisons](../data/upgrade_v2/external_phee_github/comparisons.json) use first minus second, 10,000 paired sentence resamples, seed 42 and 95% percentile intervals. Exact two-sided McNemar tests assess discordant **correctness**. They do not test F1 directly. For example, Cleanlab versus noisy ADE F1 differs by 5.65 percentage points after rounding the difference of the unrounded scores. The correctness counts are 147 versus 32. Intervals omit training variation and tests were unadjusted for multiplicity.

Known-prior adjustment uses target prevalence. EM uses unlabeled target scores and the submitted label fraction. Three EM estimates reached 200 iterations without convergence. Cross-fitted cutoffs use target labels in four other folds, so pooled recall can miss its target. Compare the [matched-sensitivity counts](../data/upgrade_v2/recalibration_audit/matched_sensitivity.csv) and [transfer results](../data/upgrade_v2/recalibration_audit/transfer.csv) alongside F1. On PHEE, recalibration reduced Cleanlab false negatives from 159 to 29 while increasing false positives from 7 to 57. A high F1 can coexist with zero specificity on this positive-heavy set.
