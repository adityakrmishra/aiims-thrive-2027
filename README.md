# Adverse drug event detection under label noise and prevalence shift

**Aditya Kumar Mishra** · THRIVE 2027, AIIMS New Delhi · Artificial Intelligence in Healthcare

How does filtering noisy labels affect the trade-off between false alarms and missed adverse drug events (ADEs)? On held-out ADE Corpus V2 sentences, Cleanlab filtering reduced Qwen false positives from 326 to 209 and increased misses from 160 to 162. F1 improved by **5.65 percentage points** over noisy training. On the external PHEE sample, the same trade-off was less favorable. False positives fell from 12 to 7, but misses rose from 129 to 159.

[Abstract](ABSTRACT_DRAFT.md) · [Protocol and dated addenda](EXPERIMENT_PROTOCOL.md) · [Master tables](data/submission_pack/MASTER_TABLES.md) · [Reproduction guide](docs/REPRODUCIBILITY_AND_PROOFS.md) · [Research timeline](docs/TIMELINE_PROGRESS.md)

## Study design and results

The task was to classify whether one case-report sentence describes a drug-related adverse event. Exact deduplication left 20,896 ADE sentences. The stratified split assigned 17,761 to training and 3,135 to testing, including 641 positives. Only training labels were corrupted.

**Primary analysis.** We reversed 3,552 randomly selected labels (20%). The corpus relation annotations already identified every original positive. Agreement with those annotations therefore supplied an oracle for the injected errors. Removing all 3,552 flips raised greedy positive-class F1 from 66.44% to 69.29% (**+2.85 points**, paired 95% CI +0.70 to +4.96). False positives fell from 326 to 140, while missed positives rose from 160 to 227. See the [original comparison](data/kaggle_evaluation/final_results.json).

**Exploratory controls.** Adaption AutoScientist fine-tuned Qwen3.5-2B once per condition using matched low-rank adaptation (LoRA) settings. Kaggle T4 inference used the same FP16 base, prompt and greedy decoding for every adapter. The four BiomedBERT comparators used full fine-tuning with a classification head. Training schedules and decision rules differed across families. The table reports positive-class F1 as a percentage. A dash means the model was never evaluated in that condition.

| Training condition | Submitted rows | Qwen on ADE | BiomedBERT on ADE | Qwen on PHEE |
|---|---:|---:|---:|---:|
| Original labels | 17,761 | 69.36 | 87.55 | 68.24 |
| Symmetric noise | 17,761 | 66.44 | 84.69 | 81.71 |
| Random removal | 14,209 | 65.56 | 85.80 | 85.36 |
| Oracle verification | 14,209 | 69.29 | 88.51 | 69.01 |
| Noisy, matched to oracle size and positive fraction | 14,209 | 2.16 | — | 3.10 |
| Cleanlab, symmetric noise | 13,826 | 72.08 | — | 77.45 |
| Asymmetric noise | 17,761 | 2.16 | — | 2.67 |
| Cleanlab, asymmetric noise | 16,073 | 41.36 | — | 37.00 |

Sources include the [ADE Qwen scores](data/upgrade_v2/kaggle_phase_b/ade_metrics.csv), [BiomedBERT scores](data/upgrade_v2/biomedbert_four/metrics.json), [PHEE scores](data/upgrade_v2/external_phee_github/overall.csv) and [training counts](data/upgrade_v2/recalibration_audit/inputs.json). Qwen uses greedy Yes/No decisions here. Differences use the unrounded scores.

- **Filtering without clean labels.** Cleanlab used five-fold out-of-fold BiomedBERT predictions. Under symmetric noise it removed 3,205 flips and 730 unflipped rows. Relative to noisy training, F1 increased by 5.65 points (95% CI +4.01 to +7.29), and ten-bin expected calibration error fell from 0.2605 to 0.0344. The [filter audit](data/upgrade_v2/phase_b_datasets/filter_audit.json) also evaluated a causal-evidence screen. No adapters were trained on its outputs.
- **Missed events.** Asymmetric corruption reversed 30% of positive and 2% of negative labels. Both the asymmetric noisy model and the prior-matched noisy control detected only 7 of 641 ADE positives despite AUROCs of 0.898 and 0.870, respectively. Cleanlab recovered some sensitivity under asymmetric noise but still missed 465 positives.
- **External transfer.** We pooled all three public PHEE splits, excluded 4,180 of 4,827 sentences matching ADE after case and whitespace normalization, then removed 13 additional mixed-event sentences. The remaining 634 contained 444 adverse-only positives and 190 potential-therapeutic-only negatives. Without PHEE training, Cleanlab missed 159 positives versus 129 for noisy training, but lowered the false-positive rate from 6.32% to 3.68%. The [BiomedBERT inventory](data/upgrade_v2/external_phee_github/biomedbert_inventory.json) showed no reusable weights for external inference.
- **Post hoc recalibration.** Expectation-maximization (EM) estimated prevalence from unlabeled scores. On PHEE, Cleanlab F1 rose from 77.45% to 90.61% as misses fell from 159 to 29 and false positives rose from 7 to 57. The noisy, random-removal, prior-matched and asymmetric noisy adapters classified every sentence as positive after EM. Each attained 82.37% F1 with **zero specificity**. Three EM estimates across the two datasets reached the iteration limit. [Estimates and convergence](data/upgrade_v2/recalibration_audit/em_estimates.csv) · [All decision rules](data/upgrade_v2/recalibration_audit/all_methods.csv)

## Verify the saved results

From the project root, use Python 3.11 or later. These commands check the [artifact inventory](docs/ARTIFACTS.tsv) and the abstract against saved evidence. The first command also reconstructs 36 confusion matrices and F1 scores from saved predictions, including EM decisions at 0.5. Neither command requires an account, model weights or a GPU.

```bash
python -B src/submission_pack/verify_publication.py
python -B src/check_abstract.py
```

To check individual Qwen predictions, create a virtual environment with `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. Install the dependencies for the two local test modules below. The prediction loader checks training inputs, model fingerprints, row order, labels and stored probabilities against the saved logits. The expected output includes 3,135 ADE and 634 PHEE rows with eight predictions per row.

```bash
python -m pip install numpy pandas scipy scikit-learn pytest
python -B -c "from src.upgrade_v2.recalibration.inputs import load; print([(name, len(y), len(pred)) for name, (y, _, pred) in load()[1].items()])"
python -B -m pytest -q -p no:cacheprovider tests/test_four_comparisons.py src/upgrade_v2/recalibration/tests/test_recalibration.py
```

The [archived test summary](data/submission_pack/verification.json) records 58 passes and five Phase B setup errors across 63 test cases. The original guard expected earlier protocol and abstract hashes. All five passed separately with the original documents in an isolated fixture. A fresh clone also lacks original file modification times and weights. See the [reproduction guide](docs/REPRODUCIBILITY_AND_PROOFS.md) for full-suite prerequisites and audit commands. Use a disposable copy for scripts that write results. Training and Kaggle staging scripts contact external services and can consume credits or compute quota.

## Proof & Reproducibility Ledger

| Evidence | Primary files |
|---|---|
| Study record | [Protocol](EXPERIMENT_PROTOCOL.md) · [Abstract](ABSTRACT_DRAFT.md) · [Master tables](data/submission_pack/MASTER_TABLES.md) · [Abstract checks](data/submission_pack/abstract_checks.json) |
| ADE source and split | [Ingestion](src/01_load_and_split.py) · [Original train](data/baseline_train.jsonl) · [Held-out test](data/held_out_test.jsonl) · [Relations](data/drug_ade_relations.jsonl) · [Baseline provenance](audit/baseline_provenance.json) |
| Corruption and training inputs | [Symmetric flips](data/noise_injection_audit.jsonl) · [Asymmetric flips](data/upgrade_v2/phase_b_datasets/asymmetric_fn_noise_injection_audit.jsonl) · [Filter decisions](data/upgrade_v2/phase_b_datasets/selection_audit.jsonl) · [Submitted files and hashes](data/upgrade_v2/recalibration_audit/inputs.json) |
| Adaption runs and checkpoint checks | [Original four](data/trained_models.json) · [Phase B](data/upgrade_v2/trained_models_phase_b.json) · [First four hashes](data/kaggle_four/local_audit.json) · [Phase B hashes and tensor counts](data/upgrade_v2/phase_b_checkpoint_audit.json) · [Weight ledger](docs/EXCLUDED_LARGE_ARTIFACTS.md) |
| Original greedy evaluations | [Smoke manifest](data/kaggle_smoke/run_manifest.json) · [Two-model manifest](data/kaggle_evaluation/run_manifest.json) and [audit](data/kaggle_evaluation/local_audit.json) · [Four-model manifest](data/kaggle_four/run_manifest.json) and [audit](data/kaggle_four/local_audit.json) |
| Phase A | [Qwen manifest](data/upgrade_v2/logits_four/manifest.json) and [audit](data/upgrade_v2/logits_four/independent_audit.json) · [BiomedBERT manifest](data/upgrade_v2/biomedbert_four/manifest.json) and [audit](data/upgrade_v2/biomedbert_four/independent_audit.json) |
| Training filters | Out-of-fold manifests for [symmetric](data/upgrade_v2/oof_noise/manifest.json) and [asymmetric](data/upgrade_v2/oof_asym/manifest.json) labels · [Causal manifest](data/upgrade_v2/causal/manifest.json) and [response audit](data/upgrade_v2/causal/response_audit.json) · [Candidate report](data/upgrade_v2/phase_b_datasets/filter_audit.json) and [independent audit](data/upgrade_v2/phase_b_datasets/independent_audit.json) |
| Phase B | [Manifest](data/upgrade_v2/kaggle_phase_b/manifest.json) · [Paired contrasts](data/upgrade_v2/kaggle_phase_b/paired_contrasts.csv) · [Independent audit](data/upgrade_v2/kaggle_phase_b/independent_audit.json) |
| PHEE data selection | [Initial access check](data/upgrade_v2/external_phee/schema_manifest.json) · [GitHub source and exclusions](data/upgrade_v2/external_phee_github/dataset_manifest.json) · [Row decisions](data/upgrade_v2/external_phee_github/selection_audit.jsonl) · [Evaluation set](data/upgrade_v2/external_phee_github/evaluation.jsonl) |
| PHEE evaluation | [Blinded run](data/upgrade_v2/external_phee_github/kaggle/raw/manifest.json) · [Paired results](data/upgrade_v2/external_phee_github/paired.csv) · [Shared-source sensitivity](data/upgrade_v2/external_phee_github/sensitivity.json) · [Independent audit](data/upgrade_v2/external_phee_github/independent_audit.json) |
| Recalibration | [Settings](data/upgrade_v2/recalibration_audit/settings.json) · [Predictions](data/upgrade_v2/recalibration_audit/predictions.csv) · [Matched sensitivity](data/upgrade_v2/recalibration_audit/matched_sensitivity.csv) · [Independent audit](data/upgrade_v2/recalibration_audit/independent_audit.json) |

## Repository map

- `src/` contains the ADE preparation, training, evaluation and checkpoint tools. `tests/` contains the original regression suites.
- `src/upgrade_v2/` contains calibration, BiomedBERT, filtering and Phase B code. Its `external_phee/` and `recalibration/` directories contain the later analyses and their tests.
- `data/` contains the original splits and training records. The run key `baseline` means noisy training. The file `baseline_train.jsonl` contains the original labels. [The baseline audit](audit/baseline_provenance.json) traces the uploaded prompt-completion file to `noisy_train.jsonl`.
- `audit/` retains historical job snapshots. `data/kaggle_evaluation/` and `data/kaggle_four/` hold the reported two- and four-model results.
- `data/upgrade_v2/` contains filter inputs, score files, analyses and independent checks. Combine `logits_four/` and `kaggle_phase_b/` for the eight ADE conditions. Blinded PHEE predictions are under `external_phee_github/kaggle/raw/`.
- `src/submission_pack/` contains publication utilities. `data/submission_pack/` contains tables, figures and verification records. `docs/` contains the chronology, reproduction guide and file inventories.

## Figures

**1. Precision, recall and calibration on ADE.** The curves use first-token Yes/No scores normalized over the two labels. The calibration diagram uses ten equal-width bins.

![ADE precision–recall curves and observed versus predicted positive fractions](data/submission_pack/figures/fig1_ade_pr_calibration.png)

**2. Ranking and classification on ADE.** The two lowest greedy F1 scores occurred despite substantial separation in the continuous scores. Cross-fitted thresholds use labels from other folds.

![Greedy F1, cross-fitted F1 and AUROC for all eight Qwen adapters](data/submission_pack/figures/fig2_recall_collapse_vs_ranking.png)

**3. PHEE selection and recalibration.** The change in specificity helps interpret the F1 gains from EM.

![PHEE overlap exclusions and F1 before and after expectation-maximization](data/submission_pack/figures/fig3_phee_shift_and_recalibration.png)

**4. False positives at different operating points.** ADE uses a cross-fitted recall target of 90%. Achieved recall varies. PHEE uses greedy decisions on the 190 therapeutic negatives.

![False-positive counts on ADE and false-positive rates on PHEE therapeutic sentences](data/submission_pack/figures/fig4_clinical_alert_burden.png)

[Vector figures and source records](data/submission_pack/figures/)

## Interpretation limits

- The initial oracle-versus-noisy F1 comparison was prespecified locally. The added controls, calibration analyses, PHEE validation and post hoc adjustments were exploratory. Paired intervals use 10,000 sentence resamples with seed 42. Exact two-sided McNemar tests assess paired correctness. No multiplicity correction was applied.
- One fitted model per condition leaves training variability unknown. Equal submitted counts or label fractions can hide differences in sentence membership, server-side sampling and residual errors. The private training base cannot be hash-matched to the pinned public inference base.
- Sentence-level splitting cannot rule out shared case reports. Removing rows with a source-ID prefix shared with an excluded ADE match left 616 PHEE examples in a sensitivity analysis. This proxy cannot prove document independence.
- PHEE changes both prevalence and the definition of negatives. Pure prior shift is uncertain. Known-prior Bayes correction and locally fitted thresholds use target information. EM uses unlabeled target scores and can fail under miscalibration.
- Synthetic label reversals do not establish how the filters handle naturally occurring clinical errors. The unit is a sentence. These measurements do not establish patient-level safety, treatment causality or performance in a clinical workflow.

## Attribution and terms

- **ADE Corpus V2**, Gurulingappa et al. (2012). The [dataset card](https://huggingface.co/datasets/ade-benchmark-corpus/ade_corpus_v2) lists the license as unknown. The [ingestion script](src/01_load_and_split.py) uses the classification and drug–event relation configurations. The corpus and underlying publication text retain their respective third-party terms.
- **PHEE**, Sun et al., *PHEE: A Dataset for Pharmacovigilance Event Extraction from Text*. The [source manifest](data/upgrade_v2/external_phee_github/dataset_manifest.json) records the upstream revision and file hashes. The upstream repository includes an [MIT license](data/upgrade_v2/external_phee_github/official/LICENSE).
- The project [MIT license](LICENSE) covers original code and documentation. Third-party data, software and model materials remain subject to their own terms.
