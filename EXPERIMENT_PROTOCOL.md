# Experimental Protocol — ADE Verified-Pipeline (THRIVE 2027)

- **Protocol freeze timestamp:** `2026-12-13 23:08:40 +05:30`
- **Status:** Frozen prior to Phase 2 training and prior to observing either fine-tuned model's evaluation results.
- **Note on registration:** This document is a timestamped pre-execution engineering and analysis protocol created in the project repository; it has **not** been formally preregistered on an external registry (e.g., OSF/AsPredicted).

---

## 1. Research Question & Hypothesis

- **Research question:** Under controlled `20%` symmetric random label corruption on a biomedical adverse-drug-event (ADE) sentence classification corpus, does filtering out uncorroborated/mismatched training labels prior to fine-tuning improve downstream test-set classification performance (primary outcome: positive-class F1) compared with fine-tuning on the full uncleaned noisy training set?
- **Hypothesis:** Removing label-corrupted examples via cross-configuration corroboration restores clean training signal and class balance (`~20.57%` ADE-positive vs. corrupted `~32.48%`), yielding higher positive-class F1 on the held-out test set despite having `20.0%` fewer training rows (`14,209` vs. `17,761`).

---

## 2. Dataset Provenance, Phase 1 Redundancy Finding & Controlled Noise Methodology

- **Source dataset:** Public, de-identified [ADE Corpus V2](https://huggingface.co/datasets/ade-benchmark-corpus/ade_corpus_v2) (Gurulingappa et al., *J. Biomed. Inform.*, 2012; sentences extracted from MEDLINE medical case reports).
- **Deduplication & split (`src/01_load_and_split.py`, `RANDOM_SEED = 42`):**
  - `Ade_corpus_v2_classification`: `23,516` raw rows -> `20,896` unique sentences (`2,620` exact text duplicates removed; `0` conflicting labels).
  - Stratified `85% / 15%` split (`test_size=0.15`, `random_state=42`):
    - Clean training pool (`data/baseline_train.jsonl`): `17,761` rows (`14,131` Not-Related / `3,630` Related = `20.4380%` positive).
    - Held-out test set (`data/held_out_test.jsonl`): `3,135` rows (`2,494` Not-Related / `641` Related = `20.4466%` positive).
- **Phase 1 zero-drop finding (preserved):**
  - Across all `20,896` unique sentences, every single `Related` (`label = 1`) sentence (`3,630` train + `641` test = `4,271`) already has at least one matching `(drug, effect)` entry in `Ade_corpus_v2_drug_ade_relation` (`4,271` unique texts, `0` set difference in either direction).
  - Consequently, the original one-sided corroboration filter dropped `0` rows (`baseline_train.jsonl == verified_train.jsonl`).
- **Controlled `20%` label noise injection & two-sided verification (`src/02_build_verified_subset.py`, `NOISE_RATE = 0.20`, `RANDOM_SEED = 42`):**
  - Uniformly sampled `20%` (`3,552` of `17,761`) training rows and flipped `label -> 1 - label` (`2,845` flipped `0 -> 1`; `707` flipped `1 -> 0`) -> `data/noisy_train.jsonl` (`17,761` rows; `11,993` label `0` / `5,768` label `1` = `32.4756%` positive).
  - Applied a two-sided corroboration check against `data/drug_ade_relations.jsonl`: flag any row where `(label == 1 and text not in relations)` or `(label == 0 and text in relations)`.
  - Verified detection counts (`data/noise_injection_audit.jsonl`): `3,552/3,552` injected flips caught (`100.0%` recall, `100.0%` precision, `0` missed, `0` false alarms).
  - Remaining verified subset (`data/verified_train.jsonl`): `14,209` rows (`11,286` label `0` / `2,923` label `1` = `20.5715%` positive; `0` residual flipped labels).
  - **Prevalence shift note:** Uniform symmetric `20%` noise on an `~80/20` imbalanced dataset shifts positive prevalence from `20.44%` to `32.48%`; two-sided filtering removes both flip directions and restores prevalence to `20.57%`.

---

## 3. Experimental Conditions & Training Protocol (`src/03_finetune.py`)

Both runs fine-tune the same base model via Adaption AutoScientist (`adaption 0.21.0`) with identical controllable settings; **only the training dataset differs**:

| Setting | Baseline (`ade-baseline`) | Verified (`ade-verified`) |
|---|---|---|
| Training dataset | `data/noisy_train.jsonl` (`17,761` rows) | `data/verified_train.jsonl` (`14,209` rows) |
| Base model (`model`) | `Qwen/Qwen3.5-2B` | `Qwen/Qwen3.5-2B` |
| `training_method` / `data_format` | `"instruction"` / `"instruction"` | `"instruction"` / `"instruction"` |
| `processing_mode` / `column_mapping` | `"raw"` / `prompt`, `completion` | `"raw"` / `prompt`, `completion` |
| Prompt template | Identical Yes/No prompt | Identical Yes/No prompt |
| Synthetic augmentation | `0` domain, `0` general | `0` domain, `0` general |
| `max_iterations` | `1` (disables multi-iteration HPO search) | `1` (disables multi-iteration HPO search) |
| `hyperparams` | Shared config from `recommend_hyperparams(baseline_ds, "Qwen/Qwen3.5-2B")` | Exact same shared `hyperparams` dict |

### Remaining Uncontrolled Variables & Equal-Epoch Step-Count Caveat
1. **Optimizer step count difference:** Under equal `n_epochs`, `ade-baseline` (`17,761` rows) runs ~`25.0%` more training steps per epoch than `ade-verified` (`14,209` rows, ~`20.0%` fewer rows).
2. **Unexposed server-side controls in `adaption 0.21.0`:**
   - **Random seed:** Not exposed in `AutoscientistCreateParams` or `Hyperparams` (LoRA initialization, shuffling, dropout, and internal validation split remain uncontrolled server-side).
   - **Gradient accumulation steps:** Not exposed in SDK (resolved server-side).
   - **`batch_size="max"` (if recommended):** Resolved dynamically on server hardware/sequence length rather than an explicit integer micro-batch size.
   - **Internal validation split:** Fraction and split seed used by AutoScientist to compute `best_win_rate` are internal and unconfigurable.

---

## 4. Evaluation Procedure & Outcome Hierarchy (`src/04_evaluate_kaggle.py`)

Evaluation is performed offline on Kaggle's T4 GPU using downloaded AutoScientist checkpoints (`data/checkpoints/ade-baseline.tgz` and `ade-verified.tgz`) on the identical `3,135`-row held-out test set (`data/held_out_test.jsonl`), using identical greedy deterministic decoding (`do_sample=False`, `temperature=0.0`, `max_new_tokens=8`) and identical `PROMPT_TEMPLATE`. *(Checkpoint-loading code remains pending real `.tgz` inspection after Phase 2.)*

### Invalid Prediction Policy
Predictions are parsed strictly into `1` (`Yes`), `0` (`No`), or `None` (`empty`, `ambiguous_both`, `unrecognized`).
- Invalid predictions (`None`) are **never silently discarded** and **never coerced into a valid label**.
- Every invalid prediction is counted explicitly (`invalid_count`, `invalid_rate`, `invalid_by_true_label`).
- For all primary and secondary all-row metrics (`N = 3,135`), each invalid prediction is penalized as incorrect (`conservative_eval_pred = 1 - true_label`), so invalid predictions strictly increase `FP` (if `true_label = 0`) or `FN` (if `true_label = 1`) and strictly lower F1, accuracy, precision, recall, specificity, and balanced accuracy.
- `valid_only_diagnostic` metrics are logged separately for transparency only and are never used as primary outcomes.

### Outcomes
- **Primary outcome:** Positive-class **F1 score** (conservative all-row scoring).
- **Secondary outcomes:** Accuracy, positive-class precision, positive-class recall (sensitivity), specificity (`TN / (TN + FP)`), balanced accuracy (`0.5 * (sensitivity + specificity)`), full confusion matrices (`tn, fp, fn, tp`), and invalid prediction counts (`invalid_count`, `invalid_by_true_label`).

### Statistical Analysis
1. **Exact two-sided paired McNemar test** comparing per-example correctness (`baseline_eval == y_true` vs. `verified_eval == y_true`) across all `3,135` paired test examples.
2. **Paired nonparametric bootstrap 95% confidence interval** (`10,000` replicates, `seed = 42`) for `delta_F1 = F1(verified) - F1(baseline)`, resampling indices with replacement while preserving paired triplets `(y_true[i], baseline_eval[i], verified_eval[i])`.

---

## 5. Leakage & Source-Publication Audit

- **Sentence-level overlap:** `0` exact duplicate sentences and `0` whitespace/case-normalized sentence overlaps between any training file (`baseline_train`, `noisy_train`, `verified_train`) and `held_out_test.jsonl`.
- **Source-publication leakage limitation:** Neither `Ade_corpus_v2_classification` nor `Ade_corpus_v2_drug_ade_relation` in HuggingFace includes PubMed IDs (`pmid`) or document/abstract identifiers. Because sentences originate from MEDLINE case reports (multiple sentences per abstract), our sentence-level split (`random_state=42`) cannot group by source publication. TF-IDF cosine similarity between `held_out_test` and `baseline_train` found `4` pairs with similarity `>= 0.90` (mostly section boilerplate like `"STUDY DESIGN: A case report."`, plus at least one shared-topic/case phrasing), `19 >= 0.80`, and `61 >= 0.70`. This affects both models symmetrically (same test set, nested training texts) but can make absolute test metrics slightly optimistic and violates strict i.i.d. assumptions across sentences from the same abstract.

---

## 6. Scientific Limitations & Unrun Control Designs

1. **Redundant-annotation caveat:** `100%` precision and `100%` recall of the corroboration filter reflect the exact alignment of ADE Corpus V2's uncorrupted configs, **not** generalizable real-world noisy-label detection accuracy.
2. **Synthetic noise realism:** Uniform `20%` random label flips are easier/different from realistic clinical annotation noise (which clusters around borderline or ambiguous mentions).
3. **Single run per condition:** Only one fine-tuning run is executed per condition (`ade-baseline`, `ade-verified`), so random training-run variance (server seed, adapter initialization) cannot be separated from the data-cleaning effect; bootstrap/McNemar CIs capture **test-set sampling variance conditional on the two trained checkpoints**, not across multiple training seeds.
4. **Unrun controls (design context only; not executed):**
   - *Clean uncorrupted baseline (`baseline_train.jsonl`, `17,761` clean rows):* would establish the noise-free performance ceiling and separate how much of the clean ceiling `verified` (`14,209` rows) recovers despite losing `20%` of clean rows (`707` true positives + `2,845` true negatives dropped because their labels were flipped!).
   - *Size-matched random-removal control (`14,209` rows randomly sampled from `noisy_train.jsonl`):* would separate the benefit of removing *corrupted* rows from any pure dataset-size / optimizer-step-count effect.

---

## 7. Reporting Policy

All outcomes (`f1`, `accuracy`, `precision`, `recall`, `specificity`, `balanced_accuracy`, confusion matrices, invalid counts, McNemar p-value, and bootstrap 95% CI) will be reported honestly as observed without rounding to look favorable or cherry-picking secondary metrics. If `verified` underperforms `baseline`, shows a null effect (95% CI spanning zero / non-significant McNemar test), or trades recall for precision/specificity, that result and its trade-offs will be stated plainly in the abstract and conclusion.

---

## Addendum — Scientific Clarifications (`2026-12-13 23:13:42 +05:30`)

*Appended without modifying the frozen experimental design or original freeze timestamp (`2026-12-13 23:08:40 +05:30`) above.*

1. **Source-level leakage magnitude and direction:** Because `ade_corpus_v2` omits PubMed/document identifiers, potential source-level leakage across the sentence-level split has an **unknown magnitude and direction**.
2. **Asymmetric leakage across models:** Evaluating both models on the **identical held-out test set** does **not** guarantee identical leakage effects across `ade-baseline` and `ade-verified` (for instance, noisy vs. filtered training sets may memorize or generalize differently from correlated case-report sentences).
3. **Scope of paired bootstrap confidence intervals:** The paired bootstrap 95% confidence interval (`10,000` replicates on `held_out_test.jsonl`) quantifies **test-sample uncertainty conditional on the two trained checkpoints**, **not** training-run variability (random initialization, shuffling, or optimization noise across repeated fine-tunes).
4. **Role of a clean-data reference model:** A third model trained on `baseline_train.jsonl` (`17,761` clean rows) would provide a **noise-free reference**, **not** a guaranteed performance ceiling (because label filtering, class balance, regularization, or single-run variance could occasionally cause a filtered model to match or exceed a single clean run).

## Evaluation implementation record (2026-12-14 00:03:06 +05:30)

Before either held-out inference pass, Kaggle synthetic test version 2
validated all 192 baseline LoRA tensors. On the same two synthetic inputs
the chat template with thinking disabled yielded Yes and No. Raw prompts
yielded reasoning text instead of a class within eight tokens. We therefore
fixed non-thinking chat formatting for both models. The synthetic check
assesses formatting only. No test rows were present in the smoke dataset.

Both models use the original user instruction, the exported chat template,
left padding, 16 sentences per batch, greedy generation, eight new tokens
maximum, and only the decoded continuation. The original parser uses the
first normalized word and rejects responses containing both labels. An
invalid answer contributes a false positive or false negative according to
the gold class. This penalizes overall correctness, although individual
metrics can remain unchanged. The public Qwen/Qwen3.5-2B base is pinned to
15852e8c16360a2fea060d615a32b45270f8a8fc in FP16 on a Kaggle T4. The private
training base cannot be independently hash-matched. Every exported adapter
tensor must match the loaded value up to casting. The exact McNemar test
uses an equivalent binomial calculation to avoid floating-point underflow.

## Observed training settings (2026-12-14 00:10:59 +05:30)

The two completed runs each report one epoch, 21 global steps and a trainer
batch size of one. This supersedes the projected step-count difference in
section 3. The server accepted 17,761 noisy and 14,209 verified rows. These
are input dataset sizes. The records do not establish how many individual
examples contributed to gradients after any internal sampling, packing or
validation split. All returned best_hyperparams fields matched across runs.
Both expanded all-linear into the same seven projection module names.
No external held-out classification results have been observed at this point.

## Addendum — Upgrade V2 (Calibration, Phase B Controls, External PHEE & Post-Hoc Recalibration)

Recorded 2026-12-18T13:35:00+05:30 after reviewing the results. This is a retrospective account. It preserves the original dated protocol and establishes no further preregistered hypotheses. Experimentation is closed for submission.

### Primary analysis and exploratory extensions

The pre-specified comparison remains greedy positive-class F1 for relation-verified versus noisy Qwen training after uniform random reversal of 3,552 out of 17,761 ADE training labels. The original secondary metrics, invalid-answer rule, paired sentence bootstrap and exact two-sided McNemar test of correctness stand. The relation configuration reproduces the clean positive labels in this corpus. It therefore supplies an oracle for the injected errors. It cannot establish performance on unknown errors.

All additions below are exploratory, including each of the four extra Phase A contrasts, all four new Phase B conditions and every associated contrast. They were developed after the initial comparison. The earlier protocol's pending implementation notes describe their original time points.

### ADE controls, probabilities and filters

- Phase A added clean training and uniform random removal to 14,209 noisy rows. The four additional comparisons were verified versus random removal, verified versus clean, random removal versus noisy, and clean versus noisy. Repeated inference matched the original answers. See [four-condition results](data/kaggle_four/final_results.json) and [Phase A audit](data/upgrade_v2/logits_four/independent_audit.json).
- Eight Qwen3.5-2B adapters used the matched requested low-rank settings, rank 16, alpha 32, dropout 0, one epoch, learning rate 0.00001, cosine schedule, warmup fraction 0.1, no weight decay or synthetic augmentation, and one AutoScientist iteration. The server controlled batching, initialization, internal splitting and sample exposure. Each checkpoint had 192 LoRA tensors. The ADE test set retained 3,135 sentences with 641 positives. The fixed non-thinking prompt, greedy decoding and invalid-answer rule remained unchanged. Each run used the pinned public FP16 inference base on a T4. [Training record](data/upgrade_v2/trained_models_phase_b.json) and [checkpoint audit](data/upgrade_v2/phase_b_checkpoint_audit.json)
- First-token Yes and No logits were normalized over the two bare labels. Greedy answers and the inclusive probability cutoff at 0.5 were recorded separately because ties can decode No. Additional measures were AUROC, average precision (AUPRC), Brier score and positive-class expected calibration error with ten equal-width bins. Precision, specificity, FP and FN were reported at 80%, 85% and 90% recall targets. Retrospective cutoffs used the full sample. Five stratified folds with seed 42 selected the highest inclusive cutoff reaching each target on the other four folds. Achieved pooled recall can fall short. [ADE measurements](data/upgrade_v2/kaggle_phase_b/metrics.json)
- Four separate BiomedBERT classifiers used full supervised fine-tuning for two epochs and argmax classification on the original four conditions. They were an exploratory comparator. Architecture and training differ. These models are distinct from the out-of-fold filters. [BiomedBERT manifest](data/upgrade_v2/biomedbert_four/manifest.json)
- The zero-oracle filters did not receive clean labels or relation annotations. Five-fold out-of-fold BiomedBERT scores grouped identical token sequences. Cleanlab 2.9.0 used its noise-rate pruning rule. Separately, frozen Qwen judged drug, event and causal linkage. Inconsistent verdicts were abstentions, so those rows stayed. Causal-evidence filtering was audited for selection only. Neither causal subset was fine-tuned. Ground truth was used for retrospective filter evaluation. [Selection audit](data/upgrade_v2/phase_b_datasets/filter_audit.json)
- Phase B added a noisy control matched to the oracle's 14,209 rows and 2,923 observed positives, a Cleanlab subset of 13,826 rows, asymmetric noisy training and its 16,073-row Cleanlab subset. Asymmetric noise flipped 1,089 of 3,630 positives and 283 of 14,131 negatives (30% and approximately 2%). Retained labels were unchanged. The eight exploratory Phase B comparisons were oracle versus prior-matched, Cleanlab versus noisy, random removal, prior-matched and oracle, asymmetric noisy versus clean, and asymmetric Cleanlab versus asymmetric noisy and clean. [Paired comparisons](data/upgrade_v2/kaggle_phase_b/comparisons.json)

### Exploratory external validation

The official GitHub PHEE release at commit 41489b08675d0b63a1eb7cd4f2d1946952833eb1 superseded the earlier inaccessible mirror. The three splits were pooled for fixed-checkpoint evaluation. Of 4,827 records, 4,180 matched ADE after case folding and whitespace normalization, including 4,179 exact matches. Thirteen additional mixed sentences were removed. All normalized duplicates had already been excluded. Retained sentences had adverse events only (444 positives) or potential therapeutic events only (190 negatives). The latter define the therapeutic false-positive rate. Event type determined the label even for negated mentions. JSON cue flags and explicit BRAT event attributes were summarized separately. [Selection manifest](data/upgrade_v2/external_phee_github/dataset_manifest.json)

All eight Qwen adapters saw only sentence IDs and text as the external input. Labels were joined after inference. BiomedBERT weights were unavailable for external scoring. Exploratory contrasts compared Cleanlab with noisy, random removal, prior-matched, oracle and clean, plus asymmetric Cleanlab with asymmetric noisy. A 616-row sensitivity analysis removed 18 rows sharing numeric source-ID prefixes with ADE matches, including eight high-similarity pairs. A separate bootstrap resampled whole prefixes. Prefixes are proxies. Neither analysis proves document independence. [External audit](data/upgrade_v2/external_phee_github/independent_audit.json) and [sensitivity analysis](data/upgrade_v2/external_phee_github/sensitivity.json)

### Exploratory post-hoc recalibration

Existing scores alone supported the following analyses. Known-prior Bayes adjustment used the observed submitted label fraction for each model and the true evaluation prevalence (641/3,135 or 444/634). This oracle benchmark does not bound attainable F1. Expectation-maximization (EM) used only unlabeled target scores and the submitted prior. Scores were clipped to [0.000001, 0.999999] and the prior updated until absolute change was below 0.0000001 or 200 iterations elapsed. The last estimate was kept and nonconvergence flagged. Both adjustments used a 0.5 cutoff.

Five-fold cross-fitting maximized F1 on labeled fitting folds using the highest cutoff at a tie. The PHEE recall analyses followed the ADE threshold rule. For transfer, the median of five ADE fitting-fold cutoffs for F1 or 90% recall was applied to raw and Bayes-adjusted PHEE scores. A sensitivity analysis also selected cutoffs on adjusted ADE scores. Raw transfer and EM require no target labels. Cross-fitting and known-prior adjustment use target information and cannot be described as zero-shot validation. [Analysis settings](data/upgrade_v2/recalibration_audit/settings.json) and [independent reconstruction](data/upgrade_v2/recalibration_audit/independent_audit.json)

### Interpretation limits

- Paired differences use 10,000 shared sentence bootstrap draws with seed 42 and percentile 95% intervals. McNemar tests concern paired correctness. No multiplicity adjustment was made. Existing intervals do not test recalibrated F1. A difference interval spanning zero does not demonstrate equivalence.
- Each training condition represents one fitted model. Intervals omit training variability. Report-level clustering, repeated use of the same test sets, control selection, differences in retained text, residual corruption and class composition can affect apparent gains. Equal sample counts or observed priors do not isolate a single causal effect.
- Synthetic label noise, limited subgroup denominators, extensive source overlap and distinct negative definitions constrain transfer. Natural label errors, patient outcomes, workflow effects and prospective clinical safety were not evaluated. The work uses public text with no new recruitment or hospital-record collection. No institutional ethics determination is asserted.
- Pure prior shift and well-calibrated source scores are uncertain. An all-positive decision rule can attain high F1 on PHEE with zero specificity. EM reached its iteration limit for three estimates. Scores, operating points and false-positive and false-negative counts must be interpreted together. Deployment requires independent validation.
