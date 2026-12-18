# Phase A & Zero-Oracle Filter Brief

## 1. Logit calibration and operating points

The four Qwen3.5-2B adapters used the [same held-out sentences](../held_out_test.jsonl) (3,135 total, 641 positive and 2,494 negative). The [manifest](logits_four/manifest.json) records Qwen/Qwen3.5-2B revision 15852e8c16360a2fea060d615a32b45270f8a8fc on a Tesla T4 in FP16. Each adapter ran separately with the v4 prompt and chat template, thinking disabled and greedy decoding capped at eight tokens. The [independent audit](logits_four/independent_audit.json) found zero changed raw answers or greedy labels among all 12,540 predictions versus [version 4](../kaggle_four/eval_predictions.jsonl).

The first-token score is softmax over the two bare label logits. Yes and No token IDs are 9175 and 2665. The leading-space variants (7179, 2233) were excluded. All first tokens were bare labels. The [four prediction files](logits_four/) retain both raw logits, their margin, the log normalizer and raw Yes + No mass. AP is non-interpolated average precision. ECE uses ten equal-width bins of predicted positive probability. Lower Brier and ECE values are better.

The last three columns report precision at the indicated recall targets. These retrospective thresholds use the evaluation labels and can overstate attainable performance. [Metric records](logits_four/metrics.json)

| Qwen | AUROC | AP | Brier | ECE | Min mass | Mean mass | P@80 | P@85 | P@90 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean | 0.92815 | 0.77491 | 0.08609 | 0.03920 | 0.99736 | 0.99935 | 0.66069 | 0.60690 | 0.54128 |
| Noisy | 0.89125 | 0.66475 | 0.17796 | 0.26049 | 0.99104 | 0.99497 | 0.55809 | 0.51078 | 0.45184 |
| Random control | 0.89166 | 0.66630 | 0.18588 | 0.27338 | 0.99102 | 0.99493 | 0.55376 | 0.51119 | 0.44615 |
| Verified | 0.92555 | 0.76747 | 0.08700 | 0.04250 | 0.99723 | 0.99928 | 0.65311 | 0.60488 | 0.53774 |

### Paired differences

First condition minus second. Percentile intervals use 10,000 paired sentence resamples with seed 42. They are unadjusted for multiple comparisons and conditional on the fitted checkpoints.

| Comparison | ΔAUROC | 95% CI | ΔAP | 95% CI |
|---|---:|---:|---:|---:|
| Verified vs noisy | +0.03430 | [+0.02917, +0.03969] | +0.10272 | [+0.08592, +0.12054] |
| Verified vs random control | +0.03389 | [+0.02872, +0.03931] | +0.10116 | [+0.08494, +0.11849] |
| Verified vs clean | -0.00260 | [-0.00314, -0.00206] | -0.00744 | [-0.00955, -0.00482] |
| Random control vs noisy | +0.00041 | [-0.00026, +0.00109] | +0.00156 | [-0.00018, +0.00340] |
| Clean vs noisy | +0.03690 | [+0.03141, +0.04261] | +0.11016 | [+0.09245, +0.12825] |

### Full-test thresholds and five-fold cross-fitted thresholds

The highest inclusive cutoff attaining the target on the fitting rows was used. Each cross-fitted cutoff was selected on four folds and evaluated on the remaining fold. Pooled held-out performance can miss the target. The [operating-point export](operating_points.csv) includes full-precision cutoffs, all five stratified fold thresholds and every count. Use the full precision shown. Rounding a cutoff can exclude tied scores. These are internal retrospective estimates. Clinical use would require independent validation.

**Oracle, full test**

| Qwen | Target | τ | Recall | Precision | Specificity | FP | FN | Reached |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean | 0.80 | 0.37387582277169656 | 0.80499 | 0.66069 | 0.89374 | 265 | 125 | Yes |
| Clean | 0.85 | 0.31069438321455395 | 0.85023 | 0.60690 | 0.85846 | 353 | 96 | Yes |
| Clean | 0.90 | 0.2146914191122419 | 0.90016 | 0.54128 | 0.80393 | 489 | 64 | Yes |
| Noisy | 0.80 | 0.48438008427698437 | 0.80187 | 0.55809 | 0.83681 | 407 | 127 | Yes |
| Noisy | 0.85 | 0.45713671682749485 | 0.85023 | 0.51078 | 0.79070 | 522 | 96 | Yes |
| Noisy | 0.90 | 0.4263215925474903 | 0.90016 | 0.45184 | 0.71933 | 700 | 64 | Yes |
| Random control | 0.80 | 0.5039061705290805 | 0.80343 | 0.55376 | 0.83360 | 415 | 126 | Yes |
| Random control | 0.85 | 0.47657965106367595 | 0.85491 | 0.51119 | 0.78990 | 524 | 93 | Yes |
| Random control | 0.90 | 0.4416730056646256 | 0.90484 | 0.44615 | 0.71131 | 720 | 61 | Yes |
| Verified | 0.80 | 0.37754066879814546 | 0.80187 | 0.65311 | 0.89054 | 273 | 127 | Yes |
| Verified | 0.85 | 0.31742626558767584 | 0.85023 | 0.60488 | 0.85726 | 356 | 96 | Yes |
| Verified | 0.90 | 0.22000709974589314 | 0.90016 | 0.53774 | 0.80112 | 496 | 64 | Yes |

**Cross-fitted, pooled held-out folds**

| Qwen | Target | τ range | Recall | Precision | Specificity | FP | FN | Reached |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean | 0.80 | 0.3665897363221599–0.38861802670584894 | 0.80343 | 0.65941 | 0.89334 | 266 | 126 | Yes |
| Clean | 0.85 | 0.29098086621490676–0.3276683008207139 | 0.85023 | 0.60354 | 0.85646 | 358 | 96 | Yes |
| Clean | 0.90 | 0.19436781101874467–0.23370635691404026 | 0.89548 | 0.54049 | 0.80433 | 488 | 67 | No |
| Noisy | 0.80 | 0.480478678047907–0.4882833952958347 | 0.80655 | 0.55952 | 0.83681 | 407 | 124 | Yes |
| Noisy | 0.85 | 0.44939263446475963–0.46490157137338844 | 0.85023 | 0.51030 | 0.79030 | 523 | 96 | Yes |
| Noisy | 0.90 | 0.41869690935568665–0.4301473485858429 | 0.90328 | 0.44641 | 0.71211 | 718 | 62 | Yes |
| Random control | 0.80 | 0.5–0.5078118642792044 | 0.80655 | 0.55711 | 0.83520 | 411 | 124 | Yes |
| Random control | 0.85 | 0.46490157137338844–0.4882833952958347 | 0.85179 | 0.50980 | 0.78949 | 525 | 95 | Yes |
| Random control | 0.90 | 0.4378234991142019–0.44939263446475963 | 0.89860 | 0.45000 | 0.71772 | 704 | 65 | No |
| Verified | 0.80 | 0.35936414516010196–0.38861802670584894 | 0.80499 | 0.65069 | 0.88893 | 277 | 125 | Yes |
| Verified | 0.85 | 0.2877678157610531–0.3311197396289915 | 0.84555 | 0.59956 | 0.85485 | 362 | 99 | No |
| Verified | 0.90 | 0.20181322226037882–0.22815650216092537 | 0.90016 | 0.53327 | 0.79751 | 505 | 64 | Yes |

The following cross-fitted recall targets were missed by Qwen adapters — Clean at 0.90 (0.89548), Random control at 0.90 (0.89860), Verified at 0.85 (0.84555). The 0.90 target produced 505 false positives and 64 false negatives with verified training, compared with 718 and 62 for noisy training. The two achieved recalls differ slightly.

## 2. PHEE external validation

Blocked. The [named repository](https://huggingface.co/datasets/sarus-tech/phee) and its dataset server returned HTTP 401. The indexed viewer showed three splits and fields id (string), context (string), is_mult_event (bool) and annotations (list). One annotations[].events[].event_type example showed Adverse_event. The live schema, splits, negative event definition and negation/speculation annotations could not be verified. No alternative source or invented labels were used. [Schema and access record](external_phee/schema_manifest.json)

| Model | Greedy and ranking metrics | Indication-trap FPR | Negation and speculation | Overlap |
|---|---:|---:|---:|---:|
| Clean | Unavailable | Unavailable | Unavailable | Unknown |
| Noisy | Unavailable | Unavailable | Unavailable | Unknown |
| Random control | Unavailable | Unavailable | Unavailable | Unknown |
| Verified | Unavailable | Unavailable | Unavailable | Unknown |

## 3. BiomedBERT vs Qwen3.5-2B

microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext used full supervised fine-tuning, two epochs, constant learning rate 2e-5, seed 42, batch 32 and FP16 mixed precision on a Tesla T4. The [training manifest](biomedbert_four/manifest.json) records the pinned revision, inputs and epoch traces. The Qwen runs used the existing LoRA checkpoints. The systems differ in training protocol, model family and prediction rule. The comparison cannot identify a causal architecture effect. [BiomedBERT metrics](biomedbert_four/metrics.json) and [independent audit](biomedbert_four/independent_audit.json). F1 uses the actual greedy Qwen answers and BiomedBERT argmax. All 60 Qwen ties at p_yes = 0.5 decoded No.

| Model | Condition | F1 | Precision | Recall | Specificity | AUROC | AP | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen | Clean | 0.69360 | 0.75320 | 0.64275 | 0.94587 | 0.92815 | 0.77491 | 0.08609 | 0.03920 |
| Qwen | Noisy | 0.66436 | 0.59603 | 0.75039 | 0.86929 | 0.89125 | 0.66475 | 0.17796 | 0.26049 |
| Qwen | Random control | 0.65563 | 0.55376 | 0.80343 | 0.83360 | 0.89166 | 0.66630 | 0.18588 | 0.27338 |
| Qwen | Verified | 0.69289 | 0.74729 | 0.64587 | 0.94387 | 0.92555 | 0.76747 | 0.08700 | 0.04250 |
| BiomedBERT | Clean | 0.87553 | 0.80078 | 0.96568 | 0.93825 | 0.98867 | 0.95866 | 0.04408 | 0.04037 |
| BiomedBERT | Noisy | 0.84687 | 0.78533 | 0.91888 | 0.93545 | 0.97841 | 0.92664 | 0.07075 | 0.16491 |
| BiomedBERT | Random control | 0.85800 | 0.82754 | 0.89080 | 0.95229 | 0.97816 | 0.91915 | 0.07094 | 0.15741 |
| BiomedBERT | Verified | 0.88513 | 0.83821 | 0.93760 | 0.95349 | 0.98831 | 0.95377 | 0.03988 | 0.03265 |

Both systems gained F1 from noisy to verified training. Recall decreased for Qwen and increased for BiomedBERT. The original verified condition exploited the equivalence of the two corpus annotations. The clean condition still had higher Qwen AUROC and AP. Single training runs cannot quantify between-run variation. Sentence resampling also cannot account for possible dependence within source reports.

## 4. Candidate training sets and filter audit

A filter true positive is a removed row whose label was deliberately flipped. Residual noise uses the retained count as denominator. Every candidate preserves the observed labels of retained rows. Prior matching samples by observed label with seed 777. Its removal statistics are descriptive. Asymmetric corruption flips 1,089 positive and 283 negative labels using seed 42. [Filter metrics and exact overlaps](phase_b_datasets/filter_audit.json) and [independent audit](phase_b_datasets/independent_audit.json).

| Upload | Retained | Positive | Errors left | Noise | Filter P | Filter R | Filter F1 | Invalid verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [prior_matched_noisy](phase_b_datasets/prior_matched_noisy.jsonl) | 14209 | 20.5715% | 2111 | 14.8568% | 0.40569 | 0.40569 | 0.40569 | — |
| [cleanlab_verified](phase_b_datasets/cleanlab_verified.jsonl) | 13826 | 21.2209% | 347 | 2.5098% | 0.81449 | 0.90231 | 0.85615 | — |
| [causal_evidence_verified](phase_b_datasets/causal_evidence_verified.jsonl) | 12972 | 9.7518% | 683 | 5.2652% | 0.59908 | 0.80771 | 0.68793 | 6.5424% |
| [asymmetric_fn_noisy](phase_b_datasets/asymmetric_fn_noisy.jsonl) | 17761 | 15.9000% | 1372 | 7.7248% | — | — | — | — |
| [asymmetric_fn_cleanlab](phase_b_datasets/asymmetric_fn_cleanlab.jsonl) | 16073 | 14.1728% | 254 | 1.5803% | 0.66232 | 0.81487 | 0.73072 | — |
| [asymmetric_fn_causal](phase_b_datasets/asymmetric_fn_causal.jsonl) | 15579 | 6.7142% | 878 | 5.6358% | 0.22640 | 0.36006 | 0.27800 | 6.5424% |

Prior matching retained 2,923 positive and 11,286 negative observed labels. Of those rows, 2,111 were flipped. The matched subset shares 12,098 exact texts with verified, 11,339 with random control, and 14,209 with noisy. All six candidates have zero exact or normalized held-out text matches. Normalization used Unicode NFKC, case folding and collapsed whitespace.

The two BiomedBERT filters each received one text and observed-label file. Five stratified folds grouped identical token sequences together. Local Cleanlab 2.9.0 replay of default prune_by_noise_rate matched every flag on both [20% noise](oof_noise/oof.jsonl) and [asymmetric noise](oof_asym/oof.jsonl). Clean labels and relation tables were excluded from the model inputs. The [asymmetric audit](phase_b_datasets/asymmetric_fn_noise_injection_audit.jsonl) and [selection record](phase_b_datasets/selection_audit.jsonl) allow row-by-row reconstruction.

The frozen Qwen/Qwen3.5-2B model (revision 15852e8c16360a2fea060d615a32b45270f8a8fc) processed 17,761 ID and text pairs once on Tesla T4 in FP16 with thinking disabled. The [manifest](causal/manifest.json) records 1686.30 s for inference and 1806.37 s including setup. Each [response](causal/verdicts.jsonl) specifies drug, adverse effect, explicit link and ADE or NON_ADE. The [response audit](causal/response_audit.json) found 0 syntax failures and 1,162 internal contradictions. All 1,162 invalid verdicts were treated as abstentions and the source rows retained in both noise regimes. Only contradictions between a valid verdict and an observed label led to removal.

### Removal errors by direction

An injected positive-to-negative flip simulates a missed ADE. A negative-to-positive flip simulates a false report. Counts below show flips removed over flips injected. These are simulated label errors. The filter audit does not measure downstream held-out performance.

| Condition | Positive → negative removed | Negative → positive removed | Unflipped ADEs lost | Unflipped negatives lost |
|---|---:|---:|---:|---:|
| prior_matched_noisy | 50/707 | 1,391/2,845 | 1454 | 657 |
| cleanlab_verified | 609/707 | 2,596/2,845 | 238 | 492 |
| causal_evidence_verified | 152/707 | 2,717/2,845 | 1786 | 134 |
| asymmetric_fn_noisy | 0/1,089 | 0/283 | 0 | 0 |
| asymmetric_fn_cleanlab | 846/1,089 | 272/283 | 274 | 296 |
| asymmetric_fn_causal | 229/1,089 | 265/283 | 1513 | 175 |

Of 254 residual asymmetric Cleanlab errors, 243 were missed ADEs. Its retained positive fraction fell from 15.9000% to 14.1728%. Dropping errors cannot restore their missing positive supervision. Measure downstream sensitivity explicitly.

## 5. Recommended Phase B runs

I recommend four future Qwen LoRA runs, in this order. None was submitted or trained in this phase. Use the original training settings and test protocol. Keep positive-class F1 as the primary outcome and report precision, recall and calibration alongside it.

1. **prior_matched_noisy** — Compare with verified at identical row and observed class counts. The texts still differ and matching alone reduced residual corruption to 14.8568%.
2. **cleanlab_verified** — Compare with noisy, random control and the original verified reference. This tests how much of the gain persists when filtering uses only noisy training data.
3. **asymmetric_fn_noisy** — Establish the unfiltered baseline for the missed-ADE simulation.
4. **asymmetric_fn_cleanlab** — Compare with run 3, particularly the number of missed ADEs. The training subset lost 274 unflipped positives, so lower training noise does not guarantee better recall.

Defer both causal subsets. The frozen model discarded 1,786 unflipped ADEs under the original noise and 1,513 under asymmetric noise. In the latter case it caught only 229 of 1,089 missed ADEs and left a positive fraction of 6.7142%. These are measured selection effects. Downstream results remain unknown.

These six files already contain prompt and completion fields. A future launcher must accept that format directly and keep the original four runs and their records intact. Each training submission requires separate approval.

### Verification record

The five private Kaggle T4 runs have locally checked source snapshots, input hashes and download receipts. Both model score audits passed. Replaying the exported cutoffs reproduced all 48 confusion matrices. The 20 protected files retained their recorded hashes and modification times. See the [handoff checks](handoff_checks.json), [protected file inventory](immutable_reference.json) and [timestamped work log](PROGRESS.md).
