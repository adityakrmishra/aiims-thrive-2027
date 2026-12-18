# Phase B complete results brief

## Main finding

Under 20% injected label noise, out-of-fold Cleanlab filtering raised greedy ADE F1 from 0.66436 to 0.72084 (paired ΔF1 and 95% CI +0.05648 [+0.04009, +0.07289]). False positives fell from 326 to 209, while missed ADEs rose from 160 to 162. Under asymmetric noise, filtered training still missed 465 of 641 ADEs. The direction and size of the effect depend on the noise regime and decision rule. [Held-out outcomes](metrics.json) and [paired estimates](comparisons.json).

## Scope and training

Four new Qwen3.5-2B LoRA adapters and four previously evaluated controls were compared on the same [3,135 ADE sentences](../../held_out_test.jsonl), including 641 positives and 2,494 negatives. All four original prediction files were reused, with their Phase A hashes checked. The external analysis is blocked.

The [training record](../trained_models_phase_b.json) and [checkpoint audit](../phase_b_checkpoint_audit.json) record the exact settings, IDs, archive digests and tensor counts. Each run used the original all-linear request resolved to q/k/v/o/gate/up/down, rank 16, alpha 32, dropout 0, one epoch, learning rate 1e-5, cosine schedule, warmup 0.1, weight decay 0, no synthetic augmentation and one AutoScientist iteration. The server selected the batch size. [Selection and error audit](../phase_b_datasets/filter_audit.json).

| New condition | Training rows | Positive | Optimizer steps | Tensors | Archive SHA-256 |
|---|---:|---:|---:|---:|---:|
| [prior_matched_noisy](../phase_b_datasets/prior_matched_noisy.jsonl) | 14209 | 2923 | 21 | 192 | aaaab35b84fd0309d0d752274069c37a2a9cbc00e1763c728ac4d6b5416c13e8 |
| [cleanlab_verified](../phase_b_datasets/cleanlab_verified.jsonl) | 13826 | 2934 | 21 | 192 | ba3fdcdd11da9030914d33b56349755ba2db475c86ef0c26377177bee9692611 |
| [asymmetric_fn_noisy](../phase_b_datasets/asymmetric_fn_noisy.jsonl) | 17761 | 2824 | 21 | 192 | f9a7a1b216c892833526471215348a4b34504548ecee0cb4929c28e928b3623b |
| [asymmetric_fn_cleanlab](../phase_b_datasets/asymmetric_fn_cleanlab.jsonl) | 16073 | 2278 | 21 | 192 | a09fc770a9616fa56900f06e4e8f1dcf79ef56f9ec8a4cc52dde556fb6b78d50 |

The first request for asymmetric_fn_cleanlab returned HTTP 429. After a cooldown, fresh duplicate checks and explicit authorization, one additional request used the same dataset and key. The [work log](../PROGRESS.md) records the sequence.

## Held-out ADE performance

The [evaluation manifest](manifest.json) records Qwen/Qwen3.5-2B revision 15852e8c16360a2fea060d615a32b45270f8a8fc, Tesla T4, FP16, the original prompt and chat template, thinking disabled and greedy decoding capped at eight tokens. Each model was unloaded before the next was loaded. The on-device adapter fingerprints are distinct. Greedy scores use the decoded answer, including invalid responses as errors. Condition links open the raw prediction files. [Full metric records](metrics.json) and [CSV](ade_metrics.csv).

| Condition | F1 | Precision | Recall | Specificity | Accuracy | Balanced accuracy | Invalid | TP | TN | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [clean](../logits_four/clean.jsonl) | 0.69360 | 0.75320 | 0.64275 | 0.94587 | 0.88389 | 0.79431 | 0 | 412 | 2359 | 135 | 229 |
| [noisy](../logits_four/noisy.jsonl) | 0.66436 | 0.59603 | 0.75039 | 0.86929 | 0.84498 | 0.80984 | 0 | 481 | 2168 | 326 | 160 |
| [random_control](../logits_four/random_control.jsonl) | 0.65563 | 0.55376 | 0.80343 | 0.83360 | 0.82743 | 0.81852 | 0 | 515 | 2079 | 415 | 126 |
| [verified](../logits_four/verified.jsonl) | 0.69289 | 0.74729 | 0.64587 | 0.94387 | 0.88293 | 0.79487 | 0 | 414 | 2354 | 140 | 227 |
| [prior_matched_noisy](prior_matched_noisy.jsonl) | 0.02157 | 0.87500 | 0.01092 | 0.99960 | 0.79745 | 0.50526 | 0 | 7 | 2493 | 1 | 634 |
| [cleanlab_verified](cleanlab_verified.jsonl) | 0.72084 | 0.69622 | 0.74727 | 0.91620 | 0.88166 | 0.83173 | 0 | 479 | 2285 | 209 | 162 |
| [asymmetric_fn_noisy](asymmetric_fn_noisy.jsonl) | 0.02157 | 0.87500 | 0.01092 | 0.99960 | 0.79745 | 0.50526 | 0 | 7 | 2493 | 1 | 634 |
| [asymmetric_fn_cleanlab](asymmetric_fn_cleanlab.jsonl) | 0.41363 | 0.83810 | 0.27457 | 0.98637 | 0.84083 | 0.63047 | 0 | 176 | 2460 | 34 | 465 |

### Ranking, calibration and sensitivity targets

First-token logits for bare Yes (9175) and No (2665) were renormalized over those two tokens. AP denotes non-interpolated average precision. Positive-class ECE uses ten equal-width bins. Lower Brier scores and ECE are better. The last three columns use the highest inclusive threshold reaching the target on the full test set. These values are retrospective. [Source](metrics.json).

| Condition | AUROC | AP | Brier | ECE | P@80 | P@85 | P@90 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clean | 0.92815 | 0.77491 | 0.08609 | 0.03920 | 0.66069 | 0.60690 | 0.54128 |
| Noisy | 0.89125 | 0.66475 | 0.17796 | 0.26049 | 0.55809 | 0.51078 | 0.45184 |
| Random removal | 0.89166 | 0.66630 | 0.18588 | 0.27338 | 0.55376 | 0.51119 | 0.44615 |
| Oracle verified | 0.92555 | 0.76747 | 0.08700 | 0.04250 | 0.65311 | 0.60488 | 0.53774 |
| Prior matched | 0.86965 | 0.62162 | 0.14038 | 0.10712 | 0.47623 | 0.44480 | 0.36489 |
| Cleanlab | 0.92920 | 0.78137 | 0.08398 | 0.03440 | 0.66279 | 0.60556 | 0.54796 |
| FN-heavy noisy | 0.89770 | 0.68337 | 0.12967 | 0.10783 | 0.55603 | 0.52103 | 0.45866 |
| FN-heavy Cleanlab | 0.91287 | 0.73663 | 0.11242 | 0.10621 | 0.60828 | 0.55955 | 0.49613 |

Five-fold cross-fitting selected cutoffs on the other four folds, then pooled held-out decisions. Cells show precision / achieved recall. An asterisk marks a missed target. [All 48 operating points](thresholds.csv) include the exact cutoffs, specificities and error counts.

| Condition | Target 0.80 | Target 0.85 | Target 0.90 |
|---|---:|---:|---:|
| Clean | 0.65941 / 0.80343 | 0.60354 / 0.85023 | 0.54049 / 0.89548∗ |
| Noisy | 0.55952 / 0.80655 | 0.51030 / 0.85023 | 0.44641 / 0.90328 |
| Random removal | 0.55711 / 0.80655 | 0.50980 / 0.85179 | 0.45000 / 0.89860∗ |
| Oracle verified | 0.65069 / 0.80499 | 0.59956 / 0.84555∗ | 0.53327 / 0.90016 |
| Prior matched | 0.47846 / 0.81435 | 0.44579 / 0.85959 | 0.36489 / 0.90796 |
| Cleanlab | 0.66069 / 0.80499 | 0.60198 / 0.85179 | 0.54885 / 0.89392∗ |
| FN-heavy noisy | 0.55796 / 0.80343 | 0.51453 / 0.85647 | 0.44806 / 0.90172 |
| FN-heavy Cleanlab | 0.61171 / 0.79875∗ | 0.55714 / 0.85179 | 0.49441 / 0.89704∗ |

## Paired contrasts

First condition minus second. Percentile 95% intervals use 10,000 paired sentence resamples with seed 42. Exact two-sided McNemar p-values test discordant greedy correctness, a different outcome from F1 and ranking. Discordances are first-only correct / second-only correct. All intervals and tests are unadjusted. [Full comparisons and missing contrasts](comparisons.json) and [CSV](paired_contrasts.csv).

| Contrast | ΔF1 [95% CI] | ΔAUROC [95% CI] | ΔAP [95% CI] | Discordances | McNemar p |
|---|---:|---:|---:|---:|---:|
| Oracle verified vs Prior matched | +0.67132 [+0.63754, +0.70216] | +0.05590 [+0.04786, +0.06426] | +0.14585 [+0.12459, +0.16719] | 407 / 139 | 1.716267e-31 |
| Cleanlab vs Noisy | +0.05648 [+0.04009, +0.07289] | +0.03795 [+0.03234, +0.04380] | +0.11663 [+0.09764, +0.13677] | 147 / 32 | 8.15506e-19 |
| Cleanlab vs Random removal | +0.06521 [+0.04677, +0.08383] | +0.03754 [+0.03193, +0.04340] | +0.11507 [+0.09665, +0.13474] | 215 / 45 | 9.394585e-28 |
| Cleanlab vs Prior matched | +0.69927 [+0.66775, +0.72929] | +0.05955 [+0.05107, +0.06837] | +0.15975 [+0.13593, +0.18327] | 472 / 208 | 1.658334e-24 |
| Cleanlab vs Oracle verified | +0.02796 [+0.00980, +0.04678] | +0.00365 [+0.00280, +0.00450] | +0.01391 [+0.00927, +0.01869] | 65 / 69 | 0.7956287 |
| FN-heavy noisy vs Clean | -0.67203 [-0.70342, -0.63831] | -0.03045 [-0.03518, -0.02581] | -0.09154 [-0.10740, -0.07545] | 134 / 405 | 1.238635e-32 |
| FN-heavy Cleanlab vs FN-heavy noisy | +0.39206 [+0.34977, +0.43275] | +0.01517 [+0.01250, +0.01792] | +0.05326 [+0.04423, +0.06239] | 169 / 33 | 3.328373e-23 |
| FN-heavy Cleanlab vs Clean | -0.27997 [-0.31930, -0.24120] | -0.01528 [-0.01796, -0.01266] | -0.03828 [-0.04670, -0.02971] | 101 / 236 | 1.365201e-13 |

## Interpretation and limits

### Identical confusion counts in two conditions

Prior-matched and unfiltered FN-heavy training each produced eight Yes answers, including seven true positives. They shared 6 positive predictions. The greedy answers differed on 4 rows and the probabilities differed on 3,117 rows. The training files, experiments, archive hashes, FP16 weight fingerprints and raw prediction files are distinct. Both models ranked many positives above negatives while rarely emitting Yes. The low greedy recall is real. Its training-level cause remains unresolved. [Row IDs and fingerprints](greedy_diagnostic.json).

### Sensitivity and study design

Cleanlab on the original noise had the highest observed F1 among these eight Qwen conditions. Compared with oracle verification, it detected 65 more ADEs and generated 69 more false positives. F1 weights the positive class, while McNemar counts corrections and regressions across both classes. This distinction explains why the positive F1 interval can coexist with similar overall accuracy. At the cross-fitted 0.90 recall target, Cleanlab reached only 0.89392. [Greedy confusion counts](ade_metrics.csv), [cutoff results](thresholds.csv) and [paired comparisons](comparisons.json).

The prior-matched and oracle-verified conditions both have 14,209 training examples with 2,923 observed positives. They share 12,098 exact texts. The matched control retains 2,111 injected label errors. This controls size and observed prevalence, while sentence composition remains different. The oracle uses the known agreement between corpus annotations. Cleanlab instead used out-of-fold BiomedBERT probabilities with access only to noisy labels and text. [Training subset evidence](../phase_b_datasets/filter_audit.json).

FN-heavy noise was simulated by flipping 1,089 positive labels and 283 negative labels. The FN-heavy Cleanlab condition is a separate observed-label filter. The asymmetric oracle and causal-evidence adapters were outside the authorized selection. Their seven unavailable comparisons are listed in [comparisons.json](comparisons.json). The two contrasts involving FN-heavy Cleanlab are exploratory.

Each condition represents one training run. The intervals describe sentence sampling variability conditional on these checkpoints. They omit training variability and possible dependence within publication. Repeated use of the same held-out split also limits confirmatory interpretation.

### External PHEE evaluation

Blocked for all conditions. Phase A produced only a [schema and access record](../external_phee/schema_manifest.json). The [new check](../phase_b_phee_access.json) again returned HTTP 401 for the Hub and parquet endpoints. No external scores, overlap counts, indication-trap or negation estimates are available. Generalization outside ADE Corpus V2 remains untested.

## Audit trail

The [independent score audit](independent_audit.json) verified 25,080 raw predictions and 4,675 numeric entries across eight adapters. Maximum absolute error was 7.7716e-16. All 48 exported threshold decisions reproduced the recorded confusion counts. The [protected inventory](../immutable_reference.json) still matches all 20 original files by digest and modification time. The [download receipt](download_receipt.json) identifies the private Kaggle version and file hashes. The [archived manifest](../logits_four/manifest.json) records original model settings and hashes.
