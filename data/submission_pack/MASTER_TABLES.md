# THRIVE 2027 · Adverse drug event detection

**Master tables for poster, oral presentation and manuscript**  
The prespecified primary endpoint was positive-class F1 for oracle verification versus noisy training on held-out ADE Corpus V2 sentences. Additional controls, ranking analyses, PHEE validation and recalibration are exploratory. All results refer to fixed trained models.

**Reading the tables.** Rates use the 0–1 scale unless marked %. Recall means sensitivity. FP and FN count false positives and false negatives. AUPRC is non-interpolated average precision. Expected calibration error (ECE) uses ten equal-width bins. Lower Brier score and ECE indicate smaller probability errors. Links display paths relative to the project root.

## 1. Training conditions

Counts refer to submitted labels before any internal provider split. The first four conditions also have BiomedBERT comparators. Oracle verification uses agreement between the two corpus annotations. The prior-matched sample controls size and observed class distribution, while sentence membership differs. FN-heavy corruption flips 30% of positive and 2% of negative labels.

| Condition | Saved key | Positive | Negative | Total | Positive % |
| --- | --- | ---: | ---: | ---: | ---: |
| Clean | `clean` | 3,630 | 14,131 | 17,761 | 20.438% |
| Noisy | `noisy` | 5,768 | 11,993 | 17,761 | 32.476% |
| Random removal | `random_control` | 4,686 | 9,523 | 14,209 | 32.979% |
| Oracle verified | `verified` | 2,923 | 11,286 | 14,209 | 20.571% |
| Prior-matched noisy | `prior_matched_noisy` | 2,923 | 11,286 | 14,209 | 20.571% |
| Cleanlab | `cleanlab_verified` | 2,934 | 10,892 | 13,826 | 21.221% |
| FN-heavy noisy | `asymmetric_fn_noisy` | 2,824 | 14,937 | 17,761 | 15.900% |
| FN-heavy Cleanlab | `asymmetric_fn_cleanlab` | 2,278 | 13,795 | 16,073 | 14.173% |

**Sources**  [data/upgrade_v2/recalibration_audit/inputs.json](../upgrade_v2/recalibration_audit/inputs.json) · [data/upgrade_v2/phase_b_datasets/filter_audit.json](../upgrade_v2/phase_b_datasets/filter_audit.json) · [data/upgrade_v2/biomedbert_four/manifest.json](../upgrade_v2/biomedbert_four/manifest.json)

## 2. Held-out ADE Corpus V2

**3,135 sentences · 641 adverse events · 2,494 negatives.** Qwen3.5-2B uses the saved greedy Yes/No answer. BiomedBERT uses the class with the highest score. All outputs were valid. Differences in training protocol and decision rules preclude attributing differences solely to model architecture.

### 2a. Classification and error counts

| Family | Condition | F1 | Precision | Recall | Specificity | Accuracy | Balanced accuracy | TP | FP | FN | TN |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | Clean | 0.6936 | 0.7532 | 0.6427 | 0.9459 | 0.8839 | 0.7943 | 412 | 135 | 229 | 2,359 |
| Qwen | Noisy | 0.6644 | 0.5960 | 0.7504 | 0.8693 | 0.8450 | 0.8098 | 481 | 326 | 160 | 2,168 |
| Qwen | Random removal | 0.6556 | 0.5538 | 0.8034 | 0.8336 | 0.8274 | 0.8185 | 515 | 415 | 126 | 2,079 |
| Qwen | Oracle verified | 0.6929 | 0.7473 | 0.6459 | 0.9439 | 0.8829 | 0.7949 | 414 | 140 | 227 | 2,354 |
| Qwen | Prior-matched noisy | 0.0216 | 0.8750 | 0.0109 | 0.9996 | 0.7974 | 0.5053 | 7 | 1 | 634 | 2,493 |
| Qwen | Cleanlab | 0.7208 | 0.6962 | 0.7473 | 0.9162 | 0.8817 | 0.8317 | 479 | 209 | 162 | 2,285 |
| Qwen | FN-heavy noisy | 0.0216 | 0.8750 | 0.0109 | 0.9996 | 0.7974 | 0.5053 | 7 | 1 | 634 | 2,493 |
| Qwen | FN-heavy Cleanlab | 0.4136 | 0.8381 | 0.2746 | 0.9864 | 0.8408 | 0.6305 | 176 | 34 | 465 | 2,460 |
| BiomedBERT | Clean | 0.8755 | 0.8008 | 0.9657 | 0.9383 | 0.9439 | 0.9520 | 619 | 154 | 22 | 2,340 |
| BiomedBERT | Noisy | 0.8469 | 0.7853 | 0.9189 | 0.9354 | 0.9321 | 0.9272 | 589 | 161 | 52 | 2,333 |
| BiomedBERT | Random removal | 0.8580 | 0.8275 | 0.8908 | 0.9523 | 0.9397 | 0.9215 | 571 | 119 | 70 | 2,375 |
| BiomedBERT | Oracle verified | 0.8851 | 0.8382 | 0.9376 | 0.9535 | 0.9502 | 0.9455 | 601 | 116 | 40 | 2,378 |

**Sources**  [data/upgrade_v2/kaggle_phase_b/metrics.json](../upgrade_v2/kaggle_phase_b/metrics.json) · [data/upgrade_v2/biomedbert_four/metrics.json](../upgrade_v2/biomedbert_four/metrics.json) · [data/upgrade_v2/biomedbert_four/manifest.json](../upgrade_v2/biomedbert_four/manifest.json)

### 2b. Ranking and probability calibration

Qwen probabilities renormalize the first-token Yes and No logits. The BiomedBERT probabilities come from its classification head. Ranking metrics do not use the greedy decision threshold.

| Family | Condition | AUROC | AUPRC | Brier | ECE |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen | Clean | 0.92815 | 0.77491 | 0.08609 | 0.03920 |
| Qwen | Noisy | 0.89125 | 0.66475 | 0.17796 | 0.26049 |
| Qwen | Random removal | 0.89166 | 0.66630 | 0.18588 | 0.27338 |
| Qwen | Oracle verified | 0.92555 | 0.76747 | 0.08700 | 0.04250 |
| Qwen | Prior-matched noisy | 0.86965 | 0.62162 | 0.14038 | 0.10712 |
| Qwen | Cleanlab | 0.92920 | 0.78137 | 0.08398 | 0.03440 |
| Qwen | FN-heavy noisy | 0.89770 | 0.68337 | 0.12967 | 0.10783 |
| Qwen | FN-heavy Cleanlab | 0.91287 | 0.73663 | 0.11242 | 0.10621 |
| BiomedBERT | Clean | 0.98867 | 0.95866 | 0.04408 | 0.04037 |
| BiomedBERT | Noisy | 0.97841 | 0.92664 | 0.07075 | 0.16491 |
| BiomedBERT | Random removal | 0.97816 | 0.91915 | 0.07094 | 0.15741 |
| BiomedBERT | Oracle verified | 0.98831 | 0.95377 | 0.03988 | 0.03265 |

**Sources**  [data/upgrade_v2/kaggle_phase_b/metrics.json](../upgrade_v2/kaggle_phase_b/metrics.json) · [data/upgrade_v2/biomedbert_four/metrics.json](../upgrade_v2/biomedbert_four/metrics.json) · [data/upgrade_v2/logits_four/metrics.json](../upgrade_v2/logits_four/metrics.json)

### 2c. Cross-fitted sensitivity targets

Cells give **precision / observed recall**. Each fold uses cutoffs selected on the other four stratified folds. A dagger denotes a missed target. The final columns show error counts at the 90% target. These cutoffs use local labels.

| Family | Condition | 80% target | 85% target | 90% target | Specificity at 90% | FP at 90% | FN at 90% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | Clean | 0.6594 / 0.8034 | 0.6035 / 0.8502 | 0.5405 / 0.8955 † | 0.8043 | 488 | 67 |
| Qwen | Noisy | 0.5595 / 0.8066 | 0.5103 / 0.8502 | 0.4464 / 0.9033 | 0.7121 | 718 | 62 |
| Qwen | Random removal | 0.5571 / 0.8066 | 0.5098 / 0.8518 | 0.4500 / 0.8986 † | 0.7177 | 704 | 65 |
| Qwen | Oracle verified | 0.6507 / 0.8050 | 0.5996 / 0.8456 † | 0.5333 / 0.9002 | 0.7975 | 505 | 64 |
| Qwen | Prior-matched noisy | 0.4785 / 0.8144 | 0.4458 / 0.8596 | 0.3649 / 0.9080 | 0.5938 | 1013 | 59 |
| Qwen | Cleanlab | 0.6607 / 0.8050 | 0.6020 / 0.8518 | 0.5489 / 0.8939 † | 0.8111 | 471 | 68 |
| Qwen | FN-heavy noisy | 0.5580 / 0.8034 | 0.5145 / 0.8565 | 0.4481 / 0.9017 | 0.7145 | 712 | 63 |
| Qwen | FN-heavy Cleanlab | 0.6117 / 0.7988 † | 0.5571 / 0.8518 | 0.4944 / 0.8970 † | 0.7642 | 588 | 66 |
| BiomedBERT | Clean | 0.9532 / 0.7941 † | 0.9269 / 0.8502 | 0.9042 / 0.8986 † | 0.9755 | 61 | 65 |
| BiomedBERT | Noisy | 0.9162 / 0.8019 | 0.8864 / 0.8518 | 0.8293 / 0.9017 | 0.9523 | 119 | 63 |
| BiomedBERT | Random removal | 0.8904 / 0.7988 † | 0.8598 / 0.8518 | 0.8136 / 0.8986 † | 0.9471 | 132 | 65 |
| BiomedBERT | Oracle verified | 0.9428 / 0.7972 † | 0.9223 / 0.8518 | 0.8875 / 0.8986 † | 0.9707 | 73 | 65 |

**Sources**  [data/upgrade_v2/kaggle_phase_b/metrics.json](../upgrade_v2/kaggle_phase_b/metrics.json) · [data/upgrade_v2/kaggle_phase_b/thresholds.csv](../upgrade_v2/kaggle_phase_b/thresholds.csv) · [data/upgrade_v2/biomedbert_four/metrics.json](../upgrade_v2/biomedbert_four/metrics.json)

## 3. Paired ADE comparisons

Differences are first minus second. Percentile confidence intervals use 10,000 paired sentence resamples with seed 42. Exact two-sided McNemar tests compare discordant correctness. The p-values do not test F1 or ranking. All intervals and tests are unadjusted. They omit training variability and possible within-report dependence. These conventions also apply to the PHEE comparisons.

### 3a. Original comparison and four additional exploratory contrasts

Only the oracle verified minus noisy F1 contrast was the primary endpoint. Ranking was added later.

| First − second | ΔF1 [95% CI] | ΔAUROC [95% CI] | ΔAUPRC [95% CI] | Only correct, first / second | McNemar p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Oracle verified − Noisy | +0.02852 [+0.00702, +0.04961] | +0.03430 [+0.02917, +0.03969] | +0.10272 [+0.08592, +0.12054] | 186 / 67 | 3.9595e-14 |
| Oracle verified − Random removal | +0.03725 [+0.01216, +0.06254] | +0.03389 [+0.02872, +0.03931] | +0.10116 [+0.08494, +0.11849] | 275 / 101 | 9.8558e-20 |
| Oracle verified − Clean | -0.00072 [-0.00670, +0.00557] | -0.00260 [-0.00314, -0.00206] | -0.00744 [-0.00955, -0.00482] | 5 / 8 | 0.58105 |
| Random removal − Noisy | -0.00873 [-0.02156, +0.00424] | +0.00041 [-0.00026, +0.00109] | +0.00156 [-0.00018, +0.00340] | 34 / 89 | 7.432e-07 |
| Clean − Noisy | +0.02924 [+0.00720, +0.05086] | +0.03690 [+0.03141, +0.04261] | +0.11016 [+0.09245, +0.12825] | 192 / 70 | 2.5926e-14 |

**Sources**  [data/kaggle_evaluation/final_results.json](../kaggle_evaluation/final_results.json) · [data/kaggle_four/final_results.json](../kaggle_four/final_results.json) · [data/upgrade_v2/logits_four/metrics.json](../upgrade_v2/logits_four/metrics.json)

### 3b. Exploratory Phase B comparisons

| First − second | ΔF1 [95% CI] | ΔAUROC [95% CI] | ΔAUPRC [95% CI] | Only correct, first / second | McNemar p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Oracle verified − Prior-matched noisy | +0.67132 [+0.63754, +0.70216] | +0.05590 [+0.04786, +0.06426] | +0.14585 [+0.12459, +0.16719] | 407 / 139 | 1.7163e-31 |
| Cleanlab − Noisy | +0.05648 [+0.04009, +0.07289] | +0.03795 [+0.03234, +0.04380] | +0.11663 [+0.09764, +0.13677] | 147 / 32 | 8.1551e-19 |
| Cleanlab − Random removal | +0.06521 [+0.04677, +0.08383] | +0.03754 [+0.03193, +0.04340] | +0.11507 [+0.09665, +0.13474] | 215 / 45 | 9.3946e-28 |
| Cleanlab − Prior-matched noisy | +0.69927 [+0.66775, +0.72929] | +0.05955 [+0.05107, +0.06837] | +0.15975 [+0.13593, +0.18327] | 472 / 208 | 1.6583e-24 |
| Cleanlab − Oracle verified | +0.02796 [+0.00980, +0.04678] | +0.00365 [+0.00280, +0.00450] | +0.01391 [+0.00927, +0.01869] | 65 / 69 | 0.79563 |
| FN-heavy noisy − Clean | -0.67203 [-0.70342, -0.63831] | -0.03045 [-0.03518, -0.02581] | -0.09154 [-0.10740, -0.07545] | 134 / 405 | 1.2386e-32 |
| FN-heavy Cleanlab − FN-heavy noisy | +0.39206 [+0.34977, +0.43275] | +0.01517 [+0.01250, +0.01792] | +0.05326 [+0.04423, +0.06239] | 169 / 33 | 3.3284e-23 |
| FN-heavy Cleanlab − Clean | -0.27997 [-0.31930, -0.24120] | -0.01528 [-0.01796, -0.01266] | -0.03828 [-0.04670, -0.02971] | 101 / 236 | 1.3652e-13 |

The causal-evidence subsets and an asymmetric oracle adapter were never trained. Their comparisons remain unavailable.

**Sources**  [data/upgrade_v2/kaggle_phase_b/comparisons.json](../upgrade_v2/kaggle_phase_b/comparisons.json) · [data/upgrade_v2/kaggle_phase_b/independent_audit.json](../upgrade_v2/kaggle_phase_b/independent_audit.json)

## 4. Training filters without oracle labels

Cleanlab used five-fold out-of-fold BiomedBERT probabilities from noisy labels. A frozen Qwen model assessed the drug, effect and explicit link for causal evidence. The audit uses known injected flips to score removal decisions. True positives here are removed flips. False positives are removed unflipped examples. Residual noise uses retained rows.

| Noise | Filter | Kept | Dropped | Flips removed / injected | Unflipped lost | Flips left | Residual % | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Symmetric | Cleanlab | 13,826 | 3,935 | 3,205 / 3,552 | 730 | 347 | 2.510% | 0.81449 | 0.90231 | 0.85615 |
| Symmetric | Causal evidence | 12,972 | 4,789 | 2,869 / 3,552 | 1,920 | 683 | 5.265% | 0.59908 | 0.80771 | 0.68793 |
| FN-heavy | Cleanlab | 16,073 | 1,688 | 1,118 / 1,372 | 570 | 254 | 1.580% | 0.66232 | 0.81487 | 0.73072 |
| FN-heavy | Causal evidence | 15,579 | 2,182 | 494 / 1,372 | 1,688 | 878 | 5.636% | 0.22640 | 0.36006 | 0.27800 |

The same 1,162 contradictory verdicts among 17,761 causal-evidence responses were retained as abstentions in each noise regime. No downstream performance estimate exists for those subsets. The prior-matched control retained 2,111 flips among 14,209 rows and shared 12,098 texts with oracle verification.

**Sources**  [data/upgrade_v2/phase_b_datasets/filter_audit.json](../upgrade_v2/phase_b_datasets/filter_audit.json) · [data/upgrade_v2/phase_b_datasets/independent_audit.json](../upgrade_v2/phase_b_datasets/independent_audit.json) · [data/upgrade_v2/causal/response_audit.json](../upgrade_v2/causal/response_audit.json) · [data/upgrade_v2/PHASE_A_AND_ZERO_ORACLE_FILTER_BRIEF.md](../upgrade_v2/PHASE_A_AND_ZERO_ORACLE_FILTER_BRIEF.md)

## 5. PHEE external evaluation

We pooled 4,827 sentences from the public GitHub release. Excluding 4,180 normalized ADE matches (including 4,179 exact matches) and 13 additional mixed sentences left 634 unique rows. The 444 positives contain adverse events only. All 190 negatives are potential therapeutic events. Trap FPR equals FP divided by 190. The evaluation used existing adapters with no PHEE fine-tuning. The original BiomedBERT jobs did not persist reusable weights for PHEE inference.

| Qwen | F1 | Precision | Recall | Specificity | Accuracy | Balanced accuracy | Trap FPR | TP | FP | FN | TN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | 0.6824 | 0.9831 | 0.5225 | 0.9789 | 0.6593 | 0.7507 | 0.0211 | 232 | 4 | 212 | 186 |
| Noisy | 0.8171 | 0.9633 | 0.7095 | 0.9368 | 0.7776 | 0.8232 | 0.0632 | 315 | 12 | 129 | 178 |
| Random removal | 0.8536 | 0.9606 | 0.7680 | 0.9263 | 0.8155 | 0.8472 | 0.0737 | 341 | 14 | 103 | 176 |
| Oracle verified | 0.6901 | 0.9833 | 0.5315 | 0.9789 | 0.6656 | 0.7552 | 0.0211 | 236 | 4 | 208 | 186 |
| Prior-matched noisy | 0.0310 | 1.0000 | 0.0158 | 1.0000 | 0.3107 | 0.5079 | 0.0000 | 7 | 0 | 437 | 190 |
| Cleanlab | 0.7745 | 0.9760 | 0.6419 | 0.9632 | 0.7382 | 0.8025 | 0.0368 | 285 | 7 | 159 | 183 |
| FN-heavy noisy | 0.0267 | 1.0000 | 0.0135 | 1.0000 | 0.3091 | 0.5068 | 0.0000 | 6 | 0 | 438 | 190 |
| FN-heavy Cleanlab | 0.3700 | 0.9902 | 0.2275 | 0.9947 | 0.4574 | 0.6111 | 0.0053 | 101 | 1 | 343 | 189 |

**Sources**  [data/upgrade_v2/external_phee_github/dataset_manifest.json](../upgrade_v2/external_phee_github/dataset_manifest.json) · [data/upgrade_v2/external_phee_github/metrics.json](../upgrade_v2/external_phee_github/metrics.json) · [data/upgrade_v2/external_phee_github/biomedbert_inventory.json](../upgrade_v2/external_phee_github/biomedbert_inventory.json)

### 5a. Ranking, calibration and shared-source sensitivity

Removing 18 rows sharing a numeric ID prefix with an excluded ADE match left 616 sentences (430 positive, 186 negative). This excluded all eight high word-overlap pairs from the exploratory Jaccard screen. Prefixes are proxies. Document independence remains uncertain.

| Qwen | AUROC | AUPRC | Brier | ECE | 616 F1 | 616 AUROC | 616 AUPRC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | 0.92207 | 0.96365 | 0.23425 | 0.34109 | 0.68285 | 0.92157 | 0.96322 |
| Noisy | 0.91629 | 0.96179 | 0.18761 | 0.26055 | 0.81769 | 0.91593 | 0.96148 |
| Random removal | 0.91929 | 0.96308 | 0.18025 | 0.26181 | 0.85382 | 0.91889 | 0.96274 |
| Oracle verified | 0.92324 | 0.96438 | 0.22872 | 0.33345 | 0.69080 | 0.92275 | 0.96400 |
| Prior-matched noisy | 0.87777 | 0.94515 | 0.36541 | 0.43171 | 0.03204 | 0.87888 | 0.94536 |
| Cleanlab | 0.92300 | 0.96459 | 0.20039 | 0.29567 | 0.77075 | 0.92241 | 0.96413 |
| FN-heavy noisy | 0.91529 | 0.96135 | 0.40682 | 0.49352 | 0.02752 | 0.91555 | 0.96133 |
| FN-heavy Cleanlab | 0.92610 | 0.96616 | 0.38689 | 0.48858 | 0.37970 | 0.92578 | 0.96586 |

**Sources**  [data/upgrade_v2/external_phee_github/metrics.json](../upgrade_v2/external_phee_github/metrics.json) · [data/upgrade_v2/external_phee_github/sensitivity.json](../upgrade_v2/external_phee_github/sensitivity.json) · [data/upgrade_v2/external_phee_github/near_overlap.json](../upgrade_v2/external_phee_github/near_overlap.json) · [data/upgrade_v2/recalibration_audit/phee_evidence.json](../upgrade_v2/recalibration_audit/phee_evidence.json)

### 5b. Exploratory paired PHEE contrasts

| First − second | ΔF1 [95% CI] | ΔAUROC [95% CI] | ΔAUPRC [95% CI] | Only correct, first / second | McNemar p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cleanlab − Noisy | -0.04266 [-0.06469, -0.02171] | +0.00672 [-0.00212, +0.01590] | +0.00280 [-0.00147, +0.00723] | 12 / 37 | 0.00046976 |
| Cleanlab − Random removal | -0.07911 [-0.10356, -0.05585] | +0.00371 [-0.00464, +0.01245] | +0.00151 [-0.00261, +0.00566] | 9 / 58 | 6.8115e-10 |
| Cleanlab − Prior-matched noisy | +0.74341 [+0.70473, +0.78102] | +0.04523 [+0.02969, +0.06210] | +0.01945 [+0.01221, +0.02741] | 278 / 7 | 9.2835e-73 |
| Cleanlab − Oracle verified | +0.08440 [+0.06074, +0.10939] | -0.00024 [-0.00188, +0.00139] | +0.00021 [-0.00082, +0.00140] | 49 / 3 | 1.0427e-11 |
| Cleanlab − Clean | +0.09210 [+0.06739, +0.11856] | +0.00093 [-0.00068, +0.00258] | +0.00095 [-0.00019, +0.00242] | 53 / 3 | 8.1371e-13 |
| FN-heavy Cleanlab − FN-heavy noisy | +0.34330 [+0.29221, +0.39415] | +0.01082 [+0.00545, +0.01669] | +0.00482 [+0.00222, +0.00762] | 95 / 1 | 2.4486e-27 |

The ranking intervals exclude zero for both metrics only for Cleanlab versus prior-matched noisy and FN-heavy Cleanlab versus FN-heavy noisy. These comparisons use the original greedy responses and raw rankings, before recalibration.

**Sources**  [data/upgrade_v2/external_phee_github/comparisons.json](../upgrade_v2/external_phee_github/comparisons.json) · [data/upgrade_v2/external_phee_github/independent_audit.json](../upgrade_v2/external_phee_github/independent_audit.json)

### 5c. Negation and speculation

Processed JSON flags correspond to cue spans. BRAT flags refer to explicit event attributes. Rows can belong to both subgroups. Event type determines the binary label even when a cue is present. Tiny negative denominators limit interpretation. Precision is scored as zero if no positives were predicted.

**Negation**

| Definition | Qwen | N | TP | FP | FN | TN | F1 | Precision | Recall | Specificity | FPR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| JSON cue | Clean | 27 | 2 | 0 | 19 | 6 | 0.1739 | 1.0000 | 0.0952 | 1.0000 | 0.0000 |
| JSON cue | Noisy | 27 | 5 | 0 | 16 | 6 | 0.3846 | 1.0000 | 0.2381 | 1.0000 | 0.0000 |
| JSON cue | Random removal | 27 | 5 | 0 | 16 | 6 | 0.3846 | 1.0000 | 0.2381 | 1.0000 | 0.0000 |
| JSON cue | Oracle verified | 27 | 2 | 0 | 19 | 6 | 0.1739 | 1.0000 | 0.0952 | 1.0000 | 0.0000 |
| JSON cue | Prior-matched noisy | 27 | 0 | 0 | 21 | 6 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| JSON cue | Cleanlab | 27 | 4 | 0 | 17 | 6 | 0.3200 | 1.0000 | 0.1905 | 1.0000 | 0.0000 |
| JSON cue | FN-heavy noisy | 27 | 0 | 0 | 21 | 6 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| JSON cue | FN-heavy Cleanlab | 27 | 0 | 0 | 21 | 6 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| BRAT attribute | Clean | 16 | 2 | 0 | 10 | 4 | 0.2857 | 1.0000 | 0.1667 | 1.0000 | 0.0000 |
| BRAT attribute | Noisy | 16 | 4 | 0 | 8 | 4 | 0.5000 | 1.0000 | 0.3333 | 1.0000 | 0.0000 |
| BRAT attribute | Random removal | 16 | 4 | 0 | 8 | 4 | 0.5000 | 1.0000 | 0.3333 | 1.0000 | 0.0000 |
| BRAT attribute | Oracle verified | 16 | 2 | 0 | 10 | 4 | 0.2857 | 1.0000 | 0.1667 | 1.0000 | 0.0000 |
| BRAT attribute | Prior-matched noisy | 16 | 0 | 0 | 12 | 4 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| BRAT attribute | Cleanlab | 16 | 3 | 0 | 9 | 4 | 0.4000 | 1.0000 | 0.2500 | 1.0000 | 0.0000 |
| BRAT attribute | FN-heavy noisy | 16 | 0 | 0 | 12 | 4 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| BRAT attribute | FN-heavy Cleanlab | 16 | 1 | 0 | 11 | 4 | 0.1538 | 1.0000 | 0.0833 | 1.0000 | 0.0000 |

**Sources**  [data/upgrade_v2/external_phee_github/subgroups.csv](../upgrade_v2/external_phee_github/subgroups.csv) · [data/upgrade_v2/external_phee_github/annotation_layers.json](../upgrade_v2/external_phee_github/annotation_layers.json) · [data/upgrade_v2/recalibration_audit/phee_evidence.json](../upgrade_v2/recalibration_audit/phee_evidence.json)

**Speculation**

| Definition | Qwen | N | TP | FP | FN | TN | F1 | Precision | Recall | Specificity | FPR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| JSON cue | Clean | 128 | 48 | 1 | 69 | 10 | 0.5783 | 0.9796 | 0.4103 | 0.9091 | 0.0909 |
| JSON cue | Noisy | 128 | 77 | 3 | 40 | 8 | 0.7817 | 0.9625 | 0.6581 | 0.7273 | 0.2727 |
| JSON cue | Random removal | 128 | 85 | 3 | 32 | 8 | 0.8293 | 0.9659 | 0.7265 | 0.7273 | 0.2727 |
| JSON cue | Oracle verified | 128 | 50 | 1 | 67 | 10 | 0.5952 | 0.9804 | 0.4274 | 0.9091 | 0.0909 |
| JSON cue | Prior-matched noisy | 128 | 4 | 0 | 113 | 11 | 0.0661 | 1.0000 | 0.0342 | 1.0000 | 0.0000 |
| JSON cue | Cleanlab | 128 | 60 | 2 | 57 | 9 | 0.6704 | 0.9677 | 0.5128 | 0.8182 | 0.1818 |
| JSON cue | FN-heavy noisy | 128 | 3 | 0 | 114 | 11 | 0.0500 | 1.0000 | 0.0256 | 1.0000 | 0.0000 |
| JSON cue | FN-heavy Cleanlab | 128 | 15 | 0 | 102 | 11 | 0.2273 | 1.0000 | 0.1282 | 1.0000 | 0.0000 |
| BRAT attribute | Clean | 59 | 28 | 0 | 29 | 2 | 0.6588 | 1.0000 | 0.4912 | 1.0000 | 0.0000 |
| BRAT attribute | Noisy | 59 | 41 | 0 | 16 | 2 | 0.8367 | 1.0000 | 0.7193 | 1.0000 | 0.0000 |
| BRAT attribute | Random removal | 59 | 44 | 0 | 13 | 2 | 0.8713 | 1.0000 | 0.7719 | 1.0000 | 0.0000 |
| BRAT attribute | Oracle verified | 59 | 29 | 0 | 28 | 2 | 0.6744 | 1.0000 | 0.5088 | 1.0000 | 0.0000 |
| BRAT attribute | Prior-matched noisy | 59 | 2 | 0 | 55 | 2 | 0.0678 | 1.0000 | 0.0351 | 1.0000 | 0.0000 |
| BRAT attribute | Cleanlab | 59 | 33 | 0 | 24 | 2 | 0.7333 | 1.0000 | 0.5789 | 1.0000 | 0.0000 |
| BRAT attribute | FN-heavy noisy | 59 | 1 | 0 | 56 | 2 | 0.0345 | 1.0000 | 0.0175 | 1.0000 | 0.0000 |
| BRAT attribute | FN-heavy Cleanlab | 59 | 8 | 0 | 49 | 2 | 0.2462 | 1.0000 | 0.1404 | 1.0000 | 0.0000 |

**Sources**  [data/upgrade_v2/external_phee_github/subgroups.csv](../upgrade_v2/external_phee_github/subgroups.csv) · [data/upgrade_v2/external_phee_github/annotation_layers.json](../upgrade_v2/external_phee_github/annotation_layers.json) · [data/upgrade_v2/recalibration_audit/phee_evidence.json](../upgrade_v2/recalibration_audit/phee_evidence.json)

## 6. Post-hoc probability and threshold analyses

The Bayes adjustment uses the true target prevalence, an oracle benchmark. Expectation maximization (EM) uses unlabeled target probabilities and the submitted training prior. Both use a 0.5 cutoff. F1 cross-fitting (CF) uses labeled folds to choose thresholds. Its Brier score and ECE remain unchanged because thresholds alter decisions only. These are exploratory results.

### 6a. EM target-prior estimates

True target prevalence was 641/3,135 for ADE and 444/634 for PHEE. Signed errors are estimated minus true prevalence. EM clipped inputs to [0.000001, 0.999999]. A dagger marks a last iterate that failed to reach absolute change below 10⁻⁷ at 200 iterations.

| Qwen | Training prior | ADE estimate | Error | Steps | PHEE estimate | Error | Steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | 0.204380 | 0.18916001 | -0.015306 | 28 | 0.72531622 | +0.025001 | 32 |
| Noisy | 0.324756 | 0.99999986 | +0.795534 | 39 | 0.99999994 | +0.299684 | 26 |
| Random removal | 0.329791 | 0.99999985 | +0.795534 | 35 | 0.99999993 | +0.299684 | 24 |
| Oracle verified | 0.205715 | 0.21022709 | +0.005761 | 25 | 0.75244018 | +0.052125 | 35 |
| Prior-matched noisy | 0.205715 | 0.99999841 | +0.795533 | 200 † | 0.99999972 | +0.299684 | 63 |
| Cleanlab | 0.212209 | 0.23277329 | +0.028308 | 20 | 0.70328926 | +0.002974 | 25 |
| FN-heavy noisy | 0.159000 | 0.00001101 | -0.204455 | 200 † | 0.90909907 | +0.208784 | 200 † |
| FN-heavy Cleanlab | 0.141728 | 0.03278833 | -0.171677 | 62 | 0.37002384 | -0.330292 | 25 |

**Sources**  [data/upgrade_v2/recalibration_audit/inputs.json](../upgrade_v2/recalibration_audit/inputs.json) · [data/upgrade_v2/recalibration_audit/em_estimates.csv](../upgrade_v2/recalibration_audit/em_estimates.csv) · [data/upgrade_v2/recalibration_audit/results.json](../upgrade_v2/recalibration_audit/results.json)

### 6b. ADE decision rules

The raw ≥0.5 decision differed from greedy at 71 tied scores across all adapters. The first four columns after the rule describe classification. A dagger marks nonconverged EM.

| Qwen | Rule | F1 | Precision | Recall | Specificity | FP | FN | Brier | ECE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | Greedy | 0.6936 | 0.7532 | 0.6427 | 0.9459 | 135 | 229 | 0.0861 | 0.0392 |
| Clean | Raw ≥0.5 | 0.6935 | 0.7486 | 0.6459 | 0.9443 | 139 | 227 | 0.0861 | 0.0392 |
| Clean | Bayes | 0.6935 | 0.7486 | 0.6459 | 0.9443 | 139 | 227 | 0.0861 | 0.0392 |
| Clean | EM | 0.6825 | 0.7796 | 0.6069 | 0.9559 | 110 | 252 | 0.0868 | 0.0391 |
| Clean | CF F1 | 0.7165 | 0.6538 | 0.7925 | 0.8921 | 269 | 133 | 0.0861 | 0.0392 |
| Noisy | Greedy | 0.6644 | 0.5960 | 0.7504 | 0.8693 | 326 | 160 | 0.1780 | 0.2605 |
| Noisy | Raw ≥0.5 | 0.6630 | 0.5872 | 0.7613 | 0.8625 | 343 | 153 | 0.1780 | 0.2605 |
| Noisy | Bayes | 0.3525 | 0.7617 | 0.2293 | 0.9816 | 46 | 494 | 0.1336 | 0.1719 |
| Noisy | EM | 0.3395 | 0.2045 | 1.0000 | 0.0000 | 2494 | 0 | 0.7955 | 0.7955 |
| Noisy | CF F1 | 0.6628 | 0.6252 | 0.7051 | 0.8913 | 271 | 189 | 0.1780 | 0.2605 |
| Random removal | Greedy | 0.6556 | 0.5538 | 0.8034 | 0.8336 | 415 | 126 | 0.1859 | 0.2734 |
| Random removal | Raw ≥0.5 | 0.6558 | 0.5482 | 0.8159 | 0.8272 | 431 | 118 | 0.1859 | 0.2734 |
| Random removal | Bayes | 0.4023 | 0.7642 | 0.2730 | 0.9783 | 54 | 466 | 0.1349 | 0.1801 |
| Random removal | EM | 0.3395 | 0.2045 | 1.0000 | 0.0000 | 2494 | 0 | 0.7955 | 0.7955 |
| Random removal | CF F1 | 0.6517 | 0.6070 | 0.7036 | 0.8829 | 292 | 190 | 0.1859 | 0.2734 |
| Oracle verified | Greedy | 0.6929 | 0.7473 | 0.6459 | 0.9439 | 140 | 227 | 0.0870 | 0.0425 |
| Oracle verified | Raw ≥0.5 | 0.6944 | 0.7446 | 0.6505 | 0.9427 | 143 | 224 | 0.0870 | 0.0425 |
| Oracle verified | Bayes | 0.6929 | 0.7473 | 0.6459 | 0.9439 | 140 | 227 | 0.0870 | 0.0423 |
| Oracle verified | EM | 0.6964 | 0.7412 | 0.6568 | 0.9411 | 147 | 220 | 0.0869 | 0.0433 |
| Oracle verified | CF F1 | 0.7134 | 0.6583 | 0.7785 | 0.8962 | 259 | 142 | 0.0870 | 0.0425 |
| Prior-matched noisy | Greedy | 0.0216 | 0.8750 | 0.0109 | 0.9996 | 1 | 634 | 0.1404 | 0.1071 |
| Prior-matched noisy | Raw ≥0.5 | 0.0246 | 0.8889 | 0.0125 | 0.9996 | 1 | 633 | 0.1404 | 0.1071 |
| Prior-matched noisy | Bayes | 0.0216 | 0.8750 | 0.0109 | 0.9996 | 1 | 634 | 0.1404 | 0.1017 |
| Prior-matched noisy | EM † | 0.3395 | 0.2045 | 1.0000 | 0.0000 | 2494 | 0 | 0.7955 | 0.7955 |
| Prior-matched noisy | CF F1 | 0.6305 | 0.5753 | 0.6973 | 0.8677 | 330 | 194 | 0.1404 | 0.1071 |
| Cleanlab | Greedy | 0.7208 | 0.6962 | 0.7473 | 0.9162 | 209 | 162 | 0.0840 | 0.0344 |
| Cleanlab | Raw ≥0.5 | 0.7195 | 0.6911 | 0.7504 | 0.9138 | 215 | 160 | 0.0840 | 0.0344 |
| Cleanlab | Bayes | 0.7187 | 0.7046 | 0.7332 | 0.9210 | 197 | 171 | 0.0837 | 0.0313 |
| Cleanlab | EM | 0.7259 | 0.6813 | 0.7769 | 0.9066 | 233 | 143 | 0.0852 | 0.0405 |
| Cleanlab | CF F1 | 0.7108 | 0.6540 | 0.7785 | 0.8941 | 264 | 142 | 0.0840 | 0.0344 |
| FN-heavy noisy | Greedy | 0.0216 | 0.8750 | 0.0109 | 0.9996 | 1 | 634 | 0.1297 | 0.1078 |
| FN-heavy noisy | Raw ≥0.5 | 0.0246 | 0.8889 | 0.0125 | 0.9996 | 1 | 633 | 0.1297 | 0.1078 |
| FN-heavy noisy | Bayes | 0.1023 | 0.8140 | 0.0546 | 0.9968 | 8 | 606 | 0.1213 | 0.1205 |
| FN-heavy noisy | EM † | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0 | 641 | 0.2045 | 0.2045 |
| FN-heavy noisy | CF F1 | 0.6647 | 0.6250 | 0.7098 | 0.8905 | 273 | 186 | 0.1297 | 0.1078 |
| FN-heavy Cleanlab | Greedy | 0.4136 | 0.8381 | 0.2746 | 0.9864 | 34 | 465 | 0.1124 | 0.1062 |
| FN-heavy Cleanlab | Raw ≥0.5 | 0.4155 | 0.8389 | 0.2761 | 0.9864 | 34 | 464 | 0.1124 | 0.1062 |
| FN-heavy Cleanlab | Bayes | 0.5483 | 0.8018 | 0.4165 | 0.9735 | 66 | 374 | 0.1011 | 0.0794 |
| FN-heavy Cleanlab | EM | 0.0031 | 1.0000 | 0.0016 | 1.0000 | 0 | 640 | 0.1628 | 0.1717 |
| FN-heavy Cleanlab | CF F1 | 0.6851 | 0.6430 | 0.7332 | 0.8953 | 261 | 171 | 0.1124 | 0.1062 |

**Sources**  [data/upgrade_v2/recalibration_audit/results.json](../upgrade_v2/recalibration_audit/results.json) · [data/upgrade_v2/recalibration_audit/all_methods.csv](../upgrade_v2/recalibration_audit/all_methods.csv) · [data/upgrade_v2/recalibration_audit/independent_audit.json](../upgrade_v2/recalibration_audit/independent_audit.json)

### 6c. PHEE decision rules

The raw ≥0.5 decision differed from greedy at 12 tied scores across all adapters. The first four columns after the rule describe classification. A dagger marks nonconverged EM.

| Qwen | Rule | F1 | Precision | Recall | Specificity | FP | FN | Brier | ECE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | Greedy | 0.6824 | 0.9831 | 0.5225 | 0.9789 | 4 | 212 | 0.2342 | 0.3411 |
| Clean | Raw ≥0.5 | 0.6862 | 0.9832 | 0.5270 | 0.9789 | 4 | 210 | 0.2342 | 0.3411 |
| Clean | Bayes | 0.8980 | 0.8583 | 0.9414 | 0.6368 | 69 | 26 | 0.1057 | 0.0679 |
| Clean | EM | 0.8931 | 0.8423 | 0.9505 | 0.5842 | 79 | 22 | 0.1077 | 0.0687 |
| Clean | CF F1 | 0.9022 | 0.8904 | 0.9144 | 0.7368 | 50 | 38 | 0.2342 | 0.3411 |
| Noisy | Greedy | 0.8171 | 0.9633 | 0.7095 | 0.9368 | 12 | 129 | 0.1876 | 0.2605 |
| Noisy | Raw ≥0.5 | 0.8202 | 0.9635 | 0.7140 | 0.9368 | 12 | 127 | 0.1876 | 0.2605 |
| Noisy | Bayes | 0.8237 | 0.7003 | 1.0000 | 0.0000 | 190 | 0 | 0.1868 | 0.2157 |
| Noisy | EM | 0.8237 | 0.7003 | 1.0000 | 0.0000 | 190 | 0 | 0.2997 | 0.2997 |
| Noisy | CF F1 | 0.8970 | 0.8824 | 0.9122 | 0.7158 | 54 | 39 | 0.1876 | 0.2605 |
| Random removal | Greedy | 0.8536 | 0.9606 | 0.7680 | 0.9263 | 14 | 103 | 0.1803 | 0.2618 |
| Random removal | Raw ≥0.5 | 0.8539 | 0.9580 | 0.7703 | 0.9211 | 15 | 102 | 0.1803 | 0.2618 |
| Random removal | Bayes | 0.8237 | 0.7003 | 1.0000 | 0.0000 | 190 | 0 | 0.1885 | 0.2156 |
| Random removal | EM | 0.8237 | 0.7003 | 1.0000 | 0.0000 | 190 | 0 | 0.2997 | 0.2997 |
| Random removal | CF F1 | 0.8953 | 0.8855 | 0.9054 | 0.7263 | 52 | 42 | 0.1803 | 0.2618 |
| Oracle verified | Greedy | 0.6901 | 0.9833 | 0.5315 | 0.9789 | 4 | 208 | 0.2287 | 0.3334 |
| Oracle verified | Raw ≥0.5 | 0.6939 | 0.9835 | 0.5360 | 0.9789 | 4 | 206 | 0.2287 | 0.3334 |
| Oracle verified | Bayes | 0.8979 | 0.8508 | 0.9505 | 0.6105 | 74 | 22 | 0.1067 | 0.0783 |
| Oracle verified | EM | 0.8887 | 0.8259 | 0.9617 | 0.5263 | 90 | 17 | 0.1128 | 0.0816 |
| Oracle verified | CF F1 | 0.9050 | 0.8980 | 0.9122 | 0.7579 | 46 | 39 | 0.2287 | 0.3334 |
| Prior-matched noisy | Greedy | 0.0310 | 1.0000 | 0.0158 | 1.0000 | 0 | 437 | 0.3654 | 0.4317 |
| Prior-matched noisy | Raw ≥0.5 | 0.0310 | 1.0000 | 0.0158 | 1.0000 | 0 | 437 | 0.3654 | 0.4317 |
| Prior-matched noisy | Bayes | 0.8237 | 0.7003 | 1.0000 | 0.0000 | 190 | 0 | 0.1831 | 0.1370 |
| Prior-matched noisy | EM | 0.8237 | 0.7003 | 1.0000 | 0.0000 | 190 | 0 | 0.2997 | 0.2997 |
| Prior-matched noisy | CF F1 | 0.8517 | 0.8040 | 0.9054 | 0.4842 | 98 | 42 | 0.3654 | 0.4317 |
| Cleanlab | Greedy | 0.7745 | 0.9760 | 0.6419 | 0.9632 | 7 | 159 | 0.2004 | 0.2957 |
| Cleanlab | Raw ≥0.5 | 0.7778 | 0.9762 | 0.6464 | 0.9632 | 7 | 157 | 0.2004 | 0.2957 |
| Cleanlab | Bayes | 0.9061 | 0.8792 | 0.9347 | 0.7000 | 57 | 29 | 0.1010 | 0.0445 |
| Cleanlab | EM | 0.9061 | 0.8792 | 0.9347 | 0.7000 | 57 | 29 | 0.1011 | 0.0423 |
| Cleanlab | CF F1 | 0.8970 | 0.8824 | 0.9122 | 0.7158 | 54 | 39 | 0.2004 | 0.2957 |
| FN-heavy noisy | Greedy | 0.0267 | 1.0000 | 0.0135 | 1.0000 | 0 | 438 | 0.4068 | 0.4935 |
| FN-heavy noisy | Raw ≥0.5 | 0.0267 | 1.0000 | 0.0135 | 1.0000 | 0 | 438 | 0.4068 | 0.4935 |
| FN-heavy noisy | Bayes | 0.8478 | 0.7407 | 0.9910 | 0.1895 | 154 | 4 | 0.1469 | 0.1742 |
| FN-heavy noisy | EM † | 0.8237 | 0.7003 | 1.0000 | 0.0000 | 190 | 0 | 0.2226 | 0.2088 |
| FN-heavy noisy | CF F1 | 0.8906 | 0.8827 | 0.8986 | 0.7211 | 53 | 45 | 0.4068 | 0.4935 |
| FN-heavy Cleanlab | Greedy | 0.3700 | 0.9902 | 0.2275 | 0.9947 | 1 | 343 | 0.3869 | 0.4886 |
| FN-heavy Cleanlab | Raw ≥0.5 | 0.3759 | 0.9904 | 0.2320 | 0.9947 | 1 | 341 | 0.3869 | 0.4886 |
| FN-heavy Cleanlab | Bayes | 0.8596 | 0.9689 | 0.7725 | 0.9421 | 11 | 101 | 0.1332 | 0.1618 |
| FN-heavy Cleanlab | EM | 0.7089 | 0.9840 | 0.5541 | 0.9789 | 4 | 198 | 0.2375 | 0.3303 |
| FN-heavy Cleanlab | CF F1 | 0.8980 | 0.8843 | 0.9122 | 0.7211 | 53 | 39 | 0.3869 | 0.4886 |

EM led to all-positive decisions for noisy, random removal, prior-matched noisy and FN-heavy noisy. All four therefore attained F1 of 0.8237 with zero specificity. For Cleanlab, EM reduced misses from 159 to 29 while raising false positives from 7 to 57.

**Sources**  [data/upgrade_v2/recalibration_audit/results.json](../upgrade_v2/recalibration_audit/results.json) · [data/upgrade_v2/recalibration_audit/all_methods.csv](../upgrade_v2/recalibration_audit/all_methods.csv) · [data/upgrade_v2/recalibration_audit/independent_audit.json](../upgrade_v2/recalibration_audit/independent_audit.json)

### 6d. PHEE cross-fitted recall targets

Each cell gives **precision / achieved recall / trap FPR**. A dagger marks a missed recall target.

| Qwen | 80% target | 85% target | 90% target | FP at 90% | FN at 90% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 0.9485 / 0.7883 / 0.1000 † | 0.9305 / 0.8446 / 0.1474 † | 0.9029 / 0.9009 / 0.2263 | 43 | 44 |
| Noisy | 0.9547 / 0.8063 / 0.0895 | 0.9333 / 0.8514 / 0.1421 | 0.8891 / 0.9032 / 0.2632 | 50 | 43 |
| Random removal | 0.9598 / 0.8063 / 0.0789 | 0.9358 / 0.8536 / 0.1368 | 0.8891 / 0.9032 / 0.2632 | 50 | 43 |
| Oracle verified | 0.9514 / 0.7928 / 0.0947 † | 0.9358 / 0.8536 / 0.1368 | 0.9027 / 0.8986 / 0.2263 † | 43 | 45 |
| Prior-matched noisy | 0.8861 / 0.8063 / 0.2421 | 0.8584 / 0.8604 / 0.3316 | 0.8230 / 0.9009 / 0.4526 | 86 | 44 |
| Cleanlab | 0.9485 / 0.7883 / 0.1000 † | 0.9361 / 0.8581 / 0.1368 | 0.9027 / 0.8986 / 0.2263 † | 43 | 45 |
| FN-heavy noisy | 0.9443 / 0.8018 / 0.1105 | 0.9195 / 0.8491 / 0.1737 † | 0.8949 / 0.9009 / 0.2474 | 47 | 44 |
| FN-heavy Cleanlab | 0.9568 / 0.7973 / 0.0842 † | 0.9471 / 0.8468 / 0.1105 † | 0.9132 / 0.9009 / 0.2000 | 38 | 44 |

**Sources**  [data/upgrade_v2/recalibration_audit/results.json](../upgrade_v2/recalibration_audit/results.json) · [data/upgrade_v2/recalibration_audit/matched_sensitivity.csv](../upgrade_v2/recalibration_audit/matched_sensitivity.csv)

### 6e. ADE threshold transfer to PHEE

Cells show **F1 / observed recall / trap FPR**. The median ADE training-fold cutoff was applied unchanged to raw or known-prior-adjusted PHEE scores. The raw transfer used no PHEE labels. The source CSV also reports a sensitivity analysis with adjusted ADE cutoffs.

| Qwen | F1 rule, raw | F1 rule, Bayes | 90% rule, raw | 90% rule, Bayes |
| --- | ---: | ---: | ---: | ---: |
| Clean | 0.8359 / 0.7342 / 0.0526 | 0.8805 / 0.9707 / 0.5474 | 0.8833 / 0.8356 / 0.1316 | 0.8605 / 0.9865 / 0.7158 |
| Noisy | 0.7984 / 0.6779 / 0.0474 | 0.8237 / 1.0000 / 1.0000 | 0.8910 / 0.8559 / 0.1526 | 0.8237 / 1.0000 / 1.0000 |
| Random removal | 0.7806 / 0.6532 / 0.0474 | 0.8237 / 1.0000 / 1.0000 | 0.8946 / 0.8604 / 0.1474 | 0.8237 / 1.0000 / 1.0000 |
| Oracle verified | 0.8249 / 0.7162 / 0.0474 | 0.8751 / 0.9707 / 0.5789 | 0.8926 / 0.8514 / 0.1316 | 0.8574 / 0.9887 / 0.7421 |
| Prior-matched noisy | 0.7888 / 0.6689 / 0.0632 | 0.8237 / 1.0000 / 1.0000 | 0.8594 / 0.8671 / 0.3526 | 0.8237 / 1.0000 / 1.0000 |
| Cleanlab | 0.8032 / 0.6847 / 0.0474 | 0.8975 / 0.9369 / 0.3526 | 0.8838 / 0.8311 / 0.1158 | 0.8736 / 0.9730 / 0.5947 |
| FN-heavy noisy | 0.8212 / 0.7140 / 0.0579 | 0.8237 / 1.0000 / 1.0000 | 0.8920 / 0.8739 / 0.2000 | 0.8237 / 1.0000 / 1.0000 |
| FN-heavy Cleanlab | 0.8141 / 0.7005 / 0.0474 | 0.8969 / 0.9505 / 0.3947 | 0.9038 / 0.8784 / 0.1526 | 0.8560 / 0.9910 / 0.7579 |

None of the raw 90% ADE cutoffs reached 90% recall on PHEE. All eight reached the target after adjustment, but four misclassified every therapeutic negative.

**Sources**  [data/upgrade_v2/recalibration_audit/transfer.csv](../upgrade_v2/recalibration_audit/transfer.csv) · [data/upgrade_v2/recalibration_audit/transfer_thresholds.json](../upgrade_v2/recalibration_audit/transfer_thresholds.json) · [data/upgrade_v2/recalibration_audit/results.json](../upgrade_v2/recalibration_audit/results.json)

## Reporting limits

Each training condition has one fitted model. Confidence intervals describe sentence sampling conditional on those fits. Reuse of the same evaluation sets, related source material, synthetic label corruption and potentially changing class-conditional score distributions limit inference. A positive sentence is a text classification result. The counts do not establish patient outcomes, drug causality or clinical alert rates.
