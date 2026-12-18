# Recalibration and final synthesis

**Prior correction helped selectively.** On PHEE, Cleanlab went from 0.7745 greedy F1 to 0.9061 with either known priors or label-free EM. The same known-prior adjustment classified every sentence as positive for three other adapters. On ADE, the strongest recovery from collapsed recall came from choosing thresholds with labeled folds. [Full results](all_methods.csv)

This post-hoc analysis used fixed Qwen3.5-2B predictions from [ADE Phase A](../logits_four/), [ADE Phase B](../kaggle_phase_b/) and [blinded PHEE outputs](../external_phee_github/kaggle/raw/). All new files are under `data/upgrade_v2/recalibration_audit/`. [Source files and SHA-256](inputs.json)

## 1. Existing PHEE ranking evidence

First minus second, with 95% paired sentence-bootstrap intervals from 10,000 resamples, seed 42. AUPRC is average precision. Only two comparisons exclude zero for both measures. No multiplicity adjustment. [Exact intervals and subgroup tables](phee_evidence.md) · [Paired CSV](../external_phee_github/paired.csv) · [Original estimates](../external_phee_github/comparisons.json)

| Contrast | ΔAUROC [95% CI] | ΔAUPRC [95% CI] | Both exclude zero |
| --- | --- | --- | --- |
| cleanlab_verified − noisy | +0.00672 [-0.00212, +0.01590] | +0.00280 [-0.00147, +0.00723] | No |
| cleanlab_verified − random_control | +0.00371 [-0.00464, +0.01245] | +0.00151 [-0.00261, +0.00566] | No |
| cleanlab_verified − prior_matched_noisy | +0.04523 [+0.02969, +0.06210] | +0.01945 [+0.01221, +0.02741] | Yes |
| cleanlab_verified − verified | -0.00024 [-0.00188, +0.00139] | +0.00021 [-0.00082, +0.00140] | No |
| cleanlab_verified − clean | +0.00093 [-0.00068, +0.00258] | +0.00095 [-0.00019, +0.00242] | No |
| asymmetric_fn_cleanlab − asymmetric_fn_noisy | +0.01082 [+0.00545, +0.01669] | +0.00482 [+0.00222, +0.00762] | Yes |

For negation, the highest greedy recall was 5/21 with JSON cues and 4/12 with explicit BRAT attributes. For speculation, Cleanlab detected 60/117 and 33/57 versus noisy 77/117 and 41/57. Only two BRAT speculation negatives were available. Removing 18 shared source-ID-prefix rows left 430 positives and 186 negatives. The F1 ordering held, led by random control 0.8538, noisy 0.8177 and Cleanlab 0.7707. [Subgroups](../external_phee_github/subgroups.csv) · [616-row sensitivity](../external_phee_github/sensitivity.json)

## 2. PHEE matched sensitivity

Each cell gives **precision / achieved recall / therapeutic false-positive rate**. A dagger marks a missed target. Each training fold used the highest inclusive cutoff reaching its target. All 24 full-sample retrospective settings reached target, but 9 of 24 held-out settings fell short. The denominator for false positives is 190. [Both analyses, cutoffs and counts](operating_points.md) · [Full-precision CSV](matched_sensitivity.csv)

| Model | 80% target | 85% target | 90% target |
| --- | --- | --- | --- |
| clean | 0.9485 / 0.7883 / 0.1000 † | 0.9305 / 0.8446 / 0.1474 † | 0.9029 / 0.9009 / 0.2263 |
| noisy | 0.9547 / 0.8063 / 0.0895 | 0.9333 / 0.8514 / 0.1421 | 0.8891 / 0.9032 / 0.2632 |
| random_control | 0.9598 / 0.8063 / 0.0789 | 0.9358 / 0.8536 / 0.1368 | 0.8891 / 0.9032 / 0.2632 |
| verified | 0.9514 / 0.7928 / 0.0947 † | 0.9358 / 0.8536 / 0.1368 | 0.9027 / 0.8986 / 0.2263 † |
| prior_matched_noisy | 0.8861 / 0.8063 / 0.2421 | 0.8584 / 0.8604 / 0.3316 | 0.8230 / 0.9009 / 0.4526 |
| cleanlab_verified | 0.9485 / 0.7883 / 0.1000 † | 0.9361 / 0.8581 / 0.1368 | 0.9027 / 0.8986 / 0.2263 † |
| asymmetric_fn_noisy | 0.9443 / 0.8018 / 0.1105 | 0.9195 / 0.8491 / 0.1737 † | 0.8949 / 0.9009 / 0.2474 |
| asymmetric_fn_cleanlab | 0.9568 / 0.7973 / 0.0842 † | 0.9471 / 0.8468 / 0.1105 † | 0.9132 / 0.9009 / 0.2000 |

At the 90% target, asymmetric FN Cleanlab reached 0.9009 recall with 0.9132 precision and 38/190 false positives. Ordinary Cleanlab reached 0.8986 recall with 43/190 false positives. [Decision counts](matched_sensitivity.csv)

## 3. Priors and decision rules

Training fractions count the labels actually submitted, before any hidden provider split. True target prevalence was 641/3,135 (0.204466) on ADE and 444/634 (0.700315) on PHEE. EM used only the submitted prior and unlabeled target scores, initialized at the training prior, clipped input probabilities to [0.000001, 0.999999] and stopped at absolute change below 1e−7 or 200 iterations. A dagger marks a nonconverged final iterate. [Counts](inputs.json) · [Estimates, errors and iterations](em_estimates.csv) · [Trajectories](results.json)

| Model | Positive / submitted | Training prior | ADE EM | PHEE EM |
| --- | --- | --- | --- | --- |
| clean | 3630/17761 | 0.204380 | 0.18916001 | 0.72531622 |
| noisy | 5768/17761 | 0.324756 | 0.99999986 | 0.99999994 |
| random_control | 4686/14209 | 0.329791 | 0.99999985 | 0.99999993 |
| verified | 2923/14209 | 0.205715 | 0.21022709 | 0.75244018 |
| prior_matched_noisy | 2923/14209 | 0.205715 | 0.99999841 † | 0.99999972 |
| cleanlab_verified | 2934/13826 | 0.212209 | 0.23277329 | 0.70328926 |
| asymmetric_fn_noisy | 2824/17761 | 0.159000 | 0.00001101 † | 0.90909907 † |
| asymmetric_fn_cleanlab | 2278/16073 | 0.141728 | 0.03278833 | 0.37002384 |

Each cell shows **F1 / recall / Brier / ECE**. Lower Brier and ECE are better. Bayes uses the true target prevalence as an oracle benchmark. Knowing the prior gives an information advantage without guaranteeing an upper bound on F1. EM is target-label-free. Both apply a 0.5 cutoff. Cross-fitting (CF) maximizes F1 on four labeled folds and scores the fifth, pooling held-out decisions. Five shuffled stratified folds with seed 42 were shared across models. Ties favor the highest threshold.

Greedy and CF use identical raw probabilities for calibration, so their Brier and ten-bin ECE agree. The saved greedy answer differed from the raw 0.5 rule at 71 ADE and 12 PHEE ties. [All methods, including the raw 0.5 control](all_methods.csv) · [Fold predictions](predictions.csv) · [Analysis rules](settings.json)

### ADE

| Model | Greedy | Bayes, known prior | EM | CF threshold |
| --- | --- | --- | --- | --- |
| clean | 0.6936 / 0.6427 / 0.0861 / 0.0392 | 0.6935 / 0.6459 / 0.0861 / 0.0392 | 0.6825 / 0.6069 / 0.0868 / 0.0391 | 0.7165 / 0.7925 / 0.0861 / 0.0392 |
| noisy | 0.6644 / 0.7504 / 0.1780 / 0.2605 | 0.3525 / 0.2293 / 0.1336 / 0.1719 | 0.3395 / 1.0000 / 0.7955 / 0.7955 | 0.6628 / 0.7051 / 0.1780 / 0.2605 |
| random_control | 0.6556 / 0.8034 / 0.1859 / 0.2734 | 0.4023 / 0.2730 / 0.1349 / 0.1801 | 0.3395 / 1.0000 / 0.7955 / 0.7955 | 0.6517 / 0.7036 / 0.1859 / 0.2734 |
| verified | 0.6929 / 0.6459 / 0.0870 / 0.0425 | 0.6929 / 0.6459 / 0.0870 / 0.0423 | 0.6964 / 0.6568 / 0.0869 / 0.0433 | 0.7134 / 0.7785 / 0.0870 / 0.0425 |
| prior_matched_noisy | 0.0216 / 0.0109 / 0.1404 / 0.1071 | 0.0216 / 0.0109 / 0.1404 / 0.1017 | 0.3395 / 1.0000 / 0.7955 / 0.7955 | 0.6305 / 0.6973 / 0.1404 / 0.1071 |
| cleanlab_verified | 0.7208 / 0.7473 / 0.0840 / 0.0344 | 0.7187 / 0.7332 / 0.0837 / 0.0313 | 0.7259 / 0.7769 / 0.0852 / 0.0405 | 0.7108 / 0.7785 / 0.0840 / 0.0344 |
| asymmetric_fn_noisy | 0.0216 / 0.0109 / 0.1297 / 0.1078 | 0.1023 / 0.0546 / 0.1213 / 0.1205 | 0.0000 / 0.0000 / 0.2045 / 0.2045 | 0.6647 / 0.7098 / 0.1297 / 0.1078 |
| asymmetric_fn_cleanlab | 0.4136 / 0.2746 / 0.1124 / 0.1062 | 0.5483 / 0.4165 / 0.1011 / 0.0794 | 0.0031 / 0.0016 / 0.1628 / 0.1717 | 0.6851 / 0.7332 / 0.1124 / 0.1062 |

### PHEE

| Model | Greedy | Bayes, known prior | EM | CF threshold |
| --- | --- | --- | --- | --- |
| clean | 0.6824 / 0.5225 / 0.2342 / 0.3411 | 0.8980 / 0.9414 / 0.1057 / 0.0679 | 0.8931 / 0.9505 / 0.1077 / 0.0687 | 0.9022 / 0.9144 / 0.2342 / 0.3411 |
| noisy | 0.8171 / 0.7095 / 0.1876 / 0.2605 | 0.8237 / 1.0000 / 0.1868 / 0.2157 | 0.8237 / 1.0000 / 0.2997 / 0.2997 | 0.8970 / 0.9122 / 0.1876 / 0.2605 |
| random_control | 0.8536 / 0.7680 / 0.1803 / 0.2618 | 0.8237 / 1.0000 / 0.1885 / 0.2156 | 0.8237 / 1.0000 / 0.2997 / 0.2997 | 0.8953 / 0.9054 / 0.1803 / 0.2618 |
| verified | 0.6901 / 0.5315 / 0.2287 / 0.3334 | 0.8979 / 0.9505 / 0.1067 / 0.0783 | 0.8887 / 0.9617 / 0.1128 / 0.0816 | 0.9050 / 0.9122 / 0.2287 / 0.3334 |
| prior_matched_noisy | 0.0310 / 0.0158 / 0.3654 / 0.4317 | 0.8237 / 1.0000 / 0.1831 / 0.1370 | 0.8237 / 1.0000 / 0.2997 / 0.2997 | 0.8517 / 0.9054 / 0.3654 / 0.4317 |
| cleanlab_verified | 0.7745 / 0.6419 / 0.2004 / 0.2957 | 0.9061 / 0.9347 / 0.1010 / 0.0445 | 0.9061 / 0.9347 / 0.1011 / 0.0423 | 0.8970 / 0.9122 / 0.2004 / 0.2957 |
| asymmetric_fn_noisy | 0.0267 / 0.0135 / 0.4068 / 0.4935 | 0.8478 / 0.9910 / 0.1469 / 0.1742 | 0.8237 / 1.0000 / 0.2226 / 0.2088 | 0.8906 / 0.8986 / 0.4068 / 0.4935 |
| asymmetric_fn_cleanlab | 0.3700 / 0.2275 / 0.3869 / 0.4886 | 0.8596 / 0.7725 / 0.1332 / 0.1618 | 0.7089 / 0.5541 / 0.2375 / 0.3303 | 0.8980 / 0.9122 / 0.3869 / 0.4886 |

## 4. ADE threshold transfer to PHEE

The median of five ADE training-fold cutoffs gives one threshold per objective and model. Each cell gives **F1 / recall** on PHEE. The Bayes columns apply the same numeric threshold to PHEE probabilities adjusted using the known PHEE prior. Raw transfer needs no PHEE labels. A separate sensitivity check refits on adjusted ADE probabilities before transfer. [Thresholds](transfer_thresholds.json) · [All three variants](transfer.csv) · [Detailed results](operating_points.md)

| Model | F1 cutoff, raw | F1 cutoff, Bayes | 90% cutoff, raw | 90% cutoff, Bayes |
| --- | --- | --- | --- | --- |
| clean | 0.8359 / 0.7342 | 0.8805 / 0.9707 | 0.8833 / 0.8356 | 0.8605 / 0.9865 |
| noisy | 0.7984 / 0.6779 | 0.8237 / 1.0000 | 0.8910 / 0.8559 | 0.8237 / 1.0000 |
| random_control | 0.7806 / 0.6532 | 0.8237 / 1.0000 | 0.8946 / 0.8604 | 0.8237 / 1.0000 |
| verified | 0.8249 / 0.7162 | 0.8751 / 0.9707 | 0.8926 / 0.8514 | 0.8574 / 0.9887 |
| prior_matched_noisy | 0.7888 / 0.6689 | 0.8237 / 1.0000 | 0.8594 / 0.8671 | 0.8237 / 1.0000 |
| cleanlab_verified | 0.8032 / 0.6847 | 0.8975 / 0.9369 | 0.8838 / 0.8311 | 0.8736 / 0.9730 |
| asymmetric_fn_noisy | 0.8212 / 0.7140 | 0.8237 / 1.0000 | 0.8920 / 0.8739 | 0.8237 / 1.0000 |
| asymmetric_fn_cleanlab | 0.8141 / 0.7005 | 0.8969 / 0.9505 | 0.9038 / 0.8784 | 0.8560 / 0.9910 |

None of the raw 90% ADE cutoffs achieved 90% recall on PHEE. Applying those cutoffs after Bayes adjustment reached the recall target for all eight, but four labeled every therapeutic negative as adverse. [Transferred operating points](transfer.csv)

## 5. Interpretation and verification

- **ADE.** Known priors left prior-matched noisy recall at 0.0109 and raised asymmetric noisy recall only to 0.0546. Label-tuned CF raised those recalls to 0.6973 and 0.7098, with 330 and 273 false positives. Asymmetric Cleanlab improved from 0.2746 greedy recall to 0.4165 with Bayes and 0.7332 with CF. EM missed 640 of 641 positives for that model. [Counts](all_methods.csv)
- **PHEE.** Cleanlab EM estimated 0.7033 against the true 0.7003. Its false negatives fell from 159 to 29, while false positives rose from 7 to 57. Bayes classified every row as positive for noisy, random control and prior-matched noisy. Their 0.8237 F1 equals the always-positive score with zero specificity. [Estimates](em_estimates.csv) · [Errors](all_methods.csv)
- **Ranking.** Bayes preserved AUROC and AUPRC for all 16 model–dataset pairs. The PHEE greedy F1 leader was random control. With CF, verified led at 0.9050 and noisy and Cleanlab tied at 0.8970. Asymmetric Cleanlab had the highest PHEE AUROC (0.9261), yet its CF F1 was 0.8980. Threshold choice explains much of the gap, without establishing identical model order or a universal filtering benefit. [Metrics](all_methods.csv)

These are exploratory analyses on fixed predictions. Synthetic training-label corruption and different negative definitions make pure prior shift uncertain. Cross-fitting uses local labels. It cannot substitute for a prospective evaluation. Source-prefix overlap limits independence, and the existing ranking intervals do not test adjusted F1 differences. [Overlap audit](../external_phee_github/near_overlap.json)

**Independent audit passed.** Rebuilt 30,152 predictions, 176 method rows and 250,671 numeric checks with a maximum absolute difference of 3.44e-15. The protected-file check covers the original 53 files and additional source and result files. All analysis ran locally on CPU using saved predictions. [Audit](independent_audit.json) · [Integrity](integrity.json) · [Tests](tests.txt) · [Log](PROGRESS.md)
