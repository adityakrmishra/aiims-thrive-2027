# PHEE evidence before recalibration

All input paths below are relative to the project root under `data/upgrade_v2/external_phee_github/`. The [machine-readable appendix](phee_evidence.json) contains full precision and input SHA-256 hashes.

## Paired differences in ranking

First minus second on 634 sentences. Each estimate and 95% interval is shown at the precision saved in the original results. AUPRC is average precision. The original paired sentence bootstrap used 10,000 draws with seed 42 and no multiple-comparison correction. The limits were extracted from the audited results and checked against the CSV. [paired.csv](../external_phee_github/paired.csv) · [comparisons.json](../external_phee_github/comparisons.json) · [independent_audit.json](../external_phee_github/independent_audit.json)

| First | Second | ΔAUROC | Lower 95% | Upper 95% | Excludes zero |
| --- | --- | --- | --- | --- | --- |
| cleanlab_verified | noisy | 0.006715267899478405 | -0.0021209174719407334 | 0.015900445975268632 | No |
| cleanlab_verified | random_control | 0.003710289236604991 | -0.0046407748811813695 | 0.012445280487860378 | No |
| cleanlab_verified | prior_matched_noisy | 0.0452287814129918 | 0.02968862830942714 | 0.06210115655490052 | Yes |
| cleanlab_verified | verified | -0.00023707918444770826 | -0.0018803203805929675 | 0.0013922175571244638 | No |
| cleanlab_verified | clean | 0.0009305357989566332 | -0.0006800922633273781 | 0.002584578864928149 | No |
| asymmetric_fn_cleanlab | asymmetric_fn_noisy | 0.010816737790421915 | 0.005447951644881716 | 0.01668944370844762 | Yes |

| First | Second | ΔAUPRC | Lower 95% | Upper 95% | Excludes zero |
| --- | --- | --- | --- | --- | --- |
| cleanlab_verified | noisy | 0.0027965804213605505 | -0.0014684271017396443 | 0.007228327489757354 | No |
| cleanlab_verified | random_control | 0.0015131206760865545 | -0.0026079048676258235 | 0.005662640864293039 | No |
| cleanlab_verified | prior_matched_noisy | 0.01944579815446923 | 0.012206106061629965 | 0.027413952314512664 | Yes |
| cleanlab_verified | verified | 0.00020845856153817177 | -0.0008182365375651035 | 0.0013973569510808386 | No |
| cleanlab_verified | clean | 0.0009461175598453053 | -0.00019298260485079986 | 0.0024240889514582776 | No |
| asymmetric_fn_cleanlab | asymmetric_fn_noisy | 0.004817212574243612 | 0.0022221209386653175 | 0.007619933586410554 | Yes |

## Greedy predictions by annotation layer

The processed JSON flags follow cue spans. The BRAT flags refer to explicit event attributes. Each subgroup includes a sentence if any event matches the flag. Event type still determines the positive class. Small negative denominators limit subgroup specificity and FPR estimates. All predictions parsed successfully. Precision and F1 are scored as zero if no positives are predicted. Values below are proportions rounded to four decimals. [subgroups.csv](../external_phee_github/subgroups.csv) · [metrics.json](../external_phee_github/metrics.json) · [sensitivity.json](../external_phee_github/sensitivity.json) · [annotation_layers.json](../external_phee_github/annotation_layers.json)

### Processed JSON negation (21 positive, 6 negative)

| Model | TP | FP | FN | TN | Precision | Recall | Specificity | FPR | F1 | Accuracy | Balanced accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean | 2 | 0 | 19 | 6 | 1.0000 | 0.0952 | 1.0000 | 0.0000 | 0.1739 | 0.2963 | 0.5476 |
| noisy | 5 | 0 | 16 | 6 | 1.0000 | 0.2381 | 1.0000 | 0.0000 | 0.3846 | 0.4074 | 0.6190 |
| random_control | 5 | 0 | 16 | 6 | 1.0000 | 0.2381 | 1.0000 | 0.0000 | 0.3846 | 0.4074 | 0.6190 |
| verified | 2 | 0 | 19 | 6 | 1.0000 | 0.0952 | 1.0000 | 0.0000 | 0.1739 | 0.2963 | 0.5476 |
| prior_matched_noisy | 0 | 0 | 21 | 6 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.2222 | 0.5000 |
| cleanlab_verified | 4 | 0 | 17 | 6 | 1.0000 | 0.1905 | 1.0000 | 0.0000 | 0.3200 | 0.3704 | 0.5952 |
| asymmetric_fn_noisy | 0 | 0 | 21 | 6 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.2222 | 0.5000 |
| asymmetric_fn_cleanlab | 0 | 0 | 21 | 6 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.2222 | 0.5000 |

### Processed JSON speculation (117 positive, 11 negative)

| Model | TP | FP | FN | TN | Precision | Recall | Specificity | FPR | F1 | Accuracy | Balanced accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean | 48 | 1 | 69 | 10 | 0.9796 | 0.4103 | 0.9091 | 0.0909 | 0.5783 | 0.4531 | 0.6597 |
| noisy | 77 | 3 | 40 | 8 | 0.9625 | 0.6581 | 0.7273 | 0.2727 | 0.7817 | 0.6641 | 0.6927 |
| random_control | 85 | 3 | 32 | 8 | 0.9659 | 0.7265 | 0.7273 | 0.2727 | 0.8293 | 0.7266 | 0.7269 |
| verified | 50 | 1 | 67 | 10 | 0.9804 | 0.4274 | 0.9091 | 0.0909 | 0.5952 | 0.4688 | 0.6682 |
| prior_matched_noisy | 4 | 0 | 113 | 11 | 1.0000 | 0.0342 | 1.0000 | 0.0000 | 0.0661 | 0.1172 | 0.5171 |
| cleanlab_verified | 60 | 2 | 57 | 9 | 0.9677 | 0.5128 | 0.8182 | 0.1818 | 0.6704 | 0.5391 | 0.6655 |
| asymmetric_fn_noisy | 3 | 0 | 114 | 11 | 1.0000 | 0.0256 | 1.0000 | 0.0000 | 0.0500 | 0.1094 | 0.5128 |
| asymmetric_fn_cleanlab | 15 | 0 | 102 | 11 | 1.0000 | 0.1282 | 1.0000 | 0.0000 | 0.2273 | 0.2031 | 0.5641 |

### BRAT negation (12 positive, 4 negative)

| Model | TP | FP | FN | TN | Precision | Recall | Specificity | FPR | F1 | Accuracy | Balanced accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean | 2 | 0 | 10 | 4 | 1.0000 | 0.1667 | 1.0000 | 0.0000 | 0.2857 | 0.3750 | 0.5833 |
| noisy | 4 | 0 | 8 | 4 | 1.0000 | 0.3333 | 1.0000 | 0.0000 | 0.5000 | 0.5000 | 0.6667 |
| random_control | 4 | 0 | 8 | 4 | 1.0000 | 0.3333 | 1.0000 | 0.0000 | 0.5000 | 0.5000 | 0.6667 |
| verified | 2 | 0 | 10 | 4 | 1.0000 | 0.1667 | 1.0000 | 0.0000 | 0.2857 | 0.3750 | 0.5833 |
| prior_matched_noisy | 0 | 0 | 12 | 4 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.2500 | 0.5000 |
| cleanlab_verified | 3 | 0 | 9 | 4 | 1.0000 | 0.2500 | 1.0000 | 0.0000 | 0.4000 | 0.4375 | 0.6250 |
| asymmetric_fn_noisy | 0 | 0 | 12 | 4 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.2500 | 0.5000 |
| asymmetric_fn_cleanlab | 1 | 0 | 11 | 4 | 1.0000 | 0.0833 | 1.0000 | 0.0000 | 0.1538 | 0.3125 | 0.5417 |

### BRAT speculation (57 positive, 2 negative)

| Model | TP | FP | FN | TN | Precision | Recall | Specificity | FPR | F1 | Accuracy | Balanced accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean | 28 | 0 | 29 | 2 | 1.0000 | 0.4912 | 1.0000 | 0.0000 | 0.6588 | 0.5085 | 0.7456 |
| noisy | 41 | 0 | 16 | 2 | 1.0000 | 0.7193 | 1.0000 | 0.0000 | 0.8367 | 0.7288 | 0.8596 |
| random_control | 44 | 0 | 13 | 2 | 1.0000 | 0.7719 | 1.0000 | 0.0000 | 0.8713 | 0.7797 | 0.8860 |
| verified | 29 | 0 | 28 | 2 | 1.0000 | 0.5088 | 1.0000 | 0.0000 | 0.6744 | 0.5254 | 0.7544 |
| prior_matched_noisy | 2 | 0 | 55 | 2 | 1.0000 | 0.0351 | 1.0000 | 0.0000 | 0.0678 | 0.0678 | 0.5175 |
| cleanlab_verified | 33 | 0 | 24 | 2 | 1.0000 | 0.5789 | 1.0000 | 0.0000 | 0.7333 | 0.5932 | 0.7895 |
| asymmetric_fn_noisy | 1 | 0 | 56 | 2 | 1.0000 | 0.0175 | 1.0000 | 0.0000 | 0.0345 | 0.0508 | 0.5088 |
| asymmetric_fn_cleanlab | 8 | 0 | 49 | 2 | 1.0000 | 0.1404 | 1.0000 | 0.0000 | 0.2462 | 0.1695 | 0.5702 |

## Excluding shared source-ID prefixes

Removing 18 sentences with a numeric ID prefix also present among ADE matches leaves 430 positive and 186 negative sentences. The greedy F1 ordering is unchanged. Prefixes are proxies. This screen cannot establish document independence. [sensitivity.json](../external_phee_github/sensitivity.json) · [selection_audit.jsonl](../external_phee_github/selection_audit.jsonl) · [evaluation.jsonl](../external_phee_github/evaluation.jsonl) · [kaggle/raw/](../external_phee_github/kaggle/raw/)

| Model | F1 | Precision | Recall | Specificity | Accuracy | Balanced accuracy | AUROC | AUPRC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean | 0.682853 | 0.982533 | 0.523256 | 0.978495 | 0.660714 | 0.750875 | 0.921568 | 0.963220 |
| noisy | 0.817694 | 0.965190 | 0.709302 | 0.940860 | 0.779221 | 0.825081 | 0.915929 | 0.961482 |
| random_control | 0.853816 | 0.962099 | 0.767442 | 0.930108 | 0.816558 | 0.848775 | 0.918892 | 0.962744 |
| verified | 0.690799 | 0.982833 | 0.532558 | 0.978495 | 0.667208 | 0.755526 | 0.922749 | 0.963997 |
| prior_matched_noisy | 0.032037 | 1.000000 | 0.016279 | 1.000000 | 0.313312 | 0.508140 | 0.878876 | 0.945362 |
| cleanlab_verified | 0.770745 | 0.975089 | 0.637209 | 0.962366 | 0.735390 | 0.799787 | 0.922406 | 0.964130 |
| asymmetric_fn_noisy | 0.027523 | 1.000000 | 0.013953 | 1.000000 | 0.311688 | 0.506977 | 0.915548 | 0.961331 |
| asymmetric_fn_cleanlab | 0.379699 | 0.990196 | 0.234884 | 0.994624 | 0.464286 | 0.614754 | 0.925781 | 0.965865 |
