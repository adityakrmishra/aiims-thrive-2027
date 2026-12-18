# EXTERNAL PHEE VALIDATION BRIEF

**Main finding.** The random-removal control had the highest observed F1. Against the noisy baseline, Cleanlab produced five fewer false positives and 30 more false negatives. Its F1 fell, while both ranking intervals for that comparison included zero. Under predominantly false-negative noise, Cleanlab improved F1 but still identified only 101 of 444 adverse-event sentences. These findings support a trade-off between sensitivity and specificity. A consistent advantage from filtering was absent. [Counts and scores](metrics.json) · [Paired estimates](comparisons.json)

## Data and exclusions

The [original PHEE release](https://github.com/ZhaoyueSun/PHEE/tree/41489b08675d0b63a1eb7cd4f2d1946952833eb1/data) contains processed JSON and raw BRAT files. The repository carries an [MIT license](official/LICENSE). The [README](official/README.md) links a separate V2 release. This analysis used the files in the requested repository. We pooled the three splits only for zero-shot inference, with no fitting or threshold selection on PHEE. [Source tree](source_tree.json) · [Dataset manifest](dataset_manifest.json) · [Selection by row](selection_audit.jsonl)

| Split | Source | Adverse only | Therapeutic only | Mixed | ADE exact | ADE normalized incl. exact | Further mixed excluded | Kept |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 2898 | 2605 | 229 | 64 | 2548 | 2549 | 8 | 341 |
| dev | 961 | 848 | 91 | 22 | 798 | 798 | 3 | 160 |
| test | 968 | 851 | 93 | 24 | 833 | 833 | 2 | 133 |
| Total | 4827 | 4304 | 413 | 110 | 4179 | 4180 | 13 | 634 |

Across the source splits there were 4,485 Adverse_event and 534 Potential_therapeutic_event annotations. The official multi-event flag covered 813 rows including treatment structures. BRAT included 660 Combination structures. Only 183 sentences carried multiple events of the two target types. Of 110 mixed sentences, 97 already matched ADE. All three excess normalized duplicates were already excluded. [Schema, event and duplicate counts](dataset_manifest.json)

We compared the complete 17,761 training and 3,135 held-out ADE texts. Exact matches numbered 3,542 and 637 respectively. Collapsing whitespace and case-folding gave 3,542 and 638. Among the 634 remaining unique sentences there were zero normalized matches. The positive class comprised 444 adverse-only sentences and all 190 negatives described potential therapeutic events. The label follows event type even for a negated or speculative mention. It does not establish drug causality. [Manifest](dataset_manifest.json) · [Frozen set](evaluation.jsonl)

## Inference and integrity

All eight existing LoRA adapters used Qwen/Qwen3.5-2B at revision 15852e8c16360a2fea060d615a32b45270f8a8fc on Tesla T4, FP16, batch size 16, the original ADE chat prompt with thinking disabled, greedy generation, temperature 0.0 and at most eight new tokens. Only sentence IDs and text went into the PHEE input. Gold labels and subgroup flags were joined locally. The job checked distinct loaded FP16 fingerprints against the prior runs, unloaded each model and cleared the CUDA cache. [Checkpoint hashes and settings](staging/plan.json) · [Remote manifest](kaggle/raw/manifest.json) · [Execution log](kaggle/raw/thrive-phee-0b2ec991af14.log) · [Download hashes](kaggle/download_receipt.json)

**BiomedBERT unavailable.** The original clean, noisy, random_control and verified jobs left predictions and a manifest, with no reusable fine-tuned weights found in the local or Kaggle outputs. These models were omitted. No model was retrained and no Adaption calls were made. [Inventory](biomedbert_inventory.json)

## All eight Qwen adapters

Greedy Yes/No answers determine classification. Invalid answers count as incorrect. Trap FPR is the false-positive fraction among all 190 therapeutic-only negatives, equal to one minus specificity here. AUPRC is average precision. AUROC, AUPRC, Brier score and ten-bin equal-width ECE use the first-token Yes probability normalized over Yes and No. Scores are fractions. [Full scores](metrics.json) · [CSV](overall.csv) · [Raw responses, logits and label mass](kaggle/raw/)

| Condition | F1 | Precision | Recall | Specificity | Accuracy | Balanced accuracy | AUROC | AUPRC | Brier | ECE | Invalid | Trap FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean | 0.6824 | 0.9831 | 0.5225 | 0.9789 | 0.6593 | 0.7507 | 0.9221 | 0.9636 | 0.2342 | 0.3411 | 0 | 4/190 (0.0211) |
| noisy | 0.8171 | 0.9633 | 0.7095 | 0.9368 | 0.7776 | 0.8232 | 0.9163 | 0.9618 | 0.1876 | 0.2605 | 0 | 12/190 (0.0632) |
| random_control | 0.8536 | 0.9606 | 0.7680 | 0.9263 | 0.8155 | 0.8472 | 0.9193 | 0.9631 | 0.1803 | 0.2618 | 0 | 14/190 (0.0737) |
| verified | 0.6901 | 0.9833 | 0.5315 | 0.9789 | 0.6656 | 0.7552 | 0.9232 | 0.9644 | 0.2287 | 0.3334 | 0 | 4/190 (0.0211) |
| prior_matched_noisy | 0.0310 | 1.0000 | 0.0158 | 1.0000 | 0.3107 | 0.5079 | 0.8778 | 0.9451 | 0.3654 | 0.4317 | 0 | 0/190 (0.0000) |
| cleanlab_verified | 0.7745 | 0.9760 | 0.6419 | 0.9632 | 0.7382 | 0.8025 | 0.9230 | 0.9646 | 0.2004 | 0.2957 | 0 | 7/190 (0.0368) |
| asymmetric_fn_noisy | 0.0267 | 1.0000 | 0.0135 | 1.0000 | 0.3091 | 0.5068 | 0.9153 | 0.9613 | 0.4068 | 0.4935 | 0 | 0/190 (0.0000) |
| asymmetric_fn_cleanlab | 0.3700 | 0.9902 | 0.2275 | 0.9947 | 0.4574 | 0.6111 | 0.9261 | 0.9662 | 0.3869 | 0.4886 | 0 | 1/190 (0.0053) |

Zero trap false positives can coincide with almost no positive predictions. The prior-matched and asymmetric noisy adapters identified just 7 and 6 positives respectively. High ranking scores alone did not translate to high recall. [Confusion counts](metrics.json)

## Paired comparisons

First minus second. Each cell gives the observed difference and its 95% percentile interval from 10,000 paired sentence resamples with seed 42. The discordant counts show first-only and second-only correct. Exact two-sided McNemar p-values test paired correctness. They do not test F1 or AUROC. No multiplicity adjustment. [Full precision](comparisons.json) · [CSV](paired.csv)

| First | Second | ΔF1 [95% CI] | ΔAUROC [95% CI] | ΔAUPRC [95% CI] | Discordant | McNemar p |
| --- | --- | --- | --- | --- | --- | --- |
| cleanlab_verified | noisy | -0.04266 [-0.06469, -0.02171] | +0.00672 [-0.00212, +0.01590] | +0.00280 [-0.00147, +0.00723] | 12 / 37 | 0.00046975732 |
| cleanlab_verified | random_control | -0.07911 [-0.10356, -0.05585] | +0.00371 [-0.00464, +0.01245] | +0.00151 [-0.00261, +0.00566] | 9 / 58 | 6.8114979e-10 |
| cleanlab_verified | prior_matched_noisy | +0.74341 [+0.70473, +0.78102] | +0.04523 [+0.02969, +0.06210] | +0.01945 [+0.01221, +0.02741] | 278 / 7 | 9.283498e-73 |
| cleanlab_verified | verified | +0.08440 [+0.06074, +0.10939] | -0.00024 [-0.00188, +0.00139] | +0.00021 [-0.00082, +0.00140] | 49 / 3 | 1.0426771e-11 |
| cleanlab_verified | clean | +0.09210 [+0.06739, +0.11856] | +0.00093 [-0.00068, +0.00258] | +0.00095 [-0.00019, +0.00242] | 53 / 3 | 8.1371021e-13 |
| asymmetric_fn_cleanlab | asymmetric_fn_noisy | +0.34330 [+0.29221, +0.39415] | +0.01082 [+0.00545, +0.01669] | +0.00482 [+0.00222, +0.00762] | 95 / 1 | 2.4486242e-27 |

## Negation and speculation

The JSON flags match annotated cue spans in all 4,827 sentences. There were 76 negated and 633 speculative event flags, spanning 76 and 630 sentences respectively, with 11 sentences in both. In the retained set 27 have negation cues and 128 have speculation cues, including six with both. Explicit BRAT event attributes differ on 17 negation and 69 speculation flags in the retained set. The first two columns below use the primary JSON definition. The last two use BRAT event attributes as a sensitivity check. Small negative counts limit subgroup FPR interpretation. [Flag evidence](annotation_layers.json) · [Source counts](dataset_manifest.json) · [Primary](metrics.json) · [Sensitivity](sensitivity.json) · [CSV](subgroups.csv)

Each cell shows **true positives / positives · false positives / negatives**.

| Condition | JSON negation | JSON speculation | BRAT negation | BRAT speculation |
| --- | --- | --- | --- | --- |
| clean | 2/21 · 0/6 | 48/117 · 1/11 | 2/12 · 0/4 | 28/57 · 0/2 |
| noisy | 5/21 · 0/6 | 77/117 · 3/11 | 4/12 · 0/4 | 41/57 · 0/2 |
| random_control | 5/21 · 0/6 | 85/117 · 3/11 | 4/12 · 0/4 | 44/57 · 0/2 |
| verified | 2/21 · 0/6 | 50/117 · 1/11 | 2/12 · 0/4 | 29/57 · 0/2 |
| prior_matched_noisy | 0/21 · 0/6 | 4/117 · 0/11 | 0/12 · 0/4 | 2/57 · 0/2 |
| cleanlab_verified | 4/21 · 0/6 | 60/117 · 2/11 | 3/12 · 0/4 | 33/57 · 0/2 |
| asymmetric_fn_noisy | 0/21 · 0/6 | 3/117 · 0/11 | 0/12 · 0/4 | 1/57 · 0/2 |
| asymmetric_fn_cleanlab | 0/21 · 0/6 | 15/117 · 0/11 | 1/12 · 0/4 | 8/57 · 0/2 |

## Residual similarity and uncertainty

Eighteen retained sentences share a numeric PHEE ID prefix with at least one row excluded for ADE overlap. An exploratory word-set Jaccard screen at 0.80 identified eight near-matches, all against ADE training sentences and all within those 18. Excluding all 18 leaves 430 positives and 186 negatives. The F1 ordering remains unchanged. This is an overlap-screened, related corpus. Independence by document or patient cannot be established. [Pairs](near_overlap.json) · [ID-prefix screen](dataset_manifest.json) · [Subset metrics](sensitivity.json)

| Condition on 616 sentences | F1 | AUROC | AUPRC |
| --- | --- | --- | --- |
| clean | 0.6829 | 0.9216 | 0.9632 |
| noisy | 0.8177 | 0.9159 | 0.9615 |
| random_control | 0.8538 | 0.9189 | 0.9627 |
| verified | 0.6908 | 0.9227 | 0.9640 |
| prior_matched_noisy | 0.0320 | 0.8789 | 0.9454 |
| cleanlab_verified | 0.7707 | 0.9224 | 0.9641 |
| asymmetric_fn_noisy | 0.0275 | 0.9155 | 0.9613 |
| asymmetric_fn_cleanlab | 0.3797 | 0.9258 | 0.9659 |

Sentence-level intervals and tests may understate uncertainty because 154 of 235 prefixes occur more than once. As an exploratory check, the following 95% intervals resample whole prefixes 10,000 times with seed 42. Prefixes are proxies. Uncertainty is conditional on the fixed trained adapters. This exercise does not measure training variability or validate clinical deployment. [Prefix counts](annotation_layers.json) · [Paired intervals and reconstruction](prefix_intervals.json)

| First minus second | ΔF1 interval | ΔAUROC interval | ΔAUPRC interval |
| --- | --- | --- | --- |
| cleanlab_verified − noisy | [-0.06178, -0.02388] | [-0.00193, +0.01621] | [-0.00181, +0.00738] |
| cleanlab_verified − random_control | [-0.10233, -0.05751] | [-0.00440, +0.01263] | [-0.00301, +0.00585] |
| cleanlab_verified − prior_matched_noisy | [+0.70212, +0.77962] | [+0.02913, +0.06253] | [+0.01121, +0.02854] |
| cleanlab_verified − verified | [+0.06145, +0.10993] | [-0.00183, +0.00139] | [-0.00070, +0.00134] |
| cleanlab_verified − clean | [+0.06824, +0.11794] | [-0.00066, +0.00266] | [-0.00019, +0.00253] |
| asymmetric_fn_cleanlab − asymmetric_fn_noisy | [+0.28133, +0.40300] | [+0.00521, +0.01668] | [+0.00196, +0.00792] |

## Independent verification

**Passed.** Reconstructed 5,072 raw answers, gold joins, binary probabilities, label mass, classification, subgroup, ranking and calibration metrics plus all 6 paired comparisons. Across 1,054 numeric checks, maximum absolute discrepancy was 2.22e-16. A separate implementation recomputed intervals from sampled row indices and exact McNemar probabilities from binomial sums. [Audit](independent_audit.json) · [Joined outputs](kaggle/manifest.json) · [Tests and timestamped record](PROGRESS.md) · [Protected file inventory](protected.json)
