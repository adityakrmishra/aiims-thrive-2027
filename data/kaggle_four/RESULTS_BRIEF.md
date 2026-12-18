# 4-Model Results Brief

**Verified reached F1 0.692887 versus 0.655633 with random removal at the same training size (14,209 rows each).** Against noisy training, filtering removed 186 false positives and added 67 missed ADE sentences. Random control had the highest sensitivity and balanced accuracy. The verified-versus-clean F1 interval includes zero, which does not establish equivalence. See the [training conditions](../../README.md) and [results](final_results.json).

## 1. Prior cancellations and changes

Kaggle reported “Canceled by request” for both earlier submissions. Version 1 was manually stopped in Active Events while queued. Version 2 was last seen queued and the requester is unknown. Neither produced execution logs or output files. Exit code 137 alone does not establish an out-of-memory failure. See [PROGRESS.md, lines 214-288](../../../PROGRESS.md#L214).

The completed version 3, discovered on Kaggle, is preserved under [audit/kaggle_four_v3](../../audit/kaggle_four_v3/). For version 4 of the [private Kaggle evaluation](https://www.kaggle.com/code/adityakymarmishra/thrive-ade-four), we checked the prior inference settings, loaded each model separately, fingerprinted the loaded LoRA weights, released GPU memory between models and saved all five contrasts. The four-model workflow checks for active jobs and writes to a separate directory.

## 2. Reproducibility

All four models used the same 3,135 sentences (641 ADE-positive, 2,494 negative). The [run manifest](run_manifest.json) records the pinned Qwen/Qwen3.5-2B revision, FP16 on Tesla T4, batch size 16, thinking disabled and greedy decoding with temperature 0.0 and at most 8 new tokens. The saved key "baseline" denotes the noisy condition.

Compared with the [original pair](../kaggle_evaluation/) in the same row order, the [local audit](local_audit.json) found the following changes.

| Model | Raw answers changed | Parsed labels changed | Scored predictions changed |
|---|---:|---:|---:|
| Noisy | 0 | 0 | 0 |
| Verified | 0 | 0 | 0 |

Each raw answer file also matched version 3 byte for byte. This replicates inference on the same trained checkpoints.

## 3. Held-out results

The [final results](final_results.json) use every row. Invalid answers count as errors. See [per-sentence predictions](eval_predictions.jsonl) and raw responses for [clean](clean_raw.json), [noisy](baseline_raw.json), [random control](random_control_raw.json) and [verified](verified_raw.json).

| Model | F1 | Precision | Recall | Specificity | Accuracy | Balanced accuracy | Invalid | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean | 0.693603 | 0.753199 | 0.642746 | 0.945870 | 0.883892 | 0.794308 | 0 | 2359 | 135 | 229 | 412 |
| Noisy | 0.664365 | 0.596035 | 0.750390 | 0.869286 | 0.844976 | 0.809838 | 0 | 2168 | 326 | 160 | 481 |
| Random control | 0.655633 | 0.553763 | 0.803432 | 0.833601 | 0.827432 | 0.818516 | 0 | 2079 | 415 | 126 | 515 |
| Verified | 0.692887 | 0.747292 | 0.645866 | 0.943865 | 0.882935 | 0.794866 | 0 | 2354 | 140 | 227 | 414 |

## 4. Paired comparisons

The [comparison records](final_results.json) use F1 of the first model minus F1 of the second. Answer transitions run from the second model to the first. All rows contribute to classification and paired correctness, with invalid pairs excluded only from the directional Yes/No counts. Each 95% percentile interval uses 10,000 paired sentence resamples, seed 42. Exact two-sided McNemar p-values test correctness.

| First minus second | Delta F1 | 95% CI | McNemar p | Yes to No | No to Yes | Invalid pairs |
|---|---:|---:|---:|---:|---:|---:|
| Verified vs noisy | +0.028522 | [+0.007018, +0.049608] | 3.959499e-14 | 253 | 0 | 0 |
| Verified vs random control | +0.037254 | [+0.012163, +0.062540] | 9.855843e-20 | 376 | 0 | 0 |
| Verified vs clean | -0.000716 | [-0.006698, +0.005566] | 0.5810547 | 3 | 10 | 0 |
| Random control vs noisy | -0.008731 | [-0.021559, +0.004237] | 7.432002e-07 | 0 | 123 | 0 |
| Clean vs noisy | +0.029238 | [+0.007196, +0.050859] | 2.592642e-14 | 261 | 1 | 0 |

## 5. Independent audit and limits

The [independent audit](local_audit.json) passed. It reconstructed all metrics from raw answers, checked row order and labels, and independently verified the loaded FP16 fingerprints against all four local exports. The [retrieval record](../../audit/kaggle_four_v4/retrieval.json) documents the downloaded files and the unchanged [original evaluation](../kaggle_evaluation/).

The [frozen protocol](../../EXPERIMENT_PROTOCOL.md) specified verified versus noisy. The other contrasts are exploratory and the p-values are unadjusted. Intervals reflect sentence sampling for fixed checkpoints. There is one training run per condition. Sentence-level splitting cannot rule out shared publications. The filter exploits redundant annotations under injected noise. The random control matches the verified sample size but differs in label balance and sentence mix. The clean run estimates performance under the original corpus labels.

The random-control versus noisy F1 interval includes zero even though McNemar detects a change in correctness. The two statistics address different outcomes.
