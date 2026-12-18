"""Append a dated retrospective record, byte-preserving the signed-off prefix."""
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAME = "## Addendum — Upgrade V2 (Calibration, Phase B Controls, External PHEE & Post-Hoc Recalibration)"


def main():
    file = ROOT/"EXPERIMENT_PROTOCOL.md"
    original = (ROOT/"data/submission_pack/qa/EXPERIMENT_PROTOCOL_v1_backup.md").read_bytes()
    current = file.read_bytes()
    if current.startswith(original) and current.count(NAME.encode()) == 1:
        print("Addendum already present. Original prefix unchanged.")
        return
    if current != original:
        raise ValueError("Unexpected protocol changes before append")
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    note = f"""## Addendum — Upgrade V2 (Calibration, Phase B Controls, External PHEE & Post-Hoc Recalibration)

Recorded {now} after reviewing the results. This is a retrospective account. It preserves the original dated protocol and establishes no further preregistered hypotheses. Experimentation is closed for submission.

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
"""
    newline = "\r\n" if b"\r\n" in original else "\n"
    suffix = (("\n" if original.endswith(b"\n") else "\n\n")+note).replace("\n",newline)
    with file.open("ab") as f:
        f.write(suffix.encode("utf8"))
    if file.read_bytes() != original+suffix.encode("utf8"):
        raise RuntimeError("Byte preservation failed")
    print(now,len(original),"original bytes unchanged",len(file.read_bytes()),"total")


if __name__=="__main__":
    main()
