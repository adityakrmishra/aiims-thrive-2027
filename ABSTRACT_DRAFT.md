Track: Artificial Intelligence in Healthcare

Title: Zero-oracle label verification and probability calibration for adverse drug event detection under controlled noise and prevalence shift

Author: Aditya Kumar Mishra

Affiliation: Department of Electronics Engineering, Chhatrapati Shahu Ji Maharaj Government Polytechnic, Balrampur, Uttar Pradesh, India

Background: Label noise and prevalence shifts may increase false alerts or missed adverse drug events (ADEs).

Objectives: To assess ADE detection, calibration and transfer after confident learning without clean labels.

Methods: Public, deidentified ADE Corpus V2 (no human subjects or hospital records) provided 20,896 unique MEDLINE sentences (17,761 training, 3,135 test, 20.4% test positives). We flipped labels symmetrically (20%, 3,552) or asymmetrically (30% of positives, 2% of negatives). Cleanlab filtered rows using five-fold cross-fitted BiomedBERT predictions. We trained eight matched Qwen3.5-2B low-rank adapters once (clean, noisy, random removal, prior-matched noisy, oracle verification, Cleanlab [13,826 rows], and asymmetric conditions). Analyses used 10,000 paired bootstrap resamples and exact McNemar tests of correctness. Exploratory external evaluation retained 634 PHEE sentences (70.0% positive) after excluding 4,180/4,827 ADE overlaps and 13 mixed sentences. Post hoc expectation-maximization (EM) recalibrated unlabeled scores.

Results: On ADE, Cleanlab had the highest AUROC (0.9292) and AUPRC (0.7814) and lowest ECE (0.0344) among adapters. Versus noisy training, greedy F1 rose from 66.44% to 72.08% (ΔF1 +5.65 percentage points, 95% CI +4.01 to +7.29, p=8.16×10⁻¹⁹, ΔAUPRC +11.66 points). Random removal yielded 65.56% F1. Prior-matched and asymmetric noisy models had 1.09% recall and 2.16% F1 despite AUROCs of 0.87 and 0.90. Asymmetric Cleanlab reached 41.36% F1 (p=3.33×10⁻²³) but missed 465/641 ADEs. On PHEE, Cleanlab trailed noisy training in F1 (77.45% versus 81.71%) but reduced therapeutic false positives (3.68% versus 6.32%). EM raised Cleanlab F1 to 90.61%, reducing false negatives from 159 to 29 while increasing false positives from 7 to 57. After EM, noisy model specificity fell to 0%.

Conclusion: Filtering improved discrimination and calibration under symmetric noise. Asymmetric noise limited recovery. Recalibration helped selectively. Single runs under synthetic noise require independent validation.

Keywords: Pharmacovigilance; Adverse drug events; Confident learning; Probability calibration; Large language models
