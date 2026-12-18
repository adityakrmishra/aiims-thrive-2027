Title: A verified-data pipeline for drug adverse-event detection: trading recall for precision under controlled label noise

Track: Artificial Intelligence in Healthcare

Background: Fine-tuned language models are increasingly used for pharmacovigilance text classification, but training-data quality is rarely controlled or quantified. Label verification is assumed to help, yet its effect on downstream model behaviour, including which error type it trades against, is seldom measured directly.

Objectives: To quantify how a label-verification filter affects a fine-tuned classifier's ability to detect drug-related adverse events in clinical case-report sentences, under a known, controlled rate of training-label noise.

Methods: Using the public, de-identified ADE Corpus V2 (no new ethical approval required), 20% of training labels (17,761 sentences) were randomly flipped to simulate unverified data. A verification filter flagged labels inconsistent with an independently extracted drug-effect relation, removing flagged rows in both directions (14,209 remaining). Two otherwise identical language models (Qwen3.5-2B, LoRA fine-tuning, matched hyperparameters) were trained on the noisy and verified sets respectively, then evaluated on an identical, untouched held-out set of 3,135 sentences.

Results: The verified model improved F1 (66.4%→69.3%; 95% CI for the difference +0.7 to +5.0 points; McNemar p<10⁻¹³) and precision (59.6%→74.7%), but recall fell (75.0%→64.6%). All 253 changed predictions moved from positive to negative: verification eliminated 186 false positives while introducing 67 false negatives.

Conclusion: Removing flagged training examples improved overall agreement but shifted the error profile toward missed detections, reflecting a single training run per condition. For adverse-event surveillance, where false negatives typically carry greater clinical risk, verification's net benefit depends on which error type a given use case tolerates least, not on F1 alone.

Keywords: artificial intelligence, pharmacovigilance, label noise, data verification, adverse drug events
