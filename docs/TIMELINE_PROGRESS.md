# THRIVE 2027 research timeline

Times are in India Standard Time (UTC+05:30). The first milestones summarize the original workspace log, `../PROGRESS.md`, outside this repository. The later entries link to the phase logs and audited outputs. Dates mark observed events. The publication commits group the final files by milestone and retain their actual commit dates.

## 2026-12-13 · Setup and ADE labels

- **18:58–19:10** — The workspace was inspected, the pipeline extracted and the Python environment prepared.
- **19:14–19:15** — After a download failure, disabling Xet allowed ingestion. Deduplication reduced 23,516 classification rows to 20,896 sentences. The split contained 17,761 training and 3,135 test sentences. The original relation check dropped zero rows. The 4,271 distinct sentences with drug–effect relations exactly matched the positive sentences across the two splits.
- **22:15–22:16** — The revised experiment injected 3,552 training-label flips. The bidirectional relation check identified all of them and removed no unflipped rows, leaving 14,209 examples. The alignment of the source annotations makes this an oracle control. See the [row audit](../data/noise_injection_audit.jsonl).
- **22:29–23:13** — Hosted inference failed for an existing fine-tune. Evaluation moved to downloaded adapters. The [protocol](../EXPERIMENT_PROTOCOL.md) was frozen at 23:08:40, with subsequent clarifications and extensions dated separately.

## 2026-12-13 to 2026-12-14 · First pair and controls

- **Dec 13, 23:19–23:41** — The noisy baseline trained successfully. Its first archive check failed because the export used Zstandard despite the `.tgz` extension. The existing download passed stream and member checks after the reader was corrected. Training was not repeated.
- **Dec 14, 00:10–00:50** — The oracle-filtered run succeeded. The [baseline provenance check](../audit/baseline_provenance.json) matched all 17,761 formatted pairs to noisy labels, with 3,552 differences from clean labels. The first paired evaluation was stopped while queued. The [second evaluation](../data/kaggle_evaluation/local_audit.json) passed independent checks on 3,135 paired predictions. Oracle filtering removed 186 false positives and added 67 false negatives.
- **15:02–16:00** — Random removal with seed 777 retained 14,209 rows, including 2,877 injected errors. Clean and random-removal runs completed sequentially. Each archive matched its extracted members and contained 192 finite LoRA tensors. See the [training records](../data/trained_models.json).
- **16:15–21:48** — Four-condition evaluation v1 was stopped manually in the queue. Version 2 was last observed queued before cancellation by request. The requester is unknown. Neither produced evaluation logs or output files. The records do not establish a GPU or inference failure.

## 2026-12-17 · Four-condition evaluation and study extensions

- **07:22–07:44** — Review found a completed [version 3](../audit/kaggle_four_v3/) and preserved it. Version 4 added loaded-weight fingerprints, cleanup between adapters and all five paired comparisons. The [independent audit](../data/kaggle_four/local_audit.json) passed. All four sets of raw outputs matched v3. The noisy and oracle outputs also matched the original paired run. See the [four-condition results](../data/kaggle_four/RESULTS_BRIEF.md).
- **08:00–12:44 · Phase A** — The PHEE mirror returned HTTP 401. On ADE, logits collection reproduced 12,540 greedy outputs. Four BiomedBERT conditions were evaluated, and two out-of-fold Cleanlab filters were replayed locally. The causal-evidence filter discarded 1,786 unflipped positives under symmetric noise and 1,513 under asymmetric noise. Both causal subsets were deferred. See the [filter audit and selection rationale](../data/upgrade_v2/PHASE_A_AND_ZERO_ORACLE_FILTER_BRIEF.md).
- **13:35–18:19 · Phase B** — Four conditions were selected for training. The fourth request returned HTTP 429. After cooldown, authorization and duplicate checks, a further request succeeded. The [training records](../data/upgrade_v2/trained_models_phase_b.json) show one experiment per selected dataset. All four [checkpoint audits](../data/upgrade_v2/phase_b_checkpoint_audit.json) passed. The [combined ADE audit](../data/upgrade_v2/kaggle_phase_b/independent_audit.json) covered 25,080 prediction records across eight conditions. See the [Phase A and B log](../data/upgrade_v2/PROGRESS.md).

## 2026-12-17 to 2026-12-18 · External validation

- **Dec 17, 18:28–18:30** — The official PHEE GitHub release supplied three JSON splits and the original text and annotation files. The retrieval checked release tree identifiers. See the [external log](../data/upgrade_v2/external_phee_github/PROGRESS.md).
- **Dec 18, 07:28–07:57** — Of 4,827 records, 4,180 overlapped ADE after case and whitespace normalization. A further 13 had mixed events. The [retained set](../data/upgrade_v2/external_phee_github/dataset_manifest.json) comprised 444 adverse and 190 potential therapeutic sentences. The [audit](../data/upgrade_v2/external_phee_github/independent_audit.json) checked 5,072 predictions from eight Qwen adapters. [BiomedBERT weights were unavailable](../data/upgrade_v2/external_phee_github/biomedbert_inventory.json), so the external evaluation covers Qwen only.

## 2026-12-18 · Recalibration and submission materials

- **08:11–13:04** — The [local recalibration analysis](../data/upgrade_v2/recalibration_audit/PROGRESS.md) used 30,152 saved predictions across ADE and PHEE. The [independent audit](../data/upgrade_v2/recalibration_audit/independent_audit.json) checked 176 method rows. Three EM fits hit the iteration limit. Several models predicted every PHEE sentence as positive. See the [post-hoc analysis](../data/upgrade_v2/recalibration_audit/RECALIBRATION_AND_FINAL_SYNTHESIS_BRIEF.md).
- **13:31–18:24** — The [submission log](../data/submission_pack/PROGRESS.md) records backups, the dated protocol addendum, the [master tables](../data/submission_pack/MASTER_TABLES.md), figures and form checks. The [verified abstract](../ABSTRACT_DRAFT.md) has a 17-word title and 280 body words including headings, or 295 with conservative splitting. The contact-bearing submission form and its preview stay local.
