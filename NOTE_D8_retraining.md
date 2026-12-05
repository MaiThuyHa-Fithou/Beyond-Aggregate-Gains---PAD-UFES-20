# D8 source selection and retraining status

This completion performs no training or inference. It uses prediction exports
already supplied in the uploaded archive.

Canonical D8 predictions are chosen consistently from the original server path:
`d8_from_original_checkpoints/preds/pad_ufes20_seed{seed}_predictions_d8.csv`.
This is the family requested in the conversation, not the family with highest AUC.
Both families and their original source hashes remain under evidence/.

All three seeds have identical y_true and y_pred across the two export families.
Probabilities differ by at most approximately 0.0027, 0.0035 and 0.0041 for seeds
42, 123 and 2026. Label-based comparisons are invariant; probability-based
metrics and thresholds can change slightly. See results/d8_candidate_comparison.csv.
The cause of probability differences is not established by these CSVs.

The recorded histories/configuration sheets are from reviewer-run directories
`pad_d8_reviewer_seed_{seed}/late_fusion_matched`. A directory name does not
establish original versus retrained checkpoint lineage. No checkpoint bytes,
fitted encoder or export audit JSON was included, so this historical distinction
remains unresolved and must not be silently asserted in the manuscript.

D8 best Macro-F1 epochs in the supplied histories: 24, 20, 15 for seeds
42, 123, 2026. D8 is lower in mean Macro-F1 than the recorded D run;
it is not substituted for D or selected by performance.
