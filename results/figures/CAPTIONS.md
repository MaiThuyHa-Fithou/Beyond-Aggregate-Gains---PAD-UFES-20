# Figure captions

Figure 2. Analysis workflow for the supplied patient-group validation runs.
The diagram summarizes the analysis inputs and tasks; it does not authenticate
the historical training source or resolve the DMA metadata-list uncertainty.

Figure 3. Diagnosis Macro-F1. Bars show means, whiskers sample SD across three
splits, and dots individual split estimates. These are validation results.

Figure 4. Per-class diagnosis F1, equal-weight mean across three splits, with
95% patient-cluster bootstrap confidence intervals conditional on supplied runs.

Figure 5. Per-class diagnosis sensitivity, equal-weight mean across three
splits, with 95% patient-cluster bootstrap confidence intervals. MEL has only
10-11 positive images per split, and uncertainty is substantial.

Figure 6. Exploratory validation operating curves. Points correspond to
specificity constraints >=90% and >=95%, with thresholds selected independently
within each validation split and evaluated on that same split. The empirical
attainable sensitivity envelope is averaged across three splits; no external
test performance, calibrated deployment threshold or clinical recommendation
is implied. Malignancy scores sum BCC+MEL+SCC diagnosis probabilities; the
additional DMA curve uses the dedicated malignancy head.
