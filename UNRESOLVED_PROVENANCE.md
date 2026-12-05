# Remaining evidence gaps

All requested file paths can be supplied while historical provenance remains
incomplete. These issues are scientific evidence gaps, not missing CSV names.

1. **D input count:** all three supplied D Excel configuration sheets record
   nine fields, not ten. The configured candidate `skin_type` is absent from
   the recorded lists. Update the manuscript or provide different original run
   evidence before claiming ten inputs.
2. **DMA input count:** eight fields are inferred from recorded D inputs and
   the source's age-label leakage exclusion. A historical fitted encoder,
   checkpoint metadata record or training log confirming the exact input list
   was not supplied. A static ten-candidate config is insufficient evidence.
3. **DMA checkpoint selection:** supplied predictions match maximum diagnosis
   Macro-F1 epochs 17/24/16 for seeds 42/123/2026. Current supplied trainer code
   would select maximum balanced accuracy epochs 9/3/16. Historical source
   revision or checkpoint logs are required to reconcile seeds 42 and 123.
4. **D8 provenance:** two export families have identical discrete predictions,
   but probabilities differ (maximum absolute differences about 0.0027-0.0041).
   The requested `d8_from_original_checkpoints` family is used consistently.
   Its folder name does not prove whether checkpoints were original or
   retrained. Original checkpoint bytes and export audit JSONs were not supplied.
5. **Original manuscript statistical family:** available files support three
   comparisons of D/D8/DMA. Original six-model predictions/p-values needed to
   reconstruct the manuscript's 12-comparison Holm correction are absent.
   Three-comparison adjusted p-values are labelled exploratory.
6. **Validation scope:** validation data were used for epoch selection and the
   exploratory 90%/95% specificity thresholds. No independent calibration or
   external test set was supplied. Results must remain validation estimates.

The package preserves original source snapshots and raw evidence. It does not
alter historical field lists, checkpoint selectors or prediction values to
make the manuscript and current source appear identical.
