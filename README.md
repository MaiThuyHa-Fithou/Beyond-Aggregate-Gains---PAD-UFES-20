# PAD-UFES-20: patient-aware validation artifact package

This package reconstructs analyses from the **supplied prediction files**. It
contains 15 prediction CSVs (460 rows each), 9 histories (30 epochs each), three
locked split manifests (2,298 rows each), analysis code, six result tables and
Figures 2-6. Code is licensed under Apache-2.0, selected by the author.

**Data integrity passed. Historical training reproducibility remains partly
unverified.** Read [UNRESOLVED_PROVENANCE.md](UNRESOLVED_PROVENANCE.md) before
describing this as a complete reconstruction of the original training study.

## Run the analyses

The tested CPU analysis package versions are pinned in `requirements.txt`.
No GPU, clinical image download or retraining is needed for these analyses.

```bash
python -m pip install -r requirements.txt
bash code/run_all.sh
```

The full run uses 10,000 bootstrap and 10,000 permutation repetitions and can
take several minutes. To check an extracted package without recomputing results:

```bash
python code/verify_integrity.py
python code/test_analysis.py
sha256sum -c checksums.sha256
```

To create a new ZIP after intentionally regenerating results:

```bash
python code/finalize_release.py --archive ../padufes20-patient-aware-mtl_completed.zip
```

## Models and inputs

| Label | Meaning | Recorded or inferred input fields |
|---|---|---|
| D | EfficientNet-B0 late fusion, diagnosis only | **9**, recorded in all three original `results.xlsx` configuration sheets |
| D8 | Late-fusion comparator, diagnosis only | **8**, recorded in the three reviewer-run configuration sheets |
| DMA / D+M+A | Diagnosis, malignancy and age-group outputs | **8 inferred**, after removing age from the recorded D fields; historical fitted encoder/checkpoint not supplied |

The current JSON config lists 10 candidate fields, including `skin_type`.
Recorded D runs omit `skin_type`. Runtime filtering in the supplied source
can drop unavailable columns, but the original metadata table was not included
to independently establish why that field was omitted. Therefore **10/8/8 must
not be presented as three authenticated historical input lists**.
`code/metadata_fields.yaml` records the evidence status rather than silently
changing a field list to match the manuscript.

## Data and alignment

- Class indices are `ACK=0, BCC=1, MEL=2, NEV=3, SCC=4, SEK=5`.
- Malignant classes are BCC, MEL and SCC. The malignancy head has benign=0,
  malignant=1. Age groups are 0-29, 30-49, 50-69, 70+.
- Each seed has 1,838 train and 460 validation images, with no train-validation
  patient overlap. Across seeds, validation sets overlap; they are not three
  independent external cohorts.
- Within each seed the original manifests of six models have identical raw
  SHA-256. Hash equality is claimed **within seed**, not between different seeds.
- Main split files are unmodified bytes from D. All 18 original six-model
  manifests are retained in `evidence/splits/`.
- Canonical prediction `img_id` values use image basenames. Original prediction
  bytes remain under `evidence/`. IDs, patient IDs and diagnosis truth are
  checked against the locked validation manifest for every model.

## D8 source selection

Both D8 export families are retained in `evidence/prediction_candidates/`.
For each seed, their class predictions are identical but probabilities differ.
The canonical set is selected from the server's `d8_from_original_checkpoints/`
family, following the export requested in this session, **not by choosing the
highest AUC**. Original server source paths and source hashes are in
`evidence/d8_selection.json`; numerical comparisons are in
`results/d8_candidate_comparison.csv`. Normalizing IDs/CSV serialization changes
canonical file hashes; original source hashes are preserved separately.

This selection does not independently authenticate the original checkpoint
bytes or determine whether a reviewer run was retrained. Checkpoints and export
audit JSONs were not part of the uploaded package.

## Histories and source code

All nine canonical histories use the D8 seven-column schema. For DMA,
`train_loss`/`val_loss` mean **diagnosis-only losses**, not the weighted total
multi-task loss. Original 26-column histories and original precision are kept
in `evidence/runs/`; mappings are recorded in `evidence/history_harmonization.json`.
Original per-batch versus per-image averaging conventions are retained.

`code/train.py` is a byte-identical alias of the supplied `train_ubuntu.py`;
`code/model.py` aliases `skin_dataset_explorer/baseline_engine.py`. The full
supplied module tree remains alongside these aliases. DMA model definitions
are in `skin_dataset_explorer/mtl_models.py`. These are source snapshots, not a
claim that they are the exact historical training revision.

The supplied current DMA trainer selects best balanced accuracy. Supplied DMA
predictions match the best diagnosis Macro-F1 epochs; for seeds 42 and 123 those
epochs differ from the best balanced-accuracy epochs. This needs original
checkpoint/configuration or logs before claiming training reproduction.

`make_splits.py` verifies or copies the **locked original split bytes**. It does
not manufacture new splits and claim their SHA-256 matches historical files.

## Result definitions

| File | Scope |
|---|---|
| `table4_aggregate.csv` | D, D8 and DMA diagnosis: mean and sample SD across splits; patient-bootstrap CI for label metrics; AUC mean/SD |
| `table5_extended.csv` | Paired differences for six outcomes, split-specific and mean-of-three-splits CIs; primary Macro-F1 permutation p-values |
| `table6_class_level.csv` | Class precision, sensitivity, specificity and F1, with split means and patient-bootstrap CIs |
| `table7_operating_point.csv` | **Exploratory validation** operating points at specificity targets 90% and 95% |
| `table8_auxiliary_heads.csv` | Malignancy and age-group results from the same diagnosis-selected checkpoint |
| `tableA1_per_split_class.csv` | Per-model, per-split class counts and metrics, including valid bootstrap counts for undefined recall cases |

Only D, D8 and DMA predictions were supplied for diagnosis. Table 4 therefore
does not reconstruct the other image-only/metadata-only baseline results from
the earlier six-model manuscript. Table numbering organizes this artifact
package; correspondence to an unpublished revised manuscript is not asserted.

Figures: 2 = study workflow; 3 = Macro-F1 mean/SD with split points; 4 = class
F1 and 95% CIs; 5 = class sensitivity and 95% CIs; 6 = exploratory operating
curves. PNGs are 300 dpi; PDFs are vector exports. Figures are regenerated from
this package and are not claimed to be byte-identical to previously delivered
figures that were not supplied.

## Resampling and inference limits

Patient clusters are resampled with replacement **within each fixed split**;
metrics are computed separately and averaged with equal weight over three
splits. Paired models share the same sampled patient multiplicities. Macro-F1
uses the fixed six-class label space, with zero F1 for a class with neither
truth nor predictions; class recall is undefined if a bootstrap draw has no
positive cases. Such draws are excluded from class-recall percentiles and their
valid counts are reported. The intervals condition on the fitted models and
chosen splits; they do not incorporate retraining/model-selection uncertainty.

Table 5 uses the unchanged previously delivered `paired_analysis_original.py`
resampling code and RNG order (bootstrap 314159; permutation 271828). The added
wrapper provides numerical CSV columns and Holm correction across the three
supplied Macro-F1 comparisons. **This three-comparison correction is exploratory
and does not reconstruct the manuscript's original 12-comparison family.**
Other p-values/predictions needed for that family were not supplied. Aggregate
and class CIs use a vectorized multinomial-count bootstrap with seed 314159;
its RNG order differs from the explicit-list paired implementation, although
the sampling distribution is the same. Small Monte Carlo endpoint differences
from older reports are expected and are not hidden.

Operating thresholds are chosen separately within each validation split by
maximizing sensitivity subject to empirical specificity >=90% or >=95%, with
ties toward higher specificity. The same validation observations select and
evaluate each threshold. The author approved this **exploratory** analysis;
it is optimistic and provides no independent calibration or test estimate.
MEL has only 10-11 positives per split. Thresholds are not deployment advice.

See `results/integrity_report.json`, `results/paired_analysis_protocol.json`,
`results/operating_point_protocol.json` and `results/analysis_environment.json`.
Dataset source and license attribution are in `data/DATA_ACCESS.md` and `NOTICE`.
