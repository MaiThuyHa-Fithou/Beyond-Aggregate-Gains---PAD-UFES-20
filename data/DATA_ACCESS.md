# PAD-UFES-20 data access and attribution

Original data: Pacheco and colleagues (2020), *PAD-UFES-20: a skin lesion dataset
composed of patient data and clinical images collected from smartphones*,
Mendeley Data, version 1. DOI: **10.17632/zr7vgbcyr2.1**.

Official dataset record: https://data.mendeley.com/datasets/zr7vgbcyr2/1

The upstream record lists **CC BY 4.0**, checked 5 December 2026. The underlying
dataset remains subject to its own license and attribution terms; the Apache-2.0
license selected for this package's code does not replace those terms.

Images and the original metadata.csv are not included. The package contains
dataset-derived image/patient identifiers, diagnosis labels, split assignments
and research model outputs. Keep this attribution when using those artifacts.

Original server locations used in the supplied records:

```text
/data/kaggle-cache/PAD-UFES-20/metadata.csv
/data/kaggle-cache/PAD-UFES-20/all_images/
```

The locked split CSVs retain original server image paths to preserve their raw
SHA-256. Analysis canonicalizes prediction image IDs to basenames and does not
require those server paths. For fresh training, download the original images
and metadata, configure local paths, and resolve the historical source/input
provenance limitations described in README.md.
