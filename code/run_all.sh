#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python_bin="${PYTHON:-python}"
"$python_bin" code/make_splits.py
"$python_bin" code/verify_integrity.py --skip-checksums --write-report
"$python_bin" code/class_level_tables.py --boot 10000
"$python_bin" code/paired_analysis.py --boot 10000 --perm 10000
"$python_bin" code/operating_point.py
"$python_bin" code/make_figs.py
"$python_bin" code/finalize_release.py
"$python_bin" code/verify_integrity.py
