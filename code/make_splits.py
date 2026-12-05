#!/usr/bin/env python3
"""Prepare the exact locked split files from original per-run manifest bytes.

With no arguments, verifies the included locked files. --source-root copies
the original server manifests to a NEW output directory. This deliberately does
not invent a fresh split or claim byte-identical reconstruction from metadata
whose original row order and preprocessing snapshot were not supplied.
"""
import argparse
import shutil
from analysis_common import *

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root',type=Path)
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    out=args.out or ROOT/'data/splits'
    if args.source_root:
        if args.out is None:raise ValueError('Specify a new --out when copying server manifests')
        out.mkdir(parents=True,exist_ok=False)
    for seed in SEEDS:
        target=out/f'split_manifest_seed{seed}.csv'
        if args.source_root:
            root=args.source_root/('PAD-UFES-20' if seed==42 else f'seed_{seed}/PAD-UFES-20')
            sources=[root/m/'actual_split_manifest.csv' for m in ('late_fusion','mtl_vanilla','metadata_mlp','resnet50','swin_t','efficientnet_b0')]
            if len({sha256(s) for s in sources})!=1:raise ValueError(f'Seed {seed}: source manifest hashes differ')
            shutil.copy2(sources[0],target)
        expected=ROOT/f'evidence/splits/seed{seed}/late_fusion.csv'
        if sha256(target)!=sha256(expected):raise ValueError('Locked split hash mismatch')
        d=pd.read_csv(target)
        if len(d)!=2298 or d.patient_id.isna().any() or (d.groupby('patient_id').split.nunique()>1).any():
            raise ValueError('Invalid patient-group manifest')
        print(seed,sha256(target),target)

if __name__=='__main__':main()
