#!/usr/bin/env python3
"""Verify supplied splits, prediction alignment, histories and optional checksums."""
import argparse
from analysis_common import *

def verify():
    report={'split_checks':[],'prediction_files':15,'history_files':9,
            'unresolved_provenance':['Historical DMA metadata encoder/checkpoint absent',
              'Supplied current DMA trainer saves best balanced accuracy, while predictions for seeds 42/123 match max Macro-F1 epochs; historical source mismatch',
              'Original D8 export audit/checkpoint bytes not included; source selection is based on collected path provenance and matching label metrics']}
    frames=load_diagnosis_splits()
    for si,seed in enumerate(SEEDS):
        manifest=ROOT/f'data/splits/split_manifest_seed{seed}.csv'
        d=pd.read_csv(manifest,dtype={'patient_id':str,'img_id':str})
        d.img_id=d.img_id.str.replace('\\','/',regex=False).str.rsplit('/',n=1).str[-1]
        if len(d)!=2298 or d.img_id.duplicated().any() or d.patient_id.isna().any():
            raise ValueError(f'Seed {seed}: invalid full manifest')
        if d.patient_id.nunique()!=1373 or d.split.value_counts().to_dict()!={'train':1838,'validation':460}:
            raise ValueError(f'Seed {seed}: unexpected patient/split counts')
        overlap=set(d.loc[d.split=='train','patient_id'])&set(d.loc[d.split=='validation','patient_id'])
        if overlap:raise ValueError(f'Seed {seed}: patient leakage')
        original=[ROOT/f'evidence/splits/seed{seed}/{m}.csv' for m in ('late_fusion','mtl_vanilla','metadata_mlp','resnet50','swin_t','efficientnet_b0')]
        hashes=[sha256(p) for p in original]
        if len(set(hashes))!=1 or sha256(manifest)!=hashes[0]:
            raise ValueError(f'Seed {seed}: raw manifest SHA-256 differs across original models')
        valid=d.loc[d.split=='validation'].sort_values('img_id').reset_index(drop=True)
        for model in MODELS:
            pred=frames[si][model]
            if not np.array_equal(pred.img_id,valid.img_id) or not np.array_equal(pred.patient_id,valid.patient_id):
                raise ValueError(f'Seed {seed}/{model}: manifest identity mismatch')
            if not np.array_equal(np.asarray(CLASSES)[pred.y_true],valid.diagnostic):
                raise ValueError(f'Seed {seed}/{model}: diagnosis label mismatch')
        for task in ['malignancy','agegroup']:
            pred=load_predictions('DMA',seed,task)
            reference=frames[si]['DMA']
            for col in ['img_id','patient_id']:
                if not np.array_equal(pred[col],reference[col]):raise ValueError('Auxiliary identity mismatch')
            if task=='malignancy' and not np.array_equal(pred.y_true,np.isin(reference.y_true,MALIGNANT).astype(int)):
                raise ValueError('Auxiliary malignancy truth does not match diagnosis mapping')
        for model in MODELS:
            history=pd.read_csv(ROOT/f'history/{model}_seed{seed}.csv')
            expected=['epoch','train_loss','val_loss','Accuracy','Balanced accuracy','Macro F1','Macro AUC']
            if history.columns.tolist()!=expected or history.epoch.tolist()!=list(range(1,31)):
                raise ValueError(f'History schema/epochs differ: {model}/{seed}')
            metric=point_metrics(frames[si][model])
            best=history.loc[history['Macro F1'].idxmax()]
            for old,new in [('Accuracy','accuracy'),('Balanced accuracy','balanced_accuracy'),('Macro F1','macro_f1')]:
                if abs(best[old]-metric[new])>1e-9:raise ValueError(f'Prediction/history mismatch {model}/{seed}/{new}')
        report['split_checks'].append({'seed':seed,'images':len(d),'patients':d.patient_id.nunique(),
              'train':1838,'validation':460,'overlapping_patients':0,
              'six_model_sha256_equal':True,'sha256':hashes[0]})
    report['status']='data integrity passed; historical training provenance limitations remain'
    return report

def check_checksums():
    path=ROOT/'checksums.sha256'
    count=0
    for line in path.read_text(encoding='utf-8').splitlines():
        expected,name=line.split('  ',1)
        candidate=ROOT/name
        if not candidate.resolve().is_relative_to(ROOT):raise ValueError('Unsafe checksum path')
        if sha256(candidate)!=expected:raise ValueError(f'Checksum mismatch: {name}')
        count+=1
    return count

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--skip-checksums',action='store_true')
    parser.add_argument('--write-report',action='store_true')
    args=parser.parse_args()
    report=verify()
    if not args.skip_checksums:print('Checksums verified:',check_checksums())
    if args.write_report:write_json(ROOT/'results/integrity_report.json',report)
    print(report['status'])

if __name__=='__main__':main()
