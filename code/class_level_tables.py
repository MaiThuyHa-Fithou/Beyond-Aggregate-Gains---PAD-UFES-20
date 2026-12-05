#!/usr/bin/env python3
"""Generate Tables 4, 6, 8 and A1 from the supplied validation predictions."""
import numpy as np
from analysis_common import *

def main():
    args = arguments(__doc__).parse_args()
    if args.boot < 100:
        raise ValueError('Use at least 100 bootstrap replicates; full run uses 10000')
    frames = load_diagnosis_splits()
    replicates = diagnosis_bootstrap(args.boot)
    boot_metrics = cm_metrics(replicates)
    table4, table6, tableA1, seed_rows = [], [], [], []
    for mi, model in enumerate(MODELS):
        per = [point_metrics(split[model]) for split in frames]
        row = {'model': model, 'n_splits': 3, 'validation_rows_per_split': 460}
        for key in ['accuracy', 'balanced_accuracy', 'macro_f1', 'macro_auc']:
            values = [x[key] for x in per]
            row[f'{key}_mean'] = np.mean(values); row[f'{key}_sd'] = np.std(values, ddof=1)
            if key != 'macro_auc':
                low, high = confidence(boot_metrics[key][:, :, mi].mean(axis=0))
                row[f'{key}_ci_low'], row[f'{key}_ci_high'] = low, high
        row['evaluation'] = 'repeated patient-group validation; selected on validation'
        table4.append(row)
        per_class = []
        for si, seed in enumerate(SEEDS):
            d = frames[si][model]
            metrics = cm_metrics(cm_for(d, 6)); per_class.append(metrics)
            seed_rows.append({'model': model, 'seed': seed, **{k: per[si][k] for k in ['accuracy','balanced_accuracy','macro_f1','macro_auc','rows','patients']}})
            for ci, label in enumerate(CLASSES):
                class_row = {'model': model, 'seed': seed, 'class': label, 'support': int(metrics['support'][ci])}
                for key in ['precision', 'recall', 'specificity', 'f1']:
                    low, high = confidence(boot_metrics[key][si, :, mi, ci])
                    class_row[key] = metrics[key][ci]
                    class_row[f'{key}_ci_low'], class_row[f'{key}_ci_high'] = low, high
                    class_row[f'{key}_valid_bootstrap_replicates'] = int(np.isfinite(boot_metrics[key][si, :, mi, ci]).sum())
                for key in ['tp','fn','fp','tn']:
                    class_row[key] = int(metrics[key][ci])
                class_row['auc_ovr'] = per[si]['class_auc'][ci]
                tableA1.append(class_row)
        for ci, label in enumerate(CLASSES):
            row = {'model': model, 'class': label, 'support_mean': np.mean([m['support'][ci] for m in per_class]),
                   'support_total_repeated_observations': int(sum(m['support'][ci] for m in per_class))}
            for key in ['precision', 'recall', 'specificity', 'f1']:
                values = [m[key][ci] for m in per_class]
                row[f'{key}_mean'], row[f'{key}_sd'] = np.mean(values), np.std(values, ddof=1)
                pooled = np.nanmean(boot_metrics[key][:, :, mi, ci], axis=0)
                row[f'{key}_ci_low'], row[f'{key}_ci_high'] = confidence(pooled)
            table6.append(row)
    table8, auxiliary_seed = [], []
    for ti, task in enumerate(['malignancy','agegroup']):
        per = []
        reps = []
        for si, seed in enumerate(SEEDS):
            d = load_predictions('DMA', seed, task); k = len(TASK_CLASSES[task])
            metrics = point_metrics(d, task); cm = cm_for(d, k); derived = cm_metrics(cm)
            row = {'model': 'DMA', 'task': task, 'seed': seed, **{k: metrics[k] for k in ['rows','patients','accuracy','balanced_accuracy','macro_f1','macro_auc']}}
            if task == 'malignancy':
                row['malignant_sensitivity'] = derived['recall'][1]
                row['benign_specificity'] = derived['specificity'][1]
            auxiliary_seed.append(row); per.append(row)
            _, matrix = group_cms(d, k)
            n = len(matrix); rng = np.random.default_rng(BOOT_SEED+100+10*ti+si)
            rep = np.empty((args.boot,k,k))
            for start in range(0,args.boot,256):
                stop=min(start+256,args.boot)
                weights=rng.multinomial(n,np.full(n,1/n),size=stop-start).astype(float)
                rep[start:stop]=(weights@matrix).reshape(-1,k,k)
            reps.append(cm_metrics(rep))
        row = {'model':'DMA','task':task,'n_splits':3,'valid_rows_per_split':','.join(str(x['rows']) for x in per)}
        for key in ['accuracy','balanced_accuracy','macro_f1','macro_auc']:
            row[f'{key}_mean'],row[f'{key}_sd']=np.mean([x[key] for x in per]),np.std([x[key] for x in per],ddof=1)
            if key!='macro_auc':
                row[f'{key}_ci_low'],row[f'{key}_ci_high']=confidence(np.mean([x[key] for x in reps],axis=0))
        if task=='malignancy':
            for key,base,index in [('malignant_sensitivity','recall',1),('benign_specificity','specificity',1)]:
                row[f'{key}_mean'],row[f'{key}_sd']=np.mean([x[key] for x in per]),np.std([x[key] for x in per],ddof=1)
                row[f'{key}_ci_low'],row[f'{key}_ci_high']=confidence(np.mean([x[base][:,index] for x in reps],axis=0))
        row['selection']='same diagnosis-selected checkpoint; no head-specific epoch reselection'
        table8.append(row)
    for name,rows in [('table4_aggregate.csv',table4),('table6_class_level.csv',table6),
                      ('table8_auxiliary_heads.csv',table8),('tableA1_per_split_class.csv',tableA1),
                      ('diagnosis_per_seed.csv',seed_rows),('auxiliary_per_seed.csv',auxiliary_seed)]:
        print(save_table(name,rows))

if __name__=='__main__': main()
