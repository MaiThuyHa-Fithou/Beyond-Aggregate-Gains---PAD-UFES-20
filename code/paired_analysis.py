#!/usr/bin/env python3
"""Numeric Table 5 wrapper around the unchanged previously delivered analysis.

Uses the original explicit-list bootstrap, permutations and RNG order. Holm
over the three supplied comparisons is reported as an exploratory family;
it does not reproduce the manuscript's original 12-comparison correction.
"""
import json
import numpy as np
from analysis_common import *
import paired_analysis_original as legacy

OUTCOMES = ('Macro-F1','Balanced Accuracy','Accuracy','SCC sensitivity','MEL sensitivity','Malignant sensitivity')

def main():
    parser=arguments(__doc__)
    parser.add_argument('--perm',type=int,default=10000)
    parser.add_argument('--spec',type=Path,default=ROOT/'code/spec.json')
    args=parser.parse_args()
    if min(args.boot,args.perm)<100:
        raise ValueError('At least 100 replicates required; full analysis uses 10000')
    spec=json.loads(args.spec.read_text(encoding='utf-8-sig'))
    canonical={'D':'D','D8':'D8','D+M+A':'DMA','DMA':'DMA'}
    comparisons=[(canonical[a],canonical[b]) for a,b in spec['comparisons']]
    # Refuse a spec that points to files other than the verified canonical set.
    for label,by_seed in spec['models'].items():
        for seed,path in by_seed.items():
            if (ROOT/path).resolve()!=prediction_path(canonical[label],int(seed)).resolve():
                raise ValueError('Spec does not reference the canonical prediction files')
    load_diagnosis_splits()
    legacy_models={model:{str(seed):str(prediction_path(model,seed)) for seed in SEEDS} for model in MODELS}
    rows,primary=[] ,[]
    for a,b in comparisons:
        print('Running original paired analysis:',a,'minus',b,flush=True)
        result=legacy.run(legacy_models,a,b,[str(s) for s in SEEDS],args.boot,args.perm,False)
        observed=result['per_split_obs']; pooled=result['pooled_obs']
        pooled_ci=np.stack([result['pooled_lo'],result['pooled_hi']])
        image_ci=np.stack([result['img_lo'],result['img_hi']]); p=result['p']
        primary.append({'comparison':f'{a} minus {b}','p':p})
        for oi,outcome in enumerate(OUTCOMES):
            for si,seed in enumerate(SEEDS):
                low,high=result['split_ci'][si][:,oi]
                rows.append({'comparison':f'{a} minus {b}','outcome':outcome,'scope':f'seed{seed}',
                             'estimate':observed[si,oi],'ci_low':low,'ci_high':high,
                             'bootstrap_repetitions':args.boot,'resampling':'patient-cluster'})
            rows.append({'comparison':f'{a} minus {b}','outcome':outcome,'scope':'mean_of_three_splits',
                         'estimate':pooled[oi],'ci_low':pooled_ci[0,oi],'ci_high':pooled_ci[1,oi],
                         'image_boot_ci_low':image_ci[0,oi],'image_boot_ci_high':image_ci[1,oi],
                         'bootstrap_repetitions':args.boot,'resampling':'patient-cluster',
                         'permutation_p':p if oi==0 else np.nan})
        print(a,'minus',b,'Macro-F1 delta',pooled[0],'CI',pooled_ci[:,0],'p',p,flush=True)
    adjusted=holm([r['p'] for r in primary])
    for r,q in zip(primary,adjusted):r['holm_p']=q
    by_name={r['comparison']:r for r in primary}
    for r in rows:
        if r['scope']=='mean_of_three_splits' and r['outcome']=='Macro-F1':
            r['holm_p']=by_name[r['comparison']]['holm_p']
            r['holm_family_size']=len(primary)
            r['holm_scope']='exploratory three supplied comparisons; not original 12-comparison family'
    save_table('table5_extended.csv',rows)
    write_json(ROOT/'results/paired_analysis_protocol.json',{
        'bootstrap_repetitions':args.boot,'permutation_repetitions':args.perm,
        'bootstrap_seed':BOOT_SEED,'permutation_seed':PERM_SEED,
        'aggregation':'equal average of fixed split-specific metrics; no concatenation of repeated observations',
        'cluster':'patient_id within each split; same multiplicities for both models',
        'permutation':'swap both model predictions jointly for all images of a patient within each split',
        'primary_tests':primary,'holm_family':'exploratory correction across the three supplied Macro-F1 comparisons only',
        'original_12_comparison_holm':'not reconstructable: predictions/p-values for the other baseline comparisons were not supplied',
        'inference_scope':'conditional repeated validation; selected checkpoints and overlapping splits are not independent external tests',
        'implementation':'unchanged paired_analysis_original.py explicit-list bootstrap and RNG order',
        'original_script_sha256':sha256(ROOT/'code/paired_analysis_original.py')})

if __name__=='__main__':main()
