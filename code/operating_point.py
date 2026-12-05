#!/usr/bin/env python3
"""Exploratory validation operating points at specificity >=90% and >=95%.

Threshold selection and evaluation use the SAME validation predictions; these
are optimistic descriptive operating points, not calibrated held-out results.
"""
import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score
from analysis_common import *

def score_set(model,seed,target):
    task='malignancy' if model=='DMA_malignancy' else 'diagnosis'
    frame=load_predictions('DMA' if model=='DMA_malignancy' else model,seed,task)
    if task=='malignancy':
        y=frame.y_true.to_numpy();score=frame.prob_malignant.to_numpy()
    elif target=='malignant':
        y=np.isin(frame.y_true.to_numpy(),MALIGNANT).astype(int)
        score=frame[[f'prob_{CLASSES[i]}' for i in MALIGNANT]].sum(1).to_numpy()
    else:
        y=(frame.y_true.to_numpy()==CLASSES.index(target)).astype(int)
        score=frame[f'prob_{target}'].to_numpy()
    return y,score

def select_point(y,score,target_specificity):
    fpr,tpr,threshold=roc_curve(y,score,drop_intermediate=False)
    eligible=np.flatnonzero(fpr<=1-target_specificity+1e-12)
    # Maximize sensitivity within the empirical specificity constraint.
    # ROC order breaks ties toward lower FPR (then higher threshold).
    index=eligible[np.argmax(tpr[eligible])]
    chosen=float(threshold[index])
    prediction=score>=chosen
    tp=int(np.sum((y==1)&prediction));fn=int(np.sum((y==1)&~prediction))
    tn=int(np.sum((y==0)&~prediction));fp=int(np.sum((y==0)&prediction))
    return {'threshold':chosen,'sensitivity':tp/(tp+fn),'specificity':tn/(tn+fp),
            'tp':tp,'fn':fn,'tn':tn,'fp':fp,'positive_images':tp+fn,'negative_images':tn+fp,
            'auc':roc_auc_score(y,score)}

def main():
    arguments(__doc__,boot=False).parse_args()
    rows=[]
    for model in MODELS+('DMA_malignancy',):
        for target in (('malignant',) if model=='DMA_malignancy' else ('MEL','SCC','malignant')):
            for seed in SEEDS:
                y,score=score_set(model,seed,target)
                for specificity in [.90,.95]:
                    point=select_point(y,score,specificity)
                    rows.append({'model':model,'target':target,'scope':f'seed{seed}',
                                 'target_specificity':specificity,**point,
                                 'threshold_rule':'score >= threshold; highest sensitivity with empirical specificity >= target',
                                 'evaluation':'exploratory_same_validation_threshold_selection_and_evaluation'})
    per=pd.DataFrame(rows)
    aggregate=[]
    for (model,target,specificity),group in per.groupby(['model','target','target_specificity'],sort=False):
        row={'model':model,'target':target,'scope':'mean_of_three_splits','target_specificity':specificity,
             'threshold_rule':'separate threshold selected within each split; thresholds not averaged for deployment',
             'evaluation':'exploratory_same_validation_threshold_selection_and_evaluation'}
        for key in ['sensitivity','specificity','auc']:
            row[key]=group[key].mean();row[key+'_sd']=group[key].std(ddof=1)
        aggregate.append(row)
    save_table('table7_operating_point.csv',rows+aggregate)
    write_json(ROOT/'results/operating_point_protocol.json',{
        'approved_targets':[.90,.95],'evaluation':'exploratory on validation only',
        'selection':'maximize empirical sensitivity with specificity >= target; ties toward higher specificity',
        'no_independent_calibration':True,'no_external_test':True,
        'targets':{'MEL':'melanoma one-vs-rest','SCC':'squamous cell carcinoma one-vs-rest',
                   'malignant':'BCC+MEL+SCC vs ACK+NEV+SEK'},
        'uncertainty':'SD across three splits is descriptive, not a confidence interval; no threshold portability claimed'})
    print(ROOT/'results/table7_operating_point.csv')

if __name__=='__main__':main()
