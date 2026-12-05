#!/usr/bin/env python3
"""Create Figures 2-6 as 300-dpi PNG and vector PDF from verified results."""
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.metrics import roc_curve
from analysis_common import *
from operating_point import score_set

COLORS={'D':'#3076A6','D8':'#CF8D31','DMA':'#3C8A6E','DMA_malignancy':'#8C5FA6'}
DISPLAY={'D':'D','D8':'D8','DMA':'D+M+A','DMA_malignancy':'D+M+A malignancy head'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
                     'axes.spines.right':False,'pdf.fonttype':42,'savefig.facecolor':'white'})

def finish(fig,number):
    out=ROOT/'results/figures';out.mkdir(parents=True,exist_ok=True)
    fig.savefig(out/f'figure{number}.png',dpi=300,bbox_inches='tight')
    fig.savefig(out/f'figure{number}.pdf',bbox_inches='tight')
    plt.close(fig)

def figure2():
    fig,ax=plt.subplots(figsize=(9.4,5.8));ax.set_xlim(0,10);ax.set_ylim(0,7);ax.axis('off')
    def box(x,y,w,h,text,color='#E8EFF4'):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.08',facecolor=color,edgecolor='#6B7886',linewidth=.8))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=9,linespacing=1.4)
    def arrow(x1,y1,x2,y2):
        ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=11,color='#657383',linewidth=1))
    box(2.3,5.8,5.4,.75,'PAD-UFES-20: 2,298 images / 1,373 patients\nClinical images + clinical metadata')
    box(2.3,4.45,5.4,.85,'Three locked patient-group splits: seeds 42 / 123 / 2026\nPer split: 1,838 train + 460 validation; no patient overlap')
    arrow(5,5.8,5,5.35)
    for x,name,body in [(0.25,'D','Image + recorded metadata\nSingle diagnosis task'),(3.65,'D8','Image + 8 metadata fields\nSingle diagnosis task'),(7.05,'D+M+A','Image + task-safe metadata\nDiagnosis / malignancy\nAge group')]:
        box(x,2.55,2.7,1.05,name+'\n'+body,'#EDF4F1' if name=='D+M+A' else '#EFF3F6')
        arrow(5,4.45,x+1.35,3.68)
        arrow(x+1.35,2.55,5,1.88)
    box(2.3,1.05,5.4,.75,'Diagnosis-selected validation predictions\nSame images, patients and diagnosis labels within each split')
    arrow(5,1.05,5,.66)
    ax.text(5,.35,'Patient-cluster bootstrap + paired permutation comparisons\nValidation estimates; no independent external test',ha='center',va='center',fontsize=9)
    finish(fig,2)

def figure3():
    aggregate=pd.read_csv(ROOT/'results/table4_aggregate.csv').set_index('model')
    per=pd.read_csv(ROOT/'results/diagnosis_per_seed.csv')
    fig,ax=plt.subplots(figsize=(6.6,4.2))
    for i,model in enumerate(MODELS):
        row=aggregate.loc[model]
        ax.bar(i,row.macro_f1_mean,width=.57,color=COLORS[model],alpha=.85)
        ax.vlines(i,row.macro_f1_mean-row.macro_f1_sd,row.macro_f1_mean+row.macro_f1_sd,color='black',linewidth=1.3)
        ax.hlines([row.macro_f1_mean-row.macro_f1_sd,row.macro_f1_mean+row.macro_f1_sd],i-.07,i+.07,color='black',linewidth=1)
        vals=per.loc[per.model==model,'macro_f1'].to_numpy()
        ax.scatter(i+np.linspace(-.12,.12,3),vals,c='white',edgecolors='black',s=27,zorder=4)
        ax.text(i,row.macro_f1_mean+.055,f'{row.macro_f1_mean:.3f}',ha='center',fontsize=10)
    ax.set_xticks(range(3),[DISPLAY[m] for m in MODELS]);ax.set_ylabel('Macro-F1');ax.set_ylim(0,.9)
    ax.set_title('Diagnosis performance across three patient-group splits')
    ax.text(.5,-.17,'Bars: mean; black whiskers: sample SD; dots: individual splits',ha='center',transform=ax.transAxes,fontsize=8)
    fig.tight_layout();finish(fig,3)

def class_figure(number,key,title):
    table=pd.read_csv(ROOT/'results/table6_class_level.csv')
    fig,ax=plt.subplots(figsize=(9.1,4.5))
    x=np.arange(6)
    for mi,model in enumerate(MODELS):
        d=table[table.model==model].set_index('class').loc[list(CLASSES)]
        positions=x+(mi-1)*.23
        ax.vlines(positions,d[f'{key}_ci_low'],d[f'{key}_ci_high'],color=COLORS[model],linewidth=1.5)
        ax.scatter(positions,d[f'{key}_mean'],color=COLORS[model],s=28,label=DISPLAY[model],zorder=3)
    ax.set_xticks(x,CLASSES);ax.set_ylim(-.02,1.04);ax.set_ylabel('Class F1' if key=='f1' else 'Sensitivity (recall)')
    ax.set_title(title);ax.legend(frameon=False,ncol=3,loc='lower right')
    ax.grid(axis='y',color='#E2E6EA',linewidth=.6)
    ax.text(.5,-.16,'Points: mean across three splits; intervals: 95% patient-cluster bootstrap CI\nMEL has only 10-11 positive images per split; intervals reflect substantial uncertainty.',
            ha='center',transform=ax.transAxes,fontsize=8)
    fig.tight_layout();finish(fig,number)

def figure6():
    fig,axes=plt.subplots(1,3,figsize=(11.8,4.25),sharex=True,sharey=True)
    grid=np.linspace(0,.20,401)
    points=pd.read_csv(ROOT/'results/table7_operating_point.csv')
    for ax,target in zip(axes,['MEL','SCC','malignant']):
        models=MODELS+('DMA_malignancy',) if target=='malignant' else MODELS
        for model in models:
            curves=[]
            for seed in SEEDS:
                y,score=score_set(model,seed,target)
                fpr,tpr,_=roc_curve(y,score,drop_intermediate=False)
                # Empirical attainable envelope: no interpolation between thresholds.
                curves.append(np.array([np.max(tpr[fpr<=g+1e-12]) for g in grid]))
            curves=np.asarray(curves)
            ax.step(grid,curves.mean(0),where='post',color=COLORS[model],label=DISPLAY[model],linewidth=1.4)
            # Symbols use separately selected split thresholds at the exact target.
            d=points[(points.model==model)&(points.target==target)&(points.scope=='mean_of_three_splits')]
            ax.scatter(1-d.target_specificity,d.sensitivity,color=COLORS[model],s=19,zorder=5)
        for fpr in [.05,.10]:ax.axvline(fpr,color='#BAC2CA',linestyle=':',linewidth=.9)
        ax.set_title({'MEL':'Melanoma vs rest','SCC':'SCC vs rest','malignant':'Malignant vs benign'}[target])
        ax.set_xlim(0,.2);ax.set_ylim(0,1.02);ax.set_xlabel('False-positive rate (1 - specificity)')
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Sensitivity')
    handles,labels=axes[2].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.035),ncol=4,frameon=False,fontsize=8)
    fig.suptitle('Exploratory validation operating curves',fontsize=11,y=1.02)
    fig.text(.5,-.09,'Thresholds selected and evaluated on the same validation split; curves average three splits.\nSymbols: specificity targets 90% and 95%. Results are descriptive and optimistic; no independent calibration/test.',ha='center',fontsize=8)
    fig.tight_layout();finish(fig,6)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--figures',type=int,nargs='+',default=[2,3,4,5,6],choices=[2,3,4,5,6])
    args=p.parse_args()
    for number in args.figures:
        if number==2:figure2()
        elif number==3:figure3()
        elif number==4:class_figure(4,'f1','Diagnosis F1 by class')
        elif number==5:class_figure(5,'recall','Diagnosis sensitivity by class')
        else:figure6()
        print('Figure',number,'saved as PNG and PDF')

if __name__=='__main__':main()
