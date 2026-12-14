"""Render the already-scored final outputs. Does not run inference or tests."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/final_2026'


def main():
    summary=json.loads((OUT/'summary.json').read_text())
    c=pd.read_csv(OUT/'comparison.csv',dtype={'feature_set':str})
    q=pd.read_csv(OUT/'quarters.csv',dtype={'feature_set':str})
    p=pd.read_csv(OUT/'paired_intervals.csv')
    r=summary['primary_comparison']
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    fig.suptitle('Frozen 2026 holdout: 209 sessions | Primary MLP [14] unchanged',fontsize=15)
    chosen=c[(c.feature_set=='14')|c.model.isin(['baseline_mean5','har','har_log','har_vix'])].sort_values('mae',ascending=False)
    labels=[m if fs=='none' else f'{m} [{fs}]' for m,fs in zip(chosen.model,chosen.feature_set)]
    colors=['#ba5d27' if m=='mlp' else '#64748b' for m in chosen.model]
    axes[0,0].barh(labels,chosen.mae,color=colors)
    for y,v in enumerate(chosen.mae): axes[0,0].text(v+.2,y,f'{v:.2f}',va='center',fontsize=9)
    axes[0,0].set(xlabel='MAE (bps); lower is better',xlim=(0,39),title='14-feature models and references (descriptive)')
    ax=axes[0,1]
    ax.axvline(0,color='#64748b',ls='--')
    ax.errorbar(r['diff'],0,xerr=[[r['diff']-r['ci_low']],[r['ci_high']-r['diff']]],
                fmt='o',capsize=8,color='#ba5d27',linewidth=3,markersize=9)
    ax.set(xlim=(-7,2),ylim=(-1,1),yticks=[],xlabel='MAE difference: MLP [14] minus baseline (bps)',
           title='Primary 95% moving-block bootstrap interval')
    ax.text(-6.7,.55,f"Difference: {r['diff']:.2f} bps\n95% CI: [{r['ci_low']:.2f}, {r['ci_high']:.2f}]",fontsize=12)
    ax.text(-6.7,-.7,'7.30% lower MAE, but CI crosses zero.\nPrespecified success criterion: NOT MET.',fontsize=11,color='#8c391a')
    ax=axes[1,0]
    quarter_labels=['Q1','Q2','Q3','Oct only']
    for model,fs,color,offset in [('baseline_mean5','none','#64748b',-.18),('mlp','14','#ba5d27',.18)]:
        s=q[(q.model==model)&(q.feature_set==fs)].sort_values('quarter')
        ax.bar(np.arange(4)+offset,s.mae,width=.36,color=color,label=model if fs=='none' else 'MLP [14]')
    ax.set(xticks=np.arange(4),xticklabels=quarter_labels,ylabel='MAE (bps)',title='Performance by quarter (Q4 is partial)')
    ax.legend(frameon=False)
    ax=axes[1,1]
    increments=p[(p.comparison=='feature_set')&p.a.str.endswith('[14]')].copy()
    positions=np.arange(len(increments))
    ax.axvline(0,color='#64748b',ls='--')
    ax.errorbar(increments['diff'],positions,
        xerr=np.vstack([increments['diff']-increments.ci_low,increments.ci_high-increments['diff']]),
        fmt='o',capsize=5,color='#64748b')
    ax.set(yticks=positions,yticklabels=increments.a.str.replace(' [14]','',regex=False),
        xlabel='MAE difference: 14 minus 13 features (bps)',title='VIX increment: all descriptive CIs cross zero')
    for ax in axes.flat:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='x',alpha=.12)
        ax.set_axisbelow(True)
    fig.savefig(OUT/'overview.png',dpi=160)
    plt.close(fig)


if __name__=='__main__': main()
