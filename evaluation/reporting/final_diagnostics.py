"""Post-hoc diagnostics of saved forecasts; never changes official evaluation.

Regimes use training-only terciles of the available five-session mean range.
These exploratory comparisons do not establish causality or replace the
prespecified primary test. No retraining, re-selection or bootstrap search.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from evaluation.bootstrap import block_indices
from evaluation.final import load_freeze, verify_hashes
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/final_2026/diagnostics'

def main():
    load_freeze(ROOT)
    official=json.loads((ROOT/'results/final_2026/summary.json').read_text())
    verify_hashes(ROOT/'results/final_2026',official['outputs'])
    OUT.mkdir(parents=True,exist_ok=True)
    periods={}; summaries=[]; increments=[]; regimes=[]; years=[]
    train=pd.read_csv(ROOT/'data/features_14.csv')
    cuts=train.loc[train.split=='train','range_mean_5'].quantile([1/3,2/3]).tolist()
    for name,folder in [('development','results/predictions'),('final','results/final_2026')]:
        m=pd.read_csv(ROOT/folder/'models.csv',dtype={'feature_set':str},parse_dates=['target_date'])
        b=pd.read_csv(ROOT/folder/'baselines.csv',parse_dates=['target_date'])
        a=m[(m.split==name)&(m.model=='mlp')&(m.feature_set=='14')].sort_values('target_date')
        ref=b[(b.split==name)&(b.model=='baseline_mean5')].sort_values('target_date')
        assert a.target_date.tolist()==ref.target_date.tolist()
        j=a.merge(ref,on='target_date',suffixes=('_m','_b'),validate='one_to_one')
        assert np.allclose(j.y_true_m,j.y_true_b,rtol=0,atol=1e-8)
        f=pd.read_csv(ROOT/('data/features_14.csv' if name=='development' else 'data/final_2026/features_14.csv'),parse_dates=['target_date'])
        j=j.merge(f,on='target_date',validate='one_to_one')
        j['gain']=abs(j.y_pred_b-j.y_true_b)-abs(j.y_pred_m-j.y_true_m)
        periods[name]=j;g=j.gain.to_numpy();rng=np.random.default_rng(441)
        boot=np.array([g[block_indices(len(g),20,rng)].mean() for _ in range(2000)])
        low,high=np.quantile(boot,[.025,.975])
        summaries.append(dict(split=name,n=len(j),gain_bps=g.mean(),gain_ci_low=low,gain_ci_high=high,
             bootstrap_se=boot.std(ddof=1),daily_gain_sd=g.std(ddof=1),daily_win_fraction=(g>0).mean(),
             target_mean_bps=j.target_bps.mean(),target_sd_bps=j.target_bps.std(),target_p95_bps=j.target_bps.quantile(.95),
             vix_mean=j.vix_close.mean(),vix_sd=j.vix_close.std()))
        maes={fs:np.abs(v.y_true-v.y_pred).mean() for fs,v in m[(m.split==name)&(m.model=='mlp')].groupby('feature_set')}
        base=np.abs(j.y_true_b-j.y_pred_b).mean()
        inc=[base-maes['7'],maes['7']-maes['13'],maes['13']-maes['14']]
        assert abs(sum(inc)-g.mean())<1e-10
        increments.extend(dict(split=name,component=k,gain_bps=v) for k,v in zip(['baseline_to_MLP7','MLP7_to_MLP13','MLP13_to_MLP14'],inc))
        j['regime']=pd.cut(j.range_mean_5,[-np.inf,*cuts,np.inf],labels=['low','medium','high'])
        for key,v in j.groupby('regime',observed=True):
            regimes.append(dict(split=name,regime=str(key),n=len(v),share=len(v)/len(j),gain_bps=v.gain.mean(),
                baseline_mae=np.abs(v.y_pred_b-v.target_bps).mean(),model_mae=np.abs(v.y_pred_m-v.target_bps).mean()))
        for year,v in j.groupby(j.target_date.dt.year):
            years.append(dict(year=int(year),n=len(v),gain_bps=v.gain.mean(),baseline_mae=np.abs(v.y_pred_b-v.target_bps).mean(),model_mae=np.abs(v.y_pred_m-v.target_bps).mean()))
    r=pd.DataFrame(regimes).pivot(index='regime',columns='split')
    wd,wf=r['share']['development'],r['share']['final'];gd,gf=r['gain_bps']['development'],r['gain_bps']['final']
    mix=float(((wf-wd)*(gf+gd)/2).sum());within=float(((wf+wd)/2*(gf-gd)).sum())
    change=periods['final'].gain.mean()-periods['development'].gain.mean()
    assert abs(mix+within-change)<1e-10
    rng=np.random.default_rng(441);dev=periods['development'].gain.to_numpy();fin=periods['final'].gain.to_numpy()
    # Resample each period independently, preserving within-period blocks.
    bootchange=np.array([fin[block_indices(len(fin),20,rng)].mean()-dev[block_indices(len(dev),20,rng)].mean() for _ in range(2000)])
    summary={'status':'post-hoc exploratory diagnostics; official decision unchanged',
      'gain_definition':'MAE(baseline_mean5) minus MAE(MLP14); positive favors MLP',
      'regime_variable':'available range_mean_5 on feature_date',
      'regime_cuts_bps':list(np.array(cuts)*10000),
      'regime_cut_source':'terciles of training period only',
      'gain_change_final_minus_development_bps':float(change),
      'descriptive_gain_change_ci':np.quantile(bootchange,[.025,.975]).tolist(),
      'arithmetic_composition_component_bps':mix,'arithmetic_within_regime_component_bps':within,
      'decomposition_formula':'mix=sum((w_final-w_dev)*(g_final+g_dev)/2); within=sum((w_final+w_dev)/2*(g_final-g_dev))',
      'caution':'Regime definitions and diagnostics chosen after final scoring. Decomposition is arithmetic, not causal. Cross-period interval assumes independent periods. No multiplicity correction.'}
    for name,rows in [('periods',summaries),('feature_increments',increments),('regimes',regimes),('years',years)]:
        pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    plot(pd.DataFrame(summaries),pd.DataFrame(regimes))
    load_freeze(ROOT);verify_hashes(ROOT/'results/final_2026',official['outputs'])
    print(json.dumps(summary,indent=2))

def plot(s,r):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,3,figsize=(14,4.6),layout='constrained')
    colors={'development':'#4c78a8','final':'#e08b35'}
    ax[0].axvline(0,color='#888',ls='--')
    for pos,row in enumerate(s.itertuples()):
        ax[0].errorbar(row.gain_bps,pos,xerr=[[row.gain_bps-row.gain_ci_low],[row.gain_ci_high-row.gain_bps]],fmt='o',capsize=6,color=colors[row.split])
    ax[0].set(yticks=[0,1],yticklabels=['Development','2026 final'],xlabel='MAE reduction vs baseline (bps)',ylim=(-.6,1.6),title='Smaller gain; similar uncertainty')
    order=['low','medium','high'];xs=np.arange(3)
    for name,offset in [('development',-.18),('final',.18)]:
        g=r[r.split==name].set_index('regime').loc[order]
        ax[1].bar(xs+offset,g.share*100,width=.36,label=name,color=colors[name])
        ax[2].bar(xs+offset,g.gain_bps,width=.36,label=name,color=colors[name])
    ax[1].set(xticks=xs,xticklabels=order,ylabel='Share of eligible sessions (%)',title='Fewer high-volatility sessions')
    ax[2].axhline(0,color='#888',lw=.8)
    ax[2].set(xticks=xs,xticklabels=order,ylabel='Mean MAE reduction (bps)',title='High-volatility gain persists')
    ax[1].legend(frameon=False)
    for a in ax:a.spines[['top','right']].set_visible(False)
    fig.suptitle('Exploratory diagnosis | regimes use training-only thresholds | no causal claim',fontsize=12)
    fig.savefig(OUT/'diagnosis.png',dpi=160);plt.close(fig)

if __name__=='__main__':main()
