"""Verify the shared files and reproduce frozen predictions without network access.

python reproduce.py                 # hashes, data, saved models, scores and intervals
python reproduce.py --files-only    # Python standard library only
python reproduce.py --retune --output my_rerun  # optional full 876-candidate search
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def read(p): return json.loads(p.read_text())


def verify_files():
    manifest=read(ROOT/'MANIFEST.json')
    for name,expected in manifest['files'].items():
        file=ROOT/name
        if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest()!=expected:
            raise ValueError(f'File missing or changed: {name}')
    print(f'File hashes: PASS ({len(manifest["files"])} files)',flush=True)


def verify_results():
    import numpy as np
    import pandas as pd
    from training.models import BaseRangeModel
    from evaluation.baselines import build
    from evaluation.bootstrap import paired_mae_diff
    from evaluation.metrics import all_metrics
    protocol=read(ROOT/'data/protocol.json')
    selected=read(ROOT/'config/selection.json')
    saved=pd.read_csv(ROOT/'results/test_predictions.csv',dtype={'feature_set':str})
    frames={}
    max_error=0.
    for fs,cols in protocol['feature_sets'].items():
        f=pd.read_csv(ROOT/f'data/features_{fs}.csv')
        assert f.groupby('split').size().to_dict()=={'test':209,'train':4720,'validation':502}
        assert (f.feature_date < f.target_date).all() and not f.target_date.duplicated().any()
        assert f.target_date.is_monotonic_increasing
        assert f.loc[f.split=='train','target_date'].max() < '2024-01-01'
        assert f.loc[f.split=='validation','target_date'].between('2024-01-01','2025-12-31').all()
        assert f.loc[f.split=='test','target_date'].between('2026-01-01','2026-10-30').all()
        assert np.isfinite(f[cols+['target_bps']]).all().all()
        frames[fs]=f
        if fs!='14': continue
        assert f.loc[f.split=='test','target_date'].iloc[0]=='2026-01-02'
        assert f.loc[f.split=='test','target_date'].iloc[-1]=='2026-10-30'
    for fs in ['7','13']:
        pd.testing.assert_frame_equal(frames[fs][['feature_date','target_date','split','target_bps']],frames['14'][['feature_date','target_date','split','target_bps']])
    for e in selected['models']:
        m,fs=e['model'],e['feature_set']
        cols=protocol['feature_sets'][fs]
        f=frames[fs]; test=f[f.split=='test']
        model=BaseRangeModel.load(ROOT/f'models/{m}_{fs}')
        y=model.predict(test[cols].to_numpy(float))
        g=saved[(saved.model==m)&(saved.feature_set==fs)].sort_values('target_date')
        assert test.target_date.tolist()==g.target_date.tolist()
        np.testing.assert_allclose(test.target_bps,g.y_true,rtol=0,atol=1e-8)
        np.testing.assert_allclose(y,g.y_pred,rtol=0,atol=1e-6)
        max_error=max(max_error,float(np.max(np.abs(y-g.y_pred.to_numpy()))))
        if model.preprocessor is not None:
            assert model.preprocessor.scaler.n_samples_seen_==4720
        va=f[f.split=='validation']
        np.testing.assert_allclose(all_metrics(va.target_bps,model.predict(va[cols].to_numpy(float)))['mae'],e['validation']['mae'],rtol=0,atol=1e-6)
    baseline,_=build(frames['14'])
    for m,g in baseline[baseline.split=='test'].groupby('model'):
        expected=saved[saved.model==m].sort_values('target_date')
        np.testing.assert_allclose(g.sort_values('target_date').y_pred,expected.y_pred,rtol=0,atol=1e-6)
    expected_metrics=pd.read_csv(ROOT/'results/test_metrics.csv',dtype={'feature_set':str})
    for row in expected_metrics.itertuples():
        g=saved[(saved.model==row.model)&(saved.feature_set==row.feature_set)]
        for k,value in all_metrics(g.y_true,g.y_pred).items():
            np.testing.assert_allclose(value,getattr(row,k),rtol=0,atol=1e-9)
    primary=min(selected['models'],key=lambda e:e['validation']['mae'])
    assert (primary['model'],primary['feature_set'])==('mlp','14')
    a=saved[(saved.model=='mlp')&(saved.feature_set=='14')].sort_values('target_date')
    b=saved[saved.model=='baseline_mean5'].sort_values('target_date')
    result=paired_mae_diff(a.y_true,a.y_pred,b.y_pred)
    expected=read(ROOT/'results/summary.json')['primary_comparison']
    for k in ['mae_a','mae_b','diff','ci_low','ci_high','rel_improvement']:
        np.testing.assert_allclose(result[k],expected[k],rtol=0,atol=1e-9)
    print(json.dumps({'data_splits':'PASS','saved_models':12,'reference_forecasts':8,'validation_selection':'MLP [14]','test_sessions':209,'test_prediction_max_abs_error_bps':max_error,'point_metrics_and_primary_interval':'PASS'},indent=2))


def retune(output,smoke=False):
    import pandas as pd
    from training.search import build_search_grid,tune_and_select
    out=Path(output).resolve()
    if out==ROOT or out.is_relative_to(ROOT/'models'):
        raise ValueError('Choose a separate output directory')
    out.mkdir(parents=True,exist_ok=False)
    protocol=read(ROOT/'data/protocol.json')
    choices=[]
    for fs,cols in protocol['feature_sets'].items():
        f=pd.read_csv(ROOT/f'data/features_{fs}.csv')
        # Test rows are removed before tuning; they never enter fit or selection.
        f=f[f.split.isin(['train','validation'])]
        tr,va=f[f.split=='train'],f[f.split=='validation']
        for m in (['ridge'] if smoke else ['ridge','svr_rbf','xgboost','mlp']):
            grid=build_search_grid(m)
            model,params,metrics,trials=tune_and_select(m,cols,tr[cols].to_numpy(float),tr.target_bps.to_numpy(float),va[cols].to_numpy(float),va.target_bps.to_numpy(float),grid=grid[:1] if smoke else grid)
            dest=out/f'{m}_{fs}';model.save(dest)
            pd.DataFrame(trials).to_csv(dest/'trials.csv',index=False)
            choices.append({'model':m,'feature_set':fs,'params':params,'validation':metrics})
            print(f'{m} [{fs}] validation MAE={metrics["mae"]:.6f}',flush=True)
    result={'mode':'smoke_only' if smoke else 'full_retune','primary':min(choices,key=lambda x:x['validation']['mae']),'models':choices,'test_used_for_selection':False}
    (out/'selection.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Saved fresh results separately. Bundled results were not overwritten.')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--files-only',action='store_true')
    ap.add_argument('--retune',action='store_true')
    ap.add_argument('--smoke',action='store_true',help=argparse.SUPPRESS)
    ap.add_argument('--output')
    args=ap.parse_args()
    verify_files()
    if args.retune:
        if not args.output: ap.error('--retune requires --output')
        retune(args.output,args.smoke)
    elif not args.files_only:
        verify_results()
