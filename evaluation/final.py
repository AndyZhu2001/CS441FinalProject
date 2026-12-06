"""Freeze, validate and score 2026 once, without training or reselection.

python -m evaluation.final --freeze  # before collecting final outcomes
python -m data.prepare_final --download
python -m evaluation.final          # one official scoring invocation
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import pandas as pd
from evaluation.bootstrap import paired_mae_diff
from evaluation.metrics import all_metrics

ROOT=Path(__file__).resolve().parents[1]
FREEZE=Path('evaluation/final_freeze.json')


def sha256(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_hashes(root,hashes):
    for name,expected in hashes.items():
        p=root/name
        if not p.is_file() or sha256(p)!=expected: raise ValueError(f'Frozen file hash mismatch: {name}')


def load_freeze(root=ROOT):
    f=json.loads((root/FREEZE).read_text())
    verify_hashes(root,f['files'])
    return f


def freeze(root=ROOT):
    from data.prepare_final import check_historical_reproduction
    path=root/FREEZE
    if path.exists(): raise ValueError('Freeze already exists; refusing to replace it')
    if (root/'data/final_2026/raw').exists(): raise ValueError('Final raw data already exists; freeze must precede collection')
    check_historical_reproduction(root)
    manifest=json.loads((root/'training/artifacts/manifest.json').read_text())
    baseline=json.loads((root/'results/tables/selected_baseline.json').read_text())
    primary=[e for e in manifest['models'] if e['is_primary']]
    if len(primary)!=1 or primary[0]['artifact_dir']!='mlp_14': raise ValueError('Expected the existing mlp_14 primary')
    if min(manifest['models'],key=lambda e:e['validation']['mae'])!=primary[0]: raise ValueError('Primary differs from validation selection')
    if baseline['selected']!='baseline_mean5': raise ValueError('Expected frozen baseline_mean5')
    files=[root/'data/protocol.json',root/'part_b_handoff.zip',root/'requirements.txt',
           root/'evaluation/rules.json',root/'results/tables/selected_baseline.json',
           root/'results/tables/har_coefficients.csv',root/'results/predictions/baselines.csv']
    files += list((root/'training/artifacts').rglob('*'))
    files += list((root/'data/final_history').glob('*'))
    files += [root/f'data/features_{fs}.csv' for fs in ['7','13','14']]
    files += [p for folder in ['data','evaluation','training'] for p in (root/folder).rglob('*.py')]
    info={'frozen_at_utc':datetime.now(timezone.utc).isoformat(),
          'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
          'primary':{'model':'mlp','feature_set':'14','artifact_dir':'mlp_14'},
          'reference_baseline':'baseline_mean5',
          'inference':'All 12 frozen models; only the existing primary vs baseline determines success',
          'multiplicity':'Other model, feature, HAR and quarterly comparisons are descriptive; no adjustment',
          'development_status':'2022-2025 was already inspected during the pilot; not an independent holdout',
          'rules':json.loads((root/'evaluation/rules.json').read_text()),
          'files':{str(p.relative_to(root)):sha256(p) for p in sorted(set(files)) if p.is_file()}}
    path.write_text(json.dumps(info,indent=2)+'\n')
    print(f'Frozen {len(info["files"])} files; primary mlp [14], baseline_mean5')


def frozen_baselines(frame,root=ROOT):
    """Use saved coefficients and the existing training median; never refit."""
    from evaluation.baselines import ROLLING
    coeff=pd.read_csv(root/'results/tables/har_coefficients.csv')
    c={(r.model,r.term):r.value for r in coeff.itertuples()}
    train=pd.read_csv(root/'data/features_14.csv')
    predictions={m:frame[col].to_numpy()*10000 for m,col in ROLLING.items()}
    predictions['baseline_train_median']=np.full(len(frame),train.loc[train.split=='train','target_bps'].median())
    predictions['baseline_vix_implied']=frame.vix_close.to_numpy()/np.sqrt(252)*c[('baseline_vix_implied','scale')]
    for model in ['har','har_log','har_vix']:
        terms=coeff[(coeff.model==model)&(coeff.term!='intercept')].term.tolist()
        x=np.column_stack([frame[t].to_numpy()*(10000 if t.startswith('range') else 1) for t in terms])
        if model=='har_log': x=np.log(x)
        pred=c[(model,'intercept')]+x@np.array([c[(model,t)] for t in terms])
        predictions[model]=np.exp(pred) if model=='har_log' else pred
    rows=[]
    for model,pred in predictions.items():
        f=frame[['feature_date','target_date','split','target_bps']].rename(columns={'target_bps':'y_true'}).copy()
        f['model']=model; f['feature_set']='none'; f['y_pred']=pred; rows.append(f)
    return pd.concat(rows,ignore_index=True)


def score_predictions(preds,primary_model,primary_fs,baseline,rules):
    if preds.duplicated(['target_date','model','feature_set']).any(): raise ValueError('Duplicate predictions')
    if not np.isfinite(preds[['y_true','y_pred']]).all().all(): raise ValueError('Nonfinite predictions')
    groups={(str(m),str(fs)):g.sort_values('target_date') for (m,fs),g in preds.groupby(['model','feature_set'])}
    base=groups[(baseline,'none')]
    for g in groups.values():
        if g.target_date.tolist()!=base.target_date.tolist(): raise ValueError('Prediction date mismatch')
        if not np.allclose(g.y_true,base.y_true,rtol=0,atol=1e-8): raise ValueError('Prediction truth mismatch')
    bmae=all_metrics(base.y_true,base.y_pred)['mae']
    metrics=[]; pairs=[]
    bs={k:v for k,v in rules['bootstrap'].items() if k in ['block_length','n_boot','ci_level','seed']}
    def add_pair(key,ref,kind):
        a,b=groups[key],groups[ref]
        r=paired_mae_diff(a.y_true,a.y_pred,b.y_pred,**bs)
        confirm=key==(primary_model,primary_fs) and ref==(baseline,'none')
        pairs.append({'a':f'{key[0]} [{key[1]}]','b':f'{ref[0]} [{ref[1]}]',
                      'comparison':kind,'role':'primary' if confirm else 'descriptive',**r})
        return r
    primary_result=None
    for key,g in groups.items():
        m=all_metrics(g.y_true,g.y_pred)
        metrics.append({'model':key[0],'feature_set':key[1],**m,'rel_mae_improvement':1-m['mae']/bmae,
                        'is_primary':key==(primary_model,primary_fs)})
        if key!=(baseline,'none'):
            r=add_pair(key,(baseline,'none'),'vs_baseline')
            if key==(primary_model,primary_fs): primary_result=r
    for model,fs in groups:
        if fs=='13' and (model,'7') in groups: add_pair((model,'13'),(model,'7'),'feature_set')
        if fs=='14' and (model,'13') in groups: add_pair((model,'14'),(model,'13'),'feature_set')
    for har in ['har','har_log','har_vix']:
        if (har,'none') in groups: add_pair((primary_model,primary_fs),(har,'none'),'primary_vs_har')
    if primary_result is None: raise ValueError('Frozen primary is absent')
    criterion=rules['success_criterion']
    magnitude=bool(primary_result['rel_improvement']>=criterion['min_rel_mae_improvement'])
    significant=bool(primary_result['ci_high']<criterion['ci_upper_below'])
    summary={'primary_model':primary_model,'primary_feature_set':primary_fs,'baseline':baseline,
             'primary_comparison':primary_result,'mae_reduction_at_least_5pct':magnitude,
             'ci_upper_below_zero':significant,'success':magnitude and significant,
             'interpretation':'Only this prespecified comparison determines success. Other intervals are descriptive.'}
    return pd.DataFrame(metrics),pd.DataFrame(pairs),summary


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--freeze',action='store_true'); args=ap.parse_args()
    if args.freeze: freeze(); return
    locked=load_freeze()
    data=ROOT/'data/final_2026'; meta=json.loads((data/'manifest.json').read_text())
    if meta['freeze_sha256']!=sha256(ROOT/FREEZE): raise ValueError('Data references a different freeze')
    verify_hashes(ROOT,meta['files'])
    from data.prepare_final import expected_sessions, build_final_frames, parse_vix
    history=pd.read_csv(ROOT/'data/final_history/spy_daily_through_2025.csv',index_col='date',parse_dates=True)
    recent=pd.read_csv(data/'spy_daily.csv',index_col='date',parse_dates=True)
    protocol=json.loads((ROOT/'data/protocol.json').read_text())
    reconstructed,excluded=build_final_frames(pd.concat([history,recent]),parse_vix(data/'raw/vix_cboe.csv'),protocol)
    if excluded!=meta['excluded_missing_same_session_vix']: raise ValueError('Exclusion mismatch')
    for fs,expected in reconstructed.items():
        supplied=pd.read_csv(data/f'features_{fs}.csv',parse_dates=['feature_date','target_date'])
        pd.testing.assert_frame_equal(supplied,expected,check_dtype=False,rtol=1e-10,atol=1e-10)
    out=ROOT/'results/final_2026'
    out.mkdir(parents=True,exist_ok=True)
    # Exclusive attempt receipt prevents accidental re-selection or silent reruns.
    with (out/'attempt.json').open('x') as f:
        json.dump({'started_at_utc':datetime.now(timezone.utc).isoformat(),
                   'freeze_sha256':sha256(ROOT/FREEZE),'data_manifest_sha256':sha256(data/'manifest.json')},f,indent=2)
    from training.predict import predict_from_manifest
    models=predict_from_manifest(data,splits=['final'])
    refs=frozen_baselines(pd.read_csv(data/'features_14.csv'))
    preds=pd.concat([models,refs],ignore_index=True)
    p=locked['primary']; rules=locked['rules']
    comp,pairs,summary=score_predictions(preds,p['model'],p['feature_set'],locked['reference_baseline'],rules)
    models.to_csv(out/'models.csv',index=False); refs.to_csv(out/'baselines.csv',index=False)
    comp.to_csv(out/'comparison.csv',index=False); pairs.to_csv(out/'paired_intervals.csv',index=False)
    quarterly=[]
    preds['quarter']=pd.to_datetime(preds.target_date).dt.to_period('Q').astype(str)
    for (quarter,model,fs),g in preds.groupby(['quarter','model','feature_set']):
        quarterly.append({'quarter':quarter,'model':model,'feature_set':fs,**all_metrics(g.y_true,g.y_pred)})
    pd.DataFrame(quarterly).to_csv(out/'quarters.csv',index=False)
    summary.update({'scored_at_utc':datetime.now(timezone.utc).isoformat(),
                    'target_dates':meta['target_dates'],'expected_sessions':meta['expected_sessions'],
                    'eligible_sessions':meta['eligible_sessions'],'missing_vix_exclusions':excluded,
                    'freeze_sha256':sha256(ROOT/FREEZE),'data_manifest_sha256':sha256(data/'manifest.json'),
                    'python':platform.python_version(),
                    'packages':{m:importlib.metadata.version(m) for m in ['numpy','pandas','scipy','scikit-learn','xgboost','torch','joblib']}})
    load_freeze()  # Verify inference did not modify model artifacts.
    summary['outputs']={p.name:sha256(p) for p in out.iterdir() if p.is_file()}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
