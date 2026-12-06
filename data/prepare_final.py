"""Collect original quotes and construct the prespecified 2026 holdout.

Run only after `python -m evaluation.final --freeze`. Original Part A price
history is retained verbatim, including the state of all EWM indicators.
Yahoo quote OHLC (not adjusted close) matches the original data convention.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from data.features import features

ROOT = Path(__file__).resolve().parents[1]
START, END = '2026-01-01', '2026-10-30'
CALENDAR_SOURCE = 'https://ir.theice.com/press/news-details/2025/NYSE-Group-Announces-2026-2027-and-2028-Holiday-and-Early-Closings-Calendar/'
HOLIDAYS = ['2026-01-01','2026-01-19','2026-02-16','2026-04-03','2026-05-25',
            '2026-06-19','2026-07-03','2026-09-07','2026-11-26','2026-12-25']
P1 = int(pd.Timestamp('2025-12-31', tz='UTC').timestamp())
P2 = int(pd.Timestamp('2026-10-31', tz='UTC').timestamp())
SPY_URL = f'https://query1.finance.yahoo.com/v8/finance/chart/SPY?period1={P1}&period2={P2}&interval=1d'
VIX_URL = 'https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv'


def expected_sessions():
    """Regular cash-equity sessions; no outcome-dependent exclusions."""
    return pd.bdate_range(START, END).difference(pd.DatetimeIndex(HOLIDAYS))


def validate_spy(frame):
    cols = ['open','high','low','close','volume']
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError('SPY dates must be unique and sorted')
    if not np.isfinite(frame[cols]).all().all() or not (frame[cols] > 0).all().all():
        raise ValueError('SPY contains missing, non-finite or nonpositive OHLCV')
    if not (frame.high >= frame[['open','low','close']].max(axis=1)).all():
        raise ValueError('SPY high is inconsistent with OHLC')
    if not (frame.low <= frame[['open','high','close']].min(axis=1)).all():
        raise ValueError('SPY low is inconsistent with OHLC')


def parse_yahoo(path):
    payload=json.loads(Path(path).read_text())
    if payload['chart']['error'] or not payload['chart']['result']:
        raise ValueError(f"Yahoo response error: {payload['chart']['error']}")
    result=payload['chart']['result'][0]
    if result['meta']['symbol'] != 'SPY': raise ValueError('Expected SPY symbol')
    dates=pd.to_datetime(result['timestamp'],unit='s',utc=True).tz_convert(
        'America/New_York').tz_localize(None).normalize()
    frame=pd.DataFrame(result['indicators']['quote'][0],index=dates)[['open','high','low','close','volume']]
    frame.index.name='date'
    validate_spy(frame)
    return frame


def parse_vix(path):
    raw=pd.read_csv(path)
    dates=pd.to_datetime(raw['DATE'],format='%m/%d/%Y')
    if dates.duplicated().any(): raise ValueError('Duplicate VIX dates')
    values=pd.to_numeric(raw['CLOSE'],errors='raise').to_numpy()
    series=pd.Series(values,index=pd.DatetimeIndex(dates)).sort_index()
    return series.where(np.isfinite(series) & (series > 0))


def build_final_frames(spy, vix, protocol):
    validate_spy(spy)
    expected=expected_sessions()
    actual=spy.index[(spy.index >= START) & (spy.index <= END)]
    if not actual.equals(expected):
        raise ValueError(f'SPY session coverage mismatch: missing={expected.difference(actual).strftime("%Y-%m-%d").tolist()}, '
                         f'extra={actual.difference(expected).strftime("%Y-%m-%d").tolist()}')
    if pd.Timestamp('2025-12-31') not in spy.index:
        raise ValueError('Missing 2025-12-31 context for the first target session')
    x,_=features(spy)
    x['vix_close']=vix.reindex(spy.index)
    x['target_date']=pd.Series(spy.index,index=spy.index).shift(-1)
    x['target_bps']=10000*np.log(spy.high/spy.low).shift(-1)
    x=x[x.target_date.between(START,END)].copy()
    if not pd.DatetimeIndex(x.target_date).equals(expected):
        raise ValueError('Target sessions do not match the frozen calendar')
    cols=protocol['feature_sets']['13']
    if not np.isfinite(x[cols+['target_bps']]).all().all():
        raise ValueError('Insufficient feature history or invalid labels')
    excluded=[{'feature_date':str(d.date()),'target_date':str(row.target_date.date())}
              for d,row in x[x.vix_close.isna()].iterrows()]
    x=x.dropna(subset=['vix_close']).rename_axis('feature_date').reset_index()
    x['split']='final'
    metadata=['feature_date','target_date','split','target_bps']
    return {k:x[metadata+cols].copy() for k,cols in protocol['feature_sets'].items()},excluded


def check_historical_reproduction(root=ROOT):
    """Prove the copied formulas reproduce all three uploaded Part A tables."""
    from evaluation.final import sha256
    protocol=json.loads((root/'data/protocol.json').read_text())
    for name,key in [('spy_daily_through_2025.csv','spy_csv_sha256'),('vix_through_2025.csv','vix_snapshot_sha256')]:
        if sha256(root/'data/final_history'/name)!=protocol[key]:
            raise ValueError(f'Historical snapshot differs from Part A: {name}')
    spy=pd.read_csv(root/'data/final_history/spy_daily_through_2025.csv',index_col='date',parse_dates=True)
    validate_spy(spy)
    x,_=features(spy)
    x['vix_close']=parse_vix(root/'data/final_history/vix_through_2025.csv').reindex(spy.index)
    for fs,cols in protocol['feature_sets'].items():
        old=pd.read_csv(root/f'data/features_{fs}.csv',parse_dates=['feature_date'])
        np.testing.assert_allclose(x.loc[old.feature_date,cols],old[cols],rtol=1e-10,atol=1e-10)
    return spy,protocol


def download_snapshot(url,path):
    """Preserve first successful HTTP payload and provenance; never overwrite."""
    from evaluation.final import sha256
    receipt=path.with_suffix(path.suffix+'.receipt.json')
    if path.exists():
        if not receipt.exists() or json.loads(receipt.read_text())['sha256'] != sha256(path):
            raise ValueError(f'Unverified existing download: {path}')
        return
    request=Request(url,headers={'User-Agent':'Mozilla/5.0 (CS441 academic reproducibility)'})
    with urlopen(request,timeout=60) as response:
        body=response.read()
        meta={'requested_url':url,'resolved_url':response.url,'status':response.status,
              'retrieved_at_utc':datetime.now(timezone.utc).isoformat(),
              'content_type':response.headers.get('Content-Type'),'bytes':len(body)}
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(body)
    meta['sha256']=sha256(path)
    receipt.write_text(json.dumps(meta,indent=2)+'\n')


def main():
    from evaluation.final import load_freeze, sha256
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--download',action='store_true')
    args=ap.parse_args()
    freeze=load_freeze(ROOT)
    out=ROOT/'data/final_2026'
    if (out/'manifest.json').exists(): raise SystemExit('Final data already prepared; refusing to overwrite')
    spy,protocol=check_historical_reproduction()
    raw=out/'raw'
    if args.download:
        download_snapshot(SPY_URL,raw/'spy_yahoo.json')
        download_snapshot(VIX_URL,raw/'vix_cboe.csv')
    recent=parse_yahoo(raw/'spy_yahoo.json')
    overlap=recent.index.intersection(spy.index)
    if len(overlap)==0: raise ValueError('No historical overlap to verify the price convention')
    np.testing.assert_allclose(recent.loc[overlap],spy.loc[overlap],rtol=1e-6,atol=1e-6,
                               err_msg='Yahoo revised the overlapping OHLCV record; audit before scoring')
    combined=pd.concat([spy,recent.loc[(recent.index>=START)&(recent.index<=END)]])
    vix=parse_vix(raw/'vix_cboe.csv')
    if vix.index.max() < expected_sessions()[-2]:
        raise ValueError('VIX snapshot does not cover the final forecast period')
    frames,excluded=build_final_frames(combined,vix,protocol)
    if len(frames['14']) < freeze['rules']['bootstrap']['block_length']:
        raise ValueError('Insufficient eligible sessions for the frozen bootstrap')
    out.mkdir(parents=True,exist_ok=True)
    for fs,f in frames.items(): f.to_csv(out/f'features_{fs}.csv',index=False)
    combined.loc[START:END].to_csv(out/'spy_daily.csv')
    manifest={'created_at_utc':datetime.now(timezone.utc).isoformat(),
              'freeze_sha256':sha256(ROOT/'evaluation/final_freeze.json'),
              'target_dates':[START,END], 'expected_sessions':len(expected_sessions()),
              'eligible_sessions':len(frames['14']),'excluded_missing_same_session_vix':excluded,
              'price_basis':'Yahoo quote OHLC, not adjclose; same convention as Part A',
              'historical_feature_reproduction':'passed for all 5220 rows and all three feature sets',
              'calendar_source':CALENDAR_SOURCE,'calendar_holidays':HOLIDAYS,
              'forecast_time':protocol['forecast_time'],
              'files':{str(p.relative_to(ROOT)):sha256(p) for p in sorted(out.rglob('*')) if p.is_file()}}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f"Prepared {manifest['eligible_sessions']} final sessions; excluded {len(excluded)} missing-VIX sessions")


if __name__=='__main__': main()
