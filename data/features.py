"""Unchanged Part A feature formulas; full historical context preserves EWM state."""
import numpy as np
import pandas as pd

def features(df):
    c,h,l,v = (df[k] for k in ['close','high','low','volume'])
    ret = np.log(c).diff()
    span = np.log(h/l)
    x = pd.DataFrame(index=df.index)
    x['range_1'] = span
    for n in [5,20,60]:
        x[f'range_mean_{n}'] = span.rolling(n).mean()
        x[f'return_std_{n}'] = ret.rolling(n).std()
    base = list(x.columns)
    tr = pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    x['atr14'] = tr.ewm(alpha=1/14,adjust=False,min_periods=14).mean()/c
    x['bbwidth20'] = 4*c.rolling(20).std()/c.rolling(20).mean()
    d=c.diff()
    gain=d.clip(lower=0).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    loss=(-d.clip(upper=0)).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    x['rsi14'] = 100-100/(1+gain/loss.replace(0,np.nan))
    x.loc[(loss==0)&(gain>0),'rsi14']=100
    x.loc[(loss==0)&(gain==0),'rsi14']=50
    macd=c.ewm(span=12,adjust=False).mean()-c.ewm(span=26,adjust=False).mean()
    x['macd_hist']=(macd-macd.ewm(span=9,adjust=False).mean())/c
    x['volume_ratio']=v.rolling(5).mean()/v.rolling(20).mean()
    x['volume_zscore']=(v-v.rolling(20).mean())/v.rolling(20).std()
    return x.replace([np.inf,-np.inf],np.nan), base
