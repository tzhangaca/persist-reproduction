"""Write aggregate diagnostics for two or more fixed binary flag columns."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from compare import BANDS, divide, pair_counts, summarize, exact_zero_one, account_precision
from sklearn.metrics import average_precision_score, roc_auc_score

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('events',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--flag',action='append',required=True)
    parser.add_argument('--score',action='append',help='Optional score columns, in the same order as --flag; higher is riskier')
    args=parser.parse_args()
    if args.score and len(args.score)!=len(args.flag):
        raise ValueError('Supply one score column per flag column, or none')
    cols=['event_id','entity_id','timestamp','fraud_label','amount','context',*args.flag,*(args.score or [])]
    if len(set(cols))!=len(cols):
        raise ValueError('Use distinct model flag columns')
    data=pd.read_csv(args.events,usecols=cols,dtype={k:'string' for k in cols[:3]+['context']})
    if data.empty or data.isna().any().any():
        raise ValueError('A complete nonempty evaluation table is required; resolve labels and linkage externally')
    if data.event_id.duplicated().any():
        raise ValueError('Resolve duplicate event IDs before analysis')
    if not np.isfinite(data.amount).all() or (data.amount<0).any():
        raise ValueError('Amount must be finite and nonnegative')
    if not data[['fraud_label',*args.flag]].isin([0,1]).all().all():
        raise ValueError('Use exact 0/1 values for labels and flags')
    data['daytime']=pd.to_datetime(data.timestamp,format='ISO8601',utc=True)
    data=data.sort_values(['daytime','event_id'])
    if (data.daytime.iloc[-1].floor('D')-data.daytime.iloc[0].floor('D')).days>90:
        raise ValueError('Use a window of at most 91 calendar days')
    c=pd.factorize(data.entity_id,sort=True)[0]
    t=data.daytime.to_numpy(dtype='datetime64[s]').astype(np.int64)
    d=t//86400-t.min()//86400
    y=data.fraud_label.to_numpy(bool)
    if y.all():
        raise ValueError('Legitimate opportunities are required')
    a=data.amount.to_numpy()
    s=pd.factorize(pd.MultiIndex.from_arrays([d,data.context]),sort=True)[0]
    legit_c=pd.factorize(c[~y],sort=True)[0]
    assess,lag,cohorts=[],[],[]
    for idx,name in enumerate(args.flag):
        f=data[name].to_numpy(bool)
        row=dict(model=name,**summarize(c,d,t,y,a,f))
        row['roc_auc']=row['ap']=row['account_precision_at_100']=np.nan
        row['account_precision_valid_days']=0
        if args.score:
            score=data[args.score[idx]].to_numpy(dtype=float)
            if not np.isfinite(score).all():
                raise ValueError('Scores must be finite')
            if len(np.unique(y))==2:
                row['roc_auc']=roc_auc_score(y,score); row['ap']=average_precision_score(y,score)
            _,row['account_precision_at_100'],row['account_precision_valid_days']=account_precision(c,d,y,score)[0]
        assess.append(row)
        O,E=pair_counts(c[~y],d[~y],s[~y],f[~y])
        for (lo,hi),obs,e in zip(BANDS,O.sum(0),E.sum(0)):
            lag.append(dict(model=name,from_day=lo,to_day=hi,observed=round(obs),expected=e,ratio=divide(obs,e),
                            evidence='sparse' if obs<10 or e<10 else 'descriptive'))
        p0,p1=exact_zero_one(legit_c,s[~y],f[~y])
        ex=np.bincount(legit_c)
        n=np.bincount(legit_c,weights=f[~y])
        for label,mask in [('5-19',(ex>=5)&(ex<=19)),('20+',ex>=20)]:
            obs=(n[mask]>=2).sum()
            e=(1-p0-p1)[mask].sum()
            cohorts.append(dict(model=name,cohort=label,entities=int(mask.sum()),observed=obs,
                                expected=e,excess_pp=100*divide(obs-e,mask.sum())))
    args.output.mkdir(parents=True,exist_ok=False)
    for label,rows in [('metrics',assess),('lag',lag),('context',cohorts)]:
        pd.DataFrame(rows).to_csv(args.output/f'{label}.csv',index=False)
    print('Aggregate output. Attempt-level units; no inferred retry merging. Labels and entity keys are caller-supplied. Lag bands stop at 30 days. Blank ratios mean undefined or score unavailable. Sparse aggregates stay private.')
if __name__=='__main__':
    main()
