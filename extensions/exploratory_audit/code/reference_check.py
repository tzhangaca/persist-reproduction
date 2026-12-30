"""Conditional allocation diagnostics for one seed and two fixed fitted models."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from compare import PACKAGE, frame_fdh, cutpoints, daily_flags, pair_counts, BANDS

def observed(c,d,a,n,T):
    tab=np.bincount(c[a]*T+d[a],minlength=n*T).reshape(n,T)
    by_day=np.zeros(T)
    by_day[0]=(tab*(tab-1)//2).sum()
    for gap in range(1,T):
        by_day[gap]=(tab[:,:-gap]*tab[:,gap:]).sum()
    return np.array([by_day[lo:hi+1].sum() for lo,hi in BANDS])

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workspace',type=Path,default=Path.cwd())
    parser.add_argument('--draws',type=int,default=499)
    parser.add_argument('--output',type=Path,required=True)
    p=parser.parse_args()
    p.output.mkdir(parents=True,exist_ok=False)
    d=frame_fdh(p.workspace)
    cuts=cutpoints(d.iloc[:-594137])[5]
    a=d.iloc[-297377:]
    seconds=a.seconds.to_numpy()
    day=seconds//86400-seconds.min()//86400
    amount=a.amount.to_numpy()
    leg=~a.fraud.to_numpy(bool)
    c=pd.factorize(a.entity[leg],sort=True)[0]
    group=((day*4+seconds%86400//21600)*5+np.searchsorted(cuts,amount,side='right'))[leg]
    group=pd.factorize(group,sort=True)[0]
    order=np.argsort(group)
    strata=np.split(order,np.cumsum(np.bincount(group))[:-1])
    dt=day[leg]
    n,T=c.max()+1,dt.max()+1
    score_dir=next((p.workspace/'work/FDH').glob('*/run/checkpoints/scores'))
    rng=np.random.default_rng(271228)
    rows=[]
    for model in ('LogisticRegression','LGBM-Base'):
        score=np.load(score_dir/f'{model}__101.npz')['audit']
        flag=daily_flags(day,score,a.event.to_numpy(),5)[leg]
        o,e=pair_counts(c,dt,group,flag)
        obs=o.sum(0)
        expected=e.sum(0)
        assert np.allclose(obs,observed(c,dt,flag,n,T))
        counts=np.bincount(group,weights=flag).astype(int)
        samples=np.empty((p.draws,len(BANDS)))
        simulated=np.zeros(len(c),bool)
        for b in range(p.draws):
            simulated[:]=False
            for idx,k in zip(strata,counts):
                if k:
                    simulated[rng.choice(idx,k,replace=False)]=True
            samples[b]=observed(c,dt,simulated,n,T)
        for j,(lo,hi) in enumerate(BANDS):
            low,high=np.quantile(samples[:,j],[.025,.975])
            rows.append(dict(model=model,seed=101,point='daily5',gap_lo=lo,gap_hi=hi,observed=obs[j],
                             exact_expected=expected[j],mc_mean=samples[:,j].mean(),
                             ref_q025=low,ref_q975=high,draws=p.draws))
    pd.DataFrame(rows).to_csv(p.output/'lag_null_check.csv',index=False)
    print('Conditional reallocation check complete',flush=True)
if __name__=='__main__':
    main()
