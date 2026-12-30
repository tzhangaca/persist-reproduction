"""Post-hoc V26 candidate sensitivity, FDH frozen scores; no retraining."""
import argparse,sys
from pathlib import Path
import numpy as np,pandas as pd
from profile_exact import exact_expectations
from compare import daily_flags,retrospective_fp_budget
p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--scores',required=True);p.add_argument('--output',required=True);args=p.parse_args()
d=pd.read_csv(args.data,usecols=['CUSTOMER_ID','TX_TIME_SECONDS','TX_AMOUNT','TX_FRAUD','TRANSACTION_ID']).sort_values(['TX_TIME_SECONDS','TRANSACTION_ID'])
tr=d.iloc[:-594137];ta=tr.loc[tr.TX_FRAUD==0,'TX_AMOUNT'].to_numpy()
au=d.iloc[-297377:];y=au.TX_FRAUD.to_numpy(bool);t=au.TX_TIME_SECONDS.to_numpy();day=t//86400-t.min()//86400;am=au.TX_AMOUNT.to_numpy();ID=au.TRANSACTION_ID.to_numpy()
L=~y;e=pd.factorize(au.CUSTOMER_ID[L],sort=True)[0];n=np.bincount(e);g=np.digitize(n,[2,5,20])[e];el=(n>=5)&(n<=19)
rows=[]
for G in (1,5,10,20,50):
 c=np.searchsorted(np.quantile(ta,np.arange(1,G)/G),am,side='right') if G>1 else np.zeros(len(am),int)
 st=pd.factorize(((day*4+t%86400//21600)*G+c)[L])[0];w=pd.factorize(st*4+g)[0]
 for file in sorted(Path(args.scores).glob('*.npz')):
  m,seed=file.stem.split('__');sc=np.load(file)['audit']
  for pt in ('daily5','retro_legit_2'):
   if pt=='daily5': f=daily_flags(day,sc,ID,5)[L].astype(int)
   else:
    f=np.zeros(L.sum(),int);f[np.lexsort((ID[L],-sc[L]))[:retrospective_fp_budget(L.sum())]]=1
   k=np.bincount(e,weights=f);U=(k[el]>=2).sum();Q=(k*(k-1)/2)[el].sum()
   for name,z in [('context_whole',st),('context_by_exposure',w)]:
    a=exact_expectations(e,z,f);eu=a['U2'][el].sum();eq=a['pairs'][el].sum();cohort=(g==2)&(f==1)
    rows.append(dict(model=m,seed=int(seed),point=pt,bins=G,scheme=name,entities=int(el.sum()),observed_U2=int(U),expected_U2=eu,excess_U2_pp=100*(U-eu)/el.sum(),observed_pairs=int(Q),expected_pairs=eq,pair_ratio=Q/eq if eq>0 else np.nan,movable_flag_fraction=a['movable'][cohort].mean() if cohort.any() else np.nan))
pd.DataFrame(rows).to_csv(args.output,index=False)
