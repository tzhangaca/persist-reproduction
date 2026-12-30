"""Exploratory audit of paired event histories. No network. Python >=3.10.
Run from study root. --toy runs without private files. Independent implementation.
"""
from pathlib import Path
import time, resource, sys, hashlib, platform, itertools
import numpy as np, pandas as pd
from scipy.special import comb
from scipy.optimize import brentq
from scipy.stats import binom
import scipy
out=Path(__file__).resolve().parent
t0=time.monotonic()
def log(*m):print(*m,'s=%.3f'%(time.monotonic()-t0),'maxrss_native=',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
def code(x):
 u=pd.factorize(x,sort=True)[0]
 assert min(u)>=0
 return u
def ref(i,g,a,d):
 """Return expected histogram of the counts and expected cross-day within-entity pairs. All strata nested in day."""
 b=i.max()+1; g=code(g); h=g.max()+1
 M=np.bincount(g);F=np.bincount(g,weights=a).astype(int)
 z,m=np.unique(i*h+g,return_counts=True);u,s=divmod(z,h)
 assert m.max()<100 and M.max()<1000000
 # tabulate univariate hypergeometric PGF per occupied (i,s) cell
 r=np.arange(m.max()+1)
 p=comb(F[s,None],r)*comb((M-F)[s,None],m[:,None]-r)/comb(M[s],m)[:,None]
 assert np.max(abs(p.sum(1)-1))<2e-9
 H=np.unique(g*(int(d.max())+1)+d)
 assert len(H)==h
 days=H%(d.max()+1)
 mu=m*F[s]/M[s]
 a1=np.bincount(u,weights=mu,minlength=b)
 ud=code(u*(days.max()+1)+days[s])
 md=np.bincount(ud,weights=mu)
 cross=(a1@a1-md@md)/2
 # Accumulate PMFs, one distinct context per entity per round
 W=np.bincount(i).max()+1
 P=np.zeros((b,W));P[:,0]=1.
 order=np.arange(len(u));rank=order-np.maximum.accumulate(np.where(np.r_[True,np.diff(u)>0],order,0))
 for j in range(rank.max()+1):
  ix=np.flatnonzero(rank==j);rows=u[ix]
  old=P[rows];new=old*p[ix,0,None]
  for k in range(1,m[ix].max()+1):
   ok=m[ix]>=k
   new[ok,k:]+=old[ok,:-k]*p[ix[ok],k,None]
  P[rows]=new
 assert abs(P.sum(1)-1).max()<1e-8 and np.max(abs(P@np.arange(W)-a1))<1e-7
 return P.sum(0),cross
def measured(i,a,d,W):
 k=np.bincount(i[a],minlength=i.max()+1)
 kd=np.bincount(code(i[a]*(d.max()+1)+d[a])) if a.any() else np.array([0])
 return np.bincount(k,minlength=W),(k@k-kd@kd)/2
def thin(t,x):
 k=np.arange(len(x));v=np.zeros(len(k));j=k[2:]
 v[2:]=1-(1-t)**j-j*t*(1-t)**(j-1)
 return x@v
def fixture():
 i=np.array([0,0,0,1,1,2,0,0,1,1,2,2,1,1,2,2,2,2]);d=np.arange(18)//6
 a=np.arange(18)%6<2
 p,c=ref(i,d,a,d);h=[];b=[]
 for idx in itertools.product(*[list(itertools.combinations(range(k,k+6),2)) for k in (0,6,12)]):
  x=np.zeros(18,bool);x[np.array(idx).ravel()]=True
  z,y=measured(i,x,d,len(p));h.append(z);b.append(y)
 assert np.allclose(p,np.mean(h,0)) and abs(c-np.mean(b))<1e-10
 assert np.isclose(thin(1,p),p[2:].sum())
 # equal budget, reach, number with >=2, E, and pair count but different T4
 for n in range(3,7):
  seen={}
  for v in itertools.combinations_with_replacement(range(2,11),n):
   k=np.array(v);key=(sum(v),int(k@k));w=np.maximum(k-4,0).sum()
   if key in seen and seen[key][0]!=w:
    print('same low summaries, different T4',seen[key],w,v);print('fixture',len(h),p,c);return
   seen[key]=(w,v)
 raise AssertionError
def make(i,day,g,score,ID,label,model,seed,spec,bt):
 # Inputs legitimate events in audit, with globally precomputed action vector or retrospective top K
 n=np.bincount(i)
 f=np.lexsort((ID,-score));t=0
 for budget in bt:
  if isinstance(budget,str): a=spec;tag=budget
  else:
   a=np.zeros(len(i),bool);a[f[:int(np.floor(budget*len(i)/100+.5))]]=True;tag=str(budget)
  for cohort,eligible in [('5-19',(n>=5)&(n<=19)),('20+',n>=20)]:
   take=eligible[i];ii=code(i[take]);gg=g[take];aa=a[take];dd=day[take];N=eligible.sum()
   if not N:raise ValueError('Empty population')
   p,c=ref(ii,gg,aa,dd);h,obs=measured(ii,aa,dd,len(p))
   j=np.arange(len(h));v=h-p
   assert abs(v@j)<1e-6 and abs(v.sum())<1e-6
   R=dict(dataset=label,model=model,seed=seed,op=tag,cohort=cohort,N=N,legit=len(ii),K=aa.sum(),strata=len(np.unique(gg)),selected_hash=hashlib.sha256(np.sort(ID[take][aa]).astype('<i8').tobytes()).hexdigest()[:16])
   W=dict(reach=(j>=1),U=(j>=2),U3=(j>=3),U4=(j>=4),U5=(j>=5),E=np.maximum(j-1,0),T4=np.maximum(j-4,0),pairs=j*(j-1)/2)
   for name,z in W.items():R[name]=h@z;R['ref_'+name]=p@z;R['gap_'+name]=v@z
   R.update(cross=obs,ref_cross=c,gap_cross=obs-c,gap_U_pp=100*R['gap_U']/N)
   assert np.isclose(R['gap_E'],-R['gap_reach'])
   if min(R['gap_pairs'],-R['gap_U'])>1e-6 or max(R['gap_pairs'],-R['gap_U'])< -1e-6:
    R['one_root']=brentq(lambda t:thin(t,v),1e-5,1.)
   else:R['one_root']=np.nan
   for x in [.1,.25,.5,.75,1.]:
    R['thin_'+str(x)]=thin(x,v)*100/N
   totals.append(R)
   for w in range(1,len(h)):
    tails.append([label,model,seed,tag,cohort,w,h[w:].sum(),p[w:].sum(),h@np.maximum(0,j-w),p@np.maximum(0,j-w)])
def fdh():
 f=pd.read_csv('inputs/Persistence/fdh_confirmation.csv',usecols=['TRANSACTION_ID','TX_FRAUD','TX_TIME_SECONDS','TX_TIME_DAYS','TX_AMOUNT','CUSTOMER_ID'])
 f=f.sort_values(['TX_TIME_SECONDS','TRANSACTION_ID'])
 tr=f.iloc[:-594137];d=f.iloc[-297377:];leg=d.TX_FRAUD.values==0
 assert len(f)==1754155 and leg.sum()==294741
 q=tr.loc[tr.TX_FRAUD==0,'TX_AMOUNT'].quantile([.2,.4,.6,.8])
 day=d.TX_TIME_DAYS.values;ID=d.TRANSACTION_ID.values
 g=day*20+(d.TX_TIME_SECONDS.values%86400)//21600*5+np.searchsorted(q,d.TX_AMOUNT.values,side='right')
 assert np.bincount(code(g[leg])).min()>=20
 i=code(d.CUSTOMER_ID.values[leg]);s=next(Path('work/FDH').glob('*/run/checkpoints/scores'))
 log('FDH parsed')
 for mo in ['LogisticRegression','RandomForest','LGBM-Base']:
  for seed in [101,202,303,20260916]:
   score=np.load(s/f'{mo}__{seed}.npz')['audit'];sel=np.zeros(len(d),bool)
   for t in np.unique(day):
    ix=np.flatnonzero(day==t);sel[ix[np.lexsort((ID[ix],-score[ix]))[:len(ix)*5//100]]]=True
   b=[.5,1,2,3,5,'daily5'] if seed==101 else [2,'daily5']
   make(i,day[leg],g[leg],score[leg],ID[leg],'FDH',mo,seed,sel[leg],b)
   log(mo,seed)
def bank():
 from sklearn.linear_model import LogisticRegression
 from sklearn.ensemble import HistGradientBoostingClassifier
 from sklearn.preprocessing import StandardScaler
 df=pd.read_csv('inputs/Persistence/bs140513_032310.csv.zip')
 tr=df.step<=117;au=(df.step>=149)&(df.fraud==0)
 def X(w):return pd.get_dummies(df.loc[w,['amount','age','gender','category']],dtype=float)
 x=X(tr);u=StandardScaler().fit(x);a=u.transform(x);b=u.transform(X(au).reindex(columns=x.columns,fill_value=0))
 sub=df[au];d=sub.step.values; ID=sub.index.to_numpy();i=code(sub.customer.values)
 assert len(sub)==113746
 q=df.loc[tr&(df.fraud==0),'amount'].quantile([.2,.4,.6,.8])
 g=d*5+np.searchsorted(q,sub.amount.values,side='right')
 for mo,clf in [('LR',LogisticRegression(max_iter=500)),('HGB',HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=15,early_stopping=False,random_state=101))]:
  v=clf.fit(a,df.fraud.values[tr]).predict_proba(b)[:,1]
  for name,ctx in [('BankSim_day',d),('BankSim_day_amt',g)]:
   make(i,d,ctx,v,ID,name,mo,101,None,[.5,1,2,3,5])
  log('BankSim',mo)
if __name__=='__main__':
 print(sys.version,platform.platform(),np.__version__,pd.__version__,scipy.__version__)
 fixture()
 if '--toy' in sys.argv:sys.exit()
 totals=[];tails=[];fdh();bank()
 pd.DataFrame(totals).to_csv(out/'profile.csv',index=False)
 pd.DataFrame(tails,columns='dataset model seed op cohort r Uobs Uref Tobs Tref'.split()).to_csv(out/'tails.csv',index=False)
 log('finished',len(totals))
