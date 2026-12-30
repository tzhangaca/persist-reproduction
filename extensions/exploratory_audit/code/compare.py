"""Private exploratory replay. Inputs sorted by day, timestamp and event ID."""
import argparse
import sys
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PACKAGE/'history/persist_phase1/code'))
import recurrence
sys.path.insert(0,str(Path(__file__).resolve().parent))
from burden_profile import ref

BANDS = [(0,0),(1,1),(2,6),(7,13),(14,30)]
def divide(n,d):
    return n/d if d>0 else np.nan

def counts(customer, flag, n):
    return np.bincount(customer[flag], minlength=n)

def burden(k):
    return dict(reach=int((k>0).sum()), U2=int((k>=2).sum()), E=int(np.maximum(k-1,0).sum()),
                T4=int(np.maximum(k-4,0).sum()), pairs=int((k*(k-1)//2).sum()))

def contacts(cust, seconds, alerts, days, size):
    last = np.full(size,-10**12,dtype=np.int64)
    out = np.zeros(len(cust),bool)
    for j in np.flatnonzero(alerts):
        c=cust[j]
        if seconds[j]-last[c]>=days*86400:
            out[j]=True
            last[c]=seconds[j]
    return out

def retrospective_fp_budget(n):
    """2% legitimate event budget, integer half-up as in frozen specification."""
    return (int(n)+25)//50

def daily_flags(day, score, event, pct):
    flag = np.zeros(len(day),bool)
    for label in np.unique(day):
        idx=np.flatnonzero(day==label)
        order=np.lexsort((event[idx],-score[idx]))
        flag[idx[order[:len(idx)*pct//100]]]=True
    return flag

def pair_counts(cust, day, strata, flag):
    # Enforce a day-nested partition before multiplying across days.
    if len(np.unique(np.c_[strata,day],axis=0))!=len(np.unique(strata)):
        raise ValueError('A context stratum crosses dates')
    cust=pd.factorize(cust,sort=True)[0]
    strata=pd.factorize(strata,sort=True)[0]
    day=day-day.min()
    return recurrence.pairs(cust,day,strata,flag,BANDS)

def summarize(c,d,t,y,amt,a):
    n=c.max()+1
    tf=y&a
    fp=~y&a
    bad=counts(c,y,n)>0
    hit=counts(c,tf,n)>0
    alerted=counts(c,a,n)>0
    k=counts(c,fp,n)
    clean_a=alerted&~bad
    first_any=np.full(n,len(c))
    first_tp=np.full(n,len(c))
    np.minimum.at(first_any,c[a],np.flatnonzero(a))
    np.minimum.at(first_tp,c[tf],np.flatnonzero(tf))
    future_any=y&(np.arange(len(c))>=first_any[c])
    future_tp=y&(np.arange(len(c))>=first_tp[c])
    days_by_customer=np.bincount(np.unique(c[fp]*(d.max()+1)+d[fp])//(d.max()+1),minlength=n)
    r=dict(rows=len(c),fraud=int(y.sum()),legit=int((~y).sum()),flags=int(a.sum()),tp=int(tf.sum()),fp=int(fp.sum()),
           precision=divide(tf.sum(),a.sum()),recall=divide(tf.sum(),y.sum()),fpr=divide(fp.sum(),(~y).sum()),
           fraud_value=amt[y].sum(),flagged_fraud_value=amt[tf].sum(),flagged_fraud_value_share=divide(amt[tf].sum(),amt[y].sum()),
           entities=n, fraud_entities=int(bad.sum()), flagged_entities=int(alerted.sum()),
           fraud_entities_alerted=int((alerted&bad).sum()), fraud_entities_tp=int(hit.sum()),
           clean_entities_flagged=int(clean_a.sum()), mixed_entities_legit_flagged=int((bad&(k>0)).sum()),
           mixed_legit_flags=int(k[bad].sum()), adr_tp=divide(hit.sum(),bad.sum()),
           adr_any_alert=divide((alerted&bad).sum(),bad.sum()), afpr_static_tp=divide(clean_a.sum(),hit.sum()),
           afpr_static_any_alert=divide(clean_a.sum(),(alerted&bad).sum()),
           clean_account_fpr=divide(clean_a.sum(),(~bad).sum()),
           vdr_any_alert_inclusive=divide(amt[future_any].sum(),amt[y].sum()),
           vdr_first_fraud_flag_inclusive=divide(amt[future_tp].sum(),amt[y].sum()),
           U2_cross_day=int((days_by_customer>=2).sum()), T4_entity_days=int(np.maximum(days_by_customer-4,0).sum()))
    r.update(burden(k))
    for name, group in [('clean',~bad),('mixed',bad)]:
        r.update({f'{name}_{key}':v for key,v in burden(k[group]).items()})
    for days in (1,7,30):
        nr=contacts(c,t,a&~bad[c],days,n).sum()
        r[f'clean_contact_proxy_{days}d']=int(nr)
        r[f'afpr_contacts_{days}d_any_alert']=divide(nr,(alerted&bad).sum())
    return r

def account_precision(c,d,y,s,ks=(100,)):
    result=[]
    for k in ks:
        daily=[]
        for day in np.unique(d):
            sub=d==day
            frame=pd.DataFrame(dict(entity=c[sub],score=s[sub],truth=y[sub]))
            account=frame.groupby('entity').max().reset_index().sort_values(['score','entity'],ascending=[False,True])
            top=account.head(k)
            if len(top)==k:
                daily.append(top.truth.mean())
        result.append((k,np.mean(daily) if daily else np.nan,len(daily)))
    return result

def run_dataset(name,entity_kind,frame,models,cuts,output,exact_ref=True):
    metrics,lag,groups,cp,history=output
    c=pd.factorize(frame.entity,sort=True)[0]
    t=frame.seconds.to_numpy()
    d=(t//86400)-(t.min()//86400)
    y=frame.fraud.to_numpy(dtype=bool)
    amt=frame.amount.to_numpy()
    ids=frame.event.to_numpy()
    assert (c>=0).all() and len(np.unique(ids))==len(ids) and (np.diff(t)>=0).all()
    legitimate=~y
    ex=counts(c,legitimate,c.max()+1)
    mixed=counts(c,y,c.max()+1)>0
    for model,seed,score in models:
        assert score.shape==y.shape and np.isfinite(score).all()
        roc=roc_auc_score(y,score)
        ap=average_precision_score(y,score)
        for k,v,n in account_precision(c,d,y,score):
            cp.append(dict(dataset=name,model=model,seed=seed,k=k,valid_days=n,mean_account_precision=v))
        for pct in (1,3,5,10):
            a=daily_flags(d,score,ids,pct)
            metrics.append(dict(dataset=name,entity_kind=entity_kind,model=model,seed=seed,budget=f'daily{pct}',
                                roc_auc=roc,ap=ap,**summarize(c,d,t,y,amt,a)))
        ret=np.zeros(len(y),bool)
        ix=np.flatnonzero(legitimate)
        ret[ix[np.lexsort((ids[ix],-score[ix]))[:retrospective_fp_budget(len(ix))]]]=True
        daily=daily_flags(d,score,ids,5)
        for point,action in [('retro_legit_2',ret),('daily5',daily)]:
            for bins in (5,50) if point=='retro_legit_2' else (5,):
                group=np.searchsorted(cuts[bins],amt,side='right')
                hour6=t%86400//21600 if name!='BankSim' else np.zeros(len(t),int)
                cell=(d*4+hour6)*bins+group
                combos=[('all',legitimate),('no_labelled_fraud',legitimate&~mixed[c])]
                for scope,subset in combos:
                    o,e=pair_counts(c[subset],d[subset],cell[subset],action[subset])
                    for (lo,hi),obs,expected,contributors in zip(BANDS,o.sum(0),e.sum(0),(o>0).sum(0)):
                        lag.append(dict(dataset=name,model=model,seed=seed,point=point,amount_bins=bins,scope=scope,
                                        from_day=lo,to_day=hi,observed=int(round(obs)),expected=expected,
                                        ratio=divide(obs,expected),entities_with_pairs=contributors))
                if bins!=5:
                    continue
                if not exact_ref:
                    continue
                allc=pd.factorize(c[legitimate],sort=True)[0]
                p0,p1=exact_zero_one(allc,cell[legitimate],action[legitimate])
                ids_leg=np.unique(c[legitimate])
                for label,eligible in [('5-19',(ex>=5)&(ex<=19)),('20+',ex>=20)]:
                    subset=legitimate&eligible[c]
                    if not subset.any():
                        continue
                    i=pd.factorize(c[subset],sort=True)[0]
                    n=int(i.max()+1)
                    k=counts(i,action[subset],n)
                    for scheme in ['context_whole','context_by_exposure']:
                        if scheme=='context_whole':
                            expect=float((1-p0-p1)[eligible[ids_leg]].sum())
                            row=dict(expected_U2=expect,excess_U2_pp=100*((k>=2).sum()-expect)/n)
                        else:
                            h,_=ref(i,cell[subset],action[subset],d[subset])
                            x=np.arange(len(h))
                            expect=float(h[2:].sum())
                            row=dict(expected_U2=expect,excess_U2_pp=100*((k>=2).sum()-expect)/n,
                                     expected_T4=h@np.maximum(x-4,0),expected_E=h@np.maximum(x-1,0),
                                     expected_pairs=h@(x*(x-1)/2))
                        groups.append(dict(dataset=name,model=model,seed=seed,point=point,cohort=label,
                                           scheme=scheme,entities=n,fp=int(k.sum()),**burden(k),**row))
            if point=='daily5' and name=='FDH' and seed==101:
                know=c[np.flatnonzero(y)]
                j=pd.DataFrame(dict(holder=c,day=d,selected=action,false=action&~y))
                for mode in ('whole','clean'):
                    a=j if mode=='whole' else j.loc[~np.isin(c,know)]
                    days=a[a['false']].drop_duplicates(['holder','day']).groupby('holder').day.agg(['min','max'])
                    history.append(dict(dataset=name,model=model,scope=mode,span_ge7=((days['max']-days['min'])>=7).sum(),
                                        span_ge14=((days['max']-days['min'])>=14).sum()))

def exact_zero_one(c,stored_cell,a):
    """Stable P0/P1 convolution using the provided stratum sizes and counts."""
    from scipy.special import gammaln
    cell=pd.factorize(stored_cell,sort=True)[0]
    K=np.bincount(cell,weights=a).astype(int)
    M=np.bincount(cell)
    C=len(M)
    key,m=np.unique(c*C+cell,return_counts=True)
    e,s=np.divmod(key,C)
    def log_choose(count,draw):
        valid=(draw>=0)&(draw<=count)
        out=np.full(count.shape,-np.inf)
        out[valid]=gammaln(count[valid]+1)-gammaln(draw[valid]+1)-gammaln(count[valid]-draw[valid]+1)
        return out
    none=M[s]-K[s]
    denom=log_choose(M[s],m)
    p=np.exp(log_choose(none,m)-denom)
    q=np.exp(log_choose(K[s],np.ones_like(m))+log_choose(none,m-1)-denom)
    ix=np.arange(len(e))
    rank=ix-np.maximum.accumulate(np.where(np.r_[True,np.diff(e)>0],ix,0))
    p0=np.ones(c.max()+1)
    p1=np.zeros(c.max()+1)
    for j in range(rank.max()+1):
        mask=rank==j
        u=e[mask]
        p1[u]=p1[u]*p[mask]+p0[u]*q[mask]
        p0[u]*=p[mask]
    return p0,p1

def frame_fdh(root):
    raw=pd.read_csv(root/'inputs/Persistence/fdh_confirmation.csv',
                    usecols=['CUSTOMER_ID','TX_TIME_SECONDS','TX_AMOUNT','TX_FRAUD','TRANSACTION_ID'])
    raw=raw.rename(columns=dict(CUSTOMER_ID='entity',TX_TIME_SECONDS='seconds',TX_AMOUNT='amount',
                                TX_FRAUD='fraud',TRANSACTION_ID='event'))
    return raw.sort_values(['seconds','event']).reset_index(drop=True)

def cutpoints(train):
    a=train.loc[~train.fraud.astype(bool),'amount']
    return {k:np.quantile(a,np.arange(1,k)/k) for k in (5,50)}

def light_models(raw, features, categorical, train, audit):
    def prepare(x):
        return pd.get_dummies(x[features],columns=categorical,dtype=float).fillna(-999)
    x=prepare(raw.loc[train])
    s=StandardScaler().fit(x)
    z=s.transform(x)
    v=s.transform(prepare(raw.loc[audit]).reindex(columns=x.columns,fill_value=0))
    for model, clf in [('LR',LogisticRegression(max_iter=500)),('HGB',HistGradientBoostingClassifier(
            max_iter=70,max_leaf_nodes=15,early_stopping=False,random_state=101))]:
        clf.fit(z,raw.loc[train,'fraud'])
        yield model,101,clf.predict_proba(v)[:,1]

def main():
    from threadpoolctl import threadpool_limits
    threadpool_limits(2)
    parser=argparse.ArgumentParser()
    parser.add_argument('--workspace',type=Path,default=Path.cwd())
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--ieee',action='store_true')
    args=parser.parse_args()
    if args.output.exists(): raise FileExistsError('Choose a new output directory')
    root=args.workspace
    out=[[] for _ in range(5)]
    d=frame_fdh(root)
    s=next((root/'work/FDH').glob('*/run/checkpoints/scores'))
    models=[(m,seed,np.load(s/f'{m}__{seed}.npz')['audit'])
            for m in ('LogisticRegression','RandomForest','LGBM-Base') for seed in (101,202,303,20260916)]
    assert len(d)==1754155 and d.iloc[-297377:].fraud.sum()==2636
    run_dataset('FDH','synthetic_entity',d.iloc[-297377:],models,cutpoints(d.iloc[:-594137]),out)
    print('FDH complete',flush=True)
    d=pd.read_csv(root/'inputs/Persistence/bs140513_032310.csv.zip').rename(columns={'customer':'entity','amount':'amount'})
    d['event']=np.arange(len(d))
    d['seconds']=d.step*86400
    d=d.sort_values(['seconds','event'])
    train=d.step<=117
    audit=d.step>=149
    models=light_models(d,['amount','age','gender','category'],['age','gender','category'],train,audit)
    run_dataset('BankSim','synthetic_entity_day_only',d.loc[audit],models,cutpoints(d.loc[train]),out)
    print('BankSim complete',flush=True)
    if args.ieee:
        cols=['TransactionID','TransactionDT','TransactionAmt','isFraud','card1','card2','card3','card5','addr1','ProductCD','dist1']
        with zipfile.ZipFile(root/'inputs/train_transaction.csv.zip') as archive:
            with archive.open('train_transaction.csv') as source:
                d=pd.read_csv(source,usecols=cols)
        d=d.rename(columns=dict(TransactionID='event',TransactionDT='seconds',
                                TransactionAmt='amount',isFraud='fraud')).sort_values(['seconds','event'])
        keys=['card1','card2','card3','card5','addr1']
        # Drop incomplete linkage for the primary proxy run.
        d=d.dropna(subset=keys).copy()
        d['entity']=pd.factorize(pd.MultiIndex.from_frame(d[keys]),sort=True)[0]
        d['hour']=(d.seconds%86400)//3600
        day=d.seconds//86400
        train=day<=day.max()-62
        audit=day>=day.max()-30
        models=light_models(d,['amount','dist1','ProductCD','hour'],['ProductCD'],train,audit)
        run_dataset('IEEE-CIS','complete_card_address_proxy',d.loc[audit],models,cutpoints(d.loc[train]),out,False)
        print('IEEE-CIS complete',flush=True)
    args.output.mkdir(parents=True,exist_ok=False)
    for name,items in zip(('metrics','lag','reference','account_precision','span'),out):
        pd.DataFrame(items).to_csv(args.output/(name+'.csv'),index=False)
if __name__=='__main__':
    main()
