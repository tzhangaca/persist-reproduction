"""One synthetic FDH model, two fixed-score workflows and threshold sensitivity."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from compare import PACKAGE, frame_fdh, contacts, summarize, cutpoints, pair_counts

def deferred_flags(c,t,y,s,base,strict,days,feedback_delay=86400,confirmations=None):
    """Feedback scheduled after an accepted flag, visible only after its delay."""
    allow=np.ones(len(t),bool) if confirmations is None else confirmations
    until=np.full(c.max()+1,-1,dtype=np.int64)
    begins=until.copy()
    accepted=np.zeros(len(t),bool)
    # A score below both thresholds cannot affect output or state.
    for j in np.flatnonzero(s>=base):
        i=c[j]
        pending=t[j]<begins[i]
        active=begins[i]<=t[j]<until[i]
        if active and s[j]<strict:
            continue
        accepted[j]=True
        if days and not pending and not active and not y[j] and allow[j]:
            begins[i]=t[j]+feedback_delay
            until[i]=begins[i]+days*86400
    return accepted

def sample_rate_threshold(s,share):
    n=max(1,round(share*len(s)))
    return float(np.partition(s,len(s)-n)[-n])

def own_policy(root,out):
    d=frame_fdh(root).iloc[-594137:]
    v=296760
    c=pd.factorize(d.entity,sort=True)[0]
    t=d.seconds.to_numpy()
    day=(t//86400)-(t.min()//86400)
    y=d.fraud.to_numpy(dtype=bool)
    amt=d.amount.to_numpy()
    sroot=next((root/'work/FDH').glob('*/run/checkpoints/scores'))
    rows=[]
    for m in ['LogisticRegression','LGBM-Base']:
        z=np.load(sroot/f'{m}__101.npz')
        s=np.r_[z['validation'],z['audit']]
        assert len(s)==len(y)
        legit_scores=s[:v][~y[:v]]
        base=sample_rate_threshold(legit_scores,.02)
        strict=sample_rate_threshold(legit_scores,.005)
        baseline=s>=base
        target=int((baseline[:v]&~y[:v]).sum())
        rng=np.random.default_rng(4201)
        responders=rng.random(len(t))<.8
        grid=np.unique([base,*[sample_rate_threshold(legit_scores,r) for r in np.linspace(.02,.10,25)]])
        def record(kind,days,bt,st,vol,kept,feedback,delay):
            obs=d.iloc[v:]
            i=pd.factorize(obs.entity,sort=True)[0]
            audit=kept[v:]
            issued=vol[v:]
            result=summarize(i,day[v:],t[v:],y[v:],amt[v:],audit)
            row=dict(model=m,policy=kind,days=days,feedback=feedback,delay_hours=delay,base=bt,strict=st,
                     validation_baseline_fp=target,validation_fp=int((kept[:v]&~y[:v]).sum()),
                     kept_flags=int(audit.sum()),workflow_events=int(issued.sum()),
                     workflow_fraud_labeled_events=int((issued&y[v:]).sum()),
                     workflow_legit_events=int((issued&~y[v:]).sum()),
                     workflow_legit_per_1000=1000*(issued&~y[v:]).sum()/(~y[v:]).sum(),
                     E_per_1000=1000*result['E']/result['legit'],**result)
            rows.append(row)
        record('baseline',0,base,strict,baseline,baseline,'none',0)
        for days in [1,3,7,14,30]:
            # A: contact cadence applies after an idealized negative confirmation.
            # True-positive alerts still pass; actual contacts are unavailable.
            cad=contacts(c,t,baseline&~y,days,c.max()+1)
            record('notification_cadence_oracle',days,base,strict,cad|(baseline&y),baseline,'instant_oracle_legit',0)
            # B: one case per entity per fixed 24*h rolling interval, all flags retained.
            case=contacts(c,t,baseline,days,c.max()+1)
            record('case_dedup',days,base,strict,case,baseline,'none',0)
            a=deferred_flags(c,t,y,s,base,strict,days)
            record('strict_only',days,base,strict,a,a,'perfect_delayed_legit',24)
            # Evaluate a finite grid on validation. A monotone relationship is not assumed.
            candidates=[]
            for threshold in grid:
                a0=deferred_flags(c[:v],t[:v],y[:v],s[:v],threshold,strict,days)
                fp=int((a0&~y[:v]).sum())
                candidates.append((abs(fp-target),-float(threshold),threshold))
            chosen=min(candidates)[2]
            a=deferred_flags(c,t,y,s,chosen,strict,days)
            record('validation_fp_grid',days,chosen,strict,a,a,'perfect_delayed_legit',24)
            if days in (7,30):
                a=deferred_flags(c,t,y,s,chosen,strict,days,172800,responders)
                record('grid_frozen_feedback_stress',days,chosen,strict,a,a,'80pct_legit_response',48)
    pd.DataFrame(rows).to_csv(out/'policy_replay.csv',index=False)

def historical_summary(parent,out):
    p=pd.read_csv(parent/'worlds_policy.csv')
    columns=['wrong_per_1000','repeats_per_1000','customers_flagged','customers_5plus','fraud_caught_pct','fraud_value_pct']
    keys=['data','seed','inputs']
    base=p[p.rule=='none'].set_index(keys)[columns]
    flat=p.join(base, on=keys,rsuffix='_none')
    for c in columns:
        flat['delta_'+c]=flat[c]-flat[c+'_none']
    flat['relative_repeat_reduction']=1-flat.repeats_per_1000/flat.repeats_per_1000_none
    flat['w6_per_world_pass']=(flat.relative_repeat_reduction>=.25)&(flat.delta_fraud_caught_pct>=-2)
    flat.to_csv(out/'claude_policy_world_deltas.csv',index=False)
    display=['delta_'+c for c in columns]+['relative_repeat_reduction']
    sel=flat[flat.rule!='none']
    result=sel.groupby(['data','inputs','rule'])[display].agg(['count','mean','min','max'])
    result.to_csv(out/'claude_policy_summary.csv')
    w=pd.read_csv(parent/'worlds_without_fraud_customers.csv')
    z=pd.read_csv(parent/'worlds_measure.csv')
    rows=[]
    from scipy.stats import t
    for col,arr in [
        ('W1_base_G5',z.query("data=='fdh' and inputs=='base'").rr5_d7_30),
        ('W2_base_G50',z.query("data=='fdh' and inputs=='base'").rr50_d7_30),
        ('W3_CardSim_G5',z.query("data=='cardsim' and inputs=='base'").rr5_d7_30),
        ('W3_CardSim_G50',z.query("data=='cardsim' and inputs=='base'").rr50_d7_30),
        ('W4_legacy',z.query("data=='fdh' and inputs=='customer'").rr5_nofraud),
        ('W4_rebuilt',w.customer_nofraud_5_d7_30),
        ('W5_share_ratio',z.query("data=='fdh' and inputs=='customer'").eval('fraud_customers_flag_pct/fraud_customers_pay_pct')),
        ('W7_tail_U2_excess_pp',z.query("data=='fdh' and inputs=='base'").two_flag_excess_20plus_pp),
        ('W7_tail_lag_ratio',z.query("data=='fdh' and inputs=='base'").rr5_20plus)]:
        width=arr.sem()*t.ppf(.975,len(arr)-1)
        rows.append(dict(stat=col,worlds=len(arr),mean=arr.mean(),lo=arr.mean()-width,hi=arr.mean()+width))
    pd.DataFrame(rows).to_csv(out/'claude_checks.csv',index=False)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workspace',type=Path,default=Path.cwd())
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--historical-only',action='store_true',help='Recompute historical simulated-world summaries without original event data')
    a=parser.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    historical_summary(PACKAGE/'history/persist_phase1/results',a.output)
    if not a.historical_only:
        own_policy(a.workspace,a.output)

if __name__=='__main__':
    main()
