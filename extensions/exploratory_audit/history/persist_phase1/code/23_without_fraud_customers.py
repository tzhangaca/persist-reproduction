"""Handbook datasets without customers whose card was recently compromised; expected numbers rebuilt among the rest. Usage: python 23_without_fraud_customers.py <worlds folder> <out folder>"""
import sys, os, glob, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import recurrence as rr, repeat_burden as rb, common as cm
W, O_ = sys.argv[1:3]
DAY=86400; BANDS=[(0,0),(1,1),(2,6),(7,13),(14,30),(7,30)]; NM=["d0","d1","d2_6","d7_13","d14_30","d7_30"]; Q=[]
def sub(c,d,h,am,fl,keep,G=5,ex=None):
    c2=pd.factorize(c[keep])[0]; st=cm.strata(d[keep],h[keep],am[keep],G,None if ex is None else ex[keep]); r=rr.ratio(*rr.pairs(c2,d[keep],st,fl[keep],BANDS)); return r
for f in sorted(glob.glob(os.path.join(W,"fdh_*.npz"))):
    Z=np.load(f); y=Z["y_au"]; L=y==0; t=Z["t_au"]; day=(t//DAY)-(t.min()//DAY); hour=(t%DAY)//3600; t0=(t.min()//DAY-14)*DAY; bad=set()
    for k in ("va","au"): m=(Z[f"scen_{k}"]==3)&(Z[f"t_{k}"]>=t0); bad|=set(Z[f"cust_{k}"][m].tolist())
    c=Z["cust_au"][L]; keep=~np.isin(c,list(bad)); row=dict(seed=int(f[-8:-4]))
    for inp in ("base","customer"):
        fl=cm.top(Z[f"{inp}_au"].astype(float)[L],Z["id_au"][L],.02)
        for nm,kp in (("all",np.ones(len(c),bool)),("nofraud",keep)):
            for G in (5,50):
                r=sub(c,day[L],hour[L],Z["amt_au"][L],fl,kp,G)[0]
                for b,x in zip(NM,r): row[f"{inp}_{nm}_{G}_{b}"]=x
    Q.append(row)
Q=pd.DataFrame(Q)
Q.round(4).to_csv(os.path.join(O_,"worlds_without_fraud_customers.csv"),index=False); print(Q.mean().round(3).to_string())
