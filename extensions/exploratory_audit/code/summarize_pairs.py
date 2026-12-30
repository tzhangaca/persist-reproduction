"""Enumeration of model pair rankings, within the same dataset, seed and daily quota."""
from itertools import combinations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=Path(__file__).resolve().parents[1]/'results'/'metrics.csv')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    a=pd.read_csv(args.input)
    cols=['tp','fp','U2','E','T4','pairs','U2_cross_day','afpr_static_tp','afpr_contacts_30d_any_alert',
          'adr_tp','vdr_any_alert_inclusive','clean_T4','mixed_T4']
    rows=[]
    for (ds,seed,budget),group in a.groupby(['dataset','seed','budget']):
        for x,y in combinations(group.to_dict('records'),2):
            r=dict(dataset=ds,seed=seed,budget=budget,left=x['model'],right=y['model'])
            r.update({col:x[col]-y[col] for col in cols})
            rows.append(r)
    pairs=pd.DataFrame(rows)
    pairs.to_csv(out/'paired_metric_diffs.csv',index=False)
    stats=[]
    for name in ['U2','E','pairs','U2_cross_day','afpr_static_tp','afpr_contacts_30d_any_alert']:
        for ds,grp in [('all',pairs),*pairs.groupby('dataset')]:
            x=grp[name].to_numpy()*grp.T4.to_numpy()
            valid=np.isfinite(x)
            stats.append(dict(metric=name,dataset=ds,comparisons=len(x),opposite=int((x[valid]<0).sum()),
                             aligned=int((x[valid]>0).sum()),tie=int((x[valid]==0).sum()),undefined=int((~valid).sum())))
    pd.DataFrame(stats).to_csv(out/'paired_order_summary.csv',index=False)

if __name__=='__main__':
    main()
