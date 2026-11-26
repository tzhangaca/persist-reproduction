"""Verify saved post-confirmatory entity bootstrap results; no model fit or resampling."""
import argparse,json,numpy as np
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument("--arrays",type=Path,required=True);p.add_argument("--results",type=Path,required=True);a=p.parse_args();z=np.load(a.arrays,allow_pickle=False);r=json.loads(a.results.read_text()); names=list(z["model_names"]); pairs=list(z["pair_names"]); assert z["multiplicities"].shape==(2000,4956);assert np.all(z["multiplicities"].sum(axis=1)==4956);assert np.allclose((z["observed"]-z["reference"])*100,z["excess_pp"],atol=1e-12,rtol=0)
counts={f"{m:.2f}":0 for m in (.5,.75,.82,1.)}
for q in r["pair_results"]:
 i=pairs.index(q["pair"]);left,right=q["pair"].split("__minus__"); x,y=names.index(left),names.index(right); d=z["paired_differences_pp"][:,i];assert np.allclose(d,z["excess_pp"][:,x]-z["excess_pp"][:,y],atol=1e-12,rtol=0);lo,hi=np.quantile(d,[.05,.95]);assert np.allclose([lo,hi],q["interval_90_pp"],atol=1e-12,rtol=0);assert abs(z["point_pair_differences_pp"][i]-q["point_difference_pp"])<1e-12
 for m in (.5,.75,.82,1.):
  k=f"{m:.2f}";eq=bool(lo>-m and hi<m);assert eq==q["equivalence"][f"margin_{k}_pp"];counts[k]+=eq
print(json.dumps({"verified_intervals":len(pairs),"equivalence_counts":counts},indent=2))
