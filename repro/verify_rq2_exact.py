from pathlib import Path
import csv, json
p=Path(__file__).resolve().parents[1]/"aggregate_results/RQ2_EXACT_REFERENCE_SENSITIVITY.csv"
rows=list(csv.DictReader(p.open())); assert len(rows)==30
out={}
for m,tag in [(0.5,"0_50"),(0.75,"0_75"),(0.82,"0_82"),(1.0,"1_00")]:
 a=[float(r["original_corrected_ci_90_low_pp"])>-m and float(r["original_corrected_ci_90_high_pp"])<m for r in rows]
 b=[float(r["analytic_reference_ci_90_low_pp"])>-m and float(r["analytic_reference_ci_90_high_pp"])<m for r in rows]
 assert a==b
 out[str(m)]={"original":sum(a),"analytic":sum(b),"changed":sum(x!=y for x,y in zip(a,b))}
assert [v["original"] for v in out.values()]==[2,8,8,12]
print(json.dumps(out,indent=2))
