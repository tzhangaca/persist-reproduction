"""Reconstruct V25 descriptive tables from retained Phase 2 aggregate results."""
import csv
import argparse
from pathlib import Path
root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
args.output.mkdir(parents=True,exist_ok=False)
def read(name):
    with (root/'results'/name).open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
r=[x for x in read('reference.csv') if x['dataset']=='FDH' and x['cohort']=='5-19']
m=read('metrics.csv')
rows=[]
for model,expected in [('LogisticRegression',(388,96,452,1864,1529,8195,90560)),('LGBM-Base',(361,90,325,2411,1747,7319,76530))]:
    a,b=[next(x for x in r if x['model']==model and x['seed']=='101' and x['point']=='daily5' and x['scheme']==s) for s in ('context_whole','context_by_exposure')]
    z=next(x for x in m if x['dataset']=='FDH' and x['model']==model and x['seed']=='101' and x['budget']=='daily5')
    assert tuple(int(b[k]) for k in ('fp','U2','pairs'))+tuple(int(z[k]) for k in ('reach','U2','T4','pairs'))==expected
    assert tuple(int(z[k]) for k in ('flags','tp','fp'))==(14853,779,14074)
    assert int(a['entities'])==int(b['entities'])==627
    for x in (a,b):
        assert abs(100*(float(x['U2'])-float(x['expected_U2']))/627-float(x['excess_U2_pp']))<1e-9
    ratio=float(b['pairs'])/float(b['expected_pairs'])
    rows.append(dict(model=model,observed_U2=b['U2'],context_expected=a['expected_U2'],within_expected=b['expected_U2'],allocation_pp=float(a['excess_U2_pp'])-float(b['excess_U2_pp']),pairs=b['pairs'],expected_pairs=b['expected_pairs'],pair_ratio=ratio))
    print(rows[-1])
with (args.output/'v25_selected_exact_check.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
summary=[]
for point in ('retro_legit_2','daily5'):
    a=[x for x in r if x['point']==point and x['scheme']=='context_whole']
    b=[x for x in r if x['point']==point and x['scheme']=='context_by_exposure']
    assert len(a)==len(b)==12
    assert {(x['model'],x['seed']) for x in a}=={(x['model'],x['seed']) for x in b}
    for key,vals in [('context_excess',[float(x['excess_U2_pp']) for x in a]),('within_excess',[float(x['excess_U2_pp']) for x in b]),('within_pair_ratio',[float(x['pairs'])/float(x['expected_pairs']) for x in b])]:
        summary.append(dict(point=point,diagnostic=key,n=len(vals),min=min(vals),max=max(vals),positive=sum(v>0 for v in vals)))
        print(summary[-1])
with (args.output/'v25_reference_summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)
print('PASS: archived aggregate arithmetic and table source checks; no event-level replay or inference.')
