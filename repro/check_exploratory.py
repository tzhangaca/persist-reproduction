"""Run standalone exploratory checks without mutating distributed results."""
import subprocess, sys, tempfile, hashlib, json
from pathlib import Path
import pandas as pd
from pandas.testing import assert_frame_equal
ROOT=Path(__file__).resolve().parents[1]
EXT=ROOT/'extensions'/'exploratory_audit'
def run(name,*args):
    subprocess.run([sys.executable,'-B',str(EXT/'code'/name),*map(str,args)],check=True)
def hashes():
    return {x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in (EXT/'results').glob('*.csv')}
def same(a,b):
    assert_frame_equal(pd.read_csv(a),pd.read_csv(b),check_exact=False,rtol=1e-10,atol=1e-10)
def main():
    before=hashes()
    frozen=json.loads((ROOT/'expected'/'results.json').read_text())
    records=[]
    for label,field,runs in (
        ('RQ1','family',frozen['rq1_cross_family']['runs']),
        ('RQ2','configuration',frozen['rq2']['model_runs']),
        ('RQ3 full','model',frozen['rq3']['full_base_runs']),
        ('RQ3','model',frozen['rq3']['runs'])):
        records += [dict(analysis=label,model=x[field],seed=x['seed'],**x['score_tail_diagnostics']) for x in runs]
    df=pd.DataFrame(records)
    saved=pd.read_csv(EXT/'results'/'FDH_Frozen_Score_Tail_Diagnostics.csv')
    assert len(df)==len(saved)==36
    assert_frame_equal(df[saved.columns].sort_values(['analysis','model','seed']).reset_index(drop=True),saved.sort_values(['analysis','model','seed']).reset_index(drop=True),check_exact=False,rtol=1e-10,atol=1e-10)
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)
        run('test_compare.py')
        run('test_cli.py')
        run('burden_profile.py','--toy')
        run('verify_v25_tables.py','--output',out/'tables')
        for name in ('v25_selected_exact_check.csv','v25_reference_summary.csv'):
            same(out/'tables'/name,EXT/'results'/name)
        run('summarize_pairs.py','--output',out/'pairs')
        for name in ('paired_metric_diffs.csv','paired_order_summary.csv'):
            same(out/'pairs'/name,EXT/'results'/name)
        run('policy.py','--historical-only','--output',out/'policy')
        for name in ('claude_checks.csv','claude_policy_world_deltas.csv'):
            same(out/'policy'/name,EXT/'results'/name)
        # The multiheader summary uses a multi-row CSV header; compare its complete bytes.
        left=pd.read_csv(out/'policy'/'claude_policy_summary.csv',header=[0,1],index_col=[0,1,2]); right=pd.read_csv(EXT/'results'/'claude_policy_summary.csv',header=[0,1],index_col=[0,1,2])
        assert_frame_equal(left,right,check_exact=False,rtol=1e-10,atol=1e-10)
        run('offline_report.py',EXT/'code'/'example_events.csv',out/'demo','--flag','flags_A','--flag','flags_B')
        metrics=pd.read_csv(out/'demo'/'metrics.csv').set_index('model')
        assert metrics.loc['flags_A','U2']==1 and metrics.loc['flags_B','U2']==0
        run('replay_fdh.py','--help')
    assert before==hashes()
    print('PASS: 108-allocation and histogram fixtures, CLI validation, seven archived table/matrix/policy comparisons and 36 saved score-tail rows, synthetic example, unchanged aggregate files. Full data/score replay not run.')
if __name__=='__main__':main()
