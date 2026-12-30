"""Known-answer integration checks for the private local comparison module."""
import subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
def run(input_path,out,extra=(),ok=True):
 p=subprocess.run([sys.executable,'-B',str(HERE/'offline_report.py'),str(input_path),str(out),'--flag','flags_A','--flag','flags_B',*extra],capture_output=True,text=True)
 assert (p.returncode==0)==ok,p.stderr
 return p
def main():
 with tempfile.TemporaryDirectory() as d:
  d=Path(d); src=pd.read_csv(HERE/'example_events.csv')
  src['score_A']=np.arange(len(src),0,-1);src['score_B']=np.arange(len(src));f=d/'input.csv';src.to_csv(f,index=False)
  run(f,d/'out',('--score','score_A','--score','score_B'))
  z=pd.read_csv(d/'out/metrics.csv').set_index('model')
  assert z.loc['flags_A','U2']==1 and z.loc['flags_B','U2']==0
  assert z.loc['flags_A','roc_auc']==0 and z.loc['flags_B','roc_auc']==1
  assert pd.isna(z.loc['flags_A','afpr_static_tp'])
  assert z.loc['flags_B','account_precision_valid_days']==0
  assert pd.isna(z.loc['flags_B','account_precision_at_100'])
  run(f,d/'out2')
  assert pd.read_csv(d/'out2/metrics.csv').roc_auc.isna().all()
  # 92 calendar dates, elapsed duration <91 complete days
  bad=src.copy();bad['timestamp']='2026-01-01T23:00:00Z';bad.loc[7,'timestamp']='2026-04-02T00:00:00Z';bad.to_csv(f,index=False)
  assert 'calendar days' in run(f,d/'bad',ok=False).stderr
  bad=src.copy();bad.loc[1,'event_id']=bad.loc[0,'event_id'];bad.to_csv(f,index=False)
  assert 'duplicate event IDs' in run(f,d/'bad2',ok=False).stderr
  bad=src.copy();bad.loc[1,'entity_id']=None;bad.to_csv(f,index=False)
  assert 'complete nonempty' in run(f,d/'bad3',ok=False).stderr
  bad=src.copy();bad.loc[1,'flags_A']=2;bad.to_csv(f,index=False)
  assert 'exact 0/1' in run(f,d/'bad4',ok=False).stderr
 print('PASS: optional score AUC/AP; flag-only missing scores; zero denominator; insufficient account queue; 92-calendar-date rejection; duplicate/missing keys; nonbinary flags.')
if __name__=='__main__':main()
