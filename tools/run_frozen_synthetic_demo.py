#!/usr/bin/env python3
"""Synthetic-only RQ1/RQ2/RQ3 demo of the EXACT frozen training tree.
No raw data/model reuse, never a paper FDH result.
"""
import sys,json
from pathlib import Path
repo=Path(__file__).resolve().parents[1]/'frozen_repo'
sys.path.insert(0,str(repo/'src'))
import pandas as pd
from fp_persistence.config import load_manifest
from fp_persistence.confirmation import run_confirmation_frame,ExecutionControls
from fp_persistence.features import derive_common_temporal_features
rows=[]
start=pd.Timestamp('2025-01-01')
for day in range(100):
 for j in range(8):
  eid=day*8+j
  rows.append({'TRANSACTION_ID':eid,'TX_DATETIME':start+pd.Timedelta(days=day,hours=j*3),'CUSTOMER_ID':eid%40,'TX_AMOUNT':float(10+eid%17),'TX_FRAUD':int(eid%11==0),'__synthetic_fixture__':True})
frame=pd.DataFrame(rows)
frame=pd.concat([frame,derive_common_temporal_features(frame['TX_DATETIME'])],axis=1)
manifest=load_manifest(repo/'configs/implementation_manifest.yaml')
result=run_confirmation_frame(frame,environment='fraud_detection_handbook',manifest=manifest,controls=ExecutionControls(5,2026091601,5,2026091602,synthetic_fixture=True))
summary={'status':'PASS_SYNTHETIC_ONLY','input_events':len(frame),'rq1_runs':len(result['rq1_cross_family']['runs']),'rq2_model_runs':len(result['rq2']['model_runs']),'rq2_pairs':result['rq2']['pair_count'],'rq3_runs':len(result['rq3']['runs']),'total_fitted_model_runs':len(result['fitted_model_runs']),'paper_FDH_reproduction':False}
assert summary['rq1_runs']==12 and summary['rq2_model_runs']==12 and summary['rq2_pairs']==30 and summary['rq3_runs']==8 and summary['total_fitted_model_runs']==28
print(json.dumps(summary,indent=2))
