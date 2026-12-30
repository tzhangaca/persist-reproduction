"""Recompute exploratory FDH metrics from the exact generator CSV and score checkpoints.

This entry point uses the historical comparison algorithm unchanged. It accepts
explicit inputs, checks identity, and writes only to a new output directory.
"""
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from compare import PACKAGE, run_dataset, cutpoints
from threadpoolctl import threadpool_limits

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--scores',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--allow-regenerated-scores',action='store_true',help='Accept newly fitted score artifacts, record differences; do not treat as identical historical inputs.')
    a=p.parse_args()
    if a.output.exists():p.error('Choose a new output directory')
    with (PACKAGE/'INPUT_MANIFEST.csv').open(newline='') as f:
        hashes={x['artifact']:x['sha256'] for x in csv.DictReader(f)}
    data_hash=sha(a.data)
    if data_hash!=hashes['fdh_confirmation.csv']:p.error('FDH CSV hash mismatch; regenerate the pinned dataset as described in the root README')
    models=[];receipts=[]
    for model in ('LogisticRegression','RandomForest','LGBM-Base'):
        for seed in (101,202,303,20260916):
            file=a.scores/f'{model}__{seed}.npz'
            digest=sha(file)
            same=digest==hashes[file.name]
            if not same and not a.allow_regenerated_scores:p.error(f'{file.name}: historical score hash mismatch; use --allow-regenerated-scores only for new fits')
            with np.load(file,allow_pickle=False) as z:
                score=z['audit']
            if score.shape!=(297377,) or not np.isfinite(score).all():p.error(f'{file.name}: invalid audit scores')
            models.append((model,seed,score))
            receipts.append(dict(artifact=file.name,sha256=digest,matches_archived_file=same))
    d=pd.read_csv(a.data,usecols=['CUSTOMER_ID','TX_TIME_SECONDS','TX_AMOUNT','TX_FRAUD','TRANSACTION_ID'])
    d=d.rename(columns=dict(CUSTOMER_ID='entity',TX_TIME_SECONDS='seconds',TX_AMOUNT='amount',TX_FRAUD='fraud',TRANSACTION_ID='event')).sort_values(['seconds','event']).reset_index(drop=True)
    assert len(d)==1754155 and d.iloc[-297377:].fraud.sum()==2636
    out=[[] for _ in range(5)]
    with threadpool_limits(2):
        run_dataset('FDH','synthetic_entity',d.iloc[-297377:],models,cutpoints(d.iloc[:-594137]),out)
    a.output.mkdir(parents=True,exist_ok=False)
    for name,items in zip(('metrics','lag','reference','account_precision','span'),out):
        pd.DataFrame(items).to_csv(a.output/(name+'.csv'),index=False)
    (a.output/'input_receipt.json').write_text(json.dumps(dict(fdh_sha256=data_hash,scores=receipts,all_historical_hashes_match=all(x['matches_archived_file'] for x in receipts)),indent=2)+'\n')
if __name__=='__main__':main()
