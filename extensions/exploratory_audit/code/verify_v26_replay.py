"""Compare the candidate's independent FDH run and sensitivity against archived results."""
from pathlib import Path
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent.parent
a=R/'results'; b=R/'history/v26_replay'
for fname in ['metrics.csv','reference.csv','span.csv','lag.csv','account_precision.csv']:
    x=pd.read_csv(a/fname);y=pd.read_csv(b/fname)
    if 'dataset' in x: x=x[x.dataset=='FDH']
    pd.testing.assert_frame_equal(x.reset_index(drop=True),y.reset_index(drop=True),check_dtype=False,rtol=1e-9,atol=1e-9)
    print(fname, len(y), 'PASS')
d=pd.read_csv(a/'amount_partition_sensitivity.csv')
assert len(d)==240 and not d.duplicated(['model','seed','point','bins','scheme']).any()
r=pd.read_csv(b/'reference.csv')
r=r[r.cohort=='5-19'].merge(d[d.bins==5],on=['model','seed','point','scheme'],suffixes=('_old','_new'),validate='one_to_one')
assert len(r)==48
np.testing.assert_allclose(r.expected_U2_old,r.expected_U2_new,atol=1e-8,rtol=1e-9)
mask=r.expected_pairs_old.notna()
np.testing.assert_allclose(r.expected_pairs_old[mask],r.expected_pairs_new[mask],atol=1e-8,rtol=1e-9)
print('Sensitivity grid and five-bin historical agreement PASS')
