"""Exact expectations under independent, fixed-count, within-stratum randomization."""
import numpy as np
from scipy.special import gammaln

def _lc(n,k):
    n,k=np.broadcast_arrays(n,k)
    out=np.full(n.shape,-np.inf)
    ok=(k>=0)&(k<=n)
    a,b=n[ok].astype(float),k[ok].astype(float)
    out[ok]=gammaln(a+1)-gammaln(b+1)-gammaln(a-b+1)
    return out

def exact_expectations(entity,stratum,flag):
    """Return per-entity reach, U2, excess-count and pair expectations.

    Inputs are nonnegative, contiguous integer entity and stratum codes,
    and binary flags on eligible legitimate events. Entities absent from
    the supplied population are intentionally excluded.
    """
    e,s,f=map(np.asarray,(entity,stratum,flag))
    if e.ndim!=1 or s.shape!=e.shape or f.shape!=e.shape or not len(e):
        raise ValueError("nonempty equal-length one-dimensional arrays required")
    for a in (e,s):
        if a.dtype.kind not in "iu" or a.min()!=0 or len(np.unique(a))!=int(a.max())+1:
            raise ValueError("entity and stratum codes must be contiguous integers")
    if not np.isin(f,[0,1]).all(): raise ValueError("flags must be binary")
    N,S=int(e.max())+1,int(s.max())+1
    M=np.bincount(s); K=np.bincount(s,weights=f).astype(np.int64)
    keys,m=np.unique(np.column_stack([e,s]),axis=0,return_counts=True)
    i,j=keys.T; a,b=M[j],K[j]
    d=_lc(a,m)
    l0=_lc(a-b,m)-d
    l1=np.full(len(m),-np.inf)
    pos=b>0
    l1[pos]=np.log(b[pos])+_lc((a-b)[pos],m[pos]-1)-d[pos]
    zero=~np.isfinite(l0)
    nz=np.bincount(i,weights=zero,minlength=N)
    L=np.bincount(i,weights=np.where(zero,0,l0),minlength=N)
    # Grouped logsumexp for the one-hit probability; no overflow of P1/P0.
    term=np.full(len(m),-np.inf)
    ok=(~zero)&(nz[i]==0)
    term[ok]=L[i[ok]]+l1[ok]-l0[ok]
    ok=zero&(nz[i]==1)
    term[ok]=L[i[ok]]+l1[ok]
    P1=np.bincount(i,weights=np.exp(np.minimum(term,0)),minlength=N)
    P0=np.where(nz==0,np.exp(np.minimum(L,0)),0.)
    reach=np.clip(1-P0,0,1)
    u2=np.clip(1-P0-P1,0,1)
    mu=m*b/a
    means=np.bincount(i,weights=mu,minlength=N)
    sq=np.bincount(i,weights=mu*mu,minlength=N)
    joint=b*(b-1.)/np.maximum(a*(a-1.),1)
    pairs=np.maximum(0,(means*means-sq)/2+np.bincount(i,weights=m*(m-1.)/2*joint,minlength=N))
    return dict(reach=reach,U2=u2,E=np.maximum(0,means-reach),pairs=pairs,
                movable=(K[s]>0)&(K[s]<M[s]))
