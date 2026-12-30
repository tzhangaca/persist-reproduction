"""Independent small known-answer checks. Run: python -B code/test_compare.py."""
import itertools
import numpy as np
from compare import pair_counts, exact_zero_one, summarize, contacts, BANDS, counts, retrospective_fp_budget
from policy import deferred_flags

def enumerate_reference(c,d,g,a):
    strata=[np.flatnonzero(g==x) for x in np.unique(g)]
    choices=[list(itertools.combinations(idx,int(a[idx].sum()))) for idx in strata]
    pairs_all=[]
    repeat=[]
    for draw in itertools.product(*choices):
        flags=sorted(j for cell in draw for j in cell)
        O=np.zeros((c.max()+1,len(BANDS)))
        for i,j in itertools.combinations(flags,2):
            if c[i]!=c[j]:
                continue
            gap=abs(d[j]-d[i])
            for m,(lo,hi) in enumerate(BANDS):
                if lo<=gap<=hi:
                    O[c[i],m]+=1
        pairs_all.append(O)
        repeat.append(np.bincount(c[flags],minlength=c.max()+1)>=2)
    return len(pairs_all),np.mean(pairs_all,axis=0),np.mean(repeat,axis=0)

def main():
    assert [retrospective_fp_budget(x) for x in (0,24,25,74,75,125)]==[0,0,1,1,2,3]
    for n in (294741,113746,76502):
        assert retrospective_fp_budget(n)==round(.02*n)

    c=np.array([0,0,0,1,1,1,0,0,1,1,1,0])
    d=np.array([0]*6+[1]*4+[3]*2)
    g=np.array([0]*3+[1]*3+[2]*4+[3]*2)
    a=np.array([1,1,0,1,0,0,0,1,1,0,0,1],bool)
    n,expect,ex_repeat=enumerate_reference(c,d,g,a)
    O,E=pair_counts(c,d,g,a)
    assert np.allclose(E,expect) and O.sum()==7
    z1,z2=exact_zero_one(c,g,a)
    assert np.allclose(1-z1-z2,ex_repeat)
    try:
        pair_counts(c,d,np.zeros_like(g),a)
    except ValueError:
        pass
    else:
        raise AssertionError('Accepted a cross-day stratum')
    _,E0=pair_counts(c,d,g,np.zeros_like(a))
    assert np.all(E0==0)
    # Same transactions and account-level decisions, different placement of mistakes.
    first=np.array([2,6,7,0])
    second=np.array([3,4,8,0])
    c2=np.repeat(np.arange(4),10)
    t=np.tile(np.arange(10),4)*86400+np.repeat(np.arange(4),10)
    ix=np.argsort(t,kind='stable')
    d2=t//86400
    y=(c2==3)&(d2==9)
    r=[]
    for k in (first,second):
        a2=(d2<k[c2])|y
        r.append(summarize(c2[ix],d2[ix],t[ix],y[ix],np.ones(40),a2[ix]))
    for k in ('afpr_static_tp','adr_tp','afpr_contacts_30d_any_alert','fp','reach','U2','E','pairs'):
        assert r[0][k]==r[1][k],k
    assert r[0]['T4']==5 and r[1]['T4']==4
    # Same daily budgets, opportunities, entity counts and total pairs,
    # but a different lag distribution under an identical reference.
    t1=np.repeat(np.arange(4),2)
    c1=np.tile([0,1],4)
    marks1=np.array([1,0,1,0,0,1,0,1],bool)
    marks2=np.array([1,0,0,1,0,1,1,0],bool)
    ea,xa=pair_counts(c1,t1,t1,marks1)
    eb,xb=pair_counts(c1,t1,t1,marks2)
    assert ea.sum()==eb.sum()==2 and np.allclose(xa,xb)
    assert ea[:,1].sum()==2 and eb[:,1].sum()==1
    assert np.array_equal(counts(c1,marks1,2),counts(c1,marks2,2))
    assert contacts(np.array([0]*4),np.array([0,1,86400,86401]),np.ones(4,bool),1,1).sum()==2
    assert np.isnan(summarize(c2[ix],d2[ix],t[ix],y[ix],np.ones(40),np.zeros(40,bool))['afpr_static_tp'])
    hit=deferred_flags(np.zeros(5,int),np.arange(5)*86400,np.array([0,0,1,0,0],bool),
                       np.full(5,.6),.5,.9,2)
    assert np.array_equal(hit,[1,0,0,1,0])
    print(f'PASS: {n} exact allocations; same-day and lag expectation; exact P0/P1; cross-day rejection; '
          'empty budget; matched trade-off T4=5 vs 4; timing identity; explicit AFPR undefined; policy delay.')
if __name__=='__main__':
    main()
