"""Post-hoc feasibility checks independent of any learned head; no updates."""
import argparse
from itertools import combinations, permutations, product
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
from functools import lru_cache
from math import lcm

import numpy as np

import support as u
from frozen_encoder import legal_assignments


def masks_and_cycles():
    p=list(combinations(range(5),2))
    edges=set(tuple(sorted((i,(i+1)%5))) for i in range(5))
    cycles=set()
    for perm in permutations(range(5)):
        cycles.add(tuple(sorted(tuple(sorted((perm[i],perm[j]))) for i,j in edges)))
    assert len(cycles)==12
    bank=np.asarray(list(product(range(10),repeat=5)))
    pair_ok=np.array([[not set(x).intersection(y) for y in p] for x in p],dtype=bool)
    hits=np.zeros(len(bank),int)
    for circle in cycles:
        good=np.logical_and.reduce([pair_ok[bank[:,i],bank[:,j]] for i,j in circle])
        u.check(good.sum()==120,'unexpected number of pairs for a fixed cycle')
        hits+=good
    u.check(int(hits.max())==1 and int(hits.sum())==1440,'overlapping ring assignments')
    return dict(ordered_banks=len(bank),cycles=len(cycles),per_cycle=120,
                usable_supports=int((hits>0).sum()),upper_ideal_iid_initialization='9/625')


def run(out):
    u.verify(out)
    u.b_settings()
    sets=legal_assignments()
    N,den=u.exact.rational_operator(3)
    W=N@np.eye(5,dtype=np.int64)[sets]
    @lru_cache(None)
    def criterion(E):
        radii=[u.exact.local_message(a)[1] for a in E]
        sat=np.array([[int(v==1) for v in c] for c in radii],dtype=np.int64)
        dims=sat.sum(1)
        u.check(min(dims)>=2,'rank lower bound')
        eligible=99*(W@sat).max((1,2))<=50*den
        k=int(eligible.sum())
        success=0
        if k:
            scale=lcm(*(v.denominator for row in radii for v in row))
            vals=np.array([[int(x*scale) for x in row] for row in radii],dtype=object)
            mass=(W[eligible].astype(object)@vals).max((1,2))
            success=sum(99*int(v)<=50*den*scale for v in mass)
        return tuple(sorted(int(a) for a in dims)),k,success
    result=[]
    for j in u.read(out/'lock.json')['jobs']:
        if j['method'] not in ('sample','box'):
            continue
        states=u.states_from(out/(j['id']+'.pt'))
        for step,state in states.items():
            e=state['models']['codec']['E']
            key=tuple(tuple(tuple(row) for row in m) for m in e.tolist())
            dims,k,n=criterion(key)
            reason='excess_count' if max(dims)>2 else 'incompatible_sets' if k==0 else 'partial_loss' if n==0 else 'possible'
            result.append(dict(id=j['id'],step=step,seed=j['seed'],dims=dims,
                               compatible=k,feasible=n,reason=reason))
    summary={str(i):dict(Counter(x['reason'] for x in result if x['step']==i))
             for i in (0,100,300,600,900,1200)}
    return dict(mask_counts=masks_and_cycles(),distinct_banks=criterion.cache_info().currsize,
                summary=summary,records=result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    report=run(args.folder)
    u.save(args.out,report)
    print(report['mask_counts'],report['distinct_banks'],report['summary'])
