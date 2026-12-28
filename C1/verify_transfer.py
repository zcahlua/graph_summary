"""Two tight bounds and an independent full enumeration for 64 fixed cases.

Only NumPy is needed. The 16 prior heads are reconstructed from the explicit
leaf choices, compared to the earlier exhaustive result, and never trained.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path
import json
import numpy as np


def verify():
    if not __debug__:
        raise RuntimeError("Run without -O")
    root=Path(__file__).resolve().parent
    graph=json.loads((root/'checks/structure.json').read_text())
    records={r['roles'] for r in graph['transfer']['rows']}
    edges=list(enumerate([0,1,2,2,3,4,4,6,6,8,9],10))+[(i,i+1) for i in range(9)]
    a=np.zeros((21,21),dtype=np.int64)
    for i,j in edges:
        a[i,j]=a[j,i]=1
    assert list(a.sum(1)[:10])==list(map(int,'2343424232'))
    p12=a*(12//a.sum(1))[:,None]
    heads=[]
    for j1,j3,j6,j8 in product((0,2),(0,2),(1,3),(1,3)):
        heads.append(list(map(int,'0101212323'))+[4,j1,1,1,j3,1,1,j6,j6,j8,4])
    assert {''.join(map(str,t)) for t in heads}==records
    # For each of the 100000 ordered 2-omissions, each of five coordinates
    # corresponds to a bitmask of roles which omit that coordinate.
    masks=np.array([[int(j in pair) for j in range(5)] for pair in combinations(range(5),2)])
    omit=masks[np.array(list(product(range(10),repeat=5)))]
    pattern=np.array([1,2,4,8,16])@omit
    subsets=np.array([[(x>>j)&1 for j in range(5)] for x in range(32)])
    assert pattern.shape==(100000,5)
    table=[]
    counts=Counter()
    for s in (1,3):
        numer=np.linalg.matrix_power(p12,s)+12**s*np.eye(21,dtype=np.int64)
        den=2*(12**s)
        assert np.all(numer.sum(axis=1)==den)
        # Section 6.2 leaf example, including backtracking.
        assert [(i,F(int(x),den)) for i,x in enumerate(numer[10]) if x]==(
            [(0,F(1,2)),(10,F(1,2))] if s==1 else
            [(0,F(1,3)),(2,F(1,12)),(10,F(1,2)),(11,F(1,12))])
        for index,head in enumerate(heads):
            for swapped in (False,True):
                t=head.copy()
                if swapped:
                    t[0],t[9]=t[9],t[0]
                # Bounds: use only 10 role-pair weights and a designated mask.
                W=np.column_stack([numer[:,np.array(t)==j].sum(1) for j in range(5)])
                pair={p:int(W[:,p].sum(1).max()) for p in combinations(range(5),2)}
                lower,triangle=max((min(pair[p] for p in combinations(tri,2)),tri)
                                   for tri in combinations(range(5),3))
                upper=max(pair[p] for p in pair if p[1]-p[0] in (2,3))
                # Direct search uses all subsets and no triangle bound.
                mass=(numer@subsets[:,t].T).max(0)
                values=mass[pattern].max(1)
                assert int(values.min())==lower==upper
                alpha=F(upper,den)
                er=alpha/(50+alpha)
                if swapped:
                    expected=F(3,203) if s==1 else F(1,61)
                elif s==1 or (head[11]==0 and head[19]==3):
                    expected=F(1,101)
                else:
                    expected=F(7,607)
                assert er==expected
                counts[(s,swapped,str(er))]+=1
                table.append(dict(operator=s,id=index,swapped=swapped,roles=''.join(map(str,t)),
                                  lower_triple=list(triangle),
                                  pair_mass={str(i)+str(j):str(F(x,den)) for (i,j),x in pair.items()},
                                  max_mass=str(alpha),optimal_error=str(er),percent=float(100*er),
                                  optimal_omission_tables=int((values==upper).sum())))
    assert len(table)==64
    return dict(scope='fixed T_A, 16 old heads and their endpoint swaps, width three, J.5',
                checked_assignments=len(table)*len(pattern),
                summary=[dict(s=s,swapped=b,exact=e,n=k) for (s,b,e),k in sorted(counts.items())],
                records=table)


if __name__=='__main__':
    print(json.dumps(verify(),indent=2))
