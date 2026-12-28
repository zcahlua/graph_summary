"""Finite 18-row reference table. Scale counts 15, unrelated to the event order d."""
import json
from collections import Counter
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, product
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'math'))
import extremal as ex

def tree(tag):
    word={'A':'2343424232','B':'2423234342'}[tag]
    graph,parents=ex.build(tuple(map(int,word)))
    assert len(graph)==21 and len(ex.edgesof(graph))==20
    return graph,parents

def controls(tag):
    g,parents=tree(tag)
    t2=list(map(int,{'A':'2121010202','B':'1020212101'}[tag]))
    t2.extend({2:0,3:2,4:1}[len(g[p])] for p in parents[10:])
    t3=list(map(int,'0101212323'))
    t3.extend(4 if p in (0,9) else t3[p+1] for p in parents[10:])
    t4=[p%2 if i<10 else 1-p%2 for i,p in enumerate(parents)]
    return {2:tuple(t2),3:tuple(t3),4:tuple(t4)}

@lru_cache(None)
def cover(edges,k):
    V=sorted({v for e in edges for v in e})
    maximal=[]
    for n in range(len(V),0,-1):
        for q in combinations(V,n):
            if any(set(q)<=set(x) for x in maximal):
                continue
            internal=[(q.index(i),q.index(j)) for i,j in edges if i in q and j in q]
            if any(all(colors[i]!=colors[j] for i,j in internal) for colors in product(range(k),repeat=n)):
                maximal.append(q)
    best=-1
    for patterns in combinations_with_replacement(range(len(maximal)),15):
        count=Counter(patterns)
        hits=[sum(count[j] for j,q in enumerate(maximal) if v in q) for v in V]
        if min(hits)>best:
            best=min(hits)
            witness=dict(maximal_sets=maximal,multiplicities=[count[j] for j in range(len(maximal))],
                         coverage=hits,minimum=best)
    assert min(witness['coverage'])==best and sum(witness['multiplicities'])==15
    return witness

def verify():
    data=[]
    for tag in ('A','B'):
        g,_=tree(tag)
        edges=ex.conflict(g)
        assert len(edges)==(45 if tag=='A' else 43) and {v for p in edges for v in p}==set(range(21))
        refs=controls(tag)
        for L,views in enumerate(ex.views(g,4)):
            if L<2: continue
            Q=ex.quotient(edges,views)
            girth=ex.odd_girth(Q)
            assert girth=={2:3,3:5,4:float('inf')}[L]
            for K in (3,4,5):
                # A cap is an upper bound on the number of roles. Use the shallow
                # triangle coloring if the 5-cycle map does not fit.
                level=2 if L==3 and K<5 else L
                t=refs[level]
                assert len(set(t))<=K and len(set(zip(views,t)))==len(set(views))
                image=tuple(sorted({tuple(sorted((t[i],t[j]))) for i,j in edges}))
                n={2:3,3:5,4:2}[level]
                assert set(image)=={tuple(sorted((j,(j+1)%n))) for j in range(n)}
                b1,b2=cover(image,1),cover(image,2)
                pair=(15-b1['minimum'],45-b2['minimum'])
                assert pair=={2:(10,35),3:(9,33),4:(8,30)}[level]
                if L==3 and K<5:
                    # Every proper image of a 5-cycle on <=4 vertices contains a triangle.
                    for z in product(range(K),repeat=5):
                        if any(z[i]==z[(i+1)%5] for i in range(5)): continue
                        im={tuple(sorted((z[i],z[(i+1)%5]))) for i in range(5)}
                        assert any(set(combinations(c,2))<=im for c in combinations(range(K),3))
                data.append(dict(graph='T_'+tag,L=L,K=K,roles=t,active=len(set(t)),edges=len(edges),
                                 views=len(set(views)),odd_girth=None if L==4 else girth,
                                 quotient=image,box=pair[0],mom=pair[1],cover_box=b1,cover_mom=b2))
    assert len(data)==18
    return dict(scales=15,scope="Integer coverage for two fixed trees. Conditional width comparison only.",rows=data)

if __name__=='__main__':
    assert __debug__
    print(json.dumps(verify(),indent=2))
