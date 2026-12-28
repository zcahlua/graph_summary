"""E8a only. Standalone double-star fixed-length checks, Python >= 3.9.
The local conditional-moment functions come from the 08 finite_graph.py.
Catalogs are the path_bits.BASE integer weights. The double-star experiment
follows verify_prechecks.py, with additional witnesses and exact reporting.
"""
from collections import Counter
from functools import lru_cache
from itertools import combinations, product
from fractions import Fraction as F
from math import comb,prod
import json

def incident(n,edges):
    out=[[] for _ in range(n)]
    nb=0
    for i,j,w in edges:
        for _ in range(w):
            out[i].append((j,nb));out[j].append((i,nb));nb+=1
    return out

@lru_cache(None)
def local(w,m,d,kind):
    r=sum(w);z=r**m;S=sum(x*x for x in w)
    def M(x,l,a):
        return sum(comb(l,k)*x**k*(r-x)**(l-k)*(k+a)**d for k in range(l+1))
    if kind=='one':return z
    if kind=='eq':return S*r**(m-2)
    if kind=='center':return sum(x*M(x,m-1,1) for x in w)
    if kind=='linked':return sum(x*x*M(x,m-2,2) for x in w)
    if kind=='extra':
        return sum(x*(x*x*M(x,m-3,3)+(S-x*x)*M(x,m-3,1)) for x in w)
    assert kind=='return' and m>=2
    # Given counts, the two distinguished events are ordered draws without replacement.
    score=0
    for i,x in enumerate(w):
        for k in range(1,m+1):
            weight=comb(m,k)*x**k
            score+=weight*(r-x)**(m-k)*(k-1)*k**(2*d+1)
            for j,y in enumerate(w):
                if i==j:continue
                score+=weight*k**(d+1)*sum(comb(m-k,l)*y**l*(r-x-y)**(m-k-l)*l**(d+1)
                    for l in range(1,m-k+1))
    assert score%(m*(m-1))==0
    return score//(m*(m-1))

@lru_cache(None)
def terms(n,edges):
    adj=incident(n,edges)
    cases=Counter()
    for a in range(n):
        for b,e in adj[a]:
            for c,f in adj[b]:
                for g,h in adj[c]:
                    kinds=['one']*n
                    if a==g:
                        assert e!=h
                        kinds[a]='return'
                    else:kinds[a]=kinds[g]='center'
                    for u,j,k in [(b,e,f),(c,f,h)]:
                        if j==k:continue
                        if u in (a,g):
                            assert a!=g
                            kinds[u]='linked' if (e if u==a else h) in (j,k) else 'extra'
                        else:kinds[u]='eq'
                    cases[((a,g),tuple(kinds))]+=1
    return tuple(len(x) for x in adj),cases
def calc(W,d,edges):
    degrees,cases=terms(len(W),tuple(edges))
    assert sum(degrees)<=4*d+4
    assert all(len(row)<=2*d+1 for row in W)
    den=prod(sum(w)**m for w,m in zip(W,degrees))
    res=Counter()
    for (ends,kinds),count in cases.items():
        res[ends]+=count*prod(local(w,m,d,k) for m,w,k in zip(degrees,W,kinds))
    return F(sum(res.values()),den),res,degrees


BASE = ((120,60,20),(119,66,15),(121,57,22),(123,57,20))
EDGES = [(0,1),(0,2),(1,3),(1,4)]


def structural_roles():
    adj = incident(5,[(u,v,1) for u,v in EDGES])
    labels = [0]*5
    roles = {}
    for depth in range(3):
        roles['L'+str(depth)] = tuple(labels)
        seen = {}
        keys = [(labels[i],tuple(sorted(labels[j] for j,_ in ns)))
                for i,ns in enumerate(adj)]
        labels = [seen.setdefault(x,len(seen)) for x in keys]
    roles['independent'] = tuple(range(5))
    assert list(roles.values())==[(0,0,0,0,0),(0,1,2,2,2),(0,1,2,3,3),(0,1,2,3,4)]
    return roles


def verify():
    if not __debug__:
        raise RuntimeError('Do not use -O')
    queries=[q for q in product(range(1,6),repeat=4) if sum(q)<=8]
    assert len(queries)==70 and all(sum(w)==200 for w in BASE)
    inputs=list(product(range(3),repeat=5))
    table=[]
    witnesses={}
    for q in queries:
        events=tuple((a,b,n) for (a,b),n in zip(EDGES,q))
        deg,ts=terms(5,events)
        cases=[(c,[[local(p,m,3,kind) for p in BASE] for m,kind in zip(deg,kinds)])
               for (_,kinds),c in ts.items()]
        def value(x):
            i,j,k,r,s=x
            return sum(n*a[i]*b[j]*c[k]*d[r]*e[s] for n,(a,b,c,d,e) in cases)
        row=[value(x) for x in inputs]
        for i in (0,47,142,242):
            assert calc(tuple(BASE[k] for k in inputs[i]),3,events)[0]*200**sum(deg)==row[i]
        assert min(row)>0
        table.append(row)
        for vertex,other in product(range(5),range(3)):
            x=[0]*5
            x[vertex]=3
            a=value(x)
            x[vertex]=other
            b=value(x)
            if 99*max(a,b)>101*min(a,b):
                witnesses.setdefault((vertex,other),dict(vertex=vertex,other='ABC'[other],
                                      query=list(q),lower_error=str(F(abs(a-b),a+b))))
    # If E has to be distinct from every ABC value at every position,
    # three symbols on ABCE would induce a two-symbol scheme on ABC.
    assert len(witnesses)==15
    results={}
    for label,t in structural_roles().items():
        candidates=[]
        for plan in product(range(3),repeat=len(set(t))):
            # Up to complements there are three nontrivial binary splits on ABC.
            isolate=tuple(plan[k] for k in t)
            classes={}
            for idx,x in enumerate(inputs):
                z=tuple(v==k for v,k in zip(x,isolate))
                classes.setdefault(z,[]).append(idx)
            lo=hi=1
            worst=None
            for q,row in zip(queries,table):
                for ids in classes.values():
                    ys=[row[i] for i in ids]
                    l,h=min(ys),max(ys)
                    if h*lo>hi*l:
                        lo,hi=l,h
                        worst=(q,inputs[ids[ys.index(l)]],inputs[ids[ys.index(h)]])
            candidates.append((F(hi-lo,hi+lo),isolate,worst))
        error,iso,triplet=min(candidates)
        assert error>F(1,100)
        percent=float(100*error)
        assert f"{percent:.6f}"==('1.201879' if label=='L0' else '1.068065')
        q,x1,x2=triplet
        results[label]=dict(roles=''.join(map(str,t)),binary_schemes=len(candidates),
                            one_bit_ABC_max_relative_exact=str(error),
                            one_bit_ABC_optimum_percent=percent,
                            isolated_at_each_node=''.join('ABC'[i] for i in iso),
                            worst_query=q,two_inputs_same_message=[''.join('ABC'[i] for i in x) for x in [x1,x2]],
                            minimum_symbols={'ABC':3,'ABCE':4},minimum_fixed_bits={'ABC':2,'ABCE':2})
    return dict(experiment='E8a',d=3,ordered_edges=EDGES,laws_over_200=BASE,queries=len(queries),
                ABC_tuples=len(inputs),ABC_table_entries=len(inputs)*len(queries),
                acceptance_target_percent=1,results=results,E_isolation=list(witnesses.values()))


if __name__=='__main__':
    print(json.dumps(verify(),indent=2,allow_nan=False))
