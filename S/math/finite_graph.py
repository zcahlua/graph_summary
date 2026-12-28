"""Exact finite conditional tree expectations by locally conditioning on three walk events."""
from collections import Counter
from functools import lru_cache
from itertools import product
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
def brute(W,d,edges):
    n=len(W);cnt=0;num=0;den=0
    events=[(i,j) for i,j,m in edges for _ in range(m)]
    for end in product(*[range(len(W[u])) for e in events for u in e]):
        cnt+=1
        val=1;deg=Counter();E=[]
        for k,(i,j) in enumerate(events):
            u,v=(i,end[2*k]),(j,end[2*k+1])
            val*=W[i][end[2*k]]*W[j][end[2*k+1]]
            deg[u]+=1;deg[v]+=1;E.append((u,v))
        init={u:v**d for u,v in deg.items()};h=init
        for _ in range(3):
            step=Counter()
            for u,v in E:step[u]+=h[v];step[v]+=h[u]
            h=step
        num+=val*sum(h[x]*y for x,y in init.items());den+=val
    return F(num,den),cnt
def graphsets():
    left=[(i,j) for i in (0,3,4) for j in (1,2,5)]
    right=[(0,1),(0,2),(1,2),(3,4),(3,5),(4,5),(0,3),(1,4),(2,5)]
    return [[(i,j,10 if (i,j)==(0,1) else 4 if (i,j)==(0,2) else 1) for i,j in group]
             for group in (left,right)]
def experiment():
    tiny=[[(0,1,2),(0,2,1)],[(0,1,2),(0,2,1),(1,2,1)],[(0,1,1),(1,2,1),(2,0,1),(0,3,2)],
          [(0,1,1),(1,2,1),(2,3,1),(3,0,1),(1,3,1)]]
    total=0
    for edges in tiny:
        n=1+max(max(i,j) for i,j,w in edges)
        test=[(u+1,u+3) for u in range(n)]
        for d in [2,3,4]:
            ans,cnt=brute(test,d,edges);total+=cnt
            assert ans==calc(test,d,edges)[0]
    plus=tuple(i for i in range(16) if bin(i).count('1')%2==0)
    minus=tuple(i for i in range(16) if bin(i).count('1')%2)
    assert all(sum(x**k for x in plus)==sum(x**k for x in minus) for k in range(4))
    m=lambda k:F(sum(x**k for x in plus),sum(x**k for x in minus))
    target=[m(15)*m(12),m(15)]
    reports=[]
    for idx,edges in enumerate(graphsets()):
        for d in (10,20,40,80,160,320,640,1280):
            ff={}
            for i,j in product([0,1],repeat=2):
                p=[(minus,plus)[i],(minus,plus)[j]]+[(1,)]*4
                y,res,deg=calc(p,d,edges)
                assert deg==(15,12,6,3,3,3)
                w=res[0,1]+res[1,0] if idx==0 else res[0,0]
                ff[i,j]=(y,F(w,sum(res.values())))
            xx=ff[0,0][0]
            q=ff[1,1][0]/xx
            r=ff[0,1][0]/xx
            rel=abs(q/target[idx]-1)
            if d>=640:assert rel<F(1,10**11)
            reports.append(dict(topology=('K33','prism')[idx],d=d,ratio=float(q),
                one_label_ratio=float(r),one_label_obstruction=(99*r>101),
                limiting_ratio=float(target[idx]),relative_gap=float(rel),
                min_channel_fraction=float(min(pair[1] for pair in ff.values()))))
    return dict(direct_cases=len(tiny)*3,assignments=total,parts=[plus,minus],ratios=[str(x) for x in target],
                grid=reports)
if __name__=='__main__':print(json.dumps(experiment(),indent=2))
