"""Independent upper-bound verifier for local ReLU, with exact integers.

Unlike relu_exact.py this works in [0,1]^5, eliminates by integer row operations,
never forms matrix minors and verifies the proposed ratio directly.
"""
from fractions import Fraction as F
from math import gcd, lcm
from itertools import combinations, product

AXES=tuple(range(5))


def ensure(ok, msg):
    if not ok:
        raise ArithmeticError(msg)


def reduce_section(rows,free,other):
    """Express the free variables in terms of remaining coordinates and a constant.
    Rows have the form a.x + c = 0. Return common-denominator expressions.
    """
    dim=len(free)
    a=[[r[j] for j in free]+[-r[j] for j in other]+[-r[-1]] for r in rows]
    for j in range(dim):
        p=next((i for i in range(j,dim) if a[i][j]),None)
        if p is None:
            return None
        a[p],a[j]=a[j],a[p]
        lead=a[j][j]
        for i in range(dim):
            c=a[i][j]
            if i==j or c==0:
                continue
            z=[x*lead-y*c for x,y in zip(a[i],a[j])]
            common=gcd(*z)
            if common==0:
                return None
            a[i]=[x//common for x in z]
    den=lcm(*(r[i] for i,r in enumerate(a)))
    if den==0:
        return None
    return den,[[x*(den//r[i]) for x in r[dim:]] for i,r in enumerate(a)]


def integral_affine(E,first,b,second,c):
    # activations are affine in y=(u+1)/2. Compose by Fraction products.
    p=[]
    for w,bias in zip(first,b):
        row=[sum(F(float(x))*F(float(z)) for x,z in zip(w,col)) for col in zip(*E)]
        p.append([2*v for v in row]+[F(float(bias))-sum(row)])
    scale=lcm(*(x.denominator for row in p for x in row))
    planes=[[int(x*scale) for x in row] for row in p]
    out=[[F(float(x))/scale for x in w]+[F(float(bias))] for w,bias in zip(second,c)]
    outscale=lcm(*(x.denominator for row in out for x in row))
    return planes,[[int(x*outscale) for x in row] for row in out],outscale


def generate(planes,d):
    # Ignore globally affine ReLU terms for subdivision only. Unlike the
    # generating solver, keep all five axes, except when axes are absent AND
    # angle dimensions make duplicate face searches prohibitive.
    active=[r for r in planes if r[5]+sum(min(x,0) for x in r[:5])<0<
            r[5]+sum(max(x,0) for x in r[:5])]
    nonzero=[j for j in AXES if any(r[j] for r in planes)]
    seen=set()
    for rank in range(min(d,len(nonzero),len(active))+1):
        for free in combinations(nonzero,rank):
            other=tuple(j for j in AXES if j not in free)
            signs=list(product((0,1),repeat=len(other)))
            for rows in combinations(active,rank):
                relation=reduce_section(rows,free,other)
                if relation is None:
                    continue
                denom,basis=relation
                for bits in signs:
                    pt=[0]*5
                    for j,v in zip(other,bits):
                        pt[j]=denom*v
                    for j,row in zip(free,basis):
                        val=row[-1]+sum(w*v for w,v in zip(row,bits))
                        if val<0 or val>denom:
                            break
                        pt[j]=val
                    else:
                        g=gcd(denom,*pt)
                        key=(denom//g,tuple(v//g for v in pt))
                        if key not in seen:
                            seen.add(key)
                            yield key


def upper_for_role(E,W1,b1,W2,b2,target):
    planes,out,S=integral_affine(E,W1,b1,W2,b2)
    mul=target.denominator
    cost=S*target.numerator
    best=[None]*10
    count=0
    for den,y in generate(planes,len(E)):
        count+=1
        hidden=[max(0,sum(x*v for x,v in zip(row,y))+row[-1]*den) for row in planes]
        for j in AXES:
            row=out[j]
            uj=2*y[j]-den
            value=sum(w*h for w,h in zip(row,hidden))+row[-1]*den
            err=mul*(value-S*uj)
            offset=cost*uj
            for idx,num in ((j,err-offset),(5+j,-err-offset)):
                prev=best[idx]
                if prev is None or num*prev[1]>prev[0]*den:
                    best[idx]=(num,den)
    ensure(count>=32,'all cube corners required')
    return [F(v,S*mul*d) for v,d in best],count


def certify_relu(numer,den,t,E,net,cert):
    target=F(cert['exact'])
    pieces={}
    visited=0
    for k in sorted(set(t)):
        pars=[v[k].detach().tolist() for v in (E,net.w,net.b,net.v,net.c)]
        pieces[k],n=upper_for_role(*pars,target)
        visited+=n
    peak=None
    for row in numer:
        by_role={k:0 for k in pieces}
        for role,w in zip(t,row):
            by_role[role]+=int(w)
        for j in range(10):
            d=sum(n*pieces[k][j] for k,n in by_role.items())/den-51*target
            peak=d if peak is None or d>peak else peak
    ensure(peak==0,'claimed ratio is not the tight upper bound')
    ensure((target<=F(1,100))==cert['passes'],'threshold flag')
    return visited
