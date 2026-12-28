"""Exact, finite statements on the three-block path. No floating-point tests.
Run with Python 3.9 or later from the verification directory.
"""
from itertools import product, combinations
from fractions import Fraction as F
from math import factorial, comb, prod
from functools import lru_cache
from finite_graph import calc

BASE = ((120,60,20),(119,66,15),(121,57,22),(123,57,20))

def falling(x,n):
    return prod(x-k for k in range(n))

def compositions(m,n):
    if n==1:
        yield (m,)
    else:
        for i in range(m+1):
            for tail in compositions(m-i,n-1):
                yield (i,)+tail

@lru_cache(maxsize=None)
def occupancy(p,m):
    """Conditional moments at one, two, or three specified event positions."""
    denom=sum(p)**m
    sums=[0]*3
    mass=0
    for N in compositions(m,len(p)):
        weight=factorial(m)//prod(factorial(i) for i in N)*prod(x**i for x,i in zip(p,N))
        mass+=weight
        Z=sum(i**4 for i in N)
        L=sum(i**3*i*(i-1) for i in N)
        sums[0]+=weight*Z
        sums[1]+=weight*L
        sums[2]+=weight*(Z*sum(i*(i-1) for i in N)-2*L)
    assert mass==denom
    return tuple(F(t,denom*falling(m,k)) if m>=k else F(0) for k,t in enumerate(sums,1))

def response(laws,x,y):
    a,b,c=occupancy(laws[0],x+y)
    f=F(0)
    for i,j,u,v in [(1,2,x,y),(2,1,y,x)]:
        l,h,q=occupancy(laws[i],u)
        s2=F(sum(z**2 for z in laws[j]),sum(laws[j])**2)
        f+=u*l*a+u*(u-1)*(l*b+h*a+h*b)+u*(u-1)*(u-2)*q*c
        f+=u*v*l*(b+(v-1)*s2*c)
    return 2*f

def queries(d):
    return [(x,y) for x in range(1,2*d+2) for y in range(1,2*d+3-x)]

def exact_table(laws,d,crosscheck=False):
    xs=list(product(range(len(laws)),repeat=3))
    rows=[]
    for x,y in queries(d):
        row=[]
        for ix in xs:
            p=tuple(laws[z] for z in ix)
            expected=calc(p,d,[(0,1,x),(0,2,y)])[0]
            if crosscheck:
                assert d==3 and expected==response(p,x,y),(ix,x,y)
            row.append(expected)
        rows.append(row)
    assert len(rows)==comb(2*d+2,2)
    return xs,rows

def extremes(xs,rows):
    best={}
    for i,j in combinations(range(len(xs)),2):
        # Compare cross-products as integers for speed.
        top,bot=1,1
        for row in rows:
            a,b=row[i],row[j]
            h=a.numerator*b.denominator
            l=b.numerator*a.denominator
            if l>h:h,l=l,h
            if h*bot>l*top: top,bot=h,l
        best[xs[i],xs[j]]=F(top,bot)
    return best

def optimum(n,ratios):
    alphabet=list(product([0,1],repeat=n-1))
    codes=[(0,)+v for v in alphabet]
    front=sorted(ratios.items(), key=lambda item:item[1],reverse=True)
    def score(p,q,r):
        return next(R for ((a,b,c),(e,f,g)),R in front
                    if p[a]==p[e] and q[b]==q[f] and r[c]==r[g])
    common=min((score(p,p,p),p) for p in codes)
    role=min((score(p,q,q),p,q) for p,q in product(codes,repeat=2))
    free=min((score(*v),v) for v in product(codes,repeat=3))
    return front[0][1],common,role,free

def error(r):return (r-1)/(r+1)

def check():
    assert __debug__
    xs,rows=exact_table(BASE,3,True)
    ratios=extremes(xs,rows)
    assert len(rows)*len(xs)==1792
    print('Independent occupancy and event calculations agree on all 1792 values.')
    cut=F(101,99)
    for n in (3,4):
        pairs={(i,j):v for (i,j),v in ratios.items() if max(i+j)<n}
        zero,shared,role,free=optimum(n,pairs)
        assert zero>cut and shared[0]>cut
        if n==3:
            assert role[0]==free[0]<cut
            assert role[1:]==((0,0,1),(0,1,0))
            assert role[0]==F(230233040783067368020524348737,225850238494724096000000000000)
            assert shared[0]==F(232180605396077803139297891801,225850238494724096000000000000)
        else:
            assert free[0]>cut
        print(n,'laws: shared, role and independent one-bit minimax errors (%)')
        print([float(100*error(x[0])) for x in (shared,role,free)])
        print('optimal roles',role[1:],'shared code',shared[1])
    def value(x,y,p):
        return rows[queries(3).index((x,y))][xs.index(tuple(p))]
    for u,v,w in [(0,1,(2,1)),(0,2,(7,1)),(1,2,(2,1))]:
        a,b=(value(*w,[i]*3) for i in (u,v))
        assert max(a,b)*99>min(a,b)*101
    for pos,w in [(0,(7,1)),(1,(7,1)),(2,(1,7))]:
        def out(i):
            p=[0,0,0];p[pos]=i
            return value(*w,p)
        assert all(out(3)*100>out(i)*105 for i in range(3))
    print('All shared-code collisions and single-position fourth-law obstructions verified.')
def controls():
    """A fixed four-law control, matched through order two."""
    expected={(8,1):0,(8,3):0,(8,10):0,(8,30):1,
              (16,1):0,(16,3):0,(16,10):0,(16,30):2}
    for d,a in product((8,16),(1,3,10,30)):
        laws=[tuple(400+a*i for i in (4*s,-2*s,-2*s,3*t,-t,-t,-t))+(400,)*(2*d-6)
              for s,t in product((-1,1),repeat=2)]
        assert len(set(sum(k*k for k in p) for p in laws))==1
        xs,rows=exact_table(laws,d)
        z,shared,role,free=optimum(4,extremes(xs,rows))
        assert shared[0]==role[0]==free[0]
        bits=0 if error(z)<=F(1,100) else (1 if error(shared[0])<=F(1,100) else 2)
        assert bits==expected[d,a]
        print('control',d,a,'queries',len(rows),'errors (%)',float(error(z)*100),float(error(shared[0])*100),'bits',bits,flush=True)

if __name__=='__main__':
    check()
    controls()
