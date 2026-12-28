"""Verify the seven finite bit costs. Standard library only. Python 3.9+.
Usage: python3 -I -B verify.py [catalog_certificate.zip]
No saved weights, training code, network access or writable output are needed.
"""
import hashlib
import json
from itertools import combinations, product
from math import comb, gcd
from pathlib import Path
import sys
from zipfile import ZipFile

# This verifier uses decimal intervals, finite differences of a power, and no search.
SCALE=10**32
XSET=tuple(range(33,0,-1))
def require(test):
    if not test:
        raise ValueError('Certificate check failed')
def difference(b,j):
    return sum((-1)**(j-k)*comb(j,k)*(b+k)**16 for k in range(j+1))
DIFF={b:tuple(difference(b,j)for j in range(17))for b in (1,2,3)}
def integer_tables(law):
    require(len(law)==33 and all(type(x)is int and x>0 for x in law))
    require(gcd(*law)==1 and sorted(law)==law)
    t=sum(law)
    tpow=[t**j for j in range(35)]
    h=[sum(x**j for x in law) for j in range(20)]
    s=h[2]*SCALE//tpow[2]
    # For Bin(r,p), E[(b+Bin(r,p))^16] = sum_j binom(r,j) Delta^j b^16 p^j.
    # a specified endpoint, a linked pair, and an additional disjoint pair
    # have, respectively, one, two and three fixed draws.
    basis=(
        tuple(DIFF[1][k]*h[k+1] for k in range(17)),
        tuple(DIFF[2][k]*h[k+2] for k in range(17)),
        tuple(DIFF[3][k]*h[k+3]+DIFF[1][k]*(h[2]*h[k+1]-h[k+3]) for k in range(17)))
    low=[None];high=[None]
    for m in range(1,35):
        vals=[]
        for j in (1,2,3):
            r=m-j
            if r<0:
                vals.append(0)
                continue
            num=sum(comb(r,k)*basis[j-1][k]*tpow[r-k] for k in range(min(16,r)+1))
            vals.append(num*SCALE//tpow[m])
        low.append((*vals,s))
        high.append(tuple(v+1 for v in low[-1]))
    return low,high

def special(table,i,j,x):
    # F/2 at (x,1), multiplied by SCALE^3. Expand by event multiplicities.
    A,B,C,_=table[i][x+1]
    a,b,c,s=table[j][x]
    repeats=x*A*a
    two=x*(x-1)*(A*b+B*a+B*b)
    three=x*(x-1)*(x-2)*C*c
    transit=x*a*B
    opposite=(A+x*B)*SCALE
    return SCALE*(repeats+two+three+transit+opposite)+x*(x-1)*s*C

def catalog_candidates(L,H,indices,center=True):
    possible=list(combinations(sorted(indices),2))
    for x in XSET:
        active={node for pair in possible for node in pair}
        if not active:break
        v={}
        for node in active:
            i,j=(node,0) if center else (0,node)
            v[node]=(special(L,i,j,x),special(H,i,j,x))
        possible=[(i,j)for i,j in possible if 101*v[j][1]>=99*v[i][0] and 101*v[i][1]>=99*v[j][0]]
    return possible

def simple(L,H,pf,bits):
    ids=pf['center_set']
    require(len(ids)==len(set(ids)) and len(ids)>2**(bits-1))
    require(set(ids)<=set(range(len(L))))
    require(not catalog_candidates(L,H,ids))
    require(len(L)<=2**bits)

def simultaneous(L,H,pf):
    ce=set(catalog_candidates(L,H,range(384)))
    le=catalog_candidates(L,H,range(384),False)
    require((len(ce),len(le))==(523,545))
    for claim in pf['excluded']:
        u,v=claim['edge']
        ce.remove((u,v))
        ids=set(claim['leaf_set'])
        require(len(ids)==257 and ids<=set(range(384)))
        checks=[(i,j)for i,j in le if i in ids and j in ids]
        xs=claim['witness_x']
        require(len(checks)==len(xs))
        for (i,j),x in zip(checks,xs):
            require(type(x)is int and 1<=x<=33)
            # Endpoints with a common message rectangle must be within 101/99.
            lower=max(special(L,l,k,x) for l in (u,v) for k in (i,j))
            upper=min(special(H,l,k,x) for l in (u,v) for k in (i,j))
            require(99*lower>101*upper)
    require(len(ce)<384-256)

def envelope(t,classes,fn):
    return [[None]+[tuple(fn(col) for col in zip(*(t[i][m]for i in g)))for m in range(1,35)]for g in classes]
def box(L,H,pf):
    ids,classes=pf['chain'],pf['groups']
    require(len(ids)==len(set(ids))>32 and set(ids)<=set(range(len(L))))
    for i,j in zip(ids,ids[1:]):
        for v in ids:
            require(1000*special(L,j,v,33)>1011*special(H,i,v,33))
            require(1000*special(L,v,j,33)>1011*special(H,v,i,33))
    require(99*1011**2>101*1000**2)
    require(len(classes)<=64 and all(classes))
    require(sorted(i for g in classes for i in g)==list(range(len(L))))
    lo,hi=envelope(L,classes,min),envelope(H,classes,max)
    for a,b in zip(lo,hi):
        l,h=a[1][3],b[1][3]
        require(30*SCALE<=1000*l<=1000*h<=32*SCALE and 1000*h<=1003*l)
    # For each orientation, check 50*Gmax <= 51*Gmin.
    # The opposite-leaf second moment t ranges from 30/1000 to 32/1000,
    # and its other value is at most 1003/1000 times t.
    def terms(x,y,c,l):
        A,B,C,_=c[x+y]
        a,b,d,_=l[x]
        one=A*a
        two=(x-1)*(A*b+B*a+B*b)
        three=(x-1)*(x-2)*C*d
        cross=y*a*B
        return one+two+three+cross,y*(y-1)*a*C
    count=0
    for x in range(1,34):
        for y in range(1,35-x):
            for center,leaf in product(range(len(classes)),repeat=2):
                n,k=terms(x,y,lo[center],lo[leaf])
                N,K=terms(x,y,hi[center],hi[leaf])
                for t in (30,32):
                    require(50*(1000000*N+1003*t*K)<=51*(1000000*n+1000*t*k))
                    count+=1
    require(count==4595712 and 51*99<50*101)

def verify(path):
    if path.is_dir():
        catalogs=json.loads((path/'catalogs.json').read_text())
        proofs=json.loads((path/'catalog_proofs.json').read_text())
    else:
        with ZipFile(path) as z:
            catalogs=json.loads(z.read('catalogs.json'))
            proofs=json.loads(z.read('catalog_proofs.json'))
    result={'mixture':9,'dir01':9,'dir1':9,'dir10':9,'box':6,'multiscale':9,'matched':8}
    require(set(result)==set(proofs)==set(catalogs))
    for fam,bits in result.items():
        laws=catalogs[fam]
        digest=hashlib.sha256(json.dumps(laws,separators=(',',':')).encode()).hexdigest()
        require(digest==proofs[fam]['normalized_integer_digest'])
        require(len(laws)==len(set(map(tuple,laws)))==(256 if fam=='matched' else 384))
        L,H=zip(*(integer_tables(law)for law in laws))
        pf=proofs[fam]['proof']
        if fam=='box':box(L,H,pf)
        elif fam=='dir10':simultaneous(L,H,pf)
        else:simple(L,H,pf,bits)
        require(proofs[fam]['summary']['bits']==bits)
        print(fam,len(laws),'laws. Verified maximum fixed-length cost:',bits,'bits for each design.',flush=True)
if __name__=='__main__':
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
