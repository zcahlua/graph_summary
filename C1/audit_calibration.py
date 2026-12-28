"""Independent verifier for the saved B experiment. Standard library + NumPy only.
No imports from the trainer. Full role-mask search, rational certificate checks
and fresh NumPy evaluation of every reader on the recorded float64 messages.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path
import hashlib
import json
import argparse
import numpy as np


def require(cond, explanation):
    if not cond:
        raise ValueError(explanation)


def load(p):
    return json.loads(p.read_text(encoding='utf-8'))


def arrays(path):
    with np.load(path,allow_pickle=False) as f:
        return {key:f[key] for key in f.files}


@lru_cache(None)
def aggregation(s):
    a=np.zeros((21,21),dtype=np.int64)
    for u,v in [(i,i+1) for i in range(9)]+list(enumerate((0,1,2,2,3,4,4,6,6,8,9),10)):
        a[u,v]=a[v,u]=1
    p=(12//a.sum(1))[:,None]*a
    n=12**s*np.eye(21,dtype=np.int64)+np.linalg.matrix_power(p,s)
    return n,2*12**s


@lru_cache(None)
def mask_table(d):
    # Every role selects 5-d coordinates. A column is a subset of roles.
    options=np.array([[int(j in pair) for j in range(5)]
                      for pair in combinations(range(5),5-d)],dtype=np.int16)
    all_rows=np.array(list(product(range(len(options)),repeat=5)),dtype=np.int16)
    return np.asarray([1,2,4,8,16],dtype=np.int16)@options[all_rows]


def q(a):
    return np.vectorize(lambda x:F(float(x)),otypes=[object])(a)


def risk(x,expected):
    require(F(x['exact'])==expected and x['passes']==(expected<=F(1,100)) and
            x['percent']==float(100*expected),'wrong reported rational error')


def certify(r,w,coeff,den):
    cert=r['certificate']
    t=np.asarray(r['roles'])
    by_role=(coeff@np.eye(5,dtype=np.int64)[t]).astype(object)
    subset=np.array([[int(bool(i&(1<<k))) for k in range(5)] for i in range(32)])
    masses=(coeff@np.eye(5,dtype=np.int64)[t]@subset.T).max(0)
    optimum=int(masses[mask_table(r['width'])].max(1).min())
    risk(cert['role'],F(optimum,50*den+optimum))
    require(F(cert['role']['max_mass'])==F(optimum,den),'wrong optimum mass')
    chosen=cert['role']['omissions']
    require(all(len(x)==len(set(x))==5-r['width'] for x in chosen),'omission count')
    used=[sum(1<<k for k in range(5) if j in chosen[k]) for j in range(5)]
    require(int(masses[used].max())==optimum,'wrong optimal role witness')

    # Check fixed-message upper solution via coefficients; no inverse solver.
    E=q(w['E'])
    c=cert['message']
    dual=np.vectorize(F,otypes=[object])(c['dual'])
    ident=np.eye(5,dtype=np.int64).astype(object)
    coords=np.abs(dual@E-ident).sum(-1)
    require(np.array_equal(coords,np.vectorize(F,otypes=[object])(c['radii'])),'dual error mismatch')
    bound=(by_role@coords).max()/den
    k=c['coordinate']
    witness=np.vectorize(F,otypes=[object])(c['kernel'])
    require(np.max(np.abs(witness))<=1 and not (E@witness[:,:,None]).any(),'invalid kernel witness')
    low=-witness.copy()
    high=witness.copy()
    low[:,k]=-1
    high[:,k]=2*witness[:,k]-1
    require(np.max(np.abs(high))<=1 and np.array_equal(E@low[:,:,None],E@high[:,:,None]),
            'message collision not certified')
    radius=(by_role[c['row']]@witness[:,k])/den
    require(radius==bound==F(c['max_mass']),'primal/dual mass mismatch')
    risk(c,bound/(50+bound))
    ar=F(c['exact'])
    D=np.vectorize(float,otypes=[float])((1-ar)*dual)
    b=np.full((5,5),-float(ar))
    implementations={'original':(w['D'],w['b']),'analytic_float_coeff':(D,b),
                     'affine':(w['affine.w'],w['affine.b'])}
    for key,(matrix,bias) in implementations.items():
        item=cert['implementations'][key]
        R=q(matrix)@E-ident
        B=q(bias)
        # Verify that the proposed ratio is the root of the full-domain
        # maximum signed excess. Independent of slope ordering and witnesses.
        target=F(item['exact'])
        excess=max((by_role@(s*B+np.abs(s*R-target*ident).sum(-1))).max()
                   for s in (-1,1))-51*target*den
        require(excess==0 and target>=ar,'affine ratio is not tight')
        risk(item,target)
    return D,b


def verify(out):
    files=load(out/'manifest.json')
    for name,digest in files.items():
        require(hashlib.sha256((out/name).read_bytes()).hexdigest()==digest,name)
    cfg=load(out/'lock.json')
    us=arrays(out/'inputs.npz')
    diff_max=0.
    seen=0
    calls=0
    for job in cfg['plan_b']:
        key=job['id']
        r=load(out/'B'/(key+'.json'))
        require(r['status']=='valid' and r['id']==key,key)
        t=np.asarray(r['roles'])
        if job['a_id']:
            source=load(out/'A'/(job['a_id']+'.json'))
            require(r['roles']==source['roles'],'handoff mismatch')
        w=arrays(out/'weights'/(key+'.npz'))
        Z=arrays(out/'messages'/(key+'.npz'))
        n,den=aggregation(r['s'])
        D,b=certify(r,w,n,den)
        seen+=1
        for panel,u in us.items():
            z=Z[panel]
            outputs=r['panels'][panel]
            require(hashlib.sha256(z.tobytes(order='C')).hexdigest()==outputs['message_sha256'],
                    'different message bytes')
            def linear(x,W,c):
                return np.einsum('bij,ikj->bik',x,W[t])+c[t]
            require(np.max(abs(z-linear(u,w['E'],np.zeros((5,z.shape[-1])))))<1.e-12,'Z mismatch')
            y=1.02+.02*(n@u)/den
            hidden=linear(z,w['neural.w'],w['neural.b'])
            preds={'original':linear(z,w['D'],w['b']),
                   'analytic':linear(z,D,b),'affine':linear(z,w['affine.w'],w['affine.b']),
                   'neural':linear(np.maximum(hidden,0),w['neural.v'],w['neural.c'])}
            for kind,values in preds.items():
                pred=1.02+.02*(n@values)/den
                actual=float(np.max(np.abs(pred-y)/y)*100)
                orig=outputs['readers'][kind]
                diff=abs(actual-orig['max_percent'])
                require(diff<1e-9 and (actual<=1)==orig['passes'],'reader discrepancy')
                diff_max=max(diff,diff_max)
                calls+=1
    require(seen==48 and calls==384,'incomplete replay')
    return dict(independent_numpy=True,full_role_enumerations=seen,
                exact_message_certificates=seen,exact_affine_bounds=3*seen,
                scores_recomputed=calls,max_difference_percentage_points=diff_max)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    print(json.dumps(verify(p.parse_args().directory),indent=2))
