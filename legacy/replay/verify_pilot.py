"""Recover all test log errors, audit labels and print a per-configuration table.
Run python3 -I -B verify_pilot.py with NumPy installed. No GPU or weights needed.
"""
from pathlib import Path
from itertools import permutations, product
from math import factorial
from collections import Counter, defaultdict
import csv, hashlib, json, math
import numpy as np

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
FAMS=('mixture','dir01','dir1','dir10','box','multiscale','matched')
MODES=('shared','role','independent','matched_shared','powers','full')
def shifted(b):
    p=[1.]
    for _ in range(16):
        p=[(b+i)*a+(p[i-1] if i else 0.) for i,a in enumerate(p)]+[p[-1]]
    return p
def branch(S,block):
    a,b,c=[np.zeros((len(S),35))for _ in range(3)]
    one,two,three=map(shifted,(1,2,3))
    t=S[:,block,:]
    # Nonnegative expansion of the three local cases, with the degree-19 terms cancelled.
    for m in range(1,35):
        for j in range(17):
            def coef(k):
                return factorial(k)//factorial(k-j) if k>=j else 0
            a[:,m]+=coef(m-1)*one[j]*t[:,j+1]
            b[:,m]+=coef(m-2)*two[j]*t[:,j+2]
            c[:,m]+=coef(m-3)*one[j]*(t[:,2]*t[:,j+1])
            if j<16:
                c[:,m]+=coef(m-3)*(three[j]-one[j])*t[:,j+3]
    return a,b,c
def path_readout(S,W):
    x,y=W.astype(np.int64).T
    a,b,c=(t[:,x+y]for t in branch(S,0))
    total=0.
    for i,j,u,v in [(1,2,x,y),(2,1,y,x)]:
        l,h,q=(t[:,u] for t in branch(S,i))
        total=total+u*l*a+u*(u-1)*(l*b+h*a+h*b)+u*(u-1)*(u-2)*q*c
        total=total+u*v*l*(b+(v-1)*S[:,j,2:3]*c)
    return np.log(2*total)
def moments(p):
    return np.stack([np.sum(p**k,axis=-1)for k in range(19)],axis=-1)
def powers16(p,W,fp):
    real=moments(p)
    x=p.astype(np.float32 if fp else np.float64)
    pmax=x.max(axis=-1).astype(np.float64)
    with np.errstate(divide='ignore'):
        lp=np.log(x)
    f=[np.log(pmax)]
    for k in range(2,17):
        t=k*lp
        m=t.max(axis=-1)
        f.append(((m+np.log(np.exp(t-m[...,None]).sum(axis=-1)))/k).astype(np.float64))
    S=np.ones((len(p),3,19))
    worst=float(np.abs(f[0]-np.log(p.max(-1))).max())
    for k in range(2,17):
        S[:,:,k]=np.exp(k*f[k-1])
        worst=max(worst,float(np.abs(f[k-1]-np.log(real[:,:,k])/k).max()))
    alpha=.875*pmax
    a,b,c,d=(S[:,:,j]for j in range(13,17))
    S[:,:,17]=4*alpha*d-6*alpha**2*c+4*alpha**3*b-alpha**4*a
    S[:,:,18]=10*alpha**2*d-20*alpha**3*c+15*alpha**4*b-4*alpha**5*a
    if S.min()<=0:raise ValueError("Nonpositive decoded moment")
    return path_readout(S,W),worst

def aggregate(e):
    worst=e.max(axis=1)
    return dict(mean=e.mean(),median=np.median(e),p95=np.quantile(e,.95),maximum=e.max(),
         worst_median=np.median(worst),worst_p95=np.quantile(worst,.95),
         point_pass=(e<=.01).mean(),tuple_pass=(worst<=.01).mean())

def local(p):
    # f[r,b] = E[(b+Bin(r,p))^16], reduced by one Bernoulli trial.
    # No high power sums or falling-factorial coefficients are used here.
    P=p.ravel()
    P2=P*P
    P3=P*P2
    other=P*(P2.reshape(p.shape).sum(2,keepdims=True)-P2.reshape(p.shape)).ravel()
    proj=lambda v:v.reshape(p.shape).sum(-1)
    s2=proj(P2)
    left=np.empty((len(P),34))
    left[:]=np.arange(1,35,dtype=float)**16
    a,b,c=[np.zeros((len(p),3,35)) for i in range(3)]
    for r in range(34):
        a[:,:,r+1]=proj(P*left[:,0])
        if r<=32:b[:,:,r+2]=proj(P2*left[:,1])
        if r<=31:c[:,:,r+3]=proj(P3*left[:,2]+other*left[:,0])
        if r!=33:
            left=(1-P[:,None])*left[:,:-1]+P[:,None]*left[:,1:]
    return a,b,c,s2

def calc(p,ws):
    # Enumerate walks starting at either leaf, then double by reversal.
    # Event names refer to actual copies of a coarse edge, including on backtracks.
    a,b,c,s2=local(p)
    result=np.zeros(ws.shape[:2],dtype=float)
    seq=ws[...,0],ws[...,1]
    row=np.arange(len(p))[:,None]
    for i in (1,2):
        deg=seq[i-1]
        end=seq[0]+seq[1]
        L=(a[row,i,deg],b[row,i,deg],c[row,i,deg])
        H=(a[row,0,end],b[row,0,end],c[row,0,end])
        for j in (1,2):
            u,v=deg,seq[j-1]
            if i==j:
                for idx1,idx2,mult in ((0,0,u),(1,0,u*(u-1)),(0,1,u*(u-1)),
                                       (1,1,u*(u-1)),(2,2,u*(u-1)*(u-2))):
                    result+=mult*L[idx1]*H[idx2]
            else:
                result+=u*v*L[0]*H[1]
                result+=u*v*(v-1)*L[0]*H[2]*s2[:,j,None]
    return np.log(2*result)

def tiny():
    # Directly enumerate every sampled fine graph. Exact integer weights.
    laws=((1,3),(3,2),(2,5))
    for x,y in ((1,1),(2,1),(1,2),(2,2),(3,1),(1,3)):
        edges=[1]*x+[2]*y
        num=den=0
        for state in product(range(4),repeat=len(edges)):
            mat=np.zeros((6,6),dtype=object)
            mass=1
            for v,n in zip(edges,state):
                i,j=divmod(n,2)
                mass*=laws[0][i]*laws[v][j]
                mat[i,2*v+j]+=1
                mat[2*v+j,i]+=1
            r=mat.sum(axis=1)**16
            num+=mass*int(r @ mat @ mat @ mat @ r)
            den+=mass
        p=np.asarray(laws,dtype=float)[None,:,:]
        p/=p.sum(2,keepdims=True)
        y0=math.log(num/den)
        assert abs(calc(p,np.array([[[x,y]]]))[0,0]-y0)<1.e-12
        assert abs(path_readout(moments(p),np.array([[x,y]]))[0,0]-y0)<1.e-12

def weights(row):
    q=[float(x).as_integer_ratio() for x in row]
    den=max(b for a,b in q)
    nums=tuple(a*(den//b) for a,b in q)
    r=math.gcd(*nums)
    assert all(a>0 for a in nums)
    return tuple(a//r for a in nums)


def read(name):
    with (DATA/name).open(newline='') as f:
        return list(csv.DictReader(f))

def get_deltas(d,key):
    delta=d[key].astype(np.float64)*d['sigma']+d['mu']-d['test_y']
    return delta

def check_labels(family,d):
    with np.load(ROOT/'training'/(family+'.npz'),allow_pickle=False) as tr:
        combined={**d,**dict(tr)}
    w,flags=d['w'],d['flags']
    assert w.shape==(561,2) and set(map(tuple,w))=={(i,j)for i in range(1,34)for j in range(1,35-i)}
    assert tuple(np.bincount(flags))==(393,56,112)
    assert abs(d['mu']-combined['train_y'].mean())<1e-12
    assert abs(d['sigma']-combined['train_y'].std())<1e-12
    assert np.max(abs(calc(np.full((1,3,33),1/33),w[None])[0]-d['reference']))<1e-11
    total=0
    worst=0
    triples=set()
    for flag,(split,n) in enumerate([('train',4096),('valid',512),('test',128)]):
        p=combined[split+'_p'];y=combined[split+'_y']
        ids=combined[split+'_ids'] if flag<2 else np.broadcast_to(np.arange(561),y.shape)
        assert p.shape==(n,3,33) and y.shape==ids.shape and ids.shape==(n,8 if flag<2 else 561)
        assert np.max(abs(p.sum(axis=-1)-1))<1e-12 and p.min()>=0
        assert (np.diff(np.sort(ids,axis=1),axis=1)>0).all()
        if flag<2:
            assert (flags[ids]==flag).all()
        for row in np.sort(p,axis=2):
            a,b,c=map(bytes,row)
            triple=(a,min(b,c),max(b,c))
            assert triple not in triples
            triples.add(triple)
        for i in range(0,n,128):
            truth=calc(p[i:i+128],w[ids[i:i+128]])
            worst=max(worst,abs(truth-(y[i:i+128]+d['reference'][ids[i:i+128]])).max())
        total+=y.size
    assert worst<1e-11
    return total,worst

def paired(d):
    # Reposition the one changed law in each test pair.
    p,w=d['test_p'],d['w']
    shift=np.arange(64)%3
    m=moments(np.array([np.roll(row,-int(shift[i//2]),axis=0)for i,row in enumerate(p)]))
    center=[];leaf=[]
    for order in permutations(range(3)):
        true=path_readout(m[:,order,:],w)
        a=(abs(true[1::2]-true[::2])>math.log(101/99)).sum(axis=1).tolist()
        (center if order.index(0)==0 else leaf).extend(a)
    assert (min(center),max(center),min(leaf),max(leaf))==(555,555,313,384)
    ids=d['train_ids']
    assert sum(bool(set(left)&set(right)) for left,right in zip(ids[::2],ids[1::2]))==8
    diff=d['test_y'][1::2]-d['test_y'][::2]
    active=abs(diff)>math.log(101/99)
    assert active.sum()==27302
    good=direction=0
    for seed in (0,1,2):
        delta=get_deltas(d,'powers_16_'+str(seed))
        pred=delta[1::2]-delta[::2]+diff
        direction+=int(((pred*diff>0)&active).sum())
        success=abs(np.expm1(delta))<=.01
        good+=int((success[1::2]&success[::2]&active).sum())
    assert (direction,good)==(81880,1510)
    print('Matched: 555 vs 313-384; 8 train overlaps; direction and joint passes',direction,good)

def main():
    if not __debug__:raise ValueError('Assertions must be enabled.')
    tiny()
    catalog=json.loads((ROOT/'catalogs'/'catalogs.json').read_text())
    rows=read('records.csv')
    history=defaultdict(list)
    for r in read('history.csv'):
        history[r['family'],r['name']].append((float(r['valid_score']),int(r['step'])))
    assert len(rows)==len(history)==336
    allrows={}
    labels=0;log_gap=0;powerworst=0;powerruns=[];best=[];totals=0
    analytic=[];one=[];full=[]
    for fam in FAMS:
        with np.load(DATA/(fam+'.npz'),allow_pickle=False)as z:d=dict(z)
        n,g=check_labels(fam,d);labels+=n;log_gap=max(log_gap,g)
        p=d['test_p'];w=d['w']
        laws=[list(weights(u))for u in np.unique(np.sort(p,axis=2).reshape(-1,33),axis=0)]
        assert catalog[fam]==laws
        truth=d['test_y']+d['reference']
        assert abs(path_readout(moments(p),w)-truth).max()<1e-11
        i=np.flatnonzero((w==1).all(axis=1))[0]
        assert abs(truth[:,i]-np.log(4*(1+(2**17-1)*np.sum(p[:,0,:]**2,axis=1)))).max()<1e-11
        est,zgap=powers16(p,w,True)
        assert zgap<1e-6
        err=abs(np.expm1(est-truth))
        assert err.max()<.01
        analytic.append(err.max())
        abc=0
        for row in rows:
            if row['family']!=fam:continue
            name=row['mode']+'_'+row['width']+'_'+row['seed']
            key=fam,row['mode'],int(row['width'])
            h=history[fam,name]
            assert sorted(v for _,v in h)==list(range(250,5001,250))
            assert min(h)==(float(row['best_score']),int(row['best_step']))
            delta=get_deltas(d,name)
            assert delta.shape==(128,561) and np.isfinite(delta).all()
            assert hashlib.sha256(delta.astype('<f8').tobytes()).hexdigest()==row['log_delta_hash']
            e=abs(np.expm1(delta)); a=aggregate(e)
            for m,x in a.items():
                assert np.isclose(x,float(row[m]),rtol=1e-10,atol=1e-13),(name,m,x,row[m])
            assert a['maximum']>.01
            best.append(a['maximum'])
            one.append(e[:,i].max())
            if key[1:] == ('powers',16):powerruns.append(a['maximum'])
            if key[1]=='full':full.append(a['maximum'])
            allrows.setdefault(key,{})[int(row['seed'])]=a
            totals+=delta.size;abc+=1
        assert abc==48
        if fam=='matched':paired(d)
        print('FAMILY',fam,'analytic max percent',format(100*err.max(),'.10g'))
    assert labels==760704 and totals==24127488 and len(allrows)==112
    assert len(powerruns)==len(full)==21
    print('Recomputed labels and maximum log discrepancy',labels,log_gap)
    print('Recovered signed log residuals',totals,'passing runs',sum(x<=.01 for x in best))
    print('Min run max, full-input min, (1,1) min, powers16 min, analytic max, all in %')
    print(*(100*x for x in (min(best),min(full),min(one),min(powerruns),max(analytic))))
    assert [round(100*x,2) for x in (min(best),min(full),min(one),min(powerruns))]==[10.59,15.70,4.43,27.21]
    assert abs(100*max(analytic)-.00101)<.00002
    win=allwin=wide=0
    for fam in FAMS:
        for width in (1,4,16):
            def means(mode):
                return np.array([allrows[fam,mode,width][i]['mean']for i in (0,1,2)])
            diff=means('role')-means('shared')
            win+=int(diff.mean()<0);allwin+=int((diff<0).all())
            wide+=int(means('matched_shared').mean()<means('independent').mean())
    assert (win,allwin,wide)==(15,4,21)
    print('Mean, all seeds, wider shared vs independent',win,allwin,wide)
    print('Rows below use percent units for every error column.')
    print('family,method,width,mean,max0,max1,max2,scope')
    for key,data in allrows.items():
        assert set(data)=={0,1,2}
        values=[np.mean([v['mean'] for v in data.values()])]+[data[i]['maximum'] for i in range(3)]
        print(','.join([str(x) for x in key]+[f'{v*100:.9g}' for v in values]+['all counts']))
    print('Pilot replay passed.')
if __name__=='__main__':
    main()
