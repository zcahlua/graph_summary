"""Full-box certificates for a role-local one-hidden-layer ReLU readout.

Integer arithmetic on the stored float parameters. Each role has five independent
input coordinates in [-1,1]. This verifier is for the specific positive linear
aggregation used by E8b. It is not a general verifier of nonlinear networks.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
from math import gcd, lcm

import support as u

AXES=tuple(range(5))


def integerize(arrays):
    """Apply a common power-of-two denominator to all stored floats of one role."""
    vals=[[float(x).as_integer_ratio() for x in a.reshape(-1).tolist()] for a in arrays]
    scale=max(b for row in vals for _,b in row)
    integer=[]
    for a,row in zip(arrays,vals):
        nums=[x*(scale//den) for x,den in row]
        if a.ndim==2:
            nums=[nums[j:j+a.shape[1]] for j in range(0,len(nums),a.shape[1])]
        integer.append(nums)
    return integer,scale


def planes_of(encoder,net,k):
    (e,w,b,v,c),scale=integerize([z[k].detach() for z in
        (encoder,net.w,net.b,net.v,net.c)])
    # Affine activation A u + a, denominator scale^2. Output denominator scale^3.
    A=[tuple(sum(x*y for x,y in zip(r,col)) for col in zip(*e)) for r in w]
    a=[x*scale for x in b]
    C=[x*scale**2 for x in c]
    return A,a,v,C,scale**3


def vertices(A,a,width):
    """Solve all nonsingular systems of plane sections and active cube faces.

    A boundary hyperplane with |a|>=||A||_1 never changes sign in the interior.
    Its contribution is still evaluated. For coordinates ignored by all pre-
    activations the objective uses at most one of them, so both common endpoint
    signs suffice. All other coordinates are handled without such reduction.
    """
    dims=tuple(j for j in AXES if any(r[j] for r in A))
    unused=tuple(j for j in AXES if j not in dims)
    active=tuple(i for i,r in enumerate(A) if abs(a[i])<sum(map(abs,r)))
    @lru_cache(None)
    def det(rows,cols):
        if not rows:
            return 1
        if len(rows)==1:
            return A[rows[0]][cols[0]]
        r=A[rows[0]]
        return sum((-1 if h%2 else 1)*r[j]*det(rows[1:],cols[:h]+cols[h+1:])
                   for h,j in enumerate(cols) if r[j])
    found=set()
    for r in range(min(width,len(active),len(dims))+1):
        for free in combinations(dims,r):
            fixed=[j for j in dims if j not in free]
            signs=list(product((-1,1),repeat=len(fixed)))
            for rows in combinations(active,r):
                denom=det(rows,free)
                if not denom:
                    continue
                adj=[[(-1 if (h+i)%2 else 1)*det(rows[:i]+rows[i+1:],free[:h]+free[h+1:])
                      for i in range(r)] for h in range(r)]
                if denom<0:
                    denom=-denom
                    adj=[[-x for x in row] for row in adj]
                for sg in signs:
                    rhs=[-a[i]-sum(A[i][j]*s for j,s in zip(fixed,sg)) for i in rows]
                    point=[0]*5
                    for j,sign in zip(fixed,sg):
                        point[j]=sign*denom
                    for j,col in zip(free,adj):
                        x=sum(c*y for c,y in zip(col,rhs))
                        if abs(x)>denom:
                            break
                        point[j]=x
                    else:
                        for sign in ((-1,1) if unused else (1,)):
                            for j in unused:
                                point[j]=sign*denom
                            div=gcd(denom,*point)
                            found.add((denom//div,tuple(z//div for z in point)))
    det.cache_clear()
    return sorted(found)


def local_vertices(E,net,k):
    A,a,V,C,scale=planes_of(E,net,k)
    points=vertices(A,a,E.shape[1])
    vals=[]
    for den,x in points:
        h=[max(0,sum(b*z for b,z in zip(row,x))+c*den) for row,c in zip(A,a)]
        err=tuple(sum(b*z for b,z in zip(row,h))+c*den-scale*xi
                  for row,c,xi in zip(V,C,x))
        vals.append((den,x,err))
    return scale,vals


def select(geometry,j,sign,r):
    scale,points=geometry
    coef=r.numerator*scale
    mul=sign*r.denominator
    best=None
    for den,x,err in points:
        val=mul*err[j]-coef*x[j]
        if best is None or val*best[0]>best[1]*den:
            best=(den,val,x,err[j])
    den,_,x,e=best
    return F(sign*e,den*scale),F(x[j],den),[str(F(v,den)) for v in x]


def direct(E,net,k,point,j):
    # Independent computation with the original uncomposed rational layers.
    def layer(A,bias,x):
        return [sum(F(float(c))*v for c,v in zip(r,x))+F(float(b))
                for r,b in zip(A.tolist(),bias)]
    z=layer(E[k],[0]*E.shape[1],point)
    h=layer(net.w[k],net.b[k].tolist(),z)
    return layer(net.v[k],net.c[k].tolist(),[max(F(0),x) for x in h])[j]


def max_error(s,t,E,net):
    """For a trial ratio, maximize signed numerator minus ratio times denominator.
    Each block can realize a maximizing vertex independently. Iterate on an
    attained ratio until all local upper supports match it with equality.
    """
    W,denom=u.exact.masses(s,t)
    roles=sorted(set(t))
    weights=[[int(w[k]) for k in roles] for w in W]
    cases={k:local_vertices(E,net,k) for k in roles}
    r=F(0)
    for step in range(1,100):
        winner=None
        for j,sign in product(AXES,(-1,1)):
            pieces=[select(cases[k],j,sign,r) for k in roles]
            scale=lcm(*(x.denominator for p in pieces for x in p[:2]))
            numer=[int(p[0]*scale) for p in pieces]
            xj=[int(p[1]*scale) for p in pieces]
            for v,w in enumerate(weights):
                top=sum(c*y for c,y in zip(w,numer))
                bottom=51*scale*denom+sum(c*y for c,y in zip(w,xj))
                if winner is None or top*winner[1]>winner[0]*bottom:
                    winner=(top,bottom,v,j,sign,[p[2] for p in pieces])
        num,den,v,j,sg,pts=winner
        new=F(num,den)
        u.check(new>=r,'ratio iteration not monotone')
        if new==r:
            break
        r=new
    else:
        raise RuntimeError('uncertified ReLU ratio')
    xs=[[F(x) for x in point] for point in pts]
    yhat=[direct(E,net,k,point,j) for k,point in zip(roles,xs)]
    truth=51*denom+sum(w*p[j] for w,p in zip(weights[v],xs))
    pred=51*denom+sum(w*p for w,p in zip(weights[v],yhat))
    u.check(sg*(pred-truth)/truth==r,'ReLU primal witness mismatch')
    return dict(**u.exact.risk(r),row=v,coordinate=j,sign=sg,roles=roles,
                input_by_role=pts,iterations=step,vertex_counts=[len(cases[k][1]) for k in roles],
                target=str(truth/(50*denom)),prediction=str(pred/(50*denom)))
