"""Exact illustration for affine reconstruction on Y1/Y3. Standard library."""
import json
from fractions import Fraction as F
from collections import Counter

from verify_structure import tree, PLUS, swap_endpoints


def matrix(g,s):
    rows=[]
    for i in range(len(g)):
        p={i:F(1)}
        for _ in range(s):
            q=Counter()
            for v,mass in p.items():
                for w in g[v]:
                    q[w]+=mass/len(g[v])
            p=q
        rows.append([(p[j]+int(i==j))/F(2) for j in range(len(g))])
    return rows


def verify():
    if not __debug__:
        raise RuntimeError('Run without -O')
    g=tree()
    t=tuple(map(int,PLUS))
    heads={'five_cycle':t,'swap':swap_endpoints(t),'one_leaf':t[:11]+(2,)+t[12:],
           'shared':(0,)*21}
    out={'scope':'Y = M_s X. Center-imputed coordinate projections. Population MSE per scalar.',
         'law':'Whole-array 50/50 mixture of iid uniform and iid two-endpoint inputs; uncorrelated across entries.',
         'imputation':'1.02','normalized_variance':'2/3'}
    for s in (1,3):
        m=matrix(g,s)
        factor=F(1,50)**2*F(2,3)/105
        norm2=sum(x*x for row in m for x in row)
        optimum=factor*2*norm2
        assert optimum=={1:F(143,3150000),3:F(1222393,32659200000)}[s]
        stats={}
        for name,roles in heads.items():
            missing=[{2*k%5,(2*k+1)%5} for k in roles]
            contributions=[[w for v,w in enumerate(row) if j in missing[v]]
                           for row in m for j in range(5)]
            error=factor*sum(x*x for term in contributions for x in term)
            assert error==optimum
            # Midpoint imputation. The maximum is attained at X = all ones.
            worst=max(map(sum,contributions))*F(1,50)
            assert (worst<=F(1,100))==(name=='five_cycle' or (s==1 and name=='one_leaf'))
            stats[name]={'mse':str(error),'worst_relative':str(worst),
                         'worst_percent':float(100*worst),'uniform_pass':worst<=F(1,100)}
        out['Y'+str(s)]={'norm_squared':str(norm2),'min_mse_affine':str(optimum),
                        'min_mse_decimal':float(optimum),'fixed_projections':stats}
    return out


if __name__=='__main__':
    print(json.dumps(verify(),indent=2))
