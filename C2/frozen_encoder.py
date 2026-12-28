"""Counterfactual AFTER scoring. Never imported by stage_a or transfer.
Can reassigning roles alone repair a fixed bank of five encoders on Y3?
"""
from fractions import Fraction as F
from itertools import permutations, product
from math import lcm
from pathlib import Path
import argparse
import numpy as np

import support as u
import verify_structure as ref


def legal_assignments():
    result=[]
    for x,y in product((0,2),(1,3)):
        base=list(map(int,'0101212323'))+[4,0,1,1,x,1,1,y,y,3,4]
        for rename in permutations(range(5)):
            result.append(tuple(rename[k] for k in base))
    u.check(len(set(result))==480,'four partitions times 120 labels')
    return result


def check_bank(E,heads,weights):
    coordinates=[u.exact.local_message(k)[1] for k in E.tolist()]
    den=lcm(*(x.denominator for row in coordinates for x in row))
    d=np.array([[int(v*den) for v in row] for row in coordinates],dtype=object)
    W,D=weights
    # Simultaneous common denominator. No tolerance for coordinates near one.
    mass=(W.astype(object)@d).max((1,2))
    bound=F(int(mass.min()),den*D)
    passed=sum(99*int(a)<=50*D*den for a in mass)
    saturated=np.array([[int(v==1) for v in row] for row in coordinates])
    possible=(W@saturated).max((1,2))
    eligible=int((99*possible<=50*D).sum())
    u.check(passed<=eligible,'saturation condition')
    t=heads[mass.argmin()]
    best=u.exact.message_bound(3,t,E.tolist())[0]
    u.check(F(best['max_mass'])==bound and best['passes']==(passed>0),'best reassignment')
    return dict(saturated_counts=[int(x) for x in saturated.sum(1)],
                saturated_compatible=eligible,feasible_assignments=passed,
                best_structurally_valid_roles=t,best_pct=best['percent'],
                best_exact=best['exact'],radii=[[str(v) for v in row] for row in coordinates])


def run(a,b1):
    u.b_settings()
    u.verify(a);u.verify(b1)
    h=legal_assignments()
    N,D=u.exact.rational_operator(3)
    edges={(i,j) for i in range(21) for j in range(i+1,21) if N[i,j]}
    q=ref.image(edges,u.base.views(u.base.tree()).tolist())
    counts,ok=ref.by_enumeration(q)
    norm={ref.canonical(t[u.base.views(u.base.tree()).tolist().index(i)] for i in range(17))
          for t in h[::120]}
    u.check(norm==ok and sum(counts)==2335988,'wrong candidate set')
    W=N@np.eye(5,dtype=np.int64)[np.array(h)]
    out={}
    for j in u.read(a/'lock.json')['jobs']:
        if j['method'] not in ('box','sample'):
            continue
        model=u.states_from(a/(j['id']+'.pt'))[1200]['models']['codec']
        out[j['id']]=check_bank(model['E'],h,(W,D))
    refs={}
    for j in u.read(b1/'lock.json')['jobs']:
        if j['head']=='plus' and j['s']==3:
            E=u.states_from(b1/(j['id']+'.pt'))[4000]['models']['codec']['E']
            refs[j['id']]=check_bank(E,h,(W,D))
    control=u.core.project(3)[0]
    fixed=check_bank(control,h,(W,D))
    u.check(fixed['feasible_assignments']==40,'five-cycle orientation control')
    return dict(scope='post hoc, linear messages fixed, all 480 potentially feasible labeled assignments',
                a3=out,positive_controls=refs,analytic_projection=fixed)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--a',type=Path,required=True)
    p.add_argument('--b1',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    result=run(args.a,args.b1)
    u.save(args.out,result)
    for k,v in result['a3'].items():
        print(k,v['saturated_compatible'],v['feasible_assignments'],v['best_pct'])
