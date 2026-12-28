"""Preflight independent finite and objective checks. No fitting or checkpoints."""
import json
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
from math import comb, factorial

import numpy as np
import torch
import torch.nn.functional as fn

import a3_box as base
import e8b_a as stage_a
from e8b_b import controls
from e8b_data import mixed, generator
from e8b_exact import role_bound, check, rational_operator
from verify_structure import canonical, image, width, tree, run as verify_existing


def distances(g):
    rows=[]
    for v in range(len(g)):
        d=[99]*len(g)
        d[v]=0
        queue=[v]
        for x in queue:
            for y in g[x]:
                if d[y]>d[x]+1:
                    d[y]=d[x]+1
                    queue.append(y)
        rows.append(d)
    return rows


def coloring(q, k, cycle=False):
    """Frontier DP on labeled colors. Completely different from independent-set
    splitting and enumeration of restricted-growth assignments. Input is a view graph.
    """
    vertices=sorted({i for e in q for i in e})
    if any(x==y for x,y in q):
        return 0
    nbr={v:set() for v in vertices}
    for u,v in q:
        nbr[u].add(v)
        nbr[v].add(u)
    # Process the backbone with its nearby leaves; keep only live boundary states.
    order=[10,0,1,11,2,12,3,13,4,14,5,6,15,7,8,16,9]
    check(sorted(order)==vertices,'expected 17 views')
    front=[]
    for i in range(18):
        todo=set(order[i:])
        front.append([u for u in order[:i] if nbr[u]&todo])

    @lru_cache(None)
    def visit(i,colors):
        if i==17:
            return 1
        vertex=order[i]
        seen=dict(zip(front[i],colors))
        contacts=[seen[u] for u in nbr[vertex] if u in seen]
        count=0
        if cycle:
            options=range(k)
        else:
            # Permutation symmetry for the live boundary.
            used=len(set(colors))
            options=range(min(k,used+1))
        for a in options:
            if cycle:
                if any((a-b)%5 not in (1,4) for b in contacts):
                    continue
                mult=1
            else:
                if a in contacts:
                    continue
                mult=1 if a<used else k-used
            seen[vertex]=a
            nxt=tuple(seen[u] for u in front[i+1])
            count+=mult*visit(i+1,nxt if cycle else canonical(nxt))
        return count
    return visit(0,())


def cross_counts(data):
    g=tree()
    d=distances(g)
    # Explicit view partition, justified by the independent refinement check.
    c=list(range(10))+[10,11,12,12,13,14,14,15,15,16,10]
    check(tuple(c)==tuple(data['c3']),'view partition mismatch')
    h3={(u,v) for u,v in combinations(range(len(g)),2) if d[u][v] in (1,3)}
    graphs={'H1':{e for e in h3 if d[e[0]][e[1]]==1},
            'H':{e for e in h3 if e[0]<10},'H3':h3}
    out={}
    for name,physical in graphs.items():
        q=image(physical,c)
        check(len(physical)==data['physical_edges'][name],'support mismatch')
        lab=[coloring(q,k) for k in range(6)]
        classes=[sum((-1)**(k-i)*comb(k,i)*lab[i] for i in range(k+1))//factorial(k)
                 for k in range(6)]
        # Non-bipartite domain. Any valid assignment must use the full chordless C5.
        check(lab[2]==0,'expected non-bipartite view graph')
        maps=coloring(q,5,True)
        check(maps%10==0,'C5 automorphisms')
        if name=='H1':
            check(lab[1:]==[((k-1)**11-(k-1))*(k-1)**6 for k in range(1,6)],'cycle formula')
            check(maps==5*2*comb(11,3)*2**6,'Y1 C5 maps')
        else:
            old=data['counts'][name]
            check(classes[1:]==[old['proper_exact_k'][k] for k in range(1,6)],'color count')
            check(maps//10==old['triangle_free'],'budget-feasible count')
        out[name]=dict(physical_edges=len(physical),view_edges=len(q),labeled=lab,
                       proper_exact_k=classes,proper_at_most_5=sum(classes),
                       cycle_maps=maps,budget_feasible=maps//10)
    # The two-round triangle and the 3-round 5-cycle exclude 4 labels
    # under the 3D criterion. The same 3-label 4D head meets both 4D bounds.
    q=image(h3,c)
    check(all(tuple(sorted((u,v))) in q for u,v in zip((0,3,6,9,10),(3,6,9,10,0))),
          'missing odd closed walk')
    t2=list(map(int,data['depth']['Y3']['L2_witness']))
    check(len(set(t2))==3 and width(image(h3,t2))==4,'width-four witness')
    side=[x%2 for x in d[0]]
    c4=canonical((c[i],tuple(sorted(c[v] for v in nbr))) for i,nbr in enumerate(g))
    check(len(set(zip(c4,side)))==len(set(c4)) and width(image(h3,side))==3,'bipartition')
    return out


def verify_optima():
    """Brute-force all (including symmetric) role masks on the control heads."""
    result={}
    for s in (1,3):
        n,den=rational_operator(s)
        for name,t in controls().items():
            for d in (3,4,5):
                best=den
                masks=np.array([[int(j in p) for j in range(5)]
                                for p in combinations(range(5),5-d)],dtype=np.int64)
                for i in range(len(masks)):
                    labels=np.array([(i,)+p for p in product(range(len(masks)),repeat=4)])
                    # Compute actual missing coordinates on the 21 vertices.
                    vals=(n@masks[labels[:,np.array(t)]]).max((1,2))
                    best=min(best,int(vals.min()))
                r=role_bound(s,t,d)
                check(F(r['exact'])==F(best,50*den+best),'full and reduced tables differ')
                physical=[p for p in combinations(range(21),2) if n[p]]
                check(r['passes']==(width(image(physical,t))<=d),'threshold mismatch')
                result[f'Y{s}-{name}-w{d}']=r
    return result


def audit_st():
    """Compare finite single-view moves to the tangent BEFORE the softmax pullback."""
    a=base.tree()
    index=base.views(a)
    edges=stage_a.supervised_edges(a)
    m=base.operator(a)
    codec=base.Codecs(371)
    u=mixed(generator(381),64)
    trials=list(controls().values())
    trials.extend(tuple(map(int,np.array(list(word))[index.numpy()])) for word in
                  ['01212323434012333','23201012320434322','01010101012010111'])
    check(stage_a.templates().shape==(27,5,5),'template shape')
    losses={
        'A1':lambda z:stage_a.structural_loss(z,edges,'A1'),
        'A2':lambda z:stage_a.structural_loss(z,edges,'A2'),
        'Box':lambda z:codec.loss(m,z),
        'Sample':lambda z:stage_a.sampled_task(z,codec,m,u)
    }
    stats={}
    for name,loss in losses.items():
        all_delta=[]
        for t in trials:
            z=fn.one_hot(torch.tensor(t),5).to(base.DT).requires_grad_()
            score=loss(z)
            grad=torch.autograd.grad(score,z)[0]
            with torch.no_grad():
                for view in range(17):
                    ix=index==view
                    base_id=int(z[ix][0].argmax())
                    for k in range(5):
                        if k==base_id:
                            continue
                        other=z.detach().clone()
                        other[ix,:]=0.
                        other[ix,k]=1.
                        actual=float(loss(other)-score)
                        linear=float((grad*(other-z)).sum())
                        all_delta.append((linear,actual))
        gh,act=np.array(all_delta).T
        diff=gh-act
        if name=='A1':
            check(abs(diff).max()<1e-12,'A1 tangent equality')
        elif name=='A2':
            check(diff.min()>-1e-12,'A2 tangent bound')
        else:
            check(diff.max()<1e-12,'task tangent bound')
        stats[name]=dict(moves=len(act),min_tangent_minus_actual=float(diff.min()),
                         max_tangent_minus_actual=float(diff.max()),
                         tangent_improves_actual_worsens=int(((gh < -1e-10)&(act > 1e-10)).sum()),
                         tangent_nonnegative_actual_improves=int(((gh >= -1e-10)&(act < -1e-10)).sum()))
    # Independently re-create the backward path at the same noise, not finite
    # differences of discontinuous argmax. Include repeated logit vectors.
    p0=torch.randn(17,5,dtype=base.DT,generator=generator(384))
    logits=p0[index].detach().requires_grad_()
    tau=.83
    y=base.hard_gate(logits,tau,generator(385))
    source=codec.loss(m,y)
    grad_g,grad_a=torch.autograd.grad(source,(y,logits))
    _,idx=logits.detach().unique(dim=0,return_inverse=True)
    noise=-torch.empty(17,5,dtype=base.DT).exponential_(generator=generator(385)).log()
    p=((logits.detach()+noise[idx])/tau).softmax(1)
    explicit=p*(grad_g-(grad_g*p).sum(1,keepdim=True))/tau
    err=float((explicit-grad_a).abs().max())
    check(err<1e-12 and torch.equal(p.argmax(1),y.argmax(1)),'ST pullback mismatch')
    check(len(set(zip(index.tolist(),y.argmax(1).tolist())))==17,'view noise')
    return dict(conditional_moves=stats,softmax_pullback_abs_error=err)


def run():
    if not __debug__:
        raise SystemExit('run without -O')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data=verify_existing()
    return dict(scope='fixed T_A; no training',frontier=cross_counts(data),
                all_tables=verify_optima(),st=audit_st())


if __name__=='__main__':
    print(json.dumps(run(),ensure_ascii=False,indent=2,allow_nan=False))
