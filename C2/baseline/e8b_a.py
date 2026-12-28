"""Stage A. A1/A2 are diagnostic constraint solvers. Scores are NEVER selected on."""
from functools import lru_cache
from itertools import combinations
import torch

import a3_box as base
from e8b_data import generator, mixed, model_arrays, summary_roles
from e8b_exact import check

ARMS = ('A1','A2','A3_sample','A3_box','A3_lookup')
ROLES = range(5)


@lru_cache(None)
def templates():
    edges = list(combinations(ROLES,2))
    triangles = [set(combinations(x,2)) for x in combinations(ROLES,3)]
    def allowed(e):
        return not any(t <= e for t in triangles)
    result=[]
    for n in range(11):
        for subset in combinations(edges,n):
            f=set(subset)
            if allowed(f) and all(not allowed(f|{e}) for e in set(edges)-f):
                result.append([[float(tuple(sorted((a,b))) not in f) for b in ROLES] for a in ROLES])
    check(len(result)==27, 'template count')
    return torch.tensor(result,dtype=base.DT)


def supervised_edges(a):
    indices=((a@a@a)>0).triu(1).nonzero().T
    check(indices.shape==(2,53), 'wrong physical-edge supervision')
    return indices


def structural_loss(g, edges, method):
    left,right=g[edges[0]],g[edges[1]]
    hist=left.T@right
    if method=='A1':
        return hist.trace()/edges.shape[1]
    check(method=='A2','unknown supervised loss')
    # One template for ALL physical pairs. amin distributes ties equally.
    return (templates()*hist).sum((1,2)).amin()/edges.shape[1]


def sample_loss(pred,target):
    # Target is in original units. Maxima are over inputs within this batch.
    v=((pred-target).abs()/.01-target).amax(0).relu().square()
    return (v.mean()+v.amax())/2


def sampled_task(g, codec, m, u):
    # ST derivative through complete role-specific local reconstructions, not a
    # product of two separately mixed maps. Only a single hard branch is active.
    r=codec.D@codec.E
    rec=torch.einsum('kij,bvj->bvki',r,u)+codec.b
    uhat=(rec*g[None,:,:,None]).sum(2)
    return sample_loss(1.02+.02*(m@uhat),1.02+.02*(m@u))


def fit(arm, a, seed, cfg):
    check(arm in ARMS,'unknown arm')
    torch.manual_seed(seed)
    model = base.Lookup(a) if arm=='A3_lookup' else base.StructuralGNN()
    noise, data = generator(20_000_000+seed),generator(30_000_000+seed)
    supervised = arm in ('A1','A2')
    groups = [dict(params=list(model.parameters()),lr=cfg['lr_head'])]
    if supervised:
        edges=supervised_edges(a)
        codec=None
    else:
        m=base.operator(a)
        codec=base.Codecs(10_000_000+seed)
        groups.append(dict(params=list(codec.parameters()),lr=cfg['lr_codec']))
    opt = torch.optim.Adam(groups)
    params=[p for group in groups for p in group['params']]
    trace=[]
    for i in range(cfg['steps']):
        opt.zero_grad(set_to_none=True)
        tau=cfg['tau_start']*(cfg['tau_end']/cfg['tau_start'])**(i/max(1,cfg['steps']-1))
        logits=model(a)
        g=base.hard_gate(logits,tau,noise)
        if supervised:
            loss=structural_loss(g,edges,arm)
        elif arm=='A3_sample':
            loss=sampled_task(g,codec,m,mixed(data,cfg['batch']))
        else:
            loss=codec.loss(m,g)
        check(torch.isfinite(loss),'non-finite training loss')
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(params,cfg['clip'],error_if_nonfinite=True)
        if i in (0,cfg['steps']-1) or (i+1)%100==0:
            trace.append(dict(step=i+1,tau=tau,loss_before=float(loss.detach()),
                              grad_norm_before_clip=float(norm),
                              distinct_sampled=int(g.argmax(1).unique().numel()),
                              distinct_argmax=int(logits.argmax(1).unique().numel())))
        opt.step()
    return model.eval(), None if codec is None else codec.eval(), trace


def score(arm,a,model,codec):
    info=base.evaluate('lookup' if arm=='A3_lookup' else 'gnn',a,model,codec)
    check(info['valid'],'inconsistent views or reindexing')
    for task,record in info['by_task'].items():
        record['separation_fraction']=record['separated']/record['pairs']
    info.update(frequencies=summary_roles(info['roles']),
                role_parameters=sum(x.numel() for x in model.parameters()),
                codec_parameters=0 if codec is None else sum(x.numel() for x in codec.parameters()))
    return info


def run(arm,a,seed,cfg):
    model,codec,trace=fit(arm,a,seed,cfg)
    info=score(arm,a,model,codec)
    state=model_arrays(model,'head.')
    if codec is not None:
        state.update(model_arrays(codec,'temp.'))
    return dict(**info,trace=trace),state
