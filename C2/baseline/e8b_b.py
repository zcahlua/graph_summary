"""B1: independent retraining with frozen roles. B2: readers of identical messages."""
from fractions import Fraction as F
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as fn

import a3_box as base
from e8b_a import sample_loss
from e8b_data import (generator, mixed, model_arrays, message_groups, panel_scores,
                       signature, restore)
from e8b_exact import (affine_bound, message_bound, role_bound, check, rational_operator)
from verify_structure import PLUS, swap_endpoints


def controls():
    plus=tuple(map(int,PLUS))
    return dict(plus=plus, swap=swap_endpoints(plus), leaf=plus[:11]+(2,)+plus[12:],
                shared=(0,)*21)


def task(s):
    n,d=rational_operator(s)
    return torch.as_tensor(n.copy(),dtype=base.DT)/d


def encode(E,t,u):
    check(u.ndim==3 and u.shape[1:]==(21,5), "private input shape")
    z=torch.bmm(u.transpose(0,1),E[t].transpose(1,2)).transpose(0,1).contiguous()
    check(z.shape==(len(u),21,E.shape[1]), "message width")
    return z


def apply_layer(x,t,W,b):
    return torch.bmm(x.transpose(0,1),W[t].transpose(1,2)).transpose(0,1)+b[t]


def receive(D,b,t,m,z):
    return 1.02+.02*(m@apply_layer(z,t,D,b))


def project(d):
    """Fixed positive/negative controls; no learned role uses these weights."""
    check(d in (3,5), "control projection width")
    eye=torch.eye(5,dtype=base.DT)
    E=[]; bias=[]
    for k in range(5):
        omit={(2*k)%5,(2*k+1)%5} if d==3 else set()
        E.append(eye[[j for j in range(5) if j not in omit]])
        bias.append([-1/101 if j in omit else 0. for j in range(5)])
    E=torch.stack(E)
    return E,E.transpose(1,2).contiguous().clone(),torch.tensor(bias,dtype=base.DT)


def update(opt,params,loss,clip):
    check(torch.isfinite(loss),'non-finite B loss')
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm=nn.utils.clip_grad_norm_(params,clip,error_if_nonfinite=True)
    opt.step()
    return float(norm)


def log_step(trace,step,total,loss,grad):
    if step in (1,total) or step%100==0:
        trace.append(dict(step=step,loss_before=float(loss.detach()),grad_norm_before_clip=grad))


def retrain(m,t,width,seed,cfg):
    """A fixed t is the only object passed down from an A run."""
    g=fn.one_hot(t,5).to(base.DT)
    codec=base.Codecs(40_000_000+seed,width)
    params=list(codec.parameters())
    opt=torch.optim.Adam(params,lr=cfg['lr'])
    trace=[]
    for step in range(1,cfg['fit_steps']+1):
        loss=codec.loss(m,g)
        norm=update(opt,params,loss,cfg['clip'])
        log_step(trace,step,cfg['fit_steps'],loss,norm)
    return (codec.E.detach(),codec.D.detach(),codec.b.detach()),trace


class Reader(nn.Module):
    """Fresh local reconstruction followed by known public aggregation."""
    def __init__(self,d,hidden,seed):
        super().__init__()
        rng=generator(seed)
        self.hidden=hidden
        first=hidden or 5
        self.w=nn.Parameter(torch.randn(5,first,d,dtype=base.DT,generator=rng)/math.sqrt(d))
        self.b=nn.Parameter(torch.zeros(5,first,dtype=base.DT))
        if hidden:
            self.v=nn.Parameter(torch.randn(5,5,hidden,dtype=base.DT,generator=rng)/math.sqrt(hidden))
            self.c=nn.Parameter(torch.zeros(5,5,dtype=base.DT))

    def forward(self,z,t,m):
        x=apply_layer(z,t,self.w,self.b)
        if self.hidden:
            x=apply_layer(x.relu(),t,self.v,self.c)
        return 1.02+.02*(m@x)


def readers(d,seed,cfg):
    return dict(affine=Reader(d,0,50_000_000+seed),
                neural=Reader(d,cfg['read_hidden'],60_000_000+seed))


def fit_readers(E,t,m,seed,cfg):
    """Train with the same Z. Each reader has its own optimizer and clip norm."""
    check(not E.requires_grad,'encoder must be frozen')
    saved=E.clone()
    nets=readers(E.shape[1],seed,cfg)
    rng=generator(70_000_000+seed)
    opts={k:torch.optim.Adam(net.parameters(),lr=cfg['lr']) for k,net in nets.items()}
    traces={k:[] for k in nets}
    for step in range(1,cfg['read_steps']+1):
        u=mixed(rng,cfg['batch'])
        y=1.02+.02*(m@u)
        z=encode(E,t,u)
        before=z.clone()
        for name,net in nets.items():
            loss=sample_loss(net(z,t,m),y)
            norm=update(opts[name],list(net.parameters()),loss,cfg['clip'])
            log_step(traces[name],step,cfg['read_steps'],loss,norm)
            check(torch.equal(before,z),'training message was modified in place')
    check(torch.equal(saved,E) and E.grad is None,'encoder changed in B2')
    return nets,traces


def certificates(s,t,E,D,b,nets):
    """No gradients or feedback to fitting. Analyze actual stored coefficients."""
    roles=tuple(t.tolist())
    bound=role_bound(s,roles,E.shape[1])
    msg,od,ob=message_bound(s,roles,E.tolist())
    linear=nets['affine']
    rec={
        'original':affine_bound(s,roles,E.tolist(),D.tolist(),b.tolist()),
        'affine':affine_bound(s,roles,E.tolist(),linear.w.tolist(),linear.b.tolist()),
        'analytic_float_coeff':affine_bound(s,roles,E.tolist(),od,ob)
    }
    a,c=F(bound['exact']),F(msg['exact'])
    check(a<=c,'encoder beats role optimum')
    for name,z in rec.items():
        val=F(z['exact'])
        check(c<=val,'readout beats fixed message optimum')
        z['readout_gap_pp']=float(100*(val-c))
    msg['encoding_gap_pp']=float(100*(c-a))
    # Use role lower bound, not sampled accuracy, to locate the first failed layer.
    if not bound['passes']:
        failure='role'
    elif not msg['passes']:
        failure='encoder'
    elif not rec['original']['passes']:
        failure='readout'
    else:
        failure='pass'
    vals=dict(role=bound,message=msg,implementations=rec,first_failure=failure)
    return vals,torch.from_numpy(od),torch.from_numpy(ob)


@torch.no_grad()
def assess(s,t,E,D,b,nets,panels,saved_messages=None):
    """All readers take the same tensor. MLP performance is finite-panel only."""
    m=task(s)
    for p in (E,D,b):
        check(torch.isfinite(p).all(),'non-finite coefficients')
    cert,od,ob=certificates(s,t,E,D,b,nets)
    messages={}
    metrics={}
    for split,(u,kinds) in panels.items():
        y=1.02+.02*(m@u)
        z=encode(E,t,u)
        if saved_messages is not None:
            check(signature(z)==signature(saved_messages[split]),'saved message mismatch')
            z=saved_messages[split]
        messages[split]=z
        digest=signature(z)
        preds={'original':receive(D,b,t,m,z),'analytic':receive(od,ob,t,m,z)}
        preds.update({k:net(z,t,m) for k,net in nets.items()})
        check(digest==signature(z),'held-out message was modified')
        groups=message_groups(z,y)
        scores={}
        for key,pred in preds.items():
            info=panel_scores(pred,y,kinds)
            check(info['max_percent']+2e-10>=groups['best_common_percent'],
                  'reader beats within-message optimum')
            if key!='neural':
                exact_key='analytic_float_coeff' if key=='analytic' else key
                cap=cert['implementations'][exact_key]['percent']
                # Calibrated matrices are well scaled. Numeric disagreement is flagged, never clipped.
                check(info['max_percent']<=cap+2e-9,'panel exceeds real-arithmetic affine maximum')
            scores[key]=info
        metrics[split]=dict(n_inputs=len(u),n_outputs=y.numel(),dtype=str(z.dtype),
                            shape=list(z.shape),message_sha256=digest,groups=groups,readers=scores)
    return dict(certificate=cert,panels=metrics),messages


def run(s,d,roles,seed,cfg,panels,projection=False):
    t=torch.tensor(roles,dtype=torch.long)
    m=task(s)
    if projection:
        (E,D,b),trace=project(d),[]
    else:
        (E,D,b),trace=retrain(m,t,d,seed,cfg)
    nets,traces=fit_readers(E,t,m,seed,cfg)
    result,msg=assess(s,t,E,D,b,nets,panels)
    state={'E':E,'D':D,'b':b}
    for name,net in nets.items():
        state.update(model_arrays(net,name+'.'))
    totals={'codec':0 if projection else E.numel()+D.numel()+b.numel()}
    totals.update({name:sum(w.numel() for w in net.parameters()) for name,net in nets.items()})
    result.update(roles=t.tolist(),fit_trace=trace,read_trace=traces,
                  parameters=totals,used_parameters={k:n*len(set(roles))//5 for k,n in totals.items()})
    return result,state,msg


def replay(row,weights,messages,panels,cfg):
    t=torch.tensor(row['roles'],dtype=torch.long)
    nets=readers(row['width'],row['seed'],cfg)
    for name,net in nets.items():
        restore(net,weights,name+'.')
    return assess(row['s'],t,weights['E'],weights['D'],weights['b'],nets,panels,messages)[0]
