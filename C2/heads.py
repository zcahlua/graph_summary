"""Structure parameterizations and label-free initial logit-scale calibration."""
import argparse
from pathlib import Path
import math
import statistics

import torch
from torch import nn

import support as u




def config():
    u.b_settings()
    p=u.ROOT/'protocols/A.json'
    u.check(u.digest(p)==u.check_protocols()[p.name],'A protocol changed')
    return u.read(p)


def centered(x):
    return x-x.mean(-1,keepdim=True)


def scale(x):
    return 5*torch.tanh(centered(x)/5)


class ScaledGNN(u.base.StructuralGNN):
    def forward(self,a):
        x=a.new_ones(len(a),1)
        for layer in self.layers:
            terms=a[:,:,None]*x[None,:,:]
            agg=terms.transpose(1,2).sort(dim=-1).values.contiguous().sum(-1)
            h=centered(layer(torch.cat((x,agg),1)))
            x=h*torch.rsqrt(h.square().mean(-1,keepdim=True)+1e-5)
        return scale(self.head(x))


class ScaledTable(u.base.Lookup):
    def forward(self,a):
        return scale(super().forward(a))


def build(kind,a,seed):
    torch.manual_seed(seed)
    if kind=='gnn':
        return ScaledGNN()
    if kind=='raw_gnn':
        return u.base.StructuralGNN()
    if kind=='table':
        return ScaledTable(a)
    if kind=='raw_table':
        return u.base.Lookup(a)
    raise ValueError(kind)


def gate(logits,tau,noise_scale,rng):
    unique,ids=torch.unique(logits.detach(),dim=0,return_inverse=True)
    noise=-torch.empty_like(unique).exponential_(generator=rng).log()
    scores=logits+noise_scale*noise[ids]
    p=(scores/tau).softmax(-1)
    hard=torch.nn.functional.one_hot(scores.argmax(-1),5).to(u.DT)
    return hard+(p-p.detach())


def entropy(p):
    return -(p*p.clamp_min(1e-300).log()).sum(-1)


def diversity_penalty(p):
    return 1-(entropy(p.mean(0))-entropy(p).mean())/math.log(5)


def movement(new,old):
    d=centered(new-old)
    structural=d-d.mean(0,keepdim=True)
    return d.square().mean().sqrt().item(),structural.square().mean().sqrt().item()


def probe(cfg):
    a=u.base.tree()
    results=[]
    for kind in ['raw_gnn','raw_table','table','gnn']:
        default=cfg['lookup_lr'] if kind=='table' else cfg['raw_lr']
        for lr in (cfg['candidates'] if kind=='gnn' else [default]):
            values=[]
            for seed in cfg['probe_seeds']:
                rng=u.data.generator(92_000_000+seed)
                for _ in range(cfg['probes_per_seed']):
                    net=build(kind,a,seed)
                    opt=torch.optim.Adam(net.parameters(),lr=lr)
                    logits=net(a)
                    # An isotropic gradient in output space, used only for the probe.
                    directions=torch.randn(logits.shape,generator=rng,dtype=u.DT)
                    loss=(centered(logits)*directions).sum()/math.sqrt(logits.numel())
                    u.core.update(opt,list(net.parameters()),loss,cfg['clip'])
                    with torch.no_grad():
                        values.append(list(movement(net(a),logits)))
            results.append(dict(model=kind,lr=lr,median=statistics.median(x[0] for x in values),
                                structural=statistics.median(x[1] for x in values),samples=values))
    target=next(r['median'] for r in results if r['model']=='table')
    best=min((r for r in results if r['model']=='gnn'),key=lambda r:(abs(math.log(r['median']/target)),r['lr']))
    return dict(gnn_lr=best['lr'],table_lr=cfg['lookup_lr'],matched=best['median'],target=target,
                gnn_structural=best['structural'],rows=results)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    result=probe(config())
    u.save(p.parse_args().out,result)
    for row in result['rows']:
        print(row['model'],row['lr'],row['median'],row['structural'])
    print('Chosen scale:',result['gnn_lr'])
