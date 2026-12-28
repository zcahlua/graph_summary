"""Post-hoc B2 two-factor diagnostic. Anchors only. Never changes primary scores."""
from pathlib import Path
import argparse
import hashlib
import json
import torch

import b2
import support as u
from upper import certify_relu
from verify_b2 import verify_relu_lower


def local_reconstruction(net,z,t):
    return u.core.apply_layer(u.core.apply_layer(z,t,net.w,net.b).relu(),t,net.v,net.c)


def cartesian(pred_u,u_raw,m,rho):
    # sup over the product of *per-node* batch catalogs of each signed violation.
    a=.02*(pred_u-u_raw)/rho
    top=torch.stack([m@(s*a-.02*u_raw).amax(0)-1.02 for s in (-1,1)]).amax(0)
    r=top.relu().square()
    return (r.mean()+r.amax())/2


def train(job,cfg,protocol,E,t,variant):
    net=b2.make_models(job,cfg)['relu']
    if variant in ('active_init','active_cartesian'):
        with torch.no_grad():
            net.w.mul_(protocol['active_radius']/net.w.abs().sum(2,keepdim=True))
            net.b.fill_(protocol['active_bias'])
            net.c.sub_((net.v@net.b.unsqueeze(-1)).squeeze(-1))
    m=u.core.task(3)
    lr,policy,rho=cfg['recipes'][protocol['base']]
    opt=torch.optim.Adam(net.parameters(),lr=lr)
    rng=u.data.generator(70_000_000+job['seed'])
    msg_hash=hashlib.sha256()
    stats=[]
    for i in range(cfg['steps']):
        opt.param_groups[0]['lr']=u.rate(lr,policy,i,cfg['steps'])
        raw=u.data.mixed(rng,cfg['batch'])
        z=u.core.encode(E,t,raw)
        msg_hash.update(z.numpy().tobytes())
        if variant in ('cartesian','active_cartesian'):
            loss=cartesian(local_reconstruction(net,z,t),raw,m,rho)
        else:
            loss=b2.sample_loss(net(z,t,m),1.02+.02*(m@raw),rho)
        norm=u.core.update(opt,list(net.parameters()),loss,cfg['clip'])
        u.core.log_step(stats,i+1,cfg['steps'],loss,norm)
    return net.eval(),msg_hash.hexdigest(),stats


@torch.no_grad()
def assess(job,net,t,E,panels,msg):
    m=u.core.task(3)
    held=b2.measured(net,m,t,panels,msg)
    cert=b2.exact_reader(E,t,net)
    verify_relu_lower(net,E,t.tolist(),cert)
    num=certify_relu(*u.exact.rational_operator(3),t.tolist(),E,net,cert)
    margin=(net.w@E).abs().sum(2)
    interior=(net.b.abs()<margin)
    active=sorted(set(t.tolist()))
    return dict(cert=cert,held=held,checked_vertices=num,
                interior_hyperplanes=[int(interior[k].sum()) for k in active])


def main(out,bdir):
    cfg=u.b_settings()['b2']
    path=u.ROOT/'protocols/B2_followup.json'
    u.check(u.digest(path)==u.check_protocols()[path.name],'diagnostic protocol changed')
    follow=u.read(path)
    u.verify(bdir)
    jobs=[j for j in u.read(bdir/'lock.json')['jobs'] if j['source'] in follow['conditions']]
    u.check(len(jobs)==2*len(follow['seeds']),'anchor count')
    u.begin(out,follow,['b2.py','b2_diagnostic.py','upper.py','verify_b2.py','relu_exact.py','protocols/B2_followup.json','docs/02_B2追加诊断约定.md'],jobs,
            dict(primary=u.digest(bdir/'manifest.json')))
    panels=b2.panels(cfg)
    tab=[]
    for job in jobs:
        key=job['id']
        ref=u.read(bdir/(key+'.json'))
        E,t=b2.source(job,None)
        msg=u.data.read_arrays(bdir/(key+'.npz'))
        u.check(torch.equal(E,msg.pop('E')),'different encoder')
        for variant in follow['variants']:
            net,code,logs=train(job,cfg,follow,E,t,variant)
            u.check(code==ref['recipes_data']['margin']['stream_hash'],'different training stream')
            result=assess(job,net,t,E,panels,msg)
            for split,p in result['held'].items():
                u.check(p['message_hash']==ref['held'][split]['digest'],'different held message')
            uid=key+'_'+variant
            u.save(out/(uid+'.json'),dict(id=uid,arm=variant,train_hash=code,trace=logs,**result))
            u.data.save_arrays(out/(uid+'.npz'),**u.data.model_arrays(net,'net.'))
            rec=dict(id=key,arm=variant,source=job['source'],seed=job['seed'],
                     exact_pct=result['cert']['percent'],passes=result['cert']['passes'],
                     panel_pct=result['held']['test']['max_percent'],
                     interior_boundaries=sum(result['interior_hyperplanes']))
            tab.append(rec)
            print(rec,flush=True)
    u.csv_out(out/'summary.csv',tab)
    u.finish(out)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--b2',type=Path,required=True)
    argv=parser.parse_args()
    main(argv.out,argv.b2)
