"""Narrowly scoped post-hoc checks. Does NOT simulate float32 runtime arithmetic."""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as fn
import support as u
import b1
from verify_b2 import verify_rational_linear


def storage(t,E,D,b):
    def risk(x,y,z):
        return u.exact.affine_bound(3,t,x.tolist(),y.tolist(),z.tolist())
    a,c,v=[x.float().double() for x in (E,D,b)]
    msg,dstar,bstar=u.exact.message_bound(3,t,a.tolist())
    oracle_D=torch.from_numpy(dstar).float().double()
    oracle_b=torch.from_numpy(bstar).float().double()
    return dict(original=risk(E,D,b),encoder_only=risk(a,D,b),reader_only=risk(E,c,v),
                both=risk(a,c,v),fixed_rounded_E=msg,
                analytic_reader_rounded=risk(a,oracle_D,oracle_b))


def posthoc(folder):
    result={}
    for part in ('b1','link'):
        src=folder/part
        u.verify(src)
        for job in u.read(src/'lock.json')['jobs']:
            name=job['id']
            orig=u.read(src/(name+'.json'))
            if part=='link':
                score=orig['original']['global_score']
            else:
                if job['width']==5:
                    continue
                score=orig['trace'][-1]['certificate']['implementation']
            if not score['passes']:
                continue
            states=u.states_from(src/(name+'.pt'))
            c=(states['b1'] if part=='link' else states)[4000]['models']['codec']
            rec=storage(orig['roles'],c['E'],c['D'],c['b'])
            u.check(rec['original']['exact']==score['exact'],'changed B1 weights')
            result[name]=rec
    return result


def shifted(codec,gate,m,rho):
    # Same formula as C1 before clipping, with .02 / rho instead of 2.
    delta=codec.D@codec.E-torch.eye(5,dtype=u.DT)
    proj=m@gate
    values=[]
    for sign in (-1,1):
        d=sign*(.02/rho)*codec.b+(
            sign*(.02/rho)*delta-.02*torch.eye(5,dtype=u.DT)).abs().sum(-1)
        values.append(proj@d-1.02)
    e=torch.stack(values).amax(0).relu().square()
    return (e.mean()+e.amax())/2


def fit(j,cfg,base,ref):
    torch.manual_seed(j['seed'])
    codec=b1.fresh(j)
    t=u.roles(3,j['head'])
    gate=fn.one_hot(torch.tensor(t),5).to(u.DT)
    m=u.core.task(3)
    params=list(codec.parameters())
    opt=torch.optim.Adam(params,lr=cfg['lr'])
    u.check(u.identical(codec.state_dict(),ref[0]['models']['codec']),'different initial states')
    u.check(torch.equal(shifted(codec,gate,m,.01),codec.loss(m,gate)),'loss at .01')
    trace=[]
    snapshots={}
    for i in range(cfg['steps']):
        opt.param_groups[0]['lr']=u.rate(cfg['lr'],j['policy'],i,cfg['steps'])
        loss=shifted(codec,gate,m,cfg['rho_train'])
        u.core.update(opt,params,loss,base['clip'])
        if i+1 in base['record']:
            snapshots[i+1]=u.snapshot(i+1,{'codec':codec},{'adam':opt},{})
            score=b1.assess(j,codec)
            trace.append(dict(step=i+1,**score))
    E,D,b=[v.detach() for v in (codec.E,codec.D,codec.b)]
    rec=storage(t,E,D,b)
    verify_rational_linear(3,t,E,D,b,rec['original'])
    return dict(job=j,trace=trace,coefficients=rec),snapshots


def main(root,out):
    config=u.b_settings()
    path=u.ROOT/'protocols/margin_check.json'
    u.check(u.digest(path)==u.check_protocols()[path.name],'wrong protocol')
    cfg=u.read(path)
    jobs=[j for j in b1.design(config)
          if [j['s'],j['width'],j['head']] in cfg['conditions'] and j['policy'] in cfg['schedules']]
    u.check(len(jobs)==4*len(config['seeds']),'post-hoc design')
    u.begin(out,cfg,['precision.py','b1.py','verify_b2.py','protocols/margin_check.json',
                    'docs/05_精度与编码器诊断.md'],jobs,
             {k:u.digest(root/k/'manifest.json') for k in ['b1','link']})
    u.save(out/'crossed_storage.json',posthoc(root))
    rows=[]
    for job in jobs:
        name=job['id']
        ref=u.states_from(root/'b1'/(name+'.pt'))
        rec,states=fit(job,cfg,config['b1'],ref)
        u.save(out/(name+'.json'),rec)
        u.store_states(out/(name+'.pt'),states)
        c=rec['coefficients']
        row=dict(id=name,source=job['source'],seed=job['seed'],
                 main_pct=u.read(root/'b1'/(name+'.json'))['trace'][-1]['impl_pct'],
                 exact_pct=c['original']['percent'],pass_1pct=c['original']['passes'],
                 rounded_pct=c['both']['percent'],rounded_pass=c['both']['passes'])
        rows.append(row)
        print(row,flush=True)
    u.csv_out(out/'summary.csv',rows)
    u.finish(out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    main(args.root,args.out)
