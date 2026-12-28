"""C2-B1. Fixed assignments, independent fresh codecs, and exact risk paths."""
import argparse
from fractions import Fraction as F
from pathlib import Path
import time
import traceback

import torch
import torch.nn.functional as nnf

import support as u

def design(cfg):
    b=cfg['b1']
    items=[]
    for seed in cfg['seeds']:
        for s,d,n in b['primary']+b['controls']:
            schedules=b['schedules'] if [s,d,n] in b['primary'] else [b['control_schedule']]
            for sch in schedules:
                name=u.b1_name(s,d,n,sch)
                items.append(dict(id=f'{name}_{seed}',source=name,s=s,width=d,head=n,
                                  seed=seed,policy=sch,asym=[s,d,n] in b['independent_initial_decoder']))
    u.check(len({j['id'] for j in items})==len(items)==16*len(cfg['seeds']),'B1 design')
    return items


def fresh(job):
    seed=job['seed']
    d=job['width']
    codec=u.base.Codecs(40_000_000+seed,d)
    if job['asym']:
        with torch.no_grad():
            codec.D.copy_(u.base.Codecs(41_000_000+seed,d).D)
    return codec


@torch.no_grad()
def assess(job,codec,full=False):
    s,d=job['s'],job['width']
    t=u.roles(s,job['head'])
    gate=nnf.one_hot(torch.tensor(t),5).to(u.DT)
    matrix=u.core.task(s)
    e,D,b=[p.tolist() for p in (codec.E,codec.D,codec.b)]
    role=u.exact.role_bound(s,t,d)
    msg,_,_=u.exact.message_bound(s,t,e)
    impl=u.exact.affine_bound(s,t,e,D,b)
    a,z,r=[F(v['exact']) for v in (role,msg,impl)]
    u.check(a<=z<=r,'risk ordering')
    u.check((u.header(s,job['head'])['structural_width']<=d)==role['passes'],'role threshold')
    fixed=u.base.exact_certificate(u.base.tree(),t,codec,steps=s)
    u.check(fixed['passes']==impl['passes'],'independent threshold')
    rad=[[F(x) for x in v] for v in msg['radii']]
    W,den=u.exact.masses(s,t)
    # At fixed E, an affine readout attains the minimum possible signed
    # violation 1.98*alpha - 1, independently of the relative-risk objective.
    rr=[]
    for row in W:
        for j in range(5):
            alpha=sum(int(w)*rad[k][j] for k,w in enumerate(row))/den
            rr.append(max(F(0),F(99,50)*alpha-1))
    best=(sum(x*x for x in rr)/105+max(rr)**2)/2
    loss=codec.loss(matrix,gate).item()
    u.check(loss+1.e-11>=float(best),'Box below attainable bound')
    failure=('role' if not role['passes'] else 'encoder' if not msg['passes'] else
             'readout' if not impl['passes'] else 'pass')
    out=dict(role_pct=role['percent'],msg_pct=msg['percent'],impl_pct=impl['percent'],
             role_pass=role['passes'],msg_pass=msg['passes'],impl_pass=impl['passes'],
             code_gap_pp=float(100*(z-a)),reader_gap_pp=float(100*(r-z)),
             margin_pp=float(1-100*r),failure=failure,alpha=msg['max_mass'],
             worst_row=impl['row'],worst_j=impl['coordinate'],box=loss,
             best_box_given_E=float(best),fit_gap_box=loss-float(best),
             max_signed_excess=fixed['max_signed_excess'])
    if full:
        out.update(certificate=dict(role=role,message=msg,implementation=impl,box=fixed))
    return out


def fit(job, cfg, saved=None, until=None, score=True):
    torch.manual_seed(job['seed'])
    codec=fresh(job)
    matrix=u.core.task(job['s'])
    t=u.roles(job['s'],job['head'])
    gate=nnf.one_hot(torch.tensor(t),5).to(u.DT)
    params=list(codec.parameters())
    modules={'codec':codec}
    opts={'adam':torch.optim.Adam(params,lr=cfg['lr'])}
    start=0 if saved is None else u.restore(saved,modules,opts,{})
    end=until or cfg['steps']
    u.check(start<=end<=cfg['steps'],'B1 step range')
    states={}
    trace=[]
    def capture(step):
        states[step]=u.snapshot(step,modules,opts,{},dict(policy=job['policy'],lr0=cfg['lr'],T=cfg['steps']))
        if score:
            row=assess(job,codec,full=step==cfg['steps'])
            trace.append(dict(step=step,adam_steps=int(opts['adam'].state.get(params[0],{}).get('step',0)),**row))
    if start==0:
        capture(0)
    for i in range(start,end):
        if i==cfg['reset_after'] and job['policy']=='restart':
            opts['adam']=torch.optim.Adam(params,lr=cfg['lr'])
        opt=opts['adam']
        opt.param_groups[0]['lr']=u.rate(cfg['lr'],job['policy'],i,cfg['steps'])
        loss=codec.loss(matrix,gate)
        u.core.update(opt,params,loss,cfg['clip'])
        if i+1 in cfg['record'] or i+1==end:
            capture(i+1)
    return trace,states


def flatten(record):
    for row in record['trace']:
        yield {**{k:record[k] for k in ('id','source','seed','head','s','width','policy','asym','distinct','structural_width')},
               **{k:v for k,v in row.items() if k!='certificate'}}


def main(out):
    cfg=u.b_settings()
    jobs=design(cfg)
    u.begin(out,cfg,['b1.py','protocols/B.json','docs/01_B实验设计.md'],jobs)
    flat=[]
    errors=[]
    controls=[]
    for j,job in enumerate(jobs):
        start=time.monotonic()
        prefix=out/job['id']
        try:
            trace,states=fit(job,cfg['b1'])
            heading=u.header(job['s'],job['head'])
            rec=dict(**job,**heading,trace=trace,seconds=time.monotonic()-start)
            if job['asym']:
                identity=u.base.Codecs(40_000_000+job['seed'],job['width'])
                zero=assess(job,identity)
                u.check(zero['impl_pass'] and not trace[0]['impl_pass'],'trivial and asymmetric controls')
                controls.append(dict(seed=job['seed'],identity_start=zero,independent_start=trace[0]))
            if job['policy']=='restart':
                other=u.states_from(out/(u.b1_name(job['s'],job['width'],job['head'],'flat')+'_'+str(job['seed'])+'.pt'))
                for key in ('models','optimizers'):
                    u.check(u.identical(states[400][key],other[400][key]),'unequal restart fork')
            u.store_states(prefix.with_suffix('.pt'),states)
            u.save(prefix.with_suffix('.json'),rec)
            flat.extend(flatten(rec))
            print(f"{j+1}/{len(jobs)} {job['id']} {trace[-1]['impl_pct']:.10f}% {trace[-1]['failure']}",flush=True)
        except Exception as exc:
            errors.append(dict(id=job['id'],error=repr(exc)))
            traceback.print_exc()
    u.save(out/'failures.json',errors)
    u.csv_out(out/'trajectory.csv',flat)
    u.csv_out(out/'final.csv',[r for r in flat if r['step']==cfg['b1']['steps']])
    u.save(out/'identity_control.json',controls)
    u.finish(out)
    u.check(not errors,'B1 invalid units, see failures.json')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    main(parser.parse_args().out)
