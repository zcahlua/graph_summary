"""Frozen handoff for ALL valid A heads. No source-model parameters are loaded."""
import argparse
import hashlib
from pathlib import Path
import traceback

import torch
import torch.nn.functional as nnf

import support as u
import b2


def normalize(seq):
    d={}
    return [d.setdefault(x,len(d)) for x in seq]


def design(handoffs):
    jobs={}
    mapping=[]
    for p in sorted(handoffs.glob('*.json')):
        h=u.read(p)
        u.check(set(h)=={'id','seed','roles','canonical'},'unexpected handoff information')
        u.check(h['canonical']==normalize(h['roles']) and len(h['roles'])==21,'wrong label normalization')
        seed=h['seed']
        name='h'+str(seed)+'_'+''.join(map(str,h['canonical']))
        jobs[name]=dict(id=name,seed=seed,roles=h['canonical'],width=3,readers=['affine','relu'])
        mapping.append(dict(origin=h['id'],seed=seed,unit=name,sha256=u.digest(p)))
    u.check(len(mapping)==18*len(u.b_settings()['seeds']),'incomplete A handoff')
    return list(jobs.values()),mapping


def retrain(job,cfg,saved=None):
    """Equivalent to the locked B1 flat recipe, using only canonical roles and seed."""
    torch.manual_seed(job['seed'])
    m=u.core.task(3)
    codec=u.base.Codecs(40_000_000+job['seed'],3)
    g=nnf.one_hot(torch.tensor(job['roles']),5).to(u.DT)
    params=list(codec.parameters())
    opt=torch.optim.Adam(params,lr=cfg['lr'])
    mods={'codec':codec}
    opts={'adam':opt}
    first=0 if saved is None else u.restore(saved,mods,opts,{})
    checkpoints={}
    for i in range(first,cfg['steps']):
        if i in cfg['record']:
            checkpoints[i]=u.snapshot(i,mods,opts,{})
        u.core.update(opt,params,codec.loss(m,g),cfg['clip'])
    checkpoints[cfg['steps']]=u.snapshot(cfg['steps'],mods,opts,{})
    return checkpoints


def original(t,m,E,D,b,panels,msg):
    info=u.exact.affine_bound(3,t.tolist(),E.tolist(),D.tolist(),b.tolist())
    measured={}
    for split,(x,labels) in panels.items():
        z=msg[split]
        yhat=u.core.receive(D,b,t,m,z)
        measured[split]=u.data.panel_scores(yhat,1.02+.02*(m@x),labels)
        u.check(measured[split]['max_percent']<=info['percent']+1e-9,'B1 transfer risk')
    return dict(global_score=info,panels=measured)


def run(job,cfg,panels,out):
    t=torch.tensor(job['roles'])
    m=u.core.task(3)
    states=retrain(job,cfg['b1'])
    codec=states[cfg['b1']['steps']]['models']['codec']
    E=codec['E']
    msg={s:u.core.encode(E,t,x) for s,(x,l) in panels.items()}
    frozen=b2.freeze_info(job,E,t,panels,msg)
    impl=original(t,m,E,codec['D'],codec['b'],panels,msg)
    u.check(float(frozen['message']['percent'])<=impl['global_score']['percent']+1.e-12,'impl risk mismatch')
    readers,trace,h=b2.train(job,cfg['b2'],E,t,'margin')
    scores=b2.scores(job,cfg['b2'],E,t,readers,'margin',panels,msg,frozen['message'])
    key=job['id']
    u.store_states(out/(key+'.pt'),dict(b1=states,b2=readers))
    u.data.save_arrays(out/(key+'.npz'),**msg)
    record=dict(**job,role=frozen['role'],message=frozen['message'],held=frozen['held'],
                encoder_hash=frozen['encoder_hash'],original=impl,train_hash=h,logs=trace,scores=scores)
    u.save(out/(key+'.json'),record)
    return summary(record)


def summary(rec):
    R=rec['role'];Z=rec['message'];I=rec['original']['global_score']
    final={x['reader']:x['global'] for x in rec['scores'] if x['step']==2000}
    return dict(role_pct=R['percent'],msg_pct=Z['percent'],impl_pct=I['percent'],
                first_failure='role' if not R['passes'] else 'encoder' if not Z['passes'] else
                              'readout' if not I['passes'] else 'pass',
                b1_pass=I['passes'],affine_pct=final['affine']['percent'],
                affine_pass=final['affine']['passes'],relu_pct=final['relu']['percent'],
                relu_pass=final['relu']['passes'])


def main(a,out):
    cfg=u.b_settings()
    u.verify(a)
    u.verify_sources(u.read(a/'lock.json'))
    u.check(not u.read(a/'failures.json'),'invalid A inputs')
    jobs,mapping=design(a/'handoff')
    u.begin(out,cfg,['transfer.py','b2.py','relu_exact.py','protocols/A.json','docs/04_A实验设计.md'],
            jobs,dict(A=u.digest(a/'manifest.json')))
    u.save(out/'links.json',mapping)
    panels=b2.panels(cfg['b2'])
    errors=[]
    values={}
    for i,job in enumerate(jobs):
        try:
            info=run(job,cfg,panels,out)
            values[job['id']]=info
            print(i+1,len(jobs),job['id'],info['first_failure'],flush=True)
        except Exception as exc:
            errors.append(dict(id=job['id'],error=repr(exc)))
            traceback.print_exc()
    u.csv_out(out/'all_heads.csv',[dict(**link,**values.get(link['unit'],{'first_failure':'invalid'}))
                                    for link in mapping])
    u.save(out/'failures.json',errors)
    u.finish(out)
    u.check(not errors,'invalid transfer units')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--a',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    main(args.a,args.out)
