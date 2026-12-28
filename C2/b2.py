"""Frozen-encoder readout calibration. Readers in a group share actual Z tensors."""
import argparse
from fractions import Fraction as F
from pathlib import Path
import hashlib
import time
import traceback

import torch

import support as u
import relu_exact


def panels(cfg):
    result={}
    for name in ('validation','test'):
        x=u.data.mixed(u.data.generator(cfg[name+'_seed']),2*cfg['per_law'])
        kinds=['uniform']*cfg['per_law']+['endpoints']*cfg['per_law']
        if name=='test':
            options={'test_seed':cfg['test_seed'],'test_per_law':cfg['per_law']}
            x,kinds=u.data.panel(options,'test')
            x=torch.cat([x,-x[-1155:]],0)
            kinds.extend(['high_'+k for k in kinds[-1155:]])
        result[name]=(x,kinds)
    all_x=torch.cat([x for x,_ in result.values()])
    u.check(len(all_x)==len(all_x.unique(dim=0)), 'duplicated test or validation inputs')
    return result


def design(cfg):
    b=cfg['b2']
    jobs=[]
    for seed in cfg['seeds']:
        for tag in b['anchors']+b['other_controls']+b['frozen_b1']:
            proj=tag.startswith('project_')
            name=tag.split('_')[1][:-1]
            d=int(tag.split('_')[1][-1])
            recipes=list(b['recipes']) if tag in b['anchors'] else [b['fixed_recipe']]
            readers=list(b['readers'])
            if tag==b['capacity_control']:
                readers+=['wide']
            jobs.append(dict(id=f'{tag}_{seed}',seed=seed,source=tag,width=d,head=name,
                             projection=proj,recipes=recipes,readers=readers))
    u.check(len({j['id'] for j in jobs})==13*len(cfg['seeds']) and sum(len(j['recipes'])*len(j['readers']) for j in jobs)==39*len(cfg['seeds']),
            'B2 design')
    return jobs


def source(job,b1):
    t=torch.tensor(u.roles(3,job['head']),dtype=torch.long)
    d=job['width']
    if job['projection']:
        if d==4:
            E=torch.stack([torch.eye(5,dtype=u.DT)[[i for i in range(5) if i!=k]] for k in range(5)])
        else:
            E=u.core.project(d)[0]
    else:
        rec=u.read(b1/(job['id']+'.json'))
        u.check(rec['roles']==t.tolist() and rec['width']==d and rec['s']==3,'wrong B1 assignment')
        E=u.states_from(b1/(job['id']+'.pt'))[rec['trace'][-1]['step']]['models']['codec']['E'].clone()
    u.check(not E.requires_grad and list(E.shape)==[5,d,5],'encoder mismatch')
    return E,t


def make_models(job,cfg):
    nets={}
    for key in job['readers']:
        hidden={'affine':0,'relu':cfg['hidden'],'wide':cfg['wide']}[key]
        offset={'affine':50_000_000,'relu':60_000_000,'wide':61_000_000}[key]
        nets[key]=u.core.Reader(job['width'],hidden,offset+job['seed'])
    return nets


def sample_loss(pred,y,rho):
    r=((pred-y).abs()/rho-y).amax(0).relu().square()
    return .5*(r.mean()+r.amax())


def train(job,cfg,E,t,recipe,saved=None,until=None):
    """Only training tasks and fixed messages. No scores feed Adam."""
    m=u.core.task(3)
    lr,schedule,eta=cfg['recipes'][recipe]
    torch.manual_seed(job['seed'])
    nets=make_models(job,cfg)
    opts={k:torch.optim.Adam(net.parameters(),lr=lr) for k,net in nets.items()}
    rng=u.data.generator(70_000_000+job['seed'])
    stream={'samples':rng}
    stored=u.data.signature(E)
    start=0 if saved is None else u.restore(saved,nets,opts,stream)
    stop=until or cfg['steps']
    records={}
    h=hashlib.sha256()
    stats={k:dict(zeros=0,zeros_last_200=0,last_nonzero=None,first_zero=None,
                  trace=[]) for k in nets}
    def capture(i):
        records[i]=u.snapshot(i,nets,opts,stream,
                     dict(recipe=recipe,eta=eta,lr0=lr,policy=schedule,T=cfg['steps']))
    if start==0:
        capture(0)
    for i in range(start,stop):
        rate=u.rate(lr,schedule,i,cfg['steps'])
        raw=u.data.mixed(rng,cfg['batch'])
        truth=1.02+.02*(m@raw)
        z=u.core.encode(E,t,raw)
        before=z.clone()
        h.update(z.numpy().tobytes())
        for key,net in nets.items():
            opts[key].param_groups[0]['lr']=rate
            loss=sample_loss(net(z,t,m),truth,eta)
            n=u.core.update(opts[key],list(net.parameters()),loss,cfg['clip'])
            value=loss.item()
            log=stats[key]
            if value>0:
                log['last_nonzero']=i+1
            else:
                log['zeros']+=1
                log['zeros_last_200']+=int(i>=cfg['steps']-200)
                if log['first_zero'] is None:
                    log['first_zero']=i+1
            if (i+1)%100==0 or i==0:
                log['trace'].append(dict(step=i+1,loss_before=value,gradient_before_clip=n,lr=rate))
            u.check(torch.equal(z,before),'shared message overwritten in training')
        if i+1 in cfg['record'] or i+1==stop:
            capture(i+1)
    u.check(u.data.signature(E)==stored,'encoder drift')
    return records,stats,h.hexdigest()


@torch.no_grad()
def measured(net,m,t,panels,msg):
    results={}
    for split,(raw,labels) in panels.items():
        target=1.02+.02*(m@raw)
        z=msg[split]
        code=u.data.signature(z)
        scores=u.data.panel_scores(net(z,t,m),target,labels)
        u.check(code==u.data.signature(z),'message changed at evaluation')
        results[split]=dict(**scores,message_hash=code)
    return results


@torch.no_grad()
def exact_reader(E,t,net):
    if net.hidden:
        return relu_exact.max_error(3,t.tolist(),E,net)
    return u.exact.affine_bound(3,t.tolist(),E.tolist(),net.w.tolist(),net.b.tolist())


@torch.no_grad()
def freeze_info(job,E,t,panels,msg):
    role=u.exact.role_bound(3,tuple(t.tolist()),job['width'])
    best,D,b=u.exact.message_bound(3,t.tolist(),E.tolist())
    u.check(F(role['exact'])<=F(best['exact']),'frozen message bound')
    out={}
    for split,(raw,kinds) in panels.items():
        z=msg[split]
        m=u.core.task(3)
        y=1.02+.02*(m@raw)
        pred=u.core.receive(torch.from_numpy(D),torch.from_numpy(b),t,m,z)
        out[split]=dict(digest=u.data.signature(z),shape=list(z.shape),
                        ideal_numeric=u.data.panel_scores(pred,y,kinds),groups=u.data.message_groups(z,y))
    return dict(encoder_hash=u.data.signature(E),roles=t.tolist(),role=role,message=best,held=out)


@torch.no_grad()
def scores(job,cfg,E,t,states,recipe,panels,msg,best):
    nets=make_models(job,cfg)
    readings=[]
    m=u.core.task(3)
    for step in cfg['record']:
        for key,net in nets.items():
            net.load_state_dict(states[step]['models'][key])
            net.eval()
            scores=measured(net,m,t,panels,msg)
            total=sum(p.numel() for p in net.parameters())
            record=dict(reader=key,step=step,recipe=recipe,panels=scores,parameters=total,
                        active=total*int(t.unique().numel())//5)
            if step==cfg['steps'] or (step==200 and key=='affine'):
                cert=exact_reader(E,t,net)
                u.check(F(best['exact'])<=F(cert['exact']),'beats same-message optimum')
                for z in scores.values():
                    u.check(z['max_percent']<=cert['percent']+1e-9,'numerical exceedance')
                record['global']=cert
            readings.append(record)
    return readings


def flatten(row):
    for recipe,info in row['recipes_data'].items():
        for r in info['scores']:
            key=r['reader']
            logs=info['stats'][key]
            cert=r.get('global')
            panel=r['panels']['test']
            yield dict(id=row['id'],source=row['source'],seed=row['seed'],width=row['width'],
                       recipe=recipe,reader=key,active=r['active'],step=r['step'],
                       role_pct=row['role']['percent'],msg_pct=row['message']['percent'],
                       val_pct=r['panels']['validation']['max_percent'],test_pct=panel['max_percent'],
                       test_pass=panel['passes'],test_hash=panel['message_hash'],
                       global_pct=cert['percent'] if cert else None,global_pass=cert['passes'] if cert else None,
                       global_minus_test_pp=cert['percent']-panel['max_percent'] if cert else None,
                       margin_pp=float(1-100*F(cert['exact'])) if cert else None,
                       zero_batches=logs['zeros'] if r['step']==info['total_steps'] else None,
                       zero_last_200=logs['zeros_last_200'] if r['step']==info['total_steps'] else None)


def main(out,b1):
    cfg=u.b_settings()
    settings=cfg['b2']
    u.verify(b1)
    u.check(u.read(b1/'failures.json')==[],'B1 incomplete')
    u.verify_sources(u.read(b1/'lock.json'))
    jobs=design(cfg)
    u.begin(out,cfg,['b2.py','relu_exact.py','protocols/B.json','docs/01_B实验设计.md'],jobs,
            dict(b1=u.digest(b1/'manifest.json')))
    held=panels(settings)
    u.data.save_arrays(out/'inputs.npz',**{k:z for k,(z,l) in held.items()})
    u.save(out/'groups.json',{k:l for k,(z,l) in held.items()})
    errors=[]
    flat=[]
    for i,job in enumerate(jobs):
        start=time.monotonic()
        prefix=out/job['id']
        try:
            E,t=source(job,b1)
            msg={name:u.core.encode(E,t,x) for name,(x,kinds) in held.items()}
            u.data.save_arrays(prefix.with_suffix('.npz'),E=E,**msg)
            frozen=freeze_info(job,E,t,held,msg)
            rec={}
            for recipe in job['recipes']:
                states,stats,seq=train(job,settings,E,t,recipe)
                u.store_states(out/(job['id']+'_'+recipe+'.pt'),states)
                measures=scores(job,settings,E,t,states,recipe,held,msg,frozen['message'])
                rec[recipe]=dict(scores=measures,stats=stats,stream_hash=seq,total_steps=settings['steps'])
                passed=[(r['reader'],round(r['global']['percent'],7),r['global']['passes'])
                        for r in measures if r['step']==settings['steps']]
                print(f"{i+1}/{len(jobs)} {job['id']} {recipe}",passed,flush=True)
            u.check(len({v['stream_hash'] for v in rec.values()})==1,'unpaired readouts')
            result=dict(**job,**frozen,recipes_data=rec,seconds=time.monotonic()-start)
            u.save(prefix.with_suffix('.json'),result)
            flat.extend(flatten(result))
        except Exception as exc:
            errors.append(dict(id=job['id'],error=repr(exc)))
            traceback.print_exc()
    u.save(out/'failures.json',errors)
    u.csv_out(out/'trajectory.csv',flat)
    u.csv_out(out/'final.csv',[r for r in flat if r['step']==settings['steps']])
    u.finish(out)
    u.check(not errors,'B2 invalid units, see failures.json')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--b1',type=Path,required=True)
    args=parser.parse_args()
    main(args.out,args.b1)
