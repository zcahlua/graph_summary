"""C2-A. Roles trained only after the B1/B2 calibration and verification gates."""
import argparse
from pathlib import Path
import time
import traceback
import math
import csv
from collections import Counter

import torch

import support as u
import heads
import e8b_a as ref
from verify_structure import canonical


def design(cfg,probe):
    jobs=[]
    for seed in cfg['seeds']:
        for name,method,kind,anneal,diverse in cfg['jobs']:
            lr=cfg['raw_lr'] if kind.startswith('raw') else probe[kind+'_lr']
            jobs.append(dict(id=name+'_'+str(seed),arm=name,seed=seed,method=method,model=kind,
                             lr=lr,anneal=anneal,diverse=diverse))
    u.check(len({j['id'] for j in jobs})==len(jobs)==18*len(cfg['seeds']),'A jobs')
    return jobs


def family_cost(g,edges,method):
    hist=g[edges[0]].T@g[edges[1]]
    templates=ref.templates()
    size=((25-templates.sum((1,2)))/2).long()
    if method=='cycle':
        idx=size==5
        templates,size=templates[idx],size[idx]
        u.check(len(templates)==12,'wrong cycle template count')
    costs=(templates*hist).sum((1,2))
    low=costs.amin()
    winners=costs.detach()==low.detach()
    weights=torch.bincount(size[winners],minlength=7).to(u.DT)/winners.sum()
    return low/edges.shape[1],weights[4:7]


def init(job,cfg,a):
    seed=job['seed']
    net=heads.build(job['model'],a,seed)
    models={'head':net}
    groups=[dict(params=list(net.parameters()),lr=job['lr'])]
    if job['method'] in ('sample','box'):
        models['codec']=u.base.Codecs(10_000_000+seed)
        groups.append(dict(params=list(models['codec'].parameters()),lr=cfg['codec_lr']))
    opts={'adam':torch.optim.Adam(groups)}
    rng={'noise':u.data.generator(20_000_000+seed),'sample':u.data.generator(30_000_000+seed)}
    return models,opts,rng


def fit(job,cfg,a,saved=None,until=None):
    """Never constructs a conflict graph in a task-only arm, including diagnostics."""
    method=job['method']
    models,opts,rng=init(job,cfg,a)
    net=models['head']
    params=[z for model in models.values() for z in model.parameters()]
    opt=opts['adam']
    if method in ('edge','soft_edge','all','cycle'):
        edges=ref.supervised_edges(a)
    else:
        m=u.base.operator(a)
    first=0 if saved is None else u.restore(saved,models,opts,rng)
    stop=until or cfg['steps']
    u.check(first<stop<=cfg['steps'],'bad range')
    trace=[]
    states={}
    if first==0:
        states[0]=u.snapshot(0,models,opts,rng)
    for i in range(first,stop):
        alpha=i/(cfg['steps']-1)
        tau=cfg['temp'][0]*(cfg['temp'][1]/cfg['temp'][0])**alpha
        sigma=cfg['noise_min']**alpha if job['anneal'] else 1.
        opt.zero_grad(set_to_none=True)
        logits=net(a)
        g=heads.gate(logits,tau,sigma,rng['noise'])
        prob=(logits/sigma).softmax(1)
        family=g.new_zeros(3)
        if method=='edge':
            target=ref.structural_loss(g,edges,'A1')
        elif method=='soft_edge':
            target=ref.structural_loss(prob,edges,'A1')
        elif method in ('all','cycle'):
            target,family=family_cost(g,edges,method)
        elif method=='box':
            target=models['codec'].loss(m,g)
        elif method=='sample':
            target=ref.sampled_task(g,models['codec'],m,u.data.mixed(rng['sample'],64))
        else:
            raise ValueError(method)
        penalty=heads.diversity_penalty(prob)
        loss=target+cfg['js_weight']*penalty if job['diverse'] else target
        u.check(torch.isfinite(loss),'nonfinite A loss')
        loss.backward()
        with torch.no_grad():
            grad=g.new_zeros(5)
            if 'codec' in models:
                for par in models['codec'].parameters():
                    grad+=par.grad.square().reshape(5,-1).sum(1)
            n=torch.nn.utils.clip_grad_norm_(params,cfg['clip'],error_if_nonfinite=True)
            opt.step()
            movement=heads.movement(net(a),logits)
            gap=logits.topk(2,dim=1).values
            sample_counts=g.sum(0)
            clean_counts=torch.bincount(logits.argmax(1),minlength=5)
            trace.append([i+1,tau,sigma,float(target),float(penalty),float(loss),float(n),
                          *movement,float(heads.entropy(prob).mean()),float(prob.max(1).values.mean()),
                          float((gap[:,0]-gap[:,1]).min()),*sample_counts.tolist(),*clean_counts.tolist(),
                          *grad.sqrt().tolist(),*family.tolist()])
        if i+1 in cfg['snapshots'] or i+1==stop:
            states[i+1]=u.snapshot(i+1,models,opts,rng)
    return states,torch.tensor(trace,dtype=u.DT)


COLUMNS=(['step','tau','sigma','main','diversity_penalty','loss','preclip_norm','rms_step',
          'between_node_step','entropy','mean_top1','min_gap']+
         [f'{key}_{i}' for key in ['sample','argmax','codec_grad'] for i in range(5)]+
         ['star','cycle','k23'])


@torch.no_grad()
def summarize(job,trace):
    u.check(trace.shape[1]==len(COLUMNS),'trace shape')
    u.check(torch.isfinite(trace).all(),'nonfinite trace')
    res={}
    for window,x in [('all',trace),('first_100',trace[:100]),('last_200',trace[-200:])]:
        sampled=x[:,12:17]
        hard=x[:,17:22]
        grad=x[:,22:27]
        u.check((sampled.sum(1)==21).all() and (hard.sum(1)==21).all(),'invalid counts')
        stat=dict(mean_sampled_labels=float((sampled>0).to(u.DT).sum(1).mean()),
                  mean_clean_labels=float((hard>0).to(u.DT).sum(1).mean()),
                  count_sampled_single=int((sampled.max(1).values==21).sum()),
                  count_clean_single=int((hard.max(1).values==21).sum()),
                  sample_frequency=(sampled.mean(0)/21).tolist(),
                  argmax_frequency=(hard.mean(0)/21).tolist(),
                  rms_step=float(x[:,7].mean()),structure_step=float(x[:,8].mean()),
                  entropy=float(x[:,9].mean()),mean_top1=float(x[:,10].mean()))
        if job['method'] in ('box','sample'):
            stat.update(codec_nonzero_grad_steps=(grad>0).sum(0).tolist(),
                        mean_codec_grad=grad.mean(0).tolist())
        if job['method'] in ('all','cycle'):
            stat['template_weight']=dict(zip(('star','cycle','K23'),x[:,27:].mean(0).tolist()))
        res[window]=stat
    return res


@torch.no_grad()
def score(job,cfg,a,states):
    # Called ONLY after the last step, including for intermediate states.
    models,_,_=init(job,cfg,a)
    scores=[]
    for step in cfg['snapshots']:
        for k,model in models.items():
            model.load_state_dict(states[step]['models'][k])
            model.eval()
        logits=models['head'](a)
        rec=u.base.evaluate('lookup' if 'table' in job['model'] else 'gnn',
                            a,models['head'],models.get('codec'))
        u.check(rec['valid'],'invalid head or relabeling failure')
        rec.update(step=step,frequencies=u.data.summary_roles(rec['roles']),
                   distinct_logits=len(logits.unique(dim=0)),
                   max_abs_logit=float(logits.abs().max()),
                   active_params=sum(p.numel() for p in models['head'].parameters()))
        t=tuple(rec['roles'])
        lower=u.exact.role_bound(3,t,3)
        u.check(rec['by_task']['H3']['budget_feasible']==lower['passes'],'width contradiction')
        rec['role']=lower
        if 'codec' in models:
            c=models['codec']
            msg=u.exact.message_bound(3,t,c.E.tolist())[0]
            impl=u.exact.affine_bound(3,t,c.E.tolist(),c.D.tolist(),c.b.tolist())
            u.check(impl['passes']==rec['temporary_affine_certificate']['passes'],'wrong exact decision')
            rec['temp_msg']=dict(percent=msg['percent'],passes=msg['passes'])
            rec['temp_impl']=impl
        scores.append(rec)
    return scores


def handoff(job,score):
    return dict(id=job['id'],seed=job['seed'],roles=score['roles'],
                canonical=list(canonical(score['roles'])))


def flatten(rec):
    last=rec['windows']['last_200']
    for score in rec['scores']:
        task=score['by_task']['H3']
        yield dict(arm=rec['arm'],seed=rec['seed'],step=score['step'],
                   lr=rec['lr'],logit_rows=score['distinct_logits'],used=score['used'],
                   roles='r'+''.join(map(str,score['roles'])),separated=task['separated'],
                   proper=not task['loops'],triangle=task['triangle'],width=task['width'],
                   gap=task['assignment_gap_L3K5'],feasible=task['budget_feasible'],
                   role_pct=score['role']['percent'],h1_width=score['by_task']['H1']['width'],
                   h_middle=score['by_task']['H']['budget_feasible'],
                   temp_impl_pct=score.get('temp_impl',{}).get('percent'),
                   temp_msg_pct=score.get('temp_msg',{}).get('percent'),
                   last200_sampled=last['mean_sampled_labels'] if score is rec['scores'][-1] else None,
                   last200_top1=last['mean_top1'] if score is rec['scores'][-1] else None)


def aggregate(rows):
    grouped={}
    for arm in dict.fromkeys(r['arm'] for r in rows):
        g=[r for r in rows if r['arm']==arm]
        good=[r for r in g if r['proper']]
        failed=sum(not r['feasible'] for r in good)
        grouped[arm]=dict(valid=len(g),proper=len(good),feasible=sum(r['feasible'] for r in g),
                          mean_sep=sum(r['separated'] for r in g)/(53*len(g)),
                          failed_given_proper=dict(n=failed,den=len(good),rate=failed/len(good) if good else None),
                          widths=[r['width'] for r in g],used=[r['used'] for r in g],
                          separated=[r['separated'] for r in g])
    by_seed={(r['arm'],r['seed']):r for r in rows}
    pairs=[]
    for one,two in [('A1_raw_gnn','A1_gnn'),('A1_raw_table','A1_table'),('A1_gnn','A1_soft_gnn'),
                    ('A2_gnn','A2_cycle_gnn'),('A2_table','A2_cycle_table'),
                    ('A3_gnn','A3_table'),('A3_gnn','A3_noise'),('A3_gnn','A3_diverse'),
                    ('A3_gnn','A3_both'),('A3_gnn','A3_sample')]:
        for metric in ('proper','feasible'):
            counts=Counter()
            for seed in sorted({r['seed'] for r in rows}):
                a,b=by_seed.get((one,seed)),by_seed.get((two,seed))
                if a is None or b is None:
                    counts['missing']+=1
                else:
                    counts[('neither','first_only','second_only','both')[int(a[metric])+2*int(b[metric])]]+=1
            pairs.append(dict(first=one,second=two,outcome=metric,counts={k:counts[k] for k in
                              ('neither','first_only','second_only','both','missing')}))
    return dict(arms=grouped,pairs=pairs)


def main(out,broot,probe_path):
    cfg=heads.config()
    for stage in ('b1','b2','b2_extra'):
        u.verify(broot/stage)
        u.verify_sources(u.read(broot/stage/'lock.json'))
    probe=u.read(probe_path)
    u.check(heads.probe(cfg)==probe,'learning rate probe changed')
    jobs=design(cfg,probe)
    deps={s:u.digest(broot/s/'manifest.json') for s in ('b1','b2','b2_extra')}
    u.begin(out,cfg,['heads.py','stage_a.py','docs/04_A实验设计.md','protocols/A.json'],jobs,deps)
    u.save(out/'probe.json',probe)
    u.save(out/'trace_columns.json',COLUMNS)
    (out/'handoff').mkdir()
    a=u.base.tree()
    flat,errors=[],[]
    for i,job in enumerate(jobs):
        started=time.monotonic()
        try:
            states,trace=fit(job,cfg,a)
            u.store_states(out/(job['id']+'.pt'),states)
            u.data.save_arrays(out/(job['id']+'.npz'),trace=trace)
            scores=score(job,cfg,a,states)
            record=dict(**job,scores=scores,windows=summarize(job,trace),
                        seconds=time.monotonic()-started)
            u.save(out/(job['id']+'.json'),record)
            u.save(out/'handoff'/(job['id']+'.json'),handoff(job,scores[-1]))
            flat.extend(flatten(record))
            print(f"{i+1}/{len(jobs)} {job['id']} {flat[-1]['separated']}/53 w={flat[-1]['width']}",flush=True)
        except Exception as e:
            errors.append(dict(id=job['id'],error=repr(e)))
            traceback.print_exc()
    final=[r for r in flat if r['step']==cfg['steps']]
    u.save(out/'failures.json',errors)
    u.save(out/'summary.json',aggregate(final))
    u.csv_out(out/'snapshots.csv',flat)
    u.csv_out(out/'final.csv',final)
    u.finish(out)
    u.check(not errors,'invalid A units')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--b-root',type=Path,required=True)
    p.add_argument('--probe',type=Path,required=True)
    args=p.parse_args()
    main(args.out,args.b_root,args.probe)
