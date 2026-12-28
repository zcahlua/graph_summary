"""Replay a completed E8b pilot on CPU without refitting or changing its files."""
import argparse
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
import json
from types import SimpleNamespace

import torch
import torch.nn.functional as fn

import a3_box as base
import e8b_a as A
import e8b_b as B
from e8b_data import load, panel, read_arrays, restore, sha
from e8b_exact import check, affine_bound
from e8b_run import HERE, LOCKED, SOURCES, design, freeze, settings
from e8b_report import export
import verify_structure as ref


def verify_manifest(path):
    hashes=load(path/'manifest.json')
    actual={x.relative_to(path).as_posix() for x in path.rglob('*')
            if x.is_file() and x != path/'manifest.json' and x.name!='.DS_Store'}
    check(set(hashes)==actual,'missing or additional archived file')
    for name,expected in hashes.items():
        check(sha(path/name)==expected,'digest mismatch: '+name)
    return len(hashes)


def match(value,wanted,where):
    check(json.loads(json.dumps(value,allow_nan=False))==wanted,'replay disagrees: '+where)


def validate_head(row,t,a):
    c=base.views(a).tolist()
    check(len(t)==21 and len(set(zip(c,t)))==17,'illegal view split')
    for s in (1,3):
        M=B.task(s)
        edges={(i,j) for i,j in (M>0).nonzero().tolist() if i<j}
        image=ref.image(edges,t)
        if 'by_task' in row:
            check(ref.width(image)==row['by_task'][f'H{s}']['width'],'role graph conflict')
        elif row['s']==s:
            check(ref.width(image)==row['structural_width'],'saved width conflict')


def replay_a(out,row,a):
    weights=read_arrays(out/'weights'/(row['id']+'.npz'))
    model=base.Lookup(a) if row['arm']=='A3_lookup' else base.StructuralGNN()
    model=restore(model,weights,'head.')
    codec=None
    if row['arm'].startswith('A3'):
        codec=restore(base.Codecs(0),weights,'temp.')
    else:
        check(not any(k.startswith('temp.') for k in weights),'unexpected private codec')
    current=A.score(row['arm'],a,model,codec)
    for k,v in current.items():
        match(v,row[k],row['id']+'/'+k)
    validate_head(row,row['roles'],a)
    check(row['valid'] and row['permutation_ok'] and row['view_consistent'],'invalid assignment')
    path=out/'handoff'/(row['id']+'.json')
    match(freeze(row),load(path),row['id']+'/handoff')
    if codec is not None:
        val=affine_bound(3,row['roles'],codec.E.tolist(),codec.D.tolist(),codec.b.tolist())
        check(val['passes']==row['temporary_affine_certificate']['passes'],'A exact cross-check')


def replay_b(out,row,a,panels,cfg):
    stem=row['id']
    if row['a_id']:
        hand=out/'handoff'/(row['a_id']+'.json')
        check(sha(hand)==row['handoff_hash'],'wrong handoff')
        roles=load(hand)['roles']
    else:
        roles=list(B.controls()[row['source']])
    check(roles==row['roles'],'head changed between A and B')
    validate_head(row,roles,a)
    weights=read_arrays(out/'weights'/(stem+'.npz'))
    if row['projection']:
        for k,v in zip(('E','D','b'),B.project(row['width'])):
            check(torch.equal(v,weights[k]),'projection control changed')
    msg=read_arrays(out/'messages'/(stem+'.npz'))
    check(set(msg)==set(panels),'panel mismatch')
    evaluated=B.replay(row,weights,msg,panels,cfg['b'])
    for k,v in evaluated.items():
        match(v,row[k],stem+'/'+k)
    c=row['certificate']
    check((row['structural_width']<=row['width'])==c['role']['passes'],'width and bound disagree')
    for reader,prefix in [('original',''),('affine','affine.')]:
        D=weights[prefix+'w'] if prefix else weights['D']
        b=weights[prefix+'b']
        codec=SimpleNamespace(E=weights['E'],D=D,b=b)
        independent=base.exact_certificate(a,roles,codec,row['s'])
        item=c['implementations'][reader]
        check(independent['passes']==item['passes'],'threshold check disagrees')
        u=torch.tensor(item['input_by_role'],dtype=base.DT)[roles]
        t=torch.tensor(roles,dtype=torch.long)
        z=B.encode(codec.E,t,u[None])
        pred=B.receive(D,b,t,B.task(row['s']),z)[0,item['row'],item['coordinate']]
        check(abs(pred.item()-float(F(item['prediction'])))<1e-11,'bad affine extremizer')
    if row['projection']:
        expected=row['source']!='swap'
        check(c['implementations']['original']['passes']==expected,'analytic calibration failed')
        check(row['panels']['test']['readers']['original']['passes']==expected,'finite calibration failed')


def verify(out):
    cfg=settings()
    file_count=verify_manifest(out)
    lock=load(out/'lock.json')
    check(lock['config_hash']==LOCKED and lock['config']==cfg,'wrong run configuration')
    check(lock['sources']=={f:sha(HERE/f) for f in SOURCES},'code does not match this run')
    a_plan,b_plan=design(cfg)
    check(a_plan==lock['plan_a'] and b_plan==lock['plan_b'],'design mismatch')
    static=load(HERE/'checks/e8b_preflight.json')
    saved=load(out/'preflight.json')
    for k in ('frontier','all_tables'):
        check(saved[k]==static[k],'preflight missing')
    panels={k:panel(cfg['panels'],k) for k in ('validation','test')}
    inputs=read_arrays(out/'inputs.npz')
    labels=load(out/'panels.json')
    for k,(u,parts) in panels.items():
        check(torch.equal(inputs[k],u) and labels[k]==parts,'input panel changed')
    a=base.tree()
    ar,br=[],[]
    for stage,plan,rows in (('A',a_plan,ar),('B',b_plan,br)):
        for item in plan:
            row=load(out/stage/(item['id']+'.json'))
            check(all(row[k]==v for k,v in item.items()),'unexpected metadata')
            check(row['status']=='valid','failed unit: '+item['id'])
            if stage=='A':
                replay_a(out,row,a)
                check(row['trace'][-1]['step']==cfg['a']['steps'],'incomplete A')
            else:
                replay_b(out,row,a,panels,cfg)
                check(all(t[-1]['step']==cfg['b']['read_steps'] for t in row['read_trace'].values()),
                      'incomplete readout')
                check((not row['fit_trace']) if row['projection'] else
                      row['fit_trace'][-1]['step']==cfg['b']['fit_steps'],'incomplete B1')
            rows.append(row)
    for name,expected in export(cfg,ar,br).items():
        check(expected==(out/name).read_text(encoding='utf-8'),'inconsistent aggregate '+name)
    return dict(passed=True,scope='calibration replay only; no formal test or generalization',
                files=file_count,A=len(ar),B1=sum(not r['projection'] for r in br),B2=len(br),
                affine_threshold_checks=2*len(br),message_panels_replayed=2*len(br),
                reader_panel_scores_replayed=8*len(br),
                first_failure_all_including_references=dict(Counter(r['certificate']['first_failure'] for r in br)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    print(json.dumps(verify(args.directory),indent=2))
