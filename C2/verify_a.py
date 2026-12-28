"""Audit all A snapshots, replay last 300 updates and test the frozen handoffs."""
from pathlib import Path
import argparse
import csv
import json

import torch
import support as u
import stage_a as a
import heads
from verify_structure import image, width


def match(stored,current,label):
    u.check(stored==json.loads(json.dumps(current,allow_nan=False)),label)


def verify(out,broot):
    u.verify(out)
    lock=u.read(out/'lock.json')
    u.verify_sources(lock)
    for name,digest in lock['inputs'].items():
        u.check(digest==u.digest(broot/name/'manifest.json'),'upstream hash changed')
    cfg=heads.config()
    probe=u.read(out/'probe.json')
    u.check(probe==heads.probe(cfg),'probe check')
    jobs=a.design(cfg,probe)
    u.check(lock['cfg']==cfg and lock['jobs']==jobs,'A design changed')
    u.check(not u.read(out/'failures.json'),'incomplete A')
    graph=u.base.tree()
    edges=graph@graph@graph
    pairs={(i,j) for i in range(21) for j in range(i+1,21) if edges[i,j]}
    rows=[]
    for i,job in enumerate(jobs):
        name=job['id']
        row=u.read(out/(name+'.json'))
        states=u.states_from(out/(name+'.pt'))
        u.check(list(states)==cfg['snapshots'],'missing snapshots')
        trace=u.data.read_arrays(out/(name+'.npz'))['trace']
        u.check(trace.shape==(cfg['steps'],len(a.COLUMNS)),'trace lengths')
        u.check(torch.equal(torch.arange(1,1201,dtype=u.DT),trace[:,0]),'trace indexes')
        match(row['windows'],a.summarize(job,trace),'trace aggregation')
        models,opts,rng=a.init(job,cfg,graph)
        u.check(u.identical(u.snapshot(0,models,opts,rng),states[0]),'initialization')
        tail,changes=a.fit(job,cfg,graph,saved=states[900])
        u.check(u.identical(states[1200],tail[1200]),'optimizer/RNG replay '+name)
        u.check(torch.equal(trace[900:],changes),'later trace mismatch')
        actual=a.score(job,cfg,graph,states)
        match(row['scores'],actual,'frozen scores')
        for rec in actual:
            t=rec['roles']
            h=rec['by_task']['H3']
            u.check(width(image(pairs,t))==h['width'] and rec['view_consistent']
                    and rec['permutation_ok'] and h['separated']==sum(t[x]!=t[y] for x,y in pairs),
                    'invalid discrete score')
        match(u.read(out/'handoff'/(name+'.json')),a.handoff(job,actual[-1]),'handoff')
        rows.extend(a.flatten(row))
        if (i+1)%9==0:
            print(i+1,name,flush=True)
    final=[r for r in rows if r['step']==cfg['steps']]
    for key,table in [('snapshots',rows),('final',final)]:
        with (out/(key+'.csv')).open() as f:
            match(list(csv.DictReader(f)),[{k:'' if v is None else str(v) for k,v in r.items()} for r in table],
                  'A summary '+key)
    match(u.read(out/'summary.json'),a.aggregate(final),'paired summaries')
    return dict(passed=True,assignments=len(final),scores=len(rows),step_traces=len(jobs)*1200,
                resumed_steps=len(jobs)*300,probe_reproduced=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--b-root',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True)
    args=p.parse_args()
    result=verify(args.out,args.b_root)
    u.save(args.report,result)
    print(result)
