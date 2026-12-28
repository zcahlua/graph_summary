"""A->B frozen transfer checks. This file is part of C2, not the C1 enumeration."""
import argparse
import csv
from pathlib import Path
import json
import torch

import b2
import support as u
import transfer
from verify_b2 import verify_rational_linear,verify_relu_lower
from upper import certify_relu


def match(x, y, what):
    u.check(x==json.loads(json.dumps(y,allow_nan=False)),what)


def run(out,a):
    cfg=u.b_settings()
    u.verify(a)
    u.verify(out)
    lock=u.read(out/'lock.json')
    u.verify_sources(lock)
    u.check(lock['inputs']['A']==u.digest(a/'manifest.json'),'changed A')
    u.check(not u.read(out/'failures.json'),'invalid units')
    jobs,links=transfer.design(a/'handoff')
    match(lock['jobs'],jobs,'wrong jobs')
    match(u.read(out/'links.json'),links,'wrong A to B keys')
    panels=b2.panels(cfg['b2'])
    totals={}
    vertices=0
    for i,j in enumerate(jobs):
        tag=j['id']
        row=u.read(out/(tag+'.json'))
        t=torch.tensor(j['roles'])
        msg=u.data.read_arrays(out/(tag+'.npz'))
        states=u.states_from(out/(tag+'.pt'))
        c=states['b1'][4000]['models']['codec']
        E,D,b=[c[k] for k in ('E','D','b')]
        # Check the independent original B initialization and replay the last segment.
        start=u.base.Codecs(40_000_000+j['seed'],3)
        u.check(u.identical(start.state_dict(),states['b1'][0]['models']['codec']),'A warm start')
        tail=transfer.retrain(j,cfg['b1'],saved=states['b1'][3000])
        u.check(u.identical(tail[4000],states['b1'][4000]),'retrain discrepancy')
        read,_,_=b2.train(j,cfg['b2'],E,t,'margin',saved=states['b2'][1600])
        u.check(u.identical(read[2000],states['b2'][2000]),'reader discrepancy')
        for key,(x,_) in panels.items():
            u.check(torch.equal(msg[key],u.core.encode(E,t,x)),'frozen message mismatch')
        info=b2.freeze_info(j,E,t,panels,msg)
        for k,v in info.items():
            if k!='roles':
                match(row[k],v,k)
        match(row['original'],transfer.original(t,u.core.task(3),E,D,b,panels,msg),'original reader')
        verify_rational_linear(3,j['roles'],E,D,b,row['original']['global_score'])
        nets=b2.make_models(j,cfg['b2'])
        for r in row['scores']:
            reader=nets[r['reader']]
            reader.load_state_dict(states['b2'][r['step']]['models'][r['reader']])
            match(r['panels'],b2.measured(reader.eval(),u.core.task(3),t,panels,msg),'reader scores')
            if 'global' in r:
                cert=r['global']
                if reader.hidden:
                    vertices+=certify_relu(*u.exact.rational_operator(3),j['roles'],E,reader,cert)
                    verify_relu_lower(reader,E,j['roles'],cert)
                else:
                    verify_rational_linear(3,j['roles'],E,reader.w.detach(),reader.b.detach(),cert)
        totals[tag]=transfer.summary(row)
        if (i+1)%5==0:
            print(i+1,len(jobs),flush=True)
    with (out/'all_heads.csv').open() as f:
        rows=list(csv.DictReader(f))
    for r,link in zip(rows,links):
        source=u.read(a/(link['origin']+'.json'))['scores'][-1]
        u.check(source['role']['percent']==totals[link['unit']]['role_pct'],'relabeling changed attainable risk')
        ref={**link,**totals[link['unit']]}
        match(r,{k:str(v) for k,v in ref.items()},'linked table')
    u.check(len(rows)==len(links)==18*len(cfg['seeds']),'missing heads')
    return dict(verified=True,heads=len(links),seed_partition_pairs=len(jobs),relu_vertices=vertices)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--a',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True)
    args=p.parse_args()
    r=run(args.out,args.a)
    u.save(args.report,r)
    print(r)
