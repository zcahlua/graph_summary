"""Recompute every B1 risk from saved weights and check real optimizer forks."""
import csv
import json
from pathlib import Path
import argparse
import support as u
import b1


def replay(folder):
    u.verify(folder)
    lock=u.read(folder/'lock.json')
    u.verify_sources(lock)
    cfg=u.b_settings()
    u.check(cfg==lock['cfg'] and lock['jobs']==b1.design(cfg),'B1 registry mismatch')
    u.check(not u.read(folder/'failures.json'),'B1 incomplete')
    steps=cfg['b1']['record']
    fork_count=0
    restored=0
    for job in lock['jobs']:
        stem=folder/job['id']
        r=u.read(stem.with_suffix('.json'))
        u.check(all(r[k]==v for k,v in job.items()),'B1 metadata')
        states=u.states_from(stem.with_suffix('.pt'))
        u.check(list(states)==steps,'B1 checkpoints')
        u.check(r['roles']==u.header(job['s'],job['head'])['roles'],'B1 roles')
        codec=b1.fresh(job)
        u.check(u.identical(codec.state_dict(),states[0]['models']['codec']),'B1 initialization')
        for i,row in zip(steps,r['trace']):
            state=states[i]
            u.check(i==row['step']==state['step'],'B1 clock mismatch')
            codec.load_state_dict(state['models']['codec'])
            count=i-400 if job['policy']=='restart' and i>400 else i
            for p in state['optimizers']['adam']['state'].values():
                u.check(int(p['step'])==count,'wrong optimizer clock')
            current=b1.assess(job,codec,full=i==steps[-1])
            # The algebraic verifier returns tuples of ranks; JSON stores arrays.
            canonical=json.loads(json.dumps(current,allow_nan=False))
            u.check(dict(step=i,adam_steps=count,**canonical)==row,'B1 scores')
        if job['policy']=='restart':
            name=job['id'].replace('restart','flat')
            orig=u.states_from(folder/(name+'.pt'))
            for step in (0,100,200,400):
                for k in ('models','optimizers'):
                    u.check(u.identical(orig[step][k],states[step][k]),'invalid B1 reset comparison')
            fork_count+=1
        if job['seed']==cfg['seeds'][0] and (job['head'],job['width']) in [('plus',3),('swap',4)] and job['s']==3:
            _,replayed=b1.fit(job,cfg['b1'],states[400],800,score=False)
            u.check(u.identical(replayed[800],states[800]),'resume mismatch')
            restored+=1
    with (folder/'final.csv').open() as f:
        rows=list(csv.DictReader(f))
    u.check(len(rows)==16*len(cfg['seeds']),'missing B1 results')
    return dict(verified=True,runs=len(rows),score_points=len(rows)*len(steps),
                paired_restart_forks=fork_count,resumes=restored)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    print(json.dumps(replay(p.parse_args().folder),indent=2))
