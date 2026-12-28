"""Frozen E8b pilot. Run into a new directory, never overwrite a previous run."""
import argparse
from pathlib import Path
import sys
import time
import traceback
import platform

import numpy as np
import torch
import a3_box as base
import e8b_a
import e8b_b
import e8b_report
from e8b_data import dump, load, sha, save_arrays, panel
from e8b_exact import check
from verify_e8b import run as preflight

HERE=Path(__file__).resolve().parent
SOURCES=('a3_box.py','e8b_a.py','e8b_b.py','e8b_data.py','e8b_exact.py','e8b_report.py',
         'e8b_run.py','verify_structure.py','verify_mse.py','verify_e8b.py')
LOCKED='49b923cb279f1cf718ea6f9179b94fdfb631c07b1ffb23bed1f8926425938384'


def settings():
    path=HERE/'calibration.json'
    check(sha(path)==LOCKED,'configuration differs from calibration c1')
    cfg=load(path)
    check(tuple(cfg['a']['arms'])==e8b_a.ARMS,'role conditions')
    torch.set_num_threads(cfg['cpu_threads'])
    torch.use_deterministic_algorithms(True)
    return cfg


def design(cfg):
    arows,brows=[],[]
    for seed in cfg['seeds']:
        for arm in cfg['a']['arms']:
            name=f'{arm}_{seed}'
            arows.append(dict(id=name,arm=arm,seed=seed))
            brows.append(dict(id=f'Y3_w3_{name}',seed=seed,source=arm,a_id=name,
                              s=3,width=3,projection=False))
        for typ in ('fixed','projections'):
            for s,w,source in cfg['b'][typ]:
                code='projection' if typ=='projections' else 'fit'
                brows.append(dict(id=f'Y{s}_w{w}_{source}_{code}_{seed}',seed=seed,
                                  source=source,a_id=None,s=s,width=w,projection=typ=='projections'))
    check(len(arows)==15 and len(brows)==48,'design counts')
    check(len({r['id'] for r in arows+brows})==63,'run ID collision')
    return arows,brows


def freeze(r):
    h={k:r[k] for k in ('id','seed','status')}
    if r['status']=='valid':
        h['roles']=r['roles']
    return h


def failure(row,exc):
    row['status']='invalid'
    row['error']=repr(exc)
    traceback.print_exc()


def main(out):
    cfg=settings()
    a=base.tree()
    out.mkdir(parents=True,exist_ok=False)
    for folder in ('A','B','handoff','weights','messages'):
        (out/folder).mkdir()
    plan_a,plan_b=design(cfg)
    dump(out/'lock.json',dict(config=cfg,config_hash=LOCKED,plan_a=plan_a,plan_b=plan_b,
                               python=sys.version.split()[0],torch=str(torch.__version__),
                               numpy=np.__version__,machine=platform.machine(),
                               sources={p:sha(HERE/p) for p in SOURCES}))
    cert=preflight()
    known=load(HERE/'checks/e8b_preflight.json')
    # Exact discrete fixtures are portable. Floating ST checks enforce the
    # mathematical inequalities in audit_st(), not machine-specific statistics.
    for key in ('frontier','all_tables'):
        check(cert[key]==known[key],'preflight differs from locked fixtures')
    dump(out/'preflight.json',cert)
    print('Preflight OK',flush=True)
    arows,brows=[],[]
    for job in plan_a:
        start=time.monotonic()
        row=dict(job)
        try:
            result,weights=e8b_a.run(job['arm'],a,job['seed'],cfg['a'])
            save_arrays(out/'weights'/(job['id']+'.npz'),**weights)
            row.update(**result,status='valid')
        except Exception as exc:
            failure(row,exc)
        row['seconds']=time.monotonic()-start
        dump(out/'A'/(row['id']+'.json'),row)
        dump(out/'handoff'/(row['id']+'.json'),freeze(row))
        arows.append(row)
        print('A',job['id'],row['status'],round(row['seconds'],2),flush=True)

    # No optimizer, weights, scores or gradients are passed from A to B.
    panels={k:panel(cfg['panels'],k) for k in ('validation','test')}
    save_arrays(out/'inputs.npz',**{k:u for k,(u,_) in panels.items()})
    dump(out/'panels.json',{k:labels for k,(_,labels) in panels.items()})
    for job in plan_b:
        start=time.monotonic()
        row=dict(job)
        if job['a_id']:
            path=out/'handoff'/(job['a_id']+'.json')
            t=load(path).get('roles')
            row['handoff_hash']=sha(path)
        else:
            t=e8b_b.controls()[job['source']]
        if t is None:
            row.update(status='blocked',error='A result unavailable')
        else:
            try:
                result,weights,messages=e8b_b.run(job['s'],job['width'],t,job['seed'],cfg['b'],
                                                  panels,projection=job['projection'])
                score=base.structural_score(a,list(t))
                structural_width=score['by_task']['H'+str(job['s'])]['width']
                check(score['view_consistent'],'bad hard assignment')
                check((structural_width<=job['width'])==result['certificate']['role']['passes'],
                      'width criterion and exact enumeration disagree')
                save_arrays(out/'weights'/(job['id']+'.npz'),**weights)
                save_arrays(out/'messages'/(job['id']+'.npz'),**messages)
                row.update(**result,status='valid',structural_width=structural_width)
            except Exception as exc:
                failure(row,exc)
        row['seconds']=time.monotonic()-start
        dump(out/'B'/(row['id']+'.json'),row)
        brows.append(row)
        print('B',job['id'],row['status'],round(row['seconds'],2),flush=True)
    for name,text in e8b_report.export(cfg,arows,brows).items():
        with (out/name).open('x',encoding='utf-8',newline='') as f:
            f.write(text)
    dump(out/'manifest.json',{p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob('*'))
                               if p.is_file()})
    if any(r['status']!='valid' for r in arows+brows):
        raise SystemExit('Incomplete calibration. See preserved records.')
    print('Calibration completed. Verify the saved run separately.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path,help='must not exist')
    main(parser.parse_args().out)
