"""Read-only C2 integration audit. Does not touch C1 or rerun the calibration."""
import argparse
import csv
import json
from pathlib import Path
from collections import Counter
from fractions import Fraction as F
import torch

import support as u
import b1
import b2
import heads
import stage_a
import transfer
import frozen_encoder
import saturation_audit
import precision
import rounding_check
import verify_b2


def table(path):
    with path.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def compare(obj,stored):
    u.check(json.loads(json.dumps(obj,allow_nan=False))==stored,'diagnostic mismatch')


def verify_precision(root):
    out=root/'precision'
    compare(precision.posthoc(root),u.read(out/'crossed_storage.json'))
    cfg=u.b_settings()['b1']
    jobs=u.read(out/'lock.json')['jobs']
    u.check(len(jobs)==4*len(u.b_settings()['seeds']),'incorrect sensitivity controls')
    for job in jobs:
        name=job['id']
        r=u.read(out/(name+'.json'))
        states=u.states_from(out/(name+'.pt'))
        u.check(list(states)==cfg['record'][1:],'missing precision checkpoint')
        codec=b1.fresh(job)
        for saved in r['trace']:
            codec.load_state_dict(states[saved['step']]['models']['codec'])
            result=b1.assess(job,codec)
            compare(dict(step=saved['step'],**result),saved)
        t=u.roles(job['s'],job['head'])
        compare(precision.storage(t,codec.E,codec.D,codec.b),r['coefficients'])
        for key,coeff in r['coefficients'].items():
            if key in ('fixed_rounded_E','analytic_reader_rounded'):
                continue
            E=codec.E if key in ('reader_only','original') else codec.E.float().double()
            D=codec.D if key in ('encoder_only','original') else codec.D.float().double()
            b=codec.b if key in ('encoder_only','original') else codec.b.float().double()
            verify_b2.verify_rational_linear(job['s'],t,E,D,b,coeff)
    return len(jobs)


def verify_release(root,deep=False):
    cfg=u.b_settings()
    acfg=heads.config()
    hashes={}
    for tag in ('b1','b2','b2_extra','a','link','precision'):
        d=root/tag
        u.verify(d)
        lock=u.read(d/'lock.json')
        u.verify_sources(lock)
        hashes[tag]=u.digest(d/'manifest.json')
        if (d/'failures.json').exists():
            u.check(not u.read(d/'failures.json'),'invalid units: '+tag)
    for tag,expect in [
        ('b2',{'b1':hashes['b1']}),('b2_extra',{'primary':hashes['b2']}),
        ('a',{k:hashes[k] for k in ('b1','b2','b2_extra')}),
        ('link',{'A':hashes['a']}),('precision',{k:hashes[k] for k in ('b1','link')})]:
        u.check(u.read(root/tag/'lock.json')['inputs']==expect,'upstream mismatch: '+tag)
    u.check(u.read(root/'b1/lock.json')['jobs']==b1.design(cfg),'B1 design')
    u.check(u.read(root/'b2/lock.json')['jobs']==b2.design(cfg),'B2 design')
    u.check(u.read(root/'a/lock.json')['jobs']==stage_a.design(acfg,u.read(root/'a/probe.json')),'A design')
    jobs,links=transfer.design(root/'a/handoff')
    u.check(u.read(root/'link/lock.json')['jobs']==jobs,'incomplete handoff')
    u.check(u.read(root/'link/links.json')==links,'source labels')
    b1_final=table(root/'b1/final.csv')
    b2_final=table(root/'b2/final.csv')
    extra=table(root/'b2_extra/summary.csv')
    a=table(root/'a/final.csv')
    rows=table(root/'link/all_heads.csv')
    p=table(root/'precision/summary.csv')
    got=list(map(len,[b1_final,b2_final,extra,a,rows,p]))
    u.check(got==[k*len(cfg['seeds']) for k in (16,39,6,18,18,4)],'row counts')
    u.check(len(set(r['unit'] for r in rows))==len(jobs),'unit counts')
    for r in b1_final:
        row=u.read(root/'b1'/(r['id']+'.json'))['trace'][-1]
        u.check(row['step']==4000 and str(row['impl_pass'])==r['impl_pass'],'B1 status')
        c=row['certificate']
        u.check(F(c['role']['exact'])<=F(c['message']['exact'])<=F(c['implementation']['exact']),'B1 risk order')
    for r in b2_final:
        row=u.read(root/'b2'/(r['id']+'.json'))
        result=next(row2 for row2 in row['recipes_data'][r['recipe']]['scores']
                    if row2['step']==2000 and row2['reader']==r['reader'])
        u.check(r['global_pass']==str(result['global']['passes']),'B2 status')
        u.check(F(row['role']['exact'])<=F(row['message']['exact'])<=F(result['global']['exact']),'B2 risk order')
        u.check(result['panels']['test']['message_hash']==r['test_hash']==row['held']['test']['digest'],
                'different message sources')
    for r in rows:
        head=u.read(root/'a'/(r['origin']+'.json'))['scores'][-1]
        unit=u.read(root/'link'/(r['unit']+'.json'))
        u.check(unit['roles']==transfer.normalize(head['roles']),'roles not preserved')
        u.check(unit['role']['exact']==head['role']['exact'],'relabeling changed optimum')
    for r in extra:
        doc=u.read(root/'b2_extra'/(r['id']+'_'+r['arm']+'.json'))
        u.check(str(doc['cert']['passes'])==r['passes'],'diagnostic')
    for r in p:
        doc=u.read(root/'precision'/(r['id']+'.json'))
        u.check(str(doc['coefficients']['original']['passes'])==r['pass_1pct'],'diagnostic')
        u.check(str(doc['coefficients']['both']['passes'])==r['rounded_pass'],'storage precision')
    if deep:
        verify_precision(root)
        compare(frozen_encoder.run(root/'a',root/'b1'),u.read(root/'replay_receipts/encoder_counterfactual.json'))
        compare(saturation_audit.run(root/'a'),u.read(root/'replay_receipts/saturation_audit.json'))
    return dict(complete=True,verified_artifact_hashes=hashes,posthoc_recomputed=deep,
                b1=len(b1_final),b2=len(b2_final),extra=len(extra),a=len(a),handoffs=len(rows),
                unique_seed_heads=len(jobs),precision=len(p),
                unique_heads=len(set(r['unit'].split('_')[-1] for r in rows)),
                a_widths=dict(Counter(r['width'] for r in a)),
                b1_first_failure=dict(Counter(r['failure'] for r in b1_final)),
                b2_false_positive=sum(r['global_pass']!=r['test_pass'] for r in b2_final))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--deep',action='store_true',help='recompute counterfactuals and precision')
    args=p.parse_args()
    print(json.dumps(verify_release(args.root,args.deep),indent=2))
