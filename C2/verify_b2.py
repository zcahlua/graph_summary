"""Replay C2-B2. Independently certify every ReLU upper bound and primal input."""
import argparse
import csv
import json
from fractions import Fraction as F
from pathlib import Path

import torch
from torch.nn import functional as fn

import b2
import support as u
from upper import certify_relu


def verify_rational_linear(s,t,E,D,b,cert):
    """Threshold verification without sorted slopes."""
    W,den=u.exact.masses(s,t)
    ratio=F(cert['exact'])
    goal=51*ratio*den
    e=list(map(u.exact.rational2,E.tolist()))
    d=list(map(u.exact.rational2,D.tolist()))
    offs=u.exact.rational2(b.tolist())
    worst=None
    for j in range(5):
        for sign in (-1,1):
            vals=[]
            for k in range(5):
                c=sign*offs[k][j]
                for h,col in enumerate(zip(*e[k])):
                    c+=abs(sign*u.exact.dot(d[k][j],col)-(sign+ratio)*int(h==j))
                vals.append(c)
            mx=max(u.exact.dot(list(map(int,w)),vals) for w in W)
            worst=mx if worst is None else max(worst,mx)
    u.check(worst==goal and (ratio<=F(1,100))==cert['passes'],'affine threshold check')


def verify_relu_lower(net,E,t,cert):
    """Re-evaluate the stored worst input using the original layers as fractions."""
    inp={k:list(map(F,v)) for k,v in zip(cert['roles'],cert['input_by_role'])}
    m,den=u.exact.rational_operator(3)
    j=cert['coordinate']
    y=pred=F(51)
    for i,c in enumerate(m[cert['row']]):
        if not c:
            continue
        k=t[i]
        x=inp[k]
        u.check(max(map(abs,x))<=1,'out-of-box witness')
        z=[u.exact.dot(r,x) for r in u.exact.rational2(E[k].tolist())]
        h=[max(0,u.exact.dot(r,z)+F(b)) for r,b in
           zip(u.exact.rational2(net.w[k].tolist()),net.b[k].tolist())]
        y+=F(int(c),den)*x[j]
        pred+=F(int(c),den)*(F(net.c[k,j].item())+
                   u.exact.dot(list(map(F,net.v[k,j].tolist())),h))
    u.check(abs(pred-y)/y==F(cert['exact']) and F(cert['target'])==y/50
            and F(cert['prediction'])==pred/50,'ReLU witness')


def validate_job(out,b1,job,cfg,panels):
    key=job['id']
    r=u.read(out/(key+'.json'))
    u.check(all(r[k]==v for k,v in job.items()),'job metadata')
    E,t=b2.source(job,b1)
    msg=u.data.read_arrays(out/(key+'.npz'))
    u.check(torch.equal(msg.pop('E'),E),'wrong encoder')
    for split,(x,_) in panels.items():
        u.check(torch.equal(msg[split],u.core.encode(E,t,x)), 'message mismatch')
    frozen=b2.freeze_info(job,E,t,panels,msg)
    u.check(all(r[k]==v for k,v in json.loads(json.dumps(frozen)).items()), 'frozen certificate')
    counts=dict(affine=0,relu=0,vertices=0,reader_panels=0,resumes=0)
    u.check(len(set(x['stream_hash'] for x in r['recipes_data'].values()))==1,'changed train messages')
    u.check(list(r['recipes_data'])==job['recipes'],'missing recipe')
    fresh=b2.make_models(job,cfg)
    for recipe,info in r['recipes_data'].items():
        path=out/(key+'_'+recipe+'.pt')
        states=u.states_from(path)
        u.check(list(states)==cfg['record'],'checkpoint list')
        u.check(len(info['scores'])==len(job['readers'])*len(cfg['record']),'score set')
        u.check(all(u.identical(net.state_dict(),states[0]['models'][name]) for name,net in fresh.items()),
                'initialization drift')
        saved=states[1600]
        later,_,_=b2.train(job,cfg,E,t,recipe,saved=saved)
        u.check(u.identical(later[2000],states[2000]),'B2 resume from 1600')
        counts['resumes']+=1
        nets=b2.make_models(job,cfg)
        done=set()
        for rec in info['scores']:
            step=rec['step']
            label=rec['reader']
            u.check((step,label) not in done and step in cfg['record'] and label in nets,'duplicate or invalid row')
            done.add((step,label))
            net=nets[label]
            net.load_state_dict(states[step]['models'][label])
            net.eval()
            now=b2.measured(net,u.core.task(3),t,panels,msg)
            u.check(now==rec['panels'],'panel scores')
            counts['reader_panels']+=len(now)
            if step==2000 or (step==200 and label=='affine'):
                cert=rec['global']
                u.check(float(100*F(cert['exact']))==cert['percent'],'wrong percentage')
                if net.hidden:
                    counts['vertices']+=certify_relu(*u.exact.rational_operator(3),t.tolist(),E,net,cert)
                    verify_relu_lower(net,E,t.tolist(),cert)
                    counts['relu']+=1
                else:
                    verify_rational_linear(3,t.tolist(),E,net.w.detach(),net.b.detach(),cert)
                    counts['affine']+=1
    return counts


def audit(out,b1):
    u.verify(out);u.verify(b1)
    meta=u.read(out/'lock.json')
    u.verify_sources(meta)
    u.check(meta['inputs']['b1']==u.digest(b1/'manifest.json'),'wrong upstream')
    cfg=u.b_settings()
    u.check(meta['cfg']==cfg and b2.design(cfg)==meta['jobs'],'design changed')
    u.check(not u.read(out/'failures.json'),'B2 incomplete')
    panels=b2.panels(cfg['b2'])
    inputs=u.data.read_arrays(out/'inputs.npz')
    u.check(u.read(out/'groups.json')=={k:kind for k,(_,kind) in panels.items()},'groups')
    for key,(raw,_) in panels.items():
        u.check(torch.equal(raw,inputs[key]),'panel inputs')
    total={}
    rows=[]
    for i,job in enumerate(meta['jobs']):
        values=validate_job(out,b1,job,cfg['b2'],panels)
        for k,v in values.items():
            total[k]=total.get(k,0)+v
        rows.extend(b2.flatten(u.read(out/(job['id']+'.json'))))
        print(i+1,job['id'],values['vertices'],flush=True)
    for file,table in [('trajectory',rows),('final',[r for r in rows if r['step']==2000])]:
        with (out/(file+'.csv')).open() as f:
            got=list(csv.DictReader(f))
        u.check(got==[{k:str(v) if v is not None else '' for k,v in r.items()} for r in table],
                'incorrect CSV')
    nseeds=len(cfg['seeds'])
    u.check(total['affine']==38*nseeds and total['relu']==20*nseeds and total['reader_panels']==468*nseeds
            and total['resumes']==19*nseeds,'missing readers')
    return dict(passed=True,**total)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--b1',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True)
    args=ap.parse_args()
    result=audit(args.out,args.b1)
    u.save(args.report,result)
    print(result)
