"""Replay all held messages and certify the separate B2 diagnostic models."""
from pathlib import Path
import json
import argparse
import support as u
import b2
from b2_diagnostic import assess


def check(path,original):
    cfg=u.b_settings()['b2']
    u.verify(path)
    u.verify(original)
    lock=u.read(path/'lock.json')
    u.verify_sources(lock)
    u.check(lock['inputs']['primary']==u.digest(original/'manifest.json'),'changed base')
    panels=b2.panels(cfg)
    n=passed=0
    for job in lock['jobs']:
        key=job['id']
        row=u.read(original/(key+'.json'))
        E,t=b2.source(job,None)
        msg=u.data.read_arrays(original/(key+'.npz'))
        u.check(u.identical(msg.pop('E'),E),'E differs')
        for var in lock['cfg']['variants']:
            name=key+'_'+var
            result=u.read(path/(name+'.json'))
            net=b2.make_models(job,cfg)['relu']
            u.data.restore(net,u.data.read_arrays(path/(name+'.npz')),'net.')
            u.check(row['recipes_data']['margin']['stream_hash']==result['train_hash'],'unpaired')
            measured=assess(job,net.eval(),t,E,panels,msg)
            for k,v in measured.items():
                u.check(v==result[k],name+' '+k)
            n+=1
            passed+=int(measured['cert']['passes'])
    u.check(n==6*len(lock['cfg']['seeds']),'missing diagnostics')
    return dict(verified=n,passed_threshold=passed)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    p.add_argument('b2',type=Path)
    a=p.parse_args()
    print(json.dumps(check(a.path,a.b2),indent=2))
