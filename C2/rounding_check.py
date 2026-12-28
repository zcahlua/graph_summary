"""Post-hoc sensitivity to float32 coefficient storage only. No float32 inference."""
import argparse
from pathlib import Path
import torch

import support as u


def unit(label,t,s,E,D,b,ref):
    pct=u.exact.affine_bound(s,t,E.tolist(),D.tolist(),b.tolist())
    u.check(pct['exact']==ref['exact'],'unrounded baseline')
    after=u.exact.affine_bound(s,t,*[v.float().double().tolist() for v in (E,D,b)])
    return dict(id=label,before_pct=pct['percent'],after_pct=after['percent'],
                before_pass=pct['passes'],after_pass=after['passes'])


def check_all(folder):
    u.b_settings()
    rows=[]
    for part in ('b1','b2','link'):
        src=folder/part
        u.verify(src)
        for job in u.read(src/'lock.json')['jobs']:
            name=job['id']
            record=u.read(src/(name+'.json'))
            if part=='b2':
                E=u.data.read_arrays(src/(name+'.npz'))['E']
                for key,group in record['recipes_data'].items():
                    ref=next(v['global'] for v in group['scores']
                             if v['step']==2000 and v['reader']=='affine')
                    if ref['passes']:
                        model=u.states_from(src/(name+'_'+key+'.pt'))[2000]['models']['affine']
                        rows.append(unit('B2_'+name+'_'+key,record['roles'],3,E,model['w'],model['b'],ref))
                continue
            if part=='link':
                ref=record['original']['global_score']
            else:
                ref=record['trace'][-1]['certificate']['implementation']
            if not ref['passes']:
                continue
            states=u.states_from(src/(name+'.pt'))
            c=(states['b1'] if part=='link' else states)[4000]['models']['codec']
            rows.append(unit(part+'_'+name,record['roles'],job.get('s',3),c['E'],c['D'],c['b'],ref))
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    rows=check_all(args.folder)
    u.csv_out(args.out,rows)
    for row in rows:
        if not row['after_pass']:
            print(row)
