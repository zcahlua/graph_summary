"""Pilot interface. With no argument this only checks the saved NumPy inputs.
Provide --out and a case (or --all) explicitly for a fresh CUDA training run.
"""
from pathlib import Path
import argparse, csv, json, os, sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
CONFIG=json.loads((HERE/'pilot.json').read_text())
FAMILIES=CONFIG['families']['e3']+CONFIG['families']['e4']
DATA=HERE.parent/'data'

def load(family):
    with np.load(HERE/(family+'.npz'),allow_pickle=False) as tr:
        a=dict(tr)
    with np.load(DATA/(family+'.npz'),allow_pickle=False)as d:
        for k in ('test_p','test_y','w','flags','reference','train_ids','valid_ids'):
            a[k]=d[k]
    a['test_ids']=np.broadcast_to(np.arange(len(a['w'])),a['test_y'].shape).copy()
    a['seen']=a['flags']==0
    return a

def cases():
    with (DATA/'records.csv').open(newline='')as f:
        for row in csv.DictReader(f):
            run={k:row[k] for k in ['graph','mode','family']}
            run.update({k:int(row[k])for k in ['d','hidden','seed','width']})
            yield run,row['dataset_hash']

def check(regenerate):
    from gs.data import make_data
    from gs.targets import Oracle
    spec=list(cases())
    assert len(spec)==336
    for family in FAMILIES:
        a=load(family)
        assert len([v for v,_ in spec if v['family']==family])==48
        for name,n in [('train',4096),('valid',512),('test',128)]:
            for tag in ['p','ids','y']:
                assert len(a[name+'_'+tag])==n
            assert np.isfinite(a[name+'_p']).all()
        oracle=Oracle('P3',16,a['w'])
        y=oracle.log_f(a['test_p'],a['test_ids'])-a['reference'][a['test_ids']]
        assert np.max(abs(y-a['test_y']))<1e-11
        print(family,'inputs and pilot oracle checked')
        if regenerate:
            b=make_data('P3',16,family,CONFIG['data'])
            print('  max absolute generator difference by array')
            for k,v in b.items():
                print(' ',k,float(np.max(abs(a[k].astype(float)-v.astype(float)))))
    print('Input checks passed. No model was fit.')

def main():
    if not __debug__:raise ValueError('Keep assertions enabled.')
    p=argparse.ArgumentParser()
    p.add_argument('--regenerate',action='store_true',help='also compare the current NumPy generator to the archive')
    p.add_argument('--out',type=Path,help='new output directory for training')
    group=p.add_mutually_exclusive_group()
    group.add_argument('--all',action='store_true')
    group.add_argument('--case',nargs=4,metavar=('FAMILY','MODE','WIDTH','SEED'))
    o=p.parse_args()
    if not o.out:
        if o.all or o.case:p.error('Training requires a new --out directory.')
        check(o.regenerate)
        return
    if not (o.all or o.case) or o.regenerate:
        p.error('Choose --all or --case FAMILY MODE WIDTH SEED for a new run.')
    jobs=[(r,h) for r,h in cases() if o.all or [r['family'],r['mode'],str(r['width']),str(r['seed'])]==o.case]
    if not jobs:p.error('Unknown case, see data/records.csv.')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import torch
    from gs.train import BatchData,fit
    if not torch.cuda.is_available():p.error('The original fitter requires PyTorch with CUDA.')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    o.out.mkdir(parents=True,exist_ok=False)
    for family in FAMILIES:
        subset=[(r,h) for r,h in jobs if r['family']==family]
        if not subset:continue
        a=load(family)
        d=BatchData(a,'P3',16)
        for r,source_hash in subset:
            folder=o.out / family / f"{r['mode']}_{r['width']}_{r['seed']}"
            folder.mkdir(parents=True,exist_ok=False)
            fit(folder,r,CONFIG['training'],d,a,source_hash)
if __name__=='__main__':
    main()
