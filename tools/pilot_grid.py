"""Optional original 336 fits on one explicitly assigned CUDA device, resumable by saved checkpoints."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

base=Path(__file__).resolve().parents[1]/'legacy/replay'
sys.path.insert(0,str(base/'training'))
import pilot
from gs.metrics import evaluate
from gs.io_utils import verify_result,write_csv,write_json,exclusive

def check_cuda():
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','').strip()
    if not visible or ',' in visible or visible=='-1':
        raise RuntimeError('Set CUDA_VISIBLE_DEVICES to exactly one assigned CUDA device before requesting fresh E3/E4.')
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError('Fresh E3/E4 require one visible, CUDA-capable device.')
    return dict(torch=str(torch.__version__),cuda=torch.version.cuda,device=torch.cuda.get_device_name(0))

def cases():
    rows=list(pilot.cases())
    assert len(rows)==336
    for family in pilot.FAMILIES:
        jobs=[(r,h,Path(family)/f"{r['mode']}_{r['width']}_{r['seed']}") for r,h in rows if r['family']==family]
        assert len({j[2] for j in jobs})==len(jobs)==48
        yield family,jobs

def train(out):
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    device=check_cuda()
    import torch
    from gs.train import BatchData,fit
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    out.mkdir(parents=True,exist_ok=True)
    meta=out/'device.json'
    if meta.exists():
        if json.loads(meta.read_text())!=device:raise RuntimeError('Training device or runtime changed.')
    else:write_json(meta,device)
    for family,jobs in cases():
        raw=pilot.load(family)
        data=BatchData(raw,'P3',16)
        for run,digest,p in jobs:
            folder=out/p
            folder.mkdir(parents=True,exist_ok=True)
            fit(folder,run,pilot.CONFIG['training'],data,raw,digest)
        del data

def audit(out,report):
    cfg=pilot.CONFIG['training']
    rows=[]
    expected=set()
    for family,jobs in cases():
        raw=pilot.load(family)
        for run,digest,p in jobs:
            folder=out/p
            expected.add(folder/'metrics.json')
            rec=verify_result(folder,run,digest,cfg)
            with np.load(folder/'test.npz',allow_pickle=False) as data:
                delta=data['log_difference']
                assert delta.shape==raw['test_y'].shape==(128,561) and np.isfinite(delta).all()
                err,metrics=evaluate(delta,raw,cfg['threshold'])
                assert np.array_equal(err,data['relative_error']) and metrics==rec['metrics']
            with (folder/'history.csv').open(newline='') as h:
                history=list(csv.DictReader(h))
            assert [int(r['step']) for r in history]==list(range(cfg['eval_every'],cfg['steps']+1,cfg['eval_every']))
            best=min(history,key=lambda r:float(r['valid_mean_worst_abs_log']))
            assert int(best['step'])==rec['best_step'] and float(best['valid_mean_worst_abs_log'])==rec['valid_mean_worst_abs_log']
            rows.append(dict(**run,**metrics['all'],pass_1pct=metrics['all']['maximum']<=.01,
                             best_step=rec['best_step'],weights=rec['hashes']['state.pt'],
                             errors=rec['hashes']['test.npz']))
    assert set(out.rglob('metrics.json'))==expected and len(rows)==336
    report.mkdir(parents=True,exist_ok=False)
    write_csv(report/'runs.csv',rows)
    info=dict(runs=len(rows),pass_1pct=sum(r['pass_1pct'] for r in rows),
              best_maximum_pct=100*min(r['maximum'] for r in rows),
              scope='Fresh pilot. Recomputed stored-error metrics, selection and file digests.')
    write_json(report/'summary.json',info)
    print(json.dumps(info))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path)
    parser.add_argument('--report',type=Path)
    parser.add_argument('--audit',action='store_true')
    parser.add_argument('--device-check',action='store_true')
    a=parser.parse_args()
    assert __debug__
    if a.device_check:print(json.dumps(check_cuda()))
    elif a.audit and a.out and a.report:audit(a.out,a.report)
    elif not a.audit and a.out and not a.report:
        # Coordinate with the original single-host pilot launcher as well.
        with exclusive(Path('/tmp')/f'graphsummary5090-{os.getuid()}.lock'):
            train(a.out)
    else:parser.error('Specify a training output or an audit output.')
