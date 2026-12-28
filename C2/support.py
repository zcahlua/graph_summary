"""Shared, local-only utilities. This experiment never imports from the live C1 tree."""
import copy
import csv
import hashlib
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'baseline'))
import a3_box as base
import e8b_b as core
import e8b_exact as exact
import e8b_data as data
from e8b_exact import check

DT = torch.float64
def check_protocols():
    locks = read(ROOT / 'protocol_locks.json')
    current = {p.name: digest(p) for p in sorted((ROOT/'protocols').glob('*.json'))}
    check(current in locks, 'unknown or mixed protocol files')
    return current


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def csv_out(path, rows):
    fields = list(dict.fromkeys(key for r in rows for key in r))
    with Path(path).open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def manifest(folder):
    folder = Path(folder)
    return {p.relative_to(folder).as_posix(): digest(p) for p in sorted(folder.rglob('*'))
            if p.is_file() and p.name not in ('.DS_Store','manifest.json')}


def finish(folder):
    save(folder / 'manifest.json', manifest(folder))


def verify(folder):
    check(manifest(folder) == read(folder / 'manifest.json'), f'file set changed: {folder}')


def b_settings():
    path = ROOT/'protocols/B.json'
    check_protocols()
    cfg = read(path)
    torch.set_num_threads(cfg['cpu_threads'])
    torch.use_deterministic_algorithms(True)
    baseline = read(ROOT/'C1_before.json')
    for p in (ROOT/'baseline').glob('*.py'):
        check(baseline['E8b_A_Paper/'+p.name] == digest(p), 'baseline drift: '+p.name)
    return cfg


def begin(out, cfg, sources, jobs, deps=None):
    out.mkdir(parents=True, exist_ok=False)
    sources = sources + ['support.py', 'protocol_locks.json'] + [p.relative_to(ROOT).as_posix()
               for p in sorted((ROOT/'baseline').glob('*.py'))]
    save(out/'lock.json', dict(cfg=cfg, jobs=jobs, inputs=deps or {},
                               sources={s:digest(ROOT/s) for s in sources},
                               machine=platform.machine(), torch=str(torch.__version__),
                               python=sys.version.split()[0], numpy=np.__version__, cpu=True))


def verify_sources(lock):
    for name,expected in lock['sources'].items():
        check(digest(ROOT/name)==expected, 'source changed: '+name)


def rate(lr, policy, before, total):
    check(0 <= before < total, 'step index')
    if policy in ('flat', 'restart'):
        return lr
    check(policy == 'cosine', 'schedule')
    return lr * (1 + math.cos(math.pi * before / total)) / 2


def snapshot(step, modules, opts, rngs, extra=None):
    # Save the full boundary *after* the given number of updates. Schedule is
    # a deterministic function of step and locked config, not a rolling state.
    return copy.deepcopy(dict(step=step,
        models={k:m.state_dict() for k,m in modules.items()},
        optimizers={k:o.state_dict() for k,o in opts.items()},
        streams={k:g.get_state() for k,g in rngs.items()},
        cpu_rng=torch.get_rng_state(),extra=extra or {}))


def restore(state, modules, opts, rngs):
    state=copy.deepcopy(state)
    for key,model in modules.items():
        model.load_state_dict(state['models'][key], strict=True)
    for key,opt in opts.items():
        opt.load_state_dict(state['optimizers'][key])
    for key,rng in rngs.items():
        rng.set_state(state['streams'][key])
    torch.set_rng_state(state['cpu_rng'])
    return state['step']


def store_states(path, states):
    with path.open('xb') as f:
        torch.save(states, f)


def states_from(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def identical(x, y):
    if isinstance(x, torch.Tensor):
        return isinstance(y,torch.Tensor) and x.shape==y.shape and x.dtype==y.dtype and torch.equal(x,y)
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(identical(v,y[k]) for k,v in x.items())
    if isinstance(x,(tuple,list)):
        return len(x)==len(y) and all(identical(a,b) for a,b in zip(x,y))
    return x==y


def model_hash(module):
    h=hashlib.sha256()
    for key,v in module.state_dict().items():
        h.update(key.encode())
        h.update(v.detach().numpy().tobytes())
    return h.hexdigest()


def roles(s, name):
    controls=core.controls()
    if name in controls:
        return controls[name]
    graph=base.tree()
    degree=graph.sum(1).long().tolist()
    if name=='degree':
        return tuple(k-1 for k in degree)
    check(name in ('two','four'), 'unsupported head')
    if s==1:
        check(name=='two', 'Y1 witness')
        return tuple(map(int,'010104321010440444401'))
    parents=[row.nonzero().item() for row in graph[10:]]
    plane=list(map(int,'2121010202'))+[{2:0,3:2,4:1}[degree[j]] for j in parents]
    if name=='four':
        plane[0]=3
    return tuple(plane)


def header(s,name):
    t=roles(s,name)
    info=base.structural_score(base.tree(), list(t))
    check(info['view_consistent'], 'invalid structural head')
    return dict(roles=list(t), distinct=info['used'],
                structural_width=info['by_task']['H'+str(s)]['width'])


def b1_name(s,d,name,schedule):
    return f'Y{s}_{name}{d}_{schedule}'
