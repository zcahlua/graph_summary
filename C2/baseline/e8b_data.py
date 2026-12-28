"""Deterministic panels, stream separation and immutable message checks."""
import hashlib
import json
from itertools import combinations, product

import numpy as np
import torch

from a3_box import DT, K
from e8b_exact import check


def dump(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write(chr(10))


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signature(z):
    data = z.detach().contiguous().numpy() if isinstance(z, torch.Tensor) else z
    return hashlib.sha256(data.tobytes(order="C")).hexdigest()


def save_arrays(path, **arrays):
    arrays = {k: (v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v))
              for k, v in arrays.items()}
    check(all(not v.dtype.hasobject for v in arrays.values()), "object arrays disallowed")
    with path.open("xb") as f:
        np.savez_compressed(f, **arrays)


def read_arrays(path):
    with np.load(path, allow_pickle=False) as obj:
        return {k: torch.from_numpy(obj[k]) for k in obj.files}


def generator(seed):
    return torch.Generator(device="cpu").manual_seed(seed)


def mixed(rng, size):
    """Normalized U, half iid uniform and half independent endpoint arrays."""
    check(size > 0 and size % 2 == 0, "positive even batch size required")
    shape = (size//2, 21, 5)
    uniform = 2*torch.rand(shape, generator=rng, dtype=DT)-1
    endpoints = 2*torch.randint(2, shape, generator=rng, dtype=DT)-1
    return torch.cat((uniform, endpoints))


def panel(config, split):
    check(split in ('test','validation'), 'unknown split')
    n = config[split+'_per_law']
    u = mixed(generator(config[split+'_seed']), 2*n)
    parts = ['uniform']*n + ['endpoints']*n
    if split == 'test':
        fixed = torch.tensor(list(product([-1.,1.], repeat=5)),dtype=DT)
        blocks = [u, fixed[:,None,:].expand(-1,21,-1), torch.zeros(1,21,5,dtype=DT)]
        parts += ['constant_across_nodes']*32 + ['center']
        for degree in (1,2):
            choices = list(combinations(range(21), degree))
            b = -torch.ones(5*len(choices),21,5,dtype=DT)
            for i,(j,ids) in enumerate(product(range(5), choices)):
                b[i,list(ids),j] = 1.
            blocks.append(b)
            parts += ['one_flip' if degree==1 else 'two_flips']*len(b)
        u = torch.cat(blocks)
    check(len(parts)==len(u), "panel metadata")
    return u, parts


def summary_roles(t):
    return [t.count(i) for i in range(K)]


def model_arrays(model, prefix):
    return {prefix+key:v.detach() for key,v in model.state_dict().items()}


def restore(model, arrays, prefix):
    values = {k[len(prefix):]:v for k,v in arrays.items() if k.startswith(prefix)}
    model.load_state_dict(values, strict=True)
    return model.eval()


def message_groups(z, y):
    """Exact observed messages only. No tolerance grouping or quantization."""
    check(torch.isfinite(z).all() and torch.isfinite(y).all() and y.min()>0, 'invalid rows')
    data = z.detach().contiguous().numpy().copy()
    data[data == 0.] = 0.  # signed zeros carry the same numerical information
    flat = data.reshape(len(data),-1)
    opaque = flat.view(np.dtype((np.void, flat.strides[0]))).ravel()
    _, idx, counts = np.unique(opaque,return_inverse=True,return_counts=True)
    truth = y.numpy()
    size = (len(counts),)+truth.shape[1:]
    lo,hi = np.full(size,np.inf),np.full(size,-np.inf)
    np.minimum.at(lo,idx,truth)
    np.maximum.at(hi,idx,truth)
    ratio = (hi-lo)/(hi+lo)
    g,v,j = np.unravel_index(ratio.argmax(),size)
    return dict(messages=len(counts),repeated_groups=int((counts>1).sum()),
                largest_group=int(counts.max()),degenerate=bool(counts.max()==1),
                best_common_percent=float(100*ratio[g,v,j]),row=int(v),coordinate=int(j),
                lower=float(lo[g,v,j]),upper=float(hi[g,v,j]))


def panel_scores(pred, y, kinds):
    check(pred.shape==y.shape and torch.isfinite(pred).all() and y.min()>0, "bad output")
    err=(pred-y).abs()/y
    flat=int(err.argmax())
    i,rem=divmod(flat,105)
    v,j=divmod(rem,5)
    maximum=float(err[i,v,j])
    each=err.amax((1,2)).tolist()
    by_kind={}
    for label,score in zip(kinds,each):
        by_kind[label]=max(by_kind.get(label,0.),100*score)
    return dict(max_percent=100*maximum,passes=maximum<=.01,mse=float((pred-y).square().mean()),
                worst_input=i,row=v,coordinate=j,group=kinds[i],true=float(y[i,v,j]),
                predicted=float(pred[i,v,j]),by_group_percent=by_kind,
                near_threshold=abs(maximum-.01)<1e-12)
