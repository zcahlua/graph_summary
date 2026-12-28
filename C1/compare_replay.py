"""Check a clean deterministic rerun against a reference. Does not start fits."""
import argparse
from pathlib import Path
import json
import numpy as np

from e8b_data import load
from e8b_exact import check
from verify_run import verify_manifest


def compare(reference,rerun):
    check(reference.resolve()!=rerun.resolve(), 'choose two distinct directories')
    stats=dict(runs=0,arrays=0,files=0,ignored=['wall_seconds','archive_metadata'])
    for d in (reference,rerun):
        verify_manifest(d)
    ref=load(reference/'manifest.json')
    alt=load(rerun/'manifest.json')
    check(ref.keys()==alt.keys(), 'different file sets')
    for name in sorted(ref):
        p,q=reference/name,rerun/name
        if p.suffix=='.npz':
            with np.load(p,allow_pickle=False) as x,np.load(q,allow_pickle=False) as y:
                check(set(x.files)==set(y.files),name)
                for k in x.files:
                    a,b=x[k],y[k]
                    check(a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes(),(name,k))
                    stats['arrays']+=1
        elif name.startswith(('A/','B/')):
            a,b=load(p),load(q)
            a.pop('seconds')
            b.pop('seconds')
            check(a==b,name)
            stats['runs']+=1
        else:
            check(ref[name]==alt[name],name)
        stats['files']+=1
    return dict(identical=True,**stats)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference',type=Path)
    p.add_argument('rerun',type=Path)
    opts=p.parse_args()
    print(json.dumps(compare(opts.reference,opts.rerun),indent=2))
