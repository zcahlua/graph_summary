"""Read a small platform allowlist without collecting usernames, secrets or machine IDs."""
import importlib.metadata as meta
import json
import platform
import sys

def versions():
    data=dict(python=platform.python_version(),system=platform.system(),architecture=platform.machine())
    for package in ('numpy','torch'):
        try:data[package]=meta.version(package)
        except meta.PackageNotFoundError:data[package]=None
    return data

if __name__=='__main__':
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert sys.version_info>=(3,10) and __debug__
    import io
    b=io.BytesIO()
    torch.save({'x':torch.eye(2,dtype=torch.float64)},b)
    b.seek(0)
    assert torch.equal(torch.load(b,map_location='cpu',weights_only=True)['x'],torch.eye(2,dtype=torch.float64))
    assert np.packbits([1,0,0,1],bitorder='big')[0]==144
    print(json.dumps(dict(**versions(),torch_build=str(torch.__version__),threads=torch.get_num_threads(),
                          torch_cpu_smoke=True)))
