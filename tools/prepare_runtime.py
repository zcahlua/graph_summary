"""Put one of two immutable protocol sets next to the same C2 code."""
from pathlib import Path
import json
import shutil
import subprocess
import sys

base=Path(__file__).resolve().parents[1]
mode=sys.argv[1]
assert mode in ('C2','Server10') and __debug__
dest=Path(sys.argv[2])
shutil.copytree(base/'C2',dest,ignore=shutil.ignore_patterns('protocols','__pycache__','.DS_Store','*.pyc'))
shutil.copytree(base/('C2/protocols' if mode=='C2' else 'panel10'),dest/'protocols',
                ignore=shutil.ignore_patterns('.DS_Store'))
def read(path):
    return json.loads(path.read_text(encoding='utf8'))

seeds=[82021,82022,82023] if mode=='C2' else list(range(93101,93111))
for file in sorted((dest/'protocols').glob('*.json')):
    assert read(file)['seeds']==seeds
(dest/'checks').mkdir()
subprocess.run([sys.executable,'-B','heads.py','--out','checks/A_probe.json'],cwd=dest,check=True)
old=read(base/'references/A_probe.json')
new=read(dest/'checks/A_probe.json')
diff=dict(profile=mode,paired_seeds=seeds,identical_to_archived_probe=old==new,
          reference_lr=old['gnn_lr'],host_lr=new['gnn_lr'],
          method='Same prespecified logit perturbation rule on this CPU. No task scores used.')
(dest/'checks/probe_compare.json').write_text(json.dumps(diff,indent=2)+'\n',encoding='utf8')
print(json.dumps(diff))
