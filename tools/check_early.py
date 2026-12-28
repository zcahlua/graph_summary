"""Independently validate the newly computed E1 and E2 tables, never archived values as answers."""
import csv
import hashlib
import json
from pathlib import Path
import sys

base=Path(__file__).resolve().parents[1]/'legacy/replay'
sys.path.insert(0,str(base))
import verify_exact as ref
source,out=map(Path,sys.argv[1:])
out.mkdir(parents=True,exist_ok=False)
ref.OUT=out
report={}
def fresh(stage,name):
    p=source/stage/(name+'.csv')
    with p.open(newline='',encoding='utf8') as f:
        rows=list(csv.DictReader(f))
    report[name]=dict(stage=stage,rows=len(rows),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                      identical_archive=p.read_bytes()==(base/'data'/p.name).read_bytes())
    return rows
ref.rows=fresh
ref.e2()
ref.e1()
assert set(report)=={'minimax','min_bits','matched','ratios','summary'}
(out/'compare.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
print(json.dumps(report))
