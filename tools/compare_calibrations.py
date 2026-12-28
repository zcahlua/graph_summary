"""Compare C1 and C2 replications with their original CSVs. Never use historical outcomes for training."""
import csv
from io import StringIO
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json
import sys

BASE=Path(__file__).resolve().parents[1]
CASES={
    'C1':('calibration_c1/',[
        ('a_heads.csv',['id'],['proper','width','pass_3d','role_string']),
        ('b_errors.csv',['id'],['structural_width','message_pass','original_pass','linear_pass']),
        ('readouts.csv',['id','panel','reader'],['passes','message_sha256'])]),
    'C2':('results/',[
        ('a/final.csv',['arm','seed'],['roles','proper','width','feasible']),
        ('b1/final.csv',['id'],['role_pass','msg_pass','impl_pass']),
        ('b2/final.csv',['id','recipe','reader'],['test_pass','global_pass','test_hash']),
        ('link/all_heads.csv',['origin'],['unit','b1_pass','affine_pass','relu_pass'])])}

def keyed(blob,keys):
    rows=list(csv.DictReader(StringIO(blob.decode('utf8'))))
    indexed={tuple(r[k] for k in keys):r for r in rows}
    assert len(rows)==len(indexed)>0
    return indexed

def compare(source,out):
    out.mkdir(parents=True,exist_ok=False)
    summary={}
    with (out/'differences.csv').open('x',encoding='utf8',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['study','table','key','field','archived','rerun'])
        for study,(prefix,tables) in CASES.items():
            summary[study]={}
            path=BASE/'references'/(study+'_original.zip')
            with ZipFile(path) as z:
                assert z.testzip() is None
                for name,keys,columns in tables:
                    ref,=[p for p in z.namelist() if p.endswith('/'+prefix+name)]
                    old=z.read(ref)
                    new=(source/study/('results' if study=='C2' else '')/name).read_bytes()
                    a,b=keyed(old,keys),keyed(new,keys)
                    assert set(a)==set(b)
                    changed=0
                    for k,row in a.items():
                        for col in columns:
                            if row[col]!=b[k][col]:
                                changed+=1
                                writer.writerow([study,name,'/'.join(k),col,row[col],b[k][col]])
                    summary[study][name]=dict(rows=len(a),columns=columns,differences=changed,
                        identical_csv=old==new,archive_hash=hashlib.sha256(old).hexdigest(),
                        rerun_hash=hashlib.sha256(new).hexdigest())
    (out/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':compare(*map(Path,sys.argv[1:]))
