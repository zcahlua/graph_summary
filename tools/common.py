"""Standard-library input and stage receipts. Paths in manifests are always relative."""
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

BASE=Path(__file__).resolve().parents[1]
IGNORED={'.DS_Store','.lock','__pycache__'}

def utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')

def digest_stream(f):
    h=hashlib.sha256()
    for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def sha(p):
    with p.open('rb') as f:return digest_stream(f)

def read(p):
    return json.loads(p.read_text(encoding='utf8'))

def put_text(p,text):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_name('.'+p.name+'.'+uuid4().hex)
    with tmp.open('x',encoding='utf8',newline='\n') as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,p)

def put(p,obj):
    put_text(p,json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

def check(ok,reason):
    if not ok:raise RuntimeError(reason)

def safe(rel):
    p=Path(rel)
    return bool(rel and not p.is_absolute() and '..' not in p.parts and '\\' not in rel and
                p.as_posix()==rel and all(ord(ch)>=32 for ch in rel) and not rel.startswith(('/','.')))

def files(path):
    if not path.exists():
        raise FileNotFoundError(path)
    for f in ([path] if path.is_file() else sorted(path.rglob('*'))):
        check(not f.is_symlink(),'Symbolic links are not valid inputs or results: '+f.name)
        if any(a in IGNORED for a in f.relative_to(path).parts) or f.suffix in ('.pyc','.pyo'):
            continue
        if f.is_dir(): continue
        check(f.is_file() and f.resolve().is_relative_to(path.resolve()),'Unexpected file type or path')
        yield f

def parse_manifest(text):
    m={}
    for line in text.splitlines():
        h,sep,rel=line.partition('  ')
        check(sep and len(h)==64 and all(c in '0123456789abcdef' for c in h) and safe(rel) and rel not in m,
              'Malformed SHA-256 manifest or duplicate path')
        m[rel]=h
    check(bool(m),'Missing file entries')
    return m

def verify_inputs():
    target=BASE/'SHA256SUMS'
    expected=parse_manifest(target.read_text(encoding='utf8'))
    actual={f.relative_to(BASE).as_posix():f for f in files(BASE) if f!=target}
    check(expected.keys()==actual.keys(),'Input file inventory changed: '+str(sorted(expected.keys()^actual.keys())[:5]))
    for name,h in expected.items():
        check(sha(actual[name])==h,'Package checksum failed: '+name)
    return dict(files=len(expected),manifest_sha256=sha(target))

def job_files(run,job,logs):
    m={}
    for p in [run/'artifacts'/rel for rel in job.outputs]+[run/name for name in logs]:
        check(not p.is_symlink() and p.resolve().is_relative_to(run.resolve()),'Unsafe output location')
        paths=list(files(p))
        check(len(paths)>0,'Stage produced no files: '+job.name)
        for f in paths:
            name=f.relative_to(run).as_posix()
            check(safe(name),'Unsafe stage result path')
            m[name]=sha(f)
    return m

def validate(run,job,rec):
    check(rec.get('status')=='passed','Missing successful stage '+job.name)
    check(rec['outputs']==list(job.outputs) and rec['argv']==list(job.argv) and rec['cwd']==job.cwd,'Changed stage plan')
    check(len(rec['logs'])==2 and all(safe(k) and k.startswith('logs/'+job.name+'.') for k in rec['logs']),'Invalid log paths')
    check(rec['files']==job_files(run,job,rec['logs']),'Changed stage outputs: '+job.name)
