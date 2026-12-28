#!/usr/bin/env python3
"""Run the declared experiments once. Each completed job has a verifiable receipt."""
import argparse
import dataclasses
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from uuid import uuid4
from tools.common import BASE,check,job_files,put,put_text,read,sha,utc,validate,verify_inputs
from tools.environment import versions
from tools.plan import jobs

def env(gpu=False):
    e=os.environ.copy()
    for name in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS',
                 'MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
        e[name]='1'
    e.update(PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',PYTHONUTF8='1',PYTHONHASHSEED='0')
    e.pop('PYTHONOPTIMIZE',None)
    e.pop('PYTHONPATH',None)
    if not gpu:
        e['CUDA_VISIBLE_DEVICES']=''
    return e

def scrub(s,run):
    for p,token in [(str(run),'<RUN>'),(str(BASE),'<PACKAGE>'),(sys.prefix,'<PYTHON>'),(str(Path.home()),'<HOME>')]:
        if p and len(p)>1:s=s.replace(p,token)
    return re.sub(r'(?i)\b(password|api[_-]?key|access[_-]?token|authorization)=\S+',r'\1=<redacted>',s)

def save(run,state):
    state['updated']=utc()
    put(run/'run_state.json',state)

def environment(run,pilot,strict_gpu):
    def probe(args,gpu=False):
        p=subprocess.run([sys.executable,'-B',*args],cwd=BASE,env=env(gpu),text=True,
                         stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        if p.returncode:
            raise RuntimeError(scrub(p.stderr[-1600:] or 'Environment check failed',run))
        return json.loads(p.stdout)
    value=probe(['tools/environment.py'])
    if pilot:
        try:value['cuda_probe']=probe(['tools/pilot_grid.py','--device-check'],True)
        except Exception as ex:
            if strict_gpu:raise
            value['cuda_probe_error']=str(ex)
            print('CUDA check failed. Independent CPU stages will run. E3/E4 training remains required.',flush=True)
    return value

def event(run,name,kind,**data):
    row=dict(utc=utc(),stage=name,status=kind,**data)
    with (run/'events.jsonl').open('a',encoding='utf8') as f:
        f.write(json.dumps(row,ensure_ascii=False)+'\n')

class Interrupted(KeyboardInterrupt):pass

def stop(signum,frame):
    raise Interrupted('Signal '+str(signum))

def run_job(run,stage,state,lock):
    artifacts=run/'artifacts'
    history=state['jobs']
    def resolve(s):
        return str(artifacts/s[1:]) if s.startswith('@') else s
    old=history.get(stage.name,{})
    number=old.get('attempt',0)+1
    stem='logs/'+stage.name+'.'+str(number)
    logs=[stem+('.json' if stage.json_log else '.log'),stem+'.stderr.log']
    for name in stage.outputs:
        dest=artifacts/name
        check(dest.resolve().is_relative_to(artifacts.resolve()) and not dest.is_symlink(),'Invalid output path')
        dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            check(old.get('status') in ('running','failed','interrupted'),'Unexpected preexisting output: '+name)
            if stage.name!='E3_E4_train':
                previous=run/'prior_attempts'/(stage.name+'.'+str(number-1))/name
                previous.parent.mkdir(parents=True,exist_ok=True)
                check(not previous.exists(),'Previous attempt already archived')
                dest.rename(previous)
    rec=dict(status='running',attempt=number,started=utc(),cwd=stage.cwd,argv=list(stage.argv),
             outputs=list(stage.outputs),logs=logs,after=list(stage.after),gpu=stage.gpu)
    history[stage.name]=rec
    save(run,state)
    event(run,stage.name,'running',attempt=number)
    start=time.monotonic()
    proc=None
    try:
        command=[sys.executable,'-B','-u',*map(resolve,stage.argv)]
        cwd=Path(resolve(stage.cwd)) if stage.cwd.startswith('@') else BASE/stage.cwd
        with (run/logs[0]).open('x',encoding='utf8') as out,(run/logs[1]).open('x',encoding='utf8') as err:
            proc=subprocess.Popen(command,cwd=cwd,env=env(stage.gpu),stdout=subprocess.PIPE,stderr=err,
                                  text=True,encoding='utf8',errors='replace',pass_fds=(lock.fileno(),))
            try:
                last=time.monotonic()
                for line in proc.stdout:
                    line=scrub(line,run)
                    out.write(line)
                    out.flush()
                    if time.monotonic()-last>45:
                        if not stage.json_log:print('    '+line.strip()[:160],flush=True)
                        last=time.monotonic()
                code=proc.wait()
            except BaseException:
                if proc.poll() is None:
                    proc.terminate()
                    try:proc.wait(30)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                raise
            finally:
                proc.stdout.close()
        stderr=scrub((run/logs[1]).read_text(encoding='utf8',errors='replace'),run)
        put_text(run/logs[1],stderr)
        rec['returncode']=code
        check(code==0,'Exit '+str(code)+' '+(stderr or (run/logs[0]).read_text(encoding='utf8'))[-950:])
        if stage.json_log:
            result=read(run/logs[0])
            check(isinstance(result,dict) and bool(result),'Missing JSON receipt')
            if stage.name=='E8a':
                check(result==read(BASE/'E8a/verified.json'),'E8a reference mismatch')
            if stage.name in ('S_counts','S_MSE','S_transfer'):
                expected={'S_counts':'structure','S_MSE':'mse','S_transfer':'transfer_width3'}[stage.name]
                check(result==read(BASE/'C1/checks'/(expected+'.json')),'S fixture mismatch: '+expected)
        rec['files']=job_files(run,stage,logs)
        rec['status']='passed'
    except BaseException as exc:
        rec['status']='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed'
        rec['error']=scrub(str(exc) or exc.__class__.__name__,run)[-1200:]
        if (run/logs[1]).exists():
            put_text(run/logs[1],scrub((run/logs[1]).read_text(encoding='utf8',errors='replace'),run))
        if isinstance(exc,KeyboardInterrupt):raise
    finally:
        rec['finished']=utc()
        rec['seconds']=round(time.monotonic()-start,3)
        save(run,state)
        event(run,stage.name,rec['status'],attempt=number,seconds=rec['seconds'])
    print('  '+rec['status'].upper(),rec['seconds'],'s',rec.get('error',''),flush=True)

def assess(run,state,plan):
    for j in plan:
        rec=state['jobs'].get(j.name,{})
        if rec.get('status')=='passed':
            validate(run,j,rec)
            check(all(state['jobs'][p]['status']=='passed' for p in j.after),'Earlier prerequisites missing')
    return all(state['jobs'].get(j.name,{}).get('status')=='passed' for j in plan)

def execute(run,opt,lock,initial):
    if initial:
        profile=dict(pilot=bool(opt.with_pilot_training),calibration_only=bool(opt.calibration_only))
        plan=jobs(**profile)
        state=dict(schema=1,run_id=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'_'+uuid4().hex[:8],
                   profile=profile,created=utc(),status='starting',jobs={},attempts=[],
                   expected=[s.name for s in plan],package=None)
        put(run/'plan.json',[dataclasses.asdict(j) for j in plan])
        save(run,state)
    else:
        state=read(run/'run_state.json')
        check(state['schema']==1 and re.fullmatch(r'\d{8}T\d{6}Z_[a-f0-9]{8}',state['run_id']),'Unknown run format')
        plan=jobs(**state['profile'])
        check([j.name for j in plan]==state['expected'] and
              read(run/'plan.json')==json.loads(json.dumps([dataclasses.asdict(j) for j in plan])),'Run plan changed')
        check(not (set(state['jobs'])-set(state['expected'])),'Unexpected stage')
    print('RUN_DIR='+str(run),flush=True)
    state['attempts'].append(dict(at=utc(),operation='new' if initial else 'pack' if opt.pack_only else 'resume'))
    if not opt.pack_only:
        state.pop('error',None)
    try:
        check(__debug__ and sys.version_info>=(3,10),'Use Python 3.10 or newer without -O')
        pack=verify_inputs()
        check(state['package'] in (None,pack),'Different input package. Restore the original release before resuming.')
        state['package']=pack
        assess(run,state,plan)
        if not opt.pack_only:
            current=versions()
            if any(v.get('status')=='passed' for v in state['jobs'].values()):
                check(state.get('versions')==current,'Python, library versions or CPU architecture changed')
            state['versions']=current
            state['environment']=environment(run,state['profile']['pilot'],False)
            state['status']='running'
            save(run,state)
            for i,j in enumerate(plan,1):
                rec=state['jobs'].get(j.name,{})
                if rec.get('status')=='passed':
                    print('REUSE',j.name,flush=True)
                    continue
                missing=[k for k in j.after if state['jobs'][k]['status']!='passed']
                if missing:
                    print('BLOCKED',j.name,missing,flush=True)
                    state['jobs'][j.name]=dict(status='blocked',after=list(j.after),missing=missing)
                    event(run,j.name,'blocked',missing=missing)
                    save(run,state)
                    continue
                print(f'[{i}/{len(plan)}] {j.name}',flush=True)
                run_job(run,j,state,lock)
        check(state['package']==verify_inputs(),'Inputs changed during the run')
        state['status']='COMPLETE' if assess(run,state,plan) else 'PARTIAL'
        if state['status']=='COMPLETE':state.pop('error',None)
    except (Exception,KeyboardInterrupt) as exc:
        state['status']='PARTIAL'
        state['error']=scrub(str(exc) or exc.__class__.__name__,run)
        print('INCOMPLETE',state['error'],flush=True)
    save(run,state)
    from tools.delivery import package
    return package(run,state,plan)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    actions=parser.add_mutually_exclusive_group()
    actions.add_argument('--preflight',action='store_true',help='check package and libraries, no training')
    actions.add_argument('--list',action='store_true',help='print plan without training')
    actions.add_argument('--out',type=Path,help='new run directory outside the extracted package')
    actions.add_argument('--resume',type=Path,help='continue a previous run with the original options')
    actions.add_argument('--pack-only',type=Path,help='verify and package completed or interrupted run without training')
    parser.add_argument('--with-pilot-training',action='store_true',help='also fit the original 336 E3/E4 cases on one allocated GPU')
    parser.add_argument('--calibration-only',action='store_true',help='integration test, omits Server10, NOT the full evaluation')
    opt=parser.parse_args()
    if opt.with_pilot_training and opt.calibration_only:
        parser.error('Calibration-only is an offline CPU integration check.')
    if (opt.resume or opt.pack_only) and (opt.calibration_only or opt.with_pilot_training):
        parser.error('Resume and packaging inherit the original run options.')
    if opt.list:
        for i,j in enumerate(jobs(opt.with_pilot_training,opt.calibration_only),1):
            print(i,j.name,'GPU' if j.gpu else 'CPU',','.join(j.after))
        return 0
    if opt.preflight:
        check(__debug__ and sys.version_info>=(3,10),'Use Python 3.10+ without -O')
        print(json.dumps(dict(inputs=verify_inputs(),environment=environment(BASE,opt.with_pilot_training,True)),indent=2))
        print('PASS preflight. No experiments started.')
        return 0
    prior=opt.resume or opt.pack_only
    target=prior or opt.out or BASE.parent/'GraphSummary_jobs'/(time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'_'+uuid4().hex[:6])
    run=target.expanduser().resolve()
    check(not run.is_relative_to(BASE) and not BASE.is_relative_to(run),'Use a separate output directory')
    if prior:
        check((run/'run_state.json').is_file() and (run/'plan.json').is_file(),'Unknown run directory')
    else:
        run.mkdir(parents=True,exist_ok=False)
        for d in ('artifacts','logs'):(run/d).mkdir()
    for p in (run/'artifacts',run/'logs',run/'.lock',run/'run_state.json',run/'plan.json'):
        check(not p.is_symlink(),'Unexpected symbolic link')
    with (run/'.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('A process still owns this run. Check it before resuming.') from None
        signal.signal(signal.SIGTERM,stop)
        return execute(run,opt,lock,not prior)

if __name__=='__main__':
    try:sys.exit(main())
    except Exception as ex:
        print('ERROR',ex,file=sys.stderr)
        sys.exit(2)
