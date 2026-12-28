#!/usr/bin/env python3
"""Verify a result archive without unpacking it or opening model objects. Standard library only."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

from tools.common import BASE,check,digest_stream,parse_manifest,safe,sha
from tools.plan import jobs

def verify(path,allow_partial=False,expected=None):
    with ZipFile(path) as z:
        names=z.namelist()
        check(len(set(names))==len(names) and all(safe(name) for name in names),'Repeated or unsafe ZIP entries')
        manifest=parse_manifest(z.read('SHA256SUMS').decode('utf8'))
        check(set(names)==set(manifest)|{'SHA256SUMS'},'ZIP inventory differs from manifest')
        for name,h in manifest.items():
            with z.open(name) as f:
                check(digest_stream(f)==h,'Invalid ZIP checksum for '+name)
        def data(name):
            return json.loads(z.read(name))
        state=data('run_state.json')
        summary=data('summary.json')
        check(summary['run_id']==state['run_id'] and state['status']==summary['status'],'Conflicting status')
        check(summary['profile']==state['profile'],'Profile mismatch')
        profile=state['profile']
        plan=jobs(**profile)
        check([j.name for j in plan]==state['expected']==[q['name'] for q in data('plan.json')],'Wrong stage list')
        check({'REPORT.md','summary.json','plan.json','run_state.json','progress.csv'}<=set(names),'Missing core receipts')
        if state['status']=='COMPLETE':
            check(set(state['expected'])==set(state['jobs']),'Missing stages')
            for j in plan:
                rec=state['jobs'][j.name]
                check(rec['status']=='passed' and rec['returncode']==0 and rec['files'],'Invalid stage '+j.name)
                check(rec['outputs']==list(j.outputs) and rec['argv']==list(j.argv) and
                      rec['after']==list(j.after) and rec['cwd']==j.cwd,'Wrong recipe '+j.name)
                for file,h in rec['files'].items():
                    check(manifest.get(file)==h,'Stage receipt mismatch: '+file)
                for output in j.outputs:
                    prefix='artifacts/'+output
                    check(any(k==prefix or k.startswith(prefix+'/') for k in rec['files']),'Missing output '+output)
            check(sha(BASE/'SHA256SUMS')==state['package']['manifest_sha256']==manifest['source/SHA256SUMS'],
                  'Verify with the original version of GraphSummary_Run')
            check(len(summary['problems'])==0,'Unexpected incomplete entries')
            for group in (['C2'] if profile['calibration_only'] else ['C2','Server10']):
                n=3 if group=='C2' else 10
                record=summary[group]
                check([record[k] for k in ('B1_runs','B2_readouts','A_heads','handoff_origins')]==
                      [16*n,39*n,18*n,18*n],'Missing study rows')
                check('analysis/'+group+'_handoff.csv' in names,'Missing cross-stage table')
            check(summary['C1']['A']==15 and summary['C1']['B2']==48,'Missing C1 replay')
            check(summary['E8c']['audit']['passed'] and summary['E8c']['finite']['cases']==114,'Missing E8c audit')
            if profile['pilot']:
                check(summary['fresh_E3_E4']['runs']==336,'Missing fresh pilot')
            if expected=='full':
                check(profile['pilot'] and not profile['calibration_only'],'This is not the all-training profile')
            if expected=='e8':
                check(not profile['calibration_only'],'Calibration is not the server evaluation')
        else:
            check(state['status']=='PARTIAL','Invalid status')
            check(allow_partial,'PARTIAL package. Inspect REPORT.md before resuming. Use --allow-partial to check file integrity.')
        return dict(run_id=state['run_id'],status=state['status'],profile=profile,
                    files=len(names),passed=summary['passed'],planned=len(plan))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zip',type=Path)
    parser.add_argument('--allow-partial',action='store_true')
    parser.add_argument('--expect',choices=['full','e8'])
    args=parser.parse_args()
    result=verify(args.zip,args.allow_partial,args.expect)
    h=sha(args.zip)
    sidecar=Path(str(args.zip)+'.sha256')
    if sidecar.is_file():
        check(sidecar.read_text(encoding='utf8').split()[0]==h,'External checksum mismatch')
    print(json.dumps(dict(**result,sha256=h),indent=2))

if __name__=='__main__':
    main()
