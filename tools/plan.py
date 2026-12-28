"""One declaration of all stage dependencies, commands and owned output paths."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Job:
    name: str
    cwd: str
    argv: tuple
    after: tuple
    outputs: tuple
    json_log: bool = False
    gpu: bool = False

def jobs(pilot=False, calibration_only=False):
    result=[]
    def add(name, cwd, args, after=(), outputs=(), *, js=False, gpu=False):
        if isinstance(after,str):
            after=(after,)
        if isinstance(outputs,str):
            outputs=(outputs,)
        result.append(Job(name,cwd,tuple(args),tuple(after),tuple(outputs),js,gpu))
        return name
    add('runner_tests','.',['-m','unittest','discover','-s','tests','-v'])
    add('E8a','E8a',['verify_e8a.py'],js=True)
    add('Z1','E8c',['verify_z1.py'],js=True)
    prev=[]
    for key,script in [('views','verify_prechecks'),('period','verify_budget_cases'),
                       ('fifth','verify_fifth_role'),('swap','verify_swap'),('trees09','verify09'),
                       ('walk5','verify_walk5')]:
        prev.append(add('S_'+key,'S',[script+'.py']))
    for key,script in [('counts','verify_structure'),('MSE','verify_mse'),
                       ('transfer','verify_transfer'),('bounds','verify_e8b')]:
        prev.append(add('S_'+key,'C1',[script+'.py'],js=True))
    add('S_matrix','S',['matrix.py'],prev,js=True)
    add('C1_tests','C1',['-m','unittest','discover','-v'],'S_matrix')
    add('C1_train','C1',['e8b_run.py','--out','@C1'],'C1_tests','C1')
    for k,file in [('replay','verify_run'),('independent','audit_calibration'),('diagnostics','diagnose_e8b')]:
        add('C1_'+k,'C1',[file+'.py','@C1'],'C1_train',js=True)
    for group in (['C2'] if calibration_only else ['C2','Server10']):
        runtime=group+'/runtime'
        root=group+'/results'
        r='@'+root
        proofs=root+'/replay_receipts/'
        before='S_matrix'
        prep=add(group+'_init','.', ['tools/prepare_runtime.py',group,'@'+runtime],before,runtime)
        def stage(key,args,prior,out=(),js=False):
            return add(group+'_'+key,'@'+runtime,args,prior,out,js=js)
        test=stage('tests',['-m','unittest','discover','-s','tests','-v'],prep)
        b1=stage('B1',['b1.py','--out',r+'/b1'],test,root+'/b1')
        gate1=stage('B1_replay',['verify_b1.py',r+'/b1'],b1,js=True)
        b2=stage('B2',['b2.py','--b1',r+'/b1','--out',r+'/b2'],gate1,root+'/b2')
        gate2=stage('B2_replay',['verify_b2.py','--b1',r+'/b1','--out',r+'/b2',
                                  '--report','@'+proofs+'b2_replay.json'],b2,proofs+'b2_replay.json')
        extra=stage('B2_extra',['b2_diagnostic.py','--b2',r+'/b2','--out',r+'/b2_extra'],gate2,root+'/b2_extra')
        gate3=stage('extra_replay',['verify_extra.py',r+'/b2_extra',r+'/b2'],extra,js=True)
        a=stage('A',['stage_a.py','--b-root',r,'--probe','checks/A_probe.json','--out',r+'/a'],gate3,root+'/a')
        ag=stage('A_replay',['verify_a.py','--b-root',r,'--out',r+'/a',
                              '--report','@'+proofs+'a_replay.json'],a,proofs+'a_replay.json')
        link=stage('link',['transfer.py','--a',r+'/a','--out',r+'/link'],ag,root+'/link')
        lg=stage('link_replay',['verify_transfer.py','--a',r+'/a','--out',r+'/link',
                                '--report','@'+proofs+'link_replay.json'],link,proofs+'link_replay.json')
        prec=stage('precision',['precision.py','--root',r,'--out',r+'/precision'],lg,root+'/precision')
        rnd=stage('rounding',['rounding_check.py',r,'--out','@'+proofs+'rounding.csv'],lg,proofs+'rounding.csv')
        frozen=stage('frozen',['frozen_encoder.py','--a',r+'/a','--b1',r+'/b1','--out',
                                '@'+proofs+'encoder_counterfactual.json'],lg,proofs+'encoder_counterfactual.json')
        sat=stage('saturation',['saturation_audit.py',r+'/a','--out','@'+proofs+'saturation_audit.json'],
                  lg,proofs+'saturation_audit.json')
        audit=stage('audit',['audit_release.py',r,'--deep'],[prec,rnd,frozen,sat],js=True)
        stage('figures',['report.py',r,'--out',r+'/figures'],audit,root+'/figures')
    add('calibration_comparison','.', ['tools/compare_calibrations.py','@.','@comparison'],
        ('C1_replay','C1_independent','C2_audit'),'comparison',js=True)
    add('E8c_finite','E8c',['finite.py','--out','@E8c/finite'],('S_matrix','Z1','E8a','runner_tests'),'E8c/finite')
    group='C2' if calibration_only else 'Server10'
    c=group+'/results'
    add('E8c_frozen','E8c',['frozen.py','--results','@'+c,'--out','@E8c/frozen'],
        (group+'_link_replay','S_matrix'),'E8c/frozen')
    add('E8c_audit','E8c',['verify_wire.py','--results','@'+c,'--out','@E8c'],
        ('E8c_finite','E8c_frozen'),js=True)
    add('legacy_tests','legacy/early',['-m','unittest','discover','-s','tests','-v'])
    add('pilot_plan','legacy/early',['run.py','plan','--profile','pilot'],'legacy_tests')
    for e in ('e1','e2'):
        add(e.upper(),'legacy/early',['run.py',e,'--workers','1','--out','@legacy'],'pilot_plan','legacy/'+e)
    add('E1_E2_exact','.', ['tools/check_early.py','@legacy','@legacy/exact'],('E1','E2'),'legacy/exact')
    add('catalogs','legacy/replay',['catalogs/verify.py'])
    add('pilot_inputs','legacy/replay',['training/pilot.py'])
    add('E3_E4_replay','legacy/replay',['verify_pilot.py'],'pilot_inputs')
    add('archived_tables','legacy/replay',['make_tables.py','--create','@legacy/archived_tables'],
        'E3_E4_replay','legacy/archived_tables')
    if pilot:
        add('E3_E4_train','.', ['tools/pilot_grid.py','--out','@legacy/fresh'], 'pilot_inputs','legacy/fresh',gpu=True)
        add('E3_E4_audit','.', ['tools/pilot_grid.py','--audit','--out','@legacy/fresh',
             '--report','@legacy/fresh_audit'],'E3_E4_train','legacy/fresh_audit')
    known=set()
    for j in result:
        assert j.name not in known and set(j.after)<=known
        known.add(j.name)
    return result
