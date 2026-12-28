"""Create the review tables and a single auditable return archive, including negative runs."""
from collections import Counter,defaultdict
from io import StringIO
import csv
import json
from pathlib import Path
import os
import re
import sys
from zipfile import ZipFile,ZIP_DEFLATED

from tools.common import BASE,check,files,put,put_text,read,safe,sha
from verify_return import verify

def table(path):
    with path.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))

def csv_file(path,rows):
    buf=StringIO(newline='')
    writer=csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    put_text(path,buf.getvalue())

def count(rows,col):
    return sum(r[col]=='True' for r in rows)

def group_summary(run,group,with_wire):
    root=run/'artifacts'/group/'results'
    seeds=read(root/'a/lock.json')['cfg']['seeds']
    n=len(seeds)
    a=table(root/'a/final.csv')
    b1=table(root/'b1/final.csv')
    b2=table(root/'b2/final.csv')
    links=table(root/'link/all_heads.csv')
    ix={r['arm']+'_'+r['seed']:r for r in a}
    check(len(ix)==len(a)==18*n and len(links)==len(ix) and {r['origin'] for r in links}==set(ix),
          'Mismatch between role and handoff identifiers')
    check(len(b1)==16*n and len(b2)==39*n,'Missing B1/B2 rows')
    kw=defaultdict(dict)
    if with_wire:
        for r in table(run/'artifacts/E8c/frozen/minima.csv'):
            if r['group'] in ('link','link_projection'):
                kw[r['source']][r['reader']+'_panel_bits']=r['best_tested_panel_bits']
    out=[]
    for link in links:
        r=ix[link['origin']]
        if with_wire:check(len(kw[link['unit']])==5,'Missing quantized handoff for '+link['unit'])
        out.append(dict(**link,arm=r['arm'],roles=r['roles'],used=r['used'],separated=r['separated'],
                        proper=r['proper'],width_Y3=r['width'],gap_Y3=r['gap'],feasible_Y3=r['feasible'],
                        width_Y1=r['h1_width'],high_order_mid=r['h_middle'],**kw[link['unit']]))
    csv_file(run/'analysis'/(group+'_handoff.csv'),out)
    arms=[]
    for arm in dict.fromkeys(r['arm'] for r in a):
        g=[x for x in out if x['arm']==arm]
        correct=[r for r in g if r['proper']=='True']
        check({int(r['seed']) for r in g}==set(seeds) and len(g)==n,'Incomplete pairing')
        arms.append(dict(arm=arm,planned=n,valid=len(g),proper=len(correct),feasible=count(g,'feasible_Y3'),
                         proper_but_over_budget=len(correct)-count(correct,'feasible_Y3'),
                         conditional_denominator=len(correct),joint=count(g,'b1_pass'),
                         refit_affine=count(g,'affine_pass'),refit_relu=count(g,'relu_pass'),
                         high_order_mid=count(g,'high_order_mid'),Y1_width3=sum(r['width_Y1']=='3' for r in g)))
    csv_file(run/'analysis'/(group+'_arms.csv'),arms)
    return dict(seeds=seeds,B1_runs=len(b1),B1_pass=count(b1,'impl_pass'),
                B1_first_failure=dict(Counter(r['failure'] for r in b1)),
                B2_readouts=len(b2),B2_panel=count(b2,'test_pass'),B2_global=count(b2,'global_pass'),
                B2_panel_only=sum(r['test_pass']=='True' and r['global_pass']=='False' for r in b2),
                A_heads=len(a),A_budget=count(a,'feasible'),handoff_origins=len(links),
                distinct_fits=len({r['unit'] for r in links}),arms=arms,
                repeated_seeds=(group=='C2'))

def summarize(run,state,plan):
    records=state['jobs']
    def passed(k):return records.get(k,{}).get('status')=='passed'
    def receipt(k):
        return read(run/records[k]['logs'][0])
    progress=[]
    for j in plan:
        r=records.get(j.name,{})
        progress.append(dict(stage=j.name,status=r.get('status','pending'),attempt=r.get('attempt',0),
                             seconds=r.get('seconds',''),exit_code=r.get('returncode',''),
                             depends_on=' '.join(j.after),reason=r.get('error',' '.join(r.get('missing',[]))),
                             logs=' '.join(r.get('logs',[]))))
    csv_file(run/'progress.csv',progress)
    problems=[r for r in progress if r['status']!='passed']
    summary=dict(status=state['status'],profile=state['profile'],run_id=state['run_id'],
                 planned=len(plan),passed=len(plan)-len(problems),problems=problems,
                 runner_error=state.get('error'),package=state.get('package'),versions=state.get('versions'))
    profile=state['profile']
    if passed('C1_replay'):summary['C1']=receipt('C1_replay')
    if passed('calibration_comparison'):
        comparison=receipt('calibration_comparison')
        summary['replication']=dict(tables=sum(len(t) for t in comparison.values()),
                    identical_files=sum(int(r['identical_csv']) for t in comparison.values() for r in t.values()),
                    fields_changed=sum(r['differences'] for t in comparison.values() for r in t.values()))
    if passed('E8a'):summary['E8a']=receipt('E8a')['results']
    if passed('S_matrix'):summary['S_rows']=len(receipt('S_matrix')['rows'])
    selected='C2' if profile['calibration_only'] else 'Server10'
    for g in ('C2','Server10'):
        if passed(g+'_audit'):
            summary[g]=group_summary(run,g,passed('E8c_audit') and selected==g)
    if passed('E8c_audit'):
        d=run/'artifacts/E8c'
        summary['E8c']=dict(source=selected,audit=receipt('E8c_audit'),
                            finite=read(d/'finite/summary.json'),frozen=read(d/'frozen/summary.json'),
                            linear_pairs=table(d/'frozen/paired_budgets.csv'))
    if passed('E1_E2_exact'):summary['early_exact']=read(run/'artifacts/legacy/exact/compare.json')
    if passed('E3_E4_replay'):summary['archived_E3_E4']=dict(replayed=336,scope='saved predictions')
    if passed('E3_E4_audit'):summary['fresh_E3_E4']=read(run/'artifacts/legacy/fresh_audit/summary.json')
    return summary

def markdown(x):
    profile=x['profile']
    name='仅校准联调' if profile['calibration_only'] else '含十个独立优化种子的服务器评估'
    early='已请求重新训练 E3/E4 的 336 项' if profile['pilot'] else 'E3/E4 仅复核历史预测，未重训'
    text=['# 图摘要实验回传报告','',f"**{x['status']}**　{ x['passed'] } / {x['planned']} 个阶段通过工程验收。",
          '',f"运行编号 `{x['run_id']}`。{name}。{early}。", '',
          '工程验收通过只表示流程和证据完整。精度达标按未舍入的最大相对误差 ≤ 1% 判定，训练失败或无收益都保留。']
    if x.get('runner_error'):
        text+=['','## 运行错误','',x['runner_error']]
    if x.get('problems'):
        text+=['','## 需要处理的阶段','','详见 [逐阶段状态](progress.csv) 和对应 stderr。']
        for p in x['problems']:
            text.append(f"- {p['stage']}　{p['status']}　{p['reason'][:240]}")
    if 'E8a' in x:
        text+=['','## E8a 与结构校准','',
               f"五点双星 ABC 一比特误差从 {x['E8a']['L0']['one_bit_ABC_optimum_percent']:.6f}% 变为 {x['E8a']['L1']['one_bit_ABC_optimum_percent']:.6f}%。两者在 1% 下仍需 2 比特。精确分数和见证在 logs/E8a.*.json。"]
    if 'S_rows' in x:text+=['',f"两棵树的深度与角色预算共核对 {x['S_rows']} 格，整数覆盖与实测传输分别报告。"]
    if 'C1' in x:
        c=x['C1']
        text+=['','## C1 原种子复跑','',f"A 头 {c['A']}，B1 重训 {c['B1']}，B2 消息组 {c['B2']}。详见 [C1](artifacts/C1/summary.json)。"]
    for g in ('C2','Server10'):
        if g not in x:continue
        d=x[g]
        label='校准复跑' if g=='C2' else '固定图新种子评估'
        text+=['',f'## {g} {label}','',f"配对种子为 {', '.join(map(str,d['seeds']))}。各方法共享配对种子。复跑不增加独立样本数。",
              '',f"B1 全域通过 {d['B1_pass']}/{d['B1_runs']}。B2 面板通过 {d['B2_panel']}/{d['B2_readouts']}，全域通过 {d['B2_global']}/{d['B2_readouts']}，其中 {d['B2_panel_only']} 项只在面板通过。",
              '',f"A 共 {d['A_heads']} 个末步头，全部进入交接。按种子和重命名后划分去重后有 {d['distinct_fits']} 次独立下游拟合。",
              '',f'[逐头交接](analysis/{g}_handoff.csv) · [逐组分母](analysis/{g}_arms.csv) · [配对表](artifacts/{g}/results/a/summary.json) · [曲线及明细](artifacts/{g}/results/figures/C2.html)',
              '','| 方法 | 有效 | 完全异色 | 三维可行 | B1 联合过线 | 重拟合仿射过线 | 重拟合 ReLU 过线 |',
              '|---|---:|---:|---:|---:|---:|---:|']
        for a in d['arms']:
            text.append('| '+' | '.join(str(a[k]) for k in ('arm','valid','proper','feasible','joint','refit_affine','refit_relu'))+' |')
        text+=['','固定图的异色监督、结构监督、任务损失和直接查表分列。三维可行描述角色允许达到的最优值，实际读出另判。']
    if 'replication' in x:
        r=x['replication']
        text+=['','## 与历史校准逐表比较','',
               f"共 {r['tables']} 张表，{r['identical_files']} 张与旧档逐字节一致。指定判定与标识字段有 {r['fields_changed']} 处差异。",
               '','[字段与原表校验值](artifacts/comparison/comparison.json) · [差异明细](artifacts/comparison/differences.csv)']
    if 'E8c' in x:
        c=x['E8c']
        text+=['','## E8c 固定长度实传','',
            f"有限目录有 {c['finite']['cases']} 个条件。五维聚合以 {c['source']} 为来源，共 {c['frozen']['counts']['measurements']} 条曲线测点。实际传输在字节缓冲区中进行。每图 8 字节报头，公开设置另按实际 JSON 序列化成本计一次。",
            '','| 图与目录 | 对照 | 每块比特 | 每图节省字节 | 含设置的整批节省字节 |','|---|---|---:|---:|---:|']
        for v in c['finite']['comparisons']:
            text.append(f"| {v['graph']} {v['alphabet']} | {v['left']} → {v['right']} | {v['left_bits']} → {v['right_bits']} | {v['saved_bytes_per_graph']} | {v['saved_batch_bytes_with_setup']} |")
        text+=['','两棵 21 点树各实测 1,954 组输入和 231 个查询。ABCE 单点分离见证与两比特索引的适用范围见 [精确证书](artifacts/E8c/finite/single_site_certificates.json)。没有枚举完整的四元目录直积。',
               '','[有限逐查询](artifacts/E8c/finite/query_errors.csv) · [五维测点](artifacts/E8c/frozen/costs.csv) · [同精度预算](artifacts/E8c/frozen/paired_budgets.csv)',
               '','五维已训练权重只报告量化后测试面板。固定投影另给理想算术界。跨宽度比较只对预定候选成立。两侧未同时达标的差值留空。']
    if 'early_exact' in x:text+=['','## 早期实验','','E1/E2 重新生成并独立验算。表格逐文件比较见 [核对记录](artifacts/legacy/exact/compare.json)。']
    if 'archived_E3_E4' in x:text+=['','历史 E3/E4 回放 336 项。它们只用于复核。']
    if 'fresh_E3_E4' in x:
        d=x['fresh_E3_E4']
        text+=['',f"本次 GPU 新训 E3/E4 通过 {d['pass_1pct']}/{d['runs']}。最佳最大相对误差 {d['best_maximum_pct']:.7g}%。[新训逐项记录](artifacts/legacy/fresh_audit/runs.csv)"]
    text+=['','[进度和错误](progress.csv) · [结构化汇总](summary.json) · [执行清单](plan.json) · [逐文件校验](SHA256SUMS)']
    return '\n'.join(text)+'\n'

def archive_files(run,plan,state):
    allowed={'.json','.jsonl','.log','.txt','.csv','.npz','.pt','.svg','.html','.bin','.tex','.md','.py'}
    for name in ('REPORT.md','summary.json','progress.csv','run_state.json','plan.json','events.jsonl'):
        if (run/name).is_file():yield name,run/name
    for folder in ('logs','artifacts','prior_attempts','analysis'):
        root=run/folder
        if not root.exists():continue
        for p in files(root):
            name=p.relative_to(run).as_posix()
            if not safe(name) or p.suffix not in allowed or any(k.startswith('.') for k in p.relative_to(run).parts):
                continue
            if folder=='logs' and not re.fullmatch(r'[A-Za-z0-9_]+\.\d+\.(?:json|log|stderr\.log)',p.name):
                continue
            if folder=='artifacts':
                key=p.relative_to(root).as_posix()
                if not any(key==r or key.startswith(r+'/') for task in plan for r in task.outputs):
                    continue
            yield name,p
    # Return the portable code and protocols. The 117 MiB read-only input archive
    # is already on the originating machine, identified by the source manifest.
    if state.get('package') and (BASE/'SHA256SUMS').is_file():
        for f in files(BASE):
            key=f.relative_to(BASE).as_posix()
            if key=='SHA256SUMS' or f.suffix in {'.py','.sh','.md','.json','.tex'}:
                if key.startswith('legacy/') and f.suffix not in {'.py','.json'}:continue
                yield 'source/'+key,f

def package(run,state,plan):
    try:
        summary=summarize(run,state,plan)
        report=markdown(summary)
    except Exception as ex:
        state['status']='PARTIAL'
        state['error']='Summary check failed: '+str(ex).replace(str(run),'<RUN>').replace(str(BASE),'<PACKAGE>')
        put(run/'run_state.json',state)
        summary=dict(status='PARTIAL',profile=state['profile'],run_id=state['run_id'],planned=len(plan),
                     passed=sum(j['status']=='passed' for j in state['jobs'].values()),runner_error=state['error'])
        report=markdown(summary)
    put(run/'summary.json',summary)
    put_text(run/'REPORT.md',report)
    label='CALIBRATION' if state['profile']['calibration_only'] else 'FULL' if state['profile']['pilot'] else 'E8'
    name=f"RETURN_{state['status']}_{label}_{state['run_id']}"
    path=run/(name+'.zip')
    n=1
    while path.exists() or path.with_suffix('.zip.writing').exists():
        n+=1
        path=run/(name+f'_{n}.zip')
    tmp=path.with_suffix('.zip.writing')
    hashes={}
    print('Packaging',path.name,flush=True)
    with ZipFile(tmp,'x',compression=ZIP_DEFLATED,compresslevel=4,allowZip64=True) as z:
        for key,p in archive_files(run,plan,state):
            check(key not in hashes and safe(key),'Invalid or repeated output key')
            hashes[key]=sha(p)
            z.write(p,key)
        z.writestr('SHA256SUMS',''.join(h+'  '+k+'\n' for k,h in sorted(hashes.items())))
    verify(tmp,allow_partial=True)
    os.replace(tmp,path)
    digest=sha(path)
    put_text(Path(str(path)+'.sha256'),f'{digest}  {path.name}\n')
    put_text(run/'LATEST_RETURN.txt',path.name+'\n'+digest+'\n')
    print('STATUS='+state['status'],flush=True)
    print(f"PASSED={summary['passed']}/{summary['planned']}",flush=True)
    print('RETURN_ZIP='+str(path),flush=True)
    print('BYTES='+str(path.stat().st_size),flush=True)
    print('SHA256='+digest,flush=True)
    return 0 if state['status']=='COMPLETE' else 1
