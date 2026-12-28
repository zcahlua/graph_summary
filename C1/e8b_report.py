"""Produce paired summaries from immutable per-unit records. No model selection."""
from collections import Counter
import csv
from io import StringIO
import json
from statistics import mean



def ratio(num, den):
    return dict(numerator=num, denominator=den, fraction=num/den if den else None)


def a_metrics(rows):
    ok=[r for r in rows if r['status']=='valid']
    scores=[r['by_task']['H3'] for r in ok]
    full=[s for s in scores if not s['loops']]
    temp=[r['temporary_affine_certificate'] for r in ok if 'temporary_affine_certificate' in r]
    return dict(planned=len(rows),attempted=sum(r['status']!='blocked' for r in rows),
                valid=len(ok),invalid=[r['id'] for r in rows if r['status']!='valid'],
                fully_separated=len(full),pass_count=sum(s['budget_feasible'] for s in scores),
                failed_given_proper=ratio(sum(s['triangle'] for s in full),len(full)),
                separation=ratio(sum(s['separated'] for s in scores),53*len(scores)),
                widths=dict(sorted(Counter(str(s['width']) for s in scores).items())),
                mean_gap_to_best=mean([s['assignment_gap_L3K5'] for s in scores]) if scores else None,
                temporary_affine_pass=ratio(sum(s['passes'] for s in temp),len(temp)))


def paired(rows,arm1,arm2,seeds):
    lookup={(r['arm'],r['seed']):r for r in rows}
    pairs=dict(neither=0,first_only=0,second_only=0,both=0,invalid=0)
    for seed in seeds:
        items=[lookup[(a,seed)] for a in (arm1,arm2)]
        if any(v['status']!='valid' for v in items):
            pairs['invalid']+=1
        else:
            x,y=[int(v['by_task']['H3']['budget_feasible']) for v in items]
            pairs[('neither','first_only','second_only','both')[x+2*y]]+=1
    return dict(first=arm1,second=arm2,**pairs)


def b_metrics(rows):
    ok=[r for r in rows if r['status']=='valid']
    certs=[r['certificate'] for r in ok]
    readers=[r['panels']['test']['readers'] for r in ok]
    return dict(planned=len(rows),valid=len(ok),
                first_failure=dict(Counter(c['first_failure'] for c in certs)),
                role_pass=sum(c['role']['passes'] for c in certs),
                message_pass=sum(c['message']['passes'] for c in certs),
                original_pass=sum(c['implementations']['original']['passes'] for c in certs),
                original_percent=[c['implementations']['original']['percent'] for c in certs],
                message_percent=[c['message']['percent'] for c in certs],
                no_collision=sum(r['panels']['test']['groups']['degenerate'] for r in ok),
                test_pass={name:sum(p[name]['passes'] for p in readers)
                           for name in ('original','analytic','affine','neural')})


def a_flat(r):
    fields=['id','status','seed','arm','error','role_parameters','codec_parameters','used','min_logit_gap']
    out={k:r.get(k) for k in fields}
    if r['status']=='valid':
        h=r['by_task']['H3']
        out.update(role_string='r'+''.join(map(str,r['roles'])),
                   h3_separated=h['separated'],h3_fraction=h['separation_fraction'],
                   proper=not h['loops'],triangle=h['triangle'],width=h['width'],
                   pass_3d=h['budget_feasible'],gap=h['assignment_gap_L3K5'],
                   high_order_mid_pass=r['by_task']['H']['budget_feasible'],
                   h1_width=r['by_task']['H1']['width'],
                   temporary_affine_pass=r.get('temporary_affine_certificate',{}).get('passes'))
    return out


def b_flat(r):
    fields=['id','status','seed','source','s','width','projection','a_id','error','structural_width']
    out={k:r.get(k) for k in fields}
    if r['status']=='valid':
        c=r['certificate']
        p=c['implementations']
        out.update(first_failure=c['first_failure'],role_opt_percent=c['role']['percent'],
                   msg_opt_percent=c['message']['percent'],impl_percent=p['original']['percent'],
                   code_gap_pp=c['message']['encoding_gap_pp'],read_gap_pp=p['original']['readout_gap_pp'],
                   trained_linear_percent=p['affine']['percent'],
                   role_pass=c['role']['passes'],message_pass=c['message']['passes'],
                   original_pass=p['original']['passes'],linear_pass=p['affine']['passes'],
                   repeated_groups=r['panels']['test']['groups']['repeated_groups'])
    return out


def readout_rows(rows):
    for r in rows:
        if r['status']!='valid':
            continue
        for name,p in r['panels'].items():
            for reader,stats in p['readers'].items():
                yield dict(id=r['id'],seed=r['seed'],source=r['source'],task=r['s'],
                           width=r['width'],projection=r['projection'],panel=name,reader=reader,
                           message_sha256=p['message_sha256'],n_inputs=p['n_inputs'],
                           repeated_groups=p['groups']['repeated_groups'],unique=p['groups']['messages'],
                           best_observed_pct=p['groups']['best_common_percent'],
                           **{k:v for k,v in stats.items() if k!='by_group_percent'})


def csv_text(rows):
    data=list(rows)
    if not data:
        return ''
    f=StringIO()
    writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in data for k in row)),
                          lineterminator=chr(10))
    writer.writeheader()
    writer.writerows(data)
    return f.getvalue()


def export(cfg,arows,brows):
    groups=sorted(set((r['s'],r['width'],r['source'],r['projection']) for r in brows))
    summary=dict(purpose=cfg['purpose'],seeds=cfg['seeds'],
                 counts={k:dict(Counter(r['status'] for r in rows))
                         for k,rows in [('A',arows),('B',brows)]},
                 A={a:a_metrics([r for r in arows if r['arm']==a]) for a in cfg['a']['arms']},
                 pairs=[paired(arows,a,b,cfg['seeds']) for a,b in
                        [('A1','A2'),('A3_sample','A3_box'),('A3_box','A3_lookup')]],
                 B={})
    for s,w,source,ref in groups:
        rows=[r for r in brows if (r['s'],r['width'],r['source'],r['projection'])==(s,w,source,ref)]
        key=f"Y{s}_w{w}_{source}"+('_projection' if ref else '')
        summary['B'][key]=b_metrics(rows)
    return {'summary.json':json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+chr(10),
            'a_heads.csv':csv_text(map(a_flat,arows)),
            'b_errors.csv':csv_text(map(b_flat,brows)),
            'readouts.csv':csv_text(readout_rows(brows))}
