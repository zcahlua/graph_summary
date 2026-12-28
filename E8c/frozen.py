"""Bit-packed probes for Y1 and Y3 using frozen allocations, encoders and decoders."""
import argparse
from collections import defaultdict,Counter
import csv
from fractions import Fraction as F
import json
from pathlib import Path
import sys
import numpy as np
import torch

import wire
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'C2'))
import support as u
import b2
SPEC=json.loads((ROOT/'E8c/protocol.json').read_text())['linear']
BITS=SPEC['bits_per_scalar']

def write_table(path,rows):
    with path.open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def roles(s,head):
    if head=='four':
        return list(u.roles(3,'four'))
    if head in ('triangle','two4','two5'):
        t=list(u.roles(3,'two'))
        if head=='two5' and s==1:
            return list(u.roles(1,'two'))
        if head in ('two4','two5'):t[1]=3
        if head=='two5':t[2]=4
        return t
    if head=='side':
        a=u.base.tree()
        return [i%2 for i in range(10)]+[1-int(row.nonzero().item())%2 for row in a[10:]]
    return list(u.roles(s,head))

def encode_common(x,profile):
    """No requests, outcomes or other inputs are available to a local encoder."""
    t=torch.tensor(profile['roles'])
    E=torch.tensor(profile['encoder'],dtype=u.DT)
    return u.core.encode(E,t,x)

def serialize(z,profile,bits):
    if bits==64:
        return wire.send(z.numpy(),64)
    radius=torch.tensor(profile['radii'],dtype=u.DT)[profile['roles']]
    assert bool((z.abs()<=radius+1.e-12).all())
    codes=torch.floor((z/radius+1)*(2**(bits-1))).clamp(0,2**bits-1)
    return wire.send(codes.numpy().astype(np.uint16),bits)

def decode(blob,profile,bits):
    """Public operations only. No original private features, queries or truth arrays."""
    raw=wire.receive(blob,21,profile['width'],bits)
    if bits==64:return torch.from_numpy(raw)
    radius=torch.tensor(profile['radii'],dtype=u.DT)[profile['roles']]
    return ((torch.from_numpy(raw.astype(np.float64))+.5)*2**(1-bits)-1)*radius

def reader_output(z,profile,bits):
    t=torch.tensor(profile['roles'])
    m=u.core.task(profile['s'])
    spec=profile['reader']
    if spec['kind']=='interval':
        # q in [-1,1] represents a bin centered on q. Omitted columns lie anywhere in [-1,1].
        E=torch.tensor(profile['encoder'],dtype=u.DT)[t]
        kept=E.sum(1)
        estimate=torch.bmm(z.transpose(0,1),E).transpose(0,1).contiguous()
        rad=1-kept+(0. if bits==64 else 2.**(-bits))*kept
        middle=1.02+.02*(m@estimate)
        span=.02*(m@rad)
        lo,hi=middle-span,middle+span
        return 2*lo*hi/(lo+hi)
    def param(key):return torch.tensor(spec[key],dtype=u.DT)
    local=u.core.apply_layer(z,t,param('w'),param('b'))
    if 'v' in spec:
        local=u.core.apply_layer(local.relu(),t,param('v'),param('c'))
    return 1.02+.02*(m@local)

def oracle(blob,cost,truth):
    # Exact byte equality. Never group by a rounded float or by a truncated digest.
    frames=np.frombuffer(blob,dtype='V'+str(cost['bytes_per_graph']))
    _,inv,counts=np.unique(frames,return_inverse=True,return_counts=True)
    inv=inv.reshape(-1)
    if len(frames)==len(counts):
        return dict(cells=len(counts),repeated=0,oracle_pct=0.,oracle_pair=None),np.zeros((21,5))
    y=truth.numpy()
    shape=(len(counts),21,5)
    lo,hi=np.full(shape,np.inf),np.full(shape,-np.inf)
    np.minimum.at(lo,inv,y)
    np.maximum.at(hi,inv,y)
    error=(hi-lo)/(hi+lo)
    cell,i,j=np.unravel_index(error.argmax(),error.shape)
    ids=np.where(inv==cell)[0]
    idx=[int(ids[fun(y[ids,i,j])]) for fun in (np.argmin,np.argmax)]
    result=dict(cells=len(counts),repeated=int(sum(counts>1)),oracle_pct=float(100*error.max()),
                oracle_pair=idx+[int(i),int(j)])
    return result,error.max(axis=0)

def formatted(kind,d):
    return dict(kind=kind,**{k:v.tolist() for k,v in d.items()})

def estimate_by_role(s,t,width):
    proof=u.exact.role_bound(s,tuple(t),width)
    E=torch.stack([torch.eye(5,dtype=u.DT)[[j for j in range(5) if j not in skip]]
                   for skip in proof['omissions']])
    assert E.shape==(5,width,5)
    return E,proof

def interval_bound(mass,bits):
    p=F(mass)
    unknown=p if bits==64 else p+(1-p)/2**bits
    return unknown/(50+unknown)

def public_encoder(E,t,s):
    scale=E.abs().sum(-1)
    scale[scale==0]=1
    return dict(graph='T_A',s=s,width=int(E.shape[1]),roles=list(t),encoder=E.tolist(),
                radii=scale.tolist(),quantizer='uniform-midpoint-or-binary64-v1')

def controls(results):
    for s in SPEC['control_operators']:
        for head in SPEC['given']:
            for width in SPEC['widths']:
                t=roles(s,head)
                E,r=estimate_by_role(s,t,width)
                yield dict(name=head,group='projection',seed=None,s=s,roles=t,encoder=E,
                           proof=r,readers={'interval':(dict(kind='interval'),None)})
    for j in u.read(results/'link/lock.json')['jobs']:
        E,r=estimate_by_role(3,j['roles'],j['width'])
        yield dict(name=j['id'],group='link_projection',seed=j['seed'],s=3,roles=j['roles'],
                   encoder=E,proof=r,readers={'interval':(dict(kind='interval'),None)})

def affine(kind,model):
    return formatted(kind,dict(w=model['D'],b=model['b']))

def networks(states,scores,recipe):
    result={}
    for name,model in states[2000]['models'].items():
        ref=next(r for r in scores if r['step']==2000 and r['reader']==name)
        result[recipe+'_'+name]=formatted('fitted',model),ref['panels']['test']
    return result

def trained(results):
    for part in ('b1','b2','link'):
        folder=results/part
        for job in u.read(folder/'lock.json')['jobs']:
            name=job['id']
            row=u.read(folder/(name+'.json'))
            t,s=row['roles'],row.get('s',3)
            readers={}
            if part=='b1':
                model=u.states_from(folder/(name+'.pt'))[4000]['models']['codec']
                E=model['E']
                readers['joint']=affine('fitted',model),None
            elif part=='b2':
                E=u.data.read_arrays(folder/(name+'.npz'))['E']
                for recipe,data in row['recipes_data'].items():
                    states=u.states_from(folder/(name+'_'+recipe+'.pt'))
                    readers.update(networks(states,data['scores'],recipe))
            else:
                states=u.states_from(folder/(name+'.pt'))
                model=states['b1'][4000]['models']['codec']
                E=model['E']
                readers['joint']=affine('fitted',model),row['original']['panels']['test']
                readers.update(networks(states['b2'],row['scores'],'margin'))
            # A fixed affine witness for the unquantized message. Its quantized
            # performance is measured, never called an optimum after rounding.
            cert,D,bias=u.exact.message_bound(s,t,E.tolist())
            readers['affine_reference']=formatted('unquantized_reference',{'w':D,'b':bias}),None
            if part!='b1':assert row['message']['exact']==cert['exact']
            yield dict(name=name,group=part,seed=job['seed'],s=s,roles=t,encoder=E,proof=None,
                       readers=readers,expected_hash=row['held']['test']['digest'] if part!='b1' else None)

def minima(rows):
    indexes=defaultdict(list)
    for r in rows:
        indexes[(r['group'],r['source'],r['s'],r['seed'],r['components'],r['reader'])].append(r)
    result=[]
    for (group,name,s,seed,w,reader),block in indexes.items():
        assert [v['bits_per_component'] for v in block]==BITS
        def choose(key):
            valid=[v for v in block if v[key]]
            return min(valid,key=lambda r:r['bits_per_block']) if valid else None
        panel=choose('panel_pass')
        analytic=choose('ideal_pass')
        result.append(dict(group=group,source=name,s=s,seed=seed,width=w,reader=reader,
                    best_tested_panel_bits=panel['bits_per_block'] if panel else None,
                    panel_bytes=panel['bytes_per_graph'] if panel else None,
                    best_tested_ideal_bits=analytic['bits_per_block'] if analytic else None,
                    ideal_bytes=analytic['bytes_per_graph'] if analytic else None))
    return result

def paired(rows):
    pairs=[]
    for s in SPEC['control_operators']:
        for left,right,K in SPEC['paired_heads']:
            assert len(set(roles(s,left)))==len(set(roles(s,right)))==K
            for width in SPEC['widths']+[None]:
                for measure in ('panel','ideal'):
                    def select(head):
                        candidates=[r for r in rows if r['group']=='projection' and r['s']==s and
                                    r['source']==head and (width is None or r['components']==width)
                                    and r[measure+'_pass']]
                        return min(candidates,key=lambda r:(r['bits_per_block'],r['components'])) if candidates else None
                    a,b=select(left),select(right)
                    def delta(key):
                        return a[key]-b[key] if a and b else None
                    pairs.append(dict(s=s,K_cap=K,L2_control=left,L3_control=right,width=width or 'pooled',
                              measure=measure,left_bits=a['bits_per_block'] if a else None,
                              right_bits=b['bits_per_block'] if b else None,
                              saved_bits_per_block=delta('bits_per_block'),saved_bytes_per_graph=delta('bytes_per_graph'),
                              saved_batch_bytes_with_setup=delta('total_bytes'),
                              both_pass=bool(a and b)))
    return pairs

@torch.no_grad()
def run(results,out):
    assert __debug__
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True,exist_ok=False)
    for part in ('b1','b2','a','link'):u.verify(results/part)
    cfg=u.read(results/'b2/lock.json')['cfg']
    x=u.data.read_arrays(results/'b2/inputs.npz')['test']
    assert list(x.shape)==[2599,21,5] and torch.equal(x,b2.panels(cfg['b2'])['test'][0])
    truth={s:1.02+.02*(u.core.task(s)@x) for s in SPEC['control_operators']}
    rows,curves,worst_ids,oracle_curves=[],[],[],[]
    totals=Counter()
    with (out/'packet_samples.jsonl').open('x',encoding='utf8') as samples:
        for source in (controls,trained):
            for index,entry in enumerate(source(results)):
                base=public_encoder(entry['encoder'],entry['roles'],entry['s'])
                z=encode_common(x,base)
                if entry.get('expected_hash'):
                    assert u.data.signature(z)==entry['expected_hash']
                setups={k:wire.save_profile(out,dict(**base,reader=spec))
                        for k,(spec,_) in entry['readers'].items()}
                # Same packet for every frozen reader at a given bit rate.
                by_reader={k:[] for k in setups}
                for bits in BITS:
                    blob=serialize(z,base,bits)
                    common=wire.cost(blob,len(x),21,base['width'],bits,next(iter(setups.values())))
                    flat=decode(blob,base,bits)
                    if bits==64:assert torch.equal(flat,z)
                    y=truth[entry['s']]
                    info,ocurve=oracle(blob,common,y)
                    for key,setup in setups.items():
                        profile=json.loads(setup)
                        prediction=reader_output(flat,profile,bits)
                        assert prediction.shape==y.shape and torch.isfinite(prediction).all()
                        e=((prediction-y)/y).abs()
                        curve,at=e.max(dim=0)
                        v,j=divmod(int(curve.argmax()),5)
                        idx=int(at[v,j])
                        maximum=float(curve[v,j])
                        assert (curve.numpy()+1.e-13>=ocurve).all()
                        ref=entry['readers'][key][1]
                        if ref is not None and bits==64:
                            assert abs(100*maximum-ref['max_percent'])<1.e-9 and (maximum<=.01)==ref['passes']
                            totals['raw_score_crosschecks']+=1
                        exact=None
                        if entry['proof']:
                            exact=interval_bound(entry['proof']['max_mass'],bits)
                            assert maximum<=float(exact)+1.e-12
                        stats=wire.cost(blob,len(x),21,base['width'],bits,setup)
                        rec=dict(group=entry['group'],source=entry['name'],s=entry['s'],seed=entry['seed'],
                            reader=key,reader_type=profile['reader']['kind'],panel_pct=100*maximum,
                            panel_pass=maximum<=.01,ideal_bound=str(exact) if exact is not None else None,
                            ideal_pass=exact<=F(1,100) if exact is not None else None,
                            oracle_pct=info['oracle_pct'],distinct_packets=info['cells'],repeated_cells=info['repeated'],
                            worst_input=idx,row=v,coordinate=j,true=float(y[idx,v,j]),predicted=float(prediction[idx,v,j]),
                            **stats)
                        example=dict(oracle_pair=info['oracle_pair'],**wire.sample(blob,idx,stats))
                        by_reader[key].append((rec,example,curve.numpy(),at.numpy(),ocurve))
                    assert common['packet_sha256']==wire.digest(blob)
                for key,items in by_reader.items():
                    for rec,example,curve,at,ocurve in items:
                        rec['index']=len(rows)
                        samples.write(json.dumps(dict(index=len(rows),**example),separators=(',',':'),allow_nan=False)+'\n')
                        rows.append(rec)
                        curves.append(curve)
                        worst_ids.append(at)
                        oracle_curves.append(ocurve)
                totals[entry['group']]+=1
                if not index%10:print(source.__name__,index+1,entry['group'],entry['name'],len(rows),flush=True)
    write_table(out/'costs.csv',rows)
    write_table(out/'minima.csv',minima(rows))
    write_table(out/'paired_budgets.csv',paired(rows))
    np.savez_compressed(out/'query_maxima.npz',worst_relative=np.stack(curves),
                        worst_input=np.array(worst_ids,dtype=np.int16),oracle_relative=np.stack(oracle_curves))
    totals['measurements']=len(rows)
    totals['origins']=len(u.read(results/'link/links.json'))
    assert totals['origins']==18*len(cfg['seeds'])
    assert totals['link_projection']==totals['link']
    assert totals['raw_score_crosschecks']==39*len(cfg['seeds'])+3*totals['link']
    u.save(out/'summary.json',dict(profile=cfg['id'],seeds=cfg['seeds'],counts=dict(totals),
            bits=BITS,test_hash=u.data.signature(x),queries=105,inputs=len(x),scope='Test panel. Ideal separate bound only for fixed projections.'))
    print(dict(totals))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--results',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    run(args.results,args.out)
