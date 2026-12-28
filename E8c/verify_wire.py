"""Independent framing, single-site certificates, replay and budget audit."""
import argparse
from collections import defaultdict
import csv
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations,product
import json
from pathlib import Path
import struct

import numpy as np
import torch
import finite
import frozen
import matrix
from frozen import u

def read(p):return json.loads(p.read_text(encoding='utf8'))
def table(p):
    with p.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def sha(b):return sha256(b).hexdigest()
def shape(row,setup):
    n,w,b,k=[int(row[key]) for key in ('blocks','components','bits_per_component','graphs')]
    assert n*w*b==int(row['valid_bits_per_graph']) and b*w==int(row['bits_per_block'])
    assert int(row['pad_bits_per_graph'])==(-n*w*b)%8 and int(row['header_bytes'])==8
    frame=8+(n*w*b+7)//8
    assert int(row['bytes_per_graph'])==frame and int(row['wire_bytes'])==frame*k
    assert len(setup)==int(row['setup_bytes']) and sha(setup)==row['setup_sha256']
    assert int(row['total_bytes'])==frame*k+len(setup)
    return n,w,b,frame

def independent_read(frame,n,w,b):
    assert frame[:6]==b'GS'+bytes((1,n,w,b))
    body=frame[8:]
    assert len(body)==(n*w*b+7)//8==int.from_bytes(frame[6:8],'big')
    if b==64:return [list(block) for block in struct.iter_unpack('>'+str(w)+'d',body)]
    pad=(-n*w*b)%8
    val=int.from_bytes(body,'big')
    assert val%(1<<pad)==0
    return [[(val>>(pad+((n-i)*w-j-1)*b))%2**b for j in range(w)] for i in range(n)]

def check_pairs(path):
    count=0
    for r in table(path):
        both=r.get('both_pass','True')=='True'
        assert both==bool(r['left_bits'] and r['right_bits'])
        if both:assert int(r['saved_bits_per_block'])==int(r['left_bits'])-int(r['right_bits'])
        else:assert all(r[k]=='' for k in ('saved_bits_per_block','saved_bytes_per_graph','saved_batch_bytes_with_setup'))
        count+=1
    return count

def finite_checks(folder):
    panels=read(folder/'panels.json')
    cert=read(folder/'single_site_certificates.json')
    assert set(cert)=={'T_A_ABCE','T_B_ABCE'}
    for tag,evidence in cert.items():
        vertex=evidence['vertex']
        p=panels[tag]
        assert len(p['queries'])==231 and len(p['inputs'])==1954
        assert {(a['u'],a['v']) for a in evidence['pairs']}==set(combinations(range(4),2))
        for pair in evidence['pairs']:
            a,b=(p['inputs'][pair[k]] for k in ('left','right'))
            assert [i for i in range(21) if a[i]!=b[i]]==[vertex]
            assert (a[vertex],b[vertex])==(pair['u'],pair['v'])
            W=pair['W']
            assert W in p['queries']
            lo,hi=sorted(finite.fg.calc(tuple(finite.LAWS[i] for i in x),10,finite.events(p['edges'],W))[0] for x in (a,b))
            assert (hi-lo)/(hi+lo)==F(pair['error'])>F(1,100)
            assert [lo*200**(2*sum(W)),hi*200**(2*sum(W))]==[pair['lo'],pair['hi']]
    records=table(folder/'costs.csv')
    queries=defaultdict(list)
    for row in table(folder/'query_errors.csv'):queries[row['case']].append(row)
    samples={r['case']:r for r in read(folder/'samples.json')}
    assert len(records)==len(samples)==len(queries)==114
    assert set(samples)==set(queries)=={r['case'] for r in records}
    for r in records:
        k=r['case']
        p=panels[r['graph']+'_'+r['alphabet']]
        setup=(folder/'profiles'/(r['setup_sha256']+'.json')).read_bytes()
        cfg=json.loads(setup)
        n,w,b,size=shape(r,setup)
        assert w==1 and b in (0,1,2)
        raw=(folder/'packets'/(r['packet_sha256']+'.bin')).read_bytes()
        assert sha(raw)==r['packet_sha256'] and len(raw)==int(r['wire_bytes'])==size*len(p['inputs'])
        for i,x in enumerate(p['inputs']):
            msg=independent_read(raw[i*size:(i+1)*size],n,w,b)
            assert msg==[[q[t]] for q,t in zip(cfg['local_codes'],x)]
        q=queries[k]
        assert len(q)==int(r['queries'])==len(p['queries'])
        assert [r0['request'] for r0 in q]==[','.join(map(str,W)) for W in p['queries']]
        assert F(r['fixed_error'])==max(F(v['fixed_error']) for v in q)
        assert F(r['oracle_error'])==max(F(v['cell_error']) for v in q)
        assert (F(r['fixed_error'])<=F(1,100))==(r['passes']=='True')
        assert all(F(v['cell_error'])<=F(v['fixed_error']) for v in q)
        if n==21:
            assert (r['passes']=='True')==(b==2)
            if r['L']:
                level=int(r['L'])
                assert len(set(cfg['roles']))<=int(r['K'])
                graph=matrix.tree(r['graph'][-1])[0]
                views=list(matrix.ex.views(graph,4))[level]
                assert len(set(zip(views,cfg['roles'])))==len(set(views))
        idx=int(r['worst_input'])
        assert raw[size*idx:size*(idx+1)].hex()==samples[k]['sample']['frame_hex']
        o=samples[k]['oracle_worst']
        i,j=o['lo_input'],o['hi_input']
        assert raw[size*i:size*(i+1)]==raw[size*j:size*(j+1)]
        W=p['queries'][o['index']]
        def value(x):
            return finite.fg.calc(tuple(finite.LAWS[z] for z in x),int(r['d']),finite.events(p['edges'],W))[0]
        a,bval=[value(p['inputs'][z]) for z in (i,j)]
        assert (bval-a)/(a+bval)==F(r['oracle_error'])
        W=p['queries'][int(r['worst_query'])]
        x=p['inputs'][idx]
        symbols=[a[0] for a in independent_read(raw[size*idx:size*(idx+1)],n,w,b)]
        if cfg['kind']=='book':
            num,den=cfg['book']['answers'][cfg['queries'].index(W)][cfg['book']['keys'].index(symbols)]
            yhat=F(num,den*200**(2*sum(W)))
        else:yhat=value([t.index(x) for t,x in zip(cfg['local_codes'],symbols)])
        actual=value(x)
        assert abs(yhat-actual)/actual==F(r['fixed_error'])
    pairs=check_pairs(folder/'paired_budgets.csv')
    assert pairs==10
    return dict(conditions=len(records),certified_21_point_trees=len(cert),pairs=pairs,
                per_query_rows=sum(map(len,queries.values())))

def verify_heads():
    g,_=matrix.tree('A')
    views=list(matrix.ex.views(g,4))
    for s in (1,3):
        for left,right,k in frozen.SPEC['paired_heads']:
            for t,L in ((frozen.roles(s,left),2),(frozen.roles(s,right),3)):
                assert len(set(t))==k and len(set(zip(views[L],t)))==len(set(views[L]))

def replay_single(row,profile,msg):
    r,j=int(row['row']),int(row['coordinate'])
    op,den=u.exact.rational_operator(profile['s'])
    weights=op[r]/den
    roles=profile['roles']
    b=int(row['bits_per_component'])
    E=np.asarray(profile['encoder'])[roles]
    radius=np.asarray(profile['radii'])[roles]
    z=np.asarray(msg,dtype=np.float64)
    if b!=64:z=(2*(z+.5)/2**b-1)*radius
    reader=profile['reader']
    if reader['kind']=='interval':
        kept=E[:,:,j].sum(1)
        center=1.02+.02*weights.dot((z*E[:,:,j]).sum(1))
        spread=.02*weights.dot(1-kept+(2.**-b if b!=64 else 0)*kept)
        value=(center-spread)*(center+spread)/center
        omit=1-np.asarray(profile['encoder'])[roles].sum(1)
        mass=F(int((op@omit).max()),den)
        unknown=mass if b==64 else mass+(1-mass)*F(1,2**b)
        assert F(row['ideal_bound'])==unknown/(50+unknown)
        assert (F(row['ideal_bound'])<=F(1,100))==(row['ideal_pass']=='True')
    else:
        def apply(w,bias,x):
            return np.einsum('ijk,ik->ij',np.asarray(reader[w])[roles],x)+np.asarray(reader[bias])[roles]
        local=apply('w','b',z)
        if 'v' in reader:local=apply('v','c',np.maximum(local,0))
        value=1.02+.02*weights.dot(local[:,j])
        assert not row['ideal_bound'] and not row['ideal_pass']
    assert abs(value-float(row['predicted']))<=1.e-10*max(1.,abs(value)),row['source']

@torch.no_grad()
def frozen_checks(folder,results):
    torch.set_num_threads(1)
    verify_heads()
    meta=read(folder/'summary.json')
    records=table(folder/'costs.csv')
    cfg=read(results/'b2/lock.json')['cfg']
    n=len(cfg['seeds'])
    links=read(results/'link/links.json')
    units={v['unit'] for v in links}
    expected={'b1':16*n,'b2':13*n,'link':len(units),'link_projection':len(units),
              'projection':len(frozen.SPEC['given'])*6}
    assert all(meta['counts'][k]==v for k,v in expected.items())
    assert len(links)==18*n and meta['counts']['origins']==len(links)
    assert meta['seeds']==cfg['seeds']
    # Per seed, B1: 16*2. B2: 39 final readers plus 13 references.
    # Each unique link has one projected control and four readers on a learned encoder.
    assert len(records)==len(frozen.BITS)*(expected['projection']+84*n+5*len(units))
    assert {r['source'] for r in records if r['group']=='link'}==units
    assert {r['source'] for r in records if r['group']=='link_projection'}==units
    for group in ('b1','b2'):
        assert {r['source'] for r in records if r['group']==group}=={j['id'] for j in read(results/group/'lock.json')['jobs']}
    X=u.data.read_arrays(results/'b2/inputs.npz')['test']
    assert u.data.signature(X)==meta['test_hash']
    values={s:(1.02+.02*(u.core.task(s)@X)).numpy() for s in (1,3)}
    with np.load(folder/'query_maxima.npz',allow_pickle=False) as D:
        errs,ids,oracle=[D[k] for k in ('worst_relative','worst_input','oracle_relative')]
    assert errs.shape==ids.shape==oracle.shape==(len(records),21,5)
    assert np.isfinite(errs).all() and (oracle>=0).all() and (errs+1.e-13>=oracle).all()
    assert ids.min()>=0 and ids.max()<len(X)
    observed=defaultdict(list)
    hashes={}
    profiles={}
    with (folder/'packet_samples.jsonl').open() as samples:
        for i,(r,line) in enumerate(zip(records,samples,strict=True)):
            example=json.loads(line)
            assert int(r['index'])==i==example['index']
            key=r['setup_sha256']
            if key not in profiles:
                data=(folder/'profiles'/(key+'.json')).read_bytes()
                profiles[key]=(data,json.loads(data))
            data,p=profiles[key]
            nodes,w,b,size=shape(r,data)
            assert (nodes,w,b)==(21,p['width'],int(r['bits_per_component']))
            assert len(p['roles'])==21 and r['s']==str(p['s']) and int(r['graphs'])==len(X)
            case=(r['group'],r['source'],r['s'],w,r['reader'])
            observed[case].append(b)
            source=(r['group'],r['source'],r['s'],w,b)
            assert hashes.setdefault(source,r['packet_sha256'])==r['packet_sha256']
            frame=bytes.fromhex(example['frame_hex'])
            assert len(frame)==size and independent_read(frame,nodes,w,b)==example['blocks']
            assert example['block_bit_offsets']==[j*w*b for j in range(21)]
            idx,v,j=map(int,(r['worst_input'],r['row'],r['coordinate']))
            assert example['row']==idx==ids[i,v,j] and errs[i,v,j]==errs[i].max()
            assert float(r['panel_pct'])==100*errs[i].max() and (r['panel_pass']=='True')==(errs[i].max()<=.01)
            assert float(r['true'])==values[p['s']][idx,v,j]
            assert float(r['oracle_pct'])==100*oracle[i].max()
            replay_single(r,p,example['blocks'])
    assert all(series==frozen.BITS for series in observed.values())
    assert len(table(folder/'minima.csv'))==len(observed)
    assert check_pairs(folder/'paired_budgets.csv')==48
    return dict(cases=len(records),series=len(observed),raw_score_replays=meta['counts']['raw_score_crosschecks'],
                unique_handoffs=len(units),validated_worst_packets=len(records))

if __name__=='__main__':
    assert __debug__
    args=argparse.ArgumentParser()
    args.add_argument('--results',type=Path,required=True)
    args.add_argument('--out',type=Path,required=True)
    o=args.parse_args()
    print(json.dumps(dict(passed=True,finite=finite_checks(o.out/'finite'),
                          frozen=frozen_checks(o.out/'frozen',o.results)),indent=2))
