"""E8c finite probes. All scores use exact integer ratios. No learning or model selection."""
import argparse
from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement, product
from math import prod
from pathlib import Path
from time import monotonic
import csv
import json
import sys
import numpy as np

import verify_z1 as path
import wire
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'E8a'),str(ROOT/'S')]
import verify_e8a as fg
import matrix
SPEC=json.loads((ROOT/'E8c/protocol.json').read_text())
LAWS=tuple(tuple(row) for row in SPEC['laws_over_200'])
assert LAWS==fg.BASE==tuple(path.LAWS.values())

def queries(m,d):
    for changes in range(2*d+3-m):
        for ids in combinations_with_replacement(range(m),changes):
            yield tuple(1+ids.count(i) for i in range(m))

def population(n,k):
    if n<=5:
        return list(product(range(k),repeat=n))
    rows=[]
    for r in (0,1,2):
        for positions in combinations(range(n),r):
            for values in product(range(1,k),repeat=r):
                x=[0]*n
                for i,v in zip(positions,values): x[i]=v
                rows.append(tuple(x))
    return rows

def events(edges,q):
    return tuple((u,v,t) for (u,v),t in zip(edges,q))

def direct(xs,d,edges,q):
    """Known event formula. Return numerators with common denominator 200^(2 sum q)."""
    degrees,terms=fg.terms(len(xs[0]),events(edges,q))
    if len(degrees)<=5:
        coeff=[]
        for (_,which),count in terms.items():
            factor=count
            nontrivial=[]
            for i,(m,k) in enumerate(zip(degrees,which)):
                if k=='one':factor*=200**m
                else:nontrivial.append((i,[fg.local(law,m,d,k) for law in LAWS]))
            coeff.append((factor,nontrivial))
        return [sum(factor*prod(vals[x[i]] for i,vals in items) for factor,items in coeff) for x in xs]
    # Exact expansion around A. The declared panel and representative reconstructions
    # differ from A in at most two positions. Terms of order three or higher vanish.
    zero=0
    delta=defaultdict(int)
    second=defaultdict(int)
    for (_,which),count in terms.items():
        base=count
        items=[]
        for i,(m,k) in enumerate(zip(degrees,which)):
            if k=='one':base*=200**m
            else:
                v=tuple(fg.local(law,m,d,k) for law in LAWS)
                base*=v[0]
                items.append((i,v))
        zero+=base
        for i,a in items:
            for x in range(1,4):
                delta[i,x]+=base//a[0]*(a[x]-a[0])
        for (i,a),(j,b) in combinations(items,2):
            coef=base//(a[0]*b[0])
            for x,y in product(range(1,4),repeat=2):
                second[(i,x),(j,y)]+=coef*(a[x]-a[0])*(b[y]-b[0])
    vals=[]
    for row in xs:
        change=[(i,x) for i,x in enumerate(row) if x]
        assert len(change)<=2
        vals.append(zero+sum(delta[s] for s in change)+(second[tuple(change)] if len(change)==2 else 0))
    return vals

def is_large(n):
    return n==21

def controls(graph,letters):
    if graph=='P3':
        for key,roles in path.ROLES.items():
            yield key,list(roles),None,None
    elif graph=='star5':
        for key,roles in fg.structural_roles().items():
            yield key,list(roles),None,None
    else:
        g,_=matrix.tree(graph[-1])
        for key,t in [('shared',[0]*21),('degree',[len(row)-1 for row in g]),('independent',list(range(21)))]:
            yield key,t,None,None
        refs=matrix.controls(graph[-1])
        for depth,budget in product((2,3,4),(3,4,5)):
            level=2 if depth==3 and budget<5 else depth
            yield f'L{depth}K{budget}',list(refs[level]),depth,budget

def assignment(graph,key,letters,roles,bits,positive,star):
    k=len(letters)
    if bits in (0,2):
        return [list(range(k)) if bits==2 else [0]*k for _ in roles]
    if graph=='P3':
        rows=positive['catalogs'][letters]['one_bit'][key]['optimal_maps']
    elif graph=='star5':
        if k==4:
            rows=['0001']*5
        else:
            isolated=star['results'][key]['isolated_at_each_node']
            return [[int(c==t) for c in letters] for t in isolated]
    else:
        modes=SPEC['finite_binary']['role_splits_ABCE']
        rows=[modes[r%len(modes)] for r in roles]
    return [list(map(int,row)) for row in rows]

def lookup_map(xs,maps):
    return np.column_stack([np.asarray(table,dtype=np.uint16)[xs[:,i]] for i,table in enumerate(maps)])

def classes(values):
    result=defaultdict(list)
    for i,key in enumerate(values):
        result[tuple(map(int,key))].append(i)
    return result

def best_cell(row,groups):
    low=high=1
    at=(0,0)
    for group in groups:
        if len(group)==1:continue
        a=min(group,key=row.__getitem__)
        b=max(group,key=row.__getitem__)
        if row[b]*low>row[a]*high:
            low,high,at=row[a],row[b],(a,b)
    return F(high-low,high+low),at

def harmonic_book(view,truth):
    # The public table uses only the declared finite catalog. Send its actual
    # serialized rational entries once and account for all setup bytes.
    keys=sorted(view)
    table=[]
    for row in truth:
        replies=[]
        for key in keys:
            ys=[row[i] for i in view[key]]
            lo,hi=min(ys),max(ys)
            replies.append([2*lo*hi,lo+hi])
        table.append(replies)
    return dict(keys=keys,answers=table)

def public_receiver(blob,setup):
    cfg=json.loads(setup)
    codes=wire.receive(blob,len(cfg['roles']),1,cfg['bits'])[:,:,0]
    groups=classes(codes)
    if cfg['kind']=='book':
        f=cfg['book']
        order=[tuple(k) for k in f['keys']]
        assert set(order)==set(groups)
        def query(q):
            return [(groups[k],v) for k,v in zip(order,f['answers'][cfg['queries'].index(list(q))])]
    else:
        keys=sorted(groups)
        examples=[tuple(mapping.index(s) for mapping,s in zip(cfg['local_codes'],key)) for key in keys]
        def query(q):
            y=direct(examples,cfg['d'],cfg['edges'],q)
            return [(groups[k],(v,1)) for k,v in zip(keys,y)]
    return query,codes

def released_error(pred,row):
    num,den,index=0,1,0
    for ids,(p,q) in pred:
        for i in ids:
            e=abs(p-q*row[i])
            if e*den>num*q*row[i]:
                num,den,index=e,q*row[i],i
    return F(num,den),index

def certificate(inputs,truth,Q):
    """Search all single-position pairs. A witnessed K4 is independent of the role assignment."""
    for j in range(21):
        ids=[]
        for x in range(4):
            z=[0]*21
            z[j]=x
            ids.append(inputs.index(tuple(z)))
        found=[]
        for a,b in combinations(range(4),2):
            i,l=ids[a],ids[b]
            for q,row in zip(Q,truth):
                if 100*abs(row[i]-row[l])>row[i]+row[l]:
                    found.append(dict(left=i,right=l,u=a,v=b,W=q,lo=min(row[i],row[l]),hi=max(row[i],row[l]),
                                      error=str(F(abs(row[i]-row[l]),row[i]+row[l]))))
                    break
        if len(found)==6:
            return dict(vertex=j,pairs=found,minimum_symbols=4,minimum_bits=2,
                        lower='Every two laws at this fixed sender conflict on a common-context request.',
                        upper='Transmit the law index. The receiver reconstructs every law for any tuple and applies the known conditional expectation.')
    raise ArithmeticError('Did not reproduce the specified single-site K4 calibration')

def measurement(out,graph,letters,edges,xs,Q,d,truth,name,roles,bits,maps,cache):
    n=len(roles)
    key=(bits,tuple(map(tuple,maps)))
    start=monotonic()
    cfg=dict(graph=graph,d=d,alphabet=letters,edges=edges,laws=LAWS[:len(letters)],roles=roles,
             bits=bits,local_codes=maps,kind='book' if n<=5 and bits<2 else 'analytic')
    raw=np.asarray(xs,dtype=np.int16)
    if cfg['kind']=='book':
        cfg.update(queries=Q,book=harmonic_book(classes(lookup_map(raw,maps)),truth))
    setup=wire.save_profile(out,cfg)
    prep=monotonic()-start
    # Freeze setup before creating the payload, then bind queries to the serialized payload only.
    saved=json.loads(setup)
    codes=lookup_map(raw,saved['local_codes'])
    blob=wire.send(codes[:,:,None],bits)
    cost=wire.cost(blob,len(xs),n,1,bits,setup)
    packet=out/'packets'/(cost['packet_sha256']+'.bin')
    if not packet.exists():
        with packet.open('xb') as f:f.write(blob)
    assert packet.read_bytes()==blob
    query,decoded=public_receiver(packet.read_bytes(),setup)
    assert np.array_equal(codes,decoded)
    groups=classes(decoded)
    # Reuse arithmetic only when every sender map is identical. Packets are checked afresh.
    if key not in cache:
        rows=[]
        for i,(q,row) in enumerate(zip(Q,truth)):
            optimal,(a,b)=best_cell(row,groups.values())
            pred=query(q)
            err,worst=released_error(pred,row)
            assert err>=optimal and (bits<2 or err==0)
            rows.append(dict(index=i,cell_error=str(optimal),fixed_error=str(err),lo_input=a,hi_input=b,
                             worst_input=worst,request=','.join(map(str,q))))
        cache[key]=rows,cost['packet_sha256']
    rows,old_hash=cache[key]
    assert old_hash==wire.digest(blob)
    worst=max(rows,key=lambda r:F(r['fixed_error']))
    oracle=max(rows,key=lambda r:F(r['cell_error']))
    opt=F(oracle['cell_error'])
    err=F(worst['fixed_error'])
    k=graph+'_'+letters+'_'+name+'_b'+str(bits)
    receipt=dict(case=k,control=name,graph=graph,alphabet=letters,d=d,queries=len(Q),
                 domain='all' if not is_large(n) else 'at_most_two_changes_from_all_A',
                 distinct_packets=len(groups),oracle_error=str(opt),fixed_error=str(err),
                 fixed_pct=float(100*err),passes=err<=F(1,100),precompute_seconds=prep,
                 worst_query=worst['index'],worst_input=worst['worst_input'],
                 public_reader=cfg['kind'],**cost)
    example=dict(case=k,setup=cost['setup_sha256'],worst=worst,oracle_worst=oracle,
                 input=xs[worst['worst_input']],sample=wire.sample(blob,worst['worst_input'],cost))
    return receipt,example,rows

def write_table(path,items):
    with path.open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(items)

def run(out):
    assert __debug__
    out.mkdir(parents=True,exist_ok=False)
    (out/'packets').mkdir()
    start=monotonic()
    positive=path.verify()
    timings={'path_construction_seconds':monotonic()-start,'catalogs':{}}
    start=monotonic()
    star=fg.verify()
    timings['star_construction_seconds']=monotonic()-start
    records,samples,queries_out,panels,proofs,comparisons=[],[],[],{}, {},[]
    for graph,config in SPEC['finite'].items():
        if graph=='P3':edges=[(0,1),(0,2)]
        elif graph=='star5':edges=fg.EDGES
        else:
            g,_=matrix.tree(graph[-1])
            edges=sorted((u,v) for u,row in enumerate(g) for v in row if u<v)
        n=len(edges)+1
        d=config['d']
        Q=list(queries(len(edges),d))
        assert len(Q)==len(set(Q))==config['counts']
        for letters in config['catalogs']:
            tag=graph+'_'+letters
            xs=population(n,len(letters))
            assert len(xs)==len(set(xs))==(1954 if n==21 else len(letters)**n)
            start=monotonic()
            truth=[direct(xs,d,edges,q) for q in Q]
            timings['catalogs'][tag]={'public_truth_seconds':monotonic()-start,
                                      'reference_scalars':len(xs)*len(Q)}
            for q,row in zip(Q,truth):
                assert min(row)>0
                for i in (0,len(xs)//2,len(xs)-1):
                    val=fg.calc(tuple(LAWS[x] for x in xs[i]),d,events(edges,q))[0]
                    assert val*200**(2*sum(q))==row[i]
            panels[tag]=dict(edges=edges,queries=Q,inputs=xs)
            if n==21:proofs[tag]=certificate(xs,truth,Q)
            cache={}
            passing={}
            for name,roles,L,K in controls(graph,letters):
                batch=[]
                for bits in SPEC['fixed_bits']:
                    maps=assignment(graph,name,letters,roles,bits,positive,star)
                    assert len(set(zip(roles,map(tuple,maps))))==len(set(roles))
                    rec,example,rows=measurement(out,graph,letters,edges,xs,Q,d,truth,name,roles,bits,maps,cache)
                    if graph=='P3' and bits==1:
                        assert F(rec['fixed_error'])==F(positive['catalogs'][letters]['one_bit'][name]['relative_error_exact'])
                    if graph=='star5' and letters=='ABC' and bits==1:
                        assert F(rec['fixed_error'])==F(star['results'][name]['one_bit_ABC_max_relative_exact'])
                    rec.update(L=L,K=K)
                    batch.append(rec)
                    records.append(rec)
                    samples.append(example)
                    queries_out.extend(dict(case=rec['case'],**r) for r in rows)
                best=min((r for r in batch if r['passes']),key=lambda r:r['bits_per_block'])
                assert best['bits_per_block']==(1 if tag=='P3_ABC' and name!='shared' else 2)
                passing[name]=best
            def compare(a,b):
                x,y=passing[a],passing[b]
                def diff(key):return x[key]-y[key]
                return dict(graph=graph,alphabet=letters,left=a,right=b,
                            left_bits=x['bits_per_block'],right_bits=y['bits_per_block'],
                            saved_bits_per_block=diff('bits_per_block'),saved_bytes_per_graph=diff('bytes_per_graph'),
                            saved_batch_bytes_with_setup=diff('total_bytes'))
            if n==21:
                comparisons.extend(compare('L2K'+str(k),'L3K'+str(k)) for k in (3,4,5))
            elif n==3:comparisons.append(compare('shared','center'))
            else:comparisons.append(compare('L0','L1'))
            print(tag,len(xs),len(Q),len(passing),'controls',flush=True)
    write_table(out/'costs.csv',records)
    write_table(out/'query_errors.csv',queries_out)
    write_table(out/'paired_budgets.csv',comparisons)
    for name,body in [('panels',panels),('samples',samples),('single_site_certificates',proofs),('precompute',timings),
                      ('summary',dict(cases=len(records),query_rows=len(queries_out),comparisons=comparisons))]:
        (out/(name+'.json')).write_bytes(wire.public(body)+b'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args().out)
