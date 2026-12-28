"""Independent integer audit of E1/E2. Reads result tables, never imports an experiment module."""
from pathlib import Path
import csv, json, math
from fractions import Fraction as Q
from itertools import product, combinations, permutations
from collections import Counter, defaultdict
from functools import lru_cache
from statistics import median

BASE = Path(__file__).resolve().parent
RAW = BASE / "data"
import tempfile
_scratch = tempfile.TemporaryDirectory(prefix="two-graphs-")
OUT = Path(_scratch.name)
EDGES = {'P3':[(0,1),(0,2)], 'K3':[(0,1),(0,2),(1,2)],
         'K33':[(i,j) for i in (0,3,4) for j in (1,2,5)],
         'prism':[(0,1),(0,2),(1,2),(3,4),(3,5),(4,5),(0,3),(1,4),(2,5)],
         'triangle_leaves':[(0,1),(0,2),(1,2),(0,3),(0,4)]}
for n in (4,5,7):
    EDGES['C'+str(n)] = [(i,i+1) for i in range(n-1)]+[(0,n-1)]
def rows(stage,name):
    with (RAW/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))
def write(filename, records):
    with (OUT/filename).open('w', newline='') as stream:
        w=csv.DictWriter(stream, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

def ff(m,j):
    return math.prod(range(m-j+1,m+1)) if j<=m else 0

@lru_cache(None)
def stirling(r,k):
    if not r or k>r or k<1:
        return int(r==k==0)
    return k*stirling(r-1,k)+stirling(r-1,k-1)

@lru_cache(None)
def local(law,m,d,needs_return):
    """Occupancy identities. Z_s = sum N_i^s. Everything scaled by sum(law)^m."""
    total=sum(law); scale=total**m
    S=[sum(x**i for x in law) for i in range(m+1)]
    F=[ff(m,i)*total**(m-i) for i in range(m+1)]
    @lru_cache(None)
    def z(r):
        return sum(stirling(r,i)*F[i]*S[i] for i in range(1,min(m,r)+1))
    def zz(r,s):
        # Diagonal term and distinct cells of a multinomial.
        return z(r+s)+sum(stirling(r,i)*stirling(s,j)*F[i+j]*(S[i]*S[j]-S[i+j])
            for i in range(1,min(m-1,r)+1) for j in range(1,min(m-i,s)+1))
    def div(x,k):
        if k>m:return 0
        a,b=divmod(x,ff(m,k)); assert b==0 and a>=0
        return a
    linked=z(d+2)-z(d+1)
    # 0 no condition, 1 equality, 2 degree, 3 linked equality, 4 disjoint equality, 5 return.
    return (scale,div(z(2)-m*scale,2),div(z(d+1),1), div(linked,2),
            div(zz(d+1,2)-m*z(d+1)-2*linked,3) if m>=3 else 0,
            div(zz(d+1,d+1)-z(2*d+1),2) if needs_return and m>=2 else 0)

@lru_cache(None)
def plans(graph):
    edges=EDGES[graph]
    n=max(max(e) for e in edges)+1
    index={a:i for i,e in enumerate(edges) for a in (e,e[::-1])}
    patterns=Counter()
    # All five set partitions of three positions. Equality of event IDs requires
    # identical underlying edges. Different IDs on an edge use a falling factorial.
    for a,b,c,h in product(range(n),repeat=4):
        walk=((a,b),(b,c),(c,h))
        if any(e not in index for e in walk):continue
        e=tuple(index[k] for k in walk)
        for trip in ((0,0,0),(0,0,1),(0,1,0),(0,1,1),(0,1,2)):
            if any(trip[i]==trip[j] and e[i]!=e[j] for i,j in combinations(range(3),2)):continue
            counts=Counter(i for i,j in set(zip(e,trip)))
            kinds=[0]*n
            if a==h:kinds[a]=5
            else:kinds[a]=kinds[h]=2
            for v,k,l in [(b,0,1),(c,1,2)]:
                if trip[k]==trip[l]:continue
                if v not in (a,h):kinds[v]=1
                elif trip[0 if v==a else 2] in (trip[k],trip[l]):kinds[v]=3
                else:kinds[v]=4
            patterns[tuple(kinds),tuple(sorted(counts.items()))]+=1
    return n,tuple(patterns.items()),any(5 in ks for ks,cs in patterns)

def degree_terms(graph,w):
    n,patterns,ret=plans(graph)
    deg=[0]*n
    for (i,j),m in zip(EDGES[graph],w):
        deg[i]+=m;deg[j]+=m
    terms=Counter()
    for (ks,cs),count in patterns:
        t=count*math.prod(ff(w[i],j) for i,j in cs)
        if t:terms[ks]+=t
    return deg,terms,ret

def expectation(laws,deg,terms,ret,d):
    vals=[local(p,m,d,ret) for p,m in zip(laws,deg)]
    return Q(sum(c*math.prod(y[k] for y,k in zip(vals,key)) for key,c in terms.items()),
             math.prod(y[0] for y in vals))

X=list(product(range(4),repeat=3))
def e1_row(graph,w,laws,d):
    deg,terms,ret=degree_terms(graph,w)
    # The 64 entries share a common denominator.
    u,v,z=[list(zip(*(local(p,m,d,ret) for p in laws))) for m in deg]
    ans=[0]*64
    for (a,b,c),k in terms.items():
        t=0
        for x in u[a]:
            for y in v[b]:
                h=k*x*y
                for r in z[c]:
                    ans[t]+=h*r
                    t+=1
    return ans

def ratio_test(values,ids,ratio):
    low=min(values[i]for i in ids); high=max(values[i] for i in ids)
    val=high*ratio.denominator-low*ratio.numerator
    return (val>0)-(val<0)
def rat(d):
    return Q(d['ratio_exact'])
def e1():
    allrows=rows('e1','minimax')
    lookup={(x['graph'],int(x['d']),int(x['amplitude']),x['mode'],int(x['bits'])):x for x in allrows}
    assert len(lookup)==len(allrows)==120
    binary=[(0,)+k for k in product(range(2),repeat=3)]
    # A lower certificate against every independent triple of one-bit partitions
    # suffices for all three sharing conventions. Keep all strictly better candidates
    # until a legal query rules each out.
    cells=[]
    for maps in product(binary,repeat=3):
        groups=defaultdict(list)
        for i,x in enumerate(X):
            groups[tuple(mp[k] for mp,k in zip(maps,x))].append(i)
        cells.append([v for v in groups.values() if len(v)>1])
    upper=[[]for _ in range(8)]
    for i,(x,y,z) in enumerate(X):upper[4*(x//2)+2*(y//2)+z//2].append(i)
    results=[]
    for graph,d,a in product(('P3','K3'),(8,16),(1,3,10,30)):
        laws=[tuple(400+a*x for x in (4*s,-2*s,-2*s,3*t,-t,-t,-t))+(400,)*(2*d-6)
              for s,t in product((-1,1),repeat=2)]
        assert len(set(map(sum,laws)))==1
        modes=['shared','independent']+(['center_leaf']if graph=='P3'else [])
        data=[lookup[graph,d,a,mode,b] for mode in modes for b in range(3)]
        r0,r1=map(rat,data[:2])
        for row in data:
            b=int(row['bits'])
            assert rat(row)==(r0,r1,Q(1))[b] and Q(row['error_exact'])==(rat(row)-1)/(rat(row)+1)
            assert math.isclose(float(row['error']),float(Q(row['error_exact'])),rel_tol=1e-14)
            codes=json.loads(row['partitions'])
            assert codes==[([0,0,0,0],[0,0,1,1],[0,1,2,3])[b]]*3
        witness=tuple(json.loads(data[1]['witness_counts']))
        nq=0
        num_edges=len(EDGES[graph])
        counts=[tuple(x-y for x,y in zip(key,(0,)+key)) for key in combinations(range(1,2*d+3),num_edges)]
        allowed=set(counts)
        assert len(allowed)==math.comb(2*d+2,num_edges)
        assert all(tuple(json.loads(row['witness_counts'])) in allowed for row in data)
        preferred=list(dict.fromkeys(permutations(witness)))
        alive=list(range(len(cells)))
        for w in preferred+[w for w in counts if w not in preferred]:
            nq+=1
            v=e1_row(graph,w,laws,d)
            assert min(v)>0 and max(v)*r0.denominator<=min(v)*r0.numerator
            assert all(ratio_test(v,c,r1)<=0 for c in upper)
            if alive:
                alive=[j for j in alive if all(ratio_test(v,c,r1)<0 for c in cells[j])]
                if not alive: last=nq
            for row in data:
                if w!=tuple(json.loads(row['witness_counts'])):continue
                lo,hi=[tuple(json.loads(row[k])) for k in ['witness_low','witness_high']]
                assert Q(v[X.index(hi)],v[X.index(lo)])==rat(row)
                assert all(code[i]==code[j] for i,j,code in zip(lo,hi,json.loads(row['partitions'])))
        assert not alive and nq==int(data[0]['queries'])
        errors=[Q(x['error_exact']) for x in data[:3]]
        result=dict(graph=graph,d=d,amplitude=a,counts=nq,triples_evaluated=64*nq,
                    zero_bit_error_pct=100*float(errors[0]),one_bit_error_pct=100*float(errors[1]),
                    one_bit_common_feasible_code="0 0 1 1",one_bit_lower_partitions=len(cells),
                    queries_for_lower_certificate=last)
        for t in ['0.005','0.01','0.02','0.05']:
            result['bits_at_'+t]=next(b for b,x in enumerate(errors) if x<=Q(t))
        results.append(result)
        print('E1',graph,d,a,nq,'counts, lower certificate used',last,flush=True)
    lookup2={(x['graph'],x['d'],x['amplitude']): x for x in results}
    actual=rows('e1','min_bits')
    assert len({(row['graph'],row['d'],row['amplitude'],row['mode'],row['tolerance']) for row in actual})==len(actual)==160
    for row in actual:
        r=lookup2[row['graph'],int(row['d']),int(row['amplitude'])]
        assert int(row['min_bits'])==r['bits_at_'+row['tolerance']]
    write('e1_exact.csv',results)
    print('E1 total answers',sum(s['triples_evaluated']for s in results),flush=True)

def e2():
    pm=(1,2,4,7,8,11,13,14)
    pp=(0,3,5,6,9,10,12,15)
    assert all(sum(k**j for k in pm)==sum(k**j for k in pp) for j in range(4))
    original=rows('e2','ratios')
    keys=set()
    by_key={}
    cases=defaultdict(list)
    for row in original:
        graph=row['graph'];d,x,y=map(int,(row['d'],row['w1'],row['w2']))
        change,bg=row['change'],row['background']
        w=(x,y)+(1,)*(len(EDGES[graph])-2)
        assert list(w)==json.loads(row['counts']) and sum(w)<=2*d+2
        deg,terms,ret=degree_terms(graph,w)
        assert deg==json.loads(row['degrees'])
        tail=((1,) if bg=='point' else (1,2,3),)*(len(deg)-2)
        before=expectation((pm,pm)+tail,deg,terms,ret,d)
        after=expectation((pm if change=='one'else pp,pp)+tail,deg,terms,ret,d)
        R=after/before; E=abs(R-1)/(R+1)
        assert R==Q(row['ratio_exact']) and E==Q(row['error_exact'])
        assert float(R)==float(row['ratio']) and float(E)==float(row['error'])
        assert int(row['obstruction_1pct'])==(E>Q(1,100))
        key=(graph,d,x,y,change,bg)
        assert key not in keys
        keys.add(key);by_key[key]=(E,deg,R)
        cases[graph,d,change,bg].append(E)
    assert keys=={(g,d,x,y,ch,bg) for g,d,x,y,ch,bg in product(EDGES,(10,20,40,80),
        (1,2,4,7,10),(1,2,4,7,10),('one','both'),('point','mixed')) if x+y+len(EDGES[g])-2<=2*d+2}
    rsummary=rows('e2','summary')
    assert len(rsummary)==len(cases)
    for r in rsummary:
        L=cases[r['graph'],int(r['d']),r['change'],r['background']]
        assert len(L)==int(r['valid_queries'])
        count=sum(x>Q(1,100) for x in L)
        assert count==int(r['obstructions']) and count/len(L)==float(r['obstruction_fraction'])
        assert float(max(L))==float(r['max_pair_error'])
    pairs=rows('e2','matched')
    paired=defaultdict(list)
    inspected=set()
    for r in pairs:
        d,x,y=map(int,(r['d'],r['w1'],r['w2']))
        k=d,x,y,r['change'],r['background']
        assert k not in inspected;inspected.add(k)
        for g in ('K33','prism'):
            e,degs,R=by_key[(g,)+k]
            assert e>0 or R==1
            assert degs==json.loads(r['degrees']) and float(e)==float(r['error_'+g])
            assert float(R)==float(r['ratio_'+g]) and int(r['obstruction_'+g])==(e>Q(1,100))
        a,b=(by_key[(g,)+k][0]for g in ('K33','prism'))
        paired[d,r['change'],r['background']].append((a,b,x,y))
    assert inspected=={k[1:] for k in keys if k[0]=='K33'}=={k[1:] for k in keys if k[0]=='prism'}
    rs=[]
    for (d,ch,bg),data in sorted(paired.items()):
        arr=[(a,b)for a,b,x,y in data]
        status=Counter((a>Q(1,100),b>Q(1,100))for a,b in arr)
        rs.append(dict(d=d,change=ch,background=bg,N=len(data),K33_only=status[1,0],
                   prism_only=status[0,1],both=status[1,1],neither=status[0,0],
                   K33_error_gt=sum(a>b for a,b in arr),equal=sum(a==b for a,b in arr),
                   K33_error_lt=sum(a<b for a,b in arr),
                   median_delta_pp=100*float(median([a-b for a,b in arr])),
                   max_K33_pct=100*float(max(a for a,b in arr)),
                   max_prism_pct=100*float(max(b for a,b in arr))))
    write('e2_paired_exact.csv',rs)
    print('E2 verified',len(keys),'exact ratios and',len(pairs),'matched cases',flush=True)
if __name__=='__main__':
    if not __debug__: raise RuntimeError('Enable assertions')
    e2()
    e1()
