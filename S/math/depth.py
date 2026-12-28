"""Depth, interval clustering and the marginal constant. Standard library, Python >= 3.9."""
import sys, re
from pathlib import Path
from itertools import combinations, product, combinations_with_replacement
from functools import lru_cache
from fractions import Fraction as F
from math import comb, factorial
from collections import Counter, deque

if not __debug__:
    raise RuntimeError("Enable assertions")
here = Path(__file__).resolve().parent
source=here / 'witnesses.tex'
if len(sys.argv)==2:
    source=Path(sys.argv[1])
    assert source.read_bytes()==(here/'witnesses.tex').read_bytes(), 'Spine data mismatch.'
doc = source.read_text(encoding='utf-8')
def field(label):
    name = {'A':'SpineA','B':'SpineB','A2':'RolesA','B2':'RolesB',
            'AB3':'RolesThird','C':'SpineC'}[label]
    found = re.findall(r'\\newcommand\{\\'+name+r'\}\{([0-9]+)\}',doc)
    assert len(found)==1
    return tuple(map(int,found[0]))

period = (2,3,2,3,4,3,4,2,4)
trees = {x:field(x) for x in ('A','B')}
for tag, start in (('A',2),('B',7)):
    assert trees[tag] == (period*2)[start:start+10], (tag, trees[tag])
c2row = dict(A=field('A2'), B=field('B2'))
c3row = field('AB3')

def pair(i,j):
    return (min(i,j),max(i,j))

def tree(w):
    a = [set() for x in w]
    def link(i,j):
        a[i].add(j)
        a[j].add(i)
    for i in range(1,len(w)):
        link(i-1,i)
    for i,d in enumerate(w):
        assert len(a[i]) <= d
        while len(a[i]) < d:
            a.append(set())
            link(i,len(a)-1)
    return a

def bfs(a,i):
    dist = {i:0}
    q = deque([i])
    while q:
        u = q.popleft()
        for v in a[u]:
            if v not in dist:
                dist[v] = dist[u]+1
                q.append(v)
    return dist

def cross(a):
    d = list(map(len,a))
    V = range(len(a))
    # Exact three-step walks, without assuming that G is a tree.
    W = {pair(i,l) for i in V for j in a[i] for k in a[j] for l in a[k]}
    H = {(i,j) for i,j in W if max(d[i],d[j])>1}
    return W,H

def canon(items):
    table = {}
    return tuple(table.setdefault(i,len(table)) for i in items)

def partitions(a,times=5):
    # Independent comparison of multiset refinement and rooted tree balls.
    V = range(len(a))
    @lru_cache(None)
    def ball(i,p,t):
        if t == 0:
            return ()
        return tuple(sorted(ball(j,i,t-1) for j in a[i] if j != p))
    c = (0,)*len(a)
    for L in range(times):
        assert c == canon(ball(i,-1,L) for i in V)
        yield c
        c = canon((c[i],tuple(sorted(c[j] for j in a[i]))) for i in V)

def image(E,c):
    return {pair(c[i],c[j]) for i,j in E}

def same_class(c,r):
    return len(set(zip(c,r)))==len(set(c))

def witness(E,c,indices):
    nodes = [c[i] for i in indices]
    assert len(nodes)==len(set(nodes))
    assert all(pair(x,y) in E for x,y in zip(nodes,nodes[1:]+nodes[:1]))

def endpoint_info(a,X,Y):
    W,H = cross(a)
    d = list(map(len,a))
    M = max(d[i]*d[j] for i,j in W)
    def info(Z):
        return tuple(sorted((d[j],max(d[i] for i in range(len(a)) if pair(i,j) in W))
                            for j in Z))
    return M, info(X), info(Y)

def piercing(D,t):
    # Intervals [a,t/b]. Select the earliest finishing interval's right endpoint.
    out = []
    for a,b in sorted(D,key=lambda x:-x[1]):
        if a*b>t:
            return ()
        if not out or a>out[-1]:
            out.append(F(t,b))
    for a,b in D:
        u = min(j for j in out if j>=a)
        assert u*b<=t
    return tuple(out)

@lru_cache(None)
def budget_check(D):
    # Grouping by unrestricted subsets, including splitting equal degrees.
    M = max(a*b for a,b in D)
    n = len(D)
    price = [0]*(1<<n)
    for mask in range(1,1<<n):
        chosen = [D[i] for i in range(n) if mask>>i & 1]
        price[mask] = max(a for a,b in chosen)*max(b for a,b in chosen)
    @lru_cache(None)
    def solve(mask,r):
        if r==1 or not mask:
            return price[mask]
        root = mask & -mask
        sub = free = mask ^ root
        ans = price[mask]
        while True:
            ans = min(ans,max(price[mask^sub],solve(sub,r-1)))
            if not sub:
                return ans
            sub = (sub-1)&free
    values = sorted({a*b for a,_ in D for _,b in D if a*b>=M})
    hits = {t:len(piercing(D,t)) for t in values}
    out = []
    for r in range(1,n+1):
        value = min(t for t in values if hits[t]<=r)
        assert value==solve((1<<n)-1,r)
        out.append(value)
        if value==M:
            break
    assert len(out)==len(piercing(D,M))
    return tuple(out)


def verify_tree(tag,w):
    a = tree(w)
    V = range(len(a))
    d = list(map(len,a))
    W,H = cross(a)
    D = [bfs(a,i) for i in V]
    assert all(len(u)==len(a) for u in D)
    assert W=={(i,j) for i,j in combinations(V,2) if D[i][j] in (1,3)}
    X = {i for i in V if D[0][i]%2==0}
    Y = set(V)-X
    M,Ix,Iy = endpoint_info(a,X,Y)
    delta = max(d[i] for i in X),max(d[i] for i in Y)
    part = list(partitions(a))
    qs = [image(H,c) for c in part]
    counts = [(len(set(c)),len(q),sum(i==j for i,j in q)) for c,q in zip(part,qs)]
    print(tag, 'N,E,H',len(a),sum(d)//2,len(H),'M,delta',M,delta,'Q',counts)
    assert (len(a),sum(d)//2,len(H),M,delta)==(
        (21,20,45,12,(4,3)) if tag=='A' else (21,20,43,12,(4,4)))
    assert counts==[(1,1,1),(4,6,0),(12,29,0),(17,36,0),(18,36,0)]
    parent = {v:next(iter(a[v])) for v in range(10,len(a))}
    sides = tuple(int(i in Y) for i in V)
    assert [same_class(c,sides) for c in part]==[False]*4+[True]
    assert part[2][0]==part[2][9] and len(set(part[2][:10]))==9
    assert len(set(part[3][:10]))==10
    assert {pair(parent[i],parent[j]) for i,j in combinations(parent,2)
            if part[3][i]==part[3][j] and parent[i]!=parent[j]}=={(0,9)}
    assert parent[10]==0
    witness(qs[2],part[2],[0,3,6])
    witness(qs[3],part[3],[0,3,6,9,10])
    z2 = c2row[tag]+tuple({2:0,3:2,4:1}[d[i]] for i in parent.values())
    z3 = c3row+tuple(4 if i in (0,9) else c3row[i+1] for i in parent.values())
    for layer,r,k in [(2,z2,3),(3,z3,5)]:
        assert same_class(part[layer],r) and len(r)==21
        assert image(H,r)=={pair(i,(i+1)%k) for i in range(k)}
    split = list(z2)
    split[1:3] = [3,4]
    assert same_class(part[2],split) and len(set(split))==5
    assert all(split[i]!=split[j] for i,j in H)
    budgets = budget_check(Ix),budget_check(Iy)
    print(tag, 'products for grouping X or grouping Y',budgets)
    assert budgets==(((12,),(12,)) if tag=='A' else ((16,12),(16,12)))
    role = tuple(0 if i in X else (4 if d[i]==4 else 3) for i in V)
    assert same_class(part[4],role) and len(set(role))==(2 if tag=='A' else 3)
    for i,j in W:
        if j in X:
            i,j = j,i
        assert i in X and j in Y and d[j]<=role[j] and d[i]*role[j]<=12
    print(tag,'class sizes',dict(Counter(role)))

def finite_checks():
    for g in (3,5):
        sets = [(i,) for i in range(3)] if g==3 else [(i,(i+2)%5) for i in range(5)]
        for m in range(1,16):
            hit = max(min(sum(int(v in sets[j]) for j in y) for v in range(g))
                      for y in combinations_with_replacement(range(g),m))
            assert hit==m*(g-1)//(2*g)
    for k in (3,4,5):
        proper = free = 0
        for z in product(range(k),repeat=5):
            e = {pair(z[i-1],z[i]) for i in range(5)}
            if any(u==v for u,v in e):
                continue
            proper += 1
            if not any(all(p in e for p in combinations(tri,2))
                       for tri in combinations(range(k),3)):
                free += 1
        assert (proper,free)=={3:(30,0),4:(240,0),5:(1020,120)}[k]
    print('covers and role maps OK')


def small_graphs(limit=8):
    totals = Counter()
    for n in range(3,limit+1):
        count = Counter()
        # Fix 0 in X. Every connected bipartite labelled graph has one such split.
        for k in range(1,n):
            X,Y = tuple(range(k)),tuple(range(k,n))
            candidates = tuple(product(X,Y))
            weight = comb(n-1,k-1)
            for m in range(n-1,len(candidates)+1):
                for edges in combinations(candidates,m):
                    a = [set() for _ in range(n)]
                    for i,j in edges:
                        a[i].add(j)
                        a[j].add(i)
                    if len(bfs(a,0))!=n:
                        continue
                    count['all']+=weight
                    M,Ix,Iy = endpoint_info(a,X,Y)
                    bx,by = budget_check(Ix),budget_check(Iy)
                    assert bx[-1]==by[-1]==M
                    if max(map(len,a))<=4:
                        count['low']+=weight
                        H = cross(a)[1]
                        if all(len(a[i])!=len(a[j]) for i,j in H):
                            count['first']+=weight
                            assert min(len(bx),len(by))<=2
                            if bx[0]!=M:
                                count['gap']+=weight
        print(n,tuple(count[z] for z in ('all','low','first','gap')))
        totals.update(count)
        if n==6:
            assert totals['all']==3248
    print('small totals',dict(totals))
    assert (totals['all'],totals['low'],totals['first'])==(2156610,1986272,163032)



def exceptional_tree():
    w = field('C')
    assert w==(4,2,2,2,3,3,2,2,2,2,2,4)
    a = tree(w)
    X = {v for v,i in bfs(a,0).items() if i%2==0}
    M,A,B = endpoint_info(a,X,set(range(len(a)))-X)
    assert (len(a),M)==(20,9)
    assert budget_check(A)==budget_check(B)==(16,12,9)
    phase = tuple(int(v in X) for v in range(len(a)))
    flags = [same_class(c,phase) for c in partitions(a,7)]
    assert flags==[False]*6+[True]
    print('C: 20 vertices, side recovered at 6, parameter sequence 16,12,9')

def group_family():
    for q in range(1,10):
        w = [2]*(6*(q-1)+2)
        for i in range(1,q+1):
            w[6*(i-1)] = 2**i
            w[6*(i-1)+1] = 3*2**(q-i)
        g = tree(w)
        d = list(map(len,g))
        assert d.count(max(d))==1
        X = {i for i,t in bfs(g,0).items() if t%2==0}
        M,U,V = endpoint_info(g,X,set(range(len(g)))-X)
        assert M==3*2**q
        side = tuple(int(j in X) for j in range(len(g)))
        c = (0,)*len(g)
        for L in range(4):
            assert same_class(c,side)==(L>=(2 if q==1 else 3))
            c = canon((c[i],tuple(sorted(c[j] for j in g[i]))) for i in range(len(g)))
        expect = tuple(M*2**((q-1)//r) for r in range(1,q+1))
        for D in (U,V):
            # One hardest right endpoint per degree. Compare with subset DP on these types.
            E = tuple((a,max(v for u,v in D if u==a)) for a in sorted({u for u,v in D}))
            assert budget_check(E)==expect
            for r,t in enumerate(expect,1):
                assert 1<=len(piercing(D,t))<=r
                assert not piercing(D,t-1) or len(piercing(D,t-1))>r
        print('groups',q,'vertices',len(g),'parameter values',expect)


def degree_signatures():
    # A necessary-condition superset of all H edge degree-pair relations for Delta <= 4.
    pairs = [(x,y) for x in range(1,5) for y in range(1,5) if (x,y)!=(1,1)]
    counts = Counter()
    by_products = Counter()
    for mask in range(1,1<<len(pairs)):
        rel = {p for i,p in enumerate(pairs) if mask>>i&1}
        dx = sorted({i for i,j in rel})
        dy = sorted({j for i,j in rel})
        X = tuple((i,max(v for u,v in rel if u==i)) for i in dx)
        Y = tuple((j,max(u for u,v in rel if v==j)) for j in dy)
        A,B = max(dx),max(dy)
        # In a connected graph with nonleaves on both sides, each nonleaf
        # has at least one nonleaf neighbor.
        if A>1 and B>1 and any(k>1 and h<2 for k,h in X+Y):
            continue
        M = max(i*j for i,j in rel)
        assert M==max(i*j for i,j in X)==max(i*j for i,j in Y)
        rx,ry = budget_check(X),budget_check(Y)
        got = 1+min(len(rx),len(ry))
        pred = 2 if M==A*B else (4 if A==B==4 and M==9 else 3)
        assert got==pred
        if all(i!=j for i,j in rel):
            assert got<=3
        counts[got]+=1
        if got>2:
            by_products[M]+=1
    print('relations',sum(counts.values()),dict(sorted(counts.items())),dict(sorted(by_products.items())))

def constants():
    def upper_atanh(q,m):
        x = F(1,q)
        a = sum(x**(2*j+1)/(2*j+1) for j in range(m))
        return a+x**(2*m+1)/((2*m+1)*(1-x*x))
    def taylor(x,m):
        return sum(x**j/factorial(j) for j in range(m+1))
    x = F(33,10)
    assert F(23,10)*(taylor(x,16)+x**17/factorial(17)/(1-x/18))<64
    assert 200*upper_atanh(100,1)<F(23,10)
    assert taylor(F(913,200),15)>96
    log_upper = 12*upper_atanh(3,18)+2*upper_atanh(5,18)
    cap = F('1.57134')-F('1.56147173617')
    assert log_upper<F(913,200)
    assert 1/(15*F(913,200))-cap>F('0.00473')
    assert 1/(15*log_upper)-cap>F('0.00473769169')
    print('certified strict gap via rational arithmetic')


def decoder_counterexample():
    edges = [(0,1),(1,2),(2,0),(3,4),(4,5),(5,3)]
    edges += [(6+i,6+(i+1)%6) for i in range(6)]
    edges += [(i,i+6) for i in range(6)]
    graph=[set() for i in range(12)]
    for i,j in edges:
        graph[i].add(j)
        graph[j].add(i)
    def expectation(t):
        u=[F(1,x) for x in t]
        a=[(1-z)**2+2*z*(1-z)*2**8+z*z*3**8 for z in u]
        b=[z*((1-z)*2**8+z*3**8) for z in u]
        r=[z*((1-z)*2**16+z*3**16)+(1-z)*(1-2*z+2*z*2**8) for z in u]
        f,count=F(0),0
        for i in range(12):
            for j in graph[i]:
                for h in graph[j]:
                    for l in graph[h]:
                        count+=1
                        if i==h and j==l:f+=a[i]*a[l]
                        elif i==h:f+=b[i]*a[l]
                        elif j==l:f+=a[i]*b[l]
                        elif i==l:f+=r[i]*u[j]*u[h]
                        else:f+=a[i]*a[l]*u[j]*u[h]
        assert count==324
        return f
    u,v=expectation([9]*6+[17]*6),expectation([17]*6+[9]*6)
    assert u==F(75359141178543308,52788863403)
    assert v==F(20072737988857132,14795494587)
    assert 99*u>101*v
    print('decoder counterexample',u,v)

if __name__=='__main__':
    decoder_counterexample()
    constants()
    for tag,word in trees.items():
        verify_tree(tag,word)
    finite_checks()
    small_graphs()
    exceptional_tree()
    degree_signatures()
    group_family()
