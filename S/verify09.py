"""Exact finite checks for the 09 manuscript, using only the Python standard library.

Run python3 verify_structure.py in this directory, without -O. The graph tests
validate the stated combinatorial certificates. They neither train a model nor
verify the continuum results or the large-block asymptotics.
"""
from collections import Counter, defaultdict, deque
from fractions import Fraction
from itertools import combinations, permutations, product
from math import comb, factorial
from pathlib import Path
import re

if not __debug__:
    raise SystemExit("Run without -O to keep all checks enabled.")

ROOT = Path(__file__).resolve().parent
TEX = ROOT / "paper09"


def edge(i, j):
    return (i, j) if i <= j else (j, i)


def cycle(k):
    return {edge(i, (i + 1) % k) for i in range(k)}


def caterpillar(degrees, closed=False):
    n = len(degrees)
    adj = [set() for _ in degrees]

    def link(i, j):
        adj[i].add(j)
        adj[j].add(i)

    for i in range(1, n):
        link(i - 1, i)
    if closed:
        link(0, n - 1)
    for i, deg in enumerate(degrees):
        assert deg >= len(adj[i])
        while len(adj[i]) < deg:
            adj.append(set())
            link(i, len(adj) - 1)
    return adj


def walk_edges(adj, steps=3):
    out = set()
    for u in range(len(adj)):
        ends = {u}
        for _ in range(steps):
            ends = {v for w in ends for v in adj[w]}
        out.update(edge(u, v) for v in ends)
    return out


def conflicts(adj):
    # Only for the bipartite supports used here (at least one nonleaf).
    return {(i, j) for i, j in walk_edges(adj)
            if len(adj[i]) > 1 or len(adj[j]) > 1}


def quotient(edges, roles):
    return {edge(roles[i], roles[j]) for i, j in edges}


def loopless(edges):
    return all(i != j for i, j in edges)


def has_triangle(edges):
    verts = sorted({v for pair in edges for v in pair})
    return any(all(e in edges for e in combinations(triple, 2))
               for triple in combinations(verts, 3))


def bipartite(edges):
    adj = defaultdict(set)
    for i, j in edges:
        adj[i].add(j)
        adj[j].add(i)
    side = {}
    for root in adj:
        if root in side:
            continue
        side[root] = 0
        q = deque([root])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in side:
                    side[v] = 1 - side[u]
                    q.append(v)
                elif side[v] == side[u]:
                    return False
    return True


def colors(adj, depth):
    c = [0] * len(adj)
    yield c
    for _ in range(depth):
        ids = {}
        signatures = [(c[i], tuple(sorted(c[j] for j in ns))) for i, ns in enumerate(adj)]
        c = [ids.setdefault(s, len(ids)) for s in signatures]
        yield c


def canonical(seq):
    lookup = {}
    return tuple(lookup.setdefault(v, len(lookup)) for v in seq)


def factors(c, t):
    assert len(c) == len(t)
    return len(set(zip(c, t))) == len(set(c))


def population(c, t):
    return Counter(zip(c, t))


def spines_in_paper():
    s = (TEX / 'figures/witnesses.tex').read_text()
    return {k: tuple(map(int, v)) for k, v in
            re.findall(r'\\newcommand\{\\(\w+)\}\{(\d+)\}', s)}


def count_partitions(Q):
    """Count all proper partitions of Q into exactly 3, 4, 5 nonempty classes.

    Use a fixed vertex order and canonical restricted-growth strings to eliminate
    all global label permutations. Record all 5-class triangular-free heads.
    """
    assert loopless(Q) and not bipartite(Q)
    adj = defaultdict(set)
    for a, b in Q:
        adj[a].add(b)
        adj[b].add(a)
    order = []
    while len(order) < len(adj):
        done = set(order)
        order.append(max(set(adj) - done,
                         key=lambda v: (len(adj[v] & done), len(adj[v]), -v)))
    previous = [[order.index(u) for u in adj[v] if order.index(u) < i]
                for i, v in enumerate(order)]
    # Unordered edge bitsets on 5 vertices, and all triangle masks.
    bits = {e: 1 << j for j, e in enumerate(combinations(range(5), 2))}
    triangle_masks = [sum(bits[e] for e in combinations(t, 2))
                      for t in combinations(range(5), 3)]
    triangle_free = [not any((m & t) == t for t in triangle_masks)
                     for m in range(1 << len(bits))]
    added = [[sum(bits[edge(i, j)] for j in range(5) if j != i and mask >> j & 1)
              for mask in range(32)] for i in range(5)]
    labels = [0] * len(order)
    totals = [0] * 6
    successful = set()

    def dfs(i, k, mask):
        if i == len(order):
            totals[k] += 1
            if triangle_free[mask]:
                assert k == 5
                t = dict(zip(order, labels))
                successful.add(canonical(t[u] for u in sorted(adj)))
            return
        forbidden = 0
        for j in previous[i]:
            forbidden |= 1 << labels[j]
        for label in range(min(k + 1, 5)):
            if forbidden & (1 << label):
                continue
            labels[i] = label
            dfs(i + 1, k if label < k else k + 1, mask | added[label][forbidden])
    dfs(0, 0, 0)
    return totals, successful


def spine_count(parent_groups, k, five_cycle=False):
    """Independent count. Directly use the spine distances, no WL quotient DP.

    Fix the images of the first oriented edge to 0,1 and restore the factor
    k(k-1) for proper colorings or 10 for homomorphisms to C5.
    """
    assert k >= 2
    assert not five_cycle or k == 5
    leaf_contacts = [sorted({p + j for p in group for j in (-2, 0, 2)
                             if 0 <= p + j < 10}) for group in parent_groups]

    def options(used):
        if five_cycle:
            return [x for x in range(5) if all((x-y) % 5 in (1, 4) for y in used)]
        return [x for x in range(k) if x not in used]

    def rec(seq):
        i = len(seq)
        if i < 10:
            preceding = [seq[j] for j in (i-1, i-3) if j >= 0]
            return sum(rec(seq + (z,)) for z in options(preceding))
        ways = 1
        for contacts in leaf_contacts:
            ways *= len(options([seq[j] for j in contacts]))
        return ways
    return rec((0, 1)) * (10 if five_cycle else k * (k-1))


def small_tree(name, degrees, ref):
    adj = caterpillar(degrees)
    E = conflicts(adj)
    c = list(colors(adj, 4))
    Q = [quotient(E, r) for r in c]
    assert len(adj) == 21 and len(E) == {'A': 45, 'B': 43}[name]
    assert [len(set(r)) for r in c] == [1,4,12,17,18]
    assert [len(s) for s in Q] == [1,6,29,36,36]
    assert loopless(Q[1]) and has_triangle(Q[2]) and not bipartite(Q[3])
    assert not has_triangle(Q[3]) and bipartite(Q[4])
    assert c[2][0] == c[2][9] and c[3][0] != c[3][9]
    parents = [next(iter(a)) for a in adj[10:]]
    second = ref['Roles'+name] + tuple({2:0,3:2,4:1}[degrees[p]] for p in parents)
    assert factors(c[2], second) and quotient(E,second) == cycle(3)
    # Independent explicit description of all 17 third-round classes.
    classes = list(range(10)) + [10+(0 if j==9 else j) for j in parents]
    assert canonical(c[3]) == canonical(classes)
    grouped = [(0,9)] + [(p,) for p in sorted(set(parents)-{0,9})]
    P = [0,0] + [spine_count(grouped,k) for k in range(2,6)]
    parts = [sum((-1)**(k-i)*comb(k,i)*P[i] for i in range(k+1))//factorial(k)
             for k in range(6)]
    H5 = spine_count(grouped,5,True)
    totals, good = count_partitions(Q[3])
    assert totals == parts
    assert len(good)*10 == H5 == 160
    # Normalize the witnessed 5-cycle of Q3. Verify the complete solution set.
    bclass = c[3][10]
    five_walk = [c[3][i] for i in [0,3,6,9]]+[bclass]
    assert all(edge(five_walk[i],five_walk[(i+1)%5]) in Q[3] for i in range(5))
    S = tuple(map(int,'0101212323'))
    assert S == ref['RolesThird']
    assert all((S[i]-S[j]) % 5 in (1,4) for i,j in E if j<10)
    allowed = []
    for group in grouped:
        neighbors = [u for p in group for u in range(10) if abs(p-u) in (0,2)]
        choices = [i for i in range(5) if all(edge(i,S[u]) in cycle(5) for u in neighbors)]
        allowed.append(choices)
    assert sorted(map(len,allowed)) == [1,1,1,2,2,2,2]
    failures=set()
    reconstructed=set()
    for word in product(*allowed):
        label={j:t for group,t in zip(grouped,word) for j in group}
        t=S+tuple(label[p] for p in parents)
        assert factors(c[3],t) and quotient(E,t)==cycle(5)
        ti=dict(zip(c[3],t))
        reconstructed.add(canonical(ti[u] for u in sorted(ti)))
        swapped=list(t)
        swapped[0],swapped[9]=swapped[9],swapped[0]
        assert factors(c[3],swapped) and population(c[2],swapped)==population(c[2],t)
        assert quotient(E,swapped)==cycle(5)|{(0,2),(1,3)}
        failures.add(canonical(swapped))
    assert reconstructed==good and len(failures)==len(good)
    print(name,'proper partitions (3/4/5 used)',parts[3:],'C5 maps',H5,
          'feasible partitions',len(good),'validated swaps',len(failures))
    print(name, 'proper labeled totals k=3/4/5', P[3:], 'leaf groups',grouped,allowed)
    if name=='A':
        assert P[3:]==[3012,2993712,572810040] and parts[5]==4648930
        match_endpoints(adj, E, c, parents, second, S)


def match_endpoints(adj,E,c,parents,second,S):
    t=S+tuple(map(int,'40112113334'))
    assert quotient(E,t)==cycle(5)
    assert tuple(Counter(t)[k] for k in range(5))==(3,7,4,5,2)
    by_type=defaultdict(dict)
    for a,b,z in zip(c[2],c[3],t):
        assert by_type[a].setdefault(b,z)==z
    results=Counter()
    for case in product(*(sorted(set(permutations(g.values()))) for g in by_type.values())):
        roles={v:x for group,perm in zip(by_type.values(),case) for v,x in zip(group,perm)}
        test=tuple(roles[k] for k in c[3])
        assert population(c[2],test)==population(c[2],t)
        y=quotient(E,test)
        results['loop' if not loopless(y) else 'triangle' if has_triangle(y) else 'feasible']+=1
    assert results==Counter(loop=16,triangle=18,feasible=2)
    print('A, same within-round-2 label frequencies as paper', dict(results))
    # The worked one-hop and three-hop tasks in the research notes.
    tt=list(t)
    tt[0],tt[9]=tt[9],tt[0]
    e1,e3=walk_edges(adj,1),walk_edges(adj,3)
    assert len(e1)==20 and len(e3)==53 and e1<=E<=e3
    one=tuple(map(int,'0101043210'+'10440444401'))
    assert len(one)==21 and factors(c[2],one)
    assert quotient(e1,one)==cycle(5)
    for edges in (e1,e3):
        assert quotient(edges,t)==cycle(5)
        assert quotient(edges,tt)==cycle(5)|{(0,2),(1,3)}
    assert quotient(e3,second)==cycle(3) and has_triangle(quotient(e3,c[2]))
    threshold=2*Fraction(1,100)/(Fraction(99,100)*Fraction(4,100))
    assert Fraction(1,2)<threshold==Fraction(50,99)<Fraction(65,128)
    # Exact row weights, with all non-diagonal positive entries checked.
    for step in [1,3]:
        row_edges=set()
        for v in range(21):
            row={v:Fraction(1)}
            for _ in range(step):
                nxt=defaultdict(Fraction)
                for u,mass in row.items():
                    for w in adj[u]:
                        nxt[w]+=mass/len(adj[u])
                row=nxt
            assert sum(row.values())==1 and v not in row
            for w,p in row.items():
                assert (1+p)/2>threshold
                row_edges.add(edge(v,w))
        assert row_edges==walk_edges(adj,step)
    print('same tree, 5 features, one/three-step task witnesses OK. edge counts',len(e1),len(e3))


def periodic_test(h=None):
    d=[int(x) for x in '232323232343424']
    a=[int(x) for x in '010121232343404']
    if h is None:
        js=range(30)
        s=6
    else:
        js=range(-15*h,15*(h+1)+2)
        s=15*h+3
    n=len(js)
    adj=caterpillar([d[j%15] for j in js],closed=h is None)
    assert len(adj)==(54 if h is None else 54*h+32)
    assert max(map(len,adj))==4
    t=[a[j%15] for j in js]+[a[(js[min(p)]+1)%15] for p in adj[n:]]
    E=conflicts(adj)
    assert quotient(E,t)==cycle(5)
    assert quotient(walk_edges(adj,3),t)==cycle(5)
    for r,c in enumerate(colors(adj,s)):
        if r==1:
            assert quotient(E,c)==set(combinations(range(4),2))
        if r==3:
            A,B=[[c[js.index(j)] for j in chain] for chain in
                 ([2,5,8,11,14,17],[3,6,9,12,15,18])]
            assert A[0]==A[-1] and B[0]==B[-1] and A[:2]==B[1::-1]
            q=quotient(E,c)
            assert all(edge(i,j) in q for w in (A,B) for i,j in zip(w,w[1:]))
            assert edge(A[3],B[3]) in q
            assert A[3]!=B[3]
            for shift in range(5):
                for sign in [1,-1]:
                    assert (shift+3*sign)%5==(shift+(1-3)*sign)%5
        if r==4:
            assert factors(c,t)
        if h is not None and r==s-1:
            # Cross-part witness.
            v,w=[max(adj[js.index(i)]) for i in [1,16]]
            assert v>=n and w>=n and c[v]==c[w]
            assert not bipartite(quotient(E,c))
        if h is not None and r==s:
            assert bipartite(quotient(E,c))
        if h is None:
            assert c[0]==c[15] and not bipartite(quotient(E,c))
    if h is None:
        # The period-15 rotation is a graph automorphism reversing sides.
        p=[(j+15)%30 for j in js]
        for i in range(n,len(adj)):
            j=min(adj[i])
            leaves=sorted(k for k in adj[j] if k>=n)
            others=sorted(k for k in adj[p[j]] if k>=n)
            p.append(others[leaves.index(i)])
        assert len(set(p))==len(adj)
        assert all({p[v] for v in adj[u]}==adj[p[u]] for u in range(len(adj)))
    print('tree h='+str(h) if h else 'periodic cycle','N',len(adj),
          'checks of depth witnesses passed')


def checks():
    ref=spines_in_paper()
    for name in ['A','B']:
        small_tree(name,ref['Spine'+name],ref)
    for h in [1,2,3,5,10]:
        periodic_test(h)
    periodic_test()
    # Constants for Corollary 6.2, conditional on the spectral estimates.
    x=Fraction(4565,1000)
    assert sum(x**j/factorial(j) for j in range(16))>96
    remaining=1/(15*x)-(Fraction('1.57134')-Fraction('1.56147173617'))
    assert remaining>Fraction('0.00473')
    print('6.2 coefficient comparison',float(remaining))
    print('OK')


if __name__ == '__main__':
    checks()
