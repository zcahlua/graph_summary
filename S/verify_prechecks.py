"""Read-only finite checks for the phase-three plan. Python 3.9+, standard library.

Run with python3 -I -B verify_prechecks.py. Reuse the archived 08 mathematics
modules without creating training labels, checkpoints or logs on disk.
"""
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path
import sys

if not __debug__:
    raise RuntimeError("Keep assertions enabled.")
if len(sys.argv) != 1:
    raise SystemExit("Run without extra arguments.")
archive = Path(__file__).resolve().parent
sys.path.insert(0, str(archive / "math"))
import depth
import extremal as ex
import finite_graph as fg
import one_round
import path_bits as pb


def cells(xs, code):
    groups = {}
    for i, x in enumerate(xs):
        key = tuple(fn[t] for fn, t in zip(code, x))
        groups.setdefault(key, []).append(i)
    return list(groups.values())


def worst(row, groups):
    # All values within a query share a denominator. Compare ratios exactly.
    lo = hi = 1
    for g in groups:
        vals = [row[i] for i in g]
        a, b = min(vals), max(vals)
        assert a > 0
        if b * lo > hi * a:
            lo, hi = a, b
    return F(hi - lo, hi + lo)


def path_diagnostics():
    pb.check()
    one_round.main()
    xs, table = pb.exact_table(pb.BASE[:3], 3, True)
    Q = set(pb.queries(3))
    binary = [(0,) + x for x in product(range(2), repeat=2)]
    err = {}
    for maps in product(binary, repeat=3):
        groups = cells(xs, maps)
        err[maps] = {w: worst(row, groups) for w, row in zip(pb.queries(3), table)}
    assert len(err) == 64
    A = ((0,0,1), (0,1,0), (0,1,0))
    B = ((0,1,1), (0,1,0), (0,1,0))
    extreme = {(1,7), (7,1)}
    moderate = {(2,6), (6,2)}
    first = {(2,2)} | extreme
    second = {(2,2)} | moderate
    low = {w for w in Q if sum(w) <= 7}
    base = low - {(3,4), (4,3)}
    assert sorted(map(sum, first)) == sorted(map(sum, second)) == [4,8,8]

    def feasible(S):
        return {c for c in err if max(err[c][w] for w in S) <= F(1,100)}

    for name, S, expected in [
        ("all", Q, {A}), ("three/extreme", first, {A}),
        ("three/moderate", second, {A,B}), ("common holdout", Q-first-second, {A,B}),
        ("21/low", low, {A,B}), ("21/extreme", base | extreme, {A}),
        ("21/moderate", base | moderate, {A,B}),
    ]:
        assert feasible(S) == expected
        values = [max(err[c][w] for w in S) for c in (A,B)]
        print(f"E5 {name}   W={len(S)}   feasible={len(expected)}   "
              f"code I/II (%): {float(100*values[0]):.6f} {float(100*values[1]):.6f}")
    assert {w for w in Q if err[B][w] > F(1,100)} == extreme
    orbits = {tuple(sorted(w)) for w in Q}
    assert len(orbits) == 16
    for w in orbits:
        S = {w, w[::-1]}
        assert feasible(Q-S) == ({A,B} if S == extreme else {A})
    print("E5 Only removal of the (1,7) orbit loses uniqueness.")


def double_star():
    # Node order: hub of degree 2, hub of degree 3, three leaves.
    edges = [(0,1), (0,2), (1,3), (1,4)]
    W = [tuple(b-a for a,b in zip((0,) + z, z))
         for z in combinations(range(1,9), 4)]
    assert len(W) == 70
    laws = pb.BASE
    assert all(sum(w) == 200 for w in laws)
    xs = list(product(range(3), repeat=5))
    table = []
    separated = set()
    for query in W:
        events = tuple((*edge, q) for edge, q in zip(edges, query))
        deg, terms = fg.terms(5, events)
        cases = [(coeff, [[fg.local(p, m, 3, kind) for p in laws]
                          for m, kind in zip(deg, kinds)])
                 for (_, kinds), coeff in terms.items()]

        def numerator(x):
            i, j, k, u, v = x
            return sum(t*a[i]*b[j]*c[k]*d[u]*e[v] for t, (a,b,c,d,e) in cases)

        vals = [numerator(x) for x in xs]
        for i in (0, 47, 142, 242):
            p = tuple(laws[t] for t in xs[i])
            assert fg.calc(p, 3, events)[0] * 200**sum(deg) == vals[i]
        table.append(vals)
        # E must be a separate symbol at each vertex. All other vertices use A.
        for v in range(5):
            y = [0]*5
            y[v] = 3
            large = numerator(y)
            for i in range(3):
                y[v] = i
                other = numerator(y)
                if 99*max(large,other) > 101*min(large,other):
                    separated.add((v, i))
    assert len(separated) == 15

    # Any constant map on ABC can be refined to a binary split without harm.
    # Up to complements, the nonconstant binary splits isolate A, B or C.
    splits = [(1,0,0), (0,1,0), (0,0,1)]
    errors = {}
    for code in product(splits, repeat=5):
        parts = cells(xs, code)
        errors[code] = max(worst(row, parts) for row in table)
    assert len(errors) == 243
    for label, roles, expected in [
        ("L0", (0,0,0,0,0), "1.201879"),
        ("L1", (0,1,2,2,2), "1.068065"),
        ("L2", (0,1,2,3,3), "1.068065"),
        ("independent", (0,1,2,3,4), "1.068065"),
    ]:
        best = min(e for c,e in errors.items() if len(set(zip(roles,c))) == len(set(roles)))
        assert best > F(1,100) and f"{float(100*best):.6f}" == expected
        print(f"E8a {label}   ABC one-bit optimum (%) {float(100*best):.6f}")
    # A three-symbol code on ABCE would leave at most two symbols on ABC.
    print("E8a ABC and ABCE require 3 and 4 symbols at all depths, respectively.")


def path_and_cycle_controls():
    for n in range(3,10):
        graph = ex.adj(n, [(i,i+1) for i in range(n-1)])
        H = ex.conflict(graph)
        successes = [l for l,c in enumerate(ex.views(graph,n))
                     if all(c[i]!=c[j] for i,j in H)]
        if n % 2:
            assert min(successes) == n//2
        else:
            assert not successes
    for n in (4,5):
        graph = ex.adj(n, [(i,(i+1)%n) for i in range(n)])
        # Triangle-free cycles without leaves: all distinct 3-walk endpoints conflict.
        pairs = {depth.pair(i,j) for i,row in enumerate(graph) for k in row
                 for l in graph[k] for j in graph[l] if i!=j}
        c = (0,)*n
        assert ex.wl(graph,c) == c and pairs
        if n == 4:
            assert all(a!=b for a,b in depth.image(pairs,(0,1,0,1)))
            assert any(a==b for a,b in depth.image(pairs,(0,0,1,1)))
    print("E6/E7 Finite path and cycle checks passed.")


def joint_trees():
    assert (archive/"paper08/figures/witnesses.tex").read_bytes() == depth.source.read_bytes()
    A, B = (depth.tree(depth.trees[name]) for name in ("A","B"))
    assert len(A) == len(B) == 21
    for key in ("A","B"):
        depth.verify_tree(key,depth.trees[key])
    both = A + [{i+21 for i in row} for row in B]
    h = ex.conflict(both)
    assert h == depth.cross(both)[1]
    parts = list(depth.partitions(both))
    for L,c in enumerate(ex.views(both,4)):
        assert parts[L] == c
        if L < 2:
            continue
        left, right = set(c[:21]), set(c[21:])
        stats = (len(left), len(right), len(left & right), len(right - left))
        assert stats == {2:(12,12,10,2), 3:(17,17,9,8), 4:(18,18,2,16)}[L]
        Q = ex.quotient(h,c)
        assert ex.edgesof(Q) == depth.image(h,c)
        g = {2:3, 3:5, 4:2}[L]
        assert ex.odd_girth(Q) == {2:3,3:5,4:float("inf")}[L]
        # Project a C4 homomorphism to parity for the bipartite case.
        role = ex.hom_cycle(Q, g if g>2 else 4)
        assert role is not None
        if g == 2:
            role = [x%2 for x in role]
        target = {depth.pair(i,(i+1)%g) for i in range(g)}
        for offset, tree in ((0,A),(21,B)):
            z = [role[i] for i in c[offset:offset+21]]
            assert depth.image(ex.conflict(tree),z) == target
        print(f"E8b/E10 L={L}   views A/B/common/B-only={stats}   image={sorted(target)}")
    print("Verified existence of a common structural head at each specified depth.")


if __name__ == "__main__":
    path_diagnostics()
    path_and_cycle_controls()
    double_star()
    joint_trees()
    print("PASS. No training or real data evaluation was run.")
