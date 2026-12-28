"""S calibration for the fixed, 21-vertex T_A. Run python3 -B verify_structure.py.

Standard library only. Vertex order is spine 0..9, then leaves by parent.
Counts identify global label permutations, never vertex permutations. Widths
for Y1/Y3 use manuscript 09, J.5, and the rule in 03_复核说明/02_双向主线*/
01_五维聚合_四种达标划分与迁移反例.md, sections 1–5. H uses only the old
structural criterion for u(5) <= B < u(3) in its stipulated regimes.
These finite checks neither prove the continuous theorem nor estimate training
success. No data, learned parameters or other project files are required.
"""
import json
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product

RING = {(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)}
PLUS = "0101212323" + "40112113334"
HALF, SPAN, RHO = Fraction(1, 2), Fraction(1, 25), Fraction(1, 100)
THETA = 2 * RHO / ((1 - RHO) * SPAN)
FILL = 1 + SPAN / (2 + HALF * SPAN)


def canonical(values):
    ids = {}
    return tuple(ids.setdefault(x, len(ids)) for x in values)


def image(edges, labels):
    # Retain loops, including those arising when endpoints share a view.
    return {tuple(sorted((labels[u], labels[v]))) for u, v in edges}


def triangles(edges):
    vertices = sorted({v for e in edges for v in e})
    return [t for t in combinations(vertices, 3) if set(combinations(t, 2)) <= edges]


def width(q):
    """Only for a nonempty Y1 or Y3 role graph on at most five roles."""
    assert q and len({v for e in q for v in e}) <= 5
    if any(u == v for u, v in q):
        return 5
    return 4 if triangles(q) else 3


def swap_endpoints(t):
    return (t[9],) + t[1:9] + (t[0],) + t[10:]


def tree():
    g = [set() for _ in range(10)]
    for v in range(9):
        g[v].add(v + 1)
        g[v + 1].add(v)
    for v, deg in enumerate(map(int, "2343424232")):
        while len(g[v]) < deg:
            g[v].add(len(g))
            g.append({v})
    return g


def by_enumeration(edges):
    """Restricted-growth strings in a fixed order, pruning improper prefixes."""
    assert all(i < j for i, j in edges)
    n = 17
    nbr = [set() for _ in range(n)]
    for i, j in edges:
        nbr[i].add(j)
        nbr[j].add(i)
    order = []
    while len(order) < n:
        used = set(order)
        order.append(max(set(range(n)) - used,
                         key=lambda v: (len(nbr[v] & used), len(nbr[v]), -v)))
    previous = [nbr[v] & set(order[:i]) for i, v in enumerate(order)]
    labels, counts, accepted = [-1] * n, [0] * 6, set()

    def visit(pos, k, masks):
        if pos == n:
            counts[k] += 1
            if masks is not None:
                assert k == 5
                accepted.add(canonical(labels))
            return
        forbidden = 0
        for u in previous[pos]:
            forbidden |= 1 << labels[u]
        for a in range(min(k + 1, 5)):
            if forbidden & (1 << a):
                continue
            labels[order[pos]] = a
            # Once a triangle exists, continue counting but stop tracking edges.
            new = None
            if masks is not None:
                new = masks.copy()
                for b in range(k):
                    if forbidden & (1 << b):
                        if new[b] & new[a]:
                            new = None
                            break
                        new[a] |= 1 << b
                        new[b] |= 1 << a
            visit(pos + 1, max(k, a + 1), new)

    visit(0, 0, [0] * 5)
    return counts, accepted


def by_independent_sets(with_leaf_pairs):
    """Rebuild edges by spine distances and count partitions one class at a time."""
    sites = [(i,) for i in range(10)] + [(0, 9), (1,), (2,), (3,), (4,), (6,), (8,)]
    n = len(sites)
    edges = {(i, j) for i, j in combinations(range(n), 2)
             if (with_leaf_pairs or i < 10) and
             any(abs(p - r) + (i >= 10) + (j >= 10) in (1, 3)
                 for p in sites[i] for r in sites[j])}
    nbr = [0] * n
    for i, j in edges:
        nbr[i] |= 1 << j
        nbr[j] |= 1 << i

    @lru_cache(None)
    def independent(s):
        if not s:
            return [0]
        b = s & -s
        rest = s ^ b
        return independent(rest) + [x | b for x in independent(rest & ~nbr[b.bit_length() - 1])]

    @lru_cache(None)
    def count(s, k):
        if not s or not k:
            return int(s == k == 0)
        # The class of the least remaining vertex is always chosen first.
        b = s & -s
        rest = s ^ b
        return sum(count(rest ^ x, k - 1)
                   for x in independent(rest & ~nbr[b.bit_length() - 1]))

    return edges, [count((1 << n) - 1, k) for k in range(6)]


def calibration(g, steps, edges, heads):
    """Exact M_s rows, including backtracking. Test coordinate omissions."""
    rows, support = [], set()
    for i in range(len(g)):
        row = {i: Fraction(1)}
        for _ in range(steps):
            nxt = defaultdict(Fraction)
            for u, mass in row.items():
                for v in g[u]:
                    nxt[v] += mass / len(g[u])
            row = nxt
        assert sum(row.values()) == 1 and i not in row
        for v, p in row.items():
            support.add(tuple(sorted((i, v))))
            assert HALF < THETA < Fraction(65, 128) <= (1 + p) / 2
        rows.append({i: HALF, **{v: p / 2 for v, p in row.items()}})
    assert support == edges
    assert FILL == Fraction(103, 101)
    # Separate control: retain x_i and fill the other half of the mass at 1.02.
    assert all(row[i] == HALF and sum(row.values()) == 1 for i, row in enumerate(rows))
    assert HALF * SPAN / 2 == RHO
    errors = {}
    for t in heads:
        q = image(edges, t)
        w = width(q)
        if w == 3:
            assert q == RING
            omit = [{(2 * r) % 5, (2 * r + 1) % 5} for r in t]
        else:
            omit = [{r} if w == 4 else set() for r in t]
        assert all(len(s) == 5 - w for s in omit)
        p = max(sum((mass for v, mass in row.items() if j in omit[v]), Fraction())
                for row in rows for j in range(5))
        # Check the two endpoints of the missing part with observed entries at 1.
        err = max(p * (FILL - 1), p * (1 + SPAN - FILL) / (1 + p * SPAN))
        assert (p, err) == ((HALF, Fraction(1, 101)) if w < 5 else (0, 0))
        errors[w] = str(err)
    assert set(errors) == {3, 4, 5}
    return errors


def run():
    if not __debug__:
        raise SystemExit("Run without -O so all checks are active.")
    g = tree()
    parents = [min(ns) for ns in g[10:]]
    assert parents == [0, 1, 2, 2, 3, 4, 4, 6, 6, 8, 9]
    views = [(0,) * len(g)]
    for _ in range(3):
        c = views[-1]
        views.append(canonical((c[i], tuple(sorted(c[u] for u in ns))) for i, ns in enumerate(g)))
    c0, c1, c2, c3 = views
    sizes = [len(set(c)) for c in views]
    assert sizes == [1, 4, 12, 17]
    assert c3 == canonical(list(range(10)) + [10 if p == 9 else 10 + p for p in parents])
    h1 = {(u, v) for u in range(21) for v in g[u] if u < v}
    h3 = {(u, v) for u in range(21) for a in g[u] for b in g[a] for v in g[b] if u < v}
    h = {(u, v) for u, v in h3 if len(g[u]) > 1 or len(g[v]) > 1}
    extra = Counter((min(g[u]), min(g[v])) for u, v in h3 - h)
    assert extra == {(0, 1): 1, (1, 2): 2, (2, 3): 2, (3, 4): 2, (8, 9): 1}
    assert h1 < h < h3 and (len(h), len(h1), len(h3)) == (45, 20, 53)
    counts, solutions = {}, {}
    for task, edges in (("H", h), ("H3", h3)):
        q = image(edges, c3)
        rebuilt, alternative = by_independent_sets(task == "H3")
        assert q == rebuilt
        totals, solutions[task] = by_enumeration(q)
        assert totals == alternative
        counts[task] = dict(view_edges=len(q), proper_exact_k=dict(enumerate(totals[1:], 1)),
                            proper_at_most_5=sum(totals), triangle_free=len(solutions[task]))

    def head(t):
        assert len(t) == 21 and len(set(zip(c3, t))) == 17
        return canonical(t[c3.index(i)] for i in range(17))

    old, new, transfers, successes = set(), set(), [], []
    for x, y, a, b in product((0, 2), (3, 1), (0, 2), (1, 3)):
        t = tuple(map(int, "0101212323")) + (4, x, 1, 1, a, 1, 1, b, b, y, 4)
        old.add(head(t))
        q = image(h3, t)
        chords = {(r, 4) for r in (x, y) if r in (1, 2)}
        assert image(h, t) == RING and q == RING | chords
        assert width(q) == (4 if chords else 3)
        roles = "".join(map(str, t))
        transfers.append(dict(roles=roles, chords=sorted(chords), triangles=triangles(q), width_Y3=width(q)))
        if chords:
            continue
        new.add(head(t))
        swap = swap_endpoints(t)
        assert head(swap) != head(t) and Counter(zip(c2, t)) == Counter(zip(c2, swap))
        for graph in (h, h1, h3):
            assert image(graph, t) == RING
            assert image(graph, swap) == RING | {(0, 2), (1, 3)}
        successes.append(dict(roles=roles, swapped="".join(map(str, swap)),
                              swap_chords=sorted(image(h3, swap) - RING)))
    assert old == solutions["H"] and new == solutions["H3"]
    assert len(old) == 16 and len(new) == 4 and new < old
    transfer_counts = Counter(row["width_Y3"] for row in transfers)
    assert transfer_counts == {3: 4, 4: 12}

    plus = tuple(map(int, PLUS))
    leaf = plus[:11] + (2,) + plus[12:]
    assert plus[11] == 0 and head(plus) in new and head(leaf) in old - new
    assert image(h, leaf) == RING and image(h3, leaf) == RING | {(2, 4)}
    assert (2, 3, 4) in triangles(image(h3, leaf)) and width(image(h3, leaf)) == 4
    one = tuple(map(int, "0101043210" + "10440444401"))
    three = tuple(map(int, "2121010202")) + tuple({2: 0, 3: 2, 4: 1}[len(g[p])] for p in parents)
    assert c2[0] == c2[9] and c3[0] != c3[9]
    tri = tuple(sorted(c2[i] for i in (0, 3, 6)))
    assert tri in triangles(image(h3, c2))
    depth, errors = {}, {}
    swap = swap_endpoints(plus)
    # An edge gives the universal lower bound 3. The L=2 triangle persists
    # under any coarsening unless a loop forms, certifying the bound 4 for Y3.
    for s, edges, witness in ((1, h1, one), (3, h3, three)):
        assert len(set(zip(c2, witness))) == len(set(c2))
        assert width(image(edges, c0)) == 5 and triangles(image(edges, c1))
        w2, w3 = width(image(edges, witness)), width(image(edges, plus))
        assert (w2, w3) == ((3, 3) if s == 1 else (4, 3))
        assert width(image(edges, swap)) == 4
        depth[f"Y{s}"] = dict(L2=w2, L3=w3, gain=w2 - w3, swap_loss=4 - w3,
                              L2_witness="".join(map(str, witness)))
        errors[f"Y{s}"] = calibration(g, s, edges, [witness, plus, swap, c0])
    return dict(
        scope="Fixed T_A, K<=5. Counts at L=3 modulo global role names. No training.",
        denominator_methods=["restricted_growth", "independent_set_partitions"],
        physical_edges=dict(H=len(h), H1=len(h1), H3=len(h3)),
        extra_leaf_pairs=sorted(h3 - h), plus=PLUS,
        views=sizes, c3=c3, counts=counts, transfer=dict(by_width=transfer_counts, rows=transfers),
        successes=successes, single_leaf=dict(roles="".join(map(str, leaf)), width_Y3=4,
                                             chords=sorted(image(h3, leaf) - RING)),
        depth=depth, Y3_L2_triangle=tri,
        calibration=dict(theta=str(THETA), fill=str(FILL), relative_error_by_width=errors,
                         self_access_only_zero_message_bound=str(SPAN / 4)))


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2))
