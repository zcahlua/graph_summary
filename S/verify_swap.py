"""Verify the finite part of the two-head comparison on T_A, without training.

Run python3 -I -B verify_swap.py. Uses only the standard library.
The continuous-width implications require Theorem 4.4 of the 08 manuscript.
"""
from collections import Counter
from itertools import combinations, combinations_with_replacement, product
from pathlib import Path
import re


def check_covers(q, odd_cycle):
    """Enumerate maximal allowed sets, then multisets of up to 15 choices."""
    for k in (1, 2):
        # k=1 tests independent sets, k=2 induced bipartite sets.
        allowed = []
        for size in range(5, 0, -1):
            for subset in combinations(range(5), size):
                members = set(subset)
                if any(members <= previous for previous in allowed):
                    continue  # A superset only improves the coverage.
                pairs = [(u, v) for u, v in q if u in members and v in members]
                if any(all(c[u] != c[v] for u, v in pairs)
                       for c in product(range(k), repeat=5)):
                    allowed.append(members)
        for j in range(1, 16):
            value = max(min(sum(v in s for s in choices) for v in range(5))
                        for choices in combinations_with_replacement(allowed, j))
            assert value == j * k * (odd_cycle - 1) // (2 * odd_cycle)


def check():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled.")
    source = (Path(__file__).resolve().parent / "paper08/figures/witnesses.tex").read_text(encoding="utf-8")

    def word(name):
        match, = re.findall(r"\\newcommand\{\\" + name + r"\}\{([0-9]+)\}", source)
        return tuple(map(int, match))

    degrees = word("SpineA")
    spine = word("RolesThird")
    assert len(degrees) == len(spine) == 10
    parents = [v for v, degree in enumerate(degrees)
               for _ in range(degree - (1 if v in (0, 9) else 2))]
    assert parents == list(map(int, "01223446689"))
    vertices = range(10 + len(parents))
    adj = [set() for _ in vertices]
    for v in vertices[1:]:
        u = v - 1 if v < 10 else parents[v - 10]
        adj[v].add(u)
        adj[u].add(v)
    assert tuple(map(len, adj[:10])) == degrees

    # On this tree, a conflict joins vertices at distance 1 or 3,
    # excluding pairs of leaves. Cross-check with walks allowing backtracks.
    edges = set()
    for u in vertices:
        seen = frontier = {u}
        for distance in range(1, 4):
            frontier = {j for i in frontier for j in adj[i]} - seen
            seen = seen | frontier
            if distance in (1, 3):
                edges.update((u, v) for v in frontier if u < v and u < 10)
    assert edges == {(u, v) for u in range(10) for i in adj[u]
                     for j in adj[i] for v in adj[j] if u < v}
    assert len(edges) == 45

    colors = [(0,) * len(vertices)]
    for _ in range(3):
        c = colors[-1]
        keys = [(c[i], tuple(sorted(c[j] for j in adj[i]))) for i in vertices]
        ids = {key: k for k, key in enumerate(sorted(set(keys)))}
        colors.append(tuple(ids[key] for key in keys))
    assert [len(set(c)) for c in colors] == [1, 4, 12, 17]
    assert colors[2][0] == colors[2][9] and colors[3][0] != colors[3][9]
    leaves = tuple(4 if v in (0, 9) else spine[v + 1] for v in parents)
    a = spine + leaves
    b = (a[9],) + a[1:9] + (a[0],) + leaves
    assert [v for v in vertices if a[v] != b[v]] == [0, 9]
    assert Counter(a) == Counter(b) == dict(enumerate((3, 7, 4, 5, 2)))
    for c in colors[:3]:
        assert Counter(zip(c, a)) == Counter(zip(c, b))
    cycle = {(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)}
    for roles, expected, core in [(a, cycle, 5), (b, cycle | {(0, 2), (1, 3)}, 3)]:
        for layer in (2, 3):
            c = colors[layer]
            factors = all(c[u] != c[v] or roles[u] == roles[v]
                          for u, v in combinations(vertices, 2))
            assert factors == (layer == 3)
        q = {tuple(sorted((roles[u], roles[v]))) for u, v in edges}
        assert q == expected and all(i != j for i, j in q)
        check_covers(q, core)
        if core == 3:
            assert set(combinations(range(3), 2)) <= q
            three = (0, 1, 2, 0, 1)
            assert all(three[u] != three[v] for u, v in q)
        assert all(any(i in edge for edge in edges) for i in vertices)
        print("spine", "".join(map(str, roles[:10])),
              "leaves", "".join(map(str, leaves)), "quotient", sorted(q))
    # Rounding matters at small m. The difference 5m/8 - 3m/5 reaches 1 at 40.
    misses = [m for m in range(1, 41)
              if not m - (2*m)//5 <= (5*m)//8 < m - m//3]
    assert max(misses) == 27
    print("T_A: 21 blocks, 45 conflicts. Both heads first realizable at L=3.")
    print("Same label counts within each L=2 class. Both have zero violations.")
    print("Quotients: C5 and C5 with chords 02, 13 (equivalent to C3).")
    print("60 cover optima checked. Last rounding exception for the 5/8 budget: m=27.")


if __name__ == "__main__":
    check()
