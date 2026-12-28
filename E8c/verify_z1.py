"""Exact d=3 P3 checks for Proposition Z.1. Python 3.9+, standard library.

Adapted from the project's 08/03 finite_graph.py, path_bits.py and one_round.py.
The tuple order is (center, first leaf, second leaf). Four zero weights per law
are omitted because draws at those endpoints have probability zero.
"""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
import json
from math import comb, factorial, prod


LAWS = {"A": (120, 60, 20), "B": (119, 66, 15),
        "C": (121, 57, 22), "E": (123, 57, 20)}
COUNTS = tuple((x, y) for x in range(1, 8) for y in range(1, 9 - x))
CUT = F(101, 99)  # (H-L)/(H+L) <= 1/100 if and only if H/L <= CUT.
ROLES = {"shared": (0, 0, 0), "center": (0, 1, 1), "independent": (0, 1, 2)}


@lru_cache(None)
def occupancy(p, m):
    """A_m, B_m and C_m by the multinomial occupancy formula in bitproof.tex."""
    totals = [0, 0, 0]
    mass = 0
    for i in range(m + 1):
        for j in range(m - i + 1):
            n = (i, j, m - i - j)
            weight = factorial(m) // prod(factorial(k) for k in n)
            weight *= prod(x**k for x, k in zip(p, n))
            mass += weight
            z = sum(k**4 for k in n)
            y = sum(k**4 * (k - 1) for k in n)
            totals[0] += weight * z
            totals[1] += weight * y
            totals[2] += weight * (z * sum(k * (k - 1) for k in n) - 2 * y)
    assert mass == 200**m
    return tuple(F(t, mass * prod(m - j for j in range(k))) if m >= k else F(0)
                 for k, t in enumerate(totals, 1))


def occupancy_mean(laws, x, y):
    a, b, c = occupancy(laws[0], x + y)
    total = 0
    for i, j, u, v in ((1, 2, x, y), (2, 1, y, x)):
        l, h, q = occupancy(laws[i], u)
        s2 = F(sum(z*z for z in laws[j]), 200**2)
        total += u*l*a + u*(u-1)*(l*b+h*a+h*b) + u*(u-1)*(u-2)*q*c
        total += u*v*l*(b+(v-1)*s2*c)
    return 2 * total


@lru_cache(None)
def local(p, m, kind):
    """Event-conditioned numerator at one block, with denominator 200**m."""
    def moment(x, n, shift):
        return sum(comb(n, k) * x**k * (200-x)**(n-k) * (k+shift)**3
                   for k in range(n+1))

    s2 = sum(x*x for x in p)
    if kind == "one":
        return 200**m
    if kind == "eq":
        return s2 * 200**(m-2)
    if kind == "endpoint":
        return sum(x * moment(x, m-1, 1) for x in p)
    if kind == "linked":
        return sum(x*x * moment(x, m-2, 2) for x in p)
    assert kind == "extra" and m >= 3
    return sum(x * (x*x * moment(x, m-3, 3) + (s2-x*x) * moment(x, m-3, 1))
               for x in p)


@lru_cache(None)
def walks(x, y):
    """Enumerate oriented three-event walks, retaining backtracks by event ID."""
    adj = [[], [], []]
    for event, leaf in enumerate([1]*x + [2]*y):
        adj[0].append((leaf, event))
        adj[leaf].append((0, event))
    cases = Counter()
    for a in range(3):
        for b, e in adj[a]:
            for c, f in adj[b]:
                for g, h in adj[c]:
                    assert a != g  # P3 is bipartite.
                    kinds = ["one"] * 3
                    kinds[a] = kinds[g] = "endpoint"
                    for u, j, k in ((b, e, f), (c, f, h)):
                        if j == k:
                            continue
                        if u in (a, g):
                            outer = e if u == a else h
                            kinds[u] = "linked" if outer in (j, k) else "extra"
                        else:
                            kinds[u] = "eq"
                    cases[tuple(kinds)] += 1
    return cases


def event_mean(laws, x, y):
    degrees = (x+y, x, y)
    value = sum(n * prod(local(p, m, k) for p, m, k in zip(laws, degrees, kinds))
                for kinds, n in walks(x, y).items())
    return F(value, 200**sum(degrees))


def table():
    results = {}
    for triple in product(LAWS, repeat=3):
        laws = tuple(LAWS[s] for s in triple)
        row = {}
        for w in COUNTS:
            value = event_mean(laws, *w)
            assert value > 0 and value == occupancy_mean(laws, *w), (triple, w)
            row[w] = value
        results["".join(triple)] = row
    return results


def pair_ratios(values):
    # Each decoder sees the count pair. Compare two inputs only at equal counts.
    ratios = {}
    for a, b in combinations(values, 2):
        best = F(0)
        for w in COUNTS:
            l, h = sorted((values[a][w], values[b][w]))
            if h * best.denominator > l * best.numerator:
                best = h / l
                witness = w
        ratios[a, b] = best, witness
    return ratios


def optimize(symbols, roles, pairs):
    # Normalize the output on A to zero, independently for every distinct map.
    codes = ["0" + "".join(bits) for bits in product("01", repeat=len(symbols)-1)]
    scores = []
    for assignment in product(codes, repeat=len(set(roles))):
        maps = tuple(assignment[r] for r in roles)
        messages = {"".join(t): tuple(code[symbols.index(s)] for code, s in zip(maps, t))
                    for t in product(symbols, repeat=3)}
        collisions = [(r, a, b, w) for (a, b), (r, w) in pairs
                      if messages[a] == messages[b]]
        worst = max(collisions)
        scores.append((worst[0], maps, worst[1:], sum(r > CUT for r, *_ in collisions)))
    ratio, maps, (a, b, w), _ = min(scores)
    error = (ratio-1) / (ratio+1)
    return {
        "assignments": len(scores),
        "passing": sum(r <= CUT for r, *_ in scores),
        "min_conflicting_pairs_merged": min(s[-1] for s in scores),
        "optimal_maps": maps,
        "worst_pair": [a, b], "counts": w,
        "ratio_exact": str(ratio), "relative_error_exact": str(error),
        "error_percent": float(100 * error),
        "minimum_bits_at_1pct": 1 if ratio <= CUT else 2,
    }


def verify():
    if not __debug__:
        raise RuntimeError("Run without -O to enable exact checks.")
    values = table()
    assert len(COUNTS) == 28 and len(values) == 64
    ratios = pair_ratios(values)
    output = {"graph": "P3", "d": 3, "target_percent": 1,
              "checked_means": len(COUNTS) * len(values), "catalogs": {}}
    for symbols in ("ABC", "ABCE"):
        pairs = [(ab, rw) for ab, rw in ratios.items() if set("".join(ab)) <= set(symbols)]
        zero = max(r for _, (r, _) in pairs)
        assert zero > CUT  # Zero bits fail. Two bits always suffice by direct indexing.
        results = {name: optimize(symbols, roles, pairs) for name, roles in ROLES.items()}
        conflicts = sum(r > CUT for _, (r, _) in pairs)
        output["catalogs"][symbols] = {
            "conflicting_pairs": conflicts, "zero_bit_ratio_exact": str(zero),
            "one_bit": results}
        if symbols == "ABC":
            assert conflicts == 135
            def localbit(s, h):
                x = max(LAWS[s]) - 120
                return str(max(0, x+h-2) + max(0, -x+1-h))
            maps = tuple("".join(localbit(s, h) for s in symbols) for h in (2, 1, 1))
            assert maps == ("001", "010", "010")
            assert results["shared"]["min_conflicting_pairs_merged"] == 9
            assert F(results["shared"]["ratio_exact"]) == F(
                232180605396077803139297891801, 225850238494724096000000000000)
            for name in ("center", "independent"):
                assert results[name]["passing"] == 1 and results[name]["optimal_maps"] == maps
                assert F(results[name]["ratio_exact"]) == F(
                    230233040783067368020524348737, 225850238494724096000000000000)
        else:
            assert all(row["passing"] == 0 for row in results.values())
            assert len({row["ratio_exact"] for row in results.values()}) == 1
            assert round(results["shared"]["error_percent"], 4) == 1.5561
            for pos, w in enumerate(((7, 1), (7, 1), (1, 7))):
                def isolated(symbol):
                    return values["A"*pos + symbol + "A"*(2-pos)][w]
                assert all(100 * isolated("E") > 105 * isolated(s) for s in "ABC")
    return output


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, allow_nan=False))
