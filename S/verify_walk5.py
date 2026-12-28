"""Reproduce finite checks for the separate five-step walk note.

Run python3 -I -B verify_walk5.py. Python 3.9+ and standard library only.
No I/O besides printing. This is a small-case verifier, not a scalable query engine.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import product
from math import prod, expm1, log, sqrt

if not __debug__:
    raise RuntimeError("Keep assertions enabled.")

def moments(w):
    z = sum(w)
    return tuple(F(sum(v**k for v in w), z**k) for k in (2, 3))


def walk_polynomial(n, edges):
    """Enumerate oriented coarse walks of five *labeled* events.

    edges has one entry per event (parallel events retain different indices).
    Key at block v equals (exponent on S2(v), exponent on S3(v)).
    """
    adj = [[] for _ in range(n)]
    for label, (a, b) in enumerate(edges):
        assert 0 <= a < n and 0 <= b < n and a != b
        adj[a].append((b, label))
        adj[b].append((a, label))
    poly = Counter()

    def traverse(v, prefix):
        if len(prefix) < 5:
            for w, label in adj[v]:
                traverse(w, prefix + ((v, label),))
            return
        equalities = defaultdict(list)
        for k in range(1, 5):
            w, new = prefix[k]
            previous = prefix[k - 1][1]
            if new != previous:
                equalities[w].append({new, previous})
        powers = [[0, 0] for _ in range(n)]
        for w, pairs in equalities.items():
            assert len(pairs) <= 2
            if len(pairs) == 2 and pairs[0] & pairs[1]:
                pairs = [pairs[0] | pairs[1]]
            for group in pairs:
                assert len(group) in (2, 3)
                powers[w][len(group) - 2] += 1
        assert sum(a + 2*b for a, b in powers) <= 4
        poly[tuple(map(tuple, powers))] += 1

    for v in range(n):
        traverse(v, ())
    return poly


def evaluate(poly, summaries):
    return sum(count * prod(s**a * t**b for (s, t), (a, b) in zip(summaries, powers))
               for powers, count in poly.items())


def direct(weights, edges):
    """Independently sum over endpoint realizations and apply M five times."""
    spaces = [range(len(weights[v])) for edge in edges for v in edge]
    denominator = prod(sum(weights[v]) for edge in edges for v in edge)
    numerator = 0
    for draws in product(*spaces):
        fine = []
        factor = 1
        for k, (u, v) in enumerate(edges):
            i, j = draws[2*k:2*k+2]
            fine.append(((u, i), (v, j)))
            factor *= weights[u][i] * weights[v][j]
        state = {v: 1 for e in fine for v in e}
        for _ in range(5):
            new = defaultdict(int)
            for u, v in fine:
                new[u] += state[v]
                new[v] += state[u]
            state = new
        numerator += factor * sum(state.values())
    return F(numerator, denominator)


def p3_value(k, s, t):
    if k == 1:
        return 4 + 12*s
    assert k == 3
    return 36*(3 + 37*s + 44*t + 24*s*s)


def verify_formula():
    laws = [(2, 6, 9), (3, 6), (1, 3), (2, 3)]
    A, B, C, D, T = (0, 1), (0, 2), (0, 3), (1, 2), (2, 3)
    examples = [[A,A,B], [A,B,C], [A,D,B], [A,D,B,T], [A,B,B,C], [A,B,B,A,C]]
    for e in examples:
        n = max(max(uv) for uv in e) + 1
        poly = walk_polynomial(n, e)
        assert evaluate(poly, list(map(moments, laws[:n]))) == direct(laws[:n], e)
    print("Six event graphs: moment expansion matched independent endpoint enumeration.")

    centers = [(1,), (1,1), (3,7), (6,3,1), (4,7,11,9,2), (1,1,1,1,1),
               (2,4,8,16), (67,21,4,4,4)]
    for k in (1, 3):
        e = [A]*k + [B]*k
        poly = walk_polynomial(3, e)
        # At point-mass leaves every factor equals 1.
        symbolic = Counter()
        for powers, count in poly.items():
            symbolic[powers[0]] += count
        target = {(0,0):4, (1,0):12} if k == 1 else {
            (0,0):108, (1,0):1332, (0,1):1584, (2,0):864}
        assert symbolic == target
        for w in centers:
            laws = [w, (1,), (1,)]
            answer = p3_value(k, *moments(w))
            assert answer == evaluate(poly, list(map(moments, laws))) == direct(laws, e)
    print("P3: both symbolic coefficient lists and all 16 independent evaluations passed.")


def verify_bounds():
    s0, s1 = F(12, 25), F(1, 2)
    a0, a1 = F(1, 2), F(2, 3)
    # Monotonicity on [a0,a1] of a^2 + (1-a)^2/j, j=1,4, is elementary.
    assert a1**2+(1-a1)**2/4 == F(17, 36) < s0
    assert a0**2+(1-a0)**2 == s1
    ratios = (p3_value(1,s1,0)/p3_value(1,s0,0),
              p3_value(3,s0,a1**3)/p3_value(3,s1,s1/2))
    assert ratios == (F(125, 122), F(1327274, 1299375))
    for r in ratios:
        assert 99*r > 101
        print("Opposite-face ratio lower bound", r, "=", round(float(r), 9))
    print("The continuous scalar obstruction uses the intermediate value theorem in the note.")


# A count-independent, role-independent, 16-bit quantizer for n <= 33.
N, BINS = 33, 716
CODES = [(i,j) for i in range(BINS) for j in range(3*i//4, i+1)]
INDEX = {pair: k for k, pair in enumerate(CODES)}


def bin_number(s, order):
    """floor(-BINS log(s) / ((order-1) log N)), clamped. Exact for rational s."""
    assert F(1, N**(order-1)) <= s <= 1
    lo, hi = 0, BINS
    x = s.numerator**BINS
    y = s.denominator**BINS
    while hi-lo > 1:
        mid = (lo+hi)//2
        if x * N**((order-1)*mid) <= y:
            lo = mid
        else:
            hi = mid
    return lo


def encode(weights):
    assert len(weights) <= N and min(weights) >= 0 and sum(weights) > 0
    s, t = moments(weights)
    label = INDEX[bin_number(s, 2), bin_number(t, 3)]
    return label.to_bytes(2, "big")


def decode(message):
    """Floating-point illustration. The proof uses the ideal geometric midpoints."""
    if len(message) != 2:
        raise ValueError("Expected exactly two bytes")
    k = int.from_bytes(message, "big")
    if k >= len(CODES):
        raise ValueError("Unassigned code")
    i, j = CODES[k]
    return N**(-(i+0.5)/BINS), N**(-(2*j+1)/BINS)


def verify_bits():
    assert len(CODES) == len(INDEX) == 64977 < 2**16
    assert N**2 * 100**BINS < 101**BINS
    for k, ij in enumerate(CODES):
        assert INDEX[ij] == k and int.from_bytes(k.to_bytes(2, "big"), "big") == k
    assert INDEX[0,0] == 0 and INDEX[BINS-1,BINS-1] == 64976
    assert encode((1,)) == bytes(2)
    assert int.from_bytes(encode((1,)*N), "big") == 64976
    print("Codebook size", len(CODES), "of 65536. Ideal relative error upper bound (%)",
          round(100*expm1(2*log(N)/BINS), 9))
    poly = walk_polynomial(3, [(0,1)]*3 + [(0,2)]*3)
    laws = [(1,), (1,)*33, (3,7), (6,3,1), (4,7,11,9,2), (67,21,4,4,4)]
    exact = {w:moments(w) for w in laws}
    approx = {w:decode(encode(w)) for w in laws}
    for x in product(laws, repeat=3):
        f = evaluate(poly, [exact[w] for w in x])
        g = evaluate(poly, [approx[w] for w in x])
        assert abs(g / float(f) - 1) < 0.01
    print("All 216 small numerical codec examples passed. These do not replace the bound.")


def verify_gcn():
    d = [2,3,3,3,2]
    x = [sum(1/sqrt(k*t) for j,t in enumerate(d) if abs(i-j) <= 1)
         for i,k in enumerate(d)]
    assert [v>1.04 for v in x] == [False,True,False,True,False]
    print("P5, one symmetric GCN layer after degree computation:", [round(v, 6) for v in x])


if __name__ == "__main__":
    verify_formula()
    verify_bounds()
    verify_bits()
    verify_gcn()
