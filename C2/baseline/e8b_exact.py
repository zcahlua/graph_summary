"""Exact calibration certificates for T_A and the five-dimensional task.

Features U are normalized to [-1,1], X=1.02+.02U. The proof and the distinction
between three risks are in 01_E8b_判据与优化复核.md. Public and stored model
coefficients are interpreted in real arithmetic (stored floats as exact dyadics).
This module is only used after training. It does not choose checkpoints.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, permutations, product
from math import lcm

import numpy as np

import verify_mse
import verify_structure as structure

N = range(5)
THRESHOLD = F(1, 100)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def risk(r):
    return dict(exact=str(r), percent=float(100*r), passes=bool(r <= THRESHOLD))


@lru_cache(None)
def rational_operator(s):
    check(s in (1, 3), "unsupported public operator")
    m = verify_mse.matrix(structure.tree(), s)
    den = lcm(*(x.denominator for row in m for x in row))
    integer = np.array([[int(x*den) for x in row] for row in m], dtype=np.int64)
    check(np.all(integer >= 0) and np.all(integer.sum(1) == den), "not stochastic")
    integer.flags.writeable = False
    return integer, den


def masses(s, roles):
    check(len(roles) == 21 and all(k in N for k in roles), "bad role vector")
    m, den = rational_operator(s)
    return m @ np.eye(5, dtype=np.int64)[list(roles)], den


@lru_cache(None)
def representatives(width):
    """Unordered omitted coordinates per role. Keep one per coordinate orbit."""
    check(width in (3, 4, 5), "unsupported width")
    pairs = list(combinations(N, 5-width))
    maps = np.asarray([[pairs.index(tuple(sorted(perm[j] for j in pair)))
                        for pair in pairs] for perm in permutations(N)])
    masks = np.asarray([[int(j in pair) for j in N] for pair in pairs], dtype=np.int64)
    seen, reps = set(), []
    for assignment in product(range(len(pairs)), repeat=5):
        if assignment not in seen:
            reps.append(assignment)
            seen.update(map(tuple, maps[:, assignment].tolist()))
    check(len(seen) == len(pairs)**5, "missing omission tables")
    return masks[np.array(reps)]


@lru_cache(None)
def role_bound(s, t, width):
    """The best over ALL continuous local encoders, using the J.5 criterion."""
    w, den = masses(s, t)
    candidates = representatives(width)
    bad = (w @ candidates).max((1, 2))
    best = int(bad.argmin())
    p = F(int(bad[best]), den)
    delta = p/(50+p)
    omitted = [np.flatnonzero(row).tolist() for row in candidates[best]]
    return dict(**risk(delta), max_mass=str(p), omissions=omitted,
                coordinate_orbits=len(candidates))


def independent_rows(a):
    basic, pivots, indices = [], [], []
    for i, row in enumerate(a):
        r = row[:]
        for b, j in zip(basic, pivots):
            if r[j]:
                r = [v-r[j]*u for v, u in zip(r, b)]
        j = next((j for j, x in enumerate(r) if x), None)
        if j is not None:
            basic.append([x/r[j] for x in r])
            pivots.append(j)
            indices.append(i)
    return indices


def inverse(a):
    n = len(a)
    u = [row[:] + [F(i == j) for j in range(n)] for i, row in enumerate(a)]
    for j in range(n):
        p = next((k for k in range(j, n) if u[k][j]), None)
        if p is None:
            return None
        u[j], u[p] = u[p], u[j]
        u[j] = [x/u[j][j] for x in u[j]]
        for i in range(n):
            if i != j and u[i][j]:
                u[i] = [x-u[i][j]*y for x, y in zip(u[i], u[j])]
    return [row[n:] for row in u]


def dot(x, y):
    return sum((a*b for a, b in zip(x, y)), F(0))


def rational2(a):
    return [[F(float(x)) for x in row] for row in a]


def local_message(encoder):
    """Both a cube-kernel maximizer and a matching l1 row approximation for each j.

    Exact witness equality, not solver tolerance, certifies optimality. Handles
    redundant rows including the all-zero encoder. At most 5 variables.
    """
    a = rational2(encoder)
    check(len(a) > 0 and all(len(r) == 5 for r in a), "encoder shape")
    idx = independent_rows(a)
    rank = len(idx)
    lo = [F(0)]*5
    hi = [F(1)]*5
    q = [[F(0)]*5 for _ in N]
    lam = [[F(0)]*len(a) for _ in N]
    for basis in combinations(N, rank):
        free = [j for j in N if j not in basis]
        inv = inverse([[a[i][j] for j in basis] for i in idx])
        if inv is None:
            continue
        # Interpolate unit row j at the selected basis columns.
        for h, j in enumerate(basis):
            coeff = [F(0)]*len(a)
            for i, x in zip(idx, inv[h]):
                coeff[i] = x
            err = sum(abs(dot(coeff, col)-int(i == j)) for i, col in enumerate(zip(*a)))
            if err < hi[j]:
                hi[j], lam[j] = err, coeff
        # Maximize |q_j| at a vertex of the kernel section of the cube.
        for signs in product((-1, 1), repeat=len(free)):
            rhs = [-dot([a[i][j] for j in free], signs) for i in idx]
            candidate = [F(0)]*5
            for j, sign in zip(free, signs):
                candidate[j] = F(sign)
            for j, row in zip(basis, inv):
                candidate[j] = dot(row, rhs)
            if max(map(abs, candidate)) > 1:
                continue
            for j, x in enumerate(candidate):
                if abs(x) > lo[j]:
                    lo[j] = abs(x)
                    q[j] = candidate[:] if x > 0 else [-u for u in candidate]
    for j in N:
        check(q[j][j] == lo[j] == hi[j], "primal/dual radii disagree")
        check(max(map(abs, q[j])) <= 1 and all(dot(r, q[j]) == 0 for r in a),
              "invalid kernel witness")
        check(sum(abs(dot(lam[j], col)-int(h == j)) for h, col in enumerate(zip(*a))) == lo[j],
              "invalid dual witness")
    return rank, lo, q, lam


def message_bound(s, t, encoders):
    """Best possible decoder on these exact linear messages plus affine witness."""
    w, den = masses(s, t)
    check(len(encoders) == 5, "expected five encoders")
    ranks, d, q, lam = zip(*(local_message(e) for e in encoders))
    mass, v, j = max((dot(list(map(int, row)), [d[k][j] for k in N])/den, v, j)
                     for v, row in enumerate(w) for j in N)
    r = mass/(50+mass)
    # In normalized coordinates the optimal decoder is (1-r)*lambda @ z - r.
    dec = np.array([[[float((1-r)*x) for x in row] for row in table] for table in lam])
    bias = np.full((5, 5), -float(r))
    check(np.isfinite(dec).all(), "optimal decoder overflows float representation")
    cert = dict(**risk(r), max_mass=str(mass), row=v, coordinate=j, ranks=ranks,
                radii=[[str(x) for x in row] for row in d],
                kernel=[[str(x) for x in table[j]] for table in q],
                dual=[[[str(x) for x in row] for row in table] for table in lam])
    return cert, dec, bias


def affine_bound(s, t, E, D, b):
    """Exact worst relative error of the actual stored affine reconstruction.

    A maximum of each signed linear fraction has an endpoint optimizer. For the
    target coordinate it suffices to flip prefixes in decreasing slope order.
    This also works when some roles are unused or several slopes tie.
    """
    w, den = masses(s, t)
    e = list(map(rational2, E))
    d = list(map(rational2, D))
    offsets = rational2(b)
    residual = [[[dot(d[k][j], col)-int(h == j) for h, col in enumerate(zip(*e[k]))]
                 for j in N] for k in N]
    best = None
    for j, sign in product(N, (-1, 1)):
        slopes = [sign*residual[k][j][j] for k in N]
        terms = [sign*offsets[k][j] - slopes[k] +
                 sum(abs(x) for h, x in enumerate(residual[k][j]) if h != j) for k in N]
        order = sorted(N, key=lambda k: -slopes[k])
        for v, row in enumerate(w):
            weights = list(map(int, row))
            num, div = dot(weights, terms), 50*den
            for n in range(6):
                current = num/div
                if best is None or current > best[0]:
                    best = (current, v, j, sign, set(order[:n]))
                if n < 5:
                    k = order[n]
                    num += 2*weights[k]*slopes[k]
                    div += 2*weights[k]
    ratio, v, j, sign, high = best
    u = [[1 if sign*x >= 0 else -1 for x in residual[k][j]] for k in N]
    for k in N:
        u[k][j] = 1 if k in high else -1
    # Re-evaluate the witness using separate encode / decode operations.
    z = [[dot(r, u[k]) for r in e[k]] for k in N]
    prediction = [dot(d[k][j], z[k])+offsets[k][j] for k in N]
    target = [u[k][j] for k in N]
    truth = 51 + dot(list(map(int, w[v])), target)/den
    estimate = 51 + dot(list(map(int, w[v])), prediction)/den
    check(abs(estimate-truth)/truth == ratio, "explicit endpoint misses affine bound")
    return dict(**risk(ratio), row=v, coordinate=j, sign=sign, input_by_role=u,
                target=str(truth/50), prediction=str(estimate/50))
