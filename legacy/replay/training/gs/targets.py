"""Vectorized expected counts for the synthetic experiments."""
from functools import lru_cache
import numpy as np
from .graphs import EDGES, patterns, size


def shifted_power(base, exponent, q):
    """Falling-factorial coefficients computed by repeated multiplication."""
    a = np.zeros(q + 1)
    a[0] = 1.0
    diagonal = base + np.arange(q + 1, dtype=np.float64)
    for _ in range(exponent):
        b = a * diagonal
        b[1:] += a[:-1]
        a = b
    return a


@lru_cache(maxsize=8)
def kernels(d):
    q = 2*d + 2
    def falling(fixed):
        draw = np.arange(q + 1, dtype=np.float64) - fixed
        result = np.zeros((q + 1, q + 1))
        result[:, 0] = draw >= 0
        for j in range(1, q + 1):
            result[:, j] = result[:, j-1] * np.maximum(0, draw - (j-1))
        return result

    a = shifted_power(1, d, q)
    b = shifted_power(2, d, q)
    c = shifted_power(3, d, q)
    r = shifted_power(2, 2*d, q)
    f1, f2, f3 = (falling(i) for i in (1, 2, 3))
    return (a, f1*a, f2*b, f3*c, f3*a, f2*r, f2)


def local_tables(p, d, with_returns):
    """Return conditional factors indexed by block and incidence count."""
    q = 2*d + 2
    a, center, linked, extra3, extra1, diagonal, pair = kernels(d)
    flat = p.reshape(-1, p.shape[-1])
    sums = np.empty((len(flat), q+1))
    sums[:, 0] = flat.shape[1]
    power = flat.copy()
    for j in range(1, q+1):
        sums[:, j] = power.sum(axis=1)
        if j < q:
            power *= flat
    s2 = sums[:, 2:3]
    table = {
        "eq": np.broadcast_to(s2, sums.shape),
        "center": sums[:, 1:] @ center[:, :q].T,
        "linked": sums[:, 2:] @ linked[:, :q-1].T,
        "extra": sums[:, 3:] @ extra3[:, :q-2].T
                 + np.maximum(s2*sums[:, 1:q-1] - sums[:, 3:], 0) @ extra1[:, :q-2].T,
    }
    if with_returns:
        
        off = np.empty((len(flat), q-1))
        for t in range(q-1):
            j = np.arange(max(0, t-d), min(d, t)+1)
            cross = sums[:, j+1] * sums[:, t-j+1] - sums[:, t+2:t+3]
            off[:, t] = np.maximum(cross, 0) @ (a[j] * a[t-j])
        table["return"] = (sums[:, 2:] @ diagonal[:, :q-1].T
                           + off @ pair[:, :q-1].T)
    return {k: v.reshape(len(p), p.shape[1], q+1) for k, v in table.items()}


class Oracle:
    """Precompute walk multiplicities and reuse them across probability tuples."""

    def __init__(self, graph, d, counts):
        self.graph, self.d = graph, d
        if not 2 <= d <= 64:
            raise ValueError("Expected 2 <= d <= 64")
        w = np.asarray(counts)
        if (w.ndim != 2 or w.shape[1] != len(EDGES[graph]) or not len(w)
                or not np.issubdtype(w.dtype, np.integer) or np.min(w) < 1 or np.max(w) > 2*d+2
                or np.max(w.sum(1)) > 2*d+2):
            raise ValueError("Invalid count array or budget")
        self.counts = w.astype(np.int64)
        self.degrees = np.zeros((len(w), size(graph)), dtype=np.int64)
        for i, (u, v) in enumerate(EDGES[graph]):
            self.degrees[:, u] += self.counts[:, i]
            self.degrees[:, v] += self.counts[:, i]

        weights = {}
        for kinds, factors, copies in patterns(graph):
            coeff = np.full(len(w), copies, dtype=np.int64)
            for i, offset in factors:
                coeff *= self.counts[:, i] - offset
            if np.any(coeff):
                weights[kinds] = weights.get(kinds, 0) + coeff
        self.has_return = any("return" in ks for ks in weights)
        self.terms = [(tuple((v, k) for v, k in enumerate(ks) if k != "one"), wgt)
                      for ks, wgt in weights.items()]

    def log_f(self, p, query_ids, chunk=128):
        """Evaluate the natural logarithm of the conditional expectation in batches."""
        p = np.asarray(p, dtype=np.float64)
        ids = np.asarray(query_ids)
        if (p.ndim != 3 or p.shape[1] != size(self.graph) or not len(p)
                or p.shape[2] > 2*self.d+1 or np.any(p < 0)
                or not np.allclose(p.sum(-1), 1., rtol=0, atol=1e-12)):
            raise ValueError("Invalid probability law")
        if ids.ndim == 1:
            ids = np.broadcast_to(ids, (len(p), len(ids)))
        if (ids.ndim != 2 or ids.shape[0] != len(p) or not ids.size
                or not np.issubdtype(ids.dtype, np.integer)
                or ids.min() < 0 or ids.max() >= len(self.counts)):
            raise ValueError("Invalid query index")
        logf = np.empty(ids.shape, dtype=np.float64)
        step = max(1, min(chunk, 200000 // ids.shape[1]))
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for start in range(0, len(p), step):
                sel = slice(start, start+step)
                qs = ids[sel]
                tabs = local_tables(p[sel], self.d, self.has_return)
                rows = np.arange(len(qs))[:, None]
                total = np.zeros(qs.shape, dtype=np.float64)
                for parts, coef in self.terms:
                    term = coef[qs].astype(np.float64)
                    for v, kind in parts:
                        term *= tabs[kind][rows, v, self.degrees[qs, v]]
                    total += term
                logf[sel] = np.log(total)
        if not np.isfinite(logf).all():
            raise FloatingPointError("Nonfinite label")
        return logf
