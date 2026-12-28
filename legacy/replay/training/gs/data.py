"""Synthetic data with separate generators for inputs and query assignments."""
import math
import time
from itertools import combinations
import numpy as np
from .graphs import EDGES, size
from .io_utils import atomic, digest, read_json, write_json
from .targets import Oracle

FAMILIES = ("mixture", "dir01", "dir1", "dir10", "box", "multiscale", "matched")


def count_pool(graph, d, cap, rng):
    """Enumerate all positive counts on the path, with sampling available on larger supports."""
    edges = len(EDGES[graph])
    budget = 2*d+2
    possible = math.comb(budget, edges)
    if possible < 10:
        raise ValueError("Too few admissible queries")
    if graph == "P3" or possible <= cap:
        cuts = np.array(list(combinations(range(1, budget+1), edges)), dtype=np.int64)
        return np.diff(cuts, axis=1, prepend=0)
    selected = {tuple([1]*edges)}
    for i in range(edges):
        w = [1]*edges
        w[i] = budget-edges+1
        selected.add(tuple(w))
    while len(selected) < cap:
        cuts = np.sort(rng.choice(budget, edges, replace=False) + 1)
        selected.add(tuple(np.diff(cuts, prepend=0).tolist()))
    return np.asarray(sorted(selected), dtype=np.int64)


def split_queries(w, rng):
    """Sort by total and skew, shuffle locally and allocate groups of ten in a 7/1/2 split."""
    skew = w.max(1) / w.sum(1)
    order = np.lexsort((rng.random(len(w)), skew, w.sum(1)))
    flags = np.zeros(len(w), dtype=np.int64)
    for start in range(0, len(order), 10):
        group = rng.permutation(order[start:start+10])
        flags[group[7:8]] = 1
        flags[group[8:]] = 2
    return flags


def assign_queries(eligible, rows, repeats, rng):
    """Assign distinct queries within each row."""
    count = min(len(eligible), repeats)
    batches = max(1, len(eligible)//count)
    labels = np.empty((rows, count), dtype=np.int64)
    for start in range(0, rows, batches):
        n = min(batches, rows-start)
        labels[start:start+n] = rng.permutation(eligible)[:n*count].reshape(n, count)
    return labels


def sample_laws(family, rows, blocks, n, rng):
    """Sample one law per block and permute its coordinates independently."""
    shape = (rows, blocks, n)
    if family in ("dir01", "dir1", "dir10", "mixture"):
        alpha = {"dir01": .1, "dir1": 1., "dir10": 10.}.get(family)
        if alpha is None:
            alpha = rng.permutation(np.resize([.1, 1., 10.], rows))[:, None, None]
        x = rng.gamma(alpha, 1., size=shape)
    elif family == "box":
        z = rng.uniform(-1., 1., size=shape)
        z -= z.mean(axis=-1, keepdims=True)
        radius = rng.uniform(.01, .30, size=(rows, blocks, 1))
        x = 1. + radius*z/np.max(np.abs(z), axis=-1, keepdims=True)
    elif family == "multiscale":
        band = rng.integers(0, 3, size=shape)
        band[..., :3] = [0, 1, 2]
        x = np.exp(-np.log(8.) * band + rng.uniform(-.2, .2, size=shape))
    elif family == "matched":
        if n < 8 or rows % 2:
            raise ValueError("Matched needs n>=8 and even split sizes")
        base = rng.uniform(.05, 2., size=(rows//2, blocks, n))
        x = np.repeat(base, 2, axis=0)
        pair = np.array([[1, 2, 4, 7, 8, 11, 13, 14], [0, 3, 5, 6, 9, 10, 12, 15]])
        for i in range(rows//2):
            v = i % blocks
            x[2*i:2*i+2, v, :8] = rng.uniform(.3, 1.8)*pair + rng.uniform(.01, .5)
    else:
        raise ValueError(f"Unknown law family {family}")
    p = x/x.sum(axis=-1, keepdims=True)
    return rng.permuted(p, axis=-1)


def make_data(graph, d, family, config):
    n, blocks = 2*d+1, size(graph)
    
    key = [config["data_seed"], blocks, d]
    rng = np.random.default_rng(key)
    w = count_pool(graph, d, config["query_cap"], rng)
    flags = split_queries(w, rng)
    oracle = Oracle(graph, d, w)
    test_ids = np.arange(len(w), dtype=np.int64)
    ref = oracle.log_f(np.full((1, blocks, n), 1./n), test_ids)[0]
    arr = {"w": w, "flags": flags, "reference": ref}
    all_p = []
    for split, name in enumerate(("train", "valid", "test")):
        rows = config[name+"_rows"]
        p_rng = np.random.default_rng(key+[FAMILIES.index(family), split])
        p = sample_laws(family, rows, blocks, n, p_rng)
        if split == 2:
            ids = np.broadcast_to(test_ids, (rows, len(w)))
        else:
            ids = assign_queries(np.flatnonzero(flags == split), rows, config["repeats"], rng)
        labels = oracle.log_f(p, ids) - ref[ids]
        arr[name+"_p"], arr[name+"_ids"], arr[name+"_y"] = p, ids, labels
        keys = set(map(bytes, np.sort(p, axis=-1)))
        if any(keys & previous for previous in all_p):
            raise ValueError("Probability triple repeated across splits")
        all_p.append(keys)
    arr["seen"] = np.isin(test_ids, np.unique(arr["train_ids"]))
    return arr


def dataset(folder, graph, d, family, config):
    target, record = folder / "data.npz", folder / "data.json"
    if record.exists():
        info = read_json(record)
        if (info["graph"], info["d"], info["family"], info["settings"]) != (graph, d, family, config):
            raise RuntimeError("Cache configuration mismatch. Use a new directory.")
        if not target.exists() or info["sha256"] != digest(target):
            raise RuntimeError(f"Data verification failed for {target}. Use a new directory.")
        with np.load(target, allow_pickle=False) as saved:
            return {k: saved[k] for k in saved.files}
    start = time.perf_counter()
    arr = make_data(graph, d, family, config)
    with atomic(target, binary=True) as f:
        np.savez(f, **arr)
    possible = math.comb(2*d+2, len(EDGES[graph]))
    write_json(record, dict(graph=graph, edges=EDGES[graph], d=d, family=family,
                            settings=config, sha256=digest(target),
                            possible_counts=possible, evaluated_counts=len(arr["w"]),
                            all_counts=possible == len(arr["w"]),
                            train_queries_per_tuple=arr["train_ids"].shape[1],
                            valid_queries_per_tuple=arr["valid_ids"].shape[1],
                            train_seen=int(arr["seen"].sum()),
                            reserved=int((arr["flags"] == 2).sum()),
                            label_seconds=time.perf_counter()-start,
                            dtype="float64", target="log(F) - log(F_uniform)"))
    return arr
