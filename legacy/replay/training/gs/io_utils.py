"""Atomic writes and file locking."""
import csv
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def atomic(path, binary=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {} if binary else {"encoding": "utf-8", "newline": ""}
    f = tempfile.NamedTemporaryFile(mode="wb" if binary else "w", dir=path.parent,
                                    prefix="." + path.name + ".", delete=False, **kwargs)
    try:
        with f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, path)
    finally:
        Path(f.name).unlink(missing_ok=True)


def write_json(path, obj):
    with atomic(path) as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def read_json(path):
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"Empty table for {path}")
    with atomic(path) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def signature(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


@contextmanager
def exclusive(path):
    """Acquire an exclusive output lock for this process."""
    import fcntl
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Lock held at {path}. Check active processes.") from exc
        yield


def verify_result(folder, run, dataset_sha, training=None):
    """Check an existing run before resuming."""
    rec = read_json(folder / "metrics.json")
    if (rec["data_sha256"] != dataset_sha or rec["run"] != run
            or training is not None and rec["training"] != training):
        raise RuntimeError(f"Mismatched results for {folder}")
    if set(rec["metrics"]) != {"seen", "heldout", "all", "skew_top10"}:
        raise RuntimeError(f"Missing evaluation groups for {folder}")
    for name in ("test.npz", "state.pt", "history.csv"):
        if not (folder/name).is_file() or digest(folder/name) != rec["hashes"][name]:
            raise RuntimeError(f"Missing result or checksum mismatch at {folder/name}")
    return rec
