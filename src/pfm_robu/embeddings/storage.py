"""Only atomically published, completed files can be reused on resume."""

import hashlib
import json
import os
import re
from contextlib import contextmanager
from pathlib import Path

import h5py
import numpy as np


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def fingerprint(value) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_identity(path: Path) -> dict:
    stat = path.stat()
    return {"path": str(path.resolve()), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def safe_name(value: str) -> str:
    base = re.sub(r"[^A-Za-z0-9_.-]", "_", str(value))[:100]
    return f"{base}-{fingerprint(str(value))[:10]}"


def completed(path: Path, signature: str) -> bool:
    if not path.exists():
        return False
    with h5py.File(path, "r") as f:
        if f.attrs.get("signature") != signature:
            raise ValueError(
                f"Output provenance differs: {path}. Use a different output directory."
            )
        if not f.attrs.get("complete", False):
            raise ValueError(f"Incomplete final file: {path}")
    return True


@contextmanager
def atomic_h5(path: Path, provenance: dict):
    """Use an OS advisory lock; crashes release the lock automatically on Linux."""
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_suffix(path.suffix + ".lock")
    with lock.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError(f"Another process is writing {path}") from e
        tmp = path.with_suffix(path.suffix + ".partial")
        try:
            with h5py.File(tmp, "w") as f:
                f.attrs["provenance"] = canonical(provenance)
                f.attrs["signature"] = fingerprint(provenance)
                f.attrs["complete"] = False
                yield f
                f.attrs["complete"] = True
                f.flush()
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()
            fcntl.flock(handle, fcntl.LOCK_UN)


def append_batch(f, features, records):
    values = np.asarray(features, dtype=np.float32)
    if values.ndim != 2 or len(values) != len(records) or not np.isfinite(values).all():
        raise ValueError("Encoder must return finite [batch, dimension] features")
    if "features" not in f:
        f.create_dataset(
            "features",
            shape=(0, values.shape[1]),
            maxshape=(None, values.shape[1]),
            dtype="float32",
            chunks=True,
        )
        f.create_dataset(
            "records", shape=(0,), maxshape=(None,), dtype=h5py.string_dtype("utf-8"), chunks=True
        )
    offset = len(f["features"])
    f["features"].resize(offset + len(values), axis=0)
    f["records"].resize(offset + len(values), axis=0)
    f["features"][offset:] = values
    f["records"][offset:] = [canonical(record) for record in records]
