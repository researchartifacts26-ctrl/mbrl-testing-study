"""Checksummed data IO. No executable pickle is used for campaign state."""
from __future__ import annotations
import base64
import gzip
import hashlib
import io
import json
import math
import os
import tempfile
from pathlib import Path
import numpy as np


class IntegrityError(RuntimeError):
    pass


def pack(value):
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError("Object arrays are not a portable checkpoint")
        stream = io.BytesIO()
        np.save(stream, value, allow_pickle=False)
        return {"__ndarray__": base64.b64encode(stream.getvalue()).decode("ascii")}
    if isinstance(value, np.generic):
        return pack(value.item())
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        return pack(value.detach().cpu().numpy())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return {"__tuple__": [pack(v) for v in value]}
    if isinstance(value, set):
        return {"__set__": [pack(v) for v in sorted(value, key=str)]}
    if isinstance(value, dict):
        if all(isinstance(k, str) for k in value):
            return {k: pack(v) for k, v in value.items()}
        return {"__mapping__": [[pack(k), pack(v)] for k, v in value.items()]}
    if isinstance(value, list):
        return [pack(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Nonfinite JSON value; use null plus a reason")
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"Unsupported checkpoint type: {type(value).__name__}; export numerical state explicitly")


def unpack(value):
    if isinstance(value, list):
        return [unpack(v) for v in value]
    if not isinstance(value, dict):
        return value
    if set(value) == {"__ndarray__"}:
        return np.load(io.BytesIO(base64.b64decode(value["__ndarray__"])), allow_pickle=False)
    if set(value) == {"__tuple__"}:
        return tuple(unpack(v) for v in value["__tuple__"])
    if set(value) == {"__set__"}:
        return set(unpack(v) for v in value["__set__"])
    if set(value) == {"__mapping__"}:
        return {unpack(k): unpack(v) for k, v in value["__mapping__"]}
    return {k: unpack(v) for k, v in value.items()}


def canonical_bytes(value):
    return json.dumps(pack(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".pending_", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def write_json(path, value):
    atomic_bytes(path, json.dumps(pack(value), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False).encode("utf-8"))


def read_json(path):
    return unpack(json.loads(Path(path).read_text("utf-8")))


def save_envelope(path, payload):
    envelope = {"sha256": digest(payload), "payload": payload}
    raw = canonical_bytes(envelope)
    atomic_bytes(path, gzip.compress(raw, mtime=0) if str(path).endswith(".gz") else raw)
    return envelope["sha256"]


def load_envelope(path):
    raw = Path(path).read_bytes()
    if str(path).endswith(".gz"):
        raw = gzip.decompress(raw)
    envelope = unpack(json.loads(raw))
    if digest(envelope["payload"]) != envelope.get("sha256"):
        raise IntegrityError(f"Checksum mismatch: {path}")
    return envelope["payload"]

