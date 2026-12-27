"""Strict evidence encoding and small content-addressed file operations."""
from __future__ import annotations
import contextlib
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import tempfile
import time
import uuid
import numpy as np


class EvidenceError(RuntimeError):
    pass


class PrerequisiteBlocked(EvidenceError):
    def __init__(self, reason, *, category="missing_artifact", details=None):
        super().__init__(reason)
        self.category = category
        self.details = details or {}


class BudgetExhausted(EvidenceError):
    pass


def plain(value):
    """Do not silently invent zeros for undefined/nonfinite numerical values."""
    if dataclasses.is_dataclass(value):
        return plain(dataclasses.asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise EvidenceError("Nonfinite numerical evidence requires null plus an explicit reason")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "detach"):
        return plain(value.detach().cpu().numpy())
    raise TypeError(f"Unsupported public evidence type: {type(value).__name__}")


def canonical(value):
    return json.dumps(plain(value), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def hash_file(path, chunk_size=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk_size), b""):
            h.update(block)
    return h.hexdigest()


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    with open(temp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def atomic_json(path, value):
    atomic_bytes(path, canonical(value) + b"\n")


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def slug(name):
    return {"μPRL": "muprl", "µPRL": "muprl"}.get(name, name.lower().replace("-", "_").replace(" ", "_"))


def seed_from(*parts):
    return int(digest(parts)[:16], 16) % (2**32 - 1)


def hardware():
    import importlib.metadata as im
    import torch
    packages = {}
    for name in ("numpy", "torch", "gymnasium", "scipy", "scikit-learn", "pandas"):
        try:
            packages[name] = im.version(name)
        except im.PackageNotFoundError:
            packages[name] = None
    d = {"platform": platform.platform(), "python": platform.python_version(),
         "cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads(),
         "cuda_available": torch.cuda.is_available(), "packages": packages}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        d.update(device=p.name, gpu_memory_bytes=p.total_memory,
                 cuda_version=torch.version.cuda)
    else:
        d["device"] = "cpu"
    d["hardware_id"] = digest(d)
    return d


def synchronize(device=None):
    import torch
    if torch.cuda.is_available() and (device is None or str(device).startswith("cuda")):
        torch.cuda.synchronize(device)


@contextlib.contextmanager
def isolated_torch_seed(seed):
    """Keep tester-fitting draws out of the subject/controller RNG stream."""
    import torch
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
        torch.manual_seed(int(seed))
        yield

