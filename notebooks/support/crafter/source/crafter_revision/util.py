"""Finite evidence, content identities, bounded file operations and runtime facts."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import shutil
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path


class EvidenceError(RuntimeError):
    """An experimental precondition or evidence integrity check failed."""


class PrerequisiteMissing(EvidenceError):
    def __init__(self, message, *, artifact=None, category="missing_external_artifact"):
        super().__init__(message)
        self.artifact, self.category = artifact, category


class BudgetExhausted(RuntimeError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat()


def plain(value):
    """No silent NaN->0 or lossy stringification in research evidence."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise EvidenceError("Nonfinite JSON value; use null and an explicit reason")
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if hasattr(value, "tolist"):
        return plain(value.tolist())
    raise TypeError(f"Unsupported evidence type {type(value).__name__}")


def json_bytes(value):
    return json.dumps(plain(value), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(json_bytes(value)).hexdigest()


def scientific_reference(value):
    """Artifact IDs identify content; cache locations/timing never change a case."""
    if isinstance(value, dict):
        if "artifact_id" in value and "identity" in value:
            return {"artifact_id": value["artifact_id"], "identity": scientific_reference(value["identity"])}
        return {str(k): scientific_reference(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [scientific_reference(v) for v in value]
    return plain(value)


def stable_seed(master_seed, *parts):
    return int(digest([int(master_seed), *parts])[:16], 16) % (2**31 - 1)


def file_hash(path, heartbeat=None):
    h, count, started, last = hashlib.sha256(), 0, time.monotonic(), 0.0
    with Path(path).open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            h.update(block)
            count += len(block)
            if heartbeat and time.monotonic() - last >= 30:
                heartbeat(phase="artifact_verification", bytes_verified=count,
                          elapsed_seconds=time.monotonic() - started)
                last = time.monotonic()
    return h.hexdigest()


def atomic_bytes(path, data, *, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if immutable and path.exists():
        if path.read_bytes() != data:
            raise EvidenceError(f"Conflicting immutable artifact: {path}")
        return
    temp = path.with_name(path.name + f".{uuid.uuid4().hex}.partial")
    with temp.open("xb") as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    if immutable and path.exists():
        if path.read_bytes() != data:
            raise EvidenceError(f"Concurrent conflicting writer: {path}")
        temp.unlink()
        return
    os.replace(temp, path)
    if path.stat().st_size != len(data):
        raise OSError(f"Incomplete durable write: {path}")


def write_json(path, value, *, immutable=False):
    atomic_bytes(path, json_bytes(value), immutable=immutable)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def copy_verified(source, target, *, expected_hash=None, heartbeat=None):
    """Copy only once; verify destination before publication."""
    source, target = Path(source), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    expected_hash = expected_hash or file_hash(source, heartbeat)
    if target.exists():
        if file_hash(target, heartbeat) != expected_hash:
            raise EvidenceError(f"Incompatible existing artifact: {target}")
        return expected_hash
    temp = target.with_name(target.name + f".{uuid.uuid4().hex}.partial")
    with source.open("rb") as inp, temp.open("xb") as out:
        shutil.copyfileobj(inp, out, 8 * 1024 * 1024)
        out.flush()
        os.fsync(out.fileno())
    if file_hash(temp, heartbeat) != expected_hash:
        raise EvidenceError(f"Hash verification failed: {target}")
    os.replace(temp, target)
    return expected_hash


def hardware():
    packages = {}
    for name in ("numpy", "scipy", "pandas", "matplotlib", "jax", "jaxlib",
                 "crafter", "elements", "ninjax", "portal", "torch"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    gpu = None
    try:
        run = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=8)
        gpu = run.stdout.strip() if run.returncode == 0 else None
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    result = {"python": platform.python_version(), "platform": platform.platform(),
              "cpu_count": os.cpu_count(), "gpu": gpu, "packages": packages,
              "threads": {k: os.environ.get(k) for k in
                          ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}}
    result["hardware_id"] = digest(result)
    return result


def inside(path, parent):
    return Path(path).resolve().is_relative_to(Path(parent).resolve())


def freeze(path, definition):
    expected = {"identity": digest(definition), "definition": plain(definition)}
    path = Path(path)
    if path.exists():
        if read_json(path) != expected:
            raise EvidenceError("Scientific identity changed. Select a new STUDY_ID; prior evidence is preserved.")
    else:
        write_json(path, expected, immutable=True)
    return expected

