"""Bounded, link-safe reads and atomic reporting-only writes."""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import os
import stat
import uuid
from datetime import datetime, timezone
from pathlib import Path

from . import schema


class EvidenceError(RuntimeError):
    pass


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def safe_path(root, relative, *, must_exist=True):
    schema.safe_relative_path(relative)
    root = Path(root).absolute()
    if not root.is_dir() or root.is_symlink():
        raise EvidenceError("Missing or unsafe input root: " + str(root))
    path = root
    for part in relative.split("/"):
        path = path / part
        if path.is_symlink():
            raise EvidenceError("Evidence symlinks are not followed: " + str(path))
    if must_exist and not path.is_file():
        raise EvidenceError("Required saved file is absent: " + str(path))
    path.resolve().relative_to(root.resolve())
    return path


def read_bytes(root, relative, limit=64 * 1024 * 1024):
    path = safe_path(root, relative)
    before = path.stat()
    if before.st_size > limit:
        raise EvidenceError("Input exceeds the explicit byte limit: " + relative)
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(descriptor, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise EvidenceError("Input is not a regular file: " + relative)
        data = stream.read(limit + 1)
    after = path.stat()
    if len(data) > limit or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise EvidenceError("Evidence changed while being read: " + relative)
    return data


def read_json(root, relative, *, envelope=False, limit=64 * 1024 * 1024):
    data = read_bytes(root, relative, limit)
    load = schema.load_envelope_bytes if envelope else schema.decode_json_bytes
    return load(data, max_uncompressed_bytes=limit)


def assert_writable(path):
    path = Path(path).absolute()
    for part in reversed(path.parents):
        if part.is_symlink() or (part.exists() and not part.is_dir()):
            raise EvidenceError("Unsafe output ancestor: " + str(part))
    if path.is_symlink():
        raise EvidenceError("Unsafe output link: " + str(path))
    if path.exists():
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise EvidenceError("Unsafe output file: " + str(path))
    return path


def atomic_bytes(path, data):
    path = assert_writable(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial_" + uuid.uuid4().hex)
    with temporary.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    return {"sha256": sha256(data), "bytes": len(data)}


def write_json(path, value, *, compressed=False):
    raw = (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":") if compressed else None,
                      indent=None if compressed else 2) + "\n").encode("utf-8")
    data = gzip.compress(raw, compresslevel=3, mtime=0) if compressed else raw
    return atomic_bytes(path, data)


def write_csv(path, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v, ensure_ascii=False, allow_nan=False, sort_keys=True)
                         if isinstance(v, (list, dict)) else v for k, v in row.items()})
    return atomic_bytes(path, buffer.getvalue().encode("utf-8"))


def inside(path, root):
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
        return True
    except ValueError:
        return False
