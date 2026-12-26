"""Bounded, data-only file I/O for the saved CartPole matched-fault audit.

Each client owns one persistent JSON-lines subprocess. Filesystem calls on a
mounted Drive happen only in that process, so a stuck read/write can be timed
out without leaving an uncontrolled thread. No campaign code, pickle, network
API, model, or experiment is used.

Publication is a *logical* commit: exclusive final creation, full readback, then
an exclusive ``.complete.json`` receipt. A filename alone is never a completed
snapshot. This does not claim atomic rename semantics from Google Drive FUSE.
"""
from __future__ import annotations

import datetime as _dt
import errno
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import select
import stat
import subprocess
import sys
import time
import uuid

BLOCK_BYTES = 1024 * 1024
MAX_REQUEST_BYTES = 128 * 1024
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
DEFAULT_MAX_BYTES = 256 * 1024 * 1024
_PROTOCOL = "cartpole_matched_bounded_io_v1"


class IOFailure(RuntimeError):
    """A classified error; no failed read is a scientific negative outcome."""

    def __init__(self, kind, message, *, errno_value=None, worker_pid=None):
        self.kind = str(kind)
        self.errno = errno_value
        self.worker_pid = worker_pid
        self.stop_audit = self.kind in {"permission", "path", "protocol", "worker_unreaped"}
        self.retryable = self.kind in {"timeout", "os_error", "worker_exited"}
        super().__init__(f"{self.kind}: {message}")


class _PathError(ValueError):
    pass


class _LimitError(ValueError):
    pass


class _IntegrityError(ValueError):
    pass


def canonical_json(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def strict_json(raw):
    def reject_constant(value):
        raise ValueError("Nonfinite JSON constant: " + value)

    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key: " + key)
            result[key] = value
        return result

    return json.loads(raw, parse_constant=reject_constant, object_pairs_hook=object_pairs)


def _limit(value):
    if type(value) is not int or not 0 < value <= 64 * 1024**3:
        raise _LimitError("An explicit byte bound between 1 and 64 GiB is required")
    return value


def _sha(value):
    if value is None:
        return None
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise _IntegrityError("Expected a lowercase SHA-256 digest")
    return value


def _relative(value, allow_empty=False):
    if not isinstance(value, str) or "\x00" in value or "\\" in value or len(value) > 4096:
        raise _PathError("Invalid relative path")
    if allow_empty and value == "":
        return Path()
    pieces = value.split("/")
    if not value or value.startswith("/") or any(x in {"", ".", ".."} for x in pieces):
        raise _PathError("Only nonempty traversal-free relative paths are accepted")
    if PurePosixPath(value).is_absolute():
        raise _PathError("Absolute path refused")
    return Path(*pieces)


def _no_symlinks(path):
    """Reject symlinks, including an ancestor; this runs only in the helper."""
    if not path.is_absolute() or ".." in path.parts:
        raise _PathError("An absolute traversal-free root/path is required")
    for part in reversed((path, *path.parents)):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode):
            raise _PathError("Symlink path refused: " + str(part))
    return path


def _root(value):
    if not isinstance(value, str) or not value or "\x00" in value:
        raise _PathError("Invalid declared root")
    path = Path(value)
    if len(path.parts) < 3:
        raise _PathError("Declared root is too broad")
    return _no_symlinks(path)


def _under(root, relative, allow_empty=False):
    result = root / _relative(relative, allow_empty)
    if not result.is_relative_to(root):
        raise _PathError("Path escapes declared root")
    return _no_symlinks(result)


def _overlap(left, right):
    return left.is_relative_to(right) or right.is_relative_to(left)


def _stable(before, after):
    return (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns,
            before.st_ctime_ns) == (after.st_dev, after.st_ino, after.st_size,
                                    after.st_mtime_ns, after.st_ctime_ns)


def _open_read(path):
    _no_symlinks(path)
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode):
        raise _PathError("Expected a regular file: " + str(path))
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    stream = os.fdopen(fd, "rb")
    actual = os.fstat(stream.fileno())
    if not _stable(before, actual):
        stream.close()
        raise _IntegrityError("File changed before read: " + str(path))
    return stream


def _hash_file(path, max_bytes, expected_sha=None, expected_size=None):
    max_bytes = _limit(max_bytes)
    expected_sha = _sha(expected_sha)
    h = hashlib.sha256()
    total = 0
    with _open_read(path) as stream:
        before = os.fstat(stream.fileno())
        if before.st_size > max_bytes:
            raise _LimitError("File exceeds compressed/input byte bound: " + str(path))
        if expected_size is not None and before.st_size != expected_size:
            raise _IntegrityError("File byte count differs from expected count: " + str(path))
        while True:
            block = stream.read(min(BLOCK_BYTES, max_bytes - total + 1))
            if not block:
                break
            total += len(block)
            if total > max_bytes:
                raise _LimitError("File grew beyond byte bound: " + str(path))
            h.update(block)
        after = os.fstat(stream.fileno())
    if total != before.st_size or not _stable(before, after):
        raise _IntegrityError("File changed during read: " + str(path))
    digest = h.hexdigest()
    if expected_sha is not None and digest != expected_sha:
        raise _IntegrityError("SHA-256 mismatch: " + str(path))
    return digest, total


def _copy_exclusive(source, target, max_bytes, expected_sha=None, expected_size=None):
    max_bytes = _limit(max_bytes)
    expected_sha = _sha(expected_sha)
    _no_symlinks(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    _no_symlinks(target.parent)
    h, total = hashlib.sha256(), 0
    with _open_read(source) as inp:
        before = os.fstat(inp.fileno())
        if before.st_size > max_bytes:
            raise _LimitError("File exceeds compressed/input byte bound: " + str(source))
        if expected_size is not None and before.st_size != expected_size:
            raise _IntegrityError("Source byte count mismatch: " + str(source))
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        with os.fdopen(os.open(target, flags, 0o600), "wb") as out:
            while True:
                block = inp.read(min(BLOCK_BYTES, max_bytes - total + 1))
                if not block:
                    break
                total += len(block)
                if total > max_bytes:
                    raise _LimitError("Source grew beyond byte bound")
                h.update(block)
                if out.write(block) != len(block):
                    raise OSError("Short write")
            out.flush()
            os.fsync(out.fileno())
        after = os.fstat(inp.fileno())
    if total != before.st_size or not _stable(before, after):
        raise _IntegrityError("Source changed during copy: " + str(source))
    digest = h.hexdigest()
    if expected_sha is not None and digest != expected_sha:
        raise _IntegrityError("Source SHA-256 mismatch: " + str(source))
    return digest, total


def _write_exclusive(path, data):
    _no_symlinks(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(path, flags, 0o600), "wb") as stream:
        if stream.write(data) != len(data):
            raise OSError("Short receipt write")
        stream.flush()
        os.fsync(stream.fileno())


class _Worker:
    def __init__(self, config):
        self.source_root = _root(config["source_root"])
        self.cache_root = _root(config["cache_root"])
        self.output_root = _root(config["output_root"]) if config.get("output_root") else None
        if _overlap(self.source_root, self.cache_root):
            raise _PathError("Local cache must not overlap original evidence")
        if self.output_root is not None and (_overlap(self.source_root, self.output_root)
                                             or _overlap(self.cache_root, self.output_root)):
            raise _PathError("Publication output must not overlap source evidence or local cache")
        for folder in (self.cache_root / "objects", self.cache_root / "tmp"):
            _no_symlinks(folder)
            folder.mkdir(parents=True, exist_ok=True)
        self.verified_objects = {}

    def _object(self, digest):
        return _under(self.cache_root, "objects/" + digest[:2] + "/" + digest + ".bin")

    def _cached(self, digest, size, max_bytes):
        if digest is None:
            return None
        path = self._object(digest)
        try:
            info = path.lstat()
        except FileNotFoundError:
            return None
        fingerprint = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        if info.st_size > max_bytes or (size is not None and info.st_size != size):
            raise _IntegrityError("Cached object size conflicts with current request")
        if self.verified_objects.get(digest) != fingerprint:
            _hash_file(path, max_bytes, digest, size)
            self.verified_objects[digest] = fingerprint
        return path, info.st_size

    def stage(self, request):
        scope = request.get("scope", "source")
        root = self.source_root if scope == "source" else self.output_root if scope == "output" else None
        if root is None:
            raise _PathError("Unknown or unavailable read scope")
        relative = request["relative_path"]
        # Validate path before cache reuse; malformed paths never become trusted.
        _relative(relative)
        bound = _limit(request["max_bytes"])
        digest = _sha(request.get("expected_sha256"))
        size = request.get("expected_size")
        if size is not None and (type(size) is not int or size < 0 or size > bound):
            raise _LimitError("Invalid expected byte count")
        start = time.monotonic()
        cached = self._cached(digest, size, bound)
        if cached is not None:
            path, actual_size = cached
            return {"local_path": str(path), "sha256": digest, "bytes": actual_size,
                    "cache_hit": True, "source_relative_path": relative, "scope": scope,
                    "elapsed_seconds": time.monotonic() - start}
        source = _under(root, relative)
        temporary = _under(self.cache_root, "tmp/" + uuid.uuid4().hex + ".partial")
        try:
            actual_sha, actual_size = _copy_exclusive(source, temporary, bound, digest, size)
            target = self._object(actual_sha)
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                # Local cache only: an exclusive hard link prevents object overwrite.
                os.link(temporary, target)
            except FileExistsError:
                _hash_file(target, bound, actual_sha, actual_size)
            _hash_file(target, bound, actual_sha, actual_size)
            info = target.lstat()
            self.verified_objects[actual_sha] = (info.st_dev, info.st_ino, info.st_size,
                                                 info.st_mtime_ns, info.st_ctime_ns)
            return {"local_path": str(target), "sha256": actual_sha, "bytes": actual_size,
                    "cache_hit": False, "source_relative_path": relative, "scope": scope,
                    "elapsed_seconds": time.monotonic() - start}
        finally:
            # This is the exact UUID temporary created by this operation, never a glob.
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass

    def list_outputs(self, request):
        if self.output_root is None:
            raise _PathError("Output root not configured")
        relative_directory = request.get("relative_directory", "")
        directory = _under(self.output_root, relative_directory, allow_empty=True)
        limit = request.get("max_entries", 5000)
        if type(limit) is not int or not 1 <= limit <= 10000:
            raise _LimitError("Output enumeration limit must be in 1..10000")
        entries = []
        try:
            with os.scandir(directory) as scan:
                for entry in scan:
                    if len(entries) >= limit:
                        raise _LimitError("Output directory exceeds explicit enumeration bound")
                    kind = "symlink" if entry.is_symlink() else "file" if entry.is_file(follow_symlinks=False) else "directory" if entry.is_dir(follow_symlinks=False) else "other"
                    entries.append({"name": entry.name, "type": kind})
        except FileNotFoundError:
            return {"entries": [], "truncated": False, "missing_directory": True,
                    "relative_directory": relative_directory}
        return {"entries": sorted(entries, key=lambda x: x["name"]), "truncated": False,
                "missing_directory": False, "relative_directory": relative_directory}

    def publish(self, request):
        if self.output_root is None:
            raise _PathError("Output root not configured")
        relative = request["relative_output_path"]
        target = _under(self.output_root, relative)
        receipt_relative = relative + ".complete.json"
        receipt_path = _under(self.output_root, receipt_relative)
        source = _root(request["local_path"])
        if source.is_relative_to(self.source_root) or source.is_relative_to(self.output_root):
            raise _PathError("Publication input must be local derived work, not campaign/output evidence")
        bound = _limit(request["max_bytes"])
        expected_sha, expected_size = _hash_file(source, bound,
                                                request.get("expected_sha256"),
                                                request.get("expected_size"))
        start = time.monotonic()
        reused = target.exists()
        partial = target.parent / ("." + target.name + "." + uuid.uuid4().hex + ".partial")
        try:
            if reused:
                _hash_file(target, bound, expected_sha, expected_size)
            else:
                _copy_exclusive(source, partial, bound, expected_sha, expected_size)
                # Do not rely on a no-replace rename or hard-link on Drive FUSE.
                _copy_exclusive(partial, target, bound, expected_sha, expected_size)
            _hash_file(target, bound, expected_sha, expected_size)
            if receipt_path.exists():
                with _open_read(receipt_path) as stream:
                    raw = stream.read(65537)
                if len(raw) > 65536:
                    raise _LimitError("Publication completion receipt exceeds its bound")
                saved = strict_json(raw)
                if (saved.get("schema") != _PROTOCOL or saved.get("output_relative_path") != relative
                        or saved.get("sha256") != expected_sha or saved.get("bytes") != expected_size
                        or saved.get("verified_readback") is not True):
                    raise _IntegrityError("Conflicting completion receipt; nothing overwritten")
            else:
                saved = {"schema": _PROTOCOL, "output_relative_path": relative,
                         "sha256": expected_sha, "bytes": expected_size,
                         "verified_readback": True,
                         "completed_utc": _dt.datetime.now(_dt.timezone.utc).isoformat()}
                raw = canonical_json(saved) + b"\n"
                _write_exclusive(receipt_path, raw)
            receipt_sha, receipt_bytes = _hash_file(receipt_path, 65536, hashlib.sha256(raw).hexdigest(), len(raw))
            return {"output_relative_path": relative, "path": str(target),
                    "sha256": expected_sha, "bytes": expected_size,
                    "verified": True, "reused": reused,
                    "completion_receipt_relative_path": receipt_relative,
                    "completion_receipt_sha256": receipt_sha,
                    "completion_receipt_bytes": receipt_bytes,
                    "elapsed_seconds": time.monotonic() - start}
        finally:
            try:
                partial.unlink()
            except FileNotFoundError:
                pass


def _error(exc):
    if isinstance(exc, PermissionError) or getattr(exc, "errno", None) in {errno.EACCES, errno.EPERM}:
        kind = "permission"
    elif isinstance(exc, FileNotFoundError):
        kind = "missing"
    elif isinstance(exc, _PathError):
        kind = "path"
    elif isinstance(exc, _LimitError):
        kind = "too_large"
    elif isinstance(exc, _IntegrityError):
        kind = "integrity"
    elif isinstance(exc, OSError):
        kind = "os_error"
    else:
        kind = "protocol"
    return {"kind": kind, "message": str(exc)[:2000], "errno": getattr(exc, "errno", None)}


def _worker_main():
    worker = None
    while True:
        raw = sys.stdin.buffer.readline(MAX_REQUEST_BYTES + 1)
        if not raw:
            return
        request_id = None
        try:
            if len(raw) > MAX_REQUEST_BYTES or not raw.endswith(b"\n"):
                raise ValueError("Malformed or oversized request")
            req = strict_json(raw)
            request_id = req.get("request_id")
            if req.get("cmd") == "init":
                if worker is not None:
                    raise ValueError("Worker already initialized")
                worker = _Worker(req["config"])
                result = {"protocol": _PROTOCOL, "pid": os.getpid()}
            elif worker is None:
                raise ValueError("Worker is not initialized")
            elif req.get("cmd") == "stage":
                result = worker.stage(req)
            elif req.get("cmd") == "list_outputs":
                result = worker.list_outputs(req)
            elif req.get("cmd") == "publish":
                result = worker.publish(req)
            else:
                raise ValueError("Unknown command")
            response = {"request_id": request_id, "ok": True, "result": result}
        except Exception as exc:
            response = {"request_id": request_id, "ok": False, "error": _error(exc)}
        payload = canonical_json(response) + b"\n"
        if len(payload) > MAX_RESPONSE_BYTES:
            payload = canonical_json({"request_id": request_id, "ok": False,
                "error": {"kind": "too_large", "message": "Response exceeds explicit bound", "errno": None}}) + b"\n"
        sys.stdout.buffer.write(payload)
        sys.stdout.buffer.flush()


def _worker_command():
    return [sys.executable, "-u", str(Path(__file__).absolute()), "--io-worker"]


class BoundedIO:
    """Sequential client; use one per parent audit worker, not shared threads.

    ``deadline`` is an absolute ``time.monotonic()`` deadline. A successful
    ``stage`` is a bounded byte/integrity transfer, not scientific verification.
    Parent code must classify missing/invalid artifacts as unresolved.
    """

    def __init__(self, source_root, cache_root, output_root=None, *,
                 timeout_seconds=45.0, kill_grace_seconds=2.0):
        if not math.isfinite(timeout_seconds) or not 0 < timeout_seconds <= 3600:
            raise ValueError("Invalid I/O timeout")
        if not math.isfinite(kill_grace_seconds) or not 0 < kill_grace_seconds <= 10:
            raise ValueError("Invalid worker cleanup grace")
        self.config = {"source_root": str(source_root), "cache_root": str(cache_root),
                       "output_root": None if output_root is None else str(output_root)}
        self.timeout_seconds = float(timeout_seconds)
        self.kill_grace_seconds = float(kill_grace_seconds)
        self._proc = None
        self._buffer = b""
        self._poisoned = False

    @property
    def worker_pid(self):
        return self._proc.pid if self._proc is not None else None

    def _end(self, deadline):
        end = time.monotonic() + self.timeout_seconds
        if deadline is not None:
            if not isinstance(deadline, (float, int)) or not math.isfinite(deadline):
                raise ValueError("Invalid caller deadline")
            end = min(end, float(deadline))
        if end <= time.monotonic():
            raise IOFailure("time_budget", "Caller deadline has expired; no operation started")
        return end

    def _stop(self):
        proc = self._proc
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=self.kill_grace_seconds)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=self.kill_grace_seconds)
                except subprocess.TimeoutExpired as exc:
                    self._poisoned = True
                    raise IOFailure("worker_unreaped", "Owned I/O process did not terminate; stop the audit and do not start replacements", worker_pid=proc.pid) from exc
        for pipe in (proc.stdin, proc.stdout):
            if pipe is not None:
                pipe.close()
        self._proc = None
        self._buffer = b""

    def close(self):
        self._stop()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _exchange(self, request, end):
        proc = self._proc
        request = {**request, "request_id": uuid.uuid4().hex}
        payload = canonical_json(request) + b"\n"
        if len(payload) > MAX_REQUEST_BYTES:
            raise IOFailure("protocol", "Request exceeds byte bound")
        sent = 0
        while sent < len(payload):
            remaining = end - time.monotonic()
            if remaining <= 0:
                raise IOFailure("timeout", "Timed out sending to the owned I/O worker", worker_pid=proc.pid)
            if proc.poll() is not None:
                raise IOFailure("worker_exited", "Owned I/O worker exited before request", worker_pid=proc.pid)
            _, ready, _ = select.select([], [proc.stdin.fileno()], [], min(0.1, remaining))
            if ready:
                try:
                    sent += os.write(proc.stdin.fileno(), payload[sent:])
                except BlockingIOError:
                    pass
        while b"\n" not in self._buffer:
            remaining = end - time.monotonic()
            if remaining <= 0:
                raise IOFailure("timeout", "Owned I/O worker exceeded operation deadline", worker_pid=proc.pid)
            ready, _, _ = select.select([proc.stdout.fileno()], [], [], min(0.1, remaining))
            if ready:
                block = os.read(proc.stdout.fileno(), 65536)
                if not block:
                    raise IOFailure("worker_exited", "Owned I/O worker closed its response pipe", worker_pid=proc.pid)
                self._buffer += block
                if len(self._buffer) > MAX_RESPONSE_BYTES:
                    raise IOFailure("protocol", "Owned I/O worker exceeded response bound", worker_pid=proc.pid)
            elif proc.poll() is not None:
                raise IOFailure("worker_exited", "Owned I/O worker exited without response", worker_pid=proc.pid)
        line, self._buffer = self._buffer.split(b"\n", 1)
        result = strict_json(line)
        if result.get("request_id") != request["request_id"]:
            raise IOFailure("protocol", "I/O response identity mismatch")
        if not result.get("ok"):
            error = result.get("error", {})
            raise IOFailure(error.get("kind", "protocol"), error.get("message", "Unknown worker failure"),
                            errno_value=error.get("errno"), worker_pid=proc.pid)
        return result["result"]

    def _request(self, request, deadline):
        if self._poisoned:
            raise IOFailure("worker_unreaped", "Client was stopped after an unreaped process; no replacement permitted")
        end = self._end(deadline)
        try:
            if self._proc is None:
                self._proc = subprocess.Popen(_worker_command(), stdin=subprocess.PIPE,
                                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                              bufsize=0)
                os.set_blocking(self._proc.stdin.fileno(), False)
                os.set_blocking(self._proc.stdout.fileno(), False)
                init = self._exchange({"cmd": "init", "config": self.config}, end)
                if init.get("protocol") != _PROTOCOL:
                    raise IOFailure("protocol", "Worker protocol mismatch")
            return self._exchange(request, end)
        except BaseException:
            # Includes KeyboardInterrupt: cancellation never leaves a live reader.
            self._stop()
            raise

    def stage(self, relative_path, *, expected_sha256=None, expected_size=None,
              max_bytes=DEFAULT_MAX_BYTES, deadline=None):
        return self._request({"cmd": "stage", "scope": "source", "relative_path": str(relative_path),
                              "expected_sha256": expected_sha256, "expected_size": expected_size,
                              "max_bytes": max_bytes}, deadline)

    def stage_output(self, relative_path, *, expected_sha256=None, expected_size=None,
                     max_bytes=DEFAULT_MAX_BYTES, deadline=None):
        return self._request({"cmd": "stage", "scope": "output", "relative_path": str(relative_path),
                              "expected_sha256": expected_sha256, "expected_size": expected_size,
                              "max_bytes": max_bytes}, deadline)

    def read_json(self, relative_path, *, max_bytes=16 * 1024 * 1024, expected_sha256=None,
                  expected_size=None, deadline=None, scope="source"):
        operation = self.stage if scope == "source" else self.stage_output if scope == "output" else None
        if operation is None:
            raise ValueError("Unknown read scope")
        receipt = operation(relative_path, expected_sha256=expected_sha256,
                            expected_size=expected_size, max_bytes=max_bytes, deadline=deadline)
        return load_json_file(receipt["local_path"], max_bytes=max_bytes), receipt

    def publish(self, local_path, relative_output_path, *, expected_sha256=None,
                expected_size=None, max_bytes=DEFAULT_MAX_BYTES, deadline=None):
        return self._request({"cmd": "publish", "local_path": str(local_path),
                              "relative_output_path": str(relative_output_path),
                              "expected_sha256": expected_sha256, "expected_size": expected_size,
                              "max_bytes": max_bytes}, deadline)

    def list_outputs(self, relative_directory="", *, max_entries=5000, deadline=None):
        return self._request({"cmd": "list_outputs", "relative_directory": str(relative_directory),
                              "max_entries": max_entries}, deadline)


def load_json_file(path, *, max_bytes=16 * 1024 * 1024):
    """Strict bounded JSON parse of a LOCAL staged file; not a Drive reader."""
    max_bytes = _limit(max_bytes)
    with _open_read(Path(path)) as stream:
        before = os.fstat(stream.fileno())
        if before.st_size > max_bytes:
            raise _LimitError("Local JSON exceeds byte bound")
        raw = stream.read(max_bytes + 1)
        after = os.fstat(stream.fileno())
    if len(raw) > max_bytes:
        raise _LimitError("Local JSON exceeds byte bound")
    if len(raw) != before.st_size or not _stable(before, after):
        raise _IntegrityError("Local JSON changed during read")
    return strict_json(raw)


if __name__ == "__main__":
    if sys.argv[1:] != ["--io-worker"]:
        raise SystemExit("This module is a library; only the owned --io-worker entry point is executable.")
    _worker_main()
