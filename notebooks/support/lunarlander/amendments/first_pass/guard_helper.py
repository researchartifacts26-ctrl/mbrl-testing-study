"""Local writer exclusion and bounded prerequisite metadata for first-pass recovery.

This helper imports no experiment backend, loads no model or replay, and changes
no scientific settings. The caller owns the recovery heartbeat and any recovery
work. Local leases do not constitute a cross-runtime Google Drive lock.
"""
from __future__ import annotations

from collections import deque
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
import tempfile
import time


_PROC_ROOT = Path("/proc")
_WORKER_NAMES = ("native_0",) + tuple(f"cpu_{i}" for i in range(6))
_TERMS = (
    "train", "history", "replay", "episode", "traject", "rollout", "buffer",
    "log", "provenance", "relax", "contract", "certif", "spec", "proof",
    "checkpoint", "manifest", "readme", "tfevents",
)
_DIRECTORY_TERMS = _TERMS + ("data", "artifact", "result", "output", "run", "model")
_DATA_SUFFIXES = {
    ".json", ".jsonl", ".csv", ".tsv", ".yaml", ".yml", ".txt", ".md",
    ".parquet", ".npz", ".npy", ".pkl", ".pickle", ".pt", ".pth",
    ".ckpt", ".checkpoint", ".log",
}


def _stop_instruction(reason):
    return (
        "Recovery writer guard blocked: " + str(reason) + ". "
        "The Execute cell can still own the study while exporting its review "
        "after 83/83 units have been scheduled. Wait for Execute to return, or "
        "stop Execute and let its workers exit, then rerun this recovery cell. "
        "Do not delete lock files or stale status records."
    )


def _under(path, parent):
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def detect_live_workers(root, lunar_parallel, *, proc_root=None):
    """Return live study worker command lines, not merely surviving PIDs.

    Scan local process metadata so orphan workers from an older session are also
    found. No signals are sent and no request payload is opened. Only matching
    worker metadata is returned; unrelated process command lines are discarded.
    The optional proc_root supports synthetic, non-experiment tests.
    """
    root = Path(root).resolve()
    proc = Path(proc_root) if proc_root is not None else _PROC_ROOT
    if not proc.is_dir():
        raise RuntimeError("Local process metadata is unavailable; worker exit cannot be checked")
    companion_name = Path(lunar_parallel.__file__).name
    live = []
    with os.scandir(proc) as entries:
        for entry in entries:
            if not entry.name.isdecimal():
                continue
            base = Path(entry.path)
            try:
                with (base / "stat").open("rb") as stream:
                    stat = stream.read(8192)
                state = stat.rsplit(b")", 1)[1].split()[0]
                if state in {b"Z", b"X"}:
                    continue
                with (base / "cmdline").open("rb") as stream:
                    raw = stream.read(65537)
            except (OSError, IndexError):
                # Processes can exit during the scan. Correct companion workers
                # also hold the worker leases acquired by writer_guard below.
                continue
            args = [arg.decode("utf-8", "surrogateescape") for arg in raw.split(b"\0") if arg]
            script_match = any(Path(arg).name in {companion_name, "lunar_parallel.py"} for arg in args)
            module_match = any(args[i:i + 2] == ["-m", "lunar_parallel"] for i in range(len(args) - 1))
            if not (script_match or module_match):
                continue
            if len(raw) > 65536:
                raise RuntimeError(f"Worker command line for PID {entry.name} exceeds the inspection bound")
            request = None
            for index, arg in enumerate(args):
                if arg == "--worker-request" and index + 1 < len(args):
                    request = args[index + 1]
                    break
                if arg.startswith("--worker-request="):
                    request = arg.split("=", 1)[1]
                    break
            if not request:
                continue
            path = Path(request)
            if not path.is_absolute():
                try:
                    path = (base / "cwd").resolve(strict=True) / path
                except OSError as exc:
                    raise RuntimeError(f"Cannot resolve worker request scope for PID {entry.name}") from exc
            path = path.resolve()
            if _under(path, root):
                live.append({"pid": int(entry.name), "state": state.decode("ascii", "replace"),
                             "request_path": str(path), "detection": "live_companion_worker_request"})
    return sorted(live, key=lambda row: row["pid"])


@contextmanager
def writer_guard(root, lunar_parallel):
    """Hold the unchanged companion's coordinator and every possible worker lease.

    The caller must start campaign.Progress(root/status/recovery_first_pass.json)
    INSIDE this context and mark phase='finished' on success. The existing serial
    guard detects fresh serial/recovery and other-runtime companion heartbeats.
    Existing study records and lock inodes are never removed.
    """
    root = Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError("Existing study folder is required: " + str(root))
    lock_root = Path(tempfile.gettempdir()) / "lunar_parallel_leases" / lunar_parallel._digest(str(root))[:24]
    with ExitStack() as leases:
        try:
            leases.enter_context(lunar_parallel.LocalLease(lock_root / "coordinator.lock"))
            stale_seconds = float(lunar_parallel.DEFAULT_OPTIONS.get("stale_serial_seconds", 180))
            lunar_parallel._serial_guard(root, stale_seconds)
            for worker in _WORKER_NAMES:
                leases.enter_context(lunar_parallel.LocalLease(lock_root / (worker + ".lock")))
            live = detect_live_workers(root, lunar_parallel)
            if live:
                raise RuntimeError("Live workers still reference this study: " + ", ".join(str(row["pid"]) for row in live))
        except RuntimeError as exc:
            raise RuntimeError(_stop_instruction(exc)) from exc
        yield {"schema": "lunar_first_pass_writer_guard_v1", "study_root": str(root),
               "lock_root": str(lock_root), "held_leases": ["coordinator", *_WORKER_NAMES],
               "checked_at": time.time(), "live_workers": live,
               "heartbeat_owned_by_caller": True,
               "lock_scope": "Same-runtime POSIX leases; existing fresh cross-runtime heartbeats block."}


def inventory_prerequisites(subject_root, *, max_depth=2, max_entries=400, max_candidates=100):
    """Inventory candidate names/stat metadata; never read or select their contents.

    Root files are depth zero; files in immediate and second-level data/log
    directories have depth one and two. Symlinks inside the subject directory are
    listed when relevant but never followed. This bounded inventory is not proof
    that a missing prerequisite does not exist elsewhere.
    """
    for name, value in (("max_depth", max_depth), ("max_entries", max_entries), ("max_candidates", max_candidates)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(name + " must be an integer")
    if not 0 <= max_depth <= 2 or max_entries < 1 or max_candidates < 1:
        raise ValueError("Depth must be between 0 and 2, with positive entry and candidate limits")
    root = Path(subject_root).resolve()
    result = {"schema": "lunar_prerequisite_metadata_inventory_v1", "root": str(root),
              "scanned_at": time.time(), "max_depth": max_depth, "max_entries": max_entries,
              "max_candidates": max_candidates, "entries_inspected": 0, "directories_scanned": 0,
              "directories_beyond_depth": 0, "symlinks_not_followed": 0, "candidates": [], "candidate_count": 0,
              "truncated": False, "stop_reason": None, "errors": [],
              "content_read": False, "scientific_settings_changed": False,
              "scope_note": "Metadata candidates only; bounded absence is not proof of global absence or scientific incompatibility."}
    if not root.is_dir():
        result.update(status="root_missing", stop_reason="Subject directory is unavailable")
        return result
    pending = deque([(root, 0, False)])
    stop = False
    while pending and not stop:
        folder, depth, data_context = pending.popleft()
        try:
            with os.scandir(folder) as entries:
                result["directories_scanned"] += 1
                for entry in entries:
                    if result["entries_inspected"] >= max_entries:
                        result.update(truncated=True, stop_reason="entry_limit_reached")
                        stop = True
                        break
                    result["entries_inspected"] += 1
                    lower = entry.name.lower()
                    terms = [term for term in _TERMS if term in lower]
                    directory_match = data_context or any(term in lower for term in _DIRECTORY_TERMS)
                    try:
                        is_link = entry.is_symlink()
                        if is_link:
                            result["symlinks_not_followed"] += 1
                        elif entry.is_dir(follow_symlinks=False):
                            if directory_match:
                                if depth < max_depth:
                                    pending.append((Path(entry.path), depth + 1, True))
                                else:
                                    result["directories_beyond_depth"] += 1
                            continue
                        elif not entry.is_file(follow_symlinks=False):
                            continue
                        if not terms and not (data_context and Path(entry.name).suffix.lower() in _DATA_SUFFIXES):
                            continue
                        stat = entry.stat(follow_symlinks=False)
                    except OSError as exc:
                        result["errors"].append({"path": str(Path(entry.path).relative_to(root)), "error": str(exc)})
                        continue
                    result["candidates"].append({"relative_path": str(Path(entry.path).relative_to(root)),
                        "name": entry.name, "kind": "symlink_not_followed" if is_link else "file",
                        "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "depth": depth,
                        "matched_terms": terms, "content_read": False})
                    if len(result["candidates"]) >= max_candidates:
                        result.update(truncated=True, stop_reason="candidate_limit_reached")
                        stop = True
                        break
        except OSError as exc:
            result["errors"].append({"path": str(folder.relative_to(root)), "error": str(exc)})
    result["candidates"].sort(key=lambda item: item["relative_path"])
    result["status"] = "bounded_metadata_inventory"
    result["candidate_count"] = len(result["candidates"])
    return result
