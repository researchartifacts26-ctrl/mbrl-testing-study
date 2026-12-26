#!/usr/bin/env python3
"""Resume read-only FrozenLake analysis without editing the frozen experiment.

The original analyzer computes every table and figure. This process substitutes
only a read-only CommitStore.snapshot implementation that checkpoints verified
evidence in bounded chunks. Uncached commits are verified by the original
CommitStore._verify, including all array hashes. A cache hit verifies a previously
captured immutable snapshot; it does NOT rehash all old Drive payloads today.

No subject evaluation, learner, population refresh, or validation replay is run.
Use the package's existing Python environment. This script installs nothing.
"""

from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import gzip
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import threading
import time
import uuid


VERSION = "frozenlake_readonly_analysis_recovery_v1"
CACHE_SCHEMA = "verified_commit_snapshot_chunks_v1"
CACHE_SEMANTICS = (
    "Uncached source commits passed the unchanged original verifier, including "
    "all payload hashes. Cached chunks are hash-checked verified captures. "
    "Current selected source head is verified on every read, with original "
    "fallback rules; old source ancestry is not rehashed on a cache hit."
)


class CacheIntegrityError(RuntimeError):
    """Derived cache corruption must never become an invented result."""


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def json_bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"),
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")))


def atomic_bytes(path, data):
    """Write a derived artifact, then verify its persistent bytes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".writing-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        if file_hash(path) != checksum(data):
            raise IOError("Derived artifact failed persistent read-back verification")
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path, value):
    atomic_bytes(path, json_bytes(value) + b"\n")


def valid_reference(value):
    if value is None:
        return
    if (not isinstance(value, dict) or set(value) != {"name", "sha256"}
            or not re.fullmatch(r"[0-9]{8}_[0-9a-f]{32}", str(value["name"]))
            or not re.fullmatch(r"[0-9a-f]{64}", str(value["sha256"]))):
        raise CacheIntegrityError("Malformed committed reference")


class Progress:
    """Only a status reporter runs in a thread; all analysis is sequential."""

    def __init__(self, interval=15):
        self.interval = interval
        self.started = time.monotonic()
        self.changed = self.started
        self.values = {"phase": "starting", "unit": None, "verified_new_commits": 0,
                       "cached_commits": 0, "durable_chunks": 0, "snapshots_returned": 0}
        self.guard = threading.Lock()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._report, daemon=True)

    def update(self, **values):
        with self.guard:
            self.values.update(values)
            self.changed = time.monotonic()

    def add(self, **counts):
        with self.guard:
            for key, count in counts.items():
                self.values[key] += count
            self.changed = time.monotonic()

    def emit(self, event="progress"):
        with self.guard:
            row = {**self.values, "event": event, "at_utc": utc_now(),
                   "elapsed_seconds": round(time.monotonic() - self.started, 1),
                   "seconds_since_counter_or_phase_change": round(time.monotonic() - self.changed, 1)}
        print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)

    def _report(self):
        while not self.stop.wait(self.interval):
            self.emit()

    def __enter__(self):
        self.emit("started")
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=1)


class SnapshotCache:
    def __init__(self, root, context, progress, *, chunk_commits=128):
        self.root = Path(root)
        self.context = context
        self.progress = progress
        self.chunk_commits = chunk_commits
        self.captures = []
        self.recoveries = []

    @staticmethod
    def _envelope(body):
        return {"body": body, "sha256": checksum(json_bytes(body))}

    def _check_index(self, directory, value, key):
        body = value["body"]
        if value["sha256"] != checksum(json_bytes(body)) or body["key"] != key:
            raise CacheIntegrityError("Cache index hash or identity differs")
        expected, entries, seen = key["head"], [], set()
        for descriptor in body["chunks"]:
            name = descriptor["name"]
            if not re.fullmatch(r"[0-9a-f]{64}\.json\.gz", name):
                raise CacheIntegrityError("Unsafe cache chunk path")
            self.progress.update(phase="verify_captured_cache_chunk", current_cache_chunk=name)
            data = (directory / name).read_bytes()
            if checksum(data) != descriptor["sha256"] or name != descriptor["sha256"] + ".json.gz":
                raise CacheIntegrityError("Cache chunk hash differs")
            chunk = json.loads(gzip.decompress(data))
            if len(chunk["entries"]) != descriptor["commits"]:
                raise CacheIntegrityError("Cache chunk commit count differs")
            records = 0
            for entry in chunk["entries"]:
                ref, manifest = entry["reference"], entry["manifest"]
                valid_reference(ref)
                valid_reference(manifest["previous"])
                if ref != expected or ref["name"] in seen:
                    raise CacheIntegrityError("Cache ancestry/order mismatch or cycle")
                if manifest["identity"] != key["identity"] or manifest["owner"] != key["owner"]:
                    raise CacheIntegrityError("Cache commit identity differs")
                if len(entry["records"]) != manifest["record_count"]:
                    raise CacheIntegrityError("Cache evidence record count differs")
                seen.add(ref["name"])
                expected = manifest["previous"]
                records += len(entry["records"])
                entries.append(entry)
            if records != descriptor["records"]:
                raise CacheIntegrityError("Cache chunk evidence count differs")
        if (expected != body["next_reference"] or len(entries) != body["commit_count"]
                or sum(len(e["records"]) for e in entries) != body["record_count"]
                or body["complete"] != (expected is None)):
            raise CacheIntegrityError("Cache index ancestry/counts differ")
        return body, entries

    def _load(self, directory, key):
        errors = []
        for filename in ("INDEX.json", "INDEX.previous.json"):
            path = directory / filename
            if not path.exists():
                continue
            try:
                body, entries = self._check_index(directory, read_json(path), key)
            except (OSError, ValueError, KeyError, TypeError, EOFError, CacheIntegrityError) as exc:
                errors.append({"index": filename, "exception_type": type(exc).__name__})
                continue
            if errors:
                self.recoveries.append({"cache_key": checksum(json_bytes(key)), "rejected_indexes": errors,
                                        "selected_index": filename})
                self.progress.emit("recovered_previous_cache_index")
            return body, entries
        if errors:
            raise CacheIntegrityError("No valid derived cache index; preserve cache and inspect it. "
                                      + json.dumps(errors))
        return None, []

    def _publish(self, directory, body, entries, previous):
        data = gzip.compress(json_bytes({"entries": entries}), mtime=0)
        sha = checksum(data)
        chunk_path = directory / (sha + ".json.gz")
        if not chunk_path.exists():
            atomic_bytes(chunk_path, data)
        elif file_hash(chunk_path) != sha:
            observed = file_hash(chunk_path)
            quarantine = directory / "rejected_chunks" / (observed + "_" + uuid.uuid4().hex + ".json.gz")
            quarantine.parent.mkdir(parents=True, exist_ok=True)
            os.replace(chunk_path, quarantine)
            if file_hash(quarantine) != observed:
                raise CacheIntegrityError("Could not preserve the rejected derived cache chunk")
            self.recoveries.append({"cache_key": directory.name, "rejected_chunk": chunk_path.name,
                                    "observed_sha256": observed, "preserved_as": str(quarantine.relative_to(directory)),
                                    "recovery": "recreated only after original source commit verification"})
            atomic_bytes(chunk_path, data)
        descriptor = {"name": chunk_path.name, "sha256": sha, "commits": len(entries),
                      "records": sum(len(e["records"]) for e in entries)}
        body = {**body, "chunks": [*body["chunks"], descriptor],
                "commit_count": body["commit_count"] + len(entries),
                "record_count": body["record_count"] + descriptor["records"],
                "next_reference": entries[-1]["manifest"]["previous"],
                "captured_through_utc": utc_now()}
        body["complete"] = body["next_reference"] is None
        if previous is not None:
            write_json(directory / "INDEX.previous.json", self._envelope(previous))
        write_json(directory / "INDEX.json", self._envelope(body))
        self.progress.add(durable_chunks=1)
        self.progress.emit("chunk_committed")
        return body

    def snapshot(self, store, latest):
        head = latest["reference"]
        valid_reference(head)
        key = {"schema": CACHE_SCHEMA, **self.context, "identity": store.identity,
               "owner": store.owner, "head": head}
        directory = self.root / checksum(json_bytes(key))
        self.progress.update(phase="read_verified_snapshot_cache", unit=store.directory.name,
                             unit_processed_commits=0,
                             unit_expected_commits_estimate=latest["manifest"].get("sequence"),
                             estimate_basis="head sequence; count is confirmed by ancestry traversal")
        body, entries = self._load(directory, key)
        self.progress.add(cached_commits=len(entries))
        self.progress.update(unit_processed_commits=len(entries))
        if body is None:
            body = {"key": key, "head_state": latest["state"], "chunks": [],
                    "next_reference": head, "commit_count": 0, "record_count": 0,
                    "complete": False, "capture_started_utc": utc_now()}
        elif body["head_state"] != latest["state"]:
            raise CacheIntegrityError("Cached head state differs from the verified source head")
        seen = {entry["reference"]["name"] for entry in entries}
        current_ref, batch = body["next_reference"], []
        self.progress.update(phase="verify_uncached_source_commits", unit=store.directory.name)
        self.progress.emit("snapshot_selected")
        while current_ref is not None:
            valid_reference(current_ref)
            if current_ref["name"] in seen:
                from frozenlake_revision.storage import CorruptCommit
                raise CorruptCommit("Cycle in commit ancestry")
            self.progress.update(phase="verify_uncached_source_commit", current_commit=current_ref["name"])
            current = latest if current_ref == head else store._verify(current_ref, load_arrays=False)
            with gzip.open(current["directory"] / "evidence.jsonl.gz", "rt", encoding="utf-8") as stream:
                records = [json.loads(line) for line in stream if line.strip()]
            if len(records) != current["manifest"]["record_count"]:
                # Use the original exception so the original analyzer reports it.
                from frozenlake_revision.storage import CorruptCommit
                raise CorruptCommit("Evidence record count differs from commit marker")
            entry = {"reference": current["reference"], "manifest": current["manifest"], "records": records}
            batch.append(entry)
            entries.append(entry)
            seen.add(current_ref["name"])
            current_ref = current["manifest"]["previous"]
            self.progress.add(verified_new_commits=1)
            self.progress.update(last_verified_commit=entry["reference"]["name"],
                                 unit_processed_commits=len(entries))
            if len(batch) >= self.chunk_commits or current_ref is None:
                self.progress.update(phase="persist_verified_cache_chunk")
                body = self._publish(directory, body, batch, previous=body if body["chunks"] else None)
                batch = []
                self.progress.update(phase="verify_uncached_source_commits")
        self.captures.append({"unit_identity": store.identity, "owner": store.owner, "head": head,
                              "cache_key": directory.name, "commits": body["commit_count"],
                              "records": body["record_count"], "capture_started_utc": body["capture_started_utc"],
                              "captured_through_utc": body.get("captured_through_utc")})
        self.progress.add(snapshots_returned=1)
        self.progress.update(phase="original_analyzer_metrics_and_other_reads")
        self.progress.emit("snapshot_returned")
        chronological = list(reversed(entries))
        return {"head": head, "state": latest["state"],
                "records": [row for entry in chronological for row in entry["records"]],
                "commits": [entry["reference"] for entry in chronological]}


def cached_store_class(original, cache):
    class ReadOnlyCachedStore(original):
        def __init__(self, *args, **kwargs):
            if kwargs.get("readonly") is not True:
                raise PermissionError("Recovery analysis accepts read-only stores only")
            directory = Path(args[0] if args else kwargs["directory"])
            cache.progress.update(phase="verify_store_definition", unit=directory.name,
                                  current_commit=None, current_cache_chunk=None,
                                  unit_processed_commits=0, unit_expected_commits_estimate=None)
            super().__init__(*args, **kwargs)

        def latest(self, *, load_arrays=True):
            cache.progress.update(phase="verify_current_source_head", unit=self.directory.name)
            return super().latest(load_arrays=load_arrays)

        def snapshot(self, *, reference=None):
            latest = (self.latest(load_arrays=False) if reference is None
                      else self._verify(reference, load_arrays=False))
            if latest is None:
                return {"head": None, "records": [], "state": None, "commits": []}
            return cache.snapshot(self, latest)
    return ReadOnlyCachedStore


@contextlib.contextmanager
def local_lock(path, enabled=True):
    if not enabled:
        yield
        return
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another recovery analysis holds this local process lock") from exc
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package-root", type=Path, required=True)
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--local-work-root", type=Path, required=True)
    p.add_argument("--campaign-id", required=True)
    p.add_argument("--repetitions", type=int, nargs="+", default=None)
    p.add_argument("--chunk-commits", type=int, default=128)
    p.add_argument("--progress-seconds", type=float, default=15)
    p.add_argument("--no-local-lock", action="store_true")
    p.add_argument("--result-json", type=Path, default=None,
                   help="Optional new success-handoff file inside local-work-root; absent on interruption")
    return p


def guard_persistent_output(path, project, campaign, package):
    resolved = path.resolve()
    if (not resolved.is_relative_to(project) or resolved.is_relative_to(project / "results")
            or resolved == package or resolved.is_relative_to(package)):
        raise ValueError("Derived output must stay inside the revision project and outside result/source inputs")
    for ancestor in (path, *path.parents):
        if ancestor == project:
            break
        if ancestor.is_symlink():
            raise ValueError("Derived output paths may not traverse symbolic links inside the project")


def main(argv=None):
    args = parser().parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.campaign_id) or args.campaign_id in {".", ".."}:
        raise ValueError("Campaign ID must be one safe path component")
    if (args.chunk_commits < 1 or args.chunk_commits > 1024
            or not math.isfinite(args.progress_seconds) or args.progress_seconds < 1):
        raise ValueError("Use 1..1024 commits per cache chunk and a positive progress interval")
    if args.repetitions is not None and not set(args.repetitions) <= set(range(1, 11)):
        raise ValueError("Repetitions must be in 1..10")
    started, cpu_started, start_utc = time.perf_counter(), time.process_time(), utc_now()
    package = args.package_root.resolve()
    project = args.project_root.resolve()
    campaign = project / "results" / "dynaq_frozenlake" / args.campaign_id
    args.local_work_root = args.local_work_root.resolve()
    if (args.local_work_root.is_relative_to(project / "results")
            or args.local_work_root == package or args.local_work_root.is_relative_to(package)):
        raise ValueError("Local work directory must be outside read-only result/source inputs")
    if args.result_json is not None:
        args.result_json = args.result_json.resolve()
        if not args.result_json.is_relative_to(args.local_work_root) or args.result_json == args.local_work_root:
            raise ValueError("Result handoff must be a new file inside local-work-root")
        if args.result_json.exists():
            raise FileExistsError("Choose a new result handoff path; an old success file must not be reused")
    manifest_path, expected_path = campaign / "manifest.json", campaign / "expected_units.json"
    manifest = read_json(manifest_path)
    if checksum(json_bytes(manifest["definition"])) != manifest["fingerprint"]:
        raise ValueError("Frozen campaign definition failed its fingerprint check")
    source_root = package / "src" / "frozenlake_revision"
    source = {p.name: file_hash(p) for p in sorted(source_root.glob("*.py"))}
    if not source or source != manifest["definition"]["source_identity"]:
        raise ValueError("Supplied source differs from this campaign's frozen source; preserve both and select its original package")
    source_sha = checksum(json_bytes(source))
    script_sha = file_hash(Path(__file__).resolve())
    style_path = package / "configs" / "dynaq_frozenlake" / "visual_identity.json"
    style = read_json(style_path)
    identity = {"campaign_fingerprint": manifest["fingerprint"], "source_identity_sha256": source_sha,
                "sidecar_sha256": script_sha, "sidecar_version": VERSION}
    artifacts = project / "artifacts" / "dynaq_frozenlake"
    cache_root = artifacts / "analysis_snapshot_cache" / args.campaign_id
    receipt_root = artifacts / "analysis_recovery_receipts" / args.campaign_id
    invocation_id = uuid.uuid4().hex
    snapshot_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + invocation_id[:12]
    final_output = (project / "statistical_analysis" / "dynaq_frozenlake" / args.campaign_id
                    / "analysis_recovery" / snapshot_id)
    for output_path in (cache_root, receipt_root, final_output):
        guard_persistent_output(output_path, project, campaign, package)
    input_hashes = {"manifest.json": file_hash(manifest_path), "expected_units.json": file_hash(expected_path)}
    receipt = {"schema": VERSION, "invocation_id": invocation_id, **identity, "started_at_utc": start_utc,
               "repetitions": args.repetitions, "style_sha256": file_hash(style_path), "input_hashes": input_hashes,
               "cache_semantics": CACHE_SEMANTICS, "chunk_commits": args.chunk_commits,
               "maximum_uncommitted_repeated_commits": args.chunk_commits,
               "repeat_limit_note": "Per interruption, plus an in-flight read/publication. Corrupt-cache fallback can repeat another chunk; a stalled I/O operation has no time bound.",
               "new_subject_executions": 0, "new_discoveries": 0, "training_started": False,
               "cost_scope": "Read-only analysis, capture, verification and export; additional campaign overhead, never intrinsic framework cost.",
               "add_to_native_unit_wall_seconds": False,
               "timing_exclusions": ["interpreter startup before main", "this exported receipt and completion-marker publication; final invocation receipt includes that work"],
               "snapshot_output": str(final_output), "status": "running"}
    args.local_work_root.mkdir(parents=True, exist_ok=True)
    lock_path = args.local_work_root / "analysis_recovery_locks" / (manifest["fingerprint"] + ".lock")
    with local_lock(lock_path, enabled=not args.no_local_lock):
        write_json(receipt_root / (invocation_id + ".started.json"), receipt)
        with Progress(args.progress_seconds) as progress:
            progress.update(invocation_id=invocation_id,
                            started_receipt=str(receipt_root / (invocation_id + ".started.json")))
            cache = SnapshotCache(cache_root, identity, progress, chunk_commits=args.chunk_commits)
            original_store = None
            try:
                sys.dont_write_bytecode = True
                sys.path.insert(0, str(package / "src"))
                analysis = importlib.import_module("frozenlake_revision.analysis")
                if Path(analysis.__file__).resolve() != (source_root / "analysis.py").resolve():
                    raise RuntimeError("Imported analyzer is not the verified frozen package")
                original_store = analysis.CommitStore
                analysis.CommitStore = cached_store_class(original_store, cache)
                progress.update(phase="original_analyzer_started")
                with tempfile.TemporaryDirectory(prefix="analysis_recovery_", dir=args.local_work_root) as local:
                    local_output = Path(local) / "exports"
                    report = analysis.analyze(campaign, local_output, registry=manifest["definition"]["registry"],
                                              style=style, repetitions=args.repetitions)
                    if input_hashes != {"manifest.json": file_hash(manifest_path), "expected_units.json": file_hash(expected_path)}:
                        raise RuntimeError("Frozen campaign metadata changed during analysis")
                    receipt.update(status="analysis_computed", analysis_identity=report,
                                   verified_snapshot_captures=cache.captures, cache_index_recoveries=cache.recoveries)
                    progress.update(phase="publish_derived_exports", unit=None)
                    final_output.mkdir(parents=True, exist_ok=False)
                    exported = {}
                    for path in sorted(local_output.iterdir()):
                        if not path.is_file() or path.is_symlink():
                            raise RuntimeError("Unexpected analyzer export entry")
                        destination = final_output / path.name
                        shutil.copyfile(path, destination)
                        sha = file_hash(path)
                        if file_hash(destination) != sha:
                            raise IOError("Derived analysis export failed read-back verification")
                        exported[path.name] = sha
                    receipt.update(status="complete", wall_seconds=time.perf_counter() - started,
                                   process_cpu_seconds=time.process_time() - cpu_started, finished_at_utc=utc_now(),
                                   counters=dict(progress.values))
                    write_json(final_output / "recovery_receipt.json", receipt)
                    exported["recovery_receipt.json"] = file_hash(final_output / "recovery_receipt.json")
                    write_json(final_output / "EXPORT_COMMITTED.json", {
                        "schema": VERSION, "snapshot_id": snapshot_id, **identity,
                        "files": exported, "committed_at_utc": utc_now(), "input_campaign_modified": False,
                        "complete_export_collection": True, "campaign_completion_not_inferred_by_sidecar": True,
                        "campaign_completeness_source": "analysis_manifest.json", "cache_semantics": CACHE_SEMANTICS})
                    export_sha = file_hash(final_output / "EXPORT_COMMITTED.json")
                    receipt["export_commit_sha256"] = export_sha
                    if args.result_json is not None:
                        write_json(args.result_json, {"status": "complete", "output_directory": str(final_output),
                                   "export_commit_sha256": export_sha, "invocation_id": invocation_id, **identity})
                    progress.update(phase="complete")
                    progress.emit("exports_committed")
                    print("Committed analysis output: " + str(final_output), flush=True)
                return 0
            except BaseException as exc:
                receipt.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                               exception_type=type(exc).__name__, verified_snapshot_captures=cache.captures,
                               cache_index_recoveries=cache.recoveries)
                raise
            finally:
                if original_store is not None:
                    analysis.CommitStore = original_store
                receipt.update(wall_seconds=time.perf_counter() - started,
                               process_cpu_seconds=time.process_time() - cpu_started,
                               finished_at_utc=utc_now(), counters=dict(progress.values),
                               timing_exclusions=["interpreter startup before main", "final receipt publication"])
                write_json(receipt_root / (invocation_id + ".finished.json"), receipt)


def launch_in_notebook(*, package_root, project_root, local_work_root, campaign_id,
                       python, env, repetitions=(1,)):
    """Run this reader with the existing isolated interpreter and stream its log.

    Call only after the earlier experiment/analysis cell is idle. This helper
    stops only the child it starts. Its wall time contains the child analysis
    time; the two measurements must not be added together.
    """
    import signal
    import subprocess

    package_root, project_root = Path(package_root).resolve(), Path(project_root).resolve()
    local_work_root = Path(local_work_root).resolve()
    python = Path(python)
    if not python.is_file():
        raise FileNotFoundError("The existing isolated Python is absent; restore notebook setup first")
    if (local_work_root.is_relative_to(project_root / "results")
            or local_work_root == package_root or local_work_root.is_relative_to(package_root)):
        raise ValueError("Local recovery files must stay outside experiment results and source")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", campaign_id) or campaign_id in {".", ".."}:
        raise ValueError("Campaign ID must be one safe path component")
    run_id = uuid.uuid4().hex
    log_root = local_work_root / "analysis_recovery_monitoring"
    log_root.mkdir(parents=True, exist_ok=True)
    log_path = log_root / (run_id + ".log")
    result_path = log_root / (run_id + ".result.json")
    archive = project_root / "artifacts" / "dynaq_frozenlake" / "analysis_recovery_monitoring" / campaign_id
    guard_persistent_output(archive, project_root, project_root / "results" / "dynaq_frozenlake" / campaign_id,
                            package_root)
    command = [str(python), "-u", str(Path(__file__).resolve()),
               "--package-root", str(package_root), "--project-root", str(project_root),
               "--local-work-root", str(local_work_root), "--campaign-id", campaign_id,
               "--result-json", str(result_path)]
    if repetitions is not None:
        if not repetitions:
            raise ValueError("Choose repetitions such as [1], or None for all available repetitions")
        command += ["--repetitions", *[str(value) for value in repetitions]]
    child_env = dict(env, PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg",
                     PYTHONPATH=str(package_root / "src"))
    started = time.monotonic()
    process, interrupted, returncode = None, False, None
    print("Starting committed-data analysis only. Live read counters follow every 15 seconds.", flush=True)
    print("Local analysis log:", log_path, flush=True)
    try:
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, env=child_env, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            returncode = process.wait()
        if returncode:
            raise subprocess.CalledProcessError(returncode, command)
        result = read_json(result_path)
        output = Path(result["output_directory"]).resolve()
        expected_parent = project_root / "statistical_analysis" / "dynaq_frozenlake" / campaign_id / "analysis_recovery"
        if result.get("status") != "complete" or not output.is_relative_to(expected_parent):
            raise RuntimeError("Recovery did not return a committed output collection")
        if file_hash(output / "EXPORT_COMMITTED.json") != result["export_commit_sha256"]:
            raise CacheIntegrityError("Export completion marker differs from the success handoff")
        return output
    except BaseException:
        if process is not None and process.poll() is None:
            interrupted = True
            for action in (lambda: process.send_signal(signal.SIGINT), process.terminate, process.kill):
                if process.poll() is not None:
                    break
                action()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    continue
            if process.poll() is None:
                print("Child stop is not confirmed; do not launch another reader in this runtime.", flush=True)
        raise
    finally:
        if process is not None:
            returncode = process.poll()
            if process.stdout is not None:
                process.stdout.close()
        summary = {"schema": "analysis_recovery_launcher_v1", "run_id": run_id,
                   "sidecar_sha256": file_hash(Path(__file__).resolve()), "child_returncode": returncode,
                   "interrupted": interrupted, "launcher_wall_seconds": time.monotonic() - started,
                   "wall_includes_child_analysis": True, "add_to_child_wall_seconds": False,
                   "timing_excludes": ["upload/staging", "this monitor summary and archive publication"],
                   "new_subject_executions": 0}
        try:
            write_json(log_root / (run_id + ".monitor.json"), summary)
            archive.mkdir(parents=True, exist_ok=True)
            for local in (log_path, log_root / (run_id + ".monitor.json")):
                if local.is_file():
                    destination = archive / local.name
                    shutil.copyfile(local, destination)
                    if file_hash(destination) != file_hash(local):
                        raise IOError("Analysis monitor archive failed read-back verification")
            print("Saved analysis log:", archive / log_path.name, flush=True)
        except OSError as exc:
            print("Monitor archive unavailable; local log remains:", log_path, type(exc).__name__, flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
