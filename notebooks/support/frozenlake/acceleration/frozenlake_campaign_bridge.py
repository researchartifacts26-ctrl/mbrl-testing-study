#!/usr/bin/env python3
"""External FrozenLake analysis orchestration; frozen scientific code is unchanged.

One reader is the default; up to four may verify immutable evidence concurrently. Each task
uses the existing v1 recovery reader and its exact cache identity. No learning,
policy evaluation, population refresh, or sequential Q update is parallelized.
The run entry point changes only the frozen CLI's automatic analysis call. An
owned analysis subprocess has an inactivity deadline and bounded signal waits,
including when its filesystem calls block. Unconfirmed exit fails closed.
Native execution has no watchdog deadline.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import re
import selectors
import signal
import subprocess
import sys
import threading
import time
import uuid


VERSION = "frozenlake_analysis_io_bridge_v2_watchdog"
READER_SHA256 = "dca487b167f72b8510354ce5f9c92d76a848ddec4b2354daeffadaf335311383"
CHUNK_COMMITS = 128
DEFAULT_ANALYSIS_STALL_SECONDS = 600.0
DEFAULT_ANALYSIS_STOP_GRACE_SECONDS = 2.0


class AnalysisCancelled(RuntimeError):
    pass


class AnalysisStalled(RuntimeError):
    """No substantive progress; see the local supervisor receipt for cleanup."""

    def __init__(self, message, receipt=None):
        super().__init__(message)
        self.receipt = receipt


class AnalysisStopUnconfirmed(RuntimeError):
    """Fail closed when the owned analysis group cannot be confirmed stopped."""

    def __init__(self, message, receipt=None):
        super().__init__(message)
        self.receipt = receipt


class AnalysisSignalInterrupt(KeyboardInterrupt):
    def __init__(self, signum):
        super().__init__("Analysis supervisor received " + signal.Signals(signum).name)
        self.signum = signum


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def emit(event, **values):
    print(json.dumps({"event": event, **values}, ensure_ascii=False, allow_nan=False), flush=True)


def validate_watchdog_options(analysis_stall_seconds, analysis_stop_grace_seconds):
    for name, value in (("analysis_stall_seconds", analysis_stall_seconds),
                        ("analysis_stop_grace_seconds", analysis_stop_grace_seconds)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(name + " must be a positive finite number; the analysis watchdog cannot be disabled")
    if analysis_stop_grace_seconds > 3:
        raise ValueError("analysis_stop_grace_seconds must be at most 3 seconds per signal")


class AnalysisProgressWatchdog:
    """Monotonic inactivity clock. Heartbeats and phase chatter are not work.

    Separate prefetch/reader signatures allow their cumulative counters to
    begin at zero independently. Known phase transitions count once each;
    arbitrary output, timestamps and unchanged_seconds never reset the clock.
    """

    COUNTERS = ("verified_new_commits", "cached_commits", "durable_chunks", "snapshots_returned")
    STAGES = {"analysis_worker_started", "analysis_prefetch_started",
              "analysis_prefetch_finished", "original_analysis_from_verified_cache",
              "analysis_worker_complete"}
    READER_PHASES = {"original_analyzer_started", "publish_derived_exports", "complete"}

    def __init__(self, stall_seconds, *, clock=time.monotonic):
        self.stall_seconds, self.clock = stall_seconds, clock
        self.started = self.last_progress_at = clock()
        self.signatures, self.seen_stages = {}, set()
        self.last_progress = None
        self.last_observation = None

    def observe(self, row):
        if not isinstance(row, dict):
            return False
        event = row.get("event")
        if not isinstance(event, str):
            return False
        changed = False
        stage = event if event in self.STAGES else None
        if all(type(row.get(key)) in (int, float) and math.isfinite(row[key]) and row[key] >= 0
               for key in self.COUNTERS):
            if str(event).startswith("analysis_prefetch_"):
                active = tuple(sorted((str(item.get("task")), item.get("read", 0))
                                      for item in row.get("active", []) if isinstance(item, dict)))
                signature = (tuple(row[key] for key in self.COUNTERS), row.get("paths_finished", 0), active)
                kind = "prefetch"
            else:
                signature = (tuple(row[key] for key in self.COUNTERS), row.get("unit"),
                             row.get("unit_processed_commits", 0), row.get("last_verified_commit"))
                kind = "reader"
                if isinstance(row.get("phase"), str) and row["phase"] in self.READER_PHASES:
                    stage = "reader:" + row["phase"]
            changed = self.signatures.get(kind) != signature
            self.signatures[kind] = signature
            self.last_observation = row
        if stage is not None and stage not in self.seen_stages:
            self.seen_stages.add(stage)
            changed = True
            self.last_observation = row
        if changed:
            self.last_progress_at = self.clock()
            self.last_progress = row
        return changed

    def remaining(self):
        return self.stall_seconds - (self.clock() - self.last_progress_at)


def _write_local_json(path, value):
    """Only local supervisor files use this helper; no mounted-output cleanup."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    temporary.replace(path)


def _owned_group_exists(process):
    try:
        os.killpg(process.pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _stop_owned_analysis(process, grace_seconds):
    """Stop only the session/group created by our own Popen, with finite waits.

    SIGKILL cannot guarantee immediate exit from uninterruptible kernel I/O.
    A remaining child/group is explicitly unconfirmed, never called stopped.
    """
    sent, errors = [], []
    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
        process.poll()  # Reap the leader if it has exited.
        if not _owned_group_exists(process):
            break
        try:
            os.killpg(process.pid, signum)
            sent.append(signal.Signals(signum).name)
        except ProcessLookupError:
            break
        except OSError as exc:
            errors.append({"signal": signal.Signals(signum).name, "exception_type": type(exc).__name__})
            continue
        until = time.monotonic() + grace_seconds
        while time.monotonic() < until:
            process.poll()
            if not _owned_group_exists(process):
                break
            time.sleep(min(0.05, max(0, until - time.monotonic())))
    return {"signals_sent": sent, "signal_errors": errors, "child_returncode": process.poll(),
            "child_exit_confirmed": process.poll() is not None,
            "owned_process_group_exit_confirmed": not _owned_group_exists(process)}


def supervise_analysis_process(command, *, analysis_stall_seconds=DEFAULT_ANALYSIS_STALL_SECONDS,
                               analysis_stop_grace_seconds=DEFAULT_ANALYSIS_STOP_GRACE_SECONDS,
                               env=None, log_path=None, monitor_path=None, receipt_fields=None):
    """Run one analysis-only command; never call this around native learning.

    All paths used here must be local work paths. No reader import, source
    verification, Drive logging or archival I/O occurs in this supervisor.
    Nonblocking pipe reads keep both silence and endless unchanged heartbeats
    bounded. There is no executor/thread shutdown in the parent.
    """
    validate_watchdog_options(analysis_stall_seconds, analysis_stop_grace_seconds)
    if os.name != "posix" or threading.current_thread() is not threading.main_thread():
        raise RuntimeError("The owned-process analysis supervisor requires a POSIX main thread")
    watchdog = AnalysisProgressWatchdog(analysis_stall_seconds)
    receipt = {**(receipt_fields or {}), "schema": "analysis_bridge_supervisor_v2",
               "started_at_utc": utc_now(), "status": "running", "watchdog_scope": "analysis_only",
               "analysis_stall_seconds": analysis_stall_seconds,
               "analysis_stop_grace_seconds": analysis_stop_grace_seconds,
               "maximum_signal_wait_seconds": 3 * analysis_stop_grace_seconds,
               "meaningful_progress_observed": False, "fresh_analysis_complete": False,
               "child_started": False, "child_exit_confirmed": True,
               "owned_process_group_exit_confirmed": True, "child_returncode": None,
               "interrupted": False, "wall_includes_child_analysis": True,
               "add_to_child_wall_seconds": False, "new_subject_executions": 0,
               "automatic_retry": False,
               "watchdog_bound_requires_responsive_local_io": True,
               "local_io_assumption": "Runtime-local work disk and the supervisor stdout consumer remain responsive."}
    process, pipe, log = None, None, None
    selector = selectors.DefaultSelector()
    saved_handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    pending_signal = [None]

    def interrupt(signum, _frame):
        # Popen may have forked before returning its process handle. Defer a
        # signal in that small ownership gap until we can stop that exact child.
        if process is None:
            pending_signal[0] = signum
            return
        raise AnalysisSignalInterrupt(signum)

    for signum in saved_handlers:
        signal.signal(signum, interrupt)
    pending = bytearray()
    discarding_long_line = False

    def consume(data):
        nonlocal discarding_long_line
        if log is not None:
            log.write(data)
            log.flush()
        sys.stdout.write(data.decode("utf-8", errors="replace"))
        sys.stdout.flush()
        pending.extend(data)
        while b"\n" in pending:
            line, _, rest = pending.partition(b"\n")
            pending[:] = rest
            if discarding_long_line:
                discarding_long_line = False
                continue
            try:
                row = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                continue
            watchdog.observe(row)
        if len(pending) > 1024 * 1024:
            # A noisy child must not create an unbounded parent line buffer.
            pending.clear()
            discarding_long_line = True

    try:
        if log_path is not None:
            log = Path(log_path).open("xb")
        process = subprocess.Popen(list(command), env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, bufsize=0, start_new_session=True)
        receipt.update(child_started=True, child_pid=process.pid, owned_process_group=process.pid,
                       child_exit_confirmed=False, owned_process_group_exit_confirmed=False)
        pipe = process.stdout
        if pending_signal[0] is not None:
            raise AnalysisSignalInterrupt(pending_signal[0])
        os.set_blocking(pipe.fileno(), False)
        selector.register(pipe, selectors.EVENT_READ)
        while True:
            remaining = watchdog.remaining()
            if remaining <= 0:
                receipt.update(status="stalled", exception_type="AnalysisStalled")
                raise AnalysisStalled("Analysis made no substantive progress within the configured deadline", receipt)
            for key, _ in selector.select(timeout=min(0.25, remaining)):
                try:
                    block = os.read(key.fd, 65536)
                except BlockingIOError:
                    continue
                if block:
                    consume(block)
                else:
                    selector.unregister(key.fileobj)
            code = process.poll()
            if code is not None and not selector.get_map():
                receipt.update(child_returncode=code, child_exit_confirmed=True)
                if _owned_group_exists(process):
                    raise RuntimeError("Analysis leader exited but its owned process group remains")
                receipt["owned_process_group_exit_confirmed"] = True
                if code:
                    raise subprocess.CalledProcessError(code, list(command))
                receipt["status"] = "exited_zero"
                return receipt
    except BaseException as exc:
        receipt.update(exception_type=type(exc).__name__, interrupted=isinstance(exc, KeyboardInterrupt))
        if receipt["status"] == "running":
            receipt["status"] = "interrupted" if receipt["interrupted"] else "failed"
        # Ignore repeated Stop/TERM while spending at most three short waits
        # cleaning up. Restore the caller's handlers after cleanup.
        for signum in saved_handlers:
            signal.signal(signum, signal.SIG_IGN)
        if process is not None:
            receipt.update(_stop_owned_analysis(process, analysis_stop_grace_seconds))
            stopped = receipt["child_exit_confirmed"] and receipt["owned_process_group_exit_confirmed"]
            if not stopped:
                receipt.update(status="stop_unconfirmed", fresh_analysis_complete=False,
                               restart_safe=False)
            if not stopped:
                raise AnalysisStopUnconfirmed(
                    "Owned analysis stop is unconfirmed. Do not start another reader in this runtime; inspect the local monitor receipt.",
                    receipt) from exc
        raise
    finally:
        selector.close()
        if pipe is not None:
            pipe.close()
        elif process is not None and process.stdout is not None:
            process.stdout.close()
        if log is not None:
            log.close()
        receipt.update(finished_at_utc=utc_now(), launcher_wall_seconds=time.monotonic() - watchdog.started,
                       last_progress=watchdog.last_progress, last_observation=watchdog.last_observation,
                       meaningful_progress_observed=watchdog.last_progress is not None,
                       no_progress_seconds=time.monotonic() - watchdog.last_progress_at,
                       restart_safe=receipt["child_exit_confirmed"] and receipt["owned_process_group_exit_confirmed"],
                       timing_excludes=["local supervisor setup", "this local supervisor receipt publication"])
        try:
            if monitor_path is not None:
                _write_local_json(monitor_path, receipt)
        finally:
            for signum, handler in saved_handlers.items():
                signal.signal(signum, handler)
        # Diagnostics happen only after owned-group cleanup and the local
        # receipt. A blocked/broken display cannot postpone those stop attempts.
        try:
            if receipt.get("exception_type") == "AnalysisStalled":
                emit("analysis_watchdog_stalled", no_progress_seconds=round(receipt["no_progress_seconds"], 3),
                     analysis_stall_seconds=analysis_stall_seconds,
                     child_pid=receipt.get("child_pid"), last_progress=watchdog.last_progress,
                     fresh_analysis_complete=False, automatic_retry=False)
            if "signals_sent" in receipt:
                emit("analysis_supervisor_stop_result", status=receipt["status"],
                     child_exit_confirmed=receipt["child_exit_confirmed"],
                     owned_process_group_exit_confirmed=receipt["owned_process_group_exit_confirmed"],
                     fresh_analysis_complete=False, automatic_retry=False)
        except OSError:
            pass


def load_reader(path):
    """Never edit or copy a different reader over the user's cached v1 identity."""
    path = Path(path).resolve()
    if not path.is_file() or file_hash(path) != READER_SHA256:
        raise ValueError("Use the unchanged tested frozenlake_analysis_recovery.py; its SHA-256 binds the existing cache")
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("frozenlake_recovery_v1_for_bridge", path)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    return reader


def safe_component(value):
    if (not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}", value)
            or value in {".", ".."}):
        raise ValueError("Identifiers must be nonsecret single path components")
    return value


def check_analysis_runtime(manifest):
    definition = manifest["definition"]
    contract = definition.get("runtime_contract")
    fixture = (definition.get("config", {}).get("software_fixture") is True
               and str(definition.get("evidence_purpose", "")).startswith("software_verification"))
    if contract is None and not fixture:
        raise ValueError("The production manifest has no frozen runtime contract")
    packages = {}
    if contract:
        if contract.get("python_minor") != ".".join(map(str, sys.version_info[:2])):
            raise ValueError("Analysis Python differs from the campaign's frozen runtime contract")
        for name in ("numpy", "scipy", "pandas", "matplotlib"):
            expected = contract.get("packages", {}).get(name)
            if not expected:
                raise ValueError("Frozen analysis dependency is unspecified: " + name)
            packages[name] = importlib.metadata.version(name)
            if packages[name] != expected:
                raise ValueError("Analysis dependency differs from the frozen contract: " + name)
    return {"python": sys.version.split()[0], "analysis_packages_checked": packages,
            "software_fixture_without_runtime_contract": contract is None and fixture,
            "logical_cpus": os.cpu_count(), "platform": platform.platform(),
            "threads": {key: os.environ.get(key) for key in
                        ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}


def load_context(*, reader, package_root, project_root, local_work_root, campaign_id):
    safe_component(campaign_id)
    package, project, local = map(lambda p: Path(p).resolve(),
                                  (package_root, project_root, local_work_root))
    if local.is_relative_to(project / "results") or local == package or local.is_relative_to(package):
        raise ValueError("Local work must remain outside frozen result and source inputs")
    campaign = project / "results" / "dynaq_frozenlake" / campaign_id
    manifest_path = campaign / "manifest.json"
    expected_path = campaign / "expected_units.json"
    manifest = reader.read_json(manifest_path)
    if reader.checksum(reader.json_bytes(manifest["definition"])) != manifest["fingerprint"]:
        raise ValueError("Campaign definition fingerprint differs")
    if manifest["definition"]["config"]["campaign_id"] != campaign_id:
        raise ValueError("Campaign directory and frozen configuration identify different campaigns")
    source_root = package / "src" / "frozenlake_revision"
    source = {p.name: file_hash(p) for p in sorted(source_root.glob("*.py"))}
    if not source or source != manifest["definition"]["source_identity"]:
        raise ValueError("Package source differs from the frozen campaign; existing data is preserved")
    for name, module in tuple(sys.modules.items()):
        if name == "frozenlake_revision" or name.startswith("frozenlake_revision."):
            path = getattr(module, "__file__", None)
            if path and not Path(path).resolve().is_relative_to(source_root):
                raise ValueError("A different frozenlake_revision package is already imported")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(package / "src"))
    runtime = check_analysis_runtime(manifest)
    # This dictionary must remain byte-for-byte semantically identical to the
    # context constructed by the unchanged recovery reader's main().
    cache_context = {"campaign_fingerprint": manifest["fingerprint"],
                     "source_identity_sha256": reader.checksum(reader.json_bytes(source)),
                     "sidecar_sha256": READER_SHA256, "sidecar_version": reader.VERSION}
    cache_root = project / "artifacts" / "dynaq_frozenlake" / "analysis_snapshot_cache" / campaign_id
    receipt_root = project / "artifacts" / "dynaq_frozenlake" / "campaign_bridge_receipts" / campaign_id
    for path in (cache_root, receipt_root):
        reader.guard_persistent_output(path, project, campaign, package)
    local.mkdir(parents=True, exist_ok=True)
    return {"reader": reader, "package": package, "project": project, "local": local,
            "campaign": campaign, "campaign_id": campaign_id, "manifest": manifest,
            "expected_path": expected_path, "source_root": source_root, "runtime": runtime,
            "cache_context": cache_context, "cache_root": cache_root, "receipt_root": receipt_root,
            "input_hashes": {"manifest.json": file_hash(manifest_path),
                             "expected_units.json": file_hash(expected_path)}}


def enumerate_prefetch_jobs(context, repetitions=None):
    if repetitions is not None and (not repetitions or any(type(x) is not int or x not in range(1, 11) for x in repetitions)):
        raise ValueError("Select repetitions 1..10, or omit the selector for all available data")
    expected = context["reader"].read_json(context["expected_path"])
    jobs, paths = [], set()
    for unit in expected:
        if repetitions is not None and unit["run"] not in repetitions:
            continue
        owner, unit_id = safe_component(unit["owner"]), safe_component(unit["unit_id"])
        candidates = (("unit", context["campaign"] / "workers" / owner / "units" / unit_id),
                      ("validation", context["campaign"] / "validation" / unit_id))
        for kind, directory in candidates:
            resolved = directory.resolve()
            if not resolved.is_relative_to(context["campaign"].resolve()):
                raise ValueError("An expected read path escapes the campaign")
            if resolved in paths:
                continue
            paths.add(resolved)
            jobs.append({"task_id": kind + "/" + unit_id, "kind": kind, "unit_id": unit_id,
                         "owner": owner, "directory": resolved})
    return jobs


class TaskProgress:
    """Private, quiet reader progress; cancellation occurs between I/O operations."""

    def __init__(self, stop):
        self.stop = stop
        self.guard = threading.Lock()
        self.started = self.changed = time.monotonic()
        self.values = {"phase": "checking_known_path", "verified_new_commits": 0,
                       "cached_commits": 0, "durable_chunks": 0, "snapshots_returned": 0}

    def check(self):
        if self.stop.is_set():
            raise AnalysisCancelled("Read-only prefetch cancelled at an I/O boundary")

    def update(self, **values):
        self.check()
        with self.guard:
            self.values.update(values)
            self.changed = time.monotonic()

    def add(self, **counts):
        self.check()
        with self.guard:
            for key, value in counts.items():
                self.values[key] = self.values.get(key, 0) + value
            self.changed = time.monotonic()

    def emit(self, event="progress"):
        # The bridge emits one compact aggregate line, not every task's large
        # original-reader JSON. No reader verification or cache code is changed.
        with self.guard:
            self.values["last_event"] = event


class PrefetchMonitor:
    def __init__(self, total, readers, interval=15):
        self.total, self.readers, self.interval = total, readers, interval
        self.started = time.monotonic()
        self.guard = threading.Lock()
        self.active, self.finished = {}, []
        self.stop_reporting = threading.Event()
        self.thread = threading.Thread(target=self._report, daemon=True)

    def start_task(self, job, progress):
        with self.guard:
            self.active[job["task_id"]] = progress

    def finish_task(self, job, result, progress):
        with progress.guard:
            counters = {key: progress.values.get(key, 0) for key in
                        ("verified_new_commits", "cached_commits", "durable_chunks", "snapshots_returned")}
        with self.guard:
            self.finished.append({"task_id": job["task_id"], "kind": job["kind"], **result,
                                  "counters": counters, "wall_seconds": time.monotonic() - progress.started})
            self.active.pop(job["task_id"], None)

    def summary(self):
        with self.guard:
            finished, active = list(self.finished), list(self.active.items())
        counters = {key: sum(row["counters"][key] for row in finished) for key in
                    ("verified_new_commits", "cached_commits", "durable_chunks", "snapshots_returned")}
        shown = []
        for task_id, progress in active:
            with progress.guard:
                value = dict(progress.values)
                changed = progress.changed
            for key in counters:
                counters[key] += value.get(key, 0)
            shown.append({"task": task_id, "phase": value.get("phase"),
                          "read": value.get("unit_processed_commits", 0),
                          "expected_estimate": value.get("unit_expected_commits_estimate"),
                          "unchanged_seconds": round(time.monotonic() - changed, 1)})
        return {"elapsed_seconds": round(time.monotonic() - self.started, 1),
                "analysis_readers": self.readers, "known_paths": self.total,
                "paths_finished": len(finished), "active": shown, **counters}

    def emit(self, event="analysis_prefetch_progress"):
        emit(event, **self.summary())

    def _report(self):
        while not self.stop_reporting.wait(self.interval):
            self.emit()

    def __enter__(self):
        self.emit("analysis_prefetch_started")
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop_reporting.set()
        self.thread.join(timeout=1)


def capture_job(context, job, *, stop, monitor, claimed_keys, claim_guard):
    """Capture one known path using its own unchanged-reader cache and store."""
    reader = context["reader"]
    progress = TaskProgress(stop)
    monitor.start_task(job, progress)
    result = {"status": "failed"}
    cache = None
    try:
        progress.check()
        directory = job["directory"]
        required = directory / ("unit.json" if job["kind"] == "unit" else "definition.json")
        if not required.exists():
            result = {"status": "not_started"}
            return result
        definition = reader.read_json(directory / "unit.json")
        if definition["owner"] != job["owner"]:
            raise ValueError("Committed store owner differs from expected unit")
        frozen_path = directory / "definition.json"
        if frozen_path.exists():
            frozen = reader.read_json(frozen_path)
            if (reader.checksum(reader.json_bytes(frozen["definition"])) != frozen["fingerprint"]
                    or frozen["fingerprint"] != definition["identity"]):
                raise ValueError("Committed scientific definition fingerprint differs")
        storage = importlib.import_module("frozenlake_revision.storage")
        cache = reader.SnapshotCache(context["cache_root"], context["cache_context"], progress,
                                     chunk_commits=CHUNK_COMMITS)
        cls = reader.cached_store_class(storage.CommitStore, cache)
        store = cls(directory, directory, definition["identity"], job["owner"], readonly=True)
        latest = store.latest(load_arrays=False)
        if latest is None:
            result = {"status": "no_committed_head"}
            return result
        key = {"schema": reader.CACHE_SCHEMA, **context["cache_context"],
               "identity": store.identity, "owner": store.owner, "head": latest["reference"]}
        cache_key = reader.checksum(reader.json_bytes(key))
        with claim_guard:
            previous_claim = claimed_keys.get(cache_key)
            if previous_claim is None:
                claimed_keys[cache_key] = job["task_id"]
        if previous_claim is not None:
            result = {"status": "duplicate_immutable_snapshot", "cache_key": cache_key,
                      "same_snapshot_as": previous_claim, "head": latest["reference"]}
            return result
        # Pin the verified head. The unchanged cached class re-verifies that
        # reference, then performs the original ancestry checks/capture.
        snapshot = store.snapshot(reference=latest["reference"])
        result = {"status": "captured", "cache_key": cache_key, "head": snapshot["head"],
                  "commits": len(snapshot["commits"]), "records": len(snapshot["records"]),
                  "source_recovery": store.recovery_report,
                  "cache_recoveries": cache.recoveries}
        del snapshot
        return result
    except BaseException as exc:
        result = {"status": "cancelled" if isinstance(exc, AnalysisCancelled) else "failed",
                  "exception_type": type(exc).__name__}
        raise
    finally:
        monitor.finish_task(job, result, progress)


def prefetch(context, *, repetitions=None, analysis_readers=1):
    if type(analysis_readers) is not int or not 1 <= analysis_readers <= 4:
        raise ValueError("Use 1..4 independent analysis I/O readers")
    reader = context["reader"]
    jobs = enumerate_prefetch_jobs(context, repetitions)
    stop, claims, claim_guard = threading.Event(), {}, threading.Lock()
    lock = context["local"] / "analysis_recovery_locks" / (context["manifest"]["fingerprint"] + ".lock")
    began = time.perf_counter()
    with reader.local_lock(lock):
        with PrefetchMonitor(len(jobs), analysis_readers) as monitor:
            pool = ThreadPoolExecutor(max_workers=analysis_readers, thread_name_prefix="frozenlake_evidence_reader")
            futures = []
            try:
                futures = [pool.submit(capture_job, context, job, stop=stop, monitor=monitor,
                                       claimed_keys=claims, claim_guard=claim_guard) for job in jobs]
                for future in as_completed(futures):
                    future.result()
            except BaseException:
                stop.set()
                for future in futures:
                    future.cancel()
                raise
            finally:
                # All writers finish/cancel before the shared local lock is
                # released. An I/O call can block; the separate analysis
                # supervisor stops this whole process if cooperative stop stalls.
                pool.shutdown(wait=True, cancel_futures=True)
                summary = monitor.summary()
                context["last_prefetch"] = {**summary, "jobs": list(monitor.finished),
                    "cancelled_before_start": sum(f.cancelled() for f in futures),
                    "wall_seconds": time.perf_counter() - began,
                    "job_wall_seconds_are_overlapping": analysis_readers > 1,
                    "add_job_wall_times_to_prefetch_wall": False,
                    "maximum_uncommitted_commits_to_repeat": analysis_readers * CHUNK_COMMITS,
                    "repeat_limit_note": "Plus in-flight I/O/publication; cache corruption may require additional rereads. The owned analysis supervisor bounds inactivity; kernel-level child exit is reported separately."}
                monitor.emit("analysis_prefetch_finished" if not stop.is_set() else "analysis_prefetch_stopped")
    result = context["last_prefetch"]
    elapsed = result["wall_seconds"]
    result["new_commits_per_wall_second"] = result["verified_new_commits"] / elapsed if elapsed else None
    result["throughput_scope"] = "This actual mixed capture/cache I/O phase; not a predicted speedup or intrinsic framework efficiency."
    return result


def _analyze_in_process(*, reader_path, package_root, project_root, local_work_root,
                        campaign_id, repetitions=None, analysis_readers=1, result_json=None,
                        automatic_inputs=None):
    """Private worker entry. Public analysis always uses an owned subprocess."""
    began, cpu_began = time.perf_counter(), time.process_time()
    reader = load_reader(reader_path)
    context = load_context(reader=reader, package_root=package_root, project_root=project_root,
                           local_work_root=local_work_root, campaign_id=campaign_id)
    if automatic_inputs is not None:
        # The original CLI has frozen the first campaign before it reaches this
        # hook. Keep the original checks, inside the bounded analysis worker.
        if (Path(automatic_inputs["campaign_root"]).resolve() != context["campaign"].resolve()
                or automatic_inputs["config"] != automatic_inputs["original_config"]
                or automatic_inputs["config"] != context["manifest"]["definition"]["config"]
                or automatic_inputs["registry"] != context["manifest"]["definition"]["registry"]
                or file_hash(automatic_inputs["style"]) != file_hash(
                    context["package"] / "configs/dynaq_frozenlake/visual_identity.json")):
            raise ValueError("Automatic analysis inputs differ from the verified campaign/package")
    setup_seconds = time.perf_counter() - began
    invocation_id = uuid.uuid4().hex
    if result_json is None:
        result_json = context["local"] / "analysis_bridge_handoffs" / (invocation_id + ".json")
    result_json = Path(result_json).resolve()
    if not result_json.is_relative_to(context["local"]) or result_json == context["local"] or result_json.exists():
        raise ValueError("Use a new result handoff file inside local-work-root")
    receipt = {"schema": VERSION, "bridge_id": invocation_id, "stage": "analyze",
               "bridge_sha256": file_hash(Path(__file__).resolve()), "reader_sha256": READER_SHA256,
               "campaign_fingerprint": context["manifest"]["fingerprint"], "started_at_utc": utc_now(),
               "analysis_readers": analysis_readers, "native_execution_parallelized": False,
               "repetitions": repetitions, "runtime": context["runtime"],
               "input_hashes": context["input_hashes"], "status": "running",
               "cache_context": context["cache_context"], "new_subject_executions": 0,
               "phase_seconds": {"identity_and_setup": setup_seconds},
               "accounting_scope": "Containing read-only analysis orchestration, including parallel capture and original analyzer.",
               "contains_reader_receipt_wall_time": True, "add_to_child_reader_wall_seconds": False,
               "source_files_modified": False, "scientific_methods_or_budgets_modified": False}
    destination = context["receipt_root"] / (invocation_id + ".finished.json")
    reader.write_json(context["receipt_root"] / (invocation_id + ".started.json"), receipt)
    try:
        prefetch_started = time.perf_counter()
        try:
            receipt["prefetch"] = prefetch(context, repetitions=repetitions, analysis_readers=analysis_readers)
        finally:
            receipt["phase_seconds"]["parallel_evidence_prefetch"] = time.perf_counter() - prefetch_started
            if "last_prefetch" in context:
                receipt["prefetch"] = context["last_prefetch"]
        emit("original_analysis_from_verified_cache", analysis_readers=1,
             note="Original metrics/statistics execute sequentially; captured evidence is verified and reused.")
        command = ["--package-root", str(context["package"]), "--project-root", str(context["project"]),
                   "--local-work-root", str(context["local"]), "--campaign-id", campaign_id,
                   "--result-json", str(result_json)]
        if repetitions is not None:
            command += ["--repetitions", *map(str, repetitions)]
        # Prefetch workers have all joined and released the local cache lock.
        # The unchanged reader now acquires the same lock itself. If another
        # process won the gap, the reader refuses overlap rather than racing.
        original_started = time.perf_counter()
        try:
            code = reader.main(command)
            if code != 0:
                raise RuntimeError("The unchanged analysis reader returned nonzero")
        finally:
            receipt["phase_seconds"]["original_reader_inclusive"] = time.perf_counter() - original_started
        result = reader.read_json(result_json)
        output = Path(result["output_directory"]).resolve()
        allowed = context["project"] / "statistical_analysis" / "dynaq_frozenlake" / campaign_id / "analysis_recovery"
        if (result.get("status") != "complete" or not output.is_relative_to(allowed)
                or file_hash(output / "EXPORT_COMMITTED.json") != result["export_commit_sha256"]):
            raise ValueError("Original reader did not return a verified export collection")
        if context["input_hashes"] != {"manifest.json": file_hash(context["campaign"] / "manifest.json"),
                                       "expected_units.json": file_hash(context["expected_path"])}:
            raise ValueError("Frozen campaign metadata changed during analysis")
        receipt.update(status="complete", output_directory=str(output),
                       export_commit_sha256=result["export_commit_sha256"],
                       child_reader_invocation_id=result["invocation_id"])
        report = reader.read_json(output / "analysis_manifest.json")
        return {"output_directory": str(output), "analysis_identity": report,
                "bridge_receipt": str(destination), "success_handoff": str(result_json),
                "campaign_fingerprint": context["manifest"]["fingerprint"]}
    except BaseException as exc:
        receipt.update(status="interrupted" if isinstance(exc, (KeyboardInterrupt, AnalysisCancelled)) else "failed",
                       exception_type=type(exc).__name__)
        raise
    finally:
        elapsed = time.perf_counter() - began
        accounted = sum(receipt["phase_seconds"].values())
        receipt["phase_seconds"]["dispatch_and_other"] = elapsed - accounted
        receipt.update(wall_seconds=elapsed, process_cpu_seconds=time.process_time() - cpu_began,
                       finished_at_utc=utc_now(),
                       timing_exclusions=["interpreter/module startup before entry", "publication of this final bridge receipt"],
                       hard_termination_limit="A killed process may leave only the started receipt; missing time is unknown, not zero.")
        reader.write_json(destination, receipt)


def analyze_with_cache(*, reader_path, package_root, project_root, local_work_root,
                       campaign_id, repetitions=None, analysis_readers=1, result_json=None,
                       analysis_stall_seconds=DEFAULT_ANALYSIS_STALL_SECONDS,
                       analysis_stop_grace_seconds=DEFAULT_ANALYSIS_STOP_GRACE_SECONDS,
                       python=None, env=None, automatic_inputs=None):
    """Supervise read-only analysis without reading mounted inputs in the parent.

    local_work_root must be on the runtime's local disk. All frozen identity,
    cache and export checks run in the owned worker, including its final receipt.
    A successful older export is never selected as this invocation's handoff.
    """
    validate_watchdog_options(analysis_stall_seconds, analysis_stop_grace_seconds)
    if type(analysis_readers) is not int or not 1 <= analysis_readers <= 4:
        raise ValueError("Use 1..4 independent analysis I/O readers")
    safe_component(campaign_id)
    # abspath is lexical. In particular, do not resolve/read a mounted project,
    # package, reader or Python before the analysis deadline has started.
    package, project, local = (Path(os.path.abspath(str(path))) for path in
                               (package_root, project_root, local_work_root))
    if local.is_relative_to(project / "results") or local == package or local.is_relative_to(package):
        raise ValueError("Local work must remain outside frozen result and source inputs")
    if repetitions is not None:
        repetitions = list(repetitions)
        if not repetitions or any(type(value) is not int or value not in range(1, 11) for value in repetitions):
            raise ValueError("Select repetitions 1..10, or omit the selector for all available data")
    run_id = uuid.uuid4().hex
    monitoring = local / "analysis_bridge_monitoring"
    monitoring.mkdir(parents=True, exist_ok=True)
    log_path = monitoring / (run_id + ".log")
    monitor_path = monitoring / (run_id + ".monitor.json")
    worker_result = monitoring / (run_id + ".bridge-result.json")
    if result_json is None:
        result_json = monitoring / (run_id + ".result.json")
    command = [str(python or sys.executable), "-u", os.path.abspath(__file__), "_analysis-worker",
               "--reader-path", os.path.abspath(str(reader_path)), "--analysis-readers", str(analysis_readers),
               "--package-root", str(package), "--project-root", str(project),
               "--local-work-root", str(local), "--campaign-id", campaign_id,
               "--result-json", os.path.abspath(str(result_json)),
               "--worker-result-json", str(worker_result), "--worker-run-id", run_id]
    if repetitions is not None:
        command += ["--repetitions", *map(str, repetitions)]
    if automatic_inputs is not None:
        automatic_path = monitoring / (run_id + ".automatic-inputs.json")
        _write_local_json(automatic_path, automatic_inputs)
        command += ["--automatic-inputs-json", str(automatic_path)]
    child_env = dict(os.environ if env is None else env, PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")
    emit("analysis_supervisor_started", analysis_readers=analysis_readers,
         analysis_stall_seconds=analysis_stall_seconds, local_log=str(log_path),
         local_monitor_receipt=str(monitor_path), native_execution_has_no_timeout=True)
    summary = supervise_analysis_process(command, analysis_stall_seconds=analysis_stall_seconds,
                  analysis_stop_grace_seconds=analysis_stop_grace_seconds, env=child_env,
                  log_path=log_path, monitor_path=monitor_path,
                  receipt_fields={"run_id": run_id, "analysis_readers": analysis_readers,
                                  "reader_sha256": READER_SHA256, "campaign_id": campaign_id})
    try:
        with worker_result.open(encoding="utf-8") as stream:
            result = json.load(stream)
        if (result.get("status") != "complete" or result.get("worker_run_id") != run_id
                or not all(key in result for key in
                           ("output_directory", "analysis_identity", "bridge_receipt", "success_handoff"))):
            raise RuntimeError("Analysis worker did not return this invocation's verified success handoff")
        summary.update(status="complete", fresh_analysis_complete=True,
                       output_directory=result["output_directory"], bridge_receipt=result["bridge_receipt"])
        result.update(analysis_supervisor_receipt=str(monitor_path), analysis_supervisor_log=str(log_path))
        return result
    except BaseException as exc:
        summary.update(status="invalid_success_handoff", fresh_analysis_complete=False,
                       exception_type=type(exc).__name__)
        raise
    finally:
        _write_local_json(monitor_path, summary)


def run_frozen_cli(cli_args, *, reader_path, analysis_readers=1,
                   analysis_stall_seconds=DEFAULT_ANALYSIS_STALL_SECONDS,
                   analysis_stop_grace_seconds=DEFAULT_ANALYSIS_STOP_GRACE_SECONDS):
    """Pass every original argument unchanged; substitute only cli._analyze."""
    validate_watchdog_options(analysis_stall_seconds, analysis_stop_grace_seconds)
    if type(analysis_readers) is not int or not 1 <= analysis_readers <= 4:
        raise ValueError("Use 1..4 independent analysis I/O readers")
    cli_args = list(cli_args)
    if cli_args and cli_args[0] == "--":
        cli_args = cli_args[1:]
    if not cli_args or cli_args[0] not in {"run", "analyze"}:
        raise ValueError("Bridge run requires original CLI arguments beginning with run or analyze")
    pick = argparse.ArgumentParser(add_help=False)
    for name in ("package-root", "project-root", "local-root", "config"):
        pick.add_argument("--" + name, required=True)
    pick.add_argument("--source-root", default="/content/drive/MyDrive/agents")
    chosen, _ = pick.parse_known_args(cli_args)
    reader = load_reader(reader_path)
    config = reader.read_json(chosen.config)
    campaign_id = safe_component(config["campaign_id"])
    package, project, local = map(lambda p: Path(p).resolve(),
                                  (chosen.package_root, chosen.project_root, chosen.local_root))
    campaign = project / "results" / "dynaq_frozenlake" / campaign_id
    if (campaign / "manifest.json").exists():
        context = load_context(reader=reader, package_root=package, project_root=project,
                               local_work_root=local, campaign_id=campaign_id)
        if config != context["manifest"]["definition"]["config"]:
            raise ValueError("Continuation configuration differs from the frozen campaign")
    else:
        if cli_args[0] != "run":
            raise FileNotFoundError("No frozen campaign exists for read-only analysis")
        # A first production launch has not yet written a campaign manifest.
        # Verify the released source instead; the unchanged CLI will perform
        # its native preflight/runtime gates and freeze the initial definition.
        release = reader.read_json(package / "release_manifest.json")
        if release.get("release_id") != "dynaq_frozenlake_complete_protocols_v2":
            raise ValueError("First launch requires the identified v2 source release")
        source_root = package / "src" / "frozenlake_revision"
        released = {}
        prefix = "src/frozenlake_revision/"
        for row in release["files"]:
            name = row["path"]
            if not name.startswith(prefix) or not name.endswith(".py"):
                continue
            relative = name[len(prefix):]
            path = (source_root / relative).resolve()
            if not path.is_relative_to(source_root.resolve()) or relative in released:
                raise ValueError("Unsafe or duplicate released source entry")
            released[relative] = row["sha256"]
        actual = {str(p.relative_to(source_root)): file_hash(p)
                  for p in sorted(source_root.rglob("*.py"))}
        if not actual or actual != released:
            raise ValueError("Released Python sources are missing, extra, or changed")
        for name, module in tuple(sys.modules.items()):
            if name == "frozenlake_revision" or name.startswith("frozenlake_revision."):
                path = getattr(module, "__file__", None)
                if path and not Path(path).resolve().is_relative_to(source_root):
                    raise ValueError("A different frozenlake_revision package is already imported")
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(package / "src"))
        identity = importlib.import_module("frozenlake_revision.identity")
        native_paths = identity.ProjectPaths(Path(chosen.source_root), project, local)
        native_paths.guard_output(project)
        native_paths.guard_output(local)
        receipt_root = project / "artifacts" / "dynaq_frozenlake" / "campaign_bridge_receipts" / campaign_id
        reader.guard_persistent_output(receipt_root, project, campaign, package)
        context = {"reader": reader, "package": package, "project": project, "local": local,
                   "campaign": campaign, "campaign_id": campaign_id, "source_root": source_root,
                   "receipt_root": receipt_root, "manifest": None,
                   "verified_release_id": release["release_id"],
                   "release_manifest_sha256": file_hash(package / "release_manifest.json")}
    cli = importlib.import_module("frozenlake_revision.cli")
    if Path(cli.__file__).resolve() != context["source_root"] / "cli.py":
        raise ValueError("Imported CLI is not the verified frozen package")
    original = cli._analyze
    invocation_id = uuid.uuid4().hex
    receipt_path = context["receipt_root"] / (invocation_id + ".cli_bridge.json")
    began = time.perf_counter()
    receipt = {"schema": VERSION, "bridge_id": invocation_id, "stage": "frozen_cli_" + cli_args[0],
               "started_at_utc": utc_now(), "status": "running", "analysis_readers": analysis_readers,
               "bridge_sha256": file_hash(Path(__file__).resolve()), "reader_sha256": READER_SHA256,
               "campaign_fingerprint": None if context["manifest"] is None else context["manifest"]["fingerprint"],
               "first_campaign_launch": context["manifest"] is None,
               "initial_source_gate": "released_source_manifest" if context["manifest"] is None else "frozen_campaign_manifest",
               "original_cli_arguments_preserved": True,
               "original_cli_arguments_sha256": reader.checksum(reader.json_bytes(cli_args)),
               "substituted_function": "frozenlake_revision.cli._analyze",
               "source_files_modified": False, "native_execution_parallelized": False,
               "contains_original_cli_and_analysis_costs": True,
               "add_to_original_cli_or_analysis_wall_seconds": False, "analysis_outputs": []}
    reader.write_json(receipt_path.with_suffix(".started.json"), receipt)

    def replacement(paths, campaign_root, config_arg, registry, style, repetitions=None):
        result = analyze_with_cache(reader_path=reader_path, package_root=context["package"],
                    project_root=paths.project_root, local_work_root=paths.local_work_root,
                    campaign_id=config_arg["campaign_id"], repetitions=repetitions,
                    analysis_readers=analysis_readers, analysis_stall_seconds=analysis_stall_seconds,
                    analysis_stop_grace_seconds=analysis_stop_grace_seconds,
                    automatic_inputs={"campaign_root": str(campaign_root), "config": config_arg,
                                      "original_config": config, "registry": registry, "style": str(style)})
        receipt["campaign_fingerprint"] = result["campaign_fingerprint"]
        receipt["analysis_outputs"].append({key: result[key] for key in
                                            ("output_directory", "bridge_receipt", "success_handoff")})
        emit("automatic_analysis_export", output_directory=result["output_directory"])
        return result["analysis_identity"]

    try:
        cli._analyze = replacement
        code = cli.main(cli_args)
        receipt.update(status="complete" if code == 0 else "returned_nonzero", returncode=code)
        return code
    except BaseException as exc:
        receipt.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                       exception_type=type(exc).__name__)
        raise
    finally:
        cli._analyze = original
        receipt.update(finished_at_utc=utc_now(), wall_seconds=time.perf_counter() - began,
                       timing_exclusions=["bridge identity checks before CLI wrapper entry", "this final bridge receipt publication"])
        reader.write_json(receipt_path, receipt)


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="stage", required=True)
    for name in ("analyze", "run", "_analysis-worker"):
        p = sub.add_parser(name)
        p.add_argument("--reader-path", type=Path, required=True)
        p.add_argument("--analysis-readers", type=int, choices=range(1, 5), default=1)
        if name != "_analysis-worker":
            p.add_argument("--analysis-stall-seconds", type=float, default=DEFAULT_ANALYSIS_STALL_SECONDS,
                           help="Stop only analysis after this many seconds without substantive progress (default: 600)")
            p.add_argument("--analysis-stop-grace-seconds", type=float, default=DEFAULT_ANALYSIS_STOP_GRACE_SECONDS,
                           help="Bound each SIGINT, SIGTERM, SIGKILL wait; positive and at most 3 (default: 2)")
        if name in {"analyze", "_analysis-worker"}:
            for option in ("package-root", "project-root", "local-work-root"):
                p.add_argument("--" + option, type=Path, required=True)
            p.add_argument("--campaign-id", required=True)
            p.add_argument("--repetitions", nargs="+", type=int)
            p.add_argument("--result-json", type=Path)
            if name == "_analysis-worker":
                p.add_argument("--worker-result-json", type=Path, required=True)
                p.add_argument("--worker-run-id", required=True)
                p.add_argument("--automatic-inputs-json", type=Path)
        else:
            p.add_argument("cli_args", nargs=argparse.REMAINDER)
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    if args.stage == "run":
        return run_frozen_cli(args.cli_args, reader_path=args.reader_path, analysis_readers=args.analysis_readers,
                             analysis_stall_seconds=args.analysis_stall_seconds,
                             analysis_stop_grace_seconds=args.analysis_stop_grace_seconds)
    if args.stage == "_analysis-worker":
        emit("analysis_worker_started", worker_run_id=args.worker_run_id, analysis_readers=args.analysis_readers)
        automatic_inputs = None
        if args.automatic_inputs_json is not None:
            with args.automatic_inputs_json.open(encoding="utf-8") as stream:
                automatic_inputs = json.load(stream)
        destination, local = args.worker_result_json.resolve(), args.local_work_root.resolve()
        if not destination.is_relative_to(local) or destination == local or destination.exists():
            raise ValueError("Use a new worker result handoff inside local-work-root")
        result = _analyze_in_process(reader_path=args.reader_path, package_root=args.package_root,
                 project_root=args.project_root, local_work_root=args.local_work_root,
                 campaign_id=args.campaign_id, repetitions=args.repetitions,
                 analysis_readers=args.analysis_readers, result_json=args.result_json,
                 automatic_inputs=automatic_inputs)
        _write_local_json(destination, {"status": "complete", "worker_run_id": args.worker_run_id, **result})
        emit("analysis_worker_complete", worker_run_id=args.worker_run_id)
        return 0
    result = analyze_with_cache(reader_path=args.reader_path, package_root=args.package_root,
             project_root=args.project_root, local_work_root=args.local_work_root,
             campaign_id=args.campaign_id, repetitions=args.repetitions,
             analysis_readers=args.analysis_readers, result_json=args.result_json,
             analysis_stall_seconds=args.analysis_stall_seconds,
             analysis_stop_grace_seconds=args.analysis_stop_grace_seconds)
    emit("analysis_bridge_complete", **{key: result[key] for key in
        ("output_directory", "bridge_receipt", "success_handoff")})
    return 0


def launch_analysis_in_notebook(*, reader_path, package_root, project_root, local_work_root, campaign_id,
                                python, env, repetitions=(1,), analysis_readers=1,
                                analysis_stall_seconds=DEFAULT_ANALYSIS_STALL_SECONDS,
                                analysis_stop_grace_seconds=DEFAULT_ANALYSIS_STOP_GRACE_SECONDS):
    """Run bounded analysis in the existing isolated Python and return its export.

    Stop the earlier analysis cell before launching this helper. Only this
    invocation's child group is owned/stopped. Local monitor receipts remain
    available even if mounted storage is hung; no Drive archival is attempted
    after a stall or interruption. No automatic retry or native rerun occurs.
    """
    result = analyze_with_cache(reader_path=reader_path, package_root=package_root,
                 project_root=project_root, local_work_root=local_work_root, campaign_id=campaign_id,
                 python=python, env=env, repetitions=repetitions, analysis_readers=analysis_readers,
                 analysis_stall_seconds=analysis_stall_seconds,
                 analysis_stop_grace_seconds=analysis_stop_grace_seconds)
    emit("analysis_bridge_complete", **{key: result[key] for key in
         ("output_directory", "bridge_receipt", "success_handoff",
          "analysis_supervisor_receipt", "analysis_supervisor_log")})
    return Path(result["output_directory"])


if __name__ == "__main__":
    raise SystemExit(main())
