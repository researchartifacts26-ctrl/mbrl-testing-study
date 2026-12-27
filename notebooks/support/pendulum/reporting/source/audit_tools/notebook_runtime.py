"""Bounded, fail-closed local supervision for the PETS read-only notebook.

This module never opens a Drive path, remounts Drive, releases a lock, imports
an experiment, or retries a failed worker. The caller retains child handles in
the notebook kernel so that a stopped cell cannot silently launch a second
worker over a still-running first child.
"""

import datetime
import json
import math
from pathlib import Path
import subprocess
import time


MAX_LOCAL_REPORT_BYTES = 8 << 20
MAX_LOCAL_PROGRESS_BYTES = 256 << 10
NOTEBOOK_ID = "PETS_Pendulum_Publication_Completion_v1"
COMPLETE_STATUS = "COMPLETED_AVAILABLE_PUBLICATION_ANALYSES_REVIEW_REQUIRED"
EXPECTED_PLANNED_STORES = 995
EXPECTED_PLANNED_EVENTS = 576277
PAUSE_STATUSES = {"PAUSED_SESSION_BUDGET", "PAUSED_STORE_LIMIT",
                  "PAUSED_DERIVED_STORAGE_BUDGET"}


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate local JSON field")
        result[key] = value
    return result


def _load(path, maximum):
    with Path(path).open("rb") as handle:
        raw = handle.read(maximum + 1)
    if len(raw) > maximum:
        raise ValueError("Local supervisor input exceeds the size limit")
    value = json.loads(raw, object_pairs_hook=_pairs,
                       parse_constant=lambda item: (_ for _ in ()).throw(
                           ValueError("Nonfinite local JSON value")))
    if not isinstance(value, dict):
        raise ValueError("Local supervisor input must be a JSON object")
    return value


def require_no_tracked_child(registry):
    """Require retained Popen handles, never an untrusted/reused numeric PID."""
    if not isinstance(registry, list):
        raise TypeError("Child registry must be the retained notebook list")
    for child in registry:
        if not isinstance(child, subprocess.Popen):
            raise TypeError("Child registry contains an unrecognized object")
        if child.poll() is None:
            raise RuntimeError(
                "A tracked analysis child has not exited. Do not launch another "
                "worker, remount Drive, or remove any lock.")


def finalize_report(partial, supervisor, run_id):
    """Do not promote a partial worker report after cancellation or timeout."""
    result = {
        "notebook": NOTEBOOK_ID,
        "run_id": run_id,
        "status": "STOP_MISSING_OR_FOREIGN_WORKER_REPORT",
        "publication_metrics_computed": False,
        "publication_finalized": False,
        "all_required_publication_analyses_completed": False,
        "scientific_validity_finalized": False,
        "original_evidence_read_only": True,
        "experimental_execution_enabled": False,
        "collection_started": False,
        "original_locks_released": 0,
        "automatic_retry": False,
        "supervisor": supervisor,
        "finalized_at_utc": utc_now(),
    }
    healthy = (supervisor.get("status") == "EXITED"
               and supervisor.get("returncode") == 0
               and supervisor.get("termination_confirmed") is True)
    if isinstance(partial, dict) and partial.get("run_id") == run_id:
        result["worker_report"] = json.loads(json.dumps(partial, allow_nan=False))
        status = partial.get("status")
        handled_failure = (supervisor.get("status") == "EXITED"
                           and supervisor.get("returncode") == 2
                           and supervisor.get("termination_confirmed") is True
                           and isinstance(status, str) and status.startswith("STOP_"))
        if not (healthy or handled_failure):
            result["status"] = "STOP_SUPERVISOR"
            result["worker_report_is_partial_or_untrusted"] = True
        elif not partial.get("finished_at_utc"):
            result["status"] = "STOP_INCOMPLETE_WORKER_REPORT"
        elif (partial.get("publication_metrics_computed") is not False
              or partial.get("publication_finalized") is not False
              or partial.get("all_required_publication_analyses_completed", False) is not False
              or partial.get("scientific_validity_finalized") is not False):
            result["status"] = "STOP_UNEXPECTED_PUBLICATION_CLAIM"
        elif partial.get("diagnostic_save_only") is not True and not (
                partial.get("original_evidence_read_only") is True
                and type(partial.get("original_locks_released")) is int
                and partial["original_locks_released"] == 0
                and partial.get("experiments_run") is False
                and partial.get("collection_started") is False):
            result["status"] = "STOP_UNEXPECTED_SCOPE_CLAIM"
        elif status == COMPLETE_STATUS and not (
                partial.get("all_compact_payloads_verified_at_least_once") is True
                and partial.get("complete_input_inventory_verified") is True
                and partial.get("expected_record_totals_reconciled") is True
                and partial.get("comparison_tables_computed") is True
                and partial.get("available_publication_analyses_computed") is True
                and partial.get("all_required_publication_analyses_completed") is False
                and partial.get("original_evidence_read_only") is True
                and type(partial.get("original_locks_released")) is int
                and partial["original_locks_released"] == 0
                and partial.get("experiments_run") is False
                and partial.get("collection_started") is False
                and type(partial.get("planned_stores")) is int
                and partial["planned_stores"] == EXPECTED_PLANNED_STORES
                and type(partial.get("stores_committed_total")) is int
                and partial["stores_committed_total"] == partial["planned_stores"]
                and type(partial.get("planned_events")) is int
                and partial["planned_events"] == EXPECTED_PLANNED_EVENTS
                and type(partial.get("source_events_accounted")) is int
                and partial["source_events_accounted"] == partial["planned_events"]):
            result["status"] = "STOP_INCOMPLETE_VERIFICATION_CLAIM"
        elif status == "DIAGNOSTIC_SAVED_AND_READ_BACK" and partial.get("diagnostic_save_only") is True:
            result["status"] = status
            result["worker_report_is_partial_or_untrusted"] = False
        elif (status == COMPLETE_STATUS or status in PAUSE_STATUSES
              or (isinstance(status, str) and status.startswith("STOP_"))):
            result["status"] = status
            result["worker_report_is_partial_or_untrusted"] = False
        else:
            result["status"] = "STOP_UNRECOGNIZED_WORKER_STATUS"
    elif not healthy:
        result["status"] = "STOP_SUPERVISOR"
    result["tracked_child_exit_confirmed"] = supervisor.get("termination_confirmed") is True
    if str(result["status"]).startswith("STOP_"):
        result["next_action"] = (
            "Keep collectors stopped. Share this report and the latest saved progress. "
            "Do not automatically retry, remount Drive, or delete either source or analysis locks.")
    return result


def supervise(command, report_path, progress_path, log_path, *, run_id, registry,
              stall_seconds=180, max_seconds=6 * 3600 + 300,
              heartbeat_seconds=30, poll_seconds=0.5, terminate_grace_seconds=2):
    """Run one child, watching bounded local files rather than Drive I/O.

    No-progress limits are conservative stop conditions, not an I/O diagnosis.
    All waits after killing the tracked child are bounded. An unconfirmed child
    remains in ``registry`` and prevents subsequent launches in this kernel.
    """
    if (not isinstance(command, list) or not command
            or not all(isinstance(part, str) for part in command)):
        raise TypeError("Worker command must be a nonempty argument list")
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("An explicit run identity is required")
    for name, value in (("stall_seconds", stall_seconds), ("max_seconds", max_seconds),
                        ("heartbeat_seconds", heartbeat_seconds), ("poll_seconds", poll_seconds),
                        ("terminate_grace_seconds", terminate_grace_seconds)):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0):
            raise ValueError(name + " must be positive")
    if terminate_grace_seconds > 10:
        raise ValueError("Termination wait must stay bounded to at most ten seconds")
    for candidate in (report_path, progress_path, log_path):
        candidate = Path(candidate)
        if (not candidate.is_absolute() or ".." in candidate.parts
                or candidate.resolve(strict=False) != candidate
                or Path("/content/drive") in candidate.parents):
            raise ValueError("Supervisor files must be absolute local, non-Drive paths")
    if len({str(Path(candidate)) for candidate in (report_path, progress_path, log_path)}) != 3:
        raise ValueError("Supervisor report, progress and log paths must differ")
    require_no_tracked_child(registry)
    started = last_advance = time.monotonic()
    next_heartbeat = started
    last_index = -1
    last_progress = None
    child = None
    outcome = None
    with Path(log_path).open("xb") as stream:
        try:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL,
                                     stdout=stream, stderr=subprocess.STDOUT)
            registry.append(child)
            print("Read-only publication-completion analysis worker started. PID:", child.pid, flush=True)
            while True:
                clock = time.monotonic()
                code = child.poll()
                if code is not None:
                    outcome = {"status": "EXITED", "returncode": code,
                               "termination_confirmed": True}
                    break
                try:
                    progress = _load(progress_path, MAX_LOCAL_PROGRESS_BYTES)
                except FileNotFoundError:
                    progress = None
                if progress is not None:
                    if (progress.get("run_id") != run_id
                            or type(progress.get("event_index")) is not int
                            or progress["event_index"] < 0):
                        raise RuntimeError("Foreign or malformed worker progress")
                    if progress["event_index"] < last_index:
                        raise RuntimeError("Worker progress went backwards")
                    if progress["event_index"] > last_index:
                        last_index = progress["event_index"]
                        last_progress = progress
                        last_advance = clock
                if clock - last_advance >= stall_seconds:
                    outcome = {"status": "STOP_NO_OBSERVED_PROGRESS", "returncode": None,
                               "termination_confirmed": False}
                    break
                if clock - started >= max_seconds:
                    outcome = {"status": "STOP_SUPERVISOR_TIME_LIMIT", "returncode": None,
                               "termination_confirmed": False}
                    break
                if clock >= next_heartbeat:
                    stage = "starting" if last_progress is None else last_progress.get("stage", "working")
                    details = {} if last_progress is None else last_progress.get("details", {})
                    print("Publication completion:", stage, "| elapsed=", int(clock - started),
                          "s | since progress=", int(clock - last_advance), "s |",
                          json.dumps(details, ensure_ascii=False)[:1600], flush=True)
                    next_heartbeat = clock + heartbeat_seconds
                time.sleep(min(poll_seconds, 1.0))
        except KeyboardInterrupt:
            outcome = {"status": "STOP_USER_INTERRUPTED", "returncode": None,
                       "termination_confirmed": False}
        except Exception as exc:
            outcome = {"status": "STOP_SUPERVISOR_ERROR", "returncode": None,
                       "termination_confirmed": False,
                       "error": {"type": type(exc).__name__, "message": str(exc)}}
        finally:
            if child is not None and child.poll() is None:
                try:
                    child.kill()
                except ProcessLookupError:
                    pass
                except OSError as exc:
                    if outcome is None:
                        outcome = {"status": "STOP_TERMINATION_ERROR"}
                    outcome["termination_error"] = str(exc)
                try:
                    child.wait(timeout=terminate_grace_seconds)
                except subprocess.TimeoutExpired:
                    pass
            if outcome is None:
                outcome = {"status": "STOP_SUPERVISOR_INCOMPLETE"}
            if child is not None:
                outcome.update(pid=child.pid, returncode=child.poll(),
                               termination_confirmed=child.poll() is not None)
            else:
                outcome.update(pid=None, returncode=None, termination_confirmed=True)
    outcome.update(elapsed_seconds=round(time.monotonic() - started, 3),
                   last_progress=last_progress, worker_log_path=str(log_path))
    try:
        partial = _load(report_path, MAX_LOCAL_REPORT_BYTES)
    except (OSError, ValueError) as exc:
        partial = None
        outcome["worker_report_read_error"] = str(exc)
    return finalize_report(partial, outcome, run_id)

