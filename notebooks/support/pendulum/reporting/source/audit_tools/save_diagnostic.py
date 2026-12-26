"""Save one confirmed-exited publication-completion supervisor report, without retries.

Standard-library only. Never imports a collector, releases a lock, remounts
Drive or starts analysis. The fixed destination is the existing PETS diagnostic
folder; mounted-filesystem readback is not cloud-server durability verification.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import stat
import uuid


NOTEBOOK_ID = "PETS_Pendulum_Publication_Completion_v1"
COMPLETE_STATUS = "COMPLETED_AVAILABLE_PUBLICATION_ANALYSES_REVIEW_REQUIRED"
DIAGNOSTIC_DIRECTORY = Path(
    "/content/drive/MyDrive/mbrl-reporting-audits/PETS_Pendulum/diagnostic_reports")
MAX_REPORT_BYTES = 8 << 20


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _absolute(path, label):
    path = Path(path)
    if (not path.is_absolute() or ".." in path.parts
            or path.resolve(strict=False) != path):
        raise ValueError(label + " must be an absolute path without symlink traversal")
    return path


def _inside(path, root):
    return path == root or root in path.parents


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("Duplicate JSON field")
        result[key] = value
    return result


def _parse(raw):
    value = json.loads(raw, object_pairs_hook=_pairs,
                       parse_constant=lambda item: (_ for _ in ()).throw(
                           ValueError("Nonfinite JSON value")))
    if not isinstance(value, dict):
        raise ValueError("Diagnostic input must be an object")
    return value


def _signature(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


def _read_stable(path, maximum):
    path = _absolute(path, "diagnostic file")
    before = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(before.st_mode) or before.st_size > maximum:
        raise ValueError("Diagnostic must be a bounded regular file")
    with path.open("rb") as handle:
        if _signature(os.fstat(handle.fileno())) != _signature(before):
            raise OSError("Diagnostic changed while opening")
        raw = handle.read(maximum + 1)
        after_handle = os.fstat(handle.fileno())
    after = path.stat(follow_symlinks=False)
    if (len(raw) > maximum or len(raw) != before.st_size
            or _signature(after_handle) != _signature(before)
            or _signature(after) != _signature(before)):
        raise OSError("Diagnostic did not remain stable during read")
    return raw


def local_save(path, body):
    path = _absolute(path, "local diagnostic persistence result")
    if _inside(path, Path("/content/drive")):
        raise ValueError("Persistence receipt must remain local")
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    with temporary.open("xb") as stream:
        stream.write(_canonical(body) + b"\n")
        stream.flush()
    os.replace(temporary, path)


def save(source, report_path, progress_path, run_id, *, directory=DIAGNOSTIC_DIRECTORY):
    result = {"run_id": run_id, "status": "RUNNING", "diagnostic_save_only": True,
              "publication_metrics_computed": False, "publication_finalized": False,
              "scientific_validity_finalized": False, "original_evidence_read_only": True,
              "experiments_run": False, "original_locks_released": 0,
              "collection_started": False,
              "verification_scope": "Mounted-filesystem readback, not independent cloud-server durability verification"}
    index = 0
    local_paths_safe = False

    def emit(stage):
        nonlocal index
        index += 1
        local_save(progress_path, {"run_id": run_id, "event_index": index,
                                   "stage": stage, "details": {}})

    try:
        if (not isinstance(run_id, str) or len(run_id) != 32
                or any(c not in "0123456789abcdef" for c in run_id)):
            raise ValueError("Invalid diagnostic run identity")
        source = _absolute(source, "local supervisor report")
        report_path = _absolute(report_path, "local persistence report")
        progress_path = _absolute(progress_path, "local persistence progress")
        if len({source, report_path, progress_path}) != 3:
            raise ValueError("Diagnostic source, report and progress must differ")
        if any(_inside(p, Path("/content/drive")) for p in (source, report_path, progress_path)):
            raise ValueError("Diagnostic source and persistence receipts must be local")
        local_paths_safe = True
        raw = _read_stable(source, MAX_REPORT_BYTES)
        report = _parse(raw)
        status, supervisor = report.get("status"), report.get("supervisor")
        if not isinstance(supervisor, dict):
            raise ValueError("Malformed supervisor state")
        supervisor_status = supervisor.get("status")
        if (not isinstance(supervisor_status, str)
                or not (supervisor_status == "EXITED" or supervisor_status.startswith("STOP_"))
                or (supervisor.get("pid") is not None and type(supervisor.get("returncode")) is not int)
                or (supervisor_status == "EXITED" and type(supervisor.get("returncode")) is not int)):
            raise ValueError("Supervisor termination state is inconsistent")
        if (report.get("notebook") != NOTEBOOK_ID
                or supervisor.get("termination_confirmed") is not True
                or report.get("publication_metrics_computed") is not False
                or report.get("publication_finalized") is not False
                or report.get("all_required_publication_analyses_completed") is not False
                or report.get("scientific_validity_finalized") is not False
                or report.get("experimental_execution_enabled") is not False
                or report.get("original_evidence_read_only") is not True
                or report.get("collection_started") is not False
                or type(report.get("original_locks_released")) is not int
                or report["original_locks_released"] != 0
                or not isinstance(status, str)
                or not (status == COMPLETE_STATUS or status.startswith("STOP_")
                        or status.startswith("PAUSED_"))):
            raise ValueError("Only a finalized report for a confirmed-exited publication-completion child may be saved")
        source_run = report.get("run_id")
        if (not isinstance(source_run, str) or len(source_run) != 32
                or any(c not in "0123456789abcdef" for c in source_run)):
            raise ValueError("Invalid publication-completion run identity")
        directory = _absolute(directory, "fixed diagnostic directory")
        if not stat.S_ISDIR(directory.stat(follow_symlinks=False).st_mode):
            raise ValueError("Existing diagnostic directory is unavailable")
        emit("Saving finalized publication-completion supervisor diagnostic")
        path = directory / ("PETS_Pendulum_Publication_Completion_" + source_run + ".json")
        with path.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        emit("Reading diagnostic back for checksum verification")
        if _read_stable(path, MAX_REPORT_BYTES) != raw:
            raise OSError("Diagnostic did not read back identically")
        result.update(status="DIAGNOSTIC_SAVED_AND_READ_BACK", drive_path=str(path),
                      sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))
    except Exception as exc:
        result.update(status="STOP_DIAGNOSTIC_SAVE_UNCONFIRMED",
                      error={"type": type(exc).__name__, "message": str(exc)})
    result["finished_at_utc"] = _now()
    if local_paths_safe:
        local_save(report_path, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--progress", required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    result = save(args.source, args.report, args.progress, args.run_id)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    return 0 if result["status"] == "DIAGNOSTIC_SAVED_AND_READ_BACK" else 2


if __name__ == "__main__":
    raise SystemExit(main())

