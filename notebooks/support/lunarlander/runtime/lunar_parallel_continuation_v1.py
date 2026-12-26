"""One-runtime, resumable execution companion for lunar_revision 1.0.1.

The scientific backend, unit IDs, seeds and budgets are unchanged. Independent
processes own disjoint units; one process owns native learning and one owns shared
preparation. Locks are local POSIX leases, NOT cross-runtime Google Drive locks.
Use run_parallel(existing_notebook_config, PACKAGE_ROOT, options), or --plan.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid

VERSION = "1.0.1+cusum-diagnostics.1"
FRAMEWORKS = ["AdaStop", "F-Oracle", "CUSUM-RL", "DLBT", "QD-Testing", "STARLA", "Indago", "AlphaTest", "NR-RL", "SBF", "MDPFuzz", "pi-Fuzz", "GMBT", "CureFuzz", "RLMutation", "FS", "MDPMorph", "μPRL"]
LEARNING = {"F-Oracle", "AlphaTest", "RLMutation", "μPRL"}
SHARED = {"DLBT", "GMBT", "Indago"}
CONDITIONS = ["clean", "sham", "dynamics_latent_scale", "reward_sign", "value_sign", "planner_discount_zero"]
DEFAULT_OPTIONS = {"native_device": "auto", "cpu_worker_limit": 4,
    "heartbeat_seconds": 15, "shutdown_grace_seconds": 60,
    "startup_timeout_seconds": 300,
    "stale_serial_seconds": 180, "memory_per_worker_bytes": 1536 * 1024**2,
    "parent_memory_reserve_bytes": 512 * 1024**2,
    "runtime_optimizations": True, "analysis_verify": True}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                   ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return default


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".pending_", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


class LocalLease:
    """Nonblocking same-runtime lease; never delete/recreate a locked inode."""
    def __init__(self, path):
        self.path, self.stream = Path(path), None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a+")
        try:
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self.stream.close()
            self.stream = None
            raise RuntimeError(f"Another local writer owns {self.path}") from exc
        self.stream.seek(0)
        self.stream.truncate()
        json.dump({"pid": os.getpid(), "hostname": socket.gethostname(), "at": time.time()}, self.stream)
        self.stream.flush()
        return self

    def __exit__(self, *_):
        if self.stream is not None:
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
            self.stream.close()
            self.stream = None


def claim_job(path, owner):
    """Claim once in this local session; a failed worker's claim is not retried."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as stream:
        json.dump({"owner": owner, "pid": os.getpid(), "claimed_at": time.time()}, stream)
        stream.flush()
        os.fsync(stream.fileno())
    return True


def resource_snapshot():
    """Read affinity, cgroup quotas and available RAM without importing Torch."""
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(os.cpu_count() or 1))
    quota, limits, available = None, [], None
    try:
        maximum, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if maximum != "max":
            quota = int(maximum) / int(period)
    except (OSError, ValueError):
        try:
            q = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
            p = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
            quota = q / p if q > 0 else None
        except (OSError, ValueError):
            pass
    try:
        available = next(int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:"))
    except (OSError, ValueError, StopIteration):
        pass
    for cap, used in (("memory.max", "memory.current"), ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes")):
        try:
            maximum = int((Path("/sys/fs/cgroup") / cap).read_text())
            current = int((Path("/sys/fs/cgroup") / used).read_text())
            if maximum < 2**60:
                limits.append(maximum)
                remaining = max(0, maximum - current)
                available = min(available, remaining) if available is not None else remaining
        except (OSError, ValueError):
            pass
    return {"effective_cpus": min(len(affinity), quota) if quota else len(affinity),
            "affinity": affinity, "cpu_quota": quota, "memory_available_bytes": available,
            "memory_limit_bytes": min(limits) if limits else None, "cuda_available": None}


def build_plan(config, options=None, resources=None):
    """Plan only: no backend imports, installation, restoration or mutations."""
    cfg = copy.deepcopy(config)
    opts = {**DEFAULT_OPTIONS, **(options or {})}
    res = copy.deepcopy(resources if resources is not None else resource_snapshot())
    if set(opts) - set(DEFAULT_OPTIONS):
        raise ValueError("Unknown companion options: " + ", ".join(sorted(set(opts) - set(DEFAULT_OPTIONS))))
    if any(float(opts[name]) <= 0 for name in ("heartbeat_seconds", "shutdown_grace_seconds", "startup_timeout_seconds", "stale_serial_seconds", "memory_per_worker_bytes")):
        raise ValueError("Heartbeat, shutdown, freshness and memory reservation must be positive.")
    if (cfg.get("worker_count", 1), cfg.get("worker_index", 0)) != (1, 0):
        raise ValueError("This companion preserves legacy worker_count=1, worker_index=0 identities; another partition needs a separate migration.")
    if cfg.get("mode") not in {"validate_first", "continue_campaign"}:
        raise ValueError("Parallel execution requires mode validate_first or continue_campaign.")
    if int(cfg.get("cpu_threads", 1)) < 1 or int(opts["cpu_worker_limit"]) < 1:
        raise ValueError("CPU threads and worker limit must be positive.")
    if opts["native_device"] not in {"auto", "cpu", "cuda"}:
        raise ValueError("native_device must be auto, cpu, or cuda.")
    if not set(cfg.get("frameworks", FRAMEWORKS)) <= set(FRAMEWORKS):
        raise ValueError("Unknown framework selector.")
    if int(cfg.get("tester_repetitions", 10)) != 10 or int(cfg.get("episode_budget", 500)) != 500 or int(cfg.get("horizon", 1000)) != 1000:
        raise ValueError("The full declared 10-repetition, 500-execution, 1000-step protocol is required.")
    reps = [int(cfg.get("first_repetition", 1))] if cfg["mode"] == "validate_first" else list(cfg.get("selected_repetitions") or range(1, 11))
    if len(set(reps)) != len(reps) or any(r not in range(1, 11) for r in reps):
        raise ValueError("Invalid repetition selection.")
    native = cfg.get("native", {})
    if native.get("learning_owner_index", 0) != 0 or cfg.get("preparation_owner_index", 0) != 0:
        raise ValueError("Legacy partition 1/0 requires native and shared preparation owner index 0.")
    blocks = [int(native.get("first_block", 1))] if cfg["mode"] == "validate_first" else list(native.get("active_training_blocks", range(1, int(native.get("training_blocks", 10)) + 1)))
    jobs = []
    for framework in FRAMEWORKS:
        if framework not in cfg.get("frameworks", FRAMEWORKS):
            continue
        conditions = ["native_learning"] if framework in LEARNING else (["offline_stationarity"] if framework == "CUSUM-RL" else CONDITIONS)
        for condition in conditions:
            if condition not in {"native_learning", "offline_stationarity"} and condition not in cfg.get("conditions", CONDITIONS):
                continue
            for rep in sorted(reps):
                unit = {"framework": framework, "condition": condition, "tester_rep": rep}
                jobs.append({**unit, "unit_id": _digest(unit)[:20], "role": "native" if framework in LEARNING else ("shared" if framework in SHARED else "general")})
    threads = int(cfg.get("cpu_threads", 1))
    slots = max(1, math.floor(float(res.get("effective_cpus", 1)) / threads))
    available = res.get("memory_available_bytes")
    if available is not None:
        slots = min(slots, max(1, int((available - opts["parent_memory_reserve_bytes"]) // opts["memory_per_worker_bytes"])))
    have_native = any(j["role"] == "native" for j in jobs)
    have_cpu = any(j["role"] != "native" for j in jobs)
    device = opts["native_device"]
    if device == "auto" and res.get("cuda_available") is not None:
        device = "cuda" if res["cuda_available"] else "cpu"
    workers, reason = [], "Disjoint units; scaling remains unmeasured."
    if slots == 1 and have_native and have_cpu:
        workers = [{"worker_id": "cpu_0", "role": "combined", "device": "cpu", "jobs": []}]
        reason = "Only one CPU/RAM slot available: all selected work remains scheduled in one resident CPU process."
    else:
        if have_native:
            workers.append({"worker_id": "native_0", "role": "native", "device": device, "jobs": []})
        count = min(6, int(opts["cpu_worker_limit"]), max(1, slots - int(have_native))) if have_cpu else 0
        workers += [{"worker_id": f"cpu_{i}", "role": "shared_and_general" if i == 0 else "general", "device": "cpu", "jobs": []} for i in range(count)]
    cpu_workers = [w for w in workers if w["role"] != "native"]
    for job in jobs:
        if len(workers) == 1:
            owner = workers[0]
        elif job["role"] == "native":
            owner = workers[0]
        elif job["role"] == "shared":
            owner = cpu_workers[0]
        else:
            owner = min(cpu_workers, key=lambda w: len(w["jobs"]))
        job["worker"] = owner["worker_id"]
        owner["jobs"].append(copy.deepcopy(job))
    workers = [w for w in workers if w["jobs"]]
    enough_memory = available is None or available >= opts["parent_memory_reserve_bytes"] + opts["memory_per_worker_bytes"]
    if not enough_memory:
        reason = "Insufficient currently available RAM for the minimum worker reservation; no work was removed from the plan."
    return {"schema": "lunar_parallel_plan_v1", "mode": cfg["mode"], "repetitions": sorted(reps),
            "active_training_blocks": blocks, "resources": res, "options": opts,
            "jobs": jobs, "workers": workers, "process_count": len(workers),
            "legacy_partition": {"worker_count": 1, "worker_index": 0},
            "runnable": bool(jobs) and enough_memory, "reason": reason,
            "scheduling": "Initial ownership with general-only local work stealing; native and shared preparation owners stay fixed.",
            "memory_limit_note": "Per-process RAM reservation is a planning estimate, not a bound on tester archives or replay."}


def job_config(config, job, worker, plan, local_root):
    cfg = copy.deepcopy(config)
    cfg.update(mode="continue_campaign", frameworks=[job["framework"]], conditions=[job["condition"]],
               selected_repetitions=[job["tester_rep"]], worker_count=1, worker_index=0,
               worker_id=worker["worker_id"], device=worker["device"], local_work_root=str(local_root),
               stages=[stage for stage in cfg["stages"] if stage != "review"])
    cfg["native"]["active_training_blocks"] = list(plan["active_training_blocks"])
    cfg["allow_native_learning"] = bool(config.get("allow_native_learning") and job["role"] == "native")
    return cfg




_CUSUM_EXTENSION_RECEIPT = None
_CUSUM_HELPER_SHA256 = 'd314bfc3900ccdfb0de191430439138cbce9ed1a32bc5a4fbadd2fea10eed39f'
_CUSUM_SANITIZER_SHA256 = 'baf84895a0f8cb829b1a58f91160f4dd1e982f6ed3a2a7acf8ab32b46d2b3411'


def _install_cusum_extension(campaign):
    import importlib.util
    global _CUSUM_EXTENSION_RECEIPT
    path = Path(__file__).resolve().parent / 'lunar_cusum_continuation_extension_v1.py'
    if _hash(path) != _CUSUM_HELPER_SHA256:
        raise RuntimeError("CUSUM continuation helper differs from this companion")
    spec = importlib.util.spec_from_file_location("_lunar_cusum_continuation_extension_v1", path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    _CUSUM_EXTENSION_RECEIPT = helper.install_for_campaign(campaign,
        expected_helper_sha256=_CUSUM_HELPER_SHA256,
        expected_sanitizer_sha256=_CUSUM_SANITIZER_SHA256)
    return copy.deepcopy(_CUSUM_EXTENSION_RECEIPT)


def _load_backend(package_root):
    root = Path(package_root).resolve()
    src = str(root / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    import lunar_revision
    if lunar_revision.__version__ != "1.0.1" or Path(lunar_revision.__file__).resolve().parent != root / "src" / "lunar_revision":
        raise RuntimeError("Activate the exact 1.0.1 PACKAGE_ROOT first; another backend is imported.")
    from lunar_revision import campaign
    _install_cusum_extension(campaign)
    return campaign


def _serial_guard(root, stale_seconds):
    now = time.time()
    active = _read(root / "acceleration" / "active_session.json", {})
    if active.get("status") == "running" and now - active.get("heartbeat_at", 0) < stale_seconds:
        raise RuntimeError("Another companion session has a fresh heartbeat. Stop its writer before launching this session.")
    profile_path = root / "reviews" / "latest_profile.json"
    profile = _read(profile_path, {})
    probe_id = profile.get("learning_probe", {}).get("training_instance_id")
    for path in (root / "status").glob("*.json"):
        status = _read(path, {})
        stamp = status.get("heartbeat_at", path.stat().st_mtime)
        if now - stamp >= stale_seconds or status.get("phase") in {"interrupted", "stopped_with_error", "stopped_at_recoverable_boundary", "finished"}:
            continue
        completed_probe = (probe_id and status.get("training_instance_id") == probe_id and not status.get("framework")
                           and profile_path.stat().st_mtime + 5 >= stamp)
        if not completed_probe:
            raise RuntimeError(f"Fresh serial heartbeat at {path}. A serial notebook cell must be stopped before this companion starts; do not run both launch cells.")


def _check_partition(root, plan):
    from lunar_revision.io import load_envelope, IntegrityError
    for job in plan["jobs"]:
        base = root / "units" / job["unit_id"]
        errors = []
        for name in ("commit.json.gz", "commit.previous.json.gz"):
            path = base / name
            if not path.exists():
                continue
            try:
                head = load_envelope(path)
            except (OSError, ValueError, EOFError, IntegrityError) as exc:
                errors.append(str(exc))
                continue
            if head["identity"].get("worker_assignment") != {"worker_count": 1, "worker_index": 0}:
                raise RuntimeError(f"Existing unit {job['unit_id']} belongs to another worker partition. No checkpoint migration was performed.")
            break
        else:
            if errors:
                raise RuntimeError(f"No valid current/previous head for {job['unit_id']}: {errors}")


def _observations(root):
    from lunar_revision.io import load_envelope
    import numpy as np
    for path in sorted((root / "development").glob("profile_*/probe_*.json.gz"), reverse=True):
        payload = load_envelope(path)
        values = np.asarray(payload.get("observations", []), dtype=np.float32).reshape(-1, 8)
        if len(values) >= 8:
            return values[np.linspace(0, len(values) - 1, 8, dtype=int)], str(path)
    raise RuntimeError("Verified runtime optimization requires eight saved real profile observations; no development probe was found. Keep the profile folder or explicitly set runtime_optimizations=False.")


def _runtime_module():
    directory = str(Path(__file__).resolve().parent)
    if directory not in sys.path:
        sys.path.insert(0, directory)
    module = importlib.import_module("accelerated_runtime")
    if Path(module.__file__).resolve().parent != Path(directory):
        raise RuntimeError("The runtime adapter must be the companion beside lunar_parallel.py.")
    return module


def identity_differences(expected, actual, path="identity"):
    """Explain a strict identity mismatch without discarding any identity field."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        rows = []
        for key in sorted(set(expected) | set(actual)):
            field = f"{path}.{key}"
            if key not in expected or key not in actual:
                rows.append({"field": field, "expected": expected.get(key), "actual": actual.get(key),
                             "expected_present": key in expected, "actual_present": key in actual})
            else:
                rows.extend(identity_differences(expected[key], actual[key], field))
        return rows
    return [] if expected == actual else [{"field": path, "expected": expected, "actual": actual}]


def verify_runtime_receipt(expected_receipt, actual_receipt, folder):
    """Persist the actual runtime and diagnosis before enforcing exact identity."""
    folder = Path(folder)
    _write(folder / "runtime_receipt.json", actual_receipt)
    expected_receipt = expected_receipt or {}
    rows = identity_differences(expected_receipt.get("identity", {}), actual_receipt.get("identity", {}))
    expected_id, actual_id = expected_receipt.get("backend_identity"), actual_receipt.get("backend_identity")
    matched = bool(expected_id and actual_id and expected_id == actual_id and not rows)
    if expected_id != actual_id and not rows:
        rows.append({"field": "backend_identity", "expected": expected_id, "actual": actual_id})
    report = {"status": "matched" if matched else "mismatch", "expected_backend_identity": expected_id,
              "actual_backend_identity": actual_id, "differences": rows,
              "actual_receipt": str(folder / "runtime_receipt.json"), "at": time.time()}
    _write(folder / "runtime_identity_comparison.json", report)
    if not matched:
        details = "; ".join(f"{row['field']}: expected={row['expected']!r}, actual={row['actual']!r}" for row in rows[:6])
        raise RuntimeError(f"Worker runtime identity mismatch. {details or 'A verified expected identity is missing.'} Full comparison: {folder / 'runtime_identity_comparison.json'}")
    return report


def wait_for_startup_release(control_root, ready, timeout_seconds, coordinator_pid=None):
    """Wait using local files; no unit claim or campaign call precedes release."""
    deadline = time.monotonic() + float(timeout_seconds)
    while time.monotonic() < deadline:
        release = _read(Path(control_root) / "release.json")
        if release is not None:
            if release.get("session_token") != ready["session_token"] or release.get("ready_hashes", {}).get(ready["worker_id"]) != _digest(ready):
                raise RuntimeError("Startup release does not match this worker's verified readiness receipt.")
            return release
        if coordinator_pid is not None:
            try:
                os.kill(int(coordinator_pid), 0)
            except ProcessLookupError as exc:
                raise RuntimeError("Coordinator exited before startup release; no unit work was started.") from exc
        time.sleep(0.2)
    raise TimeoutError("Timed out waiting for all workers to become verified; no unit work was started.")


def release_ready_workers(control_root, expected, processes, timeout_seconds, durable_path, progress=None):
    """Authorize startup only after every live worker matches its expected proof."""
    root, ready = Path(control_root), {}
    deadline = time.monotonic() + float(timeout_seconds)
    try:
        while time.monotonic() < deadline:
            for worker_id, fields in expected.items():
                record = _read(root / "ready" / (worker_id + ".json"))
                if record is None:
                    continue
                mismatches = identity_differences(fields, {key: record.get(key) for key in fields}, "readiness")
                if mismatches:
                    raise RuntimeError(f"Invalid startup readiness for {worker_id}: {mismatches}")
                ready[worker_id] = record
            exited = {name: process.poll() for name, process in processes.items() if process.poll() is not None}
            if exited:
                raise RuntimeError(f"Worker startup failed before release: {exited}. No experiment units were released.")
            if progress:
                progress(phase="worker_startup", ready_workers=len(ready), expected_workers=len(expected))
            if len(ready) == len(expected):
                tokens = {record["session_token"] for record in ready.values()}
                if len(tokens) != 1:
                    raise RuntimeError("Workers reported incompatible startup session tokens.")
                release = {"schema": "lunar_startup_release_v1", "session_token": tokens.pop(),
                           "ready_hashes": {name: _digest(record) for name, record in ready.items()}, "authorized_at": time.time()}
                _write(durable_path, {"status": "all_workers_ready", "readiness": ready, "release": release})
                _write(root / "release.json", release)
                return {"status": "released", "ready_workers": sorted(ready), "authorized_at": release["authorized_at"]}
            time.sleep(0.2)
        raise TimeoutError(f"Worker startup exceeded {timeout_seconds}s; ready={sorted(ready)}. No experiment units were released.")
    except BaseException as exc:
        _write(durable_path, {"status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
            "readiness": ready, "release_written": False, "error_type": type(exc).__name__, "error": str(exc)})
        raise


def _live_workers(session):
    active = _read(Path(session).parent / "active_session.json", {})
    if active.get("hostname") != socket.gethostname():
        return None
    count = 0
    for pid in set(active.get("worker_pids", [])) | {os.getpid()}:
        try:
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
            count += state != "Z"
        except (OSError, IndexError):
            pass
    return count


def render_worker_progress(snapshot):
    """Render current worker counters, never the coordinator's preflight totals."""
    lines = [f"Processed scheduled units: {snapshot['processed_unit_count']}/{snapshot['planned_unit_count']} (includes reused, blocked and pending outcomes)"]
    for row in snapshot["workers"]:
        hb, compact = row.get("heartbeat", {}), row.get("compact", {})
        phase = hb.get("phase", "starting")
        current = "/".join(str(hb[k]) for k in ("framework", "condition") if hb.get(k)) or "restoring subject"
        counters = " ".join(f"{label}={hb.get(key, 0)}" for label, key in
                            (("episode", "completed_episodes"), ("step", "completed_steps"), ("update", "completed_updates")))
        device = hb.get("device") or compact.get("actual_device") or row.get("device", "unknown")
        lines.append(f"  {row['worker_id']} [{device}] {current} | {phase} | current-unit {counters} | processed={compact.get('processed_unit_count', 0)}")
    return "\n".join(lines)


def _worker_progress_snapshot(session, plan, processes):
    rows = []
    for index, worker in enumerate(plan["workers"]):
        folder = session / "workers" / worker["worker_id"]
        process = processes[index] if index < len(processes) else None
        rows.append({"worker_id": worker["worker_id"], "device": worker["device"],
            "pid": process.pid if process else None, "returncode": process.poll() if process else None,
            "heartbeat": _read(folder / "heartbeat.json", {}), "compact": _read(folder / "progress_compact.json", {})})
    return {"workers": rows, "processed_unit_count": sum(row["compact"].get("processed_unit_count", 0) for row in rows),
            "planned_unit_count": len(plan["jobs"])}


def _verify_runtime(config, campaign, subject, plan, session, progress):
    if not plan["options"]["runtime_optimizations"]:
        return {"enabled": False, "reason": "Explicitly disabled; unchanged 1.0.1 execution."}
    adapter = _runtime_module()
    observations, origin = _observations(campaign.study_root(config))
    proofs = {}
    for device in sorted({w["device"] for w in plan["workers"]}):
        current = subject
        if str(subject.device) != device:
            cfg = copy.deepcopy(config)
            cfg.update(device=device, local_work_root=str(Path(config["local_work_root"]) / ("verify_" + device)))
            current = campaign._recover(cfg, progress, "profile")
            current.verify_components(progress=progress)
        progress(phase="runtime_equivalence_verification", device=device)
        try:
            report = adapter.validate_and_install(current, observations)
            if report.get("passed") is not True or report.get("status") != "verified_exact_observed_parity":
                raise RuntimeError(f"Runtime adapter verification failed on {device}.")
            report["observation_source"] = origin
            proofs[device] = report
            campaign.write_json(session / "runtime_proofs" / f"{device}.json", report)
        finally:
            adapter.uninstall(current)
        if current is not subject:
            del current
    return {"enabled": True, "adapter_sha256": _hash(adapter.__file__), "proofs": proofs}


def transition_to_cpu(subject, runtime):
    """Reuse the resident base after native jobs; no learner or checkpoint load."""
    previous = str(subject.device)
    proof = runtime.get("proofs", {}).get("cpu")
    if previous != "cpu" and not proof:
        return None
    if getattr(subject, "_episode_active", False):
        raise RuntimeError("A device transition is permitted only between completed jobs.")
    adapter = _runtime_module() if runtime["enabled"] else None
    if adapter:
        if not proof or _hash(adapter.__file__) != runtime["adapter_sha256"]:
            raise RuntimeError("CPU transition lacks the unchanged verified adapter/proof.")
        adapter.uninstall(subject)
    if previous != "cpu":
        from lunar_revision.subject import place_network
        place_network(subject.network, "cpu")
        subject.device = "cpu"
    receipt = adapter.install(subject) if adapter else {"enabled": False}
    if adapter and receipt["backend_identity"] != proof["receipt"]["backend_identity"]:
        raise RuntimeError("Resident base weights/runtime changed; CPU proof does not match.")
    return {"from_device": previous, "to_device": "cpu", "at": time.time(),
            "base_subject_reused": True, "checkpoint_reloaded": False, "learning_executed": False,
            "runtime_receipt": receipt, "proof_matched": bool(adapter)}


def _worker(request_path):
    request = _read(request_path)
    session, worker, plan = Path(request["session"]), request["worker"], request["plan"]
    folder = session / "workers" / worker["worker_id"]
    result_path = folder / "result.json"
    campaign = _load_backend(request["package_root"])
    import torch
    torch.set_num_threads(int(request["config"]["cpu_threads"]))
    if torch.get_num_interop_threads() != int(request["torch_interop_threads"]):
        torch.set_num_interop_threads(int(request["torch_interop_threads"]))
    precision = request["torch_precision"]
    torch.backends.cuda.matmul.allow_tf32 = precision["cuda_matmul_allow_tf32"]
    torch.backends.cudnn.allow_tf32 = precision["cudnn_allow_tf32"]
    torch.set_float32_matmul_precision(precision["float32_matmul_precision"])
    torch.use_deterministic_algorithms(precision["deterministic_algorithms"], warn_only=precision["deterministic_warn_only"])
    source = campaign.source_manifest()["source_id"]
    if _CUSUM_EXTENSION_RECEIPT != request.get("diagnostic_extension"):
        raise RuntimeError("Worker CUSUM extension differs from parent verification")
    if source != request["source_id"] or _hash(__file__) != request["companion_sha256"]:
        raise RuntimeError("Backend or companion changed after parent verification.")
    config = job_config(request["config"], worker["jobs"][0], worker, plan, request["local_root"])
    from lunar_revision.config import scientific_config
    if scientific_config(config) != scientific_config(request["config"]):
        raise RuntimeError("Execution selectors changed the frozen scientific configuration.")
    metadata = {"session_id": session.name, "worker_id": worker["worker_id"], "role": worker["role"],
                "pid": os.getpid(), "hostname": socket.gethostname(), "device": worker["device"],
                "configured_process_count": plan["process_count"], "cpu_threads": config["cpu_threads"],
                "resources": resource_snapshot(), "source_id": source,
                "diagnostic_extension": copy.deepcopy(_CUSUM_EXTENSION_RECEIPT),
                "companion_sha256": request["companion_sha256"], "legacy_partition": plan["legacy_partition"]}
    original_write, original_hardware = campaign.write_json, campaign.hardware_info
    metadata["available_process_hardware"] = original_hardware()
    def routed_write(path, value):
        if Path(path) == campaign.study_root(config) / "progress_index.json":
            path = folder / "progress_index.json"
        return original_write(path, value)
    campaign.write_json = routed_write
    def execution_hardware():
        hardware = original_hardware()
        if worker["device"] == "cpu":
            hardware = {k: v for k, v in hardware.items() if k not in {"cuda", "device", "device_memory_bytes"}}
        return {**hardware, "execution_device": worker["device"],
        "parallel_process_count": plan["process_count"], "cpu_affinity": metadata["resources"]["affinity"],
        "live_worker_processes_at_invocation_start": _live_workers(session),
        "cpu_quota": metadata["resources"]["cpu_quota"], "companion_sha256": request["companion_sha256"],
        "runtime_adapter_sha256": request["runtime"].get("adapter_sha256"),
        "diagnostic_extension_id": _digest(_CUSUM_EXTENSION_RECEIPT),
        "timing_scope": "Concurrent workload; not isolated method timing."}
    campaign.hardware_info = execution_hardware
    results, started = [], time.time()
    try:
        with LocalLease(Path(request["lock_root"]) / (worker["worker_id"] + ".lock")), campaign.Progress(folder / "heartbeat.json", plan["options"]["heartbeat_seconds"]) as progress:
            subject = campaign._recover(config, progress, "production")
            manifest = campaign.freeze_study(config, subject)
            if manifest["study_fingerprint"] != request["study_fingerprint"]:
                raise RuntimeError("Child subject/configuration identity differs from the parent's frozen study.")
            if request["runtime"]["enabled"]:
                adapter = _runtime_module()
                if _hash(adapter.__file__) != request["runtime"]["adapter_sha256"]:
                    raise RuntimeError("Runtime adapter changed after verification.")
                receipt = adapter.install(subject)
                metadata["runtime_receipt"] = receipt
                proof = request["runtime"].get("proofs", {}).get(str(subject.device), {})
                expected_receipt = proof.get("receipt") if proof.get("passed") is True and proof.get("status") == "verified_exact_observed_parity" else None
                metadata["runtime_comparison"] = verify_runtime_receipt(expected_receipt, receipt, folder)
            else:
                metadata["runtime_receipt"] = {"enabled": False}
                _write(folder / "runtime_receipt.json", metadata["runtime_receipt"])
            ready = {"schema": "lunar_worker_ready_v1", "session_token": request["session_token"],
                "worker_id": worker["worker_id"], "pid": os.getpid(), "device": str(subject.device),
                "source_id": source, "study_fingerprint": manifest["study_fingerprint"],
                "diagnostic_extension_id": _digest(_CUSUM_EXTENSION_RECEIPT),
                "companion_sha256": request["companion_sha256"], "adapter_sha256": request["runtime"].get("adapter_sha256"),
                "runtime_enabled": bool(request["runtime"]["enabled"]),
                "backend_identity": metadata["runtime_receipt"].get("backend_identity"), "verified": True,
                "ready_at": time.time()}
            _write(folder / "startup_ready.json", ready)
            _write(Path(request["control_root"]) / "ready" / (worker["worker_id"] + ".json"), ready)
            progress(phase="waiting_for_other_workers", device=str(subject.device))
            progress.emit()
            release = wait_for_startup_release(request["control_root"], ready,
                plan["options"]["startup_timeout_seconds"], request["coordinator_pid"])
            metadata.update(startup_ready_at=ready["ready_at"], startup_release_identity=_digest(release))
            progress(phase="startup_released")
            queue = list(worker["jobs"])
            if worker["device"] == "cpu" or "cpu" in request["runtime"].get("proofs", {}):
                queue += [j for j in request.get("general_jobs", []) if j["worker"] != worker["worker_id"]]
            for job in queue:
                if not claim_job(Path(request["claim_root"]) / (job["unit_id"] + ".json"), worker["worker_id"]):
                    continue
                if job["role"] == "general" and worker["role"] == "native" and "device_transition" not in metadata:
                    progress(phase="native_owner_joining_cpu_queue")
                    transition = transition_to_cpu(subject, request["runtime"])
                    if transition is None:
                        raise RuntimeError("CPU transition is unavailable; no general unit was executed.")
                    worker["device"] = "cpu"
                    metadata.update(device="cpu", role="native_then_general", device_transition=transition,
                                    runtime_receipt=transition["runtime_receipt"])
                    campaign.write_json(folder / "device_transition.json", {**transition, "hardware": original_hardware()})
                receipt_path = folder / "jobs" / (job["unit_id"] + ".json")
                progress(**{key: job[key] for key in ("unit_id", "framework", "condition", "tester_rep")},
                         phase="unit_start", device=worker["device"], reused=False,
                         completed_steps=0, completed_episodes=0, completed_updates=0)
                receipt = {**metadata, "job": job, "planned_worker": job["worker"], "actual_worker": worker["worker_id"],
                           "execution_role": job["role"], "actual_process_count": _live_workers(session),
                           "started_at": time.time(), "status": "running"}
                campaign.write_json(receipt_path, receipt)
                try:
                    with LocalLease(Path(request["lock_root"]) / (job["unit_id"] + ".lock")):
                        cfg = job_config(request["config"], job, worker, plan, request["local_root"])
                        response = campaign.run_campaign(cfg, subject, progress)
                    rows = response.get("units", [])
                    if len(rows) != 1 or rows[0].get("unit_id") != job["unit_id"]:
                        raise RuntimeError("Exact-unit selector returned an unexpected unit set.")
                    receipt.update(status="finished", finished_at=time.time(), result=rows[0])
                    results.append(rows[0])
                except BaseException as exc:
                    receipt.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                                   finished_at=time.time(), error_type=type(exc).__name__, error=str(exc))
                    raise
                finally:
                    campaign.write_json(receipt_path, receipt)
                campaign.write_json(result_path, {**metadata, "status": "running", "started_at": started, "units": results})
                campaign.write_json(folder / "progress_compact.json", {"processed_unit_count": len(results),
                    "last_unit": {key: job[key] for key in ("unit_id", "framework", "condition", "tester_rep")},
                    "actual_device": worker["device"], "last_outcome": rows[0].get("status"), "updated_at": time.time()})
                progress(phase="job_finished", unit_id=job["unit_id"])
            progress(phase="finished")
        campaign.write_json(result_path, {**metadata, "status": "finished", "started_at": started, "finished_at": time.time(), "units": results})
        return 0
    except BaseException as exc:
        campaign.write_json(result_path, {**metadata, "status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
            "started_at": started, "finished_at": time.time(), "units": results,
            "error_type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc()})
        return 130 if isinstance(exc, KeyboardInterrupt) else 1


def _stop_children(processes, grace):
    def send(process, sig):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            pass
    for process in processes:
        if process.poll() is None:
            send(process, signal.SIGINT)
    deadline = time.monotonic() + grace
    try:
        while any(p.poll() is None for p in processes) and time.monotonic() < deadline:
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    forced = []
    for process in processes:
        if process.poll() is None:
            forced.append(process.pid)
            send(process, signal.SIGTERM)
    for process in processes:
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            send(process, signal.SIGKILL)
            process.wait()
    return forced


def run_parallel(config, package_root, options=None):
    """Preflight/freeze once, run persistent disjoint workers, then one review.

    No installation is performed. Keep the notebook setup and existing config.
    Ctrl-C stops this invocation; the next call resumes original unit journals.
    A finished scheduling pass is not a claim that blocked/native units completed.
    """
    session_tick, session_started = time.monotonic(), time.time()
    config = copy.deepcopy(config)
    opts = {**DEFAULT_OPTIONS, **(options or {})}
    if not config.get("profile_frozen"):
        raise RuntimeError("Set profile_frozen=True after reviewing the saved preflight/profile and scientific settings.")
    plan = build_plan(config, opts)
    if not plan["runnable"]:
        raise RuntimeError(plan["reason"] if plan["jobs"] else "The selectors schedule no units.")
    if "testing" not in config["stages"]:
        raise ValueError("The companion requires the testing stage; preparation-only and review-only use the serial entry point.")
    campaign = _load_backend(package_root)
    campaign.validate_config(config)
    import torch
    torch.set_num_threads(int(config["cpu_threads"]))
    resources = resource_snapshot()
    resources["cuda_available"] = bool(torch.cuda.is_available())
    plan = build_plan(config, opts, resources)
    if not plan["runnable"]:
        raise RuntimeError(plan["reason"])
    if any(w["device"] == "cuda" for w in plan["workers"]) and not resources["cuda_available"]:
        raise RuntimeError("native_device=cuda was selected, but CUDA is unavailable.")
    root = campaign.study_root(config)
    lock_root = Path(tempfile.gettempdir()) / "lunar_parallel_leases" / _digest(str(root.resolve()))[:24]
    with LocalLease(lock_root / "coordinator.lock"):
        _serial_guard(root, float(opts["stale_serial_seconds"]))
        _check_partition(root, plan)
        session = root / "acceleration" / (time.strftime("session_%Y%m%dT%H%M%SZ", time.gmtime()) + "_" + uuid.uuid4().hex[:8])
        local = Path(config["local_work_root"]) / "parallel" / session.name
        session.mkdir(parents=True, exist_ok=False)
        _write(session / "plan.json", plan)
        _write(session / "requested_config.json", config)
        active_path = root / "acceleration" / "active_session.json"
        active = {"status": "running", "session": str(session), "pid": os.getpid(), "hostname": socket.gethostname(),
                  "started_at": session_started, "heartbeat_at": time.time(), "worker_pids": [],
                  "lock_scope": "Same-runtime fcntl only; one Colab runtime may write this study."}
        _write(active_path, active)
        heartbeat_stop = threading.Event()
        def keep_active():
            while not heartbeat_stop.wait(float(opts["heartbeat_seconds"])):
                try:
                    active["heartbeat_at"] = time.time()
                    _write(active_path, active)
                except OSError as exc:
                    print(f"Coordinator heartbeat write delayed: {exc}", flush=True)
        heartbeat_thread = threading.Thread(target=keep_active, daemon=True)
        heartbeat_thread.start()
        processes, handles, forced = [], [], []
        class CoordinatorProgress(campaign.Progress):
            def emit(self):
                if not processes:
                    return super().emit()
                with self.lock:
                    state = {k: v for k, v in self.state.items() if k not in {"completed_steps", "completed_episodes", "completed_updates"}}
                try:
                    snapshot = _worker_progress_snapshot(session, plan, processes)
                    state.update(snapshot, heartbeat_at=time.time(), elapsed_seconds=time.monotonic()-self.start)
                    print(time.strftime("[%Y-%m-%dT%H:%M:%SZ]", time.gmtime()), render_worker_progress(snapshot), flush=True)
                    _write(self.path, state)
                    _write(session / "coordinator_progress.json", state)
                except (OSError, ValueError) as exc:
                    print(f"Coordinator alive; worker progress temporarily unavailable: {exc}", flush=True)
        worker_tick = None
        summary = {"status": "preparing", "session": str(session), "plan": plan, "started_at": active["started_at"]}
        try:
            with CoordinatorProgress(session / "coordinator_heartbeat.json", opts["heartbeat_seconds"]) as progress:
                parent_config = copy.deepcopy(config)
                parent_config.update(device="cpu", local_work_root=str(local / "parent"))
                report, subject = campaign.preflight(parent_config, progress)
                campaign.write_json(session / "preflight_report.json", report)
                if subject is None or report.get("status") != "restored":
                    raise RuntimeError("Preflight blocked; inspect this session's preflight_report.json. No workers started.")
                runtime = _verify_runtime(parent_config, campaign, subject, plan, session, progress)
                manifest = campaign.freeze_study(parent_config, subject)
                execution = {"companion_version": VERSION, "companion_sha256": _hash(__file__),
                    "source_id": manifest["source"]["source_id"], "study_fingerprint": manifest["study_fingerprint"],
                    "runtime": runtime, "process_count": plan["process_count"], "resources": resources,
                    "diagnostic_extension": copy.deepcopy(_CUSUM_EXTENSION_RECEIPT),
                    "torch_interop_threads": int(torch.get_num_interop_threads()),
                    "torch_precision": {"float32_matmul_precision": torch.get_float32_matmul_precision(),
                        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
                        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
                        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
                        "deterministic_warn_only": bool(torch.is_deterministic_algorithms_warn_only_enabled())},
                    "timing_scope": "Concurrent execution with preserved scientific budgets; efficiency comparisons must use compatible execution metadata."}
                campaign.write_json(session / "execution_manifest.json", execution)
                del subject
                worker_tick = time.monotonic()
                summary.update(worker_launch_started_at=time.time(), preparation_wall_seconds=worker_tick-session_tick)
                control_root, session_token = local / "startup_control", uuid.uuid4().hex
                for worker in plan["workers"]:
                    folder = session / "workers" / worker["worker_id"]
                    folder.mkdir(parents=True)
                    request = {"session": str(session), "package_root": str(Path(package_root).resolve()),
                        "config": config, "worker": worker, "plan": {k: v for k, v in plan.items() if k not in {"jobs", "workers"}},
                        "local_root": str(local / worker["worker_id"]), "lock_root": str(lock_root),
                        "control_root": str(control_root), "session_token": session_token, "coordinator_pid": os.getpid(),
                        "claim_root": str(local / "claims"), "general_jobs": [j for j in plan["jobs"] if j["role"] == "general"], **execution}
                    request_path = folder / "request.json"
                    campaign.write_json(request_path, request)
                    output = (folder / "stdout.log").open("a", buffering=1)
                    handles.append(output)
                    env = dict(os.environ, PYTHONUNBUFFERED="1")
                    if worker["device"] == "cpu":
                        env["CUDA_VISIBLE_DEVICES"] = ""
                    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                        env[name] = str(config["cpu_threads"])
                    process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--worker-request", str(request_path)],
                                               stdout=output, stderr=subprocess.STDOUT, env=env, start_new_session=True)
                    processes.append(process)
                    active["worker_pids"].append(process.pid)
                    _write(active_path, active)
                expected_ready = {worker["worker_id"]: {"schema": "lunar_worker_ready_v1", "session_token": session_token,
                    "worker_id": worker["worker_id"], "pid": process.pid, "device": worker["device"],
                    "source_id": execution["source_id"], "study_fingerprint": execution["study_fingerprint"],
                    "diagnostic_extension_id": _digest(_CUSUM_EXTENSION_RECEIPT),
                    "companion_sha256": execution["companion_sha256"], "adapter_sha256": runtime.get("adapter_sha256"),
                    "runtime_enabled": bool(runtime["enabled"]), "verified": True,
                    "backend_identity": runtime["proofs"][worker["device"]]["receipt"]["backend_identity"] if runtime["enabled"] else None}
                    for worker, process in zip(plan["workers"], processes)}
                progress(phase="worker_startup", worker_count=len(processes))
                progress.emit()
                summary["startup_barrier"] = release_ready_workers(control_root, expected_ready,
                    {worker["worker_id"]: process for worker, process in zip(plan["workers"], processes)},
                    opts["startup_timeout_seconds"], session / "startup_barrier.json", progress)
                progress(phase="parallel_execution", ready_workers=len(processes))
                progress.emit()
                while any(p.poll() is None for p in processes):
                    if any(p.poll() not in {None, 0} for p in processes):
                        raise RuntimeError("A worker failed; remaining workers are being stopped. Inspect worker logs and receipts before resuming.")
                    time.sleep(min(5, float(opts["heartbeat_seconds"])))
                summary["status"] = "execution_pass_finished" if all(p.returncode == 0 for p in processes) else "worker_failed"
                progress(phase="workers_finished")
        except KeyboardInterrupt:
            summary["status"] = "interrupted"
            forced = _stop_children(processes, float(opts["shutdown_grace_seconds"]))
        except Exception as exc:
            summary.update(status="failed", error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
            forced = _stop_children(processes, float(opts["shutdown_grace_seconds"]))
        finally:
            heartbeat_stop.set()
            heartbeat_thread.join(timeout=2)
            for handle in handles:
                handle.close()
            summary.update(worker_pass_finished_at=time.time(),
                worker_pass_wall_seconds=time.monotonic()-worker_tick if worker_tick is not None else None,
                elapsed_wall_seconds=time.monotonic()-session_tick, forced_termination_pids=forced,
                worker_exit_codes={w["worker_id"]: p.poll() for w, p in zip(plan["workers"], processes)},
                worker_results=[_read(session / "workers" / w["worker_id"] / "result.json", {"worker_id": w["worker_id"], "status": "not_started_or_no_final_receipt"}) for w in plan["workers"]])
            summary.setdefault("startup_barrier", _read(session / "startup_barrier.json", {"status": "not_reached"}))
            summary["worker_errors"] = []
            for worker, result in zip(plan["workers"], summary["worker_results"]):
                worker_id = worker["worker_id"]
                code = summary["worker_exit_codes"].get(worker_id)
                if code in {None, 0} and result.get("status") not in {"failed", "interrupted"}:
                    continue
                folder = session / "workers" / worker_id
                comparison = _read(folder / "runtime_identity_comparison.json", {})
                summary["worker_errors"].append({"worker_id": worker_id, "status": result.get("status"),
                    "exit_code": code, "error_type": result.get("error_type", "WorkerProcessExit"),
                    "error": result.get("error") or f"Worker exited with code {code}; inspect its saved traceback/log.",
                    "result_path": str(folder / "result.json"), "log_path": str(folder / "stdout.log"),
                    "runtime_differences": comparison.get("differences", [])})
            primary_errors = [row for row in summary["worker_errors"] if row["status"] != "interrupted"]
            if primary_errors:
                summary["coordinator_error"] = summary.get("error")
                summary["error"] = " | ".join(f"{row['worker_id']}: {row['error_type']}: {row['error']}" for row in primary_errors)
                if summary["status"] == "execution_pass_finished":
                    summary["status"] = "worker_failed"
                print("Worker failure:", summary["error"], flush=True)
            observed_ids = [row["unit_id"] for result in summary["worker_results"] for row in result.get("units", [])]
            summary["unit_ledger"] = {"planned": len(plan["jobs"]), "finished_scheduling": len(set(observed_ids)),
                "missing_unit_ids": sorted({j["unit_id"] for j in plan["jobs"]} - set(observed_ids)),
                "duplicate_unit_ids": sorted({uid for uid in observed_ids if observed_ids.count(uid) > 1}),
                "note": "A processed unit can remain scientifically blocked or pending; committed unit heads are authoritative."}
            if summary["status"] == "execution_pass_finished" and (summary["unit_ledger"]["missing_unit_ids"] or summary["unit_ledger"]["duplicate_unit_ids"]):
                summary["status"] = "scheduling_incomplete"
            active.update(status=summary["status"], heartbeat_at=time.time())
            _write(active_path, active)
            campaign.write_json(session / "session_report.json", summary)
        if processes and all(p.poll() is not None for p in processes):
            try:
                from lunar_revision.analysis import analyze
                summary["review_started_at"] = time.time()
                summary["report"] = analyze(root, repetitions=plan["repetitions"], output_root=session / "review", verify=bool(opts["analysis_verify"]))
            except KeyboardInterrupt:
                summary["review_error"] = {"type": "KeyboardInterrupt", "message": "Review interrupted after all workers exited; committed evidence remains saved."}
            except Exception as exc:
                summary["review_error"] = {"type": type(exc).__name__, "message": str(exc)}
        summary.update(finished_at=time.time(), elapsed_wall_seconds=time.monotonic()-session_tick,
                       wall_time_scope="Coordinator preparation, verification, imports, overlapping worker execution, shutdown and final review; do not sum overlapping worker durations.")
        campaign.write_json(session / "session_report.json", summary)
        print(f"Parallel session {summary['status']}: {session}", flush=True)
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--plan", action="store_true")
    modes.add_argument("--run", action="store_true")
    modes.add_argument("--worker-request")
    parser.add_argument("--config")
    parser.add_argument("--package-root")
    parser.add_argument("--options", help="JSON options file; no dependency installation is performed")
    args = parser.parse_args(argv)
    if args.worker_request:
        return _worker(args.worker_request)
    if not args.config:
        parser.error("--config is required")
    config, options = _read(args.config), _read(args.options) if args.options else None
    if args.plan:
        print(json.dumps(build_plan(config, options), ensure_ascii=False, indent=2))
        return 0
    if not args.package_root:
        parser.error("--package-root is required for --run")
    result = run_parallel(config, args.package_root, options)
    return 0 if result["status"] == "execution_pass_finished" else 1


if __name__ == "__main__":
    raise SystemExit(main())
