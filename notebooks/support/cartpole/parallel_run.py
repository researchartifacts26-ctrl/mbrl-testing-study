"""Coordinated, resumable CPU execution for the verified CartPole release.

Import this standalone file and call run(config, script_path=...). Importing it
does not start work. The original package, algorithms and scientific budgets
are unchanged. One coordinator owns validation/native/review; isolated child
processes own the existing stable tester-job shards.
"""
from __future__ import annotations

import contextlib
import dataclasses
import datetime
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid

RUNNER_VERSION = "cartpole_cpu_coordinator_v1"
SUPPORTED_SOURCE_ID = "ae2330972d0f30c60028d05b043bbffd4e57bf8baed187e9c984ae153b8f7fbf"
TERMINAL_BLOCKS = {"blocked_missing_artifact", "ineligible"}


def _cpu_capacity():
    """Inspect this runtime's allocation without a benchmark or extra install."""
    logical = os.cpu_count() or 1
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else logical
    quota = None
    source = None
    cpu_max = Path("/sys/fs/cgroup/cpu.max")
    if cpu_max.is_file():
        limit, period = cpu_max.read_text().split()[:2]
        if limit != "max":
            quota, source = int(limit) / int(period), str(cpu_max)
    else:
        for directory in (Path("/sys/fs/cgroup/cpu"), Path("/sys/fs/cgroup/cpu,cpuacct")):
            limit_path = directory / "cpu.cfs_quota_us"
            period_path = directory / "cpu.cfs_period_us"
            if limit_path.is_file() and period_path.is_file():
                limit, period = int(limit_path.read_text()), int(period_path.read_text())
                if limit > 0:
                    quota, source = limit / period, str(limit_path)
                break
    capacity = min(logical, affinity, quota if quota is not None else float("inf"))
    return {"logical_cpus": logical, "affinity_cpus": affinity, "quota_cpus": quota,
            "quota_source": source, "effective_cpu_capacity": capacity,
            "maximum_full_cpu_workers": max(1, int(capacity))}


def _encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(value):
    return hashlib.sha256(_encoded(value)).hexdigest()


def _sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".pending_" + uuid.uuid4().hex)
    with temporary.open("wb") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _json(path, value):
    _write(path, _encoded(value))


def _utcnow():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def _process_start(pid):
    try:
        # Field22 is process start ticks; comm can itself contain spaces.
        return Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, ValueError, IndexError):
        return None


def _alive(record):
    return record.get("boot_id") == _boot_id() and _process_start(record.get("pid", -1)) == record.get("process_start") and record.get("process_start") is not None


def _lock_root(config):
    # Independent of configurable local_work_root, so two notebook kernels
    # pointing at the same study cannot accidentally choose separate locks.
    return Path(tempfile.gettempdir()) / "cartpole_parallel_locks" / _digest(str(config.root.resolve()))


@contextlib.contextmanager
def _file_lock(path, blocking=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError as error:
            raise RuntimeError("Another owning process is already running this study/job; stop it before resuming.") from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


class CooperativeDeadline:
    """Observe stop requests only at existing package checkpoint boundaries."""
    def __init__(self, end, stop_path, owner=None):
        self.end = float(end)
        self.stop_path = Path(stop_path)
        self.owner = owner

    def __float__(self):
        stopped = self.stop_path.exists() or (self.owner is not None and not _alive(self.owner))
        return float("-inf") if stopped else self.end

    def __le__(self, other):
        return float(self) <= other

    def __lt__(self, other):
        return float(self) < other

    def __ge__(self, other):
        return float(self) >= other

    def __gt__(self, other):
        return float(self) > other


def _tensor_digest(weights):
    result = hashlib.sha256()
    for key, tensor in sorted(weights.items()):
        result.update(_encoded([key, str(tensor.dtype), list(tensor.shape)]))
        result.update(tensor.detach().cpu().numpy().tobytes())
    return result.hexdigest()


def _execution_profile(config, subject):
    import importlib.metadata
    import numpy as np
    from cartpole_revision.native_learning import execution_fingerprint
    return {**execution_fingerprint(subject.model), "device": subject.device,
            "torch_threads": config.torch_threads, "numpy": np.__version__,
            "tester_libraries": {name: importlib.metadata.version(name) for name in ("scipy", "scikit-learn", "aalpy")},
            "precision": "float32"}


def _job_terminal(root, job):
    """Verify the actual committed state, without deserializing engine pickle."""
    from cartpole_revision.storage import CommitStore
    directory = Path(root) / "jobs" / job["job_id"]
    identity = {key: value for key, value in job.items() if key not in {"owner_index", "cap", "tester_seed", "job_id"}}
    if not (directory / "HEAD.json").exists():
        return {"job_id": job["job_id"], "terminal": False, "completed": False, "status": "not_committed", "head": None}
    store = CommitStore(directory, identity, readonly=True)
    state = store.analysis_state()
    status = state.get("native_summary", {}).get("status", state.get("status", "unknown"))
    blocked = status in TERMINAL_BLOCKS and bool(state.get("closed_segment"))
    return {"job_id": job["job_id"], "terminal": bool(state.get("completed")) or blocked,
            "completed": bool(state.get("completed")), "status": status,
            "head": store.head["sha256"], "execution_profile": state.get("execution_profile"),
            "blocked_prerequisite": blocked, "reason": state.get("native_summary", {}).get("blocking_reasons")}


def _scope_status(config, jobs, fresh_status_only=None):
    """Status-only prerequisite errors count as attempted, never completed.

    Such errors are accepted only from this invocation's child receipt. Old
    status files alone cannot bypass the barrier or certify any observation.
    """
    fresh_status_only = fresh_status_only or {}
    rows = []
    for job in jobs:
        row = _job_terminal(config.root, job)
        fresh = fresh_status_only.get(job["job_id"])
        if not row["terminal"] and row["head"] is None and fresh and fresh.get("status") in TERMINAL_BLOCKS:
            row.update(terminal=True, completed=False, status=fresh["status"], blocked_prerequisite=True,
                       reason=fresh.get("reason"), invocation_only_prerequisite_receipt=True)
        rows.append(row)
    return {"jobs": rows, "all_terminal": all(row["terminal"] for row in rows),
            "completed_jobs": sum(row["completed"] for row in rows),
            "blocked_jobs": [row for row in rows if row.get("blocked_prerequisite")],
            "pending_jobs": [row["job_id"] for row in rows if not row["terminal"]]}


def _install_worker_locks(config, lock_root):
    """Serialize only identical immutable caches; distinct cases stay parallel."""
    import cartpole_revision.campaign as campaign
    import cartpole_revision.validation as validation
    original_confirm = getattr(validation.confirm_generated_failure, "_parallel_original", validation.confirm_generated_failure)
    original_settings = getattr(campaign.method_settings, "_parallel_original", campaign.method_settings)
    lock_root = Path(lock_root)

    def confirmed(config, subject, row, heartbeat=None):
        if row["condition"] in {"clean", "sham"} or not row.get("physical_failure"):
            return original_confirm(config, subject, row, heartbeat)
        req = {key: value for key, value in row["request"].items()
               if key not in {"request_id", "role", "dataset_split_id", "parent_index", "source_request_id"}}
        identity = {"subject_id": subject.subject_id, "controller_id": row["controller_id"],
                    "clean_request": req, "oracle": row["oracle_id"], "source_code_id": row.get("source_code_id")}
        with _file_lock(lock_root / "confirmations" / (_digest(identity) + ".lock")):
            return original_confirm(config, subject, row, heartbeat)

    def settings(config, framework, controller, condition="clean"):
        if framework != "Indago":
            return original_settings(config, framework, controller, condition)
        with _file_lock(lock_root / "indago_preparation.lock"):
            return original_settings(config, framework, controller, condition)

    confirmed._parallel_original = original_confirm
    settings._parallel_original = original_settings
    validation.confirm_generated_failure = confirmed
    campaign.method_settings = settings


def _fresh_legacy_sessions(config, exclude_session=None):
    now = datetime.datetime.now(datetime.timezone.utc)
    active = []
    for path in (config.root / "status" / "sessions").glob("*.json"):
        try:
            record = _read(path)
            if record.get("parallel_invocation_id") == exclude_session:
                continue
            if record.get("phase") in {"completed", "interrupted_or_error"}:
                continue
            stamp = record.get("heartbeat_at")
            if stamp and 0 <= (now - datetime.datetime.fromisoformat(stamp)).total_seconds() < max(120, config.heartbeat_seconds * 3):
                active.append(str(path))
        except (ValueError, KeyError, TypeError, OSError):
            continue
    return active


def _check_config(config, script_path):
    from cartpole_revision.campaign import _code_identity
    config.validate()
    if config.mode not in {"validate_first", "continue_campaign"}:
        raise ValueError("The production coordinator accepts validate_first or continue_campaign. The pilot is a separate file.")
    if config.worker_index != 0:
        raise ValueError("Run one coordinator with WORKER_INDEX=0; it launches all worker indices itself.")
    if str(config.device) != "cpu" or config.torch_threads != 1:
        raise ValueError("Use DEVICE='cpu' and TORCH_THREADS=1, matching the verified parallel pilot.")
    if not 1 <= config.worker_count <= 8:
        raise ValueError("This coordinator supports one through eight private CPU processes.")
    if "declared_mcts25" in config.controllers and not config.accept_declared_planning_profile:
        raise ValueError("Set ACCEPT_DECLARED_PLANNING_PROFILE=True for the reviewed prospective MCTS controller.")
    if config.horizon != 500 or config.planning_profile.get("num_simulations") != 25:
        raise ValueError("Keep the declared horizon500 and MCTS25 scientific profile.")
    if set(config.stages) - {"validation", "testing", "native"}:
        raise ValueError("Unknown stage selection")
    if not 0 < config.max_session_hours <= 22:
        raise ValueError("Use a positive MAX_SESSION_HOURS no greater than22; safe checkpoint boundaries can extend the invocation slightly.")
    code = _code_identity()
    if code != SUPPORTED_SOURCE_ID:
        raise ValueError("This runner requires the verified repaired package. Its source identity differs; preserve the existing release and use a matching runner.")
    script_path = Path(script_path).resolve()
    return {"runner_version": RUNNER_VERSION, "runner_sha256": _sha(script_path), "source_code_id": code,
            "worker_count": config.worker_count, "device": "cpu", "torch_threads_per_worker": 1,
            "blas_threads_per_worker": 1, "worker_index": 0, "single_vm_only": True}


def check_configuration(config, script_path=None):
    """Read-only configuration check; no checkpoint load or campaign launch."""
    from cartpole_revision.config import coerce
    from cartpole_revision.campaign import _eligibility
    config = coerce(config)
    result = _check_config(config, script_path or __file__)
    capacity = _cpu_capacity()
    if config.worker_count > capacity["maximum_full_cpu_workers"]:
        raise ValueError(f"This runtime exposes only {capacity['effective_cpu_capacity']:g} usable CPU cores for {config.worker_count} workers. Use a runtime with at least {config.worker_count} allocated CPU cores; preserve an existing campaign's worker_count.")
    path = config.root / "parallel_runner" / "identity.json"
    if path.exists():
        old = _read(path)
        if any(old.get(key) != value for key, value in result.items()):
            raise ValueError("Existing parallel runner identity differs. Preserve it; do not mix changed execution settings into its study.")
    campaign = config.root / "campaign_identity.json"
    if campaign.exists():
        old = _read(campaign)
        for key, value in {"scientific_id": config.scientific_id, "source_code_id": result["source_code_id"], "worker_count": config.worker_count}.items():
            if old.get(key) != value:
                raise ValueError("Existing production campaign has a different scientific/source/worker identity. Keep its files and select a separate study ID; configuration-only and pilot files do not cause this conflict.")
    repetitions = (config.first_repetition,) if config.mode == "validate_first" else config.repetitions
    expected = sum(_eligibility(framework, controller, condition)[0]
                   for framework in config.frameworks for controller in config.controllers
                   for condition in config.conditions) * len(repetitions)
    scope = None
    plan_path = config.root / "workload_plan.json"
    if plan_path.exists():
        plan = _read(plan_path)
        if plan.get("scientific_id") == config.scientific_id and plan.get("source_code_id") == result["source_code_id"]:
            jobs = [job for job in plan.get("jobs", []) if _selected_job(config, job)]
            if len(jobs) == expected:
                scope = _scope_status(config, jobs)
    return {**result, "status": "configuration_compatible", "starts_production": False,
            "cpu_capacity": capacity, "expected_tester_jobs_in_scope": expected,
            "saved_tester_scope": scope,
            "pending_count_note": "Verified committed-state counts" if scope is not None else "No complete compatible saved plan yet; counts will be established before work starts",
            "native_learning_enabled": config.allow_native_learning,
            "native_note": "Real method-specific continuations enabled" if config.allow_native_learning else "Native learning methods will remain unlaunched; false does not produce a complete native block"}


def _selected_job(config, job):
    return (job.get("framework") in config.frameworks and job.get("controller") in config.controllers
            and job.get("condition") in config.conditions and job.get("tester_rep") in config.repetitions
            and (config.mode != "validate_first" or job.get("tester_rep") == config.first_repetition))


def _check_unfinished_profiles(config, subject, source_id):
    """Inspect committed identities even if a previous plan is absent/incomplete."""
    profile = _execution_profile(config, subject)
    for identity_path in sorted((config.root / "jobs").glob("*/identity.json")):
        job = {**_read(identity_path), "job_id": identity_path.parent.name}
        if not _selected_job(config, job):
            continue
        if any(job.get(key) != value for key, value in {"scientific_id": config.scientific_id,
                "source_code_id": source_id, "subject_id": subject.subject_id}.items()):
            raise ValueError("A saved tester job has a different scientific/source/subject identity. Preserve its evidence and use a compatible study.")
        state = _job_terminal(config.root, job)
        if state["head"] and not state["completed"] and state.get("execution_profile") not in (None, profile):
            raise ValueError("An unfinished tester job used a different numerical/thread profile. Preserve it and resume its original profile or select a separate study ID; no evidence was rewritten.")


def _stage(config, subject, metadata, session, script_path):
    import torch
    import cartpole_revision
    from cartpole_revision.util import plain
    weights = {key: tensor.detach().cpu() for key, tensor in subject.model.state_dict().items()}
    tensors = _tensor_digest(weights)
    assets = config.root / "parallel_runner" / "assets" / tensors
    assets.mkdir(parents=True, exist_ok=True)
    durable = assets / "weights.pt"
    receipt_path = assets / "weights.json"
    if durable.exists():
        if receipt_path.exists() and _sha(durable) != _read(receipt_path)["sha256"]:
            raise ValueError("Parallel tensor snapshot failed its stored file hash")
        restored = torch.load(durable, map_location="cpu", weights_only=True)
        if _tensor_digest(restored) != tensors:
            raise ValueError("Parallel tensor snapshot differs from the verified resident subject")
        del restored
    else:
        temporary = Path(session["local"]) / "weights.pending.pt"
        torch.save(weights, temporary)
        _write(durable, temporary.read_bytes())
    _json(receipt_path, {"sha256": _sha(durable), "tensor_sha256": tensors, "checkpoint_sha256": subject.checkpoint_sha,
                         "kind": "strict_safe_tensor_snapshot_of_resident_subject_not_new_training"})
    local_weights = Path(session["local"]) / "weights.pt"
    _write(local_weights, durable.read_bytes())
    package_parent = Path(cartpole_revision.__file__).resolve().parent.parent
    setup = plain({"config": dataclasses.asdict(config), "architecture": subject.architecture,
                   "checkpoint_sha256": subject.checkpoint_sha, "subject_id": subject.subject_id,
                   "planning_profile": subject.planning_profile, "local_weights": str(local_weights),
                   "weights_file_sha256": _sha(local_weights), "resident_tensors_sha256": tensors,
                   "metadata": metadata, "source_code_id": SUPPORTED_SOURCE_ID,
                   "runner_sha256": _sha(script_path), "package_parent": str(package_parent),
                   "execution_profile": _execution_profile(config, subject),
                   "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled()})
    _json(Path(session["local"]) / "setup.json", setup)
    _json(Path(session["saved"]) / "setup.json", setup)
    _write(Path(session["saved"]) / "runner.py", Path(script_path).read_bytes())
    _write(Path(session["local"]) / "runner.py", Path(script_path).read_bytes())
    snapshot_root = config.root / "parallel_runner" / "source" / SUPPORTED_SOURCE_ID
    for source in sorted((package_parent / "cartpole_revision").rglob("*")):
        if source.is_file() and (source.suffix == ".py" or source.name in {"SOURCE.json", "LICENSE"}):
            target = snapshot_root / source.relative_to(package_parent)
            if not target.exists():
                _write(target, source.read_bytes())
            elif _sha(target) != _sha(source):
                raise ValueError("Saved source snapshot changed; preserve it for investigation")
    return setup


def _worker(spec_path):
    import traceback
    spec = _read(spec_path)
    saved = Path(spec["saved"])
    name = f"worker_{spec['worker_index']:02d}"
    try:
        import random
        import numpy as np
        import torch
        from types import SimpleNamespace
        import cartpole_revision.campaign as campaign
        from cartpole_revision.config import Config
        from cartpole_revision.storage import Heartbeat
        from cartpole_revision.subject import Subject, models, configure_single_device
        setup = _read(spec["setup"])
        if campaign._code_identity() != setup["source_code_id"] or _sha(__file__) != setup["runner_sha256"]:
            raise ValueError("Worker source/runner identity differs from coordinator")
        config = Config(**setup["config"])
        config.worker_index = spec["worker_index"]
        config.worker_id = name
        config.validate()
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(setup["execution_profile"]["deterministic_algorithms"],
                                          warn_only=setup["deterministic_warn_only"])
        path = Path(setup["local_weights"])
        if _sha(path) != setup["weights_file_sha256"]:
            raise ValueError("Worker source weights failed verification")
        model = configure_single_device(models.MuZeroNetwork(SimpleNamespace(**setup["architecture"])))
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        if _tensor_digest(model.state_dict()) != setup["resident_tensors_sha256"]:
            raise ValueError("Worker tensors differ from verified resident weights")
        subject = Subject(model, setup["architecture"], setup["checkpoint_sha256"], setup["planning_profile"], "cpu")
        if subject.subject_id != setup["subject_id"]:
            raise ValueError("Worker subject identity differs")
        actual_profile = _execution_profile(config, subject)
        if actual_profile != setup["execution_profile"]:
            raise ValueError("Worker numerical/library execution profile differs from coordinator; no tester job was started")
        _install_worker_locks(config, spec["lock_root"])
        deadline = CooperativeDeadline(spec["deadline_monotonic"], spec["stop_path"], spec.get("coordinator"))
        results = []
        status_path = config.root / "status" / "sessions" / (spec["session_id"] + "_" + name + ".json")
        with Heartbeat(status_path, config.heartbeat_seconds) as heartbeat:
            heartbeat.update(parallel_invocation_id=spec["session_id"], worker_index=config.worker_index,
                             worker_count=config.worker_count, runner_sha256=setup["runner_sha256"], phase="worker_ready")
            heartbeat.emit()
            from threadpoolctl import threadpool_info
            _json(saved / (name + ".ready.json"), {"pid": os.getpid(), "boot_id": _boot_id(),
                  "process_start": _process_start(os.getpid()), "status_path": str(status_path),
                  "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
                  "threadpools": threadpool_info(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                  "execution_profile": actual_profile})
            while not Path(spec["go_path"]).exists() and time.monotonic() < deadline:
                time.sleep(.1)
            for job in spec["jobs"]:
                if job["owner_index"] != config.worker_index:
                    raise ValueError("A worker was assigned another worker's job")
                if time.monotonic() >= deadline:
                    break
                with _file_lock(Path(spec["lock_root"]) / "jobs" / (job["job_id"] + ".lock"), blocking=False):
                    outcome = campaign.run_job(config, subject, job, heartbeat, deadline)
                results.append({"job_id": job["job_id"], "result": outcome})
                _json(saved / (name + ".progress.json"), {"worker_index": config.worker_index, "results": results, "updated_at": _utcnow()})
            _json(saved / (name + ".result.json"), {"status": "paused_at_safe_boundary" if time.monotonic() >= deadline else "worker_scope_finished",
                  "worker_index": config.worker_index, "results": results, "assigned_job_count": len(spec["jobs"]), "finished_at": _utcnow()})
    except BaseException as error:
        _json(saved / (name + ".error.json"), {"worker_index": spec["worker_index"], "error": str(error),
              "error_type": type(error).__name__, "traceback": traceback.format_exc(), "timing_gap_possible": True})
        raise


def _spawn_workers(config, subject, plan, session, deadline, script_path, stop_grace_seconds=1200):
    staging_started = time.monotonic()
    setup = _stage(config, subject, session["metadata"], session, script_path)
    selected = session["selected_jobs"]
    processes = []
    logs = []
    saved = Path(session["saved"])
    local = Path(session["local"])
    started = time.monotonic()
    staging_seconds = started - staging_started
    stopping_since = None
    last_print = started
    failure = None
    forced = []
    go_path = local / "ALL_WORKERS_READY.json"
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", PYTHONUNBUFFERED="1")
    env["PYTHONPATH"] = setup["package_parent"] + os.pathsep + env.get("PYTHONPATH", "")
    try:
        for index in range(config.worker_count):
            jobs = [job for job in selected if job["owner_index"] == index]
            if not jobs:
                continue
            spec = {"worker_index": index, "setup": str(local / "setup.json"), "saved": str(saved),
                    "jobs": jobs, "session_id": session["id"], "deadline_monotonic": deadline.end,
                    "stop_path": str(deadline.stop_path), "lock_root": str(_lock_root(config)),
                    "go_path": str(go_path),
                    "coordinator": {key: session[key] for key in ("pid", "process_start", "boot_id")}}
            spec_path = local / f"worker_{index:02d}.spec.json"
            _json(spec_path, spec)
            log = (saved / f"worker_{index:02d}.log").open("ab", buffering=0)
            logs.append(log)
            process = subprocess.Popen([sys.executable, str(local / "runner.py"), "--worker", str(spec_path)],
                                       env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            processes.append((index, process))
            session["workers"].append({"worker_index": index, "pid": process.pid, "process_start": _process_start(process.pid), "boot_id": _boot_id()})
            _json(config.root / "parallel_runner" / "active_session.json", session)
        print(f"Launched {len(processes)} private CPU workers; {len(selected)} assigned tester jobs; one Torch thread per worker.", flush=True)
        while any(process.poll() is None for _, process in processes):
            bad = [(index, process.returncode) for index, process in processes if process.poll() not in (None, 0)]
            if bad and failure is None:
                failure = {"failed_workers": bad}
                _json(deadline.stop_path, {"reason": "worker_error", "at": _utcnow()})
            if failure is None and not go_path.exists() and time.monotonic() < deadline:
                ready_paths = [saved / f"worker_{index:02d}.ready.json" for index, _ in processes]
                if all(path.exists() for path in ready_paths):
                    readiness = {"ready_at": _utcnow(), "workers": [_read(path) for path in ready_paths],
                                 "all_assigned_workers_verified_before_tester_execution": True}
                    _json(saved / "all_workers_ready.json", readiness)
                    _json(go_path, {"ready_at": readiness["ready_at"]})
            if failure is None and time.monotonic() - started > 300:
                unready = [index for index, process in processes if process.poll() is None
                           and not (saved / f"worker_{index:02d}.ready.json").exists()]
                if unready:
                    failure = {"unready_workers": unready, "reason": "Worker initialization exceeded five minutes; inspect its saved log"}
                    _json(deadline.stop_path, {"reason": "worker_initialization_stalled", "at": _utcnow()})
            if time.monotonic() >= deadline and stopping_since is None:
                stopping_since = time.monotonic()
                _json(deadline.stop_path, {"reason": "safe_session_pause", "at": _utcnow()})
                print("Stop requested: workers will finish their current ask/tell unit and commit.", flush=True)
            if stopping_since is not None and time.monotonic() - stopping_since > stop_grace_seconds:
                for index, process in processes:
                    if process.poll() is None:
                        forced.append(index)
                        process.kill()
                failure = {**(failure or {}), "forced_workers": forced, "timing_gap": True,
                           "reason": "Safe-boundary grace expired; uncommitted units will replay from the last valid commit"}
                break
            if time.monotonic() - last_print >= config.heartbeat_seconds:
                updates = []
                for index, process in processes:
                    path = config.root / "status" / "sessions" / f"{session['id']}_worker_{index:02d}.json"
                    row = _read(path) if path.exists() else {}
                    updates.append({"worker": index, "phase": row.get("phase", "starting"), "framework": row.get("framework"),
                                    "episodes": row.get("completed_episodes", 0), "steps": row.get("completed_steps", 0), "alive": process.poll() is None})
                print("Parallel progress:", json.dumps(updates, separators=(",", ":")), flush=True)
                last_print = time.monotonic()
            time.sleep(.5)
    except BaseException:
        _json(deadline.stop_path, {"reason": "coordinator_interrupted", "at": _utcnow()})
        until = time.monotonic() + stop_grace_seconds
        try:
            while any(process.poll() is None for _, process in processes) and time.monotonic() < until:
                time.sleep(.5)
        except KeyboardInterrupt:
            pass
        raise
    finally:
        for index, process in processes:
            if process.poll() is None:
                process.kill()
                forced.append(index)
            process.wait()
        for log in logs:
            log.close()
        if forced:
            _json(saved / "forced_stop.json", {"workers": sorted(set(forced)), "timing_gap": True,
                  "unknown_lost_active_seconds": None, "resume": "Original job checkpoints remain; uncommitted units replay"})
    receipts = []
    for index, process in processes:
        path = saved / f"worker_{index:02d}.result.json"
        error = saved / f"worker_{index:02d}.error.json"
        if path.exists():
            receipts.append(_read(path))
        if process.returncode != 0 or error.exists():
            failure = {**(failure or {}), "worker_error": str(error) if error.exists() else process.returncode}
    result = {"workers_started": len(processes), "receipts": receipts, "failure": failure,
              "staging_seconds": staging_seconds,
              "wall_seconds": time.monotonic() - started, "scope": "Parallel phase makespan; worker active times are not summed"}
    _json(saved / "workers_summary.json", result)
    return result


def _native_stage(config, subject, plan, heartbeat, deadline):
    from cartpole_revision.campaign import prepare_generated_suites
    from cartpole_revision.config import NATIVE_LEARNING
    from cartpole_revision.environment import NativeAdapter
    from cartpole_revision.frameworks.learning import execute_native
    from cartpole_revision.native_learning import SessionBudgetReached
    from cartpole_revision.util import write_json
    from threadpoolctl import threadpool_limits
    adapter = NativeAdapter(subject, config, heartbeat)
    adapter.deadline = deadline
    results = []
    for framework in NATIVE_LEARNING:
        if framework not in config.frameworks or time.monotonic() >= deadline:
            continue
        settings = {**config.native_settings.get(framework, {}), "allow_native_learning": config.allow_native_learning}
        if framework == "μPRL" and "test_suites" not in settings:
            suites = prepare_generated_suites(config, plan)
            if suites:
                settings["test_suites"] = suites
        heartbeat.update(phase="native_pipeline", framework=framework, condition="declared_native_condition", tester_rep=None)
        try:
            with threadpool_limits(limits=1):
                result = execute_native(framework, adapter, config.root / "assets/native", settings,
                                        mode=config.mode, first_block=config.first_native_block)
        except SessionBudgetReached as error:
            result = {"framework": framework, "status": "session_budget_reached", "reason": str(error),
                      "pause_details": getattr(error, "details", {}), "native_alarm": None, "resumable": True}
        write_json(config.root / "native" / framework / "result.json", result)
        results.append(result)
        if result.get("status") == "session_budget_reached":
            break
    return results


def _review(config, session):
    from cartpole_revision.analysis import review
    return review(config.root, repetition=config.first_repetition if config.mode == "validate_first" else None,
                  output_dir=config.root / "reviews" / f"parallel_{config.mode}_{session['id']}", final=False)


@contextlib.contextmanager
def _interrupt_guard(stop_path):
    old = signal.getsignal(signal.SIGINT)
    count = 0
    def stop(signum, frame):
        nonlocal count
        count += 1
        _json(stop_path, {"reason": "user_interrupt", "at": _utcnow()})
        if count == 1:
            print("Pause requested. Waiting for existing safe checkpoint boundaries; a second interrupt aborts that wait.", flush=True)
        else:
            raise KeyboardInterrupt
    try:
        signal.signal(signal.SIGINT, stop)
        yield
    finally:
        signal.signal(signal.SIGINT, old)


def run(config, script_path=None, stop_grace_seconds=1200):
    """Launch all tester workers, then native work after the verified barrier."""
    import torch
    import cartpole_revision.campaign as campaign
    from cartpole_revision.config import coerce, NATIVE_LEARNING, FRAMEWORKS
    from cartpole_revision.storage import Heartbeat
    from cartpole_revision.util import plain, write_json
    from threadpoolctl import threadpool_info, threadpool_limits
    config = coerce(config)
    script_path = Path(script_path or __file__).resolve()
    check = check_configuration(config, script_path)
    if not 0 <= stop_grace_seconds <= 7200:
        raise ValueError("Safe-boundary grace must be between0 and7200seconds")
    started = time.monotonic()
    run_id = uuid.uuid4().hex
    saved = config.root / "parallel_runner" / "invocations" / run_id
    local = Path(config.local_work_root) / "parallel_runner" / run_id
    lock_root = _lock_root(config)
    with _file_lock(lock_root / "coordinator.lock", blocking=False):
        active_path = config.root / "parallel_runner" / "active_session.json"
        if active_path.exists():
            previous = _read(active_path)
            live = [record for record in [previous] + previous.get("workers", []) if _alive(record)]
            if previous.get("status") == "running" and live:
                raise RuntimeError("An earlier coordinator or its workers are still alive. Stop that invocation before resuming; its checkpoints are preserved.")
        active = _fresh_legacy_sessions(config)
        if active:
            raise RuntimeError("Another recent campaign heartbeat is active. Stop its execution cell before using the parallel runner: " + ", ".join(active))
        saved.mkdir(parents=True, exist_ok=True)
        local.mkdir(parents=True, exist_ok=True)
        session = {"id": run_id, "status": "running", "saved": str(saved), "local": str(local), "pid": os.getpid(),
                   "process_start": _process_start(os.getpid()), "boot_id": _boot_id(), "hostname": socket.gethostname(),
                   "created_at": _utcnow(), "workers": [], "runner_sha256": check["runner_sha256"]}
        _json(active_path, session)
        deadline = CooperativeDeadline(started + config.max_session_hours * 3600, local / "STOP.json")
        status_path = config.root / "status" / "sessions" / (run_id + "_coordinator.json")
        phases = {}
        result = None
        fatal = None
        try:
            with _interrupt_guard(deadline.stop_path), threadpool_limits(limits=1), Heartbeat(status_path, config.heartbeat_seconds) as heartbeat:
                heartbeat.update(parallel_invocation_id=run_id, role="coordinator", worker_count=config.worker_count)
                torch.set_num_threads(1)
                phase_start = time.monotonic()
                subject, metadata = campaign._source(config, heartbeat)
                phases["source_restore_or_resident_reuse_seconds"] = time.monotonic() - phase_start
                session["metadata"] = metadata
                identity = {"scientific_id": config.scientific_id, "source_code_id": check["source_code_id"],
                            "subject_id": subject.subject_id, "worker_count": config.worker_count}
                campaign_path = config.root / "campaign_identity.json"
                if campaign_path.exists() and _read(campaign_path) != identity:
                    raise ValueError("Production campaign identity differs. Existing evidence is preserved; use a separate study ID.")
                runner_identity = {key: check[key] for key in ("runner_version", "runner_sha256", "source_code_id", "worker_count", "device", "torch_threads_per_worker", "blas_threads_per_worker", "worker_index", "single_vm_only")}
                runner_identity.update(scientific_id=config.scientific_id, subject_id=subject.subject_id)
                path = config.root / "parallel_runner" / "identity.json"
                if path.exists() and _read(path) != runner_identity:
                    raise ValueError("Parallel execution identity changed. Preserve this campaign and use the matching runner/settings.")
                # Reject incompatible unfinished jobs before new validation or
                # scientific commits. Configuration-only invocations are harmless.
                _check_unfinished_profiles(config, subject, check["source_code_id"])
                _json(path, runner_identity)
                _json(campaign_path, identity)
                _json(saved / "configuration.json", plain(dataclasses.asdict(config)))
                _json(saved / "execution_identity.json", runner_identity)
                _json(saved / "coordinator_runtime.json", {"cpu_capacity": check["cpu_capacity"],
                      "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
                      "threadpools": threadpool_info(), "native_dispatch": "one sequential coordinator after all selected tester jobs are terminal"})
                phase_start = time.monotonic()
                report, plan = campaign._preflight(config, subject, metadata, heartbeat)
                phases["preflight_seconds"] = time.monotonic() - phase_start
                selected = [job for job in plan["jobs"] if config.mode != "validate_first" or job["tester_rep"] == config.first_repetition]
                selected.sort(key=lambda job: (job["tester_rep"], job["controller"], FRAMEWORKS.index(job["framework"]), job["condition"]))
                session["selected_jobs"] = selected
                _json(saved / "selected_jobs.json", selected)
                scope = _scope_status(config, selected)
                validation_ready = True
                if "validation" in config.stages:
                    phase_start = time.monotonic()
                    pairs = campaign.validate_panel(config, subject, heartbeat, deadline)
                    validation_ready = len(pairs) == len(config.controllers) * len(config.conditions) * config.validation_episodes
                    phases["validation_seconds"] = time.monotonic() - phase_start
                workers = {"receipts": [], "failure": None, "workers_started": 0, "wall_seconds": 0}
                if "testing" in config.stages and validation_ready and time.monotonic() < deadline:
                    pending = {row["job_id"] for row in scope["jobs"] if not row["terminal"]}
                    session["selected_jobs"] = [job for job in selected if job["job_id"] in pending]
                    if session["selected_jobs"]:
                        workers = _spawn_workers(config, subject, plan, session, deadline, script_path, stop_grace_seconds)
                    phases["parallel_testing_makespan_seconds"] = workers["wall_seconds"]
                    phases["parallel_staging_seconds"] = workers.get("staging_seconds", 0)
                    fresh = {entry["job_id"]: entry["result"] for receipt in workers["receipts"] for entry in receipt.get("results", [])}
                    scope = _scope_status(config, selected, fresh)
                _json(saved / "tester_barrier.json", scope)
                native_results = []
                native_called = False
                if "native" in config.stages and validation_ready and scope["all_terminal"] and not workers["failure"] and time.monotonic() < deadline:
                    native_called = True
                    phase_start = time.monotonic()
                    with threadpool_limits(limits=1):
                        _json(saved / "native_runtime.json", {"torch_threads": torch.get_num_threads(),
                              "torch_interop_threads": torch.get_num_interop_threads(), "threadpools": threadpool_info()})
                        native_results = _native_stage(config, subject, plan, heartbeat, deadline)
                    phases["native_serial_seconds"] = time.monotonic() - phase_start
                native_unlaunched = [row["framework"] for row in native_results if row.get("status") == "native_learning_not_launched"]
                pause = (time.monotonic() >= deadline or not validation_ready or not scope["all_terminal"]
                         or bool(native_unlaunched) or any(row.get("status") == "session_budget_reached" for row in native_results))
                native_expected = len([framework for framework in NATIVE_LEARNING if framework in config.frameworks])
                if "native" in config.stages and (not native_called or len(native_results) < native_expected):
                    pause = True
                phase_start = time.monotonic()
                review_result = _review(config, session)
                phases["review_seconds"] = time.monotonic() - phase_start
                status = ("first_review_partial_session_limit" if pause else "first_review_saved") if config.mode == "validate_first" else ("invocation_paused" if pause else "invocation_finished")
                if native_unlaunched and config.mode == "validate_first":
                    status = "first_review_partial_native_learning_not_launched"
                if workers["failure"]:
                    status = "parallel_worker_error"
                    pause = True
                result = {"status": status, "recommended_next_mode": "validate_first" if config.mode == "validate_first" and pause else "continue_campaign",
                          "review": review_result, "native_results": native_results, "tester_barrier": scope,
                          "parallel_workers": workers, "phase_wall_seconds": phases,
                          "invocation_wall_seconds": time.monotonic() - started, "native_learning_enabled": config.allow_native_learning,
                          "native_learning_not_launched": native_unlaunched,
                          "production_complete": False, "invocation_directory": str(saved),
                          "completion_note": "Tester barrier includes explicitly blocked methods; native first-block populations can remain pending. Final scientific completion requires the review's actual counts.",
                          "timing_note": "Coordinator elapsed is makespan; worker job active times are separate resource work and must not be summed into elapsed time."}
                _json(saved / "result.json", result)
                _json(config.root / "parallel_runner" / "latest_result.json", result)
                print("Parallel invocation:", status, "| completed tester jobs:", scope["completed_jobs"],
                      "| blocked prerequisites:", len(scope["blocked_jobs"]), "| next mode:", result["recommended_next_mode"], flush=True)
                return result
        except BaseException as error:
            fatal = {"status": "coordinator_interrupted_or_error", "error": str(error), "error_type": type(error).__name__,
                     "invocation_directory": str(saved), "timing_gap_possible": True, "phase_wall_seconds": phases,
                     "invocation_wall_seconds_lower_bound": time.monotonic() - started,
                     "recommended_next_mode": config.mode, "resume": "Preserve the same scientific, worker and numerical settings; resume the same scope"}
            _json(deadline.stop_path, {"reason": "coordinator_error", "at": _utcnow()})
            # _spawn_workers finishes its child cleanup before propagating an
            # exception. The lightweight review reads only committed evidence.
            # Do not create a new review for a pre-execution identity rejection.
            if "preflight_seconds" in phases:
                try:
                    fatal["review"] = _review(config, session)
                except Exception as review_error:
                    fatal["review_error"] = {"type": type(review_error).__name__, "error": str(review_error)}
            _json(saved / "error.json", fatal)
            _json(config.root / "parallel_runner" / "latest_result.json", fatal)
            raise
        finally:
            session.update(status="interrupted_or_error" if fatal else "finished", finished_at=_utcnow())
            session.pop("metadata", None)
            session.pop("selected_jobs", None)
            _json(active_path, session)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        _worker(sys.argv[2])
    else:
        raise SystemExit("Import this file and call check_configuration(config) or run(config). It never starts on import.")
