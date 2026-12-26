"""Explicit, gated CPU execution profile for frozen native Dyna-Q training.

This module never changes a frozen source/configuration file or native artifact
identity. The public context manager verifies a fresh equality gate from the
current production interpreter, then wraps only original train_native calls.
Existing verified complete-batch checkpoints and lease accounting remain the
authority for resume. A failure propagates; a partly advanced learner is never
continued using a fallback planner.

The caller retains the pinned campaign bridge, ownership/configuration checks,
and bounded read-only analysis. No production command runs merely by importing
this module or by invoking its `gate` command.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import importlib.util
import inspect
import io
import json
import os
from pathlib import Path
import platform
import sys
import threading
import time
import types
import uuid


SCHEMA = "frozenlake_native_acceleration_journal_v1"
GATE_SCHEMA = "frozenlake_native_acceleration_gate_v1"
PROFILE_NAME = "fused_bulk_rng_python_indices_scalar_reduction"
CHECKS_ZIP_SHA256 = "04215530f791eedaa23c71d51739b906e6c3932aa24aaf468c9fa42fa20cae84"
CHECKS_MANIFEST_SHA256 = "15cb16547f11a2e58c2c2024d69745bb38ea2e7c7452dedebd96bdd029472506"
BENCHMARK_SHA256 = "4bd3b58f9a80e449b61a6c903e9c7b43be05f28e1651e6a2bcf5d6ae792bafa7"
CANDIDATE_SHA256 = "9b17dcded40e4f60de6cde242a9e32211eae4aa55cff8492e11bd882c1c338cf"
PROFILE_REQUIREMENTS_SHA256 = "62f0726ff9b8f1f548a0dba3e41783bf7e07fe2a823aecace5b7d0d0afaf7027"
REQUIRED_CASES = (
    "clean", "fresh_incomplete_model", "uniform_pairs", "no_truncation_bootstrap",
    "mutation_reward_noise", "mutation_mangled", "mutation_random_transition",
    "mutation_repeat_transition", "mutation_missing_terminal",
    "mutation_missing_state_update", "mutation_no_discount",
    "panel_planner_max_to_min", "panel_model_successor_replace",
    "panel_model_reward_offset", "panel_model_termination_flip",
)
REQUIRED_SOURCE_MEMBERS = (
    "src/frozenlake_revision/learner.py",
    "src/frozenlake_revision/native_training.py",
    "src/frozenlake_revision/native_execution.py",
    "src/frozenlake_revision/env.py",
    "configs/dynaq_frozenlake/new_training_v2.json",
    "agents/dynaq_frozenlake/new8x8_base/state.json",
    "agents/dynaq_frozenlake/new8x8_base/arrays.npz",
)


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _identifier(prefix):
    return prefix + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex


def _json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _digest(value):
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _hash(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text())


def _write_immutable(path, value):
    """Publish once, fsync and read back before allowing dependent work."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _json_bytes(value)
    with path.open("xb") as output:
        output.write(payload)
        output.flush()
        os.fsync(output.fileno())
    if path.read_bytes() != payload:
        raise IOError("Execution-profile receipt read-back failed: " + str(path))
    return _hash(path)


def _outside_inputs(destination, *inputs):
    destination = Path(destination).expanduser().resolve()
    for source in inputs:
        source = Path(source).expanduser().resolve()
        if destination == source or destination.is_relative_to(source):
            raise ValueError("Execution evidence must not be written inside a frozen/input artifact: " + str(destination))
    return destination


def _file_manifest(directory):
    directory = Path(directory).resolve()
    result = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError("Symlink in immutable profile evidence: " + str(path))
        if path.is_file():
            result[str(path.relative_to(directory))] = {"sha256": _hash(path), "bytes": path.stat().st_size}
    return result


def _source_fingerprint(package_root):
    root = Path(package_root).resolve()
    result = {}
    for relative in ("src", "configs"):
        for path in sorted((root / relative).rglob("*")):
            if path.is_file() and path.suffix in {".py", ".json"}:
                if path.is_symlink():
                    raise ValueError("Frozen source/config may not be a symlink: " + str(path))
                result[str(path.relative_to(root))] = _hash(path)
    if not result:
        raise ValueError("No frozen source/configuration files found")
    return result


def _validate_reference_inputs(package_root, checks_root):
    package_root, checks_root = Path(package_root).resolve(), Path(checks_root).resolve()
    manifest_path = checks_root / "checks_manifest.json"
    if not manifest_path.is_file():
        manifest_path = checks_root / "release_manifest.json"
    if not manifest_path.is_file() or _hash(manifest_path) != CHECKS_MANIFEST_SHA256:
        raise ValueError("The exact original speed-check manifest is required")
    manifest = _read(manifest_path)
    entries = {row["path"]: row["sha256"] for row in manifest["files"]}
    verified = {}
    for relative in REQUIRED_SOURCE_MEMBERS:
        path = package_root / relative
        expected = entries.get("frozen_source/" + relative)
        if not expected or not path.is_file() or _hash(path) != expected:
            raise ValueError("Production package differs from the measured frozen native input: " + relative)
        verified[relative] = expected
    for relative, expected in (("profile/benchmark_native_candidates.py", BENCHMARK_SHA256),
                               ("profile/native_profile_candidate.py", CANDIDATE_SHA256)):
        path = checks_root / relative
        if entries.get(relative) != expected or not path.is_file() or _hash(path) != expected:
            raise ValueError("Exact reference equality harness is required: " + relative)
        verified[relative] = expected
    full_source = _source_fingerprint(package_root)
    expected_source = {name[len("frozen_source/"):]: value for name, value in entries.items()
                       if name.startswith(("frozen_source/src/", "frozen_source/configs/")) and
                       Path(name).suffix in {".py", ".json"}}
    if full_source != expected_source:
        changed = sorted(name for name in set(full_source) | set(expected_source)
                         if full_source.get(name) != expected_source.get(name))
        raise ValueError("Full frozen source/configuration differs from the original checked manifest: " + ", ".join(changed))
    return {"checks_manifest_sha256": CHECKS_MANIFEST_SHA256,
            "verified_members": verified, "full_source_config_fingerprint": full_source}


def _validate_stored_profile(profile_evidence_dir, reference):
    """Require stored successful artifacts, never pasted benchmark text alone."""
    root = Path(profile_evidence_dir).resolve()
    required = (
        "checks_manifest.json", "invocation.json", "setup_receipt.json", "setup.log", "profile.log",
        "profile_output/native_profile_report.json", "profile_output/original.prof",
        "profile_output/original_profile.txt", "profile_output/" + PROFILE_NAME + ".prof",
        "profile_output/" + PROFILE_NAME + "_profile.txt",
    )
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise ValueError("Full stored Colab profile artifacts are required at the supplied directory; missing: " + ", ".join(missing))
    if _hash(root / "checks_manifest.json") != CHECKS_MANIFEST_SHA256:
        raise ValueError("Stored profile used a different speed-check package")
    invocation = _read(root / "invocation.json")
    if (invocation.get("schema") != "frozenlake_speed_profile_invocation_v1" or
            invocation.get("status") != "complete" or invocation.get("returncode") != 0 or
            invocation.get("checks_zip_sha256") != CHECKS_ZIP_SHA256 or
            invocation.get("campaign_modified") is not False or
            invocation.get("production_overlay_installed") is not False):
        raise ValueError("Stored profile invocation is not the successful isolated speed check")
    if _read(root / "setup_receipt.json").get("requirements_sha256") != PROFILE_REQUIREMENTS_SHA256:
        raise ValueError("Stored profile setup receipt differs from the checked profile requirements")
    report = _read(root / "profile_output/native_profile_report.json")
    if (report.get("selected_candidate") != PROFILE_NAME or
            report.get("frozen_source_unchanged") is not True or
            report.get("candidate_installed_in_production") is not False):
        raise ValueError("Stored profile does not qualify the selected isolated candidate")
    expected_code = {"benchmark_native_candidates.py": BENCHMARK_SHA256,
                     "native_profile_candidate.py": CANDIDATE_SHA256}
    if report.get("benchmark_and_candidate_sha256") != expected_code:
        raise ValueError("Stored profile benchmark/candidate code differs")
    entries = reference["verified_members"]
    for filename, value in report.get("source_sha256", {}).items():
        if value != entries.get("src/frozenlake_revision/" + filename):
            raise ValueError("Stored profile native source differs: " + filename)
    if set(report.get("source_sha256", {})) != {"learner.py", "native_training.py", "env.py"}:
        raise ValueError("Stored profile lacks required native source identities")
    artifact = report.get("artifact", {})
    if (artifact.get("arrays_sha256") != entries["agents/dynaq_frozenlake/new8x8_base/arrays.npz"] or
            artifact.get("state_json_sha256") != entries["agents/dynaq_frozenlake/new8x8_base/state.json"]):
        raise ValueError("Stored profile used a different complete learner artifact")
    cases = report.get("native_equivalence", [])
    if (len(cases) != len(REQUIRED_CASES) or {row.get("case") for row in cases} != set(REQUIRED_CASES) or
            any(row.get("all_candidates_exact_every_step_and_end_state") is not True or
                row.get("episodes") != 8 or row.get("real_steps", 0) < 1 for row in cases)):
        raise ValueError("Stored profile lacks the complete successful native equivalence suite")
    if report.get("rng_proof", {}).get("all_samples_and_complete_rng_state_equal") is not True:
        raise ValueError("Stored profile RNG equality check did not pass")
    selected = [row for row in report.get("planning_benchmarks", []) if row.get("candidate") == PROFILE_NAME]
    if len(selected) != 1 or selected[0].get("all_arrays_bitwise_and_complete_state_equal") is not True:
        raise ValueError("Stored selected candidate planning equivalence did not pass")
    files = _file_manifest(root)
    return {"run_id": invocation["run_id"], "profile_evidence_sha256": _digest(files),
            "files": files, "selected_candidate": PROFILE_NAME,
            "qualification": "Prior profile is provenance only; current production environment must independently pass."}


def _load_native(package_root):
    root = Path(package_root).resolve()
    src = root / "src"
    for name, module in tuple(sys.modules.items()):
        if name == "frozenlake_revision" or name.startswith("frozenlake_revision."):
            file = getattr(module, "__file__", None)
            if file and not Path(file).resolve().is_relative_to(src):
                raise RuntimeError("A different frozenlake_revision package is already imported")
    sys.path[:] = [entry for entry in sys.path if entry != str(src)]
    sys.path.insert(0, str(src))
    sys.dont_write_bytecode = True
    learner = importlib.import_module("frozenlake_revision.learner")
    native = importlib.import_module("frozenlake_revision.native_training")
    env = importlib.import_module("frozenlake_revision.env")
    for module in (learner, native, env):
        if not Path(module.__file__).resolve().is_relative_to(src):
            raise RuntimeError("Imported native module is outside the selected frozen package")
    return learner, native, env


def _assert_original_api(learner, native):
    for function, expected, filename in (
        (learner.DynaQ.plan, "DynaQ.plan", "learner.py"),
        (native.train_native, "train_native", "native_training.py"),
    ):
        if (not isinstance(function, types.FunctionType) or function.__qualname__ != expected or
                Path(function.__code__.co_filename).resolve() != Path(native.__file__).with_name(filename).resolve()):
            raise RuntimeError("Refusing a repeated or foreign acceleration patch: " + expected)
    storage = importlib.import_module("frozenlake_revision.storage")
    serialization = importlib.import_module("frozenlake_revision.serialization")
    if native.CommitStore is not storage.CommitStore or native.write_json is not serialization.write_json or native.uuid is not uuid:
        raise RuntimeError("Native training storage/provenance bindings were already changed")


def _runtime_fingerprint():
    import numpy as np
    import gymnasium
    packages = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name", "").lower().replace("_", "-")
        if name:
            packages[name] = distribution.version
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        np.show_config()
    numpy_root = Path(np.__file__).resolve().parent
    binaries = {}
    for directory in (numpy_root / "random", numpy_root / "_core"):
        for path in sorted(directory.glob("*.so")):
            binaries[str(path.relative_to(numpy_root))] = _hash(path)
    cpu = {}
    info = Path("/proc/cpuinfo")
    if info.is_file():
        for line in info.read_text().split("\n\n", 1)[0].splitlines():
            key, separator, value = line.partition(":")
            if separator and key.strip() in {"vendor_id", "cpu family", "model", "model name", "stepping", "flags"}:
                cpu[key.strip()] = value.strip()
    thread_keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                   "VECLIB_MAXIMUM_THREADS", "PYTHONHASHSEED", "PYTHONOPTIMIZE", "CUDA_VISIBLE_DEVICES",
                   "NPY_DISABLE_CPU_FEATURES", "NPY_ENABLE_CPU_FEATURES", "OPENBLAS_CORETYPE",
                   "MKL_ENABLE_INSTRUCTIONS", "MKL_CBWR", "OMP_PROC_BIND", "OMP_PLACES", "GOMP_CPU_AFFINITY")
    return {"python": sys.version, "python_optimize": sys.flags.optimize, "python_debug": __debug__,
            "executable": str(Path(sys.executable).absolute()),
            "executable_sha256": _hash(Path(sys.executable).resolve()), "prefix": sys.prefix,
            "base_prefix": sys.base_prefix, "platform": platform.platform(), "machine": platform.machine(),
            "cpu": cpu, "cpu_count": os.cpu_count(),
            "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "thread_environment": {key: os.environ.get(key) for key in thread_keys},
            "packages": dict(sorted(packages.items())), "numpy_build": output.getvalue(),
            "numpy_binaries": binaries, "numpy_file": str(Path(np.__file__).resolve()),
            "gymnasium_file": str(Path(gymnasium.__file__).resolve()),
            "bit_generator": type(np.random.default_rng(0).bit_generator).__name__,
            "precision": "float64", "subject_device": "cpu"}


def _verify_production_runtime(package_root):
    if sys.flags.optimize != 0 or not __debug__:
        raise RuntimeError("The equality gate requires normal Python assertion semantics; do not use -O or PYTHONOPTIMIZE")
    _load_native(package_root)
    cli = importlib.import_module("frozenlake_revision.cli")
    config = _read(Path(package_root) / "configs/dynaq_frozenlake/new_training_v2.json")
    actual = cli._runtime_check({"gymnasium_version": config["gymnasium_version"]})
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        if os.environ.get(key) != "1":
            raise RuntimeError("Start the production interpreter with " + key + "=1 before running the gate")
    import torch
    if torch.version.cuda is not None:
        raise RuntimeError("The verified production execution profile requires the CPU PyTorch build")
    return actual


def _extreme4(row, minimum):
    v0, v1, v2, v3 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
    if minimum:
        if v1 <= v0 or v1 != v1: v0 = v1
        if v2 <= v0 or v2 != v2: v0 = v2
        if v3 <= v0 or v3 != v3: v0 = v3
    else:
        if v1 >= v0 or v1 != v1: v0 = v1
        if v2 >= v0 or v2 != v2: v0 = v2
        if v3 >= v0 or v3 != v3: v0 = v3
    return v0


def _make_fast_plan(original_plan, integer_validator):
    """The measured selected kernel, with its original sequential arithmetic."""
    def plan(self, steps, *, schedule=None, record=True):
        if record or schedule is not None:
            return original_plan(self, steps, schedule=schedule, record=record)
        steps = integer_validator(steps, "planning steps")
        if steps < 0:
            raise ValueError("planning steps cannot be negative")
        if steps == 0:
            return []
        if not self.observed_pairs:
            raise ValueError("planning requires observed model support")
        samples = None
        pairs, states, actions = self.observed_pairs, self.observed_states, self.observed_actions
        if self.config.planning_sample == "uniform_observed_pairs":
            indices = self.rng.integers(len(pairs), size=steps)
            samples = (pairs[i] for i in indices.tolist())
        else:
            action_count = len(actions[states[0]])
            if all(len(actions[s]) == action_count for s in states):
                indices = self.rng.integers([0, 0], [len(states), action_count], size=(steps, 2))
                samples = ((states[i], actions[states[i]][j]) for i, j in indices.tolist())
        if samples is None:
            samples = (self._sample_pair(self.rng) for _ in range(steps))
        q, next_states, rewards = self.q, self.model_next, self.model_reward
        terminal, truncated = self.model_terminated, self.model_truncated
        reads, observed = self.planning_read_counts, self.observed
        alpha, gamma = self.config.alpha, self.config.gamma
        bootstrap, minimum = self.config.bootstrap_on_truncation, self.planning_backup == "min"
        for s, a in samples:
            if not observed[s, a]:
                raise ValueError("cannot plan from an unobserved model entry")
            nxt, reward = int(next_states[s, a]), float(rewards[s, a])
            if terminal[s, a] or (truncated[s, a] and not bootstrap):
                target = reward
            else:
                target = reward + gamma * _extreme4(q[nxt], minimum)
            before = float(q[s, a])
            q[s, a] += alpha * (target - before)
            reads[s, a] += 1
            self.planning_updates += 1
        return []
    return plan


def _reference_harness(package_root, checks_root, unused_output):
    """Import only hash-pinned reference code, without invoking benchmark main."""
    path = Path(checks_root) / "profile/benchmark_native_candidates.py"
    candidate_path = Path(checks_root) / "profile/native_profile_candidate.py"
    if _hash(path) != BENCHMARK_SHA256 or _hash(candidate_path) != CANDIDATE_SHA256:
        raise ValueError("Reference harness changed after validation")
    existing = sys.modules.get("native_profile_candidate")
    if existing is not None and Path(existing.__file__).resolve() != candidate_path.resolve():
        raise RuntimeError("A different reference candidate module is already imported")
    previous_argv, previous_path = sys.argv, list(sys.path)
    name = "_frozenlake_acceleration_reference_" + uuid.uuid4().hex
    try:
        sys.argv = [str(path), "--package-root", str(package_root), "--output-dir", str(unused_output)]
        sys.path.insert(0, str(path.parent))
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.argv, sys.path[:] = previous_argv, previous_path
    return module


def _run_equality_checks(package_root, checks_root, gate_directory):
    if sys.flags.optimize != 0 or not __debug__:
        raise RuntimeError("The reference equality checks require Python assertions to remain enabled")
    import numpy as np
    learner, native, env = _load_native(package_root)
    _assert_original_api(learner, native)
    harness = _reference_harness(package_root, checks_root, Path(gate_directory) / "unused_benchmark_output")
    original = learner.DynaQ.plan
    kernel = _make_fast_plan(original, env._integer)
    harness.extreme4 = _extreme4
    reduction = harness.reduction_proof()
    rng = harness.rng_proof()
    base, artifact = harness.load_base()
    cases = harness.native_cases()
    if tuple(case["name"] for case in cases) != REQUIRED_CASES:
        raise RuntimeError("Reference native scenario suite changed")
    results = []
    for case in cases:
        a, b = harness.prepare(base, None, case), harness.prepare(base, None, case)
        b.plan = types.MethodType(kernel, b)
        left, right = harness.native_compute(a, case, 8, proof=True), harness.native_compute(b, case, 8, proof=True)
        harness.assert_same(a, b)
        for name in ("evidence", "environment", "mutation"):
            if left[name] != right[name]:
                raise AssertionError("Production runtime native equivalence failed: " + case["name"] + "/" + name)
        if left["mutation_buffer"].tobytes() != right["mutation_buffer"].tobytes():
            raise AssertionError("Production runtime mutation buffer differs: " + case["name"])
        row = {"case": case["name"], "episodes_per_implementation": 8, "real_steps": left["real_steps"],
               "mutation_activations": left["mutation"]["activations"], "panel_reapplications": left["panel_reapplications"],
               "exact_every_completed_plan_and_final_state": True}
        results.append(row)
        print("Production-environment equality gate:", case["name"], "passed", flush=True)
    dispatch = []
    for record, schedule in ((True, None), (False, base.planning_schedule(100, seed=99)),
                             (True, base.planning_schedule(100, seed=99))):
        a, b = base.clone(identity="execution_gate_dispatch"), base.clone(identity="execution_gate_dispatch")
        b.plan = types.MethodType(kernel, b)
        if a.plan(100, record=record, schedule=schedule) != b.plan(100, record=record, schedule=schedule):
            raise AssertionError("Original record/schedule dispatch changed")
        harness.assert_same(a, b)
        dispatch.append({"record": record, "schedule_supplied": schedule is not None, "exact": True})
    _assert_original_api(learner, native)
    return {"cases": results, "reduction": reduction, "rng": rng, "dispatch": dispatch, "artifact": artifact,
            "disposable_engineering_episodes": 240, "production_training_episodes": 0,
            "production_evaluation_executions": 0, "all_checks_passed": True}


def run_production_gate(*, package_root, checks_root, profile_evidence_dir, gates_root):
    """Run the complete equality suite in this actual production interpreter."""
    package_root, checks_root = Path(package_root).resolve(), Path(checks_root).resolve()
    profile_evidence_dir = Path(profile_evidence_dir).resolve()
    gates_root = _outside_inputs(gates_root, package_root, checks_root, profile_evidence_dir)
    reference = _validate_reference_inputs(package_root, checks_root)
    source_profile = _validate_stored_profile(profile_evidence_dir, reference)
    production_runtime = _verify_production_runtime(package_root)
    runtime = _runtime_fingerprint()
    overlay_hash = _hash(__file__)
    gate_id = _identifier("gate")
    directory = gates_root / gate_id
    directory.mkdir(parents=True, exist_ok=False)
    started = _utc()
    _write_immutable(directory / "start.json", {"schema": GATE_SCHEMA, "gate_id": gate_id,
                     "status": "running", "started_at_utc": started, "overlay_sha256": overlay_hash,
                     "source_profile_run_id": source_profile["run_id"], "runtime_fingerprint_sha256": _digest(runtime)})
    began = time.perf_counter()
    try:
        equality = _run_equality_checks(package_root, checks_root, directory)
        if _hash(__file__) != overlay_hash or _source_fingerprint(package_root) != reference["full_source_config_fingerprint"]:
            raise RuntimeError("Overlay or frozen source/config changed during equality gate")
        if _runtime_fingerprint() != runtime:
            raise RuntimeError("Production runtime/build/environment changed during equality gate")
        receipt = {"schema": GATE_SCHEMA, "gate_id": gate_id, "status": "passed", "started_at_utc": started,
                   "finished_at_utc": _utc(), "wall_seconds": time.perf_counter() - began,
                   "package_root": str(package_root), "checks_root": str(checks_root),
                   "profile_evidence_dir": str(profile_evidence_dir), "overlay_sha256": overlay_hash,
                   "profile_name": PROFILE_NAME, "reference": reference, "source_profile": source_profile,
                   "runtime": runtime, "runtime_fingerprint_sha256": _digest(runtime),
                   "production_runtime_check": production_runtime, "equality": equality,
                   "boundary": "Verified completed plan calls and original complete-batch durable commits; never mid-plan resume",
                   "source_and_configuration_modified": False, "production_overlay_installed": False}
        receipt["profile_id"] = _digest({key: receipt[key] for key in
            ("schema", "overlay_sha256", "profile_name", "reference", "source_profile", "runtime_fingerprint_sha256")})
        path = directory / "gate_receipt.json"
        _write_immutable(path, receipt)
        return path
    except BaseException as error:
        _write_immutable(directory / "failed.json", {"schema": GATE_SCHEMA, "gate_id": gate_id,
                         "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                         "started_at_utc": started, "finished_at_utc": _utc(),
                         "exception_type": type(error).__name__, "wall_seconds": time.perf_counter() - began,
                         "production_overlay_installed": False})
        raise


@dataclass(frozen=True)
class _VerifiedToken:
    package_root: Path
    profile_id: str
    gate_receipt_sha256: str
    provenance: dict


def _verify_gate(*, package_root, checks_root, profile_evidence_dir, gate_receipt):
    package_root, checks_root = Path(package_root).resolve(), Path(checks_root).resolve()
    gate_receipt = Path(gate_receipt).resolve()
    receipt = _read(gate_receipt)
    if (receipt.get("schema") != GATE_SCHEMA or receipt.get("status") != "passed" or
            receipt.get("profile_name") != PROFILE_NAME or receipt.get("equality", {}).get("all_checks_passed") is not True):
        raise ValueError("A complete passed production-environment equality gate is required")
    equality = receipt["equality"]
    cases = equality.get("cases", [])
    if (len(cases) != len(REQUIRED_CASES) or {row.get("case") for row in cases} != set(REQUIRED_CASES) or
            any(row.get("exact_every_completed_plan_and_final_state") is not True or
                row.get("episodes_per_implementation") != 8 or row.get("real_steps", 0) < 1 for row in cases) or
            equality.get("rng", {}).get("all_samples_and_complete_rng_state_equal") is not True or
            equality.get("reduction", {}).get("bitwise_min_max_checks") != 24802 or
            len(equality.get("dispatch", [])) != 3 or any(row.get("exact") is not True for row in equality["dispatch"]) or
            equality.get("disposable_engineering_episodes") != 240 or
            equality.get("production_training_episodes") != 0 or equality.get("production_evaluation_executions") != 0):
        raise ValueError("Production equality gate coverage is incomplete or inconsistent")
    if receipt.get("overlay_sha256") != _hash(__file__):
        raise ValueError("Overlay changed after the equality gate; rerun the gate")
    reference = _validate_reference_inputs(package_root, checks_root)
    profile = _validate_stored_profile(profile_evidence_dir, reference)
    if reference != receipt["reference"] or profile != receipt["source_profile"]:
        raise ValueError("Frozen inputs or stored source-profile artifacts changed after the gate")
    _verify_production_runtime(package_root)
    runtime = _runtime_fingerprint()
    if runtime != receipt["runtime"] or _digest(runtime) != receipt["runtime_fingerprint_sha256"]:
        raise ValueError("Current production interpreter/build/CPU/environment differs from the gate; rerun it here")
    expected_id = _digest({key: receipt[key] for key in
        ("schema", "overlay_sha256", "profile_name", "reference", "source_profile", "runtime_fingerprint_sha256")})
    if receipt.get("profile_id") != expected_id:
        raise ValueError("Execution profile identity is inconsistent")
    return _VerifiedToken(package_root, expected_id, _hash(gate_receipt),
        {"gate_receipt": str(gate_receipt), "gate_id": receipt["gate_id"], "overlay_sha256": receipt["overlay_sha256"],
         "runtime_fingerprint_sha256": receipt["runtime_fingerprint_sha256"],
         "source_profile_run_id": profile["run_id"], "source_profile_evidence_sha256": profile["profile_evidence_sha256"],
         "frozen_source_config_fingerprint_sha256": _digest(reference["full_source_config_fingerprint"]),
         "source_identity_preserved": True, "test_only": False})


def _head_summary(result):
    if result is None:
        return None, 0
    return copy.deepcopy(result["reference"]), int(result["state"]["completed"])


@contextlib.contextmanager
def _native_training_scope(token, receipts_root, runner_identity):
    """Private hook/fixture seam; public callers must use verified scope below."""
    learner, native, env = _load_native(token.package_root)
    _assert_original_api(learner, native)
    receipts_root = _outside_inputs(receipts_root, token.package_root)
    original_train, original_plan = native.train_native, learner.DynaQ.plan
    original_store, original_uuid, original_write = native.CommitStore, native.uuid, native.write_json
    owner_thread = threading.get_ident()
    kernel = _make_fast_plan(original_plan, env._integer)
    execution_id = _identifier("execution")
    directory = receipts_root / execution_id
    directory.mkdir(parents=True, exist_ok=False)
    execution_started = _utc()
    common = {"schema": SCHEMA, "execution_id": execution_id, "profile_id": token.profile_id,
              "gate_receipt_sha256": token.gate_receipt_sha256,
              "overlay_sha256": token.provenance.get("overlay_sha256"),
              "unit_id": None, "unit_session_id": None, "call_id": None,
              "training_id": None, "native_session_id": None,
              "timing_scope": "inclusive_not_additive", "native_training_only": True}
    _write_immutable(directory / "start.json", {**common, "event": "execution_start", "status": "running",
        "started_at_utc": execution_started, "activation_started_at_utc": execution_started,
        "runner_identity": copy.deepcopy(runner_identity), "provenance": copy.deepcopy(token.provenance)})
    active = False
    calls = []
    scope_started = time.perf_counter()

    def wrapped_train(ctx, key, *args, **kwargs):
        nonlocal active
        if threading.get_ident() != owner_thread or active:
            raise RuntimeError("Native acceleration requires one non-reentrant owner thread per worker process")
        if (learner.DynaQ.plan is not original_plan or native.CommitStore is not original_store or
                native.uuid is not original_uuid or native.write_json is not original_write):
            raise RuntimeError("Native planning/storage bindings changed before training")
        call_id, started = _identifier("training"), _utc()
        call_directory = directory / "training" / call_id
        unit = copy.deepcopy(ctx.unit)
        trace = {**common, "call_id": call_id, "unit_id": unit["unit_id"],
                 "unit_session_id": getattr(ctx, "session_id", None), "unit": unit,
                 "started_at_utc": started, "key": str(key), "status": "running",
                 "pre_head": None, "post_head": None, "pre_completed": None, "post_completed": None,
                 "planning_calls_completed": 0, "planning_updates_completed": 0,
                 "planning_calls_attempted": 0, "commit_references": [],
                 "actual_new_training_episodes": None, "durable_new_training_episodes": None,
                 "native_receipts": {}, "exception_type": None,
                 "durability_after_failed_commit_unknown": False,
                 "post_head_semantics": "last_successfully_returned_verified_commit"}
        began = time.perf_counter()
        latest_seen = False

        class TracedStore(original_store):
            def __init__(self, store_directory, local_directory, identity, owner, **store_kwargs):
                super().__init__(store_directory, local_directory, identity, owner, **store_kwargs)
                trace.update(training_id=identity, native_artifact_directory=str(Path(store_directory)), native_owner=owner)

            def latest(self, **latest_kwargs):
                nonlocal latest_seen
                result = super().latest(**latest_kwargs)
                if not latest_seen:
                    trace["pre_head"], trace["pre_completed"] = _head_summary(result)
                    trace["post_head"], trace["post_completed"] = _head_summary(result)
                    trace["initial_recovery_report"] = copy.deepcopy(self.recovery_report)
                    latest_seen = True
                return result

            def commit(self, state, records, **commit_kwargs):
                if commit_kwargs.get("session_id") != trace["native_session_id"] or not trace["native_session_id"]:
                    raise RuntimeError("Native commit session differs from durable acceleration mapping")
                try:
                    result = super().commit(state, records, **commit_kwargs)
                    trace["post_head"], trace["post_completed"] = _head_summary(result)
                    trace["commit_references"].append({"reference": copy.deepcopy(result["reference"]),
                        "completed": trace["post_completed"], "native_session_id": result["manifest"]["session_id"]})
                    return result
                except BaseException:
                    # HEAD can have been published before a final read-back fails.
                    # Never turn the last returned head into a claim of no later work.
                    trace["durability_after_failed_commit_unknown"] = True
                    raise

        class TrainingUuid:
            def uuid4(self):
                value = original_uuid.uuid4()
                if trace["native_session_id"] is not None or trace["training_id"] is None or not latest_seen:
                    raise RuntimeError("Unexpected original native invocation allocation order")
                trace["native_session_id"] = value.hex
                mapping = {**trace, "event": "native_started", "status": "running",
                           "mapping_written_before_native_episode_execution": True,
                           "commit_attribution_rule": "Original COMMITTED.json manifest session_id equals native_session_id"}
                _write_immutable(call_directory / "native_started.json", mapping)
                return value

        def observed_write(path, value):
            result = original_write(path, value)
            name = Path(path).name
            native_session = trace["native_session_id"]
            if native_session and name in {native_session + ".started.json", native_session + ".finished.json"}:
                if value.get("session_id") != native_session or value.get("training_id") != trace["training_id"]:
                    raise RuntimeError("Original native invocation receipt identity differs")
                trace["native_receipts"][name] = {"path": str(path), "sha256": _hash(path), "record": copy.deepcopy(value)}
                if name.endswith(".finished.json"):
                    trace["actual_new_training_episodes"] = int(value["new_training_episodes"])
                    trace["original_native_status"] = value["status"]
                    trace["cache_hit"] = bool(value["cache_hit"])
            return result

        def counted_plan(obj, steps, *, schedule=None, record=True):
            if threading.get_ident() != owner_thread or record or schedule is not None:
                return original_plan(obj, steps, schedule=schedule, record=record)
            trace["planning_calls_attempted"] += 1
            before = obj.planning_updates
            result = kernel(obj, steps, schedule=schedule, record=record)
            trace["planning_calls_completed"] += 1
            trace["planning_updates_completed"] += obj.planning_updates - before
            return result

        error = None
        try:
            active = True
            native.CommitStore, native.uuid, native.write_json = TracedStore, TrainingUuid(), observed_write
            learner.DynaQ.plan = counted_plan
            result = original_train(ctx, key, *args, **kwargs)
            trace["status"] = "complete"
            return result
        except BaseException as caught:
            error = caught
            trace["status"] = "interrupted" if isinstance(caught, (KeyboardInterrupt, SystemExit)) else "failed"
            trace["exception_type"] = type(caught).__name__
            raise
        finally:
            learner.DynaQ.plan = original_plan
            native.CommitStore, native.uuid, native.write_json = original_store, original_uuid, original_write
            active = False
            if trace["pre_completed"] is not None and trace["post_completed"] is not None:
                trace["durable_new_training_episodes"] = trace["post_completed"] - trace["pre_completed"]
            trace.update(event="training_finish", finished_at_utc=_utc(), wall_seconds=time.perf_counter() - began,
                         uncommitted_work_must_not_resume=True,
                         new_episode_count_may_include_uncommitted_work=True,
                         durable_episode_count_is_lower_bound=trace["durability_after_failed_commit_unknown"])
            calls.append({"call_id": call_id, "unit_id": trace["unit_id"], "unit_session_id": trace["unit_session_id"],
                          "training_id": trace["training_id"], "native_session_id": trace["native_session_id"],
                          "status": trace["status"], "planning_calls_completed": trace["planning_calls_completed"]})
            try:
                _write_immutable(call_directory / "finish.json", trace)
            except BaseException as journal_error:
                if error is not None:
                    raise RuntimeError("Native training failed and its acceleration finish receipt could not be published") from error
                raise RuntimeError("Native work may be durable, but its acceleration finish receipt failed; stop and inspect original commits") from journal_error

    status, exception_type = "complete", None
    try:
        native.train_native = wrapped_train
        yield {"execution_id": execution_id, "profile_id": token.profile_id, "receipt_directory": str(directory)}
    except BaseException as error:
        status = "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed"
        exception_type = type(error).__name__
        raise
    finally:
        native.train_native = original_train
        learner.DynaQ.plan = original_plan
        native.CommitStore, native.uuid, native.write_json = original_store, original_uuid, original_write
        _write_immutable(directory / "finish.json", {**common, "event": "execution_finish", "status": status,
            "started_at_utc": execution_started, "finished_at_utc": _utc(), "wall_seconds": time.perf_counter() - scope_started,
            "runner_identity": copy.deepcopy(runner_identity), "provenance": copy.deepcopy(token.provenance),
            "calls": calls, "exception_type": exception_type, "original_bindings_restored": True})


@contextlib.contextmanager
def verified_acceleration_scope(*, package_root, checks_root, profile_evidence_dir, gate_receipt,
                                receipts_root, runner_identity):
    """Verify the actual production gate, then preserve the caller's CLI bridge."""
    token = _verify_gate(package_root=package_root, checks_root=checks_root,
                         profile_evidence_dir=profile_evidence_dir, gate_receipt=gate_receipt)
    receipts_root = _outside_inputs(receipts_root, package_root, checks_root, profile_evidence_dir)
    with _native_training_scope(token, receipts_root, runner_identity) as execution:
        yield execution


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    gate = commands.add_parser("gate", help="Run equality checks in this production interpreter; never launch production")
    for name in ("package-root", "checks-root", "profile-evidence-dir", "gates-root"):
        gate.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args(argv)
    result = run_production_gate(package_root=args.package_root, checks_root=args.checks_root,
                                 profile_evidence_dir=args.profile_evidence_dir, gates_root=args.gates_root)
    print(json.dumps({"gate_receipt": str(result), "status": "passed", "production_launched": False}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
