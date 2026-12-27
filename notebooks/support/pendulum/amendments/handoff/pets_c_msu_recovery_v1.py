"""Target-only, separately identified PETS MSU block-10 numerical recovery.

No old coordinator is invoked.  No old checkpoint or diagnostic weights are a
production starting point.  The frozen training loop is called with private
globals; its model/data/optimizer/sampling budgets are unchanged.  This module
ends at an exported asset awaiting an explicit, separately identified C handoff.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager
from dataclasses import asdict, replace
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import socket
import tempfile
import time
import types
import uuid
import zipfile

import numpy as np
import torch
import pets_parallel as p
import pets_revision.training as frozen_training
import pets_revision.subject as frozen_subject
import pets_revision.task as frozen_task
from pets_revision.config import StudyConfig
from pets_revision.persistence import CommitStore, Heartbeat, TRACE_ARRAYS
from pets_revision.subject import EnsembleDynamics, PETSConfig, PETSSubject
from pets_revision.training import TrainingManager, canonical_request
from pets_revision.util import (
    EvidenceError, atomic_bytes, atomic_json, digest, hash_file, isolated_torch_seed,
    now, plain, read_json, synchronize, hardware,
)

SCHEMA = "pets_c_msu_block10_targeted_training_recovery_v1"
NEW_LEARNER_ID = "pets_msu_conditional_reward_training_reconstructed_v1"
KNOWN_FAILED_ID = "e2a3c08769820c8ab0f870151e6e1df632a52b974a6a85ecf2a691af268a599f"
CORE_SOURCE_ID = "31dfafdf8f6ce79f6adce9ce49d54d63d9b90607ec333664d1b9c0268d2c4f83"
PARALLEL_SHA = "41e1fed01cf30cddc9e2746124b67d7a361d0854563dd13b2a52d20743e2d77f"
OLD_INVOCATION_ID = "19521fcf50294bcdbe4d2c12b3b927a2"
EVIDENCE_HASHES = {
    "terminal.json": "e725832e338984222cd86113b2c71d194361e0bd880635f75cc751f012b6a099",
    "invocation.json": "e0dc462d523cbf05ca34e30ccea4664b2732a6821d7dbba7d0443a5f62725546",
    "incomplete_model_parameters.npz": "d75301ac54765815fda17e92244adfdb7528abd934da009d7fb0e439afb3bc0e",
    "observed_result.json": "0580f43ce95c4f311944d635cb25cf529783e83eee1b69f7fcf7d2d2b34331d6",
    "observed_trace.npz": "f279937118fbe7dbfc3be6f100861a5e59996016acb013243fa6b045e728a356",
}
POLICY = {
    "schema": SCHEMA,
    "scope": "only failed MSU block10; not C population execution",
    "initialization": "fresh same-seed weights; no old checkpoint or prefix import",
    "finite_population": "original frozen evaluator tuple unchanged when intermediates and returns are finite",
    "nonfinite_population": "same candidates/member, private frozen evaluator with reward-only guard",
    "reward_guard": "widen existing FP32 theta and finite state/action values only at nonfinite reward entries",
    "finite_candidate_scores": "byte equality required after guarded recomputation",
    "neural_dtype": "float32", "accumulation": "original float32 order",
    "state_projection": "none", "action_fallback": "none", "candidate_discard": "none",
    "intermediate_check": "non-mutating finite checks of neural inputs, deltas and next states",
    "unresolved_numerical_values": "terminal error, never a detected agent failure or mutant kill",
    "training_budget": {"warmup_episodes": 5, "learning_episodes": 20, "episode_len": 200,
                        "batches_per_learning_episode": 50, "batch_size": 256, "ensemble_size": 5},
    "runtime": "first start on A100_80GB/A100_40GB/L4/T4; resume same GPU family/software/precision group only",
    "cross_GPU_bitwise_equivalence": False, "automatic_retry": False,
    "population_execution": False, "A_B_rerun": False,
}
_LOADED_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
_FROZEN_TRAIN = TrainingManager._train
_FROZEN_EVALUATE = PETSSubject._evaluate
_FROZEN_REWARD = frozen_subject.planning_reward
_FROZEN_ROLLOUT = frozen_task.rollout


def require(condition, message):
    if not condition:
        raise EvidenceError(message)


def clone_function(function, replacements):
    """Private global bindings, with the original bytecode and call semantics."""
    namespace = dict(function.__globals__)
    require(set(replacements).issubset(namespace), "Unexpected frozen global replacement")
    namespace.update(replacements)
    out = types.FunctionType(function.__code__, namespace, function.__name__,
                             function.__defaults__, function.__closure__)
    out.__kwdefaults__ = copy.copy(function.__kwdefaults__)
    out.__annotations__ = copy.copy(function.__annotations__)
    return out


def _absolute(path):
    path = Path(path).expanduser()
    require(path.is_absolute(), "Use absolute project paths")
    require(not any(x.is_symlink() for x in (path, *path.parents)), "Symlink project paths are not allowed")
    return path.resolve()


def validate_roots(original_root, c_root, recovery_root, diagnostic_root):
    roots = {"original": _absolute(original_root), "old_c": _absolute(c_root),
             "recovery": _absolute(recovery_root), "diagnostic": _absolute(diagnostic_root)}
    roots["old_b"] = _absolute(roots["original"].parent / (roots["original"].name + "-pets-reps6-10"))
    values = list(roots.values())
    for i, a in enumerate(values):
        for b in values[i+1:]:
            require(a != b and a not in b.parents and b not in a.parents,
                    "Recovery and previous projects must be separate non-nested directories")
    require(len(roots["recovery"].parts) >= 5, "Recovery root is too broad")
    require(roots["recovery"].name == "mbrl-testing-revision-pets-msu-block10-recovery-v1",
            "Keep the dedicated recovery folder name; no ad hoc retry namespaces")
    # Check only this small NEW recovery tree, never old campaign directories.
    # A symlink below its root could otherwise redirect a frozen writer to A/C.
    _safe_recovery_tree(roots["recovery"])
    return roots


def _safe_recovery_tree(root):
    root = _absolute(root)
    if not root.exists():
        return
    require(root.is_dir(), "Recovery root is not a directory")
    seen = 0
    for directory, names, files in os.walk(root, followlinks=False):
        for name in names + files:
            path = Path(directory) / name
            seen += 1
            require(seen <= 4096, "Recovery-only metadata walk exceeded its 4096-entry safety cap")
            require(not path.is_symlink() and (path.is_dir() or path.is_file()),
                    "Recovery contains a symlink or special file: " + str(path))


def classify_gpu(name, memory_bytes, capability):
    """Same full-device families/ranges as the reviewed C multi-GPU v2 helper."""
    require(isinstance(name, str) and isinstance(memory_bytes, int) and memory_bytes > 0,
            "GPU name and total memory must be reported by CUDA")
    cap = tuple(capability)
    gib = memory_bytes / (1024 ** 3)
    a100 = (re.fullmatch(r"(?:NVIDIA )?A100-(?:SXM4|PCIE)-(40|80)GB", name, re.IGNORECASE)
            or re.fullmatch(r"(?:NVIDIA )?A100 (40|80)GB PCIe", name, re.IGNORECASE))
    if a100:
        capacity = int(a100.group(1))
        family = "A100_" + str(capacity) + "GB"
        lower, upper = (37., 42.) if capacity == 40 else (74., 83.)
        expected = (8, 0)
    elif name in ("NVIDIA L4", "L4"):
        family, lower, upper, expected = "L4", 20., 25., (8, 9)
    elif name in ("Tesla T4", "NVIDIA T4", "T4"):
        family, lower, upper, expected = "T4", 14., 17., (7, 5)
    else:
        raise EvidenceError("Use a full A100 80GB, A100 40GB, L4 or T4; CPU/MIG/other GPUs are not enabled")
    require(lower <= gib <= upper and cap == expected, "Inconsistent GPU name, capacity or compute capability")
    return {"family": family, "name": name, "gpu_memory_bytes": memory_bytes, "capability": list(cap)}


def same_runtime_group(runtime):
    hardware = runtime["hardware"]
    return {"gpu_family": runtime["gpu"]["family"], "capability": runtime["gpu"]["capability"],
            "software": {k: hardware[k] for k in ("python", "packages", "cuda_version", "torch_threads")},
            "precision": runtime["precision"]}


def require_no_terminal(path):
    require(not Path(path).exists(),
            "A retained terminal error blocks this recovery. Do not delete it or retry under a renamed folder; share the report.")


def derive_spec(original_spec, policy_id, source_id):
    require(digest(original_spec) == KNOWN_FAILED_ID, "Not the exact failed MSU block10 request")
    spec = copy.deepcopy(original_spec)
    spec.update(learner_id=NEW_LEARNER_ID, source_id=source_id,
                numerical_training_policy_id=policy_id,
                recovery_lineage={"failed_training_instance_id": KNOWN_FAILED_ID,
                                  "original_core_source_id": CORE_SOURCE_ID,
                                  "mode": "new_same_seed_execution_no_old_prefix_import"})
    require(digest(spec) != KNOWN_FAILED_ID, "Recovery must have its own training identity")
    return spec


def _verify_code(manifest=None):
    require(hash_file(Path(__file__)) == _LOADED_SHA, "Recovery helper changed after import")
    require(hash_file(Path(p.__file__)) == PARALLEL_SHA, "Frozen parallel helper changed")
    p.verify_frozen_source(manifest)
    require(TrainingManager._train is _FROZEN_TRAIN and PETSSubject._evaluate is _FROZEN_EVALUATE
            and frozen_subject.planning_reward is _FROZEN_REWARD and frozen_task.rollout is _FROZEN_ROLLOUT,
            "Frozen learner or controller was monkey-patched; use a fresh stopped C runtime")
    require(_FROZEN_TRAIN.__globals__["PETSSubject"] is PETSSubject
            and _FROZEN_TRAIN.__globals__["rollout"] is _FROZEN_ROLLOUT
            and _FROZEN_EVALUATE.__globals__["planning_reward"] is _FROZEN_REWARD,
            "Frozen function-global bindings changed")


def _evidence(evidence_root):
    root = _absolute(evidence_root)
    for filename, sha in EVIDENCE_HASHES.items():
        require(hash_file(root / filename) == sha, "Pinned diagnostic evidence changed: " + filename)
    invocation, terminal = read_json(root / "invocation.json"), read_json(root / "terminal.json")
    spec = invocation["effective_request"]
    require(digest(spec) == KNOWN_FAILED_ID and terminal["training_instance_id"] == KNOWN_FAILED_ID,
            "Failure evidence names another training instance")
    require(terminal["native_asset_complete"] is False and terminal["automatic_retry_allowed"] is False,
            "Unexpected original failure status")
    require(spec["training_block"] == 10 and spec["training_seed"] == 34010
            and spec["operators"] == [{"operator": "MSU", "probability": 1.0, "site": "state_input"}]
            and spec["warmup_episodes"] == 5 and spec["episodes"] == 20
            and spec["episode_len"] == 200 and spec["train_batches_per_ep"] == 50
            and spec["batch_size"] == 256 and spec["origin"] == "reconstructed_from_start",
            "Target budget/operator differs")
    return {"root": root, "invocation": invocation, "terminal": terminal, "original_spec": spec}


def _runtime(context):
    require(torch.cuda.is_available() and torch.cuda.current_device() == 0,
            "Select a supported CUDA GPU; automatic CPU fallback is disabled")
    torch.set_num_threads(1)
    current = {"hardware": hardware(),
               "precision": p._precision_now(torch)}
    reference = context["evidence"]["invocation"]["runtime"]
    differences = p._runtime_differences(current["hardware"], reference["hardware"])
    unsupported = {k: v for k, v in differences["strict"].items() if k not in ("device", "gpu_memory_bytes")}
    require(not unsupported and current["precision"] == reference["precision"],
            "GPU allocation may change, not the pinned Python/packages/CUDA build/precision. "
            + json.dumps({"software_differences": unsupported,
                          "precision_equal": current["precision"] == reference["precision"]}, sort_keys=True))
    props = torch.cuda.get_device_properties(0)
    current["gpu"] = classify_gpu(props.name, int(props.total_memory), (props.major, props.minor))
    require(current["hardware"]["device"] == props.name
            and current["hardware"]["gpu_memory_bytes"] == int(props.total_memory), "GPU reporting changed")
    return current


def _config(manifest, root):
    values = copy.deepcopy(manifest["scientific_config"])
    values.update(project_root=str(root), original_agents_root=p._agents_root(manifest),
                  device="cuda", torch_threads=1, mode="continue_campaign", worker_count=1,
                  worker_id=0, training_worker_id=0, frameworks=("RLMutation",), conditions=("clean",),
                  stages=("preparation",), native_blocks=(10,), tester_repetitions=(),
                  learning_enabled=True, require_profile_for_learning=True)
    config = StudyConfig(**values).validate()
    require(config.scientific_id == manifest["scientific_config_id"], "Frozen scientific settings changed")
    return config


def _baseline(context):
    # A from-start learner only needs the fixed architecture/device here.  No
    # captured or historical learned weights are loaded for its initialization.
    original = context["evidence"]["original_spec"]
    cfg = PETSConfig(**original["planner_config"])
    require(asdict(cfg) == context["manifest"]["historical_subject"]["effective_planner"],
            "Frozen historical planner and failed learner disagree")
    return types.SimpleNamespace(cfg=cfg, device=torch.device("cuda:0"), backend="batched_semantic",
                                 normalization={"kind": "identity"}, checkpoint_hash=None)


def _setup(original_root, c_root, recovery_root, evidence_root, diagnostic_root):
    roots = validate_roots(original_root, c_root, recovery_root, diagnostic_root)
    manifest = p.load_frozen_manifest(roots["original"])
    _verify_code(manifest)
    evidence = _evidence(evidence_root)
    old_extension = roots["old_c"] / "rlmutation_guarded_v1"
    old_terminal = old_extension / "training_failures" / KNOWN_FAILED_ID / "terminal.json"
    old_invocation = old_extension / "training_invocations" / KNOWN_FAILED_ID / OLD_INVOCATION_ID / "invocation.json"
    require(hash_file(old_terminal) == EVIDENCE_HASHES["terminal.json"], "The retained Drive failure record differs")
    require(hash_file(old_invocation) == EVIDENCE_HASHES["invocation.json"], "The retained Drive invocation differs")
    # Only exact named files are inspected. No scan of old results or native assets.
    protected = {str(old_terminal): hash_file(old_terminal), str(old_invocation): hash_file(old_invocation),
                 str(roots["original"] / p._RESULT_REL / "manifest.json"):
                     hash_file(roots["original"] / p._RESULT_REL / "manifest.json")}
    for path in (old_extension / "manifest.json", old_extension / "progress.json",
                 roots["old_c"] / p._NATIVE_REL / "training_index.json"):
        if path.is_file():
            protected[str(path)] = hash_file(path)
    policy = {**POLICY, "helper_sha256": _LOADED_SHA, "core_source_id": CORE_SOURCE_ID,
              "parallel_helper_sha256": PARALLEL_SHA}
    source_id = digest({"core_source_id": CORE_SOURCE_ID, "guarded_training_implementation": policy})
    spec = derive_spec(evidence["original_spec"], digest(policy), source_id)
    context = {**roots, "manifest": manifest, "evidence": evidence, "policy": policy,
               "source_id": source_id, "spec": spec, "tid": digest(spec), "protected": protected}
    context["config"] = _config(manifest, roots["recovery"] / "production")
    original_canonical = canonical_request(evidence["invocation"]["requested"], context["config"],
                                          CORE_SOURCE_ID, _baseline(context))
    require(original_canonical == evidence["original_spec"], "Cannot reconstruct the exact original requested learner")
    context["runtime"] = _runtime(context)
    context["group"] = same_runtime_group(context["runtime"])
    context["identity"] = {"schema": SCHEMA, "policy": policy, "source_id": source_id,
                           "training_instance_id": context["tid"], "effective_request": spec,
                           "original_project": str(roots["original"]), "old_c_project": str(roots["old_c"]),
                           "recovery_root": str(roots["recovery"]), "source_scientific_config_id": context["config"].scientific_id,
                           "old_failure_sha256": EVIDENCE_HASHES["terminal.json"],
                           "checkpoint_imported": False, "old_block_results_modified": False}
    return context


def _unchanged(context):
    _verify_code(context["manifest"])
    for filename, sha in context["protected"].items():
        require(hash_file(filename) == sha, "A protected source file changed during recovery: " + filename)
    require(same_runtime_group(_runtime(context)) == context["group"], "Runtime changed during this invocation")


def _sealed(path, value):
    """Create-once receipt. An incomplete/different receipt is never repaired silently."""
    path = Path(path)
    marker = path.with_suffix(path.suffix + ".sha256.json")
    if path.exists() or marker.exists():
        require(path.is_file() and marker.is_file(), "Incomplete receipt retained: " + str(path))
        require(read_json(marker) == {"sha256": hash_file(path)} and read_json(path) == plain(value),
                "Receipt identity or bytes changed: " + str(path))
    else:
        atomic_json(path, value)
        atomic_json(marker, {"sha256": hash_file(path)})


def _read_sealed(path):
    path = Path(path)
    require(read_json(path.with_suffix(path.suffix + ".sha256.json")) == {"sha256": hash_file(path)},
            "Saved receipt does not verify: " + str(path))
    return read_json(path)


@contextmanager
def _owner(context, confirmed):
    require(confirmed is True, "Confirm old C and any previous recovery runtime are actually stopped before continuing")
    root = context["recovery"]
    _safe_recovery_tree(root)
    root.mkdir(parents=True, exist_ok=True)
    _sealed(root / "identity.json", context["identity"])
    _sealed(root / "runtime_binding.json", context["group"])
    lock_root = _absolute(Path(tempfile.gettempdir()) / "pets_c_msu_recovery_local_locks_v1")
    lock_root.mkdir(parents=True, exist_ok=True)
    lock = lock_root / (digest(str(root)) + ".lock")
    require(not lock.is_symlink(), "Unexpected writer lock symlink")
    with lock.open("a+b") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise EvidenceError("A recovery writer is active in this runtime") from exc
        # This is not a distributed Drive lock. The explicit stopped-runtime
        # confirmation remains necessary when taking over a prior cloud session.
        lease = root / "writer.json"
        predecessor = read_json(lease) if lease.exists() else None
        current = {"invocation_id": uuid.uuid4().hex, "host": socket.gethostname(), "pid": os.getpid(),
                   "started_at": now(), "status": "active", "previous_claim": predecessor,
                   "user_confirmed_previous_writer_stopped": True,
                   "distributed_exclusion_claim": False}
        atomic_json(lease, current)
        try:
            yield current["invocation_id"]
        finally:
            current.update(status="released", released_at=now())
            # Avoid nesting an unbounded predecessor history in the active file.
            atomic_json(root / "ownership" / (current["invocation_id"] + ".json"), current)
            atomic_json(lease, {k: v for k, v in current.items() if k != "previous_claim"})
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def guard_reward(states, actions, policy=None):
    """Only repair an overflowing FP32 reward, never a nonfinite source value."""
    require(policy is None, "This target has no alternative planning reward")
    require(states.dtype == actions.dtype == torch.float32 and states.ndim == actions.ndim == 2
            and states.shape[1] == 3 and actions.shape == (states.shape[0], 1), "Unexpected guard shape/dtype")
    require(bool(torch.isfinite(states).all()) and bool(torch.isfinite(actions).all()),
            "Nonfinite model state/action is not a reward-arithmetic overflow and cannot be repaired")
    original = _FROZEN_REWARD(states, actions, None)
    bad = ~torch.isfinite(original)
    count = int(bad.sum())
    if not count:
        return original, {"corrected_entries": 0}
    # Keep the original FP32 atan2; widen only square/weighted-sum intermediates.
    theta = torch.atan2(states[:, 1], states[:, 0])
    wide = -(theta[bad].double().square() + .1 * states[bad, 2].double().square()
             + .001 * actions[bad, 0].double().square())
    cast = wide.float()
    require(bool(torch.isfinite(wide).all()) and bool(torch.isfinite(cast).all()),
            "Reward remains unrepresentable in FP32; no clipping, discard or fallback")
    corrected = original.clone()
    corrected[bad] = cast
    return corrected, {"corrected_entries": count,
                       "maximum_absolute_predicted_velocity": float(states[:, 2].abs().max())}


def _parameter_digest(model):
    h = hashlib.sha256()
    for name, param in model.state_dict().items():
        h.update(name.encode())
        h.update(param.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def guarded_subject_class(policy_id):
    class TrainingGuardSubject(PETSSubject):
        def refresh_identity(self):
            PETSSubject.refresh_identity(self)
            self.controller_id = digest({"frozen_controller_id": self.controller_id,
                                         "training_guard_policy_id": policy_id})
            self.subject_id = digest({"model": self.model_id, "controller": self.controller_id})

        def _delta(self, x, idx, *, audit=False):
            result = PETSSubject._delta(self, x, idx, audit=audit)
            delta = result[0] if audit else result
            # Keep a GPU boolean until the population ends: no per-layer CPU
            # synchronization, no altered model value or random draw.  atan2
            # alone could hide an infinite x/y at the last imagined step.
            if hasattr(self, "_finite_intermediates"):
                self._finite_intermediates = (self._finite_intermediates
                    & torch.isfinite(x).all() & torch.isfinite(delta).all()
                    & torch.isfinite(x[:, :3] + delta).all())
            return result

        def reset_guard_episode(self):
            self.guard_stats = {"policy_id": policy_id, "physical_action_attempts": 0,
                                "cem_calls": 0, "nonfinite_batches": 0, "corrected_reward_entries": 0,
                                "finite_scores_verified": 0, "events": [], "events_truncated": False}
            self._iteration = 0

        def plan(self, *args, **kwargs):
            if not hasattr(self, "guard_stats"):
                self.reset_guard_episode()
            self.guard_stats["physical_action_attempts"] += 1
            self._iteration = 0
            return PETSSubject.plan(self, *args, **kwargs)

        def _evaluate(self, obs, actions, idx, *, reward_policy=None, reference=False, audit=False):
            require(not reference and reward_policy is None and self.condition == {"kind": "clean"}
                    and self.backend == "batched_semantic" and self.dtype == torch.float32,
                    "Recovery only supports the exact clean FP32 native MSU evaluator")
            if not hasattr(self, "guard_stats"):
                self.reset_guard_episode()
            iteration = self._iteration
            self._iteration += 1
            self.guard_stats["cem_calls"] += 1
            self._finite_intermediates = torch.tensor(True, device=self.device)
            result = _FROZEN_EVALUATE(self, obs, actions, idx, audit=audit)
            original, first_read = result
            require(bool(self._finite_intermediates), "Nonfinite neural input/delta/state is not repaired")
            if np.isfinite(original).all():
                return result
            self.guard_stats["nonfinite_batches"] += 1
            before = _parameter_digest(self.model)
            event = {"action_attempt": self.guard_stats["physical_action_attempts"], "cem_iteration": iteration,
                     "member": int(idx), "candidate_sha256": hashlib.sha256(np.ascontiguousarray(actions).tobytes()).hexdigest(),
                     "original_nonfinite_candidates": int((~np.isfinite(original)).sum()),
                     "corrected_reward_entries": 0, "imagined_steps": []}
            imagined_step = 0

            def reward_only(states, acts, policy=None):
                nonlocal imagined_step
                imagined_step += 1
                reward, stats = guard_reward(states, acts, policy)
                if stats["corrected_entries"]:
                    event["corrected_reward_entries"] += stats["corrected_entries"]
                    event["imagined_steps"].append({"step": imagined_step, **stats})
                return reward

            evaluate = clone_function(_FROZEN_EVALUATE, {"planning_reward": reward_only})
            try:
                corrected, corrected_first = evaluate(self, obs, actions, idx, audit=audit)
                finite = np.isfinite(original)
                require(original[finite].tobytes() == corrected[finite].tobytes(),
                        "Guard changed an originally finite candidate score")
                require(first_read == corrected_first, "Guard changed the first neural model read")
                require(_parameter_digest(self.model) == before, "Guard changed model parameters")
                require(np.isfinite(corrected).all(), "Nonfinite accumulated return remains; no silent action fallback")
                event.update(status="recovered", finite_candidate_scores_verified=int(finite.sum()))
                self.guard_stats["finite_scores_verified"] += int(finite.sum())
                return corrected, corrected_first
            except BaseException:
                event["status"] = "unresolved_error"
                raise
            finally:
                self.guard_stats["corrected_reward_entries"] += event["corrected_reward_entries"]
                if len(self.guard_stats["events"]) < 20:
                    self.guard_stats["events"].append(event)
                else:
                    self.guard_stats["events_truncated"] = True

    return TrainingGuardSubject


def _train_adapter(policy_id):
    guarded = guarded_subject_class(policy_id)

    def recording_rollout(subject, *args, **kwargs):
        require(isinstance(subject, guarded), "Frozen training instantiated an unexpected subject")
        subject.reset_guard_episode()
        result = _FROZEN_ROLLOUT(subject, *args, **kwargs)
        result["numerical_training_recovery"] = copy.deepcopy(subject.guard_stats)
        return result

    adapted = clone_function(_FROZEN_TRAIN, {"PETSSubject": guarded, "rollout": recording_rollout})
    require(adapted.__code__ is _FROZEN_TRAIN.__code__, "Frozen training code object changed")
    require(_FROZEN_TRAIN.__globals__["PETSSubject"] is PETSSubject
            and _FROZEN_TRAIN.__globals__["rollout"] is _FROZEN_ROLLOUT, "Global monkey patch detected")
    return adapted


def preflight(original_root, c_root, recovery_root, evidence_root, diagnostic_root):
    context = _setup(original_root, c_root, recovery_root, evidence_root, diagnostic_root)
    result = {"status": "preflight_complete", "read_only": True, "experiment_started": False,
              "target_training_id": context["tid"], "failed_id_retained": KNOWN_FAILED_ID,
              "gpu": context["runtime"]["gpu"], "recovery_root": str(context["recovery"]),
              "production": {"new_native_learners": 1, "warmup_episodes": 5, "learning_episodes": 20,
                             "total_episodes": 25, "steps_per_episode": 200, "member_optimizer_updates": 5000},
              "readiness": {"captured_model_validation_only": True, "disposable_learners": 2,
                            "total_disposable_episodes": 4, "total_disposable_member_updates": 500},
              "old_training_prefix_reused": False, "C_population_will_run": False,
              "old_A_B_C_results_will_be_modified": False}
    _unchanged(context)
    return result


def _captured_model(context):
    with isolated_torch_seed(103):
        model = EnsembleDynamics(4, 3, 5, 128, "relu").to("cuda")
    expected = model.state_dict()
    with np.load(context["evidence"]["root"] / "incomplete_model_parameters.npz", allow_pickle=False) as data:
        require(set(data.files) == set(expected) | {"__metadata__"}, "Captured parameter names differ")
        state = {}
        for name, tensor in expected.items():
            array = data[name]
            require(array.dtype == np.float32 and array.shape == tuple(tensor.shape) and np.isfinite(array).all(),
                    "Invalid captured diagnostic parameter")
            state[name] = torch.from_numpy(array.copy())
    model.load_state_dict(state)
    return model.eval()


def _numerical_gate(context):
    begin = time.perf_counter()
    states = torch.tensor([[1., 0., 2.16e19], [1., 0., 0.5], [0., 1., -2.16e19]], device="cuda", dtype=torch.float32)
    actions = torch.tensor([[2.], [0.], [-2.]], device="cuda", dtype=torch.float32)
    original = _FROZEN_REWARD(states, actions)
    corrected, statistics = guard_reward(states, actions)
    finite = torch.isfinite(original)
    require(statistics["corrected_entries"] == 2 and bool(torch.isfinite(corrected).all()), "Synthetic reward overflow was not repaired")
    require(original[finite].cpu().numpy().tobytes() == corrected[finite].cpu().numpy().tobytes(), "Finite rewards changed")
    rejected = 0
    for bad_state in ([1., 0., 8e19], [float("inf"), 0., .5], [1., 0., float("nan")]):
        try:
            guard_reward(torch.tensor([bad_state], device="cuda", dtype=torch.float32), actions[:1])
        except EvidenceError:
            rejected += 1
    require(rejected == 3, "Unrepresentable/nonfinite inputs were not rejected")
    # Accumulation remains FP32: even finite per-step guarded rewards may sum
    # outside FP32 and must stay errors in the unchanged planner.
    overflow_sum = torch.zeros(1, dtype=torch.float32, device="cuda")
    large_reward, _ = guard_reward(states[:1], actions[:1])
    for _ in range(20):
        overflow_sum += large_reward
    require(not bool(torch.isfinite(overflow_sum).all()), "Accumulation semantics changed")
    model = _captured_model(context)
    before = _parameter_digest(model)
    subject_cls = guarded_subject_class(digest(context["policy"]))
    subject = subject_cls(model, _baseline(context).cfg, checkpoint_hash=before, device="cuda",
                          backend="batched_semantic", origin="diagnostic_failed_training_snapshot")
    with np.load(context["evidence"]["root"] / "observed_trace.npz", allow_pickle=False) as data:
        observation = np.asarray(data["observations"][-1], np.float32)
    obs = torch.as_tensor(observation, device="cuda", dtype=torch.float32)
    rows, corrected_batches = [], 0
    with torch.no_grad():
        for member in range(5):
            for action in (-2., 0., 2.):
                candidates = np.full((400, 20, 1), action, dtype=np.float64)
                raw, raw_first = _FROZEN_EVALUATE(subject, obs, candidates, member, audit=True)
                subject.reset_guard_episode()
                guarded, guarded_first = subject._evaluate(obs, candidates, member, audit=True)
                keep = np.isfinite(raw)
                require(raw[keep].tobytes() == guarded[keep].tobytes() and raw_first == guarded_first,
                        "Captured-model finite path differs")
                require(np.isfinite(guarded).all(), "Captured-model return still nonfinite on this GPU")
                count = int((~keep).sum())
                corrected_batches += int(count > 0)
                rows.append({"member": member, "fixed_action": action, "nonfinite_original_candidates": count,
                             "minimum_guarded_return": float(guarded.min()), "maximum_guarded_return": float(guarded.max()),
                             "telemetry": copy.deepcopy(subject.guard_stats)})
    require(corrected_batches > 0, "Captured overflow did not exercise the repair on this runtime; review gate output")
    require(before == _parameter_digest(model), "Validation mutated diagnostic model weights")
    # A finite current-GPU CEM test also verifies RNG consumption and action.
    with isolated_torch_seed(34010):
        finite_model = EnsembleDynamics(4, 3, 5, 128, "relu").to("cuda")
        for parameter in finite_model.parameters():
            with torch.no_grad():
                parameter.zero_()
    raw_subject = PETSSubject(finite_model, _baseline(context).cfg, checkpoint_hash="disposable_zero_model", device="cuda")
    guarded_subject = subject_cls(finite_model, _baseline(context).cfg, checkpoint_hash="disposable_zero_model", device="cuda")
    rng1, rng2 = np.random.RandomState(34010), np.random.RandomState(34010)
    with torch.no_grad():
        a1 = raw_subject.plan(np.array([1., 0., .2], np.float32), rng1, diagnostics=True)
        a2 = guarded_subject.plan(np.array([1., 0., .2], np.float32), rng2, diagnostics=True)
    require(digest(plain(a1)) == digest(plain(a2)), "Finite CEM action or diagnostics differ")
    r1, r2 = rng1.get_state(), rng2.get_state()
    require(r1[0] == r2[0] and np.array_equal(r1[1], r2[1]) and r1[2:] == r2[2:], "Guard changed CEM RNG draws")
    synchronize("cuda")
    return {"status": "passed", "synthetic_corrected_entries": statistics["corrected_entries"],
            "invalid_source_cases_rejected": rejected, "unchanged_FP32_accumulation_overflow_verified": True,
            "captured_model_batches": rows, "finite_CEM_outputs_and_RNG_equal": True,
            "diagnostic_weights_used_for_production": False,
            "wall_seconds": time.perf_counter() - begin, "runtime": context["runtime"]}


def _native_dir(project, tid):
    return Path(project) / "agents/pets/pendulum/native_learning" / tid


def _verify_completion(manager, tid, spec):
    directory = _native_dir(manager.config.project_root, tid)
    index = read_json(manager.index_path)
    require(set(index["assets"]) == {tid}, "Unexpected extra learner in isolated recovery project")
    entry = index["assets"][tid]
    require(entry["status"] == "complete" and entry["training_instance_id"] == tid
            and entry["source_id"] == manager.source_id and entry["effective_request"] == spec
            and read_json(directory / "manifest.json") == entry, "Completed learner identity does not verify")
    total = spec["warmup_episodes"] + spec["episodes"]
    updates = spec["episodes"] * spec["train_batches_per_ep"] * spec["architecture"]["ensemble_size"]
    require(entry["total_updates"] == updates and entry["online_transition_count"] == total * spec["episode_len"],
            "Completed learner exposure/update count differs")
    store = CommitStore(directory / "evidence", {"kind": "native_training", "training_instance_id": tid,
                                                "source_id": manager.source_id}, read_only=True)
    rows = list(store.records())
    require(len(rows) == total and [r["episode_index"] for r in rows] == list(range(total)), "Training episode history is incomplete")
    require(len(entry["training_starts"]) == total, "Training starts incomplete")
    traces = []
    for row in rows:
        require(row["record_type"] == "training_episode" and row["training_instance_id"] == tid
                and row["training_seed"] == spec["training_seed"] and row["steps"] == spec["episode_len"]
                and not row.get("process_error"), "Training row is not a complete eligible execution")
        ep = int(row["episode_index"])
        expected_updates = max(0, ep + 1 - spec["warmup_episodes"]) * spec["train_batches_per_ep"] * spec["architecture"]["ensemble_size"]
        require(row["updates_total"] == expected_updates and row["start"] == entry["training_starts"][ep],
                "Episode update count or initial state differs from the completed asset")
        if "numerical_training_policy_id" in spec:
            telemetry = row.get("numerical_training_recovery", {})
            require(telemetry.get("policy_id") == spec["numerical_training_policy_id"]
                    and all(event.get("status") == "recovered" for event in telemetry.get("events", [])),
                    "A guarded training episode lacks matching numerical-policy evidence or has an unresolved event")
        arrays = store.read_trace(row)
        require(set(arrays) == set(TRACE_ARRAYS) and all(np.isfinite(x).all() for x in arrays.values()),
                "Nonfinite/incomplete training trace")
        n = int(spec["episode_len"])
        shapes = {"observations": (n + 1, 3), "observed_observations": (n, 3), "physical_states": (n + 1, 2),
                  "actions": (n, 1), "proposed_actions": (n, 1), "rewards": (n,), "base_rewards": (n,)}
        require(all(arrays[key].shape == shape for key, shape in shapes.items()), "Training trace dimensions differ")
        traces.append({k: hashlib.sha256(np.ascontiguousarray(arrays[k]).tobytes()).hexdigest() for k in TRACE_ARRAYS})
    checkpoint = entry["final_checkpoint"]
    require(checkpoint["completed_episodes"] == total and checkpoint["total_updates"] == updates
            and checkpoint["online_transition_count"] == total * spec["episode_len"], "Final checkpoint exposure disagrees")
    cp = manager._artifact_path(tid, entry, checkpoint)
    require(hash_file(cp) == checkpoint["sha256"], "Final native checkpoint hash mismatch")
    # _load verifies safe NPZ metadata, shapes/dtypes/finite values and checkpoint
    # binding. Its returned frozen-controller subject is NOT used for evaluation.
    asset = manager._load(tid, entry)
    weights = checkpoint["inference_weights"]
    safe = manager._artifact_path(tid, entry, weights)
    with np.load(safe, allow_pickle=False) as data:
        parameter_hashes = {key: hashlib.sha256(data[key].tobytes()).hexdigest() for key in data.files if key != "__metadata__"}
    return {"training_instance_id": tid, "entry_sha256": digest(entry), "manifest_sha256": hash_file(directory / "manifest.json"),
            "checkpoint_sha256": checkpoint["sha256"], "inference_weights": {"path": str(safe), "sha256": hash_file(safe)},
            "episodes": total, "steps": total * spec["episode_len"], "member_optimizer_updates": updates,
            "trace_array_sha256": traces, "parameter_sha256": parameter_hashes,
            "training_guard_corrected_entries": sum(r.get("numerical_training_recovery", {}).get("corrected_reward_entries", 0) for r in rows),
            "wall_seconds_completed_segments": entry["wall_seconds"], "timing_missing_tail": entry["timing_missing_tail"],
            "evidence_commit_sha256": hash_file(directory / "evidence/commit_manifest.json")}


def _smoke_pair(context, gate_dir):
    summaries = []
    for role in ("frozen", "guarded"):
        project = gate_dir / ("disposable_" + role)
        source = CORE_SOURCE_ID if role == "frozen" else context["source_id"]
        spec = copy.deepcopy(context["evidence"]["original_spec"] if role == "frozen" else context["spec"])
        spec.update(episodes=1, warmup_episodes=1, training_start_episode=1,
                    disposable_profile=True, profile_role=role)
        tid = digest(spec)
        cfg = replace(context["config"], project_root=str(project))
        requested = {**copy.deepcopy(context["evidence"]["invocation"]["requested"]),
                     "episodes": 1, "warmup_episodes": 1, "disposable_profile": True, "profile_role": role}
        with Heartbeat(project / "heartbeat.json", {"role": "readiness_" + role, "not_production": True}, interval=30) as heartbeat:
            manager = TrainingManager(cfg, _baseline(context), source, heartbeat, profile={"scope": "isolated_readiness"})
            train = _FROZEN_TRAIN if role == "frozen" else _train_adapter(digest(context["policy"]))
            train(manager, tid, requested, spec)
            summaries.append(_verify_completion(manager, tid, spec))
            heartbeat.update(phase="readiness_learner_complete")
    require(summaries[0]["trace_array_sha256"] == summaries[1]["trace_array_sha256"]
            and summaries[0]["parameter_sha256"] == summaries[1]["parameter_sha256"],
            "Frozen and guarded disposable training disagree on this GPU before the repair branch")
    require(summaries[1]["training_guard_corrected_entries"] == 0, "Disposable finite-path profile unexpectedly needed the guard")
    return {"status": "passed", "two_learners": summaries, "total_episodes": 4,
            "total_member_optimizer_updates": 500, "same_GPU_disposable_training_outputs_equal": True,
            "historical_training_equivalence_claim": False, "production_prefix_reused": False}


def validate_recovery(original_root, c_root, recovery_root, evidence_root, diagnostic_root, *, confirm_previous_c_stopped=False):
    context = _setup(original_root, c_root, recovery_root, evidence_root, diagnostic_root)
    directory = context["recovery"] / "validation" / digest(context["group"])
    receipt_path = directory / "ready.json"
    with _owner(context, confirm_previous_c_stopped):
        require_no_terminal(context["recovery"] / "terminal.json")
        if receipt_path.exists():
            result = _read_sealed(receipt_path)
            require(result["identity"] == context["identity"] and result["runtime_group"] == context["group"]
                    and result["status"] == "READY_FOR_ONE_TARGETED_MSU_RECOVERY", "Saved readiness belongs to another variant")
            _unchanged(context)
            return {**result, "reused": True}
        require_no_terminal(directory / "terminal.json")
        require(not (directory / "started.json").exists(),
                "An incomplete validation was retained. Share its status; no silent validation retry")
        directory.mkdir(parents=True, exist_ok=True)
        _sealed(directory / "started.json", {"identity": context["identity"], "runtime": context["runtime"], "started_at": now()})
        begin = time.perf_counter()
        try:
            gate = _numerical_gate(context)
            _sealed(directory / "numerical_gate.json", gate)
            smoke = _smoke_pair(context, directory)
            _sealed(directory / "smoke_pair.json", smoke)
            _unchanged(context)
            result = {"status": "READY_FOR_ONE_TARGETED_MSU_RECOVERY", "identity": context["identity"],
                      "runtime_group": context["group"], "runtime": context["runtime"],
                      "numerical_gate_sha256": hash_file(directory / "numerical_gate.json"),
                      "smoke_pair_sha256": hash_file(directory / "smoke_pair.json"), "wall_seconds": time.perf_counter() - begin,
                      "production_started": False, "production_observations": 0, "created_at": now()}
            _sealed(receipt_path, result)
            return result
        except BaseException as error:
            _sealed(directory / "terminal.json", {"status": "validation_blocked", "created_at": now(),
                    "error_type": type(error).__name__, "error": str(error), "automatic_retry_allowed": False,
                    "production_started": False, "runtime": context["runtime"]})
            raise


def _resume_check(manager, context):
    tid, spec = context["tid"], context["spec"]
    directory = _native_dir(manager.config.project_root, tid)
    # The frozen trainer may persist a process_error before the outer wrapper
    # has time to seal terminal.json.  Do not turn that crash window into a retry.
    for receipts in (directory / "sessions", context["recovery"] / "invocations"):
        count = 0
        if not receipts.exists():
            continue
        for path in receipts.glob("*.json"):
            count += 1
            require(count <= 128 and not path.is_symlink(), "Unexpected native invocation receipt collection")
            row = read_json(path)
            require(row.get("status") not in {"process_error", "terminal_error", "error", "blocked"},
                    "A retained native invocation error blocks retry even without a top-level terminal receipt: " + str(path))
    require(set(manager.index.get("assets", {})).issubset({tid}), "Recovery project contains another learner")
    entry = manager.index.get("assets", {}).get(tid)
    if entry:
        require(entry["source_id"] == context["source_id"] and entry["effective_request"] == spec,
                "Saved recovery learner is not this variant")
    pointer = directory / "latest_checkpoint.json"
    commit = directory / "evidence/commit_manifest.json"
    if not pointer.exists():
        if commit.exists():
            store = CommitStore(directory / "evidence", {"kind": "native_training", "training_instance_id": tid,
                                                        "source_id": context["source_id"]}, read_only=True)
            require(not store.records(), "Committed data without a full recovery checkpoint; review before resumption")
        return {"mode": "fresh_same_seed_execution", "completed_episodes": 0}
    value = read_json(pointer)
    require(value.get("storage_training_instance_id") == tid and 0 < value["completed_episodes"] <= 25,
            "Invalid recovery checkpoint owner/boundary")
    rel = Path(value["path"])
    require(not rel.is_absolute() and ".." not in rel.parts, "Checkpoint escapes new recovery directory")
    path = directory / rel
    require(path.is_file() and not path.is_symlink() and hash_file(path) == value["sha256"], "Recovery checkpoint hash mismatch")
    store = CommitStore(directory / "evidence", {"kind": "native_training", "training_instance_id": tid,
                                                "source_id": context["source_id"]}, read_only=True)
    rows = store.records()
    # The frozen trainer can replay one durable rollout after its checkpoint;
    # its numerical optimizer trajectory is reconstructed from that exact trace.
    completed = int(value["completed_episodes"])
    require([r.get("episode_index") for r in rows] in (list(range(completed)), list(range(completed + 1))),
            "Recovery prefix is discontinuous or has too many uncheckpointed episodes")
    for row in rows:
        arrays = store.read_trace(row)
        require(all(np.isfinite(x).all() for x in arrays.values()) and not row.get("process_error"), "Invalid recovery prefix trace")
    return {"mode": "resume_new_variant_same_GPU_family_only", "completed_episodes": completed,
            "checkpoint_sha256": value["sha256"], "old_failed_checkpoint_imported": False}


def _capture_error(error, directory, context):
    """Diagnostic arrays only; these are not exported as a successful asset."""
    captured = {"captured": False, "valid_inference_asset": False, "resume_checkpoint": False}
    frame = error.__traceback__
    while frame is not None:
        if frame.tb_frame.f_code is _FROZEN_TRAIN.__code__:
            local = frame.tb_frame.f_locals
            captured.update(captured=True, episode_index=local.get("ep"), updates=local.get("updates"),
                            training_instance_id=context["tid"], exact_frozen_code_object=True)
            model = local.get("model")
            if model is not None:
                parameters = {name: value.detach().cpu().numpy() for name, value in model.state_dict().items()}
                parameters["__metadata__"] = np.asarray(json.dumps({
                    "format": "recovery_failed_training_parameters_diagnostic_only_v1",
                    "training_instance_id": context["tid"], "source_id": context["source_id"],
                    "valid_inference_asset": False, "resume_checkpoint": False,
                    "stage": "at_exception_may_include_partial_optimizer_updates",
                }, sort_keys=True))
                stream = io.BytesIO()
                np.savez_compressed(stream, **parameters)
                atomic_bytes(directory / "failed_model_diagnostic_only.npz", stream.getvalue())
                captured["diagnostic_model_sha256"] = hash_file(directory / "failed_model_diagnostic_only.npz")
            result = local.get("result")
            if isinstance(result, dict):
                arrays = {k: np.asarray(result[k]) for k in TRACE_ARRAYS if k in result}
                stream = io.BytesIO()
                np.savez_compressed(stream, **arrays)
                atomic_bytes(directory / "failed_trace.npz", stream.getvalue())
                captured["failed_trace_sha256"] = hash_file(directory / "failed_trace.npz")
                public = {k: v for k, v in result.items() if k not in TRACE_ARRAYS}
                # Failed rollouts normally already contain null+reason, not NaN.
                try:
                    atomic_json(directory / "failed_result.json", public)
                    captured["failed_result_sha256"] = hash_file(directory / "failed_result.json")
                except EvidenceError:
                    captured["result_encoding_reason"] = "nonfinite public value; trace retained without inventing zeros"
            break
        frame = frame.tb_next
    return captured


def run_recovery(original_root, c_root, recovery_root, evidence_root, diagnostic_root, *,
                 confirm_previous_c_stopped=False, confirm_one_target_training=False):
    require(confirm_one_target_training is True, "Production not started: explicitly enable the one-target recovery cell")
    context = _setup(original_root, c_root, recovery_root, evidence_root, diagnostic_root)
    root = context["recovery"]
    with _owner(context, confirm_previous_c_stopped) as invocation_id:
        require_no_terminal(root / "terminal.json")
        gate_dir = root / "validation" / digest(context["group"])
        ready = _read_sealed(gate_dir / "ready.json")
        require(ready["identity"] == context["identity"] and ready["runtime_group"] == context["group"]
                and ready["status"] == "READY_FOR_ONE_TARGETED_MSU_RECOVERY", "Current-runtime validation is missing")
        require(hash_file(gate_dir / "numerical_gate.json") == ready["numerical_gate_sha256"]
                and hash_file(gate_dir / "smoke_pair.json") == ready["smoke_pair_sha256"], "Validation evidence changed")
        with Heartbeat(root / "heartbeat.json", {"role": "one_target_MSU_recovery", "training_block": 10,
                                               "training_instance_id": context["tid"]}, interval=30) as heartbeat:
            manager = TrainingManager(context["config"], _baseline(context), context["source_id"], heartbeat, profile=ready)
            if (root / "completion.json").exists():
                saved = _read_sealed(root / "completion.json")
                verified = _verify_completion(manager, context["tid"], context["spec"])
                require(saved["asset_verification"] == verified and saved["identity"] == context["identity"], "Saved completion changed")
                _unchanged(context)
                return {**saved, "reused": True, "new_training_started": False}
            resumed = _resume_check(manager, context)
            record = {"invocation_id": invocation_id, "started_at": now(), "status": "running",
                      "identity": context["identity"], "runtime_before": context["runtime"], "resume": resumed,
                      "automatic_retry_allowed": False, "C_population_started": False}
            path = root / "invocations" / (invocation_id + ".json")
            atomic_json(path, record)
            begin = time.perf_counter()
            try:
                entry = manager.index.get("assets", {}).get(context["tid"], {})
                if entry.get("status") != "complete":
                    adapted = _train_adapter(digest(context["policy"]))
                    requested = {**copy.deepcopy(context["evidence"]["invocation"]["requested"]),
                                 "learner_id": NEW_LEARNER_ID, "numerical_training_policy_id": digest(context["policy"]),
                                 "recovery_from_failed_id": KNOWN_FAILED_ID}
                    print("Starting ONLY MSU block10: seed34010; 5 warmup + 20 learning episodes; original budget unchanged.", flush=True)
                    adapted(manager, context["tid"], requested, context["spec"])
                verified = _verify_completion(manager, context["tid"], context["spec"])
                _unchanged(context)
                synchronize("cuda")
                record.update(status="complete", ended_at=now(), runtime_after=_runtime(context),
                              invocation_wall_seconds=time.perf_counter() - begin)
                atomic_json(path, record)
                result = {"status": "RECOVERED_ASSET_READY_FOR_EXPLICIT_C_HANDOFF", "identity": context["identity"],
                          "asset_verification": verified, "runtime_group": context["group"],
                          "last_invocation_receipt": str(path), "last_invocation_sha256": hash_file(path),
                          "completed_at": now(), "C_population_complete": False,
                          "old_failure_retained": True, "old_results_unchanged": True,
                          "original_prefix_imported": False, "analysis_executed": False,
                          "next_step": "review this asset then implement explicit new-population handoff; do NOT run old C"}
                _sealed(root / "completion.json", result)
                heartbeat.update(phase="recovered_asset_verified")
                return result
            except KeyboardInterrupt:
                record.update(status="interrupted", ended_at=now(), invocation_wall_seconds=time.perf_counter()-begin,
                              resume_policy="same new identity and GPU family after stopped-runtime confirmation")
                atomic_json(path, record)
                heartbeat.update(phase="interrupted_retained")
                raise
            except Exception as error:
                error_dir = root / "errors" / invocation_id
                try:
                    capture = _capture_error(error, error_dir, context)
                except Exception as capture_error:
                    capture = {"captured": False, "capture_error": str(capture_error)}
                record.update(status="terminal_error", ended_at=now(), error_type=type(error).__name__, error=str(error),
                              invocation_wall_seconds=time.perf_counter()-begin, error_capture=capture)
                atomic_json(path, record)
                _sealed(root / "terminal.json", {"status": "RECOVERY_BLOCKED_RETAINED_ERROR", "created_at": now(),
                        "training_instance_id": context["tid"], "error_type": type(error).__name__, "error": str(error),
                        "automatic_retry_allowed": False, "invocation_receipt": str(path),
                        "invocation_sha256": hash_file(path), "process_error_is_not_mutant_kill": True})
                heartbeat.update(phase="blocked_terminal_error")
                raise


def saved_status(recovery_root):
    root = _absolute(recovery_root)
    result = {"read_only": True, "experiment_started": False, "recovery_root": str(root)}
    for filename in ("identity.json", "runtime_binding.json", "completion.json", "terminal.json", "heartbeat.json"):
        path = root / filename
        result[filename] = read_json(path) if path.is_file() else None
    return result


def export_review(recovery_root):
    """Small bounded metadata export only, no optimizer pickle or old source scan."""
    root = _absolute(recovery_root)
    require(root.name == "mbrl-testing-revision-pets-msu-block10-recovery-v1", "Wrong recovery export root")
    exact = [root / name for name in ("identity.json", "runtime_binding.json", "completion.json", "terminal.json", "heartbeat.json")]
    if (root / "runtime_binding.json").exists():
        directory = root / "validation" / digest(read_json(root / "runtime_binding.json"))
        exact += [directory / name for name in ("ready.json", "numerical_gate.json", "smoke_pair.json", "terminal.json")]
    for filename in ("completion.json", "terminal.json"):
        if (root / filename).exists():
            row = read_json(root / filename)
            pointer = row.get("last_invocation_receipt", row.get("invocation_receipt"))
            if pointer:
                path = _absolute(pointer)
                require(path.is_relative_to(root / "invocations") and path.suffix == ".json", "Export pointer escapes invocation folder")
                exact.append(path)
    files = {}
    for path in dict.fromkeys(exact):
        if path.is_file():
            require(not path.is_symlink() and path.stat().st_size < 8 * 1024 * 1024, "Unexpected export file")
            files[path.relative_to(root).as_posix()] = path.read_bytes()
    require(sum(map(len, files.values())) < 25 * 1024 * 1024, "Review export budget exceeded")
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for filename, data in sorted(files.items()):
            archive.writestr(filename, data)
        archive.writestr("review_inventory.json", json.dumps({"schema": SCHEMA, "training_started_by_export": False,
            "contains_full_training_artifact": False, "files": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}}, indent=2))
    data = stream.getvalue()
    path = root / "exports" / ("PETS_C_MSU_Block10_Recovery_Review_" + hashlib.sha256(data).hexdigest()[:12] + ".zip")
    if path.exists():
        require(path.read_bytes() == data, "Export path collision")
    else:
        atomic_bytes(path, data)
    return path
