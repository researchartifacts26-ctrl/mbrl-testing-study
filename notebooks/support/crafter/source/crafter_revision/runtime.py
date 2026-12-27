"""Framework-facing execution context: real execution, charged budgets and recovery."""
from __future__ import annotations

from copy import deepcopy
import inspect
import json
import os
import shutil
import time
import uuid
from pathlib import Path

import numpy as np

from .config import paths, SEARCH_FRAMEWORKS
from .oracles import canonical_case, external_oracle, semantic_group
from .persistence import ArtifactStore, CostLedger, Journal
from .util import BudgetExhausted, EvidenceError, PrerequisiteMissing, digest, file_hash, now, plain, read_json, scientific_reference, stable_seed, write_json


NATIVE_EVALUATION_ROLES = {
    "native_score", "native_property_witness", "reward_variant_trained_policy_evaluation",
    "native_original_evaluation", "native_mutant_evaluation", "native_calibration", "native_filter",
    "adaptation_evaluation", "regression_evaluation", "weak_suite", "strong_suite",
    "boundary_calibration", "mutation_evaluation", "native_evaluation",
}


class RuntimeContext:
    def __init__(self, config, job, subject, heartbeat, *, stage="production", reference_provider=None,
                 episode_runner=None):
        self.config, self.job, self.subject = config, job, subject
        self.framework, self.condition, self.rep = job["framework"], job["condition"], job["tester_rep"]
        self.run_id, self.model_id = job["job_id"], job["identity"]["model_id"]
        self.stage = stage
        self.heartbeat = heartbeat
        self.reference_provider = reference_provider
        self.episode_runner = episode_runner
        pp = paths(config)
        self.artifacts = pp["artifacts"]
        self.workdir = pp["local"] / stage / self.run_id
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.directory = pp["task"] / ("runs" if stage == "production" else stage) / f"rep_{self.rep:02d}" / self.run_id
        self.journal = Journal(self.directory, job["identity"])
        self.cost = CostLedger()
        self.store = ArtifactStore(self.artifacts, cost=self.cost, heartbeat=self.heartbeat)
        self.rng = np.random.default_rng(stable_seed(config["master_seed"], "tester", self.run_id))
        if self.journal.rng_state:
            self.rng.bit_generator.state = self.journal.rng_state
        self.session_id = uuid.uuid4().hex
        self.started = time.monotonic()
        self.status = self.journal.status
        self.status_reason = next((r["data"].get("reason") for r in reversed(self.journal.records)
                                   if r["kind"] == "status"), None)
        self._last_session_commit = self.started
        self._last_step_commit = self.started
        self._current_subject_id = getattr(subject, "model_id", self.model_id)
        self._current_selector_key = self._current_subject_id
        self._native_jobs_created = 0
        self._decision_ids = {d.get("decision_id") for d in self.journal.decisions}
        self.latest_state = deepcopy(self.journal.state)
        self.session_budget = {"new_learning_jobs": 0}
        self._verified_traces = {}
        self._last_snapshot_episode_count = len(self.journal.requests)
        self._recover_attempts()
        self._session(closed=False)

    def _recover_attempts(self):
        active = self.directory / "active_attempt.json"
        progress = read_json(active) if active.exists() else {}
        for attempt in list(self.journal.attempts.values()):
            if not attempt.get("completed") and not attempt.get("interrupted"):
                matching = progress if progress.get("attempt_id") == attempt["attempt_id"] else {}
                self.journal.append("interruption", {
                    "attempt_id": attempt["attempt_id"], "request_key": attempt["request_key"],
                    "observed_steps_lower_bound": matching.get("completed_steps", 0),
                    "observed_elapsed_seconds_lower_bound": matching.get("elapsed_seconds", 0.0),
                    "unobserved_tail_missing": True, "agent_failure": False,
                    "recovery": "restart_from_verified_episode_boundary; prior committed requests reused",
                    "recovered_at": now()})

    @property
    def evaluation_cap(self):
        if self.stage == "profile":
            return int(self.config["budgets"]["profile_episodes"])
        if self.stage == "validation":
            return int(self.config["budgets"]["independent_validation_episodes"])
        if self.stage == "reference":
            return int(self.config["reference"]["calibration_episodes"])
        native = self.config["frameworks"].get(self.framework, {}).get("native_evaluation_cap")
        if self.condition in ("native", "native_stationarity") and native is not None:
            return int(native)
        return int(self.config["budgets"]["physical_evaluations"])

    @property
    def remaining(self):
        return max(0, self.evaluation_cap - len(self.journal.attempts))

    @property
    def exhausted(self):
        return self.remaining <= 0

    def _session(self, *, closed):
        self.journal.append("session", {"session_id": self.session_id, "closed": bool(closed),
                                        "cost": self.cost.snapshot(), "updated_at": now(),
                                        "timing_complete": bool(closed),
                                        "timing_note": None if closed else "observed_lower_bound_until_next_commit",
                                        "worker": deepcopy(self.config["execution"]),
                                        "hardware_id": self.config.get("runtime_hardware", {}).get("hardware_id")})
        self._last_session_commit = time.monotonic()

    def checkpoint(self, state, *, decisions=None):
        with self.cost.scope("persistence"):
            for decision in decisions or []:
                self.emit_decision(decision)
            self.journal.checkpoint(plain(state), plain(self.rng.bit_generator.state), status=self.status)
            self.latest_state = deepcopy(state)
        if time.monotonic() - self._last_session_commit >= self.config["execution"]["durable_commit_seconds"]:
            self._session(closed=False)
        if len(self.journal.requests) - self._last_snapshot_episode_count >= self.config["execution"].get("journal_snapshot_every_episodes", 25):
            with self.cost.scope("persistence"):
                self.journal.publish_snapshot()
            self._last_snapshot_episode_count = len(self.journal.requests)
        self.heartbeat(last_durable_commit=self.journal.head_hash, completed_episodes=len(self.journal.requests),
                       charged_physical_executions=len(self.journal.attempts))
        self._online_report()

    def _online_report(self, *, force=False):
        if not self.config.get("execution", {}).get("online_analysis", False):
            return
        try:
            from .online_analysis_v2 import update_context
            with self.cost.scope("online_analysis"):
                update_context(self, force=force)
        except Exception as exc:
            write_json(self.directory / "online_analysis_error.json",
                       {"error_type": type(exc).__name__, "error": str(exc),
                        "updated_at": now(), "rerun_environment_required": False})
            print(f"Online report pending for {self.framework}: {type(exc).__name__}: {exc}", flush=True)

    def emit_decision(self, decision):
        record = {"framework": self.framework, "condition": self.condition, "tester_rep": self.rep,
                  "run_id": self.run_id, "subject_id": self.config["subject_id"], **plain(decision)}
        record.setdefault("decision_id", digest(record))
        if record["decision_id"] in self._decision_ids:
            old = next(d for d in self.journal.decisions if d.get("decision_id") == record["decision_id"])
            if old != record:
                raise EvidenceError("Conflicting native decision for the same declared unit")
            return record
        self.journal.append("decision", record)
        self._decision_ids.add(record["decision_id"])
        return record

    def set_status(self, status, reason=None):
        allowed = {"completed", "budget_exhausted", "inconclusive", "pending_prerequisite", "resource_limited",
                   "scientifically_inapplicable", "error", "running", "pending", "unsupported", "not_applicable"}
        if status not in allowed:
            raise EvidenceError(f"Unknown execution status {status!r}")
        self.status, self.status_reason = status, reason
        self.journal.append("status", {"status": status, "reason": reason})

    def prepare(self, kind, identity, builder):
        with self.cost.scope("tester_fitting_and_preparation"):
            return self.store.prepare(kind, identity, builder)

    def reference_dataset(self, split, condition_specific=True):
        if not self.reference_provider:
            raise PrerequisiteMissing(f"Reference provider unavailable for {split}")
        with self.cost.scope("shared_preparation_wait"):
            return self.reference_provider(self, split, condition_specific=condition_specific)

    def load_trace(self, row, keys=None):
        path = Path(row["trace_path"])
        if not path.is_absolute():
            path = paths(self.config)["task"] / path
        if not path.exists():
            raise EvidenceError(f"Committed trace is missing: {path}")
        stat = path.stat()
        signature = (str(path), stat.st_size, stat.st_mtime_ns, row.get("trace_sha256"))
        local = self._verified_traces.get(signature)
        if local is None:
            local = self.workdir / "trace_read_cache" / (digest(str(path)) + ".npz")
            local.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, local)
            if row.get("trace_sha256") and file_hash(local) != row["trace_sha256"]:
                raise EvidenceError("Committed trace checksum mismatch")
            self._verified_traces[signature] = local
        with np.load(local, allow_pickle=False) as raw:
            wanted = raw.files if keys is None else [k for k in keys if k in raw.files]
            return {k: raw[k] for k in wanted}

    def _subject_for(self, requested):
        # A nested prerequisite may switch the single resident model.
        if self.subject.model_id != self._current_subject_id:
            self._current_subject_id = self.subject.model_id
            self._current_selector_key = self._current_subject_id
        condition = self.condition
        if requested is None or requested == "clean":
            target = getattr(self.subject, "base_staged_manifest", None)
            wanted_id = self.model_id
            if requested == "clean" or condition not in self.config["faults"]:
                condition = "clean"
        elif isinstance(requested, dict):
            target = requested.get("staged_manifest", requested)
            wanted_id = requested.get("model_id", requested.get("training_instance_id", target.get("artifact_id")))
            condition = "clean"  # Native program mutants are their own subjects, not component overlays.
        else:
            raise EvidenceError("A native subject must be a verified checkpoint receipt or 'clean'")
        if wanted_id != self._current_selector_key:
            if not target or not hasattr(self.subject, "switch_checkpoint"):
                raise PrerequisiteMissing("Backend cannot restore/switch this verified native checkpoint")
            with self.cost.scope("checkpoint_switch"):
                if getattr(self.subject, "staged_manifest", None) != target:
                    self.subject.switch_checkpoint(target)
                self.subject.synchronize()
            self._current_selector_key = wanted_id
            self._current_subject_id = self.subject.model_id
        return condition

    def evaluate(self, case, *, key, role="search", parent_id=None, metadata=None, subject=None):
        if not isinstance(key, str) or not key:
            raise EvidenceError("Each physical execution requires a stable nonempty request key")
        case = plain(case)
        # Enforce a common horizon; source-required special profiles must be explicit.
        case.setdefault("max_steps", self.config["episode"]["max_steps"])
        case.setdefault("agent_seed", stable_seed(self.config["master_seed"], self.run_id, key, "agent"))
        case.setdefault("action_prefix", [])
        subject_identity = None if subject is None else "clean" if subject == "clean" else subject.get("training_instance_id", subject.get("model_id", subject.get("artifact_id")))
        request_identity = digest({"case": case, "role": role, "subject": subject_identity,
                                   "parent_id": parent_id, "metadata": scientific_reference(metadata)})
        if key in self.journal.requests:
            old = self.journal.requests[key]
            if old["request_identity"] != request_identity:
                raise EvidenceError("Recovery generated a different case for a committed request; reject nondeterministic resume")
            self.heartbeat(reused=True, new_work=False, last_durable_commit=self.journal.head_hash)
            return deepcopy(old["result"])
        if self.remaining <= 0:
            raise BudgetExhausted(f"{self.framework} reached its declared {self.evaluation_cap} execution cap")
        invocation_start = self.session_budget.get("session_started", self.started)
        if time.monotonic() - invocation_start > self.config["execution"]["session_stop_seconds"] - self.config["execution"]["reserve_seconds"]:
            raise BudgetExhausted("Planned session boundary reached; continue_campaign will resume")
        if not isinstance(case.get("world_seed"), int) or not 0 <= case["world_seed"] < 2**31:
            raise EvidenceError("World seed is outside the declared input domain")
        if any(not isinstance(a, int) or not 0 <= a < self.config["episode"]["action_count"] for a in case["action_prefix"]):
            raise EvidenceError("Action prefix contains an invalid native action")
        prefix_limit = self.config["episode"].get("native_setup_max_steps", 540) if case.get("native_candidate_type") else self.config["episode"]["prefix_max_steps"]
        if len(case["action_prefix"]) > prefix_limit:
            raise EvidenceError("Action prefix exceeds its predeclared domain")
        if case["max_steps"] != self.config["episode"]["max_steps"]:
            raise EvidenceError("An individual framework cannot silently shorten the common horizon")
        condition_name = self._subject_for(subject)
        condition = {"id": condition_name, **self.config["faults"][condition_name]}
        attempt_index = len(self.journal.attempts)
        attempt_id = digest([self.run_id, key, attempt_index])
        self.journal.append("execution_started", {"attempt_id": attempt_id, "request_key": key,
                            "request_identity": request_identity, "case": case, "role": role,
                            "scope": self.stage, "started_at": now(), "physical_index": attempt_index + 1})
        started, last_write = time.monotonic(), time.monotonic()
        local_trace = self.workdir / "traces" / f"{attempt_id}.npz"
        local_trace.parent.mkdir(parents=True, exist_ok=True)
        def on_step(value):
            nonlocal last_write
            step = int(value.get("step", value.get("completed_steps", 0)))
            self.heartbeat(task=self.config["subject_id"], phase=role, framework=self.framework,
                           condition=condition_name, tester_rep=self.rep, completed_steps=step,
                           completed_episodes=len(self.journal.requests), reused=False, new_work=True)
            if time.monotonic() - last_write >= self.config["execution"]["heartbeat_seconds"]:
                write_json(self.directory / "active_attempt.json", {"attempt_id": attempt_id,
                           "request_key": key, "completed_steps": step,
                           "elapsed_seconds": time.monotonic() - started, "updated_at": now()})
                last_write = time.monotonic()
        with self.cost.scope("physical_agent_execution"):
            if self.episode_runner:
                result = self.episode_runner(self.subject, case, self.config, condition, local_trace, on_step)
            else:
                from .environment import CrafterEpisode
                result = CrafterEpisode(self.config, heartbeat=self.heartbeat).run(
                    self.subject, case, condition=condition, trace_path=local_trace, on_step=on_step)
            self.subject.synchronize()
        if not isinstance(result, dict):
            raise EvidenceError("Environment runner did not produce structured evidence")
        result = plain(result)
        result.setdefault("case", case)
        result.setdefault("valid", not bool(result.get("process_error")))
        result.setdefault("length", result.get("steps", 0))
        result.setdefault("activation", {})
        result["physical_execution_index"] = attempt_index + 1
        result["episode_id"] = digest([self.run_id, key, request_identity])
        env_id = result.get("environment_id", getattr(self.subject, "identity", {}).get("environment_id", self.config["environment"]))
        result["case_id"] = digest(canonical_case(case, environment_id=env_id, horizon=case["max_steps"]))
        result["stochastic_trial_id"] = digest([result["case_id"], case["agent_seed"], self._current_subject_id])
        result["model_id"] = self._current_subject_id
        result["baseline_model_id"] = self.model_id
        result["condition"] = condition_name
        result["experiment_condition"] = self.condition
        result["fault_instance_id"] = digest([self.model_id, condition]) if condition_name not in ("clean", "sham") else None
        result["framework"] = self.framework
        result["tester_rep"] = self.rep
        result["role"] = role
        result["parent_id"] = parent_id
        result["metadata"] = metadata
        result["output_role"] = "comparison_control" if subject == "clean" else "native_variant" if isinstance(subject, dict) else "tested_subject"
        result["common_endpoint_eligible"] = bool(self.stage == "production" and result["output_role"] == "tested_subject"
                                                   and self.framework in SEARCH_FRAMEWORKS)
        result["stage"] = self.stage
        result["execution_seconds"] = time.monotonic() - started
        result["session_id"] = self.session_id
        previous_sessions = [s for k, s in self.journal.sessions.items() if k != self.session_id]
        previous_elapsed = sum(s["cost"]["inclusive_elapsed_seconds"] for s in previous_sessions)
        result["inclusive_elapsed_to_completion_seconds"] = previous_elapsed + self.cost.snapshot()["inclusive_elapsed_seconds"]
        result["inclusive_elapsed_to_completion_observed"] = all(s.get("closed", False) for s in previous_sessions)
        result["inclusive_elapsed_scope"] = "framework_invocations_including_triggered_preparation; cold campaign restore separate"
        if isinstance(subject, dict):
            for field in ("training_instance_id", "training_seed", "original_mutant_pair_id", "population_verdict_id"):
                result[field] = subject.get(field, subject.get("scientific_identity", {}).get(field))
        result["development_fixture"] = bool(self.config.get("development_fixture", False))
        if "raw_oracle_evidence" in result:
            result.update(external_oracle(result["raw_oracle_evidence"], self.config["oracle"]))
        result["semantic_group"] = semantic_group(result)
        if not local_trace.exists():
            # A process error may precede any observation; record an empty numeric trace explicitly.
            if not result.get("process_error"):
                raise EvidenceError("A purported completed real episode has no trace")
            np.savez_compressed(local_trace, actions=np.empty(0, dtype=np.int32), rewards=np.empty(0))
        with np.load(local_trace, allow_pickle=False) as raw:
            if "semantic_state_features" in raw:
                features = np.asarray(raw["semantic_state_features"], float)
                if features.ndim == 2 and features.shape[1] >= 7 and np.isfinite(features).all():
                    cov = self.config["coverage"]
                    columns = [np.digitize(features[:, i], cov["resource_edges"]) for i in range(4)]
                    columns += [np.digitize(features[:, i], cov["position_edges"]) for i in (4, 5)]
                    columns += [np.digitize(np.rint(features[:, 6] * 22), cov["achievement_count_edges"])]
                    result["semantic_coverage_cells"] = sorted({"/".join(map(str, r)) for r in np.stack(columns, axis=1)})
                    result["semantic_coverage_definition"] = cov["version"]
        result["behavioural_failure_labels"] = list(result.get("failure_types", []))
        result["behavioural_failure_labels_note"] = (
            "Primary task outcomes only; observed precursor symptoms and execution "
            "issues are separate in failure_evidence. Death cause remains unresolved.")
        with self.cost.scope("persistence"):
            target = self.directory / "traces" / attempt_id[:2] / local_trace.name
            target.parent.mkdir(parents=True, exist_ok=True)
            expected_hash = file_hash(local_trace)
            temporary = target.with_suffix(".npz.partial")
            shutil.copy2(local_trace, temporary)
            if file_hash(temporary) != expected_hash:
                raise EvidenceError("Trace publication hash mismatch")
            os.replace(temporary, target)
            result["trace_path"] = str(target.relative_to(paths(self.config)["task"]))
            result["trace_sha256"] = expected_hash
            result["trace_bytes"] = target.stat().st_size
            target_stat = target.stat()
            self._verified_traces[(str(target), target_stat.st_size, target_stat.st_mtime_ns, expected_hash)] = local_trace
            local_meta = local_trace.with_suffix(".json")
            if local_meta.exists():
                shutil.copy2(local_meta, target.with_suffix(".json"))
            self.journal.append("episode", {"request_key": key, "request_identity": request_identity,
                                "attempt_id": attempt_id, "result": result})
        # Only compact elapsed/status metadata on Drive, not a rescan of all episodes.
        self.heartbeat(last_durable_commit=self.journal.head_hash, completed_episodes=len(self.journal.requests),
                       charged_physical_executions=len(self.journal.attempts))
        return deepcopy(result)

    def close(self, *, error=None):
        if error is not None and self.status in ("new", "running"):
            self.set_status("error", str(error))
        # A caught error still has an observed end time. Only a process/runtime
        # disappearance without this call leaves a missing elapsed tail.
        with self.cost.scope("persistence"):
            self.journal.publish_snapshot()
        self._session(closed=True)
        self._online_report(force=True)
        if self.config.get("execution", {}).get("online_analysis", False):
            self._session(closed=True)
        return {"run_id": self.run_id, "framework": self.framework, "condition": self.condition,
                "tester_rep": self.rep, "status": self.status, "reason": self.status_reason,
                "physical_executions": len(self.journal.attempts), "committed_episodes": len(self.journal.requests),
                "native_decisions": len(self.journal.decisions), "head_hash": self.journal.head_hash,
                "directory": str(self.directory)}
