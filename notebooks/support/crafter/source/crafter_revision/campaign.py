"""Colab orchestration without repeated preparation or hidden native retraining."""
from __future__ import annotations

from copy import deepcopy
import json
import time
from pathlib import Path

from .config import FRAMEWORKS, MODES, SEARCH_FRAMEWORKS, paths, scientific_config, settings
from .oracles import matched_fault_truth
from .persistence import Heartbeat, ownership
from .planning import jobs, workload_plan
from .runtime import RuntimeContext
from .staging import inventory, stage_inference, publish_inference_cache
from .util import BudgetExhausted, EvidenceError, PrerequisiteMissing, digest, file_hash, freeze, hardware, now, read_json, stable_seed, write_json


def package_source_id():
    root = Path(__file__).parent
    return digest({p.name: file_hash(p) for p in sorted(root.glob("*.py"))})


def inspect_sources(config):
    """Small read-only source inventory/load preparation, usable without a GPU."""
    pp = paths(config)
    pp["metadata"].mkdir(parents=True, exist_ok=True)
    with Heartbeat(pp["metadata"] / "progress.json", interval=config["execution"]["heartbeat_seconds"],
                   initial={"task": config["subject_id"], "phase": "source_inventory"}) as hb:
        inv = inventory(config, pp["metadata"], hb)
        staged = stage_inference(inv, config, pp["local"], hb)
        write_json(pp["metadata"] / "staged_manifest.json", staged)
    print(f"Staged only {staged['selection']['selected_bytes']:,} selected bytes; "
          f"excluded {staged['selection']['excluded_files']} unrelated source files.", flush=True)
    return staged


def _subject_identity(subject):
    value = deepcopy(getattr(subject, "identity", {}))
    value.pop("acting_cache", None)
    if isinstance(value.get("source"), dict):
        value["source"].pop("source_root", None)
    value["model_id"] = subject.model_id
    return value


def _special_job(config, subject, framework, condition, rep, role, key):
    identity = {"study_id": config["study_id"], "subject_id": config["subject_id"],
                "model_id": subject.model_id, "framework": framework, "condition": condition,
                "tester_rep": rep, "role": role, "scientific_config_id": digest(scientific_config(config)),
                "key": key}
    return {"identity": identity, "job_id": digest(identity), "framework": framework,
            "condition": condition, "tester_rep": rep}


class Campaign:
    def __init__(self, config, *, subject=None, heartbeat=None):
        self.config = deepcopy(config)
        self.pp = paths(config)
        self.subject = subject
        self.heartbeat = heartbeat
        self.started = time.monotonic()
        self.session_budget = {"new_learning_jobs": 0, "session_started": self.started}
        self._datasets = {}
        self.staged_manifest = None
        self._verification = None
        self.baseline_subject_identity = None
        self._last_online_rollup = 0.0

    def restore(self):
        if self.subject is not None:
            return self.subject
        from .cost_analysis import CostInvocationRecorder
        with CostInvocationRecorder(self.pp["metadata"], "setup_restore", latest_name="restore_receipt.json") as timing:
            with timing.stage("inventory_and_staging"):
                inv = inventory(self.config, self.pp["metadata"], self.heartbeat)
                staged = stage_inference(inv, self.config, self.pp["local"], self.heartbeat)
                self.staged_manifest = staged
                write_json(self.pp["metadata"] / "staged_manifest.json", staged)
            with timing.stage("checkpoint_load_and_sync") as load_stage:
                from .dreamer import DreamerSubject
                self.subject = DreamerSubject.load(staged, self.config, heartbeat=self.heartbeat)
                self.subject.synchronize()
            with timing.stage("inference_cache_publication"):
                publish_inference_cache(inv, staged, self.config, self.heartbeat)
            self.baseline_subject_identity = _subject_identity(self.subject)
            timing.details.update(model_id=self.subject.model_id, identity=_subject_identity(self.subject),
                load_seconds=load_stage["duration_seconds"], load_seconds_scope="checkpoint_load_and_sync_only",
                session_hardware=hardware(), observed_at=now(),
                source_import_manifest=str(self.pp["metadata"] / "staged_manifest.json"))
        return self.subject

    def preflight(self):
        subject = self.restore()
        if subject.staged_manifest != subject.base_staged_manifest:
            subject.switch_checkpoint(subject.base_staged_manifest)
        if self.config.get("development_fixture"):
            verification = {"real_checkpoint": False, "development_fixture": True,
                            "production_gate": False, "reason": "development_fixture"}
        else:
            if not hasattr(subject, "verify_restore"):
                raise EvidenceError("Backend has no executable checkpoint/controller verification gate")
            from .environment import validate_environment_replay
            from .cost_analysis import CostInvocationRecorder
            reused = bool(self._verification)
            with CostInvocationRecorder(self.pp["metadata"], "preflight_verification",
                    legacy_latest_names=("restore_verification.json",)) as timing:
                t0 = time.monotonic()
                with timing.stage("controller_verification"):
                    verification = deepcopy(self._verification) if reused else subject.verify_restore(self.config)
                replay_reused = bool(verification.get("environment_replay"))
                with timing.stage("environment_replay_verification"):
                    replay = verification.get("environment_replay") or validate_environment_replay(self.config)
                verification["environment_replay"] = replay
                call_seconds = time.monotonic() - t0
                # Keep the original verification duration when the in-memory
                # gate is reused; measure this invocation separately.
                initial_seconds = verification.get("verification_initial_seconds", verification.get("verification_seconds")) if reused else None
                verification["verification_initial_seconds"] = call_seconds if initial_seconds is None else initial_seconds
                verification["verification_seconds"] = verification["verification_initial_seconds"]
                verification["verification_call_seconds"] = call_seconds
                verification["verification_reused"] = reused and replay_reused
                verification["cost_invocation_id"] = timing.invocation_id
                actual_probe_steps = (0 if reused else verification.get("physical_probe_steps", 0))
                actual_probe_steps += 0 if replay_reused else replay.get("physical_probe_steps", 0)
                timing.details.update(model_id=subject.model_id, verification_reused=reused and replay_reused,
                                      physical_probe_steps=actual_probe_steps)
            required = ("real_checkpoint", "restored_tensors_verified", "instrumented_policy_equivalence",
                        "observation_dependence", "carry_reset")
            failed = [key for key in required if verification.get(key) is not True]
            if isinstance(replay, dict) and not replay.get("verified", replay.get("identical", replay.get("passed", False))):
                failed.append("environment_replay")
            verification["production_gate"] = not failed
            write_json(self.pp["metadata"] / "restore_verification.json", verification)
            if failed:
                raise EvidenceError(f"Real-subject verification failed: {failed}. No production result was generated.")
            self._verification = deepcopy(verification)
        description = subject.describe() if hasattr(subject, "describe") else {}
        description.update(identity=_subject_identity(subject), model_id=subject.model_id,
                           capabilities=getattr(subject, "capabilities", {}), verification=verification)
        self.config["runtime_hardware"] = hardware()
        definition = {"scientific_configuration": scientific_config(self.config),
                      "subject": _subject_identity(subject), "source_id": package_source_id(),
                      "development_fixture": bool(self.config.get("development_fixture"))}
        frozen = freeze(self.pp["metadata"] / "study_manifest.json", definition)
        self.config["study_manifest_id"] = frozen["identity"]
        profile_path = self.pp["metadata"] / "profile.json"
        profile = read_json(profile_path) if profile_path.exists() else None
        plan = workload_plan(self.config, description, profile=profile)
        write_json(self.pp["metadata"] / "workload_plan.json", plan)
        write_json(self.pp["metadata"] / "effective_config.json", self.config)
        write_json(self.pp["metadata"] / "subject_description.json", description)
        print(f"Preflight: checkpoint={subject.model_id[:16]}, production_gate={verification['production_gate']}", flush=True)
        print(f"Plan: {plan['all_tester_job_count']} tester jobs; native prerequisites have separate IDs.", flush=True)
        print(f"Maximum common physical executions: {plan['maximum_common_physical_executions']:,}. "
              "This is a cap, not a runtime estimate.", flush=True)
        return {"verification": verification, "workload_plan": plan, "description": description}

    def _ctx(self, job, stage="production"):
        ctx = RuntimeContext(self.config, job, self.subject, self.heartbeat, stage=stage,
                             reference_provider=self.reference_dataset)
        ctx.session_budget = self.session_budget
        ctx.baseline_subject_identity = deepcopy(self.baseline_subject_identity or _subject_identity(self.subject))
        return ctx

    def _manifest_dataset(self, path, *, training=False, chronological=False):
        if not path:
            raise PrerequisiteMissing("Missing genuine learning history" if training else "Missing chronological trajectory dataset")
        manifest = read_json(path)
        if not manifest.get("rows") or not manifest.get("dataset_split_id"):
            raise EvidenceError("Dataset manifest must identify rows and a split")
        if training and not manifest.get("training_identity"):
            raise EvidenceError("Frozen evaluation data cannot be relabelled as genuine learning history")
        if chronological and not manifest.get("chronology_verified"):
            raise EvidenceError("Stationarity data require verified chronological order and support provenance")
        if manifest.get("role") in ("production", "validation", "held_out"):
            raise EvidenceError("Tester fit cannot use held-out outcomes")
        if manifest.get("model_id") not in (None, self.subject.model_id) and not training:
            raise EvidenceError("Reference data model identity mismatch")
        return manifest

    def reference_dataset(self, requesting_ctx, split, condition_specific=True):
        if self.subject.staged_manifest != self.subject.base_staged_manifest:
            self.subject.switch_checkpoint(self.subject.base_staged_manifest)
        split_lower = split.lower()
        if any(word in split_lower for word in ("indago", "training_history", "learning_history")):
            return self._manifest_dataset(self.config["reference"].get("training_history_manifest"), training=True)
        if split_lower in ("cusum_stationarity", "chronological", "stationarity"):
            return self._manifest_dataset(self.config["reference"].get("chronological_dataset_manifest"), chronological=True)
        condition = requesting_ctx.condition if condition_specific and requesting_ctx.condition in self.config["faults"] else "clean"
        # A single declared calibration set is valid across consumers. Consumer
        # names never force a duplicate compatible data collection.
        identity = {"model_id": self.subject.model_id, "condition": condition,
                    "episode": self.config["episode"], "environment": self.config["environment"],
                    "split_namespace": self.config["reference"]["split_namespace"], "role": "calibration",
                    "calibration_episodes": self.config["reference"]["calibration_episodes"],
                    "master_seed": self.config["master_seed"]}
        ds_id = digest(identity)
        if ds_id in self._datasets:
            return self._datasets[ds_id]
        target = self.pp["artifacts"] / "reference_datasets" / ds_id / "dataset_manifest.json"
        if target.exists():
            value = read_json(target)
            if value["identity"] != identity:
                raise EvidenceError("Dataset cache identity conflict")
            self._datasets[ds_id] = value
            return value
        ex = self.config["execution"]
        if ex["worker_count"] > 1 and ex["worker_index"] != ex.get("preparation_worker_index", 0):
            raise PrerequisiteMissing("Shared calibration awaits the declared preparation owner; workers never coordinate through Drive locks")
        job = _special_job(self.config, self.subject, "reference_collection", condition, 0, "reference", ds_id)
        ctx = self._ctx(job, "reference")
        rows = []
        try:
            for i in range(self.config["reference"]["calibration_episodes"]):
                case = {"world_seed": stable_seed(self.config["master_seed"], "calibration_world", i),
                        "agent_seed": stable_seed(self.config["master_seed"], "calibration_agent", i),
                        "max_steps": self.config["episode"]["max_steps"], "action_prefix": []}
                rows.append(ctx.evaluate(case, key=f"reference/{i}", role="calibration"))
                ctx.checkpoint({"next_index": i + 1})
            value = {"dataset_split_id": ds_id, "identity": identity, "role": "calibration",
                     "model_id": self.subject.model_id, "rows": rows, "training_identity": None,
                     "source": "independent_declared_calibration_execution", "not_fresh_production_executions": True}
            write_json(target, value, immutable=True)
            ctx.set_status("completed")
            self._datasets[ds_id] = value
            return value
        finally:
            ctx.close()

    def profile(self):
        job = _special_job(self.config, self.subject, "development_profile", "clean", 0, "profile", "bounded_v1")
        ctx = self._ctx(job, "profile")
        rows = []
        try:
            for i in range(self.config["budgets"]["profile_episodes"]):
                case = {"world_seed": stable_seed(self.config["master_seed"], "development_world", i),
                        "agent_seed": stable_seed(self.config["master_seed"], "development_agent", i), "action_prefix": []}
                rows.append(ctx.evaluate(case, key=f"profile/{i}", role="development_probe"))
                ctx.checkpoint({"next_index": i + 1})
            ctx.set_status("completed")
        finally:
            receipt = ctx.close()
        result = {"role": "bounded_development_profile_not_production", "episode_seconds": [r["execution_seconds"] for r in rows],
                  "trace_bytes": [r["trace_bytes"] for r in rows], "physical_steps": [r["length"] for r in rows],
                  "learning_probe_status": "not_run_no_declared_exact_learner_exposure",
                  "tester_fit_status": "measured_lazily_per_real_prerequisite", "receipt": receipt,
                  "model_id": self.subject.model_id, "hardware": hardware()}
        write_json(self.pp["metadata"] / "profile.json", result)
        print("Measured episode seconds:", result["episode_seconds"], flush=True)
        print("Compressed trace bytes:", result["trace_bytes"], flush=True)
        return result

    def validate_fault_panel(self):
        identity = {"model_id": self.subject.model_id, "faults": self.config["faults"],
                    "conditions": self.config["conditions"], "environment": self.config["environment"],
                    "worlds": self.config["reference"]["validation_worlds"], "oracle": self.config["oracle"],
                    "episode": self.config["episode"]}
        path = self.pp["artifacts"] / "fault_validation" / digest(identity) / "validation_manifest.json"
        if path.exists():
            return read_json(path)
        ex = self.config["execution"]
        if ex["worker_count"] > 1 and ex["worker_index"] != ex["preparation_worker_index"]:
            raise PrerequisiteMissing("Preparation worker must first finish shared component validation; rerun this worker after that manifest exists")
        results, contexts, idle_scopes = [], {}, {}
        try:
            for condition in self.config["conditions"]:
                job = _special_job(self.config, self.subject, "independent_fault_validation", condition, 0,
                                   "validation", digest(identity))
                contexts[condition] = self._ctx(job, "validation")
                # Several condition contexts coexist while one model executes.
                # Label inactive clock time explicitly instead of charging each
                # context for another condition's physical work.
                idle_scopes[condition] = contexts[condition].cost.scope("validation_context_idle")
                idle_scopes[condition].__enter__()
            for i in range(self.config["reference"]["validation_worlds"]):
                case = {"world_seed": stable_seed(self.config["master_seed"], "validation_world", i),
                        "agent_seed": stable_seed(self.config["master_seed"], "validation_agent", i), "action_prefix": []}
                with contexts["clean"].cost.scope("tester_overhead"):
                    clean = contexts["clean"].evaluate(case, key=f"panel/{i}/clean", role="independent_clean")
                    replay = contexts["clean"].evaluate(case, key=f"panel/{i}/clean_replay", role="independent_replay")
                    ctrace = contexts["clean"].load_trace(clean, keys=["actions", "state_fingerprints"])
                    rtrace = contexts["clean"].load_trace(replay, keys=["actions", "state_fingerprints"])
                    import numpy as np
                    verified = bool(np.array_equal(ctrace["actions"], rtrace["actions"]) and
                                    np.array_equal(ctrace["state_fingerprints"], rtrace["state_fingerprints"]))
                for condition, ctx in contexts.items():
                    if condition == "clean":
                        continue
                    with ctx.cost.scope("tester_overhead"):
                        other = ctx.evaluate(case, key=f"panel/{i}/{condition}", role="independent_fault_pair")
                        same_start = bool(clean.get("initial_state_fingerprint") and other.get("initial_state_fingerprint")
                                          and clean["initial_state_fingerprint"] == other["initial_state_fingerprint"])
                        truth = matched_fault_truth(clean, other, replay_verified=verified and same_start)
                        truth.update(condition=condition, case_id=clean["case_id"], sham_control=condition == "sham",
                                     coupling="verified_clean_replay_and_common_start; branch_dependent_rng_after_divergence")
                        if condition == "sham":
                            trace = ctx.load_trace(other, keys=["actions", "state_fingerprints"])
                            truth["sham_equal"] = bool(np.array_equal(ctrace["actions"], trace["actions"]) and
                                                      np.array_equal(ctrace["state_fingerprints"], trace["state_fingerprints"]))
                            if not truth["sham_equal"]:
                                raise EvidenceError("Sham changed behaviour; correct instrumentation before production")
                        results.append(truth)
                        ctx.checkpoint({"next_index": i + 1})
                with contexts["clean"].cost.scope("tester_overhead"):
                    if not verified:
                        raise EvidenceError("Clean replay diverged; fault matched-truth claims cannot be validated")
                    contexts["clean"].checkpoint({"next_index": i + 1})
            value = {"validation_id": digest(identity), "identity": identity, "pairs": results,
                     "independent_of_search": True, "supports_discovery_rate_on_this_panel_only": True}
            with contexts["clean"].cost.scope("tester_overhead"):
                write_json(path, value, immutable=True)
            for ctx in contexts.values():
                with ctx.cost.scope("tester_overhead"):
                    ctx.set_status("completed")
            return value
        finally:
            for condition, ctx in contexts.items():
                if condition in idle_scopes:
                    idle_scopes[condition].__exit__(None, None, None)
                ctx.close()

    def validate_discoveries(self, job, journal):
        """Fresh independent replay, after native search has finished.

        Validation never feeds back into the search. First18 distinct failed
        cases and first3 nonfailed cases are declared in advance;3 executions
        each fit the separate64-execution cap. Unsampled cases remain unknown.
        """
        if job["framework"] not in SEARCH_FRAMEWORKS or job["condition"] in ("clean", "sham", "native"):
            return None
        rows = [v["result"] for v in journal.requests.values()]
        rows = sorted((r for r in rows if r.get("common_endpoint_eligible") and r.get("oracle_eligible")),
                      key=lambda r: r["physical_execution_index"])
        selected, seen = [], set()
        for label, limit in ((True, self.config["reference"]["discovery_failure_cases"]),
                             (False, self.config["reference"]["discovery_nonfailure_cases"])):
            count = 0
            for row in rows:
                if row.get("failure") is label and row["case_id"] not in seen and count < limit:
                    selected.append(row); seen.add(row["case_id"]); count += 1
        if not selected:
            return None
        identity = {"source_run_id": job["job_id"], "source_head": journal.head_hash,
                    "selected_episode_ids": [r["episode_id"] for r in selected],
                    "protocol": "first18_failures_first3_nonfailures_fresh_triples_v1"}
        directory = self.pp["artifacts"] / "discovery_validation" / job["job_id"]
        manifest = directory / "validation_manifest.json"
        if manifest.exists():
            existing = read_json(manifest)
            if existing["identity"]["selected_episode_ids"] == identity["selected_episode_ids"]:
                return existing
            raise EvidenceError("Discovery validation candidate set changed for the same completed search")
        validation_job = _special_job(self.config, self.subject, job["framework"], job["condition"],
                                      job["tester_rep"], "discovery_validation", job["job_id"])
        ctx = self._ctx(validation_job, "validation")
        pairs = []
        try:
            for index, original in enumerate(selected):
                case = original["case"]
                clean = ctx.evaluate(case, key=f"discovery/{index}/clean", subject="clean", role="independent_clean")
                replay = ctx.evaluate(case, key=f"discovery/{index}/clean_replay", subject="clean", role="independent_clean_replay")
                faulty = ctx.evaluate(case, key=f"discovery/{index}/faulty", role="independent_fault_replay")
                c = ctx.load_trace(clean, keys=["actions", "state_fingerprints"])
                r = ctx.load_trace(replay, keys=["actions", "state_fingerprints"])
                import numpy as np
                verified = bool(np.array_equal(c["actions"], r["actions"]) and
                                np.array_equal(c["state_fingerprints"], r["state_fingerprints"]))
                matched_start = bool(clean.get("initial_state_fingerprint") and faulty.get("initial_state_fingerprint")
                                     and clean["initial_state_fingerprint"] == faulty["initial_state_fingerprint"])
                reproduction = bool(original.get("action_sequence_hash") and faulty.get("action_sequence_hash")
                                    and original["action_sequence_hash"] == faulty["action_sequence_hash"])
                truth = matched_fault_truth(clean, faulty, replay_verified=verified and matched_start and reproduction)
                truth.update(framework=job["framework"], condition=job["condition"], tester_rep=job["tester_rep"],
                             source_run_id=job["job_id"], source_episode_id=original["episode_id"],
                             source_physical_execution_index=original["physical_execution_index"],
                             source_case_id=original["case_id"], search_replay_reproduced=reproduction,
                             validation_sampling=identity["protocol"],
                             causal_scope="conditional_on_this_fixed_checkpoint_case_seed_and_declared_interventions")
                if case.get("observation_transform"):
                    truth["additional_intervention"] = case["observation_transform"]
                    truth["causal_scope"] = "component_effect_conditional_on_sensor_attack_recipe; adaptive_attack_changes_must_be_checked"
                    if case["observation_transform"].get("kind", case["observation_transform"].get("type")) in ("fgsm", "pgd"):
                        truth.update(classification="unresolved_composite_intervention", induced_failure=None,
                                     behavioural_positive=None, reason="adaptive_sensor_perturbation_may_differ_between_subjects")
                pairs.append(truth)
                ctx.checkpoint({"next_index": index + 1, "pairs": pairs})
            result = {"identity": identity, "pairs": pairs, "independent_fresh_replay": True,
                      "unsampled_case_truth": "unknown", "physical_validation_cap": ctx.evaluation_cap}
            write_json(manifest, result, immutable=True)
            ctx.set_status("completed")
            return result
        except BudgetExhausted as exc:
            status = "inconclusive" if ctx.remaining == 0 else "pending_prerequisite"
            ctx.set_status(status, "Independent validation unfinished: " + str(exc))
            completed_ids = {p["source_episode_id"] for p in pairs}
            unknown = [{"framework": job["framework"], "condition": job["condition"],
                        "tester_rep": job["tester_rep"], "source_run_id": job["job_id"],
                        "source_episode_id": r["episode_id"], "source_case_id": r["case_id"],
                        "source_physical_execution_index": r["physical_execution_index"],
                        "induced_failure": None, "inherited_failure": None, "behavioural_positive": None,
                        "classification": "unresolved_validation_incomplete", "reason": str(exc)}
                       for r in selected if r["episode_id"] not in completed_ids]
            result = {"identity": identity, "pairs": pairs + unknown, "validation_complete": False,
                      "status": status, "reason": str(exc), "physical_validation_cap": ctx.evaluation_cap,
                      "unsampled_case_truth": "unknown"}
            write_json(directory / "validation_partial.json", result)
            print(f"{job['framework']}/{job['condition']}: independent validation is unfinished; other work may continue.", flush=True)
            return result
        finally:
            ctx.close()

    def _online_rollup(self, *, force=False, figures=True):
        if not self.config["execution"].get("online_analysis", False):
            return None
        ex = self.config["execution"]
        if ex["worker_index"] != ex["preparation_worker_index"]:
            return {"status": "worker_summaries_saved", "rollup_owner": ex["preparation_worker_index"]}
        if not force and time.monotonic() - self._last_online_rollup < ex.get("online_rollup_seconds", 120):
            return None
        from .online_analysis_v2 import rollup
        from .cost_analysis import CostInvocationRecorder
        try:
            with CostInvocationRecorder(self.pp["metadata"], "online_study_analysis"):
                result = rollup(self.config, make_figures=figures)
            self._last_online_rollup = time.monotonic()
            return result
        except Exception as exc:
            write_json(self.pp["metadata"] / "online_rollup_error.json",
                       {"error_type": type(exc).__name__, "error": str(exc),
                        "updated_at": now(), "rerun_environment_required": False})
            print(f"Study rollup pending: {type(exc).__name__}: {exc}", flush=True)
            return {"status": "analysis_pending", "error": str(exc)}

    def execute(self, *, mode, reps=None, frameworks=None, conditions=None, stages=None):
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode}")
        if mode == "analyze_only":
            from .analysis import review
            return review(self.config, reps=reps)
        if mode in ("validate_first", "continue_campaign"):
            explicit_blocks = self.config["execution"].get("native_blocks")
            self.config["native_learning"]["blocks_this_invocation"] = list(explicit_blocks) if explicit_blocks is not None else (
                [1] if mode == "validate_first" else list(range(1, int(self.config["native_learning"]["training_blocks"]) + 1)))
        preflight = self.preflight()
        if mode == "preflight":
            return preflight
        if not preflight["verification"]["production_gate"] and not self.config.get("development_fixture"):
            raise EvidenceError("Production gate not satisfied")
        if mode == "profile":
            return self.profile()
        stages = set(stages or ["validation", "testing"])
        if "validation" in stages:
            self.heartbeat(phase="independent_component_validation")
            self.validate_fault_panel()
        selected_reps = [self.config["first_rep"]] if mode == "validate_first" else list(reps or self.config["repetitions"])
        planned = jobs(self.config, _subject_identity(self.subject), reps=selected_reps, frameworks=frameworks, conditions=conditions)
        ex = self.config["execution"]
        selected = [j for j in planned if ownership(j["job_id"], ex["worker_index"], ex["worker_count"])]
        if ex.get("schedule") == "repetition_then_framework_then_condition":
            selected.sort(key=lambda j: (j["tester_rep"], FRAMEWORKS.index(j["framework"]), j["condition"]))
        print(f"This invocation: {len(selected)} owned tester jobs; repetitions={selected_reps}.", flush=True)
        print("Native learning is bounded by explicit job IDs/families and blocks; pending prerequisites remain visible.", flush=True)
        receipts = []
        if "testing" in stages:
            for job in selected:
                if time.monotonic() - self.started > ex["session_stop_seconds"] - ex["reserve_seconds"]:
                    print("Reached planned session boundary; committed work is ready to continue.", flush=True)
                    break
                ctx = self._ctx(job)
                if ctx.journal.status in ("completed", "budget_exhausted", "scientifically_inapplicable", "not_applicable"):
                    receipts.append(ctx.close())
                    if "validation" in stages:
                        self.validate_discoveries(job, ctx.journal)
                    self._online_rollup()
                    continue
                self.heartbeat(phase="framework", framework=ctx.framework, condition=ctx.condition,
                               tester_rep=ctx.rep, completed_episodes=len(ctx.journal.requests))
                error = None
                try:
                    ctx.set_status("running")
                    if ctx.framework in SEARCH_FRAMEWORKS:
                        from .search import run_framework
                    else:
                        from .native import run_framework
                    run_framework(ctx, deepcopy(ctx.journal.state))
                    if ctx.status == "running":
                        ctx.set_status("inconclusive", "entry_point_returned_without_a_native_completion_decision")
                except BudgetExhausted as exc:
                    # A session boundary is recoverable, not budget completion.
                    status = "budget_exhausted" if ctx.remaining == 0 else "pending_prerequisite"
                    ctx.set_status(status, str(exc))
                except PrerequisiteMissing as exc:
                    ctx.set_status("pending_prerequisite", str(exc))
                    ctx.emit_decision({"claim": "framework_prerequisite", "alarm": None,
                                       "unit_id": ctx.run_id, "reason": str(exc), "category": exc.category})
                except (KeyboardInterrupt, SystemExit):
                    ctx.close(error="interrupted")
                    raise
                except Exception as exc:
                    error = exc
                    ctx.set_status("error", f"{type(exc).__name__}: {exc}")
                    print(f"{ctx.framework}/{ctx.condition}: {type(exc).__name__}: {exc}", flush=True)
                receipts.append(ctx.close(error=error))
                if "validation" in stages and ctx.status in ("completed", "budget_exhausted"):
                    self.validate_discoveries(job, ctx.journal)
                self._online_rollup()
        invocation_name = "last_invocation.json" if ex["worker_count"] == 1 else f"last_invocation_{ex['worker_id']}.json"
        write_json(self.pp["metadata"] / invocation_name, {"mode": mode, "receipts": receipts,
                   "selected_repetitions": selected_reps, "finished_at": now(),
                   "new_learning_jobs": self.session_budget["new_learning_jobs"]})
        if ex.get("online_analysis") and not ex.get("full_review_at_end", False):
            report = self._online_rollup(force=True, figures=True)
        else:
            from .analysis import review
            report = review(self.config, reps=selected_reps)
        if mode == "validate_first":
            print("First-repetition review saved. Next: set MODE = 'continue_campaign' and rerun the run cell.", flush=True)
        return {"receipts": receipts, "review": report}


_RESIDENT = None
_RESIDENT_KEY = None


def release_resident():
    global _RESIDENT, _RESIDENT_KEY
    if _RESIDENT is not None and _RESIDENT.subject is not None:
        _RESIDENT.subject.close()
    _RESIDENT, _RESIDENT_KEY = None, None


def run(config=None, *, mode="validate_first", reps=None, frameworks=None, conditions=None, stages=None):
    global _RESIDENT, _RESIDENT_KEY
    config = settings() if config is None else config
    if mode == "analyze_only":
        if config["execution"].get("online_analysis") and not config["execution"].get("full_review_at_end", False):
            from .online_analysis_v2 import rollup
            return rollup(config, make_figures=True)
        from .analysis import review
        return review(config, reps=reps)
    pp = paths(config)
    pp["metadata"].mkdir(parents=True, exist_ok=True)
    with Heartbeat(pp["metadata"] / f"progress_{config['execution']['worker_id']}.json",
                   interval=config["execution"]["heartbeat_seconds"],
                   initial={"task": config["subject_id"], "phase": mode,
                            "worker_id": config["execution"]["worker_id"]}) as hb:
        key = digest({"science": scientific_config(config), "source": config["source"],
                      "local": config["local_work_root"], "project": config["project_root"]})
        if _RESIDENT is None or _RESIDENT_KEY != key:
            release_resident()
            _RESIDENT = Campaign(config, heartbeat=hb)
            _RESIDENT_KEY = key
        else:
            _RESIDENT.config = deepcopy(config)
            _RESIDENT.heartbeat = hb
            _RESIDENT.started = time.monotonic()
            _RESIDENT.session_budget = {"new_learning_jobs": 0, "session_started": _RESIDENT.started}
            if _RESIDENT.subject is not None:
                _RESIDENT.subject.heartbeat = hb
        return _RESIDENT.execute(mode=mode, reps=reps, frameworks=frameworks, conditions=conditions, stages=stages)


def progress(config):
    """Read only a compact status file; never scan raw Drive journals to monitor."""
    directory = paths(config)["metadata"]
    candidates = sorted(directory.glob("progress*.json"))
    return [read_json(p) for p in candidates]
