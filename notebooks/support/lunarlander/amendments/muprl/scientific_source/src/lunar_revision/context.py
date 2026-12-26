"""Execution broker: exact identities, physical charging, evidence before feedback."""
from __future__ import annotations
import copy
import inspect
import time
from pathlib import Path
import numpy as np
from .io import IntegrityError, digest, load_envelope, save_envelope, read_json, write_json


class BudgetExhausted(RuntimeError):
    pass


def _controller_identity(controller):
    if controller is None:
        return {"policy_origin": "primary_subject"}
    if isinstance(controller, dict):
        safe = {k: v for k, v in controller.items() if k not in {"network", "model", "act"}}
        if not any(k in safe for k in ("training_instance_id", "controller_id", "weights_sha256", "policy_hash")):
            raise ValueError("An alternative controller needs a stable lineage identity")
        return safe
    raise TypeError("Controller must be an identified dictionary")


def normalize_result(result, input_spec, condition, controller_identity):
    result = dict(result)
    result.setdefault("input", input_spec)
    result.setdefault("return", result.get("total_reward", result.get("episode_return")))
    outcome = result.get("outcome", {})
    result.setdefault("failure", outcome.get("failure"))
    result.setdefault("labels", result.get("failure_labels", outcome.get("failure_labels", outcome.get("labels", []))))
    result.setdefault("observations", result.get("trace", {}).get("observations", []))
    result.setdefault("actions", result.get("trace", {}).get("actions", []))
    result.setdefault("rewards", result.get("trace", {}).get("rewards", []))
    result.setdefault("terminated", outcome.get("terminated", False))
    result.setdefault("truncated", outcome.get("truncated", False))
    result.setdefault("process_error", None)
    result.setdefault("oracle_eligible", result.get("failure") is not None and not result["process_error"])
    result["policy_origin"] = controller_identity.get("policy_origin", "derived_trained_policy" if controller_identity.get("training_instance_id") else "primary_subject")
    result["executed_condition"] = result.get("condition", controller_identity.get("condition_override", controller_identity.get("condition", condition)))
    result["assigned_condition"] = condition
    result["condition"] = condition
    result["controller_identity"] = controller_identity
    return result


class ExperimentContext:
    def __init__(self, config, subject, store, progress, unit, study_root):
        self.config, self.subject, self.store, self.progress = config, subject, store, progress
        self.framework = unit["framework"]
        self.condition = unit["condition"]
        self.tester_rep = unit["tester_rep"]
        self.seed = int(digest({"base": config["base_seed"], "unit": unit})[:12], 16) % (2**31-1)
        self.rng = np.random.default_rng(self.seed)
        if store.head.get("rng_state"):
            self.rng.bit_generator.state = store.head["rng_state"]
        self.cursor = store.head["algorithm_cursor"]
        self.budget = config["episode_budget"]
        self.budget_scope = "common_physical_execution"
        if self.condition in {"native_learning", "offline_stationarity"}:
            from .native_frameworks import native_plan
            plan = native_plan(config, subject.subject_manifest)
            self.budget = int(plan["native_evaluation_caps"][self.framework])
            self.budget_scope = "native_population_or_adaptation_evaluation"
        self.framework_config = config.get("framework_settings", {}).get(self.framework, {})
        self.settings = self.framework_config
        self.output_dir = Path(config["local_work_root"]) / "workers" / config["worker_id"] / unit["unit_id"]
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.native_asset_root = Path(study_root) / "native_assets"
        self.learning_state_root = self.native_asset_root / "learning_state"
        self.asset_root = Path(study_root) / "shared_assets"
        self.study_root = Path(study_root)
        self.state = store.algorithm_state()
        self.start = time.monotonic()
        self.last_boundary = self.start
        self.costs = copy.deepcopy(store.head.get("shared_asset_costs", []))
        self._validation_calls = 0
        self.attempt_path = store.root / "physical_attempts.json.gz"
        self.attempts = load_envelope(self.attempt_path) if self.attempt_path.exists() else []
        for attempt in self.attempts:
            if attempt["status"] == "started":
                committed = None
                for index in range(len(store.head["events"])-1, -1, -1):
                    event = store.read(index)
                    if event.get("record_type") == "episode" and event["request_hash"] == attempt["request_hash"] and event["result"]["physical_index"] == attempt["index"]:
                        committed = event["result"]
                        break
                if committed is not None:
                    attempt.update(status="finished", episode_id=committed["episode_id"], seconds=committed["execution_seconds"], reconciled_from_durable_episode=True)
                else:
                    attempt["status"] = "interrupted_unknown_outcome"
                    attempt["agent_failure"] = None
        if self.attempts:
            save_envelope(self.attempt_path, self.attempts)

    @property
    def physical_remaining(self):
        return max(0, self.budget - len(self.attempts))

    @property
    def remaining(self):
        # A completed but not yet consumed result may be replayed without spending a slot.
        replay = sum(self.store.read(i).get("record_type") == "episode" for i in range(self.cursor, len(self.store.head["events"])))
        return self.physical_remaining + replay

    def execute(self, input_spec, role="search", intervention=None, controller=None, **kwargs):
        if "policy" in kwargs and controller is None:
            controller = kwargs.pop("policy")
        input_spec = copy.deepcopy(input_spec)
        if input_spec.get("intervention"):
            if intervention and digest(intervention) != digest(input_spec["intervention"]):
                raise ValueError("Conflicting case and execution interventions")
            intervention = copy.deepcopy(input_spec["intervention"])
        control_id = _controller_identity(controller)
        policy_seed = int(kwargs.pop("policy_seed", int(digest({"seed": self.seed, "cursor": self.cursor})[:12],16) % (2**31-1)))
        stable_kwargs = {}
        for name,value in kwargs.items():
            if callable(value):
                transform_id = kwargs.get(name + "_id")
                if not isinstance(transform_id, str) or not transform_id:
                    raise ValueError(f"Callable {name} requires an explicit stable {name}_id for reproducible requests")
                stable_kwargs[name] = {"transform_id": transform_id}
            else:
                stable_kwargs[name] = value
        execution_kwargs = {k:v for k,v in kwargs.items() if not (k.endswith("_id") and callable(kwargs.get(k[:-3])))}
        request = {"input": input_spec, "role": role, "intervention": intervention,
                   "controller": control_id, "condition": self.condition,
                   "policy_seed": policy_seed, "kwargs": stable_kwargs}
        request_hash = digest(request)
        if self.cursor < len(self.store.head["events"]):
            old = self.store.read(self.cursor)
            if old.get("record_type") != "episode" or old.get("request_hash") != request_hash:
                raise IntegrityError("Recovery generated a different request before consuming saved evidence; no overwrite")
            self.cursor += 1
            result = copy.deepcopy(old["result"])
            result["replayed"] = True
            return result
        if self.physical_remaining <= 0:
            raise BudgetExhausted(f"{self.framework} reached {self.budget} physical attempts")
        attempt = {"index": len(self.attempts)+1, "request_hash": request_hash,
                   "episode_seed": input_spec.get("seed"), "policy_seed": policy_seed,
                   "status": "started", "started_at": time.time(), "input": input_spec}
        self.attempts.append(attempt)
        save_envelope(self.attempt_path, self.attempts)
        tick = time.monotonic()
        self.progress(phase="evaluation", framework=self.framework, condition=self.condition,
                      tester_rep=self.tester_rep, physical_execution=attempt["index"], reused=False)
        try:
            result = self.subject.run_episode(input_spec, condition=self.condition if self.condition not in {"native_learning", "offline_stationarity"} else "clean",
                     policy_seed=policy_seed, progress=self.progress, intervention=intervention, controller=controller, **execution_kwargs)
            result = normalize_result(result, input_spec, self.condition, control_id)
        except (KeyboardInterrupt, SystemExit):
            # The pending physical attempt remains visible and is never called a task failure.
            raise
        except Exception as exc:
            result = normalize_result({"failure": None, "oracle_eligible": False,
                "process_error": {"type": type(exc).__name__, "message": str(exc)},
                "return": None, "labels": [], "observations": [], "actions": [], "rewards": []}, input_spec, self.condition, control_id)
        result.update(episode_id=digest({"identity": self.store.identity, "request": request_hash, "attempt": attempt["index"]}),
                      request_hash=request_hash, policy_seed=policy_seed, physical_index=attempt["index"],
                      role=role, execution_seconds=time.monotonic()-tick, replayed=False)
        result["budget_scope"] = self.budget_scope
        result["declared_execution_cap"] = self.budget
        previous_invocations = self.store.head.get("invocations", [])[:-1]
        result["active_wall_seconds_observed_lower_bound"] = sum(v.get("observed_seconds_lower_bound", 0) for v in previous_invocations) + time.monotonic()-self.start
        result["active_wall_timing_complete"] = all(v.get("finished", False) for v in previous_invocations)
        changed_observation_or_action = any((intervention or {}).get(k) for k in
            ("nr_attack", "sensor_script", "sensor_absolute_script", "sensor_bias", "sensor_noise_std", "action_noise_probability"))
        common_endpoint_framework = self.framework in {"QD-Testing", "MDPFuzz", "CureFuzz", "GMBT", "Indago", "MDPMorph", "pi-Fuzz"}
        result["common_endpoint_family"] = "complete_reset_episode_discovery" if common_endpoint_framework else None
        result["common_eligible"] = bool(common_endpoint_framework and result["oracle_eligible"] and result["policy_origin"] == "primary_subject"
            and role not in {"calibration", "training", "native_prefix", "reference", "counterfactual", "native_evaluation"}
            and not (intervention or {}).get("native_window_steps") and not (intervention or {}).get("action_prefix")
            and not changed_observation_or_action)
        result["counterfactual_eligible"] = bool(result["oracle_eligible"] and result["policy_origin"] == "primary_subject"
            and role not in {"calibration", "training", "native_prefix", "reference", "counterfactual", "native_evaluation"}
            and not (intervention or {}).get("native_window_steps") and not (intervention or {}).get("action_prefix"))
        result["comparison_stratum"] = "observation_or_action_intervention" if changed_observation_or_action else "ordinary_task"
        result["input_id"] = digest(input_spec)
        event = {"record_type": "episode", "request_hash": request_hash, "request": request, "result": result}
        self.store.append(event)
        self.cursor += 1
        attempt.update(status="finished", episode_id=result["episode_id"], seconds=result["execution_seconds"])
        save_envelope(self.attempt_path, self.attempts)
        self.progress(completed_episodes=len(self.attempts), last_durable_commit=time.time())
        return result

    def decision(self, decision=None, **kwargs):
        value = dict(decision or {})
        value.update(kwargs)
        value.setdefault("native_alarm", None)
        value.setdefault("truth", None)
        value.setdefault("truth_reason", "independent truth for this native claim is unavailable")
        value.setdefault("decision_id", digest({"unit_identity":self.store.identity,"decision":value}))
        event = {"record_type": "decision", "decision": value}
        if self.cursor < len(self.store.head["events"]):
            if digest(self.store.read(self.cursor)) != digest(event):
                raise IntegrityError("Native decision differs on recovery")
        else:
            self.store.append(event)
        self.cursor += 1
        return value

    record_decision = decision

    def checkpoint(self, state):
        now = time.monotonic()
        segment = {"scope": "tester_invocation", "wall_seconds": now-self.last_boundary,
                   "exclusive": False, "includes_child_execution": True, "observed": True}
        invocation_id = getattr(self, "invocation_id", None)
        if invocation_id:
            for invocation in self.store.head.get("invocations", []):
                if invocation["invocation_id"] == invocation_id:
                    invocation["observed_seconds_lower_bound"] = now - self.invocation_started
                    break
        self.store.head["shared_asset_costs"] = copy.deepcopy(self.costs)
        self.store.checkpoint(state, self.cursor, self.rng.bit_generator.state, segment)
        self.state = state
        self.last_boundary = now
        self.progress(last_durable_commit=time.time())

    def calibration(self, kind, builder, identity):
        identity = {"kind": kind, "subject": self.store.identity.get("subject_id"),
                    "source": self.store.identity.get("source_id"), "declared_identity": identity}
        key = digest(identity)
        path = self.asset_root / kind / f"{key}.json.gz"
        start = time.monotonic()
        if path.exists():
            value = load_envelope(path)
            if digest(value["identity"]) != key:
                raise IntegrityError("Calibration identity mismatch")
            producer = value.get("producer_transaction", {})
            if producer.get("unit_id") == self.store.identity["unit_id"] and self.cursor == producer.get("start_cursor"):
                end = producer["end_cursor"]
                if end > self.cursor:
                    if end > len(self.store.head["events"]) or self.store.head["events"][end-1]["hash"] != producer["prefix_hash"]:
                        raise IntegrityError("Calibration cache points past its original durable physical evidence")
                    self.cursor = end
                    self.rng.bit_generator.state = producer["rng_after"]
            self.costs.append({"scope": "shared_preparation_reuse", "seconds": time.monotonic()-start, "artifact_id": key,
                               "inclusive_of_child_executions": False, "add_to_invocation_wall": False})
            return value["value"]
        self.progress(phase="tester_fitting", artifact_id=key, reused=False)
        start_cursor = self.cursor
        value = builder()
        producer = {"unit_id": self.store.identity["unit_id"], "start_cursor": start_cursor,
                    "end_cursor": self.cursor, "rng_after": self.rng.bit_generator.state,
                    "prefix_hash": self.store.head["events"][self.cursor-1]["hash"] if self.cursor else None}
        save_envelope(path, {"identity": identity, "value": value, "created_seconds": time.monotonic()-start,
                             "producer_transaction": producer})
        self.costs.append({"scope": "unique_shared_preparation", "seconds": time.monotonic()-start, "artifact_id": key,
                           "inclusive_of_child_executions": self.cursor > start_cursor, "add_to_invocation_wall": False})
        return value
