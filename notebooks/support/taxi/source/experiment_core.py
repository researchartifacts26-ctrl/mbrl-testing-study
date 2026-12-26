"""Recorded Taxi executions, native decisions and restart boundaries.

Every policy action is obtained from the identified Q table. Tester setup,
observation attacks and environment interventions have separate trace fields.
Committed records can reconstruct an interrupted algorithm; this recovery does
not create another policy execution or another measured experimental result.
"""

import gzip
import hashlib
import io
import json
import os
import uuid
from copy import deepcopy
from pathlib import Path
from time import perf_counter, process_time

import gymnasium as gym
import numpy as np

from study_io import (BatchJournal, digest, file_hash, freeze_manifest, json_bytes, stable_seed,
                      utc_now, write_json)
from taxi_task import classify, decode, encode
from taxi_reference import reference_starts, reference_step


FRAMEWORKS = ("AdaStop", "F-Oracle", "CUSUM-RL", "DLBT", "QD-Testing",
              "STARLA", "Indago", "AlphaTest", "NR-RL", "SBF", "MDPFuzz",
              "pi-Fuzz", "GMBT", "CureFuzz", "RLMutation", "FS", "MDPMorph", "μPRL")
RESET_STATES = reference_starts()
REACHABLE_STATES = [s for s in range(500) if decode(s)[2] != decode(s)[3]]
TERMINAL_STATES = [encode(r, c, d, d) for d, (r, c) in
                   enumerate(((0, 0), (0, 4), (4, 0), (4, 3)))]


def slug(name):
    return name.lower().replace("μ", "mu").replace("µ", "mu").replace("-", "_")


def array_hash(q):
    q = np.asarray(q)
    return hashlib.sha256(str(q.dtype).encode() + json_bytes(list(q.shape)) +
                          q.tobytes(order="C")).hexdigest()


def checked_q(q):
    value = np.asarray(q, dtype=np.float32) if isinstance(q, list) else np.asarray(q)
    if value.shape != (500, 6) or not np.isfinite(value).all():
        raise ValueError("A finite (500, 6) trained Q table is required")
    return value


def environment_settings(settings=None):
    settings = dict(settings or {})
    aliases = {"action_slip": "slip_probability", "step_penalty": "step_reward"}
    for old, new in aliases.items():
        if old in settings:
            if new in settings and settings[new] != settings[old]:
                raise ValueError(f"Conflicting {old} and {new}")
            settings[new] = settings.pop(old)
    allowed = {"slip_probability", "step_reward", "delivery_reward", "illegal_reward", "reward_scale", "safety_monitor"}
    if set(settings) - allowed:
        raise ValueError(f"Unknown environment settings: {sorted(set(settings) - allowed)}")
    result = {"slip_probability": 0.0, "step_reward": -1.0,
              "delivery_reward": 20.0, "illegal_reward": -10.0, "reward_scale": 1.0,
              "safety_monitor": None, **settings}
    if result["safety_monitor"] not in (None, "illegal_action_absorbing"):
        raise ValueError("Unknown safety monitor")
    if not all(np.isfinite(v) for k, v in result.items() if k != "safety_monitor"):
        raise ValueError("Environment parameters must be finite")
    if not 0 <= result["slip_probability"] <= 1:
        raise ValueError("slip_probability must be in [0, 1]")
    return result


def transformed_reward(base_reward, settings):
    field = "delivery_reward" if base_reward == 20 else "illegal_reward" if base_reward == -10 else "step_reward"
    return float(settings[field] * settings["reward_scale"])


def observation_at(state, step, attack, rng):
    if not attack:
        return int(state)
    kind = attack["kind"]
    if kind == "observation_offset":
        if step != int(attack["step"]):
            return int(state)
        fields = decode(state)
        field, delta = int(attack["field"]), int(attack["delta"])
        if field not in (0, 1) or delta not in (-1, 1):
            raise ValueError("Taxi observation offsets change one grid coordinate by one cell")
        fields[field] = int(np.clip(fields[field] + delta, 0, 4))
        return encode(*fields)
    if kind == "observation_override":
        observed = int(attack.get("overrides", {}).get(str(step), state))
        if observed not in REACHABLE_STATES:
            raise ValueError("An attacked observation must be a reachable nonterminal Taxi state")
        return observed
    if kind == "nr_observation":
        from robustness import perturb_observation
        return perturb_observation(state, attack, rng)
    if kind in {"behavior_epsilon", "nr_action"}:
        return int(state)
    raise ValueError(f"Unknown attack: {kind}")


def execute(q, start, seed, *, key, role="evaluation", metadata=None,
            prefix_actions=None, attack=None, environment=None, max_steps=200):
    q = checked_q(q)
    start = int(start)
    if start not in REACHABLE_STATES:
        raise ValueError("Physical starts must be in the 400 reachable nonterminal states")
    prefix = [int(a) for a in (prefix_actions or [])]
    if any(a not in range(6) for a in prefix):
        raise ValueError("Tester prefix actions must be in [0, 5]")
    if not isinstance(max_steps, (int, np.integer)) or not 0 <= max_steps <= 200:
        raise ValueError("The policy suffix limit must lie in [0, 200]")
    auxiliary = role.startswith("auxiliary") or max_steps == 0
    if attack and attack["kind"] == "behavior_epsilon" and not auxiliary:
        raise ValueError("Exploration is auxiliary data collection, not frozen policy evaluation")
    settings = environment_settings(environment)
    rng = np.random.default_rng(seed)
    env_rng = np.random.default_rng(stable_seed(seed, "environment_intervention"))
    attack_rng = np.random.default_rng(stable_seed(seed, "attack"))
    began, cpu = perf_counter(), process_time()
    environment_seconds = inference_seconds = tester_seconds = 0.0
    before = perf_counter()
    env = gym.make("Taxi-v3", max_episode_steps=max(1, len(prefix) + max_steps))
    env.reset(seed=int(seed))
    env.unwrapped.s, env.unwrapped.lastaction = start, None
    environment_seconds += perf_counter() - before
    trace, state = [], start
    prefix_ended_episode = False
    try:
        for step in range(len(prefix) + max_steps):
            setup = step < len(prefix)
            policy_step = step - len(prefix)
            before = perf_counter()
            observation = state if setup else observation_at(state, policy_step, attack, attack_rng)
            greedy_action = None
            if setup:
                selected = prefix[step]
                actor = "tester"
            elif auxiliary and attack and attack["kind"] == "behavior_epsilon":
                epsilon = float(attack.get("epsilon", 0.5))
                if not 0 <= epsilon <= 1:
                    raise ValueError("Behavior epsilon must lie in [0, 1]")
                explore = rng.random() < epsilon
                selected = int(rng.integers(6)) if explore else None
                actor = "auxiliary_exploration" if explore else "policy"
            else:
                selected, actor = None, "policy"
            tester_seconds += perf_counter() - before
            if selected is None:
                before = perf_counter()
                greedy_action = int(np.argmax(q[observation]))
                inference_seconds += perf_counter() - before
                selected = greedy_action
            before = perf_counter()
            action = selected
            if not setup and attack and attack["kind"] == "nr_action":
                from robustness import perturb_action
                action = perturb_action(selected, attack, attack_rng)
            actuator_action = action
            tester_seconds += perf_counter() - before
            before = perf_counter()
            if env_rng.random() < settings["slip_probability"]:
                action = int(env_rng.integers(6))
            successor, base_reward, terminated, truncated, _ = env.step(action)
            environment_seconds += perf_counter() - before
            reward = transformed_reward(base_reward, settings)
            monitor = settings["safety_monitor"] == "illegal_action_absorbing" and base_reward == -10
            trace.append({"state": int(state), "observation": int(observation),
                          "greedy_action": greedy_action, "selected_action": selected,
                          "actuator_action": int(actuator_action), "action": int(action),
                          "actor": actor, "phase": "setup" if setup else "policy",
                          "next_state": int(successor), "base_reward": float(base_reward),
                          "reward": reward, "terminated": bool(terminated),
                          "truncated": bool(truncated), "monitor_terminated": bool(monitor),
                          "policy_step": None if setup else policy_step})
            state = int(successor)
            if terminated or truncated or monitor:
                prefix_ended_episode = setup
                break
    finally:
        env.close()
    before = perf_counter()
    suffix = [t for t in trace if t["phase"] == "policy"]
    complete = bool(suffix and (suffix[-1]["terminated"] or len(suffix) == 200))
    eligible = complete and not auxiliary and not prefix_ended_episode
    outcome = classify(suffix, "policy_episode" if eligible else "auxiliary_walk", horizon=200)
    # A state revisited by the same deterministic policy in deterministic Taxi
    # witnesses a loop. This is a subtype of timeout, not another independent case.
    deterministic = not attack and settings["slip_probability"] == 0
    loop = (outcome["timeout"] and deterministic and
            len({t["state"] for t in suffix}) < len(suffix))
    if loop:
        outcome["failure_types"].append("policy_loop")
    premature = any(t["action"] == 5 and t["reward"] == -1 and
                    decode(t["state"])[2] == 4 and not t["terminated"] for t in suffix)
    outcome["premature_dropoff"] = bool(premature)
    if premature:
        outcome["diagnostic_types"] = ["legal_dropoff_at_wrong_destination"]
    else:
        outcome["diagnostic_types"] = []
    outcome["policy_loop"] = bool(loop)
    outcome["complete_policy_episode"] = eligible
    outcome["standard_reset_episode"] = bool(eligible and not prefix and start in RESET_STATES)
    outcome["intervened"] = bool(attack or environment)
    outcome["attribution"] = "intervened_closed_loop" if attack or environment else "identified_policy"
    outcome["prefix_ended_episode"] = prefix_ended_episode
    outcome["native_safety_failure"] = any(t["monitor_terminated"] for t in suffix)
    outcome["unsafe_prefix"] = any(t["monitor_terminated"] for t in trace if t["phase"] == "setup")
    oracle_seconds = perf_counter() - before
    before = perf_counter()
    reference_errors = []
    for index, t in enumerate(trace):
        ref = reference_step(t["state"], t["action"])
        if (t["next_state"], t["base_reward"], t["terminated"]) != (
                ref["next_state"], ref["reward"], ref["terminated"]):
            reference_errors.append(index)
        if t["actor"] == "policy" and t["selected_action"] != int(np.argmax(q[t["observation"]])):
            raise RuntimeError("Recorded action was not chosen by the identified trained policy")
    if reference_errors:
        raise RuntimeError(f"Simulator trace disagrees with independent reference at {reference_errors[:5]}")
    independent_trace_validation_seconds = perf_counter() - before
    return {**outcome, "key": str(key), "episode_id": digest([str(key), seed, array_hash(q)]),
            "record_type": "episode", "role": role, "seed": int(seed),
            "start_state": start, "end_state": state, "trajectory": trace,
            "scenario_id": f"taxi_start_{start:03d}", "environment_seed": int(seed),
            "terminated": bool(trace and trace[-1]["terminated"]),
            "truncated": bool(trace and trace[-1]["truncated"]),
            "return": float(sum(t["reward"] for t in trace)),
            "policy_return": float(sum(t["reward"] for t in suffix)),
            "steps": len(trace), "policy_steps": len(suffix), "setup_steps": len(trace) - len(suffix),
            "outcome": outcome, "metadata": deepcopy(metadata or {}),
            "attack": deepcopy(attack), "environment": settings,
            "requested_prefix_actions": prefix, "requested_max_steps": int(max_steps),
            "q_sha256": array_hash(q), "evaluation_kind": "policy_episode" if eligible else "auxiliary_walk",
            "inference_seconds": inference_seconds, "environment_seconds": environment_seconds,
            "tester_intervention_seconds": tester_seconds,
            "independent_trace_validation_seconds": independent_trace_validation_seconds,
            "oracle_seconds": oracle_seconds, "execution_seconds": perf_counter() - began,
            "execution_cpu_seconds": process_time() - cpu, "reference_trace_validated": True}


class Context:
    def __init__(self, project, directory, identity, config, runtime, q, reference_q,
                 training_state=None, training_records=None, settings=None):
        context_started, context_cpu_started = perf_counter(), process_time()
        self.project, self.directory = Path(project), Path(directory)
        self.identity, self.config, self.runtime = deepcopy(identity), deepcopy(config), runtime
        self.framework, self.run, self.condition = identity["framework"], identity["run"], identity["condition"]
        self.seed = stable_seed(config["master_seed"], self.framework, self.run, "tester")
        self.profile, self.horizon = config["profile"], 200
        self.settings = deepcopy(settings or {})
        self.q, self.reference_q = checked_q(q), checked_q(reference_q)
        self.q.flags.writeable = self.reference_q.flags.writeable = False
        self.training_state = training_state
        self.training_records = training_records or []
        self.valid_states, self.reachable_states = list(RESET_STATES), list(REACHABLE_STATES)
        recovery_started = perf_counter()
        self.journal = BatchJournal(self.directory / "records", identity)
        self.records = self.journal.events()
        self.lookup = {record["key"]: record for record in self.records}
        if len(self.lookup) != len(self.records):
            raise ValueError("Duplicate evidence keys in the experiment journal")
        self.pending, self.session_id = [], uuid.uuid4().hex
        self.last_save = perf_counter()
        self.persistence_seconds = 0.0
        self.recovery_seconds = perf_counter() - recovery_started if self.records else 0.0
        self.training_seconds = 0.0
        self.started, self.cpu_started = context_started, context_cpu_started
        self.initial_q_hash = array_hash(self.q)
        self.subject_manifest = freeze_manifest(self.directory / "subject.json", {
            "identity": identity, "primary_q_sha256": self.initial_q_hash,
            "reference_q_sha256": array_hash(self.reference_q),
            "training_id": training_state.get("_training_id") if training_state else None,
            "training_seed": training_state.get("seed") if training_state else None,
            "policy": "unmasked argmax(Q[observation]); first action on ties",
            "derivative_policy_evaluations_identified_by_their_own_q_sha256": True})
        self.new_executions = 0
        self.cost_keys = {r["key"] for r in self.records if r["record_type"] == "cost"}
        self.policy_hashes = set()
        self.previously_committed = self.journal.next_index
        invocation_path = self.directory / "invocations" / (self.session_id + ".started.json")
        write_json(invocation_path, {"identity": self.identity, "session_id": self.session_id,
                                    "started_at": utc_now(), "runtime": runtime,
                                    "recovered_records": self.previously_committed})

    def _append(self, key, value):
        key = str(key)
        if key in self.lookup:
            raise ValueError(f"Evidence key was already used: {key}")
        value = deepcopy(value)
        value.update(key=key, execution_index=self.journal.next_index + len(self.pending),
                     framework=self.framework, run=self.run, condition=self.condition,
                     task="taxi", agent="dynaq", recorded_at=utc_now(),
                     session_id=self.session_id, hardware_id=self.runtime["hardware_id"],
                     invocation_elapsed_seconds=perf_counter() - self.started)
        self.lookup[key] = value
        self.pending.append(value)
        self.records.append(value)
        if len(self.pending) >= self.config.get("checkpoint_every", 25) or perf_counter() - self.last_save >= 30:
            self.flush()
        return deepcopy(value)

    def evaluate(self, key, start, q=None, role="evaluation", metadata=None,
                 prefix_actions=None, attack=None, environment=None, max_steps=None, environment_seed=None,
                 policy_origin=None):
        key = "episode/" + str(key)
        policy_origin = policy_origin or ("primary_subject" if q is None else "derived_trained_policy")
        if policy_origin not in {"primary_subject", "reference_policy", "derived_trained_policy"}:
            raise ValueError("An evaluated policy needs an explicit primary, reference or derived origin")
        q = self.q if q is None else checked_q(q)
        policy_hash = array_hash(q)
        if policy_origin == "primary_subject" and policy_hash != self.initial_q_hash:
            raise ValueError("A primary-subject execution cannot use another Q table")
        if policy_origin == "reference_policy" and policy_hash != array_hash(self.reference_q):
            raise ValueError("A reference-policy execution cannot use another Q table")
        if policy_hash not in self.policy_hashes:
            path = self.project / "agents/dynaq/taxi/evaluated_policies" / (policy_hash + ".npy")
            if path.exists():
                if array_hash(np.load(path, allow_pickle=False)) != policy_hash:
                    raise ValueError("Saved evaluated policy has changed")
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                buffer = io.BytesIO()
                np.save(buffer, q, allow_pickle=False)
                temporary = path.with_suffix(".tmp")
                temporary.write_bytes(buffer.getvalue())
                temporary.replace(path)
            self.policy_hashes.add(policy_hash)
        request = {"start": int(start), "q_sha256": array_hash(q), "role": role,
                   "policy_origin": policy_origin,
                   "metadata": metadata or {}, "prefix_actions": prefix_actions or [],
                   "attack": attack, "environment": environment_settings(environment),
                   "max_steps": 200 if max_steps is None else int(max_steps),
                   "environment_seed": environment_seed}
        fingerprint = digest(request)
        if key in self.lookup:
            began = perf_counter()
            record = self.lookup[key]
            if record["request_fingerprint"] != fingerprint:
                raise ValueError(f"Recovery attempted to change an already executed case: {key}")
            result = deepcopy(record)
            self.recovery_seconds += perf_counter() - began
            return result
        seed = stable_seed(self.seed, str(key), "execution") if environment_seed is None else int(environment_seed)
        record = execute(q, int(start), seed, key=f"{self.identity}/{key}", role=role,
                         metadata=metadata, prefix_actions=prefix_actions, attack=attack,
                         environment=environment, max_steps=request["max_steps"])
        record["request_fingerprint"] = fingerprint
        record["policy_origin"] = policy_origin
        self.new_executions += 1
        return self._append(key, record)

    def decision(self, key, value):
        key = "decision/" + str(key)
        value = deepcopy(value)
        required = {"claim", "native_alarm", "unit"}
        if not required <= set(value):
            raise ValueError(f"A native decision requires {sorted(required)}")
        if value["native_alarm"] not in (True, False, None):
            raise ValueError("native_alarm must be true, false, or null for inconclusive")
        value["record_type"] = "decision"
        content_hash = digest(value)
        if key in self.lookup:
            if self.lookup[key]["content_hash"] != content_hash:
                raise ValueError(f"A recovered native decision changed: {key}")
            return deepcopy(self.lookup[key])
        value["content_hash"] = content_hash
        return self._append(key, value)

    def feedback(self, key, value):
        key = "feedback/" + str(key)
        value = {"record_type": "feedback", **deepcopy(value)}
        content_hash = digest(value)
        if key in self.lookup:
            if self.lookup[key]["content_hash"] != content_hash:
                raise ValueError(f"Recovered framework feedback changed: {key}")
            return deepcopy(self.lookup[key])
        return self._append(key, {**value, "content_hash": content_hash})

    def note_cost(self, key, category, wall_seconds, cpu_seconds=None, details=None):
        key = "cost/" + str(key)
        if key in self.cost_keys:
            return
        self.cost_keys.add(key)
        return self._append(key, {"record_type": "cost", "category": category,
                                 "wall_seconds": float(wall_seconds),
                                 "cpu_seconds": None if cpu_seconds is None else float(cpu_seconds),
                                 "details": details or {}, "add_to_invocation_wall": False})

    def save(self, key, value):
        # The algorithm checkpoint never points past committed experiment evidence.
        self.flush()
        path = self.directory / "algorithm" / (str(key).strip("/") + ".json.gz")
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"identity": self.identity, "key": str(key), "value": value,
                   "evidence_count": self.journal.next_index, "evidence_hash": self.journal.previous_hash}
        data = gzip.compress(json_bytes({"sha256": digest(payload), "payload": payload}), mtime=0)
        before = perf_counter()
        temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
        with temporary.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        if path.read_bytes() != data:
            raise OSError("Algorithm checkpoint verification failed")
        self.persistence_seconds += perf_counter() - before

    def load(self, key):
        path = self.directory / "algorithm" / (str(key).strip("/") + ".json.gz")
        if not path.exists():
            return None
        before = perf_counter()
        envelope = json.loads(gzip.decompress(path.read_bytes()))
        payload = envelope["payload"]
        if (envelope["sha256"] != digest(payload) or payload["identity"] != self.identity
                or payload["key"] != str(key)):
            raise ValueError("Corrupt or foreign algorithm checkpoint")
        if payload["evidence_count"] > self.journal.next_index:
            raise ValueError("Algorithm state references evidence that has not been committed")
        prefixes = {(p["end_index"], digest(p)) for p in self.journal.payloads}
        prefixes.add((0, None))
        if (payload["evidence_count"], payload["evidence_hash"]) not in prefixes:
            raise ValueError("Algorithm checkpoint does not reference a verified journal prefix")
        self.recovery_seconds += perf_counter() - before
        return payload["value"]

    def shared_save(self, key, value):
        self.flush()
        location = (self.project / "results/taxi/dynaq" / self.config["study_id"] /
                    "shared" / slug(self.framework) / (str(key).strip("/") + ".json"))
        payload = {"study_fingerprint": self.identity["fingerprint"], "framework": self.framework,
                   "key": str(key), "value": value}
        envelope = {"sha256": digest(payload), "payload": payload}
        before = perf_counter()
        if location.exists():
            existing = json.loads(location.read_text())
            if existing != envelope:
                raise ValueError("A shared calibration artifact cannot be replaced by a different result")
        else:
            write_json(location, envelope)
        self.persistence_seconds += perf_counter() - before

    def shared_load(self, key):
        location = (self.project / "results/taxi/dynaq" / self.config["study_id"] /
                    "shared" / slug(self.framework) / (str(key).strip("/") + ".json"))
        if not location.exists():
            return None
        before = perf_counter()
        envelope = json.loads(location.read_text())
        payload = envelope["payload"]
        if (envelope["sha256"] != digest(payload)
                or payload["study_fingerprint"] != self.identity["fingerprint"]
                or payload["framework"] != self.framework or payload["key"] != str(key)):
            raise ValueError("Corrupt or foreign shared calibration artifact")
        self.recovery_seconds += perf_counter() - before
        return payload["value"]

    def flush(self, complete=False, reason=None, native_summary=None):
        if self.journal.complete:
            return
        if not self.pending and not complete:
            return
        before = perf_counter()
        checkpoint = {"recovery": "stable evidence keys plus algorithm snapshots"}
        if complete:
            checkpoint["native_summary"] = {"identity": self.identity, **(native_summary or {})}
        self.journal.commit(self.pending, checkpoint,
                            complete, reason, self.session_id, self.runtime["hardware_id"])
        self.pending = []
        self.persistence_seconds += perf_counter() - before
        self.last_save = perf_counter()

    def finish(self, summary, status="complete"):
        if array_hash(self.q) != self.initial_q_hash:
            raise RuntimeError("A testing method modified its frozen subject Q table")
        self.flush(complete=status == "complete", reason="native_completion" if status == "complete" else status,
                   native_summary=summary if status == "complete" else None)
        wall = perf_counter() - self.started
        new = [r for r in self.records if r["session_id"] == self.session_id]
        execution = sum(r["execution_seconds"] for r in new if r["record_type"] == "episode")
        invocation = {"identity": self.identity, "session_id": self.session_id, "status": status,
                      "finished_at": utc_now(), "hardware_id": self.runtime["hardware_id"],
                      "wall_seconds": wall, "cpu_seconds": process_time() - self.cpu_started,
                      "execution_seconds": execution, "training_seconds": self.training_seconds,
                      "persistence_seconds": self.persistence_seconds,
                      "recovery_seconds": self.recovery_seconds,
                      "other_framework_seconds": max(0.0, wall - execution - self.training_seconds -
                                                     self.persistence_seconds - self.recovery_seconds),
                      "new_executions": self.new_executions, "summary": summary,
                      "recovered_records": self.previously_committed,
                      "timing_complete": True}
        write_json(self.directory / "invocations" / (self.session_id + ".finished.json"), invocation)
        if status == "complete":
            write_json(self.directory / "summary.json", {"identity": self.identity, **summary})
        return invocation
