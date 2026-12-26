"""Matched, resumable Dyna-Q model/planner interventions.

These are five study-specific mechanistic probes, not an implementation of
another paper's mutation suite. Models come only from completed corrected
training checkpoints. The environment is used for inactive-policy controls;
its transition table is never read to construct or repair a learned model.
"""

import gzip
import io
import json
import re
import uuid
from copy import deepcopy
from pathlib import Path
from time import perf_counter, process_time

import gymnasium as gym
import numpy as np

from study_io import (BatchJournal, digest, file_hash, freeze_manifest, json_bytes,
                      stable_seed, utc_now, write_json)
from train_dynaq import (guard_original_folder, read_checkpoint, training_runtime,
                         write_verified_file)
from taxi_reference import reference_step


CONTRACT = "dynaq-taxi-internal-conditions-v1"
OPERATORS = ("model_transition_repeat", "model_reward_sign", "model_premature_terminal",
             "model_missed_terminal", "planner_successor_min")
MODEL_FIELDS = ("model_next_state", "model_reward", "model_terminated")
COMPONENT_FIELDS = ("q", *MODEL_FIELDS, "observation_counts", "planning_counts", "observed_pairs")


def _save_json(path, value):
    write_verified_file(path, json_bytes(value))


def _save_array(path, value):
    stream = io.BytesIO()
    np.save(stream, np.asarray(value), allow_pickle=False)
    write_verified_file(path, stream.getvalue())


def _save_state(path, state, metadata):
    payload = {"schema_version": 1, "contract": CONTRACT, **metadata, "state": state}
    envelope = {"sha256": digest(payload), "payload": payload}
    write_verified_file(path, gzip.compress(json_bytes(envelope), compresslevel=5, mtime=0))


def read_condition_checkpoint(path):
    envelope = json.loads(gzip.decompress(Path(path).read_bytes()))
    payload = envelope["payload"]
    if (envelope["sha256"] != digest(payload) or payload.get("schema_version") != 1 or
            payload.get("contract") != CONTRACT):
        raise ValueError("Invalid condition checkpoint")
    return payload


def component_hashes(state):
    return {name: digest(state[name]) for name in COMPONENT_FIELDS}


def _decode(state):
    destination = state % 4
    state //= 4
    passenger = state % 5
    state //= 5
    return state // 5, state % 5, passenger, destination


def _starting_states():
    return [s for s in range(500) if _decode(s)[2] < 4 and _decode(s)[2] != _decode(s)[3]]


def eligible_pairs(state, operator):
    """Inspect observed support and semantic preconditions, never Q or returns."""
    if operator not in OPERATORS:
        raise ValueError(f"Unknown fault operator: {operator}")
    result = []
    for pair in sorted(state["observed_pairs"]):
        s, a = divmod(pair, 6)
        successor = int(state["model_next_state"][s][a])
        terminal = bool(state["model_terminated"][s][a])
        reward = float(state["model_reward"][s][a])
        if operator == "model_transition_repeat":
            before, after = _decode(s), _decode(successor)
            eligible = (a < 4 and not terminal and before[2:] == after[2:] and
                        abs(before[0] - after[0]) + abs(before[1] - after[1]) == 1)
        elif operator == "model_reward_sign":
            eligible = reward < 0
        elif operator in {"model_premature_terminal", "planner_successor_min"}:
            eligible = not terminal
        else:
            eligible = terminal
        if eligible:
            result.append(int(pair))
    return result


def validate_observed_model(state, checkpoint_sha256=None):
    """Check learned observations; never substitute reference values into them."""
    started, cpu = perf_counter(), process_time()
    mismatches = []
    for pair in state["observed_pairs"]:
        s, a = divmod(pair, 6)
        expected = reference_step(s, a)
        actual = {"next_state": state["model_next_state"][s][a],
                  "reward": state["model_reward"][s][a],
                  "terminated": state["model_terminated"][s][a]}
        expected = {key: expected[key] for key in actual}
        if actual != expected:
            mismatches.append({"pair": pair, "state": s, "action": a,
                               "observed_model": actual, "independent_reference": expected})
    return {"source_checkpoint_sha256": checkpoint_sha256,
            "source_model_hashes": {name: digest(state[name]) for name in MODEL_FIELDS},
            "observed_entries_checked": len(state["observed_pairs"]),
            "consistent": not mismatches, "mismatches": mismatches,
            "learned_entries_filled_or_repaired": 0,
            "validation_seconds": perf_counter() - started,
            "validation_cpu_seconds": process_time() - cpu}


def apply_fault(state, operator, pair=None):
    """Clone state, change one declared field or select one planner operation."""
    if operator not in {"clean", "sham", *OPERATORS}:
        raise ValueError(f"Unknown fault operator: {operator}")
    changed = deepcopy(state)
    evidence = {"operator": operator, "site": None, "field": None,
                "before": None, "after": None, "changed_component_entries": 0}
    if operator in {"clean", "sham"}:
        return changed, evidence
    if operator == "planner_successor_min":
        if not eligible_pairs(state, operator):
            raise ValueError("Planner fault requires an observed nonterminal backup")
        evidence.update(field="planner_successor_reduction", before="max", after="min")
        return changed, evidence
    if pair not in eligible_pairs(state, operator):
        raise ValueError("Fault site is outside this operator's eligible observed support")
    s, a = divmod(pair, 6)
    if operator == "model_transition_repeat":
        field, value = "model_next_state", s
    elif operator == "model_reward_sign":
        field, value = "model_reward", -float(state["model_reward"][s][a])
    else:
        field, value = "model_terminated", operator == "model_premature_terminal"
    before = state[field][s][a]
    changed[field][s][a] = value
    # Count actual array differences and compare the remaining full state. This
    # rejects a second corruption before any planning can hide the difference.
    difference_count = sum(int(np.count_nonzero(np.asarray(state[name]) !=
                                                np.asarray(changed[name])))
                           for name in COMPONENT_FIELDS if name != "observed_pairs")
    restored = deepcopy(changed)
    restored[field][s][a] = before
    if difference_count != 1 or restored != state:
        raise RuntimeError("An intervention changed something outside its declared single field")
    evidence.update(site={"pair": int(pair), "state": int(s), "action": int(a)},
                    field=field, before=before, after=value, changed_component_entries=1)
    return changed, evidence


def _target(q, model, s, a, successor_min=False):
    reward = float(model["model_reward"][s][a])
    if model["model_terminated"][s][a]:
        return reward
    successor = int(model["model_next_state"][s][a])
    value = np.min(q[successor]) if successor_min else np.max(q[successor])
    return reward + model["config"]["gamma"] * float(value)


class PlanningExposure:
    """One fixed schedule, with diagnostic counterfactuals at the same current Q."""
    def __init__(self, source, changed, operator, site, schedule, clean_events=None):
        self.source, self.changed = source, changed
        self.operator, self.site, self.schedule = operator, site, schedule
        self.q = np.asarray(changed["q"], dtype=np.float32).copy()
        self.clean_q = np.asarray(source["q"], dtype=np.float32).copy()
        self.clean_events = clean_events
        if clean_events is not None and len(clean_events) != len(schedule):
            raise ValueError("Matched clean planning trace has the wrong length")
        self.completed_updates = 0
        self.counts = {"activated_updates": 0, "local_target_effect_updates": 0,
                       "local_float32_update_effect_updates": 0, "terminal_backups": 0,
                       "max_abs_local_target_difference": 0.0,
                       "first_local_target_effect_update_index": None,
                       "first_q_divergence_update_index": None}
        self.timing = {"planning_seconds": 0.0, "planning_cpu_seconds": 0.0,
                       "diagnostic_seconds": 0.0, "diagnostic_cpu_seconds": 0.0}

    def step(self):
        index = self.completed_updates
        pair = int(self.schedule[index])
        s, a = divmod(pair, 6)
        terminal = bool(self.changed["model_terminated"][s][a])
        active = (self.operator == "planner_successor_min" and not terminal) or (
            self.operator in OPERATORS[:-1] and pair == self.site)
        started, cpu = perf_counter(), process_time()
        before = float(self.q[s, a])
        target = _target(self.q, self.changed, s, a, self.operator == "planner_successor_min")
        alpha = self.changed["config"]["alpha"]
        after = float(np.float32(before + alpha * (target - before)))
        planning_seconds, planning_cpu = perf_counter() - started, process_time() - cpu
        # Compute a correct target on this same Q, before either backup writes.
        # This separates local activation from later clean-mutant propagation.
        diagnostic_started, diagnostic_cpu = perf_counter(), process_time()
        correct_target = _target(self.q, self.source, s, a) if active else None
        difference = target - correct_target if active else None
        correct_after = float(np.float32(before + alpha * (correct_target - before))) if active else None
        diagnostic_seconds = perf_counter() - diagnostic_started
        diagnostic_cpu_seconds = process_time() - diagnostic_cpu
        writing, writing_cpu = perf_counter(), process_time()
        self.q[s, a] = after
        planning_seconds += perf_counter() - writing
        planning_cpu += process_time() - writing_cpu
        diagnostic_started, diagnostic_cpu = perf_counter(), process_time()
        self.counts["activated_updates"] += int(active)
        self.counts["terminal_backups"] += int(terminal)
        if active and difference != 0:
            self.counts["local_target_effect_updates"] += 1
            self.counts["max_abs_local_target_difference"] = max(
                self.counts["max_abs_local_target_difference"], abs(difference))
            if self.counts["first_local_target_effect_update_index"] is None:
                self.counts["first_local_target_effect_update_index"] = index
        self.counts["local_float32_update_effect_updates"] += int(active and after != correct_after)
        if self.clean_events is not None:
            event = self.clean_events[index]
            if event["pair"] != pair or event["execution_index"] != index:
                raise ValueError("Clean and mutant planning schedules disagree")
            self.clean_q[s, a] = event["q_after"]
            if self.counts["first_q_divergence_update_index"] is None and self.q[s, a] != self.clean_q[s, a]:
                self.counts["first_q_divergence_update_index"] = index
        if not np.isfinite(after) or not np.isfinite(target):
            raise FloatingPointError("Planning produced a nonfinite value; retain this invalid condition")
        diagnostic_seconds += perf_counter() - diagnostic_started
        diagnostic_cpu_seconds += process_time() - diagnostic_cpu
        elapsed = {"planning_seconds": planning_seconds, "planning_cpu_seconds": planning_cpu,
                   "diagnostic_seconds": diagnostic_seconds, "diagnostic_cpu_seconds": diagnostic_cpu_seconds}
        for key, value in elapsed.items():
            self.timing[key] += value
        self.completed_updates += 1
        return {"execution_index": index, "pair": pair, "state": s, "action": a,
                "q_before": before, "target": target, "q_after": after,
                "changed_entry_or_branch_read": bool(active), "terminal_backup": terminal,
                "correct_target_at_same_q": correct_target,
                "local_target_difference": difference, "correct_float32_q_after": correct_after,
                **elapsed}

    def state_dict(self):
        return {"q": self.q.tolist(), "completed_updates": self.completed_updates,
                "counts": deepcopy(self.counts), "timing": deepcopy(self.timing)}

    def load_state(self, state):
        q = np.asarray(state["q"], dtype=np.float32)
        completed = state["completed_updates"]
        if (q.shape != (500, 6) or not np.isfinite(q).all() or isinstance(completed, bool) or
                not isinstance(completed, int) or not 0 <= completed <= len(self.schedule)):
            raise ValueError("Invalid planning checkpoint")
        self.q = q.copy()
        self.completed_updates = completed
        if set(state["counts"]) != set(self.counts) or set(state["timing"]) != set(self.timing):
            raise ValueError("Planning checkpoint counters changed")
        self.counts, self.timing = deepcopy(state["counts"]), deepcopy(state["timing"])
        if self.clean_events is not None:
            for event in self.clean_events[:completed]:
                s, a = divmod(event["pair"], 6)
                self.clean_q[s, a] = event["q_after"]

    def full_state(self):
        state = deepcopy(self.changed)
        counts = np.bincount(np.asarray(self.schedule[:self.completed_updates], dtype=int), minlength=3000).reshape(500, 6)
        state["q"] = self.q.tolist()
        state["planning_counts"] = (np.asarray(state["planning_counts"], dtype=np.int64) + counts).tolist()
        state["planning_updates"] += self.completed_updates
        state["planning_terminal_updates"] += self.counts["terminal_backups"]
        return state


def _run_planning(directory, manifest, source, changed, operator, pair, schedule,
                  config, runtime, clean_events=None):
    started, cpu_started = perf_counter(), process_time()
    identity = {"preparation_fingerprint": manifest["fingerprint"],
                "condition_id": directory.name, "record_unit": "planning_backup"}
    journal = BatchJournal(directory / "planning", identity)
    exposure = PlanningExposure(source, changed, operator, pair, schedule, clean_events)
    if journal.last_state is not None:
        exposure.load_state(journal.last_state)
    if exposure.completed_updates != journal.next_index or (journal.complete and journal.next_index != len(schedule)):
        raise ValueError("Planning journal records and saved state disagree")
    invocation_id = uuid.uuid4().hex
    invocation = directory / "invocations" / invocation_id
    write_json(invocation.with_suffix(".started.json"), {"identity": identity, "runtime": runtime,
                                                        "started_at": utc_now()})
    status, error, persistence_seconds = "error", None, 0.0
    before = journal.next_index
    pending = []
    try:
        last_save = perf_counter()
        while exposure.completed_updates < len(schedule):
            pending.append(exposure.step())
            complete = exposure.completed_updates == len(schedule)
            if (len(pending) >= config["planning_checkpoint_every"] or complete or
                    perf_counter() - last_save >= config["planning_checkpoint_seconds"]):
                saving = perf_counter()
                journal.commit(pending, exposure.state_dict(), complete,
                               "planning_exposure_complete" if complete else None,
                               invocation_id, runtime["hardware_id"])
                persistence_seconds += perf_counter() - saving
                pending = []
                last_save = perf_counter()
        if not journal.complete:
            journal.commit([], exposure.state_dict(), True, "empty_planning_exposure",
                           invocation_id, runtime["hardware_id"])
        status = "complete"
        return exposure, journal
    except BaseException as exc:
        status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "error"
        error = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        write_json(invocation.with_suffix(".finished.json"), {
            "identity": identity, "finished_at": utc_now(), "status": status, "error": error,
            "hardware_id": runtime["hardware_id"], "committed_before": before,
            "committed_after": journal.next_index,
            "uncommitted_completed_updates": max(0, exposure.completed_updates - journal.next_index),
            "wall_seconds": perf_counter() - started, "cpu_seconds": process_time() - cpu_started,
            "persistence_seconds": persistence_seconds,
            "timing_complete": status == "complete"})


def _policy_trace_hashes(q, horizon):
    """Real simulator replay for identity controls; no oracle or learned model."""
    q = np.asarray(q, dtype=np.float32)
    env = gym.make("Taxi-v3", max_episode_steps=horizon)
    records = []
    try:
        for initial in _starting_states():
            env.reset(seed=initial)
            env.unwrapped.s = initial
            env.unwrapped.lastaction = None
            state, trace = initial, []
            for _ in range(horizon):
                action = int(np.argmax(q[state]))
                successor, reward, terminated, truncated, _ = env.step(action)
                trace.append([state, action, int(successor), float(reward), bool(terminated), bool(truncated)])
                state = int(successor)
                if terminated or truncated:
                    break
            records.append({"initial_state": initial, "steps": len(trace), "trace_sha256": digest(trace)})
    finally:
        env.close()
    return records


def _inactive_control(directory, source, changed, baseline_traces):
    path = directory / "inactive_control.json"
    q_equal = np.array_equal(np.asarray(source["q"]), np.asarray(changed["q"]))
    policy_equal = np.array_equal(np.argmax(source["q"], axis=1), np.argmax(changed["q"], axis=1))
    if not q_equal or not policy_equal:
        raise RuntimeError("An inactive intervention altered the frozen Q-policy")
    if path.exists():
        result = json.loads(path.read_text())
        if (result["q_sha256"] != digest(changed["q"]) or
                result["baseline_trace_set_sha256"] != digest(baseline_traces) or
                result["trace_set_sha256"] != digest(baseline_traces)):
            raise ValueError("Stored inactive-control evidence does not match this subject")
        return result
    started, cpu = perf_counter(), process_time()
    traces = _policy_trace_hashes(changed["q"], source["config"]["horizon"])
    if traces != baseline_traces:
        raise RuntimeError("Inactive-path policy traces differ from the no-planning clean control")
    result = {"q_equal": True, "all_500_greedy_actions_equal": True, "all_declared_traces_equal": True,
              "starting_states": len(traces), "horizon": source["config"]["horizon"],
              "q_sha256": digest(changed["q"]), "baseline_trace_set_sha256": digest(baseline_traces),
              "trace_set_sha256": digest(traces), "trace_hashes": traces,
              "validation_seconds": perf_counter() - started, "validation_cpu_seconds": process_time() - cpu}
    _save_json(path, result)
    return result


def _diagnostics(exposure, clean_state, initial, final, schedule):
    clean_q = np.asarray(clean_state["q"], dtype=np.float32)
    q = np.asarray(final["q"], dtype=np.float32)
    difference = q.astype(float) - clean_q.astype(float)
    q_changed = bool(np.any(difference != 0))
    changed_states = np.flatnonzero(np.argmax(q, axis=1) != np.argmax(clean_q, axis=1)).tolist()
    initial_domain = set(_starting_states())
    changed_initial = [s for s in changed_states if s in initial_domain]
    active = exposure.counts["activated_updates"] > 0
    local = exposure.counts["local_target_effect_updates"] > 0
    if exposure.operator in {"clean", "sham"}:
        status = exposure.operator
    elif not active:
        status = "not_activated"
    elif not local:
        status = "activated_value_silent"
    elif not q_changed:
        status = "activated_value_effective_final_q_unchanged"
    elif not changed_states:
        status = "Q_changed_policy_unchanged"
    else:
        status = "policy_changed_behavior_unassessed"
    reads = np.bincount(np.asarray(schedule, dtype=int), minlength=3000).reshape(500, 6)
    if exposure.operator == "planner_successor_min":
        activated_entries = int(np.count_nonzero((reads > 0) & ~np.asarray(initial["model_terminated"], dtype=bool)))
    else:
        activated_entries = int(active)
    return {"applied": exposure.operator in OPERATORS, "activated": active,
            "locally_value_effective": local, "q_changed": q_changed,
            "policy_changed": bool(changed_states), "status": status,
            **exposure.counts, "activation_count": exposure.counts["activated_updates"],
            "activated_entries": activated_entries, "planning_updates": len(schedule),
            "q_changed_entries": int(np.count_nonzero(difference)),
            "max_abs_q_difference": float(np.max(np.abs(difference))),
            "policy_changed_states_all_500": changed_states,
            "policy_changed_states_declared_300": changed_initial,
            "policy_comparison_scope": "All 500 encoded states and the 300 declared starts; reachable scope deferred to census",
            "behavioral_effect_assessed": False, "before_hashes": component_hashes(initial),
            "after_hashes": component_hashes(final), "committed_timing": deepcopy(exposure.timing),
            "timing_scope": "Offline preparation only; diagnostic work is separate from planning and tester costs"}


def _validate_inputs(config, paths):
    required = {"assay_id", "training_id", "required_blocks", "expected_training_episodes", "master_seed",
                "sites_per_operator", "planning_multiplier", "planning_checkpoint_every",
                "planning_checkpoint_seconds", "scope"}
    if not required <= set(config):
        raise ValueError(f"Missing preparation settings: {sorted(required - set(config))}")
    for key in ("assay_id", "training_id"):
        if not isinstance(config[key], str) or not re.fullmatch(r"[A-Za-z0-9_-]+", config[key]):
            raise ValueError(f"Invalid {key}")
    for key in ("required_blocks", "expected_training_episodes", "sites_per_operator", "planning_multiplier",
                "planning_checkpoint_every", "planning_checkpoint_seconds"):
        if isinstance(config[key], bool) or not isinstance(config[key], int) or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    seed = config["master_seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("master_seed must be a nonnegative 32-bit integer")
    if config["sites_per_operator"] != 1:
        raise ValueError("This catalogue declares exactly one prespecified site per model operator and block")
    if config["scope"] not in {"production", "software_verification"}:
        raise ValueError("scope must be production or software_verification")
    if config["scope"] == "production" and (config["required_blocks"] != 10 or config["expected_training_episodes"] != 8000):
        raise ValueError("The production design requires ten completed 8,000-episode training blocks")
    if len(paths) != config["required_blocks"] or len(set(paths)) != len(paths):
        raise ValueError("Supply exactly the declared number of distinct, ordered checkpoint paths")


def _catalogue(config, payloads, paths):
    pools = {operator: [eligible_pairs(p["state"], operator) for p in payloads] for operator in OPERATORS}
    common = {operator: sorted(set.intersection(*(set(pool) for pool in block_pools)))
              for operator, block_pools in pools.items()}
    entries = []
    for block, (payload, path) in enumerate(zip(payloads, paths), 1):
        state = payload["state"]
        for operator in OPERATORS:
            pool = pools[operator][block - 1]
            common_pool = common[operator]
            shared = bool(common_pool) and operator != "planner_successor_min"
            seed = stable_seed(config["master_seed"], "fault_site", operator, "common" if shared else block)
            candidates = common_pool if shared else pool
            pair = int(np.random.default_rng(seed).choice(candidates)) if candidates and operator != "planner_successor_min" else None
            entry = {"block": block, "condition_id": f"block_{block:02d}__{operator}",
                     "operator": operator, "operator_version": 1,
                     "catalogue_scope": "study_specific_mechanistic_probes_not_empirical_fault_prevalence",
                     "eligible": bool(pool), "applied": False,
                     "status": "eligible_not_applied" if pool else "ineligible",
                     "ineligible_reason": None if pool else "No observed model entry satisfies this operator's preconditions",
                     "eligible_pair_count": len(pool), "eligible_pairs_sha256": digest(pool),
                     "common_eligible_pair_count": len(common_pool), "common_eligible_pairs_sha256": digest(common_pool),
                     "site_selection_seed": seed if operator != "planner_successor_min" else None,
                     "site_selection": "common_site_across_blocks" if shared else "independent_block_site",
                     "site_pair": pair, "source_checkpoint_path": str(path),
                     "source_checkpoint_sha256": file_hash(path), "training_fingerprint": payload["training_fingerprint"],
                     "training_seed": state["seed"], "source_component_hashes": component_hashes(state),
                     "footprint": "all_scheduled_nonterminal_backups" if operator == "planner_successor_min" else "one_observed_model_field",
                     "matched_clean_id": f"block_{block:02d}__clean"}
            if operator == "planner_successor_min":
                entry["site_selection"] = "all_eligible_nonterminal_backups"
            if pair is not None:
                s, a = divmod(pair, 6)
                reward = state["model_reward"][s][a]
                entry["site_reward_class"] = "illegal_action" if reward == -10 else "ordinary_step" if reward == -1 else "other"
                entry["site_observation_count"] = state["observation_counts"][s][a]
            entries.append(entry)
    return entries


def prepare_conditions(project, config, checkpoint_paths):
    """Create clean and eligible mutants in ordered matched training blocks.

    Re-running this exact configuration resumes immutable planning batches.
    Ineligible and activated-but-silent operators remain in the catalogue.
    The return value contains no behavioral failure or detector claim.
    """
    started, cpu_started = perf_counter(), process_time()
    project = Path(project).resolve()
    paths = [Path(path).resolve() for path in checkpoint_paths]
    _validate_inputs(config, paths)
    root = project / "results/fault_validation/taxi/dynaq" / config["assay_id"] / "conditions"
    original = project / "agents/dynaq/taxi/original"
    guard_original_folder(original, root)
    for path in paths:
        guard_original_folder(path.parent, root)
    published = [p for p in (original / "dynaq_q.npy", original / "dynaq_config.json") if p.exists()]
    if not published or not (original / "dynaq_q.npy").is_file():
        raise FileNotFoundError("Copy the published Q-table before preparing the separately identified fault condition")
    preserved = {path: file_hash(path) for path in [*published, *paths]}
    payloads = [read_checkpoint(path) for path in paths]
    seeds = [p["state"]["seed"] for p in payloads]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Matched training blocks must have distinct training seeds")
    for payload in payloads:
        state = payload["state"]
        if (state["completed_episodes"] != state["config"]["episodes"] or
                state["completed_episodes"] != config["expected_training_episodes"] or
                state["config"]["training_id"] != config["training_id"]):
            raise ValueError("A block is not the declared completed corrected training condition")
        if config["scope"] == "production" and state["config"]["horizon"] != 200:
            raise ValueError("The production Taxi condition has horizon 200")
    runtime = training_runtime()
    definition = {"schema_version": 1, "contract": CONTRACT, "config": deepcopy(config),
                  "config_sha256": digest(config), "python": runtime["python"], "packages": runtime["packages"],
                  "source_hashes": {name: file_hash(Path(__file__).parent / name)
                                    for name in ("fault_conditions.py", "train_dynaq.py", "study_io.py", "taxi_reference.py")},
                  "checkpoints": [{"block": i, "path": str(p), "sha256": preserved[p], "seed": seeds[i - 1]}
                                  for i, p in enumerate(paths, 1)],
                  "published_artifact_hashes": {str(p.relative_to(original)): preserved[p] for p in published},
                  "planning_budget": "planning_multiplier * observed_pairs; uniformly sampled with replacement",
                  "site_selection": "Model preconditions only; common site if possible, otherwise independent block site",
                  "operators": list(OPERATORS), "ineligible_and_silent_operators_retained": True,
                  "no_planning_control_domain": "300 standard Taxi starting states, source training horizon",
                  "model_consistency_validation": "Every observed source tuple must match independent reference_step; no filling or repair",
                  "restart_boundary": "After each committed planning batch; uncommitted work may repeat"}
    manifest = freeze_manifest(root / "preparation_manifest.json", definition)
    source_snapshot = root / "source"
    for name in definition["source_hashes"]:
        write_verified_file(source_snapshot / name, (Path(__file__).parent / name).read_bytes())
        if file_hash(source_snapshot / name) != definition["source_hashes"][name]:
            raise ValueError("A preparation source changed while its snapshot was being saved")
    catalogue = _catalogue(config, payloads, paths)
    _save_json(root / "selection_catalogue.json", catalogue)
    records = []
    invocation = root / "invocations" / uuid.uuid4().hex
    write_json(invocation.with_suffix(".started.json"), {"preparation_fingerprint": manifest["fingerprint"],
                                                        "started_at": utc_now(), "runtime": runtime})
    status, error = "error", None
    try:
        for block, payload in enumerate(payloads, 1):
            validation_path = root / f"block_{block:02d}" / "source_model_validation.json"
            validation = validate_observed_model(payload["state"], preserved[paths[block - 1]])
            if validation_path.exists():
                previous = json.loads(validation_path.read_text())
                timing_keys = {"validation_seconds", "validation_cpu_seconds"}
                if ({k: v for k, v in previous.items() if k not in timing_keys} !=
                        {k: v for k, v in validation.items() if k not in timing_keys}):
                    raise ValueError("Saved learned-model validation evidence changed")
            else:
                _save_json(validation_path, validation)
            if not validation["consistent"]:
                raise ValueError(f"Block {block} learned model disagrees with the independent task reference; see {validation_path}")
        for block, payload in enumerate(payloads, 1):
            source = payload["state"]
            block_root = root / f"block_{block:02d}"
            planning_seed = stable_seed(config["master_seed"], "offline_planning", block)
            pairs = np.asarray(source["observed_pairs"], dtype=np.int16)
            budget = config["planning_multiplier"] * len(pairs)
            rng = np.random.default_rng(planning_seed)
            schedule = pairs[rng.integers(len(pairs), size=budget)] if budget else np.array([], dtype=np.int16)
            _save_array(block_root / "planning_schedule.npy", schedule)
            _save_array(block_root / "planning_read_counts.npy", np.bincount(schedule.astype(int), minlength=3000).reshape(500, 6))
            schedule_info = {"seed": planning_seed, "planned_updates": budget,
                             "observed_pairs": len(pairs), "sha256": file_hash(block_root / "planning_schedule.npy"),
                             "path": str(block_root / "planning_schedule.npy"),
                             "rng_state_after_generation": rng.bit_generator.state}
            _save_json(block_root / "planning_schedule.json", schedule_info)
            baseline_path = block_root / "clean_no_planning_trace_hashes.json"
            if baseline_path.exists():
                baseline_record = json.loads(baseline_path.read_text())
                if baseline_record["q_sha256"] != digest(source["q"]):
                    raise ValueError("No-planning baseline Q identity changed")
                baseline_traces = baseline_record["trace_hashes"]
            else:
                trace_start, trace_cpu = perf_counter(), process_time()
                baseline_traces = _policy_trace_hashes(source["q"], source["config"]["horizon"])
                _save_json(baseline_path, {"q_sha256": digest(source["q"]), "trace_hashes": baseline_traces,
                                          "validation_seconds": perf_counter() - trace_start,
                                          "validation_cpu_seconds": process_time() - trace_cpu})
            block_entries = [entry for entry in catalogue if entry["block"] == block]
            clean_id = f"block_{block:02d}__clean"
            planned = [("clean", None, None), ("sham", None, None)] + [
                (e["operator"], e["site_pair"], e) for e in block_entries if e["eligible"]]
            clean_state, clean_events, sham_evidence = None, None, None
            for operator, pair, entry in planned:
                condition_id = f"block_{block:02d}__{operator}"
                directory = block_root / condition_id
                changed, intervention = apply_fault(source, operator, pair)
                metadata = {"preparation_fingerprint": manifest["fingerprint"], "block": block,
                            "condition_id": condition_id, "source_checkpoint_sha256": preserved[paths[block - 1]],
                            "source_training_fingerprint": payload["training_fingerprint"],
                            "intervention": intervention, "planning_schedule": schedule_info,
                            "training_rng_streams_consumed_by_exposure": False}
                _save_json(directory / "intervention.json", intervention)
                _save_state(directory / "before_planning.json.gz", changed, {**metadata, "stage": "before_planning"})
                inactive = _inactive_control(directory, source, changed, baseline_traces)
                exposure, journal = _run_planning(directory, manifest, source, changed, operator, pair,
                                                 schedule, config, runtime, clean_events)
                final = exposure.full_state()
                if operator == "clean":
                    clean_state, clean_events = final, journal.events()
                diagnostics = _diagnostics(exposure, clean_state, changed, final, schedule)
                diagnostics["inactive_control"] = inactive
                diagnostics["planning_schedule"] = schedule_info
                diagnostics["last_planning_batch_sha256"] = journal.previous_hash
                diagnostics["full_before_checkpoint_path"] = str(directory / "before_planning.json.gz")
                if operator == "sham":
                    if final != clean_state or changed != source:
                        raise RuntimeError("Sham copying/dispatch changed a component or planning result")
                    sham_evidence = {"all_before_components_equal": True, "all_after_components_equal": True,
                                     "condition_id": condition_id, "checkpoint_path": str(directory / "after_planning.json.gz")}
                    _save_json(block_root / "sham_control.json", sham_evidence)
                _save_state(directory / "after_planning.json.gz", final, {
                    **metadata, "stage": "after_planning", "completed_planning_updates": exposure.completed_updates,
                    "last_planning_batch_sha256": journal.previous_hash})
                _save_array(directory / "q.npy", np.asarray(final["q"], dtype=np.float32))
                _save_json(directory / "diagnostics.json", diagnostics)
                if operator != "sham":
                    record = {"block": block, "condition_id": condition_id, "operator": operator,
                              "q_path": str(directory / "q.npy"), "checkpoint_path": str(directory / "after_planning.json.gz"),
                              "diagnostics": diagnostics, "matched_clean_id": clean_id,
                              "source_checkpoint_path": str(paths[block - 1]),
                              "q_sha256": file_hash(directory / "q.npy"),
                              "checkpoint_sha256": file_hash(directory / "after_planning.json.gz"),
                              "training_seed": source["seed"], "preparation_fingerprint": manifest["fingerprint"]}
                    records.append(record)
                    if entry is not None:
                        entry.update(applied=True, status=diagnostics["status"], intervention=intervention,
                                     diagnostics=diagnostics, q_path=record["q_path"], checkpoint_path=record["checkpoint_path"])
            if sham_evidence is None:
                raise RuntimeError("Missing sham planning control")
            for record in records:
                if record["block"] == block:
                    record["sham_control"] = sham_evidence
            print(f"Fault preparation block {block:02d}: clean, sham and {sum(e['eligible'] for e in block_entries)} eligible operators saved", flush=True)
        _save_json(root / "fault_catalogue.json", catalogue)
        _save_json(root / "condition_records.json", records)
        status = "complete"
        return {"conditions": records, "catalogue": catalogue, "root": str(root)}
    except BaseException as exc:
        status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "error"
        error = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        write_json(invocation.with_suffix(".finished.json"), {
            "preparation_fingerprint": manifest["fingerprint"], "status": status, "error": error,
            "finished_at": utc_now(), "wall_seconds": perf_counter() - started,
            "cpu_seconds": process_time() - cpu_started, "timing_complete": status == "complete",
            "cost_scope": "Offline condition preparation and validation, outside each framework budget"})
        if any(not path.exists() or file_hash(path) != expected for path, expected in preserved.items()):
            raise RuntimeError("A preserved source checkpoint changed during condition preparation")
