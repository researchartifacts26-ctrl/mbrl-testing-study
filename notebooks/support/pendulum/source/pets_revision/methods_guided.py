"""Source-checked guided testing engines for the PETS-style Pendulum subject.

The names identify methods, not claims of unmodified replication.  In particular,
PETS has neither a learned Q head nor an actor loss: STARLA uses the explicitly
identified CEM-candidate-value adaptation, and NR-RL does not invent actor-loss
gradients.  See docs/evidence_guided.md for source sections and scientific limits.

All physical executions go through MethodContext.  Search state is checkpointed
after feedback; fits are immutable, identity-keyed assets.  None of these modules
loads or changes the historical checkpoint or starts unbounded subject training.
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
from typing import Any

import numpy as np


DEFAULTS = {
    "QD-Testing": {
        "variant": "MAP_Elites_Pendulum_physical_starts_fixed_controller_draws",
        "initialization": 50, "bins": [20, 20],
        "mutation_std": [0.15, 0.1],
        "descriptor": "mean_abs_wrapped_angle__mean_abs_angular_velocity",
    },
    "NR-RL": {
        "variant": "continuous_channels_native_black_box_and_myopic_reward_MAS",
        "strengths": [0.05, 0.10, 0.15, 0.20, 0.25, 0.50, 1.0, 2.0],
        "cases_per_profile": 3, "include_mas": True, "mas_iterations": 25,
        "mas_step_fraction": 0.1,
    },
    "DLBT": {
        "variant": "IOAlergia_continuous_action_abstraction_cost_monitor",
        "learning_executions": 64, "alergia_epsilon": 0.05,
        "setup_limit": 40, "alpha": 0.05, "angle_bins": 12,
        "velocity_bins": 8, "action_grid": [-2, -1.5, -1, -.5, 0, .5, 1, 1.5, 2],
        "targets": ["positive_mid_angle", "negative_mid_angle", "upright_fast", "inverted"],
    },
    "Indago": {
        "variant": "hc_saliency_Pendulum_genuine_training_data",
        "provenance_mode": "historical_training", "filter_fraction": 0.3,
        "hidden_units": 32, "epochs": 100, "batch_size": 32,
        "learning_rate": 0.0003, "validation_fraction": 0.2,
        "test_fraction": 0.1, "search_iterations": 25, "neighborhood_size": 10,
        "mutation_scale": [0.1, 0.1], "auto_regressor_when_rare": True,
        "minimum_class_count": 2, "fit_checkpoint_epochs": 25,
    },
    "STARLA": {
        "variant": "CEM_value_abstraction_RF_MOSA_strict_physical_replay",
        "initial_population": 64, "population_size": 32, "generations": 30,
        "abstraction_level": 25.0, "forest_trees": 100,
        "crossover_probability": 0.75, "tournament_size": 4,
        "crossover_attempts": 50, "archive_replay_reserve": 50,
        "fault_probability_threshold": 0.95,
        "mutation_std": [0.05, 0.05], "action_tolerance": 1e-5,
        "state_tolerance": 1e-6,
    },
    "SBF": {
        "variant": "DFS_backtracking_and_fuzz_Pendulum_cost_monitor",
        "root_physical": [0.1, 0.0], "dfs_fraction": 0.35,
        "boundary_fraction": 0.15, "fuzz_fraction": 0.35,
        "action_grid": [-2, -1.5, -1, -.5, 0, .5, 1, 1.5, 2],
        "boundary_interval": 1, "action_coverage_k": 1,
        "fuzz_population": 10, "fuzz_generations": 20,
        "crossover_probability": 0.25, "mutation_stop_probability": 0.2,
        "mutation_effect_size": 15, "max_mutation_operations": 100,
        "coverage_weight": 2.0, "positive_reward_weight": 1.5,
        "negative_reward_weight": 1.0, "performance_prefixes": [0, 20, 50, 100],
    },
}


def _settings(ctx):
    result = copy.deepcopy(DEFAULTS[ctx.framework])
    result.update(ctx.config or {})
    return result


def _plain(value):
    if isinstance(value, np.ndarray):
        return [_plain(x) for x in value.tolist()]
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _digest(value):
    return hashlib.sha256(json.dumps(_plain(value), sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _seed(value):
    return int(_digest(value)[:8], 16)


def _wrap(theta):
    return float((float(theta) + math.pi) % (2 * math.pi) - math.pi)


def _physical_key(physical):
    # Exact float identities are not silently rounded into root-fault identities.
    return tuple(float(x).hex() for x in physical)


def _mutate_start(start, rng, std):
    out = dict(start)
    out["theta"] = _wrap(out["theta"] + rng.normal(0, float(std[0])))
    out["omega"] = float(np.clip(out["omega"] + rng.normal(0, float(std[1])), -1, 1))
    out["elapsed_steps"] = 0
    return out


def _compact(record):
    keys = ("episode_id", "trace_id", "input_id", "start", "return", "failure", "steps",
            "observations", "physical_states", "actions", "rewards", "planner_diagnostics",
            "hook_diagnostics", "proposed_actions", "observed_observations", "role")
    return _plain({k: record[k] for k in keys if k in record})


def _decision(ctx, claim, unit, verdict, evidence, **extra):
    item = {"framework": ctx.framework, "claim": claim, "unit": unit,
            "verdict": verdict, "truth": None,
            "truth_reason": "No independent truth for this native claim has been supplied",
            "evidence_ids": list(evidence), **extra}
    ctx.decision(_plain(item))
    return item


def _blocked(ctx, category, reason, **extra):
    summary = {"framework": ctx.framework, "status": category, "reason": reason, **extra}
    ctx.note(_plain(summary))
    return summary


def _progress(ctx, state, **counters):
    ctx.checkpoint(_plain(state))
    ctx.heartbeat(**counters)


def behaviour_descriptor(record):
    states = np.asarray(record["physical_states"], dtype=float)
    if len(states) < 2:
        raise ValueError("A behaviour descriptor needs an executed trajectory")
    angles = (states[:, 0] + np.pi) % (2 * np.pi) - np.pi
    return [float(np.mean(np.abs(angles))), float(np.mean(np.abs(states[:, 1])))]


def descriptor_cell(descriptor, bins):
    values = np.asarray(descriptor, float) / np.asarray([math.pi, 8.0])
    indices = np.minimum(np.asarray(bins) - 1,
                         np.maximum(0, np.floor(values * np.asarray(bins)).astype(int)))
    return ":".join(str(int(i)) for i in indices)


def run_qd_testing(ctx):
    """MAP-Elites: behaviour-grid local competition, not input-space novelty."""
    cfg = _settings(ctx)
    if not 0 < int(cfg["initialization"]) < ctx.cap:
        raise ValueError("QD initialization must leave a positive guided-search budget")
    state = ctx.load_state() or {"index": 0, "archive": {}, "all_failures": [],
                                 "search_updates": 0, "initialization_updates": 0}
    if "fixed_draws" not in state:
        state["fixed_draws"] = {"env_seed": _seed([ctx.identity, "qd_environment"]),
                                "planner_seed": _seed([ctx.identity, "qd_controller"])}
    for index in range(int(state["index"]), int(ctx.cap)):
        initial = index < int(cfg["initialization"]) or not state["archive"]
        if initial:
            start = ctx.sample_start()
            parent = None
        else:
            keys = sorted(state["archive"])
            parent = keys[int(ctx.rng.integers(len(keys)))]
            start = _mutate_start(state["archive"][parent]["start"], ctx.rng, cfg["mutation_std"])
        # The source assumes deterministic evaluations. Fix the complete planner
        # stream per trial, rather than describing a stochastic CEM controller as
        # deterministic or changing its candidate sampling.
        start.update(state["fixed_draws"])
        record = ctx.execute(start, key=f"qd/{index:04d}",
                             role="initialization" if initial else "search",
                             metadata={"variant": cfg["variant"], "parent_cell": parent,
                                       "controller_randomness": "fixed_common_draw_stream_per_tester_rep"})
        descriptor = behaviour_descriptor(record)
        cell = descriptor_cell(descriptor, cfg["bins"])
        current = state["archive"].get(cell)
        inserted = current is None or float(record["return"]) < float(current["return"])
        if inserted:
            state["archive"][cell] = {"start": _plain(start), "return": float(record["return"]),
                "failure": bool(record["failure"]), "descriptor": descriptor,
                "episode_id": record["episode_id"], "input_id": record["input_id"]}
            state["initialization_updates" if initial else "search_updates"] += 1
        if record["failure"]:
            state["all_failures"].append(record["episode_id"])
        state["index"] = index + 1
        _progress(ctx, state, phase="map_elites", episode=index + 1,
                  archive_cells=len(state["archive"]), guidance_updates=state["search_updates"])
    elites = list(state["archive"].values())
    result = {"framework": "QD-Testing", "status": "complete", "variant": cfg["variant"],
        "executions": state["index"], "initialization_executions": cfg["initialization"],
        "guided_executions": state["index"] - cfg["initialization"],
        "archive_cells": len(elites), "archive_failures": sum(e["failure"] for e in elites),
        "archive": state["archive"], "descriptor": cfg["descriptor"], "bins": cfg["bins"],
        "archive_capacity": int(np.prod(cfg["bins"])), "fixed_draws": state["fixed_draws"],
        "distinct_root_faults": None, "distinct_root_faults_reason": "Behaviour bins are not a fault catalogue"}
    _decision(ctx, "executed_fault_revealing_archive_elites", "MAP_Elites_archive", "measured",
              [e["episode_id"] for e in elites], native_alarm=None,
              archive_coverage=len(elites) / int(np.prod(cfg["bins"])),
              truth_reason="Task verdicts remain trace-validated; behaviour coverage is a declared descriptive metric")
    return result


def nr_profiles(cfg):
    for channel, strength in itertools.product(("observation", "action"), cfg["strengths"]):
        yield {"kind": "nr_rl", "channel": channel, "magnitude": "random",
               "direction": None, "strength": float(strength)}
        for magnitude, direction in itertools.product(
                ("value", "space"), ("same", "flip", "random", "random_individually")):
            yield {"kind": "nr_rl", "channel": channel, "magnitude": magnitude,
                   "direction": direction, "strength": float(strength)}
    if cfg.get("include_mas", True):
        for strength in cfg["strengths"]:
            yield {"kind": "nr_mas", "channel": "action", "strength": float(strength),
                   "iterations": int(cfg["mas_iterations"]),
                   "step_fraction": float(cfg["mas_step_fraction"])}


def perturb_numeric(values, spec, rng, widths):
    """Section 3.2's additive profiles, using actual channel-domain widths."""
    values, widths = np.asarray(values, float), np.asarray(widths, float)
    epsilon = float(spec["strength"])
    if not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError("Attack strength must be finite and nonnegative")
    if spec["magnitude"] == "random":
        return values + rng.uniform(-epsilon, epsilon, values.shape)
    direction = spec["direction"]
    if direction in ("same", "flip"):
        signs = np.sign(values) * (1 if direction == "same" else -1)
    elif direction in ("random", "random_individually"):
        size = values.shape if direction == "random_individually" else None
        signs = rng.choice([-1.0, 1.0], size=size)
    else:
        raise ValueError("Unknown NR-RL perturbation direction")
    magnitude = np.abs(values) if spec["magnitude"] == "value" else widths
    return values + epsilon * magnitude * signs


class EpisodeHook:
    """Private episode hook; no mutable state is shared between executions."""
    def __init__(self, spec, horizon=200):
        self.spec = copy.deepcopy(spec)
        self.horizon = int(horizon)
        self.diagnostics = []
        self.sent = None
        self.cumulative_cost = 0.0
        self.target_step = None
        self.setup_failed = False
        self.model_state = None
        self.last_symbol = None
        self.previous_step = -1
        self.nodes = {n["id"]: n for n in self.spec["model"]["states"]} if self.spec["kind"] == "dlbt" else None

    def observe(self, obs, physical, step, rng):
        observed = np.asarray(obs, dtype=np.float32).copy()
        if self.spec["kind"] == "nr_rl" and self.spec["channel"] == "observation":
            # Sensor values are deliberately not projected onto the physical
            # cosine/sine manifold. They are recorded as SENSOR corruption,
            # never as new physical starts. Clipping uses actual observation bounds.
            observed = perturb_numeric(observed, self.spec, rng, [2, 2, 16])
            observed = np.clip(observed, [-1, -1, -8], [1, 1, 8]).astype(np.float32)
        self.sent = observed.copy()
        return observed

    def act(self, action, obs, physical, step, rng):
        proposed = np.asarray(action, dtype=np.float32).reshape(1)
        selected = proposed.copy()
        kind = self.spec["kind"]
        detail = {"step": int(step), "kind": kind, "phase": "policy"}
        if kind == "nr_rl" and self.spec["channel"] == "action":
            selected = np.clip(perturb_numeric(proposed, self.spec, rng, [4]), -2, 2).astype(np.float32)
        elif kind == "nr_mas":
            # The exact Pendulum reward is available. MAS may differentiate it
            # directly (NR-RL §3.3); this does not invent an actor or critic loss.
            center = proposed.astype(float)
            radius = 4.0 * float(self.spec["strength"])
            step_size = radius * float(self.spec["step_fraction"])
            selected = center.copy()
            for _ in range(int(self.spec["iterations"])):
                reward_gradient = -0.002 * selected
                selected -= step_size * np.sign(reward_gradient)
                selected = np.clip(selected, np.maximum(-2, center - radius),
                                   np.minimum(2, center + radius))
            selected = selected.astype(np.float32)
            detail["objective"] = "exact_immediate_Pendulum_reward"
            detail["gradient_at_center"] = (-0.002 * center).tolist()
        elif kind == "dlbt":
            selected, dlbt_detail = self._dlbt_action(proposed, physical, step)
            detail.update(dlbt_detail)
        elif kind == "sbf_dfs":
            prefix = self.spec.get("prefix", [])
            if step < len(prefix):
                selected = np.asarray([prefix[step]], dtype=np.float32)
            else:
                selected = np.asarray([sbf_action_order(physical, self.spec["action_grid"])[0]], np.float32)
            detail["phase"] = "tester_control"
        else:
            if kind not in ("nr_rl", "nr_mas", "dlbt", "sbf_dfs"):
                raise ValueError(f"Unknown guided episode hook: {kind}")
        detail["proposed_action"] = proposed.tolist()
        detail["executed_action"] = selected.tolist()
        detail["changed_action"] = bool(not np.array_equal(proposed, selected))
        physical_obs = np.asarray([math.cos(physical[0]), math.sin(physical[0]), physical[1]])
        detail["changed_observation"] = bool(self.sent is not None and
                                             not np.allclose(self.sent, physical_obs, atol=1e-7, rtol=0))
        self.diagnostics.append(_plain(detail))
        self.previous_step = int(step)
        return selected

    def _dlbt_action(self, proposed, physical, step):
        spec = self.spec
        model = spec["model"]
        nodes = self.nodes
        if self.target_step is None and not self.setup_failed:
            if self.cumulative_cost >= 300.:
                self.setup_failed = True
            elif dlbt_target(physical, spec["target"]):
                self.target_step = int(step)
            elif step >= int(spec["setup_limit"]):
                self.setup_failed = True
        if self.target_step is not None or self.setup_failed:
            before = self.cumulative_cost
            self.cumulative_cost += _wrap(physical[0]) ** 2 + .1 * float(physical[1]) ** 2 + .001 * float(proposed[0]) ** 2
            return proposed, {"phase": "policy", "target_reached_step": self.target_step,
                "setup_limit_exhausted": bool(self.setup_failed and step >= int(spec["setup_limit"])),
                "setup_inconclusive": self.setup_failed, "abstract_state": self.model_state,
                "abstract_action": None, "cumulative_cost_before": before,
                "steering_policy_available": None}
        label = dlbt_observation(physical, self.cumulative_cost, step,
                                 spec["angle_bins"], spec["velocity_bins"])
        if self.model_state is None:
            root = nodes[model["initial"]]
            candidates = [e["target"] for e in root["transitions"].get("reset", [])
                          if nodes[e["target"]]["output"] == label]
            self.model_state = candidates[0] if candidates else _nearest_model_state(
                nodes, label, spec["angle_bins"], spec["velocity_bins"])
        elif self.last_symbol is not None:
            candidates = [e["target"] for e in nodes[self.model_state]["transitions"].get(str(self.last_symbol), [])
                          if nodes[e["target"]]["output"] == label]
            self.model_state = candidates[0] if candidates else _nearest_model_state(
                nodes, label, spec["angle_bins"], spec["velocity_bins"])
        setup = self.target_step is None and step < int(spec["setup_limit"])
        action = proposed
        symbol = None
        if setup:
            row = spec["policy"].get(self.model_state, {})
            # Finite-horizon steering is indexed by remaining setup steps.
            symbol = row.get(str(int(spec["setup_limit"]) - int(step)))
            if symbol is not None:
                action = np.asarray([spec["action_grid"][int(symbol)]], dtype=np.float32)
        self.last_symbol = int(np.argmin(np.abs(np.asarray(spec["action_grid"]) - float(action[0]))))
        before = self.cumulative_cost
        self.cumulative_cost += _wrap(physical[0]) ** 2 + 0.1 * float(physical[1]) ** 2 + .001 * float(action[0]) ** 2
        return action, {"phase": "setup" if setup else "policy",
            "target_reached_step": self.target_step, "setup_limit_exhausted": bool(self.target_step is None and not setup),
            "abstract_state": self.model_state, "abstract_action": self.last_symbol,
            "cumulative_cost_before": before,
            "steering_policy_available": symbol is not None if setup else None}


def build_episode_hook(spec, horizon=200):
    return EpisodeHook(spec, horizon)


def run_nr_rl(ctx):
    cfg = _settings(ctx)
    profiles = list(nr_profiles(cfg))
    cases = int(cfg["cases_per_profile"])
    required = cases * (len(profiles) + 1)
    if cases < 1 or required > ctx.cap:
        raise ValueError(f"NR-RL's declared grid needs {required} physical executions; cap is {ctx.cap}. Freeze a new grid explicitly.")
    state = ctx.load_state() or {"starts": [ctx.sample_start() for _ in range(cases)],
                                "controls": [], "profiles": [], "profile_index": 0,
                                "current_attacks": []}
    for index in range(len(state["controls"]), cases):
        record = ctx.execute(state["starts"][index], key=f"nr/control/{index}", role="robustness_control")
        state["controls"].append(_compact(record))
        _progress(ctx, state, phase="robustness_control", episode=index + 1)
    for profile_index in range(int(state["profile_index"]), len(profiles)):
        attack = profiles[profile_index]
        for index in range(len(state["current_attacks"]), cases):
            start = dict(state["starts"][index])
            start["hook_seed"] = _seed([ctx.identity, "nr", profile_index, index])
            record = ctx.execute(start, key=f"nr/profile/{profile_index}/{index}",
                role="sensor_corruption" if attack["channel"] == "observation" else "actuator_perturbation",
                hook_spec=attack, metadata={"attack": attack, "control_episode_id": state["controls"][index]["episode_id"],
                    "matched_randomness": "identical_initial_state_and_planner_draw_stream; separate_hook_stream",
                    "not_MBRL_component_fault": True})
            state["current_attacks"].append(_compact(record))
            _progress(ctx, state, phase="robustness_attack", profile=profile_index + 1, case=index + 1)
        controls, attacked = state["controls"], state["current_attacks"]
        clean = np.asarray([r["return"] for r in controls], float)
        altered = np.asarray([r["return"] for r in attacked], float)
        differences = altered - clean
        control_mean = float(clean.mean())
        summary = {"profile": attack, "cases": cases, "mean_return_difference": float(differences.mean()),
            "paired_return_differences": differences.tolist(),
            "source_signed_relative_percent": float(100 * (altered.mean() - clean.mean()) / control_mean) if control_mean else None,
            "signed_relative_percent_interpretation": "Negative Pendulum denominator reverses the usual degradation sign",
            "relative_change_absolute_denominator_percent": float(100 * differences.mean() / abs(control_mean)) if control_mean else None,
            "controls_shared_across_profiles": True,
            "changed_observation_steps": sum(bool(d.get("changed_observation")) for r in attacked for d in r.get("hook_diagnostics", [])),
            "changed_action_steps": sum(bool(d.get("changed_action")) for r in attacked for d in r.get("hook_diagnostics", []))}
        _decision(ctx, "performance_under_declared_channel_perturbation", "paired_robustness_profile", "measured",
                  [r["episode_id"] for r in controls + attacked], native_alarm=None,
                  false_positive_rate_applicable=False, **summary)
        state["profiles"].append(summary)
        state["profile_index"], state["current_attacks"] = profile_index + 1, []
        _progress(ctx, state, phase="robustness_profile_complete", profile=profile_index + 1)
    return {"framework": "NR-RL", "status": "complete", "variant": cfg["variant"],
        "physical_executions": required, "unused_budget": ctx.cap - required,
        "profiles": state["profiles"], "operator_ineligible": {
            "FGSM_actor_loss": "Saved deterministic dynamics ensemble plus CEM has no actor loss",
            "PGD_actor_loss": "Saved deterministic dynamics ensemble plus CEM has no actor loss"},
        "MAS_scope": "Exact immediate reward gradient, not a surrogate actor or Q gradient"}


def dlbt_observation(physical, cost, step, angle_bins=12, velocity_bins=8):
    if cost >= 300.0:
        return "unsafe"
    if step >= 200:
        return "goal"
    angle = _wrap(physical[0])
    a = min(angle_bins - 1, int((angle + math.pi) / (2 * math.pi) * angle_bins))
    v = min(velocity_bins - 1, max(0, int((float(physical[1]) + 8) / 16 * velocity_bins)))
    return f"state:{a}:{v}:{int(step) // 50}:{min(5, int(cost // 50))}"


def _decode_dlbt(label, angle_bins=12, velocity_bins=8):
    if not str(label).startswith("state:"):
        return None
    a, v, t, cost = map(int, label.split(":")[1:])
    return [((a + .5) / angle_bins * 2 * math.pi - math.pi),
            ((v + .5) / velocity_bins * 16 - 8), t, cost]


def dlbt_target(physical, target):
    theta, omega = _wrap(physical[0]), float(physical[1])
    if target == "positive_mid_angle":
        return math.pi / 3 <= theta < 2 * math.pi / 3
    if target == "negative_mid_angle":
        return -2 * math.pi / 3 <= theta < -math.pi / 3
    if target == "upright_fast":
        return abs(theta) < math.pi / 6 and abs(omega) >= 2
    if target == "inverted":
        return abs(theta) >= 5 * math.pi / 6
    raise ValueError(f"Unknown predeclared DLBT target {target}")


def _nearest_model_state(nodes, label, angle_bins=12, velocity_bins=8):
    wanted = _decode_dlbt(label, angle_bins, velocity_bins)
    if wanted is None:
        candidates = [key for key, node in nodes.items() if node["output"] == label]
        if not candidates:
            raise ValueError(f"Learned DLBT model has no {label} state")
        return sorted(candidates)[0]
    choices = []
    for key, node in nodes.items():
        point = _decode_dlbt(node["output"], angle_bins, velocity_bins)
        if point is not None:
            distance = ((_wrap(point[0] - wanted[0]) / math.pi) ** 2 +
                        ((point[1] - wanted[1]) / 8) ** 2 +
                        ((point[2] - wanted[2]) / 4) ** 2 +
                        ((point[3] - wanted[3]) / 6) ** 2)
            choices.append((distance, str(key)))
    if not choices:
        raise ValueError("Learned DLBT model has no nonterminal state")
    return min(choices)[1]


def learn_ioalergia(records, cfg):
    """Actual IOAlergia, not a transition-count table relabeled as learning."""
    from aalpy.learning_algs import run_Alergia
    import importlib.metadata

    grid = np.asarray(cfg["action_grid"], float)
    traces, errors = [], []
    for record in records:
        physical, actions = np.asarray(record["physical_states"]), np.asarray(record["actions"])
        trace = ["initial", ("reset", dlbt_observation(physical[0], 0., 0,
                                                       cfg["angle_bins"], cfg["velocity_bins"]))]
        cost = 0.0
        for step, (action, reward) in enumerate(zip(actions, record["rewards"])):
            symbol = int(np.argmin(np.abs(grid - float(action[0]))))
            errors.append(abs(grid[symbol] - float(action[0])))
            cost -= float(reward)
            label = dlbt_observation(physical[step + 1], cost, step + 1,
                                      cfg["angle_bins"], cfg["velocity_bins"])
            trace.append((symbol, label))
            # The monitor becomes absorbing in the *learned abstraction*.
            # The physical episode has already run its full declared horizon.
            if label in ("unsafe", "goal"):
                break
        traces.append(trace)
    learned = run_Alergia(traces, "mdp", eps=float(cfg["alergia_epsilon"]), print_info=False)
    nodes = []
    for node in learned.states:
        transitions = {}
        for action, successors in node.transitions.items():
            transitions[str(action)] = [{"target": str(next_node.state_id), "probability": float(probability)}
                                         for next_node, probability in successors]
            if not np.isclose(sum(x["probability"] for x in transitions[str(action)]), 1.):
                raise ValueError("IOAlergia learned an invalid transition distribution")
        nodes.append({"id": str(node.state_id), "output": node.output, "transitions": transitions})
    return {"initial": str(learned.initial_state.state_id), "states": nodes,
        "learner": "AALpy.run_Alergia(automaton_type='mdp')", "aalpy_version": importlib.metadata.version("aalpy"),
        "projection_mean_absolute_error": float(np.mean(errors)),
        "projection_max_absolute_error": float(np.max(errors)),
        "projected_action_count": len(errors), "physical_actions_changed_during_learning": False,
        "training_episode_ids": [r["episode_id"] for r in records]}


def dlbt_reachability(model, target, cfg):
    """Finite-horizon maximum reachability, retaining stochastic successors."""
    nodes = model["states"]
    indices = {n["id"]: i for i, n in enumerate(nodes)}
    goal = np.asarray([bool((point := _decode_dlbt(n["output"], cfg["angle_bins"], cfg["velocity_bins"]))
                                is not None and dlbt_target(point, target)) for n in nodes])
    values = goal.astype(float)
    policy = {n["id"]: {} for n in nodes}
    for remaining in range(1, int(cfg["setup_limit"]) + 1):
        new_values = goal.astype(float)
        for index, node in enumerate(nodes):
            if goal[index] or node["output"] in ("unsafe", "goal"):
                continue
            scored = []
            for action, edges in node["transitions"].items():
                if action == "reset":
                    continue
                probability = sum(edge["probability"] * values[indices[edge["target"]]] for edge in edges)
                scored.append((float(probability), -int(action)))
            if scored:
                probability, negative_action = max(scored)
                new_values[index] = probability
                policy[node["id"]][str(remaining)] = -negative_action
        values = new_values
    return {"policy": policy, "maximum_reachability": {n["id"]: float(values[i]) for i, n in enumerate(nodes)},
            "target_present_in_model": bool(goal.any()), "setup_horizon": cfg["setup_limit"]}


def dlbt_trial_verdict(record):
    diagnostics = record.get("hook_diagnostics", [])
    reached = [d["target_reached_step"] for d in diagnostics if d.get("target_reached_step") is not None]
    if not reached:
        return "inconclusive", "coverage_target_not_reached"
    step = int(min(reached))
    rewards = np.asarray(record["rewards"], float)
    if -float(rewards[:step].sum()) >= 300.0:
        return "inconclusive", "cost_monitor_violated_before_policy_handoff"
    if len(rewards) != 200:
        return "inconclusive", "incomplete_full_horizon_execution"
    return ("fail", "monitor_crossed_after_handoff") if rewards.sum() <= -300 else ("pass", "monitor_not_crossed")


def identical_controller_law(left, right):
    if left.model_id == right.model_id and left.controller_id == right.controller_id:
        return True
    # Clean/sham metadata may intentionally produce different provenance IDs.
    # Equal immutable model object, numerical controller, preprocessing and an
    # identity-only condition establish this null without inferring equality
    # from a small collection of successful or matching episodes.
    left_kind = getattr(left, "condition", {}).get("kind")
    right_kind = getattr(right, "condition", {}).get("kind")
    return bool(left_kind in ("clean", "sham") and right_kind in ("clean", "sham")
        and getattr(left, "model", None) is not None and left.model is getattr(right, "model", None)
        and getattr(left, "cfg", None) == getattr(right, "cfg", None)
        and getattr(left, "normalization", None) == getattr(right, "normalization", None)
        and getattr(left, "backend", None) == getattr(right, "backend", None)
        and getattr(left, "dtype", None) == getattr(right, "dtype", None))


def run_dlbt(ctx):
    from scipy.stats import fisher_exact

    cfg = _settings(ctx)
    n_learning = int(cfg["learning_executions"])
    targets = cfg["targets"]
    pairs_per_target = (ctx.cap - n_learning) // (2 * len(targets))
    if n_learning < 2 or pairs_per_target < 1:
        raise ValueError("DLBT needs both automata-learning traces and a meaningful differential test phase")
    state = ctx.load_state() or {"learning": [], "target_index": 0, "results": [],
                                "current": {"pair": 0, "arm": 0, "counts": [[0, 0, 0], [0, 0, 0]],
                                            "evidence": [], "looks": []}}
    for index in range(len(state["learning"]), n_learning):
        arm = index % 2
        record = ctx.execute(ctx.sample_start(), role="automata_learning", key=f"dlbt/learn/{index}",
            subject=ctx.subject if arm == 0 else ctx.clean_subject,
            metadata={"arm": arm, "source": "policy_execution_for_IOAlergia", "subject_actions_projected": False})
        state["learning"].append({"episode_id": record["episode_id"],
                                  "pointer": ctx.save_blob(f"dlbt/learning/{index}", _compact(record))})
        _progress(ctx, state, phase="automata_learning_data", episode=index + 1)
    fit_key = {"episodes": [r["episode_id"] for r in state["learning"]],
               "config": {k: cfg[k] for k in ("alergia_epsilon", "angle_bins", "velocity_bins", "action_grid")}}
    model = ctx.cached_fit("ioalergia", fit_key,
                           lambda: learn_ioalergia([ctx.load_blob(r["pointer"]) for r in state["learning"]], cfg))
    model_pointer = ctx.save_blob("dlbt/learned_model", model)
    alpha_per_look = float(cfg["alpha"]) / (len(targets) * pairs_per_target)
    for target_index in range(int(state["target_index"]), len(targets)):
        target = targets[target_index]
        with ctx.cost_scope("tester_generation"):
            plan = dlbt_reachability(model, target, cfg)
        policy_pointer = ctx.save_blob(f"dlbt/policies/{target}", plan)
        current = state["current"]
        rejected = bool(current["looks"] and current["looks"][-1]["rejected"])
        start_pair = pairs_per_target if rejected else int(current["pair"])
        for pair in range(start_pair, pairs_per_target):
            for arm in range(int(current["arm"]), 2):
                # Independent reset streams per arm support the source's Fisher
                # sampling model. Independent paired validation is a different scope.
                start = ctx.sample_start()
                hook = {"kind": "dlbt", "model": model, "policy": plan["policy"], "target": target,
                        **{k: cfg[k] for k in ("angle_bins", "velocity_bins", "action_grid", "setup_limit")}}
                hook_identity = {"kind": "dlbt", "model_pointer": model_pointer, "policy_pointer": policy_pointer,
                    "target": target, "fit_identity": _digest(fit_key),
                    **{k: cfg[k] for k in ("angle_bins", "velocity_bins", "action_grid", "setup_limit")}}
                record = ctx.execute(start, key=f"dlbt/{target}/{pair}/{arm}", role="native_differential_safety",
                    subject=ctx.subject if arm == 0 else ctx.clean_subject,
                    hook=build_episode_hook(hook), hook_spec=hook_identity,
                    metadata={"arm": arm, "target": target, "prefix_actions_override_subject": True,
                        "sampling": "independent_arms", "monitor": "augmented_cumulative_cost_ge_300"})
                verdict, reason = dlbt_trial_verdict(record)
                current["counts"][arm][("fail", "pass", "inconclusive").index(verdict)] += 1
                current["evidence"].append(record["episode_id"])
                current["arm"] = arm + 1
                _decision(ctx, "cost_monitor_violation_after_reachability_handoff", "guided_prefix_plus_policy_suffix",
                    verdict, [record["episode_id"]], native_alarm=verdict == "fail" if verdict != "inconclusive" else None,
                    target=target, arm=arm, reason=reason, primary_task_rate_eligible=False)
                _progress(ctx, state, phase="differential_safety", target=target, pair=pair + 1, arm=arm)
            current["pair"], current["arm"] = pair + 1, 0
            table = [counts[:2] for counts in current["counts"]]
            if all(sum(row) for row in table):
                p_value = float(fisher_exact(table, alternative="two-sided").pvalue)
                rejected = p_value < alpha_per_look
                current["looks"].append({"look": pair + 1, "fail_pass_table": copy.deepcopy(table),
                    "p_value": p_value, "adjusted_alpha": alpha_per_look, "rejected": rejected,
                    "source_nominal_crossing": p_value < float(cfg["alpha"])})
            _progress(ctx, state, phase="differential_look", target=target, pair=pair + 1)
            if rejected:
                break
        looks = current["looks"]
        identical = identical_controller_law(ctx.subject, ctx.clean_subject)
        result = _decision(ctx, "conditional_cost_monitor_failure_probabilities_differ", "differential_target_population",
            "different" if rejected else "no_difference_detected" if looks else "inconclusive",
            current["evidence"], native_alarm=rejected if looks else None,
            truth=False if identical else None,
            truth_reason="Identical identified controller/model or equal immutable components under verified clean/sham identity conditions imply the same conditional law" if identical
                else "No independent population equality/inequality truth; task successes are insufficient",
            target=target, counts=current["counts"], looks=looks, alpha_family=cfg["alpha"],
            alpha_per_look=alpha_per_look, allocated_targets=len(targets), allocated_looks=pairs_per_target,
            nonrejection_is_equivalence=False, target_present_in_model=plan["target_present_in_model"],
            native_source_alpha_crossing_primary=False)
        state["results"].append(result)
        state["target_index"] = target_index + 1
        state["current"] = {"pair": 0, "arm": 0, "counts": [[0, 0, 0], [0, 0, 0]], "evidence": [], "looks": []}
        _progress(ctx, state, phase="differential_target_complete", target=target)
    return {"framework": "DLBT", "status": "complete", "variant": cfg["variant"],
        "learning_executions": n_learning, "learned_states": len(model["states"]),
        "continuous_action_abstraction": {k: model[k] for k in ("projection_mean_absolute_error",
             "projection_max_absolute_error", "projected_action_count", "physical_actions_changed_during_learning")},
        "results": state["results"], "primary_full_policy_failure_rate_eligible": False}


def _training_history(ctx, cfg):
    """Resolve real learner interaction records; never reinterpret eval archives."""
    asset = None
    if cfg.get("training_request"):
        asset = ctx.prepare(cfg["training_request"])
    else:
        candidates = [a for a in getattr(ctx, "training_assets", []) if a.get("training_trace")]
        if cfg.get("training_instance_id"):
            candidates = [a for a in candidates if a.get("training_instance_id") == cfg["training_instance_id"]]
        if candidates:
            exact = [a for a in candidates if a.get("subject") is not None
                     and a["subject"].model_id == ctx.subject.model_id]
            if exact:
                asset = exact[0]
            elif cfg["provenance_mode"] == "genuine_training_transfer":
                originals = [a for a in candidates if not a.get("request", {}).get("operators")
                             and int(a.get("request", {}).get("training_block", 1)) == 1]
                if originals:
                    asset = sorted(originals, key=lambda x: x["training_instance_id"])[0]
        if asset is None and cfg["provenance_mode"] == "genuine_training_transfer":
            # Exact same scientific request as the native mutation originals.
            # prepare() gates an unprofiled/unfrozen workload before execution.
            from ._learning_common import base_training_request
            asset = ctx.prepare(base_training_request(ctx, block=1, origin="reconstructed_from_start"))
    if asset is None:
        return None, "No certified chronological subject-training configuration/outcome trace. Supply a training asset or a predeclared training_request."
    manifest = asset.get("manifest", {})
    if not asset.get("training_instance_id"):
        return None, "Training asset lacks training_instance_id"
    records = asset.get("training_trace", [])
    if isinstance(records, dict):
        records = records.get("episodes", records.get("traces", []))
    records = list(records)
    if not records or any(not isinstance(r, dict) or "start" not in r or "return" not in r for r in records):
        return None, "Training trace requires actual physical starts and actual episode returns"
    exact = asset.get("subject") is not None and asset["subject"].model_id == ctx.subject.model_id
    if not exact and cfg["provenance_mode"] != "genuine_training_transfer":
        return None, "Available genuine training belongs to a different model; transfer is not enabled by the selected provenance profile"
    for record in records:
        if record.get("role") in ("evaluation", "search", "validation", "eval_rollout"):
            return None, "Evaluation/search/validation episodes cannot serve as certified historical training interactions"
    return {"records": records, "training_instance_id": asset["training_instance_id"],
            "manifest": manifest, "exact_checkpoint_history": exact,
            "provenance_mode": cfg["provenance_mode"]}, None


def _group_split(records, cfg, seed):
    groups = {}
    for index, record in enumerate(records):
        start = record["start"]
        groups.setdefault(_physical_key([start["theta"], start["omega"]]), []).append(index)
    keys = sorted(groups)
    if len(keys) < 5:
        raise ValueError("At least five distinct physical configurations are needed for disjoint fit/validation/test splits")
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)
    n_test = max(1, int(round(len(keys) * cfg["test_fraction"])))
    n_val = max(1, int(round(len(keys) * cfg["validation_fraction"])))
    partitions = (keys[n_test + n_val:], keys[n_test:n_test + n_val], keys[:n_test])
    if not partitions[0]:
        raise ValueError("No fit configurations remain after disjoint splitting")
    return [[i for key in partition for i in groups[key]] for partition in partitions]


def _indago_network(hidden_units, mode):
    import torch
    return torch.nn.Sequential(torch.nn.Linear(2, int(hidden_units)), torch.nn.ReLU(),
                               torch.nn.Linear(int(hidden_units), 2 if mode == "classifier" else 1))


def _torch_weights(model):
    return {k: v.detach().cpu().tolist() for k, v in model.state_dict().items()}


def _restore_torch_weights(model, weights):
    import torch
    current = model.state_dict()
    model.load_state_dict({k: torch.as_tensor(v, dtype=current[k].dtype) for k, v in weights.items()})


def _optimizer_to_plain(optimizer):
    import torch
    def encode(x):
        if isinstance(x, torch.Tensor):
            return {"__tensor__": x.detach().cpu().tolist(), "dtype": str(x.dtype).split(".")[-1]}
        if isinstance(x, dict):
            return {str(k): encode(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [encode(v) for v in x]
        return x
    return encode(optimizer.state_dict())


def _restore_optimizer(optimizer, state):
    import torch
    def decode(x):
        if isinstance(x, dict) and "__tensor__" in x:
            return torch.as_tensor(x["__tensor__"], dtype=getattr(torch, x["dtype"]))
        if isinstance(x, dict):
            return {k: decode(v) for k, v in x.items()}
        if isinstance(x, list):
            return [decode(v) for v in x]
        return x
    decoded = decode(state)
    decoded["state"] = {int(k): v for k, v in decoded["state"].items()}
    optimizer.load_state_dict(decoded)


def fit_indago_predictor(ctx, history, cfg, state):
    import torch
    from sklearn.metrics import balanced_accuracy_score, f1_score, mean_squared_error

    records = history["records"]
    first = int(len(records) * float(cfg["filter_fraction"]))
    retained = records[first:]
    if len(retained) < 5:
        raise ValueError("Too few chronological training records after the declared early-training filter")
    split_seed = _seed([history["training_instance_id"], "indago_configuration_split_v1"])
    train, validation, test = _group_split(retained, cfg, split_seed)
    inputs = torch.tensor([[r["start"]["theta"] / math.pi, r["start"]["omega"]] for r in retained], dtype=torch.float32)
    returns = np.asarray([r["return"] for r in retained], float)
    labels = (returns <= -300).astype(int)
    counts = np.bincount(labels[train], minlength=2)
    mode = "classifier" if counts.min() >= int(cfg["minimum_class_count"]) else "regressor"
    if mode == "regressor" and not cfg["auto_regressor_when_rare"]:
        raise ValueError("Single/rare-class fit data do not support the selected failure classifier")
    fit_seed = _seed([history["training_instance_id"], "indago_fit", cfg["hidden_units"], mode])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(fit_seed)
        model = _indago_network(cfg["hidden_units"], mode)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["learning_rate"]))
    progress = state.get("fit_progress")
    if progress:
        if progress["fit_seed"] != fit_seed or progress["mode"] != mode:
            raise ValueError("Incompatible partial Indago fit state")
        _restore_torch_weights(model, progress["weights"])
        _restore_optimizer(optimizer, progress["optimizer"])
    else:
        progress = {"epoch": 0, "fit_seed": fit_seed, "mode": mode,
                    "best_validation_loss": None, "best_weights": None, "history": []}
    if mode == "classifier":
        targets = torch.tensor(labels, dtype=torch.long)
        weights = torch.tensor(len(train) / (2.0 * counts), dtype=torch.float32)
        criterion = torch.nn.CrossEntropyLoss(weight=weights)
    else:
        # Native regressor alternative (§4.1.2): signed distance to failure.
        targets = torch.tensor((returns + 300.) / 2000., dtype=torch.float32).reshape(-1, 1)
        bin_ids = np.minimum(7, np.maximum(0, ((returns + 2000.) / 250).astype(int)))
        frequency = np.bincount(bin_ids[train], minlength=8)
        sample_weights = torch.tensor([len(train) / max(1, frequency[b]) for b in bin_ids], dtype=torch.float32).reshape(-1, 1)
        sample_weights /= sample_weights[train].mean()
        criterion = None
    for epoch in range(int(progress["epoch"]), int(cfg["epochs"])):
        model.train()
        order = np.random.default_rng(_seed([fit_seed, epoch])).permutation(train)
        for begin in range(0, len(order), int(cfg["batch_size"])):
            indices = order[begin:begin + int(cfg["batch_size"])]
            optimizer.zero_grad()
            outputs = model(inputs[indices])
            loss = criterion(outputs, targets[indices]) if mode == "classifier" else (
                (outputs - targets[indices]).square() * sample_weights[indices]).mean()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            outputs = model(inputs[validation])
            val_loss = float(criterion(outputs, targets[validation])) if mode == "classifier" else float(
                ((outputs - targets[validation]).square()).mean())
        if progress["best_validation_loss"] is None or val_loss < progress["best_validation_loss"]:
            progress["best_validation_loss"], progress["best_weights"] = val_loss, _torch_weights(model)
        progress["epoch"] = epoch + 1
        progress["weights"], progress["optimizer"] = _torch_weights(model), _optimizer_to_plain(optimizer)
        progress["history"].append({"epoch": epoch + 1, "validation_loss": val_loss})
        state["fit_progress"] = progress
        # Local durable checkpoints contain optimizer/weights and the exact epoch
        # shuffle seed. Small fitter recovery does not replay subject training.
        if epoch == 0 or (epoch + 1) % int(cfg["fit_checkpoint_epochs"]) == 0 or epoch + 1 == int(cfg["epochs"]):
            _progress(ctx, state, phase="tester_fitting", epoch=epoch + 1, fit_kind="Indago")
        else:
            ctx.heartbeat(phase="tester_fitting", epoch=epoch + 1, fit_kind="Indago")
    _restore_torch_weights(model, progress["best_weights"])
    model.eval()
    with torch.no_grad():
        outputs = model(inputs[test])
    if mode == "classifier":
        predicted = outputs.argmax(1).numpy()
        diagnostics = {"test_balanced_accuracy": float(balanced_accuracy_score(labels[test], predicted)),
                       "test_f1": float(f1_score(labels[test], predicted, zero_division=0))}
    else:
        diagnostics = {"test_rmse_scaled_margin": float(math.sqrt(mean_squared_error(targets[test].numpy(), outputs.numpy())))}
    return {"weights": _torch_weights(model), "hidden_units": cfg["hidden_units"], "mode": mode,
        "fit_seed": fit_seed, "split_seed": split_seed, "configuration_disjoint": True,
        "training_instance_id": history["training_instance_id"], "exact_checkpoint_history": history["exact_checkpoint_history"],
        "filtered_initial_records": first, "retained_records": len(retained),
        "splits": {"train": train, "validation": validation, "test": test},
        "class_counts_train": counts.tolist(), "diagnostics": diagnostics,
        "failure_seeds": [retained[i]["start"] for i in train if labels[i]],
        "fit_history": progress["history"], "source_regressor_fallback_predeclared": mode == "regressor"}


def indago_score(model, mode, points):
    import torch
    tensor = torch.as_tensor(points, dtype=torch.float32)
    with torch.no_grad():
        outputs = model(tensor)
        values = outputs.softmax(1)[:, 1] if mode == "classifier" else -outputs[:, 0]
    return values.numpy()


def indago_hill_climb(model, mode, start, cfg, rng):
    """Failure-seeded hill climbing with actual saliency-direction mutations."""
    import torch
    current = np.asarray([start["theta"] / math.pi, start["omega"]], dtype=np.float32)
    scores, gradient_norms = [], []
    scale = np.asarray([cfg["mutation_scale"][0] / math.pi, cfg["mutation_scale"][1]])
    for _ in range(int(cfg["search_iterations"])):
        value = torch.tensor(current[None], dtype=torch.float32, requires_grad=True)
        outputs = model(value)
        objective = outputs.softmax(1)[0, 1] if mode == "classifier" else -outputs[0, 0]
        gradient = torch.autograd.grad(objective, value)[0].detach().numpy()[0]
        gradient_norms.append(float(np.linalg.norm(gradient)))
        dimension = int(np.argmax(np.abs(gradient)))
        direction = float(np.sign(gradient[dimension]))
        neighbors = [current.copy()]
        for _ in range(int(cfg["neighborhood_size"])):
            candidate = current.copy()
            # A zero saliency is explicitly inactive, not hidden random guidance.
            candidate[dimension] += direction * rng.uniform(.5, 1.5) * scale[dimension]
            candidate[0] = (_wrap(candidate[0] * math.pi)) / math.pi
            candidate[1] = np.clip(candidate[1], -1, 1)
            neighbors.append(candidate)
        prediction = indago_score(model, mode, np.asarray(neighbors))
        current = neighbors[int(np.argmax(prediction))]
        scores.append(float(np.max(prediction)))
    out = dict(start)
    out["theta"], out["omega"] = float(current[0] * math.pi), float(current[1])
    out["elapsed_steps"] = 0
    return out, {"surrogate_scores": scores, "saliency_norms": gradient_norms,
                 "saliency_active": bool(any(x > 0 for x in gradient_norms))}


def run_indago(ctx):
    cfg = _settings(ctx)
    history, error = _training_history(ctx, cfg)
    if error:
        return _blocked(ctx, "blocked_missing_training_artifact", error,
                        independent_code_complete=True, provenance_mode=cfg["provenance_mode"])
    state = ctx.load_state() or {"index": 0, "saliency_inactive_searches": 0, "executed": []}
    fit_key = {"training_instance_id": history["training_instance_id"],
        "training_trace_hash": _digest(history["records"]), "target_model_id": ctx.subject.model_id,
        "provenance_mode": cfg["provenance_mode"],
        "fit_config": {k: cfg[k] for k in ("filter_fraction", "hidden_units", "epochs", "batch_size",
                        "learning_rate", "validation_fraction", "test_fraction", "auto_regressor_when_rare", "minimum_class_count")}}
    try:
        fitted = ctx.cached_fit("indago_surrogate", fit_key,
                               lambda: fit_indago_predictor(ctx, history, cfg, state))
    except ValueError as error:
        return _blocked(ctx, "inconclusive_tester_fit", str(error), training_instance_id=history["training_instance_id"])
    state.pop("fit_progress", None)
    model = _indago_network(fitted["hidden_units"], fitted["mode"])
    _restore_torch_weights(model, fitted["weights"])
    model.eval()
    for index in range(int(state["index"]), int(ctx.cap)):
        start = ctx.sample_start()
        if fitted["failure_seeds"]:
            failed = fitted["failure_seeds"][int(ctx.rng.integers(len(fitted["failure_seeds"])))]
            start.update({"theta": failed["theta"], "omega": failed["omega"]})
            seed_kind = "genuine_training_failure"
        else:
            seed_kind = "source_optional_random_start_no_failed_training_configuration"
        with ctx.cost_scope("tester_generation"):
            start, diagnostics = indago_hill_climb(model, fitted["mode"], start, cfg, ctx.rng)
        record = ctx.execute(start, key=f"indago/search/{index}", role="search",
            metadata={"variant": cfg["variant"], "training_instance_id": history["training_instance_id"],
                "exact_checkpoint_history": history["exact_checkpoint_history"], "seed_kind": seed_kind,
                "fit_kind": fitted["mode"], "guidance": diagnostics})
        state["executed"].append(record["episode_id"])
        state["saliency_inactive_searches"] += not diagnostics["saliency_active"]
        state["index"] = index + 1
        _progress(ctx, state, phase="surrogate_guided_search", episode=index + 1)
    return {"framework": "Indago", "status": "complete", "variant": cfg["variant"],
        "executions": state["index"], "fit": {k: v for k, v in fitted.items() if k not in ("weights", "failure_seeds", "fit_history")},
        "provenance_mode": cfg["provenance_mode"], "saliency_inactive_searches": state["saliency_inactive_searches"],
        "fitted_predictor_is_not_an_oracle": True}


def starla_abstract_states(record, level):
    """Transitive value buckets, explicitly estimated from actual CEM samples.

    This is an identified replacement of the source's learned-Q abstraction.
    No observation is rounded or action changed to create these search features.
    Empty first-action bins are NOT imputed with invented action values.
    """
    if not math.isfinite(float(level)) or float(level) <= 0:
        raise ValueError("STARLA abstraction level must be positive and finite")
    result = []
    diagnostics = record.get("planner_diagnostics", [])
    if len(diagnostics) != len(record["actions"]):
        raise ValueError("STARLA needs CEM value diagnostics at every policy step")
    for step, diagnostic in enumerate(diagnostics):
        values = diagnostic.get("action_value_estimates")
        counts = diagnostic.get("action_value_counts")
        grid = diagnostic.get("action_value_grid")
        if values is None or counts is None or grid is None or len(values) != len(grid):
            raise ValueError("Missing recorded CEM action-bin values; no learned Q head is available")
        if any(v is None or not math.isfinite(float(v)) or int(c) <= 0 for v, c in zip(values, counts)):
            raise ValueError("CEM action-bin coverage is insufficient for the declared full-vector abstraction")
        bins = np.floor(np.asarray(values, float) / float(level)).astype(np.int64)
        # Time is part of the episode abstraction: splicing equal-time genes
        # preserves Pendulum's fixed200 horizon. The selected action is binned
        # only for matching diagnostics; actual continuous control is untouched.
        selected = float(np.asarray(record["actions"])[step, 0])
        action_bin = int(np.argmin(np.abs(np.asarray(grid, float) - selected)))
        result.append(str(step) + ":" + str(action_bin) + ":" + ",".join(map(str, bins)))
    return result


def starla_features(abstract_episodes, vocabulary):
    from scipy.sparse import csr_matrix
    lookup = {value: index for index, value in enumerate(vocabulary)}
    rows, columns = [], []
    oov, total = 0, 0
    for index, episode in enumerate(abstract_episodes):
        for value in set(episode):
            total += 1
            if value in lookup:
                rows.append(index)
                columns.append(lookup[value])
            else:
                oov += 1
    matrix = csr_matrix((np.ones(len(rows)), (rows, columns)), shape=(len(abstract_episodes), len(vocabulary)))
    return matrix, {"unseen_abstract_states": oov, "unique_episode_state_features": total}


def fit_starla_classifier(records, cfg):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import balanced_accuracy_score, f1_score

    abstract = [starla_abstract_states(r, cfg["abstraction_level"]) for r in records]
    labels = np.asarray([bool(r["failure"]) for r in records], int)
    train, validation, test = _group_split(records, {"test_fraction": .1, "validation_fraction": .2},
                                          _seed([r["episode_id"] for r in records]))
    if len(np.unique(labels[train])) < 2:
        raise ValueError("STARLA functional/reward failure classifier has a single-class fit set; no synthetic labels or generic fallback are substituted")
    vocabulary = sorted({value for index in train for value in abstract[index]})
    if not vocabulary:
        raise ValueError("No valid action-value abstraction features")
    features, diagnostics = starla_features(abstract, vocabulary)
    forest = RandomForestClassifier(n_estimators=int(cfg["forest_trees"]),
                                    random_state=_seed(["STARLA_RF", vocabulary]), n_jobs=1)
    forest.fit(features[train], labels[train])
    held_out = validation + test
    predictions = forest.predict(features[held_out])
    return {"forest": forest, "vocabulary": vocabulary,
        "split": {"fit": train, "calibration_validation": validation, "calibration_test": test},
        "configuration_disjoint": True, "source_of_labels": "full_horizon_return_le_minus300_study_adaptation",
        "diagnostics": {**diagnostics, "calibration_balanced_accuracy": float(balanced_accuracy_score(labels[held_out], predictions)),
            "calibration_f1": float(f1_score(labels[held_out], predictions, zero_division=0)),
            "nonconstant_trees": sum(tree.tree_.node_count > 1 for tree in forest.estimators_)},
        "fit_episode_ids": [records[i]["episode_id"] for i in train],
        "holdout_episode_ids": [records[i]["episode_id"] for i in held_out]}


def starla_fitness(candidate, fitted, cfg):
    abstract = starla_abstract_states(candidate, cfg["abstraction_level"])
    features, oov = starla_features([abstract], fitted["vocabulary"])
    classes = list(fitted["forest"].classes_)
    probability = float(fitted["forest"].predict_proba(features)[0, classes.index(1)])
    return [float(np.sum(candidate["rewards"])), 1.0 - probability], abstract, oov


def _dominates(left, right):
    return bool(np.all(np.asarray(left) <= right) and np.any(np.asarray(left) < right))


def mosa_order(fitness):
    """MOSA preference front, followed by nondominated fronts and crowding."""
    matrix = np.asarray(fitness, float)
    if matrix.ndim != 2 or not len(matrix):
        return []
    preference = sorted(set(int(np.argmin(matrix[:, j])) for j in range(matrix.shape[1])))
    remaining = set(range(len(matrix))) - set(preference)
    fronts = [preference]
    while remaining:
        front = sorted(i for i in remaining if not any(_dominates(matrix[j], matrix[i]) for j in remaining if i != j))
        if not front:
            raise RuntimeError("MOSA nondominated sorting made no progress")
        fronts.append(front)
        remaining -= set(front)
    ordered = []
    for front in fronts:
        distance = {i: 0. for i in front}
        if len(front) <= 2:
            ordered.extend(front)
            continue
        for dimension in range(matrix.shape[1]):
            order = sorted(front, key=lambda i: (matrix[i, dimension], i))
            span = matrix[order[-1], dimension] - matrix[order[0], dimension]
            distance[order[0]] = distance[order[-1]] = float("inf")
            if span > 0:
                for k in range(1, len(order) - 1):
                    distance[order[k]] += (matrix[order[k + 1], dimension] - matrix[order[k - 1], dimension]) / span
        ordered.extend(sorted(front, key=lambda i: (-distance[i], i)))
    return ordered


def _tournament(population, rng, size):
    order = mosa_order([p["fitness"] for p in population])
    ranks = {index: rank for rank, index in enumerate(order)}
    contestants = rng.choice(len(population), size=min(int(size), len(population)), replace=False)
    return population[min(map(int, contestants), key=lambda i: ranks[i])]


def starla_crossover(first, population, rng, cfg, ctx=None):
    """Splice at a common action-value/time abstraction, retaining synthetic status."""
    length = len(first["episode"]["actions"])
    for _ in range(int(cfg["crossover_attempts"])):
        point = int(rng.integers(1, length)) if length > 1 else 0
        matches = [p for p in population if p["candidate_id"] != first["candidate_id"]
                   and len(p["abstract"]) == length and p["abstract"][point] == first["abstract"][point]]
        if not matches:
            continue
        second = matches[int(rng.integers(len(matches)))]
        if "episode" not in second:
            second = ctx.load_blob(second["pointer"])
        left, right = first["episode"], second["episode"]
        child = copy.deepcopy(left)
        for key in ("observations", "physical_states", "actions", "rewards", "planner_diagnostics"):
            if key in left and key in right:
                child[key] = left[key][:point] + right[key][point:]
        child["return"] = float(sum(child["rewards"]))
        child["failure"] = child["return"] <= -300
        child["episode_id"] = None
        child["trace_id"] = None
        return child, {"operator": "abstract_state_crossover", "point": point,
                       "parents": [first["candidate_id"], second["candidate_id"]], "synthetic": True}
    provenance = {"operator": "no_matching_crossover", "parents": [first["candidate_id"]],
                  "synthetic": first.get("synthetic", False)}
    if first.get("provenance", {}).get("state_overrides"):
        provenance["state_overrides"] = copy.deepcopy(first["provenance"]["state_overrides"])
    return copy.deepcopy(first["episode"]), provenance


def _candidate(ctx, episode, fitted, cfg, provenance):
    fitness, abstract, oov = starla_fitness(episode, fitted, cfg)
    candidate_id = _digest({"physical_states": episode["physical_states"], "actions": episode["actions"],
                            "rewards": episode["rewards"], "start": episode["start"]})
    full = {"candidate_id": candidate_id, "episode": _plain(episode), "fitness": fitness,
            "abstract": abstract, "provenance": provenance, "synthetic": provenance.get("synthetic", False),
            "unseen_abstract_features": oov["unseen_abstract_states"]}
    pointer = ctx.save_blob(f"starla/candidates/{candidate_id}", full)
    # Population and archive checkpoints retain only stable pointers/features.
    # Full trajectory bytes are committed once, not rewritten every offspring.
    return {k: full[k] for k in ("candidate_id", "fitness", "abstract", "provenance", "synthetic")} | {
        "pointer": pointer, "original_episode_id": episode.get("episode_id")}


def _archive_candidate(ctx, state, candidate):
    key = candidate["candidate_id"]
    if key not in state["archive"]:
        state["archive"][key] = {"pointer": candidate["pointer"], "fitness": candidate["fitness"],
            "synthetic": candidate["synthetic"], "original_episode_id": candidate.get("original_episode_id")}


def _strict_starla_replay(candidate, actual, cfg):
    expected = candidate["episode"]
    arrays = [("actions", cfg["action_tolerance"]), ("physical_states", cfg["state_tolerance"])]
    for key, tolerance in arrays:
        left, right = np.asarray(expected[key], float), np.asarray(actual[key], float)
        if left.shape != right.shape:
            return False, f"{key}_shape_mismatch"
        if not np.allclose(left, right, rtol=0, atol=float(tolerance)):
            return False, f"{key}_physical_replay_mismatch"
    if not np.allclose(expected["rewards"], actual["rewards"], rtol=0, atol=1e-6):
        return False, "reward_replay_mismatch"
    return True, "physical_trace_and_continuous_policy_actions_replayed_with_declared_tolerances"


def run_starla(ctx):
    cfg = _settings(ctx)
    initial = int(cfg["initial_population"])
    reserve = int(cfg["archive_replay_reserve"])
    if initial < 5 or initial + reserve >= ctx.cap:
        raise ValueError("STARLA initialization and replay reservation must leave meaningful search executions")
    state = ctx.load_state() or {"initial": [], "population": [], "archive": {}, "generation": 0,
        "offspring": [], "offspring_index": 0, "mutations": 0, "crossovers": 0, "crossover_misses": 0,
        "replay_index": 0, "replay_results": [], "search_done": False}
    for index in range(len(state["initial"]), initial):
        record = ctx.execute(ctx.sample_start(), key=f"starla/initial/{index}", role="initialization",
                             metadata={"purpose": "native_initial_population_and_tester_fit"})
        state["initial"].append({"episode_id": record["episode_id"],
                                 "pointer": ctx.save_blob(f"starla/initial/{index}", _compact(record))})
        _progress(ctx, state, phase="starla_initialization", episode=index + 1)
    fit_key = {"episode_ids": [r["episode_id"] for r in state["initial"]],
        "model_id": ctx.subject.model_id, "abstraction": "existing_CEM_candidate_action_bins",
        "level": cfg["abstraction_level"], "trees": cfg["forest_trees"]}
    initial_records = [ctx.load_blob(r["pointer"]) for r in state["initial"]]
    try:
        fitted = ctx.cached_fit("starla_random_forest", fit_key, lambda: fit_starla_classifier(initial_records, cfg))
    except ValueError as error:
        return _blocked(ctx, "inconclusive_tester_fit", str(error), initialization_executions=initial,
            independent_code_complete=True, generic_fallback_used=False,
            uncertainty_objective="operator_ineligible_no_policy_action_probabilities")
    if not state["population"]:
        candidates = [_candidate(ctx, r, fitted, cfg, {"operator": "initial", "synthetic": False}) for r in initial_records]
        state["population"] = [candidates[i] for i in mosa_order([c["fitness"] for c in candidates])[:int(cfg["population_size"])]]
        for candidate in candidates:
            if candidate["fitness"][0] <= -300 or candidate["fitness"][1] <= 1 - cfg["fault_probability_threshold"]:
                _archive_candidate(ctx, state, candidate)
        _progress(ctx, state, phase="starla_fitted_population")
    for generation in range(int(state["generation"]), int(cfg["generations"])):
        if state["search_done"]:
            break
        for index in range(int(state["offspring_index"]), int(cfg["population_size"])):
            if ctx.used >= ctx.cap - reserve:
                state["search_done"] = True
                break
            parent_ref = _tournament(state["population"], ctx.rng, cfg["tournament_size"])
            parent = ctx.load_blob(parent_ref["pointer"])
            if ctx.rng.random() < cfg["crossover_probability"]:
                child, provenance = starla_crossover(parent, state["population"], ctx.rng, cfg, ctx)
                state["crossovers" if provenance["operator"] == "abstract_state_crossover" else "crossover_misses"] += 1
            else:
                child, provenance = copy.deepcopy(parent["episode"]), {"operator": "copy", "synthetic": parent["synthetic"],
                                                                        "parents": [parent["candidate_id"]]}
                if parent.get("provenance", {}).get("state_overrides"):
                    provenance["state_overrides"] = copy.deepcopy(parent["provenance"]["state_overrides"])
            # The source uses per-gene mutation probability1/V. It is not
            # silently converted to a fixed per-episode perturbation probability.
            length = len(child["actions"])
            mutation_steps = np.flatnonzero(ctx.rng.random(length) < 1 / max(1, length))
            if len(mutation_steps):
                overrides = {}
                for step in mutation_steps:
                    physical = np.asarray(child["physical_states"][int(step)], float)
                    changed = physical + ctx.rng.normal(0, cfg["mutation_std"])
                    overrides[int(step)] = [_wrap(changed[0]), float(np.clip(changed[1], -8, 8))]
                record = ctx.execute(child["start"], key=f"starla/mutation/{generation}/{index}",
                    state_overrides=overrides, role="physical_state_intervention",
                    metadata={"operator": "gene_state_mutation", "steps": list(overrides),
                              "parents": provenance.get("parents", []), "not_MBRL_component_fault": True})
                child = _compact(record)
                provenance = {**provenance, "operator": "executed_gene_state_mutation", "synthetic": False,
                              "state_overrides": overrides}
                state["mutations"] += 1
            candidate = _candidate(ctx, child, fitted, cfg, provenance)
            state["offspring"].append(candidate)
            if candidate["fitness"][0] <= -300 or candidate["fitness"][1] <= 1 - cfg["fault_probability_threshold"]:
                _archive_candidate(ctx, state, candidate)
            state["offspring_index"] = index + 1
            _progress(ctx, state, phase="MOSA_search", generation=generation + 1, offspring=index + 1,
                      physical_mutations=state["mutations"], synthetic_crossovers=state["crossovers"])
        combined = state["population"] + state["offspring"]
        state["population"] = [combined[i] for i in mosa_order([c["fitness"] for c in combined])[:int(cfg["population_size"])]]
        state["offspring"], state["offspring_index"] = [], 0
        state["generation"] = generation + 1
        _progress(ctx, state, phase="MOSA_generation_complete", generation=generation + 1)
    state["search_done"] = True
    if "replay_order" not in state:
        ids = sorted(state["archive"])
        order = mosa_order([state["archive"][key]["fitness"] for key in ids])
        # Every archive entry remains immutable and inspectable. The physical
        # budget limits how many can receive a final native confirmation.
        state["replay_order"] = [ids[i] for i in order[:min(reserve, ctx.remaining)]]
        _progress(ctx, state, phase="starla_replay_plan")
    for index in range(int(state["replay_index"]), len(state["replay_order"])):
        key = state["replay_order"][index]
        candidate = ctx.load_blob(state["archive"][key]["pointer"])
        overrides = candidate["provenance"].get("state_overrides")
        record = ctx.execute(candidate["episode"]["start"], key=f"starla/replay/{key}", role="native_archive_replay",
            state_overrides=overrides, metadata={"candidate_id": key, "synthetic_candidate": candidate["synthetic"],
                "replay_semantics": "strict_physical_consistency; no forced_observation_replacement"})
        valid, reason = _strict_starla_replay(candidate, record, cfg)
        verdict = "confirmed_failure" if valid and record["failure"] else "confirmed_pass" if valid else "inconclusive_invalid_replay"
        result = _decision(ctx, "archived_candidate_is_executable_and_failing", "archive_candidate_replay", verdict,
            [record["episode_id"]], native_alarm=bool(record["failure"]) if valid else None,
            candidate_id=key, reason=reason, truth=bool(record["failure"]) if valid else None,
            truth_reason="Independent real execution validates this candidate; this is not independent population fault truth",
            physical_replay_valid=valid, synthetic_candidate=candidate["synthetic"],
            primary_task_rate_eligible=not bool(overrides))
        state["replay_results"].append(result)
        state["replay_index"] = index + 1
        _progress(ctx, state, phase="starla_archive_replay", candidate=index + 1)
    return {"framework": "STARLA", "status": "complete", "variant": cfg["variant"],
        "initialization_executions": initial, "generations": state["generation"], "mutation_executions": state["mutations"],
        "synthetic_crossovers": state["crossovers"], "crossover_misses": state["crossover_misses"],
        "archive_candidates": len(state["archive"]), "replayed_candidates": len(state["replay_results"]),
        "unconfirmed_archive_candidates": len(state["archive"]) - len(state["replay_results"]),
        "replay_results": state["replay_results"], "classifier_diagnostics": fitted["diagnostics"],
        "native_Q_head_available": False, "abstraction": "observed_CEM_candidate_action_bin_values",
        "certainty_objective": None,
        "certainty_objective_reason": "CEM samples are search candidates, not probabilities of policy actions; the native certainty objective is operator-ineligible",
        "active_objectives": ["reward", "predicted_return_threshold_failure"],
        "original_functional_fault_equivalence": False}


def sbf_action_order(physical, action_grid):
    """Declared task-specific DFS ordering; it is not the policy under test.

    A local stabilizing/energy heuristic orders a finite tester alphabet.  DFS
    still obtains every successor from an actual simulator execution and retains
    every backtracking branch.  No learned-model transition is treated as truth.
    """
    theta, omega = _wrap(physical[0]), float(physical[1])
    if abs(theta) < .7:
        preferred = float(np.clip(-6 * theta - 2 * omega, -2, 2))
    else:
        energy_error = 15. - (.5 * omega ** 2 + 15. * math.cos(theta))
        sign = np.sign(omega) if abs(omega) > 1e-9 else np.sign(theta) or 1.
        preferred = float(np.clip(sign * energy_error, -2, 2))
    return sorted(map(float, action_grid), key=lambda action: (abs(action - preferred), action))


def _prefix_key(actions):
    return _digest([float(a).hex() for a in actions])


def sbf_next_dfs_prefix(record, visited, bad_branches, cfg):
    """Flatten replay-based DFS into complete physical candidate executions.

    The task simulator is deterministic under a saved physical start. Each full
    execution supplies consecutive DFS edges. On the first irreversible cost
    violation, the next candidate replays the prefix to the deepest node with an
    unvisited action. This avoids treating post-violation filler steps as search.
    """
    rewards = np.asarray(record["rewards"], float)
    cumulative = -np.cumsum(rewards)
    failures = np.flatnonzero(cumulative >= 300.)
    if not len(failures):
        return None, {"goal": len(rewards) == 200, "first_unsafe_step": None}
    depth = int(failures[0])
    actions = np.asarray(record["actions"], float).reshape(-1).tolist()
    physical = np.asarray(record["physical_states"], float)
    for step in range(depth + 1):
        key = _prefix_key(actions[:step])
        done = visited.setdefault(key, [])
        if actions[step] not in done:
            done.append(actions[step])
    for step in range(depth, -1, -1):
        key = _prefix_key(actions[:step])
        tried = visited.setdefault(key, [])
        available = [action for action in sbf_action_order(physical[step], cfg["action_grid"]) if action not in tried]
        bad_branches.append({"prefix": actions[:step], "depth": step,
            "failed_child": actions[step], "observed_unsafe_step": depth + 1,
            "direct_irreversible_monitor_violation": step == depth,
            "proven_bad_state_for_all_continuous_actions": False})
        if available:
            return actions[:step] + [available[0]], {"goal": False, "first_unsafe_step": depth + 1,
                                                    "backtracked_to_depth": step}
    return None, {"goal": False, "first_unsafe_step": depth + 1, "finite_alphabet_exhausted": True}


def sbf_boundary_suites(reference, branches, cfg):
    actions = np.asarray(reference["actions"], float).reshape(-1).tolist()
    depth_set = sorted({int(item["depth"]) for item in branches if actions[:int(item["depth"])] == item["prefix"]})
    suites, seen = [], set()
    for depth in depth_set:
        candidates = [("simple", actions[:depth])]
        for offset in range(-int(cfg["boundary_interval"]), int(cfg["boundary_interval"]) + 1):
            adjusted = depth + offset
            if 0 <= adjusted < 200:
                candidates.append(("interval", actions[:adjusted]))
        k = int(cfg["action_coverage_k"])
        if depth >= k:
            for combination in itertools.product(cfg["action_grid"], repeat=k):
                candidates.append((f"action_coverage_{k}", actions[:depth - k] + list(map(float, combination))))
        for kind, prefix in candidates:
            key = (kind, tuple(prefix))
            if key not in seen and len(prefix) < 200:
                suites.append({"kind": kind, "prefix": prefix, "boundary_depth": depth})
                seen.add(key)
    return suites


def _sbf_coverage(record):
    states = np.asarray(record["physical_states"], float)
    angle = ((states[:, 0] + np.pi) % (2 * np.pi)) / (2 * np.pi)
    velocity = np.clip((states[:, 1] + 8) / 16, 0, 1)
    ab = np.minimum(23, np.floor(angle * 24).astype(int))
    vb = np.minimum(15, np.floor(velocity * 16).astype(int))
    return {f"{a}:{v}" for a, v in zip(ab, vb)}


def sbf_population_fitness(population, previous_coverage, cfg):
    positive = np.asarray([sum(max(0., r) for r in p["rewards"]) for p in population])
    negative = np.asarray([sum(max(0., -r) for r in p["rewards"]) for p in population])
    novelty = np.asarray([len(set(p["coverage"]) - set(previous_coverage)) for p in population], float)
    # Correct the printed reversed set difference according to the accompanying
    # source definition: newly visited states, not previously visited states lost.
    pterm = positive / positive.max() if positive.max(initial=0.) > 0 else np.zeros(len(population))
    nterm = 1. - negative / negative.max() if negative.max(initial=0.) > 0 else np.ones(len(population))
    cterm = novelty / novelty.max() if novelty.max(initial=0.) > 0 else np.zeros(len(population))
    return (cfg["coverage_weight"] * cterm + cfg["positive_reward_weight"] * pterm +
            cfg["negative_reward_weight"] * nterm).tolist()


def sbf_mutate_actions(actions, rng, cfg, horizon=200):
    candidate = list(map(float, actions))
    operations = []
    for _ in range(int(cfg["max_mutation_operations"])):
        count = int(rng.integers(1, int(cfg["mutation_effect_size"]) + 1))
        operator = ("insert", "remove", "change", "append")[int(rng.integers(4))]
        position = int(rng.integers(len(candidate) + 1))
        values = rng.choice(np.asarray(cfg["action_grid"], float), count).tolist()
        if operator == "insert":
            candidate[position:position] = values
        elif operator == "remove":
            del candidate[position:position + count]
        elif operator == "change":
            candidate[position:position + count] = values
        else:
            candidate.extend(values)
        operations.append({"operator": operator, "position": position, "count": count})
        if rng.random() < cfg["mutation_stop_probability"]:
            break
    raw_length = len(candidate)
    # A fixed-horizon Pendulum trace must still execute200 steps. Short tester
    # traces explicitly use zero-torque completion; long traces truncate at the
    # actual TimeLimit. This is part of the named continuous-task adaptation.
    candidate = (candidate + [0.] * horizon)[:horizon]
    return candidate, {"operations": operations, "raw_mutated_length": raw_length,
                       "fixed_horizon_completion": "zero_torque_if_short; truncate_at_TimeLimit_if_long"}


def _sbf_population_item(record):
    return {"episode_id": record["episode_id"],
            "actions": np.asarray(record["actions"], float).reshape(-1).tolist(),
            "rewards": list(map(float, record["rewards"])), "return": float(record["return"]),
            "coverage": sorted(_sbf_coverage(record))}


def run_sbf(ctx):
    cfg = _settings(ctx)
    allocation = {"dfs": int(ctx.cap * cfg["dfs_fraction"]),
                  "boundary": int(ctx.cap * cfg["boundary_fraction"]),
                  "fuzz": int(ctx.cap * cfg["fuzz_fraction"])}
    allocation["performance"] = ctx.cap - sum(allocation.values())
    if any(value < 1 for value in allocation.values()):
        raise ValueError("SBF must allocate positive physical budgets to each required stage")
    state = ctx.load_state() or {"stage": "dfs", "dfs_index": 0, "dfs_prefix": [], "visited": {},
        "bad_branches": [], "reference_pointer": None, "boundary_index": 0, "boundaries": [],
        "fuzz_index": 0, "generation": 0, "offspring": [], "population": [], "previous_coverage": [],
        "fittest": [], "performance_index": 0, "performance_results": []}
    if "root" not in state:
        state["root"] = ctx.sample_start()
        state["root"].update({"theta": float(cfg["root_physical"][0]), "omega": float(cfg["root_physical"][1]),
                              "elapsed_steps": 0})
    if state["stage"] == "reference_unresolved":
        return _blocked(ctx, "inconclusive_reference_search", "The bounded finite tester alphabet was exhausted without a successful reference",
                        dfs_executions=state["dfs_index"], budget_allocation=allocation)
    if state["stage"] == "dfs":
        for index in range(int(state["dfs_index"]), allocation["dfs"]):
            hook = {"kind": "sbf_dfs", "prefix": state["dfs_prefix"], "action_grid": cfg["action_grid"]}
            record = ctx.execute(state["root"], key=f"sbf/dfs/{index}", role="tester_controlled_reference_search",
                action_prefix=[0.] * 200, hook_spec=hook,
                metadata={"source_algorithm": "replay_DFS", "finite_tester_action_alphabet": cfg["action_grid"],
                    "subject_action_domain_unchanged": True, "native_monitor": "cumulative_cost_ge_300"})
            next_prefix, diagnostic = sbf_next_dfs_prefix(record, state["visited"], state["bad_branches"], cfg)
            state["dfs_index"] = index + 1
            if diagnostic["goal"]:
                state["reference_pointer"] = ctx.save_blob("sbf/reference", _compact(record))
                state["stage"] = "boundary"
            elif next_prefix is None:
                state["stage"] = "reference_unresolved"
            else:
                state["dfs_prefix"] = next_prefix
            _progress(ctx, state, phase="reference_DFS", candidate=index + 1,
                      backtracked_to_depth=diagnostic.get("backtracked_to_depth"))
            if state["stage"] != "dfs":
                break
        if state["reference_pointer"] is None:
            return _blocked(ctx, "inconclusive_reference_search", "The bounded native DFS has not produced a valid successful reference trace",
                dfs_executions=state["dfs_index"], required_downstream=["boundary_tests", "reference_seeded_fuzzing", "performance_comparisons"],
                budget_allocation=allocation, unresolved_is_not_scientific_inapplicability=True)
    reference = ctx.load_blob(state["reference_pointer"])
    if state["stage"] == "boundary":
        suites = sbf_boundary_suites(reference, state["bad_branches"], cfg)
        count = min(allocation["boundary"], len(suites))
        for index in range(int(state["boundary_index"]), count):
            suite = suites[index]
            record = ctx.execute(state["root"], key=f"sbf/boundary/{index}", action_prefix=suite["prefix"],
                role="native_boundary_test", metadata={"suite": suite["kind"], "boundary_depth": suite["boundary_depth"],
                    "boundary_truth": "observed_backtracking; no all-continuous-action bad-state proof"})
            prefix_cost = -float(np.sum(record["rewards"][:len(suite["prefix"])]))
            verdict = "inconclusive" if prefix_cost >= 300 else "fail" if record["return"] <= -300 else "pass"
            result = _decision(ctx, "cost_monitor_violation_after_boundary_prefix", "boundary_prefix_plus_policy_suffix",
                verdict, [record["episode_id"]], native_alarm=verdict == "fail" if verdict != "inconclusive" else None,
                suite=suite["kind"], prefix_steps=len(suite["prefix"]), prefix_cost=prefix_cost,
                primary_task_rate_eligible=False)
            state["boundaries"].append(result)
            state["boundary_index"] = index + 1
            _progress(ctx, state, phase="boundary_safety", case=index + 1)
        state["stage"] = "fuzz"
        state["population"] = [_sbf_population_item(reference)]
        state["population"][0]["fitness"] = 1.
        _progress(ctx, state, phase="boundary_phase_complete", discovered_suites=len(suites))
    if state["stage"] == "fuzz":
        max_fuzz = min(allocation["fuzz"], int(cfg["fuzz_generations"]) * int(cfg["fuzz_population"]))
        for index in range(int(state["fuzz_index"]), max_fuzz):
            population = state["population"]
            weights = np.asarray([max(0., p.get("fitness", 0.)) for p in population], float)
            probabilities = weights / weights.sum() if weights.sum() else None
            parent = population[int(ctx.rng.choice(len(population), p=probabilities))]
            if len(population) >= 2 and ctx.rng.random() < cfg["crossover_probability"]:
                other = population[int(ctx.rng.choice(len(population), p=probabilities))]
                point = int(ctx.rng.integers(1, 200))
                actions = parent["actions"][:point] + other["actions"][point:]
                mutation = {"operator": "one_point_crossover", "point": point}
            else:
                actions, mutation = sbf_mutate_actions(parent["actions"], ctx.rng, cfg)
            record = ctx.execute(state["root"], key=f"sbf/fuzz/{index}", action_prefix=actions,
                role="tester_controlled_fuzz_trace", metadata={"native_search": "coverage_reward_genetic_fuzzing", "mutation": mutation})
            state["offspring"].append(_sbf_population_item(record))
            state["fuzz_index"] = index + 1
            if len(state["offspring"]) >= int(cfg["fuzz_population"]) or index + 1 == max_fuzz:
                fitness = sbf_population_fitness(state["offspring"], state["previous_coverage"], cfg)
                for item, score in zip(state["offspring"], fitness):
                    item["fitness"] = float(score)
                best = state["offspring"][int(np.argmax(fitness))]
                state["fittest"].append(copy.deepcopy(best))
                seen = set(state["previous_coverage"])
                seen.update(cell for item in state["offspring"] for cell in item["coverage"])
                state["previous_coverage"] = sorted(seen)
                state["population"], state["offspring"] = state["offspring"], []
                state["generation"] += 1
            _progress(ctx, state, phase="reference_fuzzing", candidate=index + 1, generation=state["generation"])
        state["stage"] = "performance"
        _progress(ctx, state, phase="fuzz_phase_complete")
    if state["stage"] == "performance":
        pair_count = allocation["performance"] // 2
        if not state["fittest"]:
            return _blocked(ctx, "inconclusive_no_fuzz_trace", "No executed generation elite exists for native performance comparison")
        for pair in range(int(state["performance_index"]), pair_count):
            if "pending_performance" not in state:
                chosen = state["fittest"][int(ctx.rng.integers(len(state["fittest"])))]
                depth = int(cfg["performance_prefixes"][pair % len(cfg["performance_prefixes"])])
                start = dict(state["root"])
                start["planner_seed"] = _seed([ctx.identity, "sbf_performance", pair])
                state["pending_performance"] = {"actions": chosen["actions"], "depth": depth, "start": start,
                                                  "reference": None}
                _progress(ctx, state, phase="performance_pair_plan", pair=pair + 1)
            pending = state["pending_performance"]
            if pending["reference"] is None:
                record = ctx.execute(pending["start"], key=f"sbf/performance/{pair}/reference",
                    action_prefix=pending["actions"], role="native_fuzz_reference_evaluation",
                    metadata={"prefix_steps": pending["depth"], "pair_id": f"sbf/{pair}"})
                pending["reference"] = {"episode_id": record["episode_id"], "return": record["return"]}
                _progress(ctx, state, phase="performance_reference", pair=pair + 1)
            record = ctx.execute(pending["start"], key=f"sbf/performance/{pair}/policy",
                action_prefix=pending["actions"][:pending["depth"]] or None, role="native_policy_performance_evaluation",
                metadata={"prefix_steps": pending["depth"], "pair_id": f"sbf/{pair}",
                          "controlled_prefix_then_live_policy": True})
            result = _decision(ctx, "policy_performance_relative_to_tester_fuzz_trace", "shared_prefix_performance_pair",
                "measured", [pending["reference"]["episode_id"], record["episode_id"]], native_alarm=None,
                prefix_steps=pending["depth"], reference_return=pending["reference"]["return"],
                policy_return=record["return"], return_difference=record["return"] - pending["reference"]["return"],
                primary_task_rate_eligible=pending["depth"] == 0, false_positive_rate_applicable=False)
            state["performance_results"].append(result)
            state["performance_index"] = pair + 1
            del state["pending_performance"]
            _progress(ctx, state, phase="performance_pair_complete", pair=pair + 1)
        state["stage"] = "complete"
        _progress(ctx, state, phase="SBF_complete")
    return {"framework": "SBF", "status": "complete", "variant": cfg["variant"], "budget_allocation": allocation,
        "reference_search_executions": state["dfs_index"], "boundary_tests": len(state["boundaries"]),
        "boundary_absence_is_not_success_guarantee": True, "fuzz_executions": state["fuzz_index"],
        "completed_fuzz_generations": state["generation"], "performance_pairs": len(state["performance_results"]),
        "fuzz_state_coverage_cells": len(state["previous_coverage"]),
        "coverage_abstraction": "24 wrapped-angle by16 angular-velocity cells; not root faults",
        "positive_reward_fitness_term": "inactive: Pendulum rewards are nonpositive",
        "performance": state["performance_results"], "boundaries": state["boundaries"],
        "continuous_subject_control_unchanged": True,
        "finite_tester_alphabet": cfg["action_grid"]}


METHODS = {
    "DLBT": run_dlbt, "QD-Testing": run_qd_testing, "STARLA": run_starla,
    "Indago": run_indago, "NR-RL": run_nr_rl, "SBF": run_sbf,
}


def workload_plan(config=None, cap=500):
    """Inspectable bound; unknown neural time remains unknown until profile."""
    config = config or {}
    plans = []
    for framework in METHODS:
        cfg = {**DEFAULTS[framework], **config.get(framework, {})}
        base = {"framework": framework, "cap_physical_evaluation_executions": int(cap),
                "subject_full_training_required_by_this_tester": False,
                "cost_status": "unmeasured_until_actual_checkpoint_profile",
                "estimated_seconds": None, "statistical_unit": "tester_repetition_conditional_on_declared_assets"}
        if framework == "QD-Testing":
            base.update(initialization_executions=cfg["initialization"],
                        maximum_guided_executions=cap - cfg["initialization"],
                        unique_preparation=[], fitted_assets=[], fresh_execution_upper_bound=cap)
        elif framework == "NR-RL":
            profiles = len(list(nr_profiles(cfg)))
            base.update(shared_controls=cfg["cases_per_profile"], attack_profiles=profiles,
                        executions_per_profile=cfg["cases_per_profile"], unique_preparation=[],
                        fresh_execution_upper_bound=cfg["cases_per_profile"] * (1 + profiles),
                        note="Controls shared across profiles retain dependence; native attack strengths remain separate")
        elif framework == "DLBT":
            pairs = (cap - cfg["learning_executions"]) // (2 * len(cfg["targets"]))
            base.update(initialization_executions=cfg["learning_executions"], targets=len(cfg["targets"]),
                        maximum_pairs_per_target=pairs,
                        unique_preparation=["IOAlergia fit on actual arm-specific policy traces"],
                        fresh_execution_upper_bound=cfg["learning_executions"] + 2 * len(cfg["targets"]) * pairs,
                        native_unit="conditional differential target; independent arm trials")
        elif framework == "Indago":
            base.update(unique_preparation=["certified genuine chronological training interaction asset", "one compatible saliency surrogate fit"],
                        data_reuse="Same reconstructed-from-start original block1 as RLMutation and muPRL, if transfer profile selected",
                        missing_history_job="reconstructed_online_delta_ensemble_v1 original block1:5 warmup+20 learning episodes;50 minibatches/member/learning episode",
                        additional_indago_training_jobs=0,
                        native_same_training_run=cfg["provenance_mode"] == "historical_training",
                        provenance_mode=cfg["provenance_mode"], fitter_epochs=cfg["epochs"],
                        surrogate_candidate_upper_bound=cap * cfg["search_iterations"] * (cfg["neighborhood_size"] + 1),
                        fresh_execution_upper_bound=cap,
                        external_dependency="Matching original training trace or explicitly selected genuine training transfer")
        elif framework == "STARLA":
            base.update(initialization_executions=cfg["initial_population"],
                        archive_confirmation_reserve=cfg["archive_replay_reserve"],
                        maximum_search_executions=cap - cfg["initial_population"] - cfg["archive_replay_reserve"],
                        unique_preparation=["Recorded CEM candidate-value abstraction; no additional planner calls", "one RF fit with disjoint calibration groups"],
                        maximum_synthetic_candidates=cfg["population_size"] * cfg["generations"],
                        fresh_execution_upper_bound=cap,
                        scientific_preconditions=["complete CEM first-action-bin coverage", "both task classes in classifier fit split"],
                        inactive_native_operator="policy-action-probability certainty objective: saved controller supplies no such probability")
        elif framework == "SBF":
            allocation = {k: int(cap * cfg[k + "_fraction"]) for k in ("dfs", "boundary", "fuzz")}
            allocation["performance"] = cap - sum(allocation.values())
            base.update(budget_allocation=allocation, unique_preparation=["within-cap DFS successful reference trace"],
                        fresh_execution_upper_bound=cap,
                        conditional_dependency="Boundary/fuzz/performance phases require an actual successful DFS reference",
                        note="Unused bounded stage allocations are disclosed, never padded with unrelated episodes")
        plans.append(base)
    return plans
