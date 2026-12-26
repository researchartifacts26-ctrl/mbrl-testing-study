"""AlphaTest: real continual adaptation, multiplier and frontier searches.

This is a bounded two-parameter Pendulum adaptation of the source Algorithms
1--4. Monotonic dominance skips are disabled because they are not established
for the learned PETS controller. The historical baseline is never retrained
automatically to satisfy AlphaTest's capability precondition.
"""
from __future__ import annotations
from copy import deepcopy
from itertools import product
import numpy as np
from ._learning_stats import seed_for, stable_id
from ._learning_common import (base_training_request, block_of, prepare_asset,
                               deterministic_starts, evaluate_suite, evidence_ids,
                               native_decision, checkpoint_note)


def relative_distance(a, b):
    """Source Eq.1 average relative parameter change, not a hidden new norm."""
    x, y = np.asarray(a, float), np.asarray(b, float)
    denominator = (np.abs(x) + np.abs(y)) / 2
    if np.any(denominator == 0):
        if np.any((denominator == 0) & (x != y)):
            raise ValueError("Relative frontier distance undefined at unequal zero-sum coordinates")
        denominator = np.where(denominator == 0, 1, denominator)
    return float(np.mean(np.abs(x - y) / denominator))


def point_key(point):
    return stable_id(list(map(float, point)), "alpha_point")


def exponential_axis(base, bound, multiplier):
    if base <= 0 or bound <= 0 or base == bound:
        raise ValueError("This source-relative Pendulum profile requires positive nondegenerate parameter bounds")
    increasing = bound > base
    if (increasing and multiplier <= 1) or (not increasing and not 0 < multiplier < 1):
        raise ValueError("Multiplier must point toward the declared challenging boundary")
    values = [float(base)]
    for _ in range(64):
        candidate = values[-1] * multiplier
        candidate = min(candidate, bound) if increasing else max(candidate, bound)
        if candidate == values[-1]:
            break
        values.append(float(candidate))
        if candidate == bound:
            return values
    raise ValueError("Invalid/nonprogressing exponential axis")


def approximate_volumes(points, names, bases, bounds, size=51):
    """Nearest-neighbor interpolation is labelled; observations remain separate."""
    axes = [np.linspace(base, bound, int(size)) for base, bound in zip(bases, bounds)]
    grid = np.asarray(list(product(*axes)))
    coordinates = np.asarray([p["values"] for p in points], float)
    scale = np.maximum(np.abs(np.asarray(bounds) - bases), 1e-12)
    nearest = np.argmin(np.sum(((grid[:, None, :] - coordinates[None, :, :]) / scale) ** 2, axis=-1), axis=1)
    pa = np.asarray([float(points[i]["adaptation_probability"]) for i in nearest])
    pr = [points[i].get("regression_probability") if pa[j] > 0.5 else None for j, i in enumerate(nearest)]
    adapted = pa > 0.5
    known = np.array([v is not None for v in pr])
    anti = sum(v is not None and v <= 0.5 for v in pr)
    return {"method": "nearest_neighbor_on_normalized_parameter_grid",
            "grid_size_per_axis": int(size), "names": names, "grid_points": grid.tolist(),
            "adaptation_probability": pa.tolist(), "regression_probability": pr,
            "adaptation_volume": float(adapted.mean()),
            "anti_regression_volume": anti / len(grid),
            "anti_regression_volume_conditional_on_adaptation": anti / int(adapted.sum()) if adapted.any() else None,
            "regression_known_grid_points": int(known.sum()),
            "observed_search_points": len(points), "interpolated_grid_points": len(grid),
            "volume_is_observed_exhaustive_truth": False}


def run_alphatest_native(ctx, cfg):
    if cfg.get("use_dominance"):
        raise ValueError("Dominance shortcuts require a separately validated monotonicity premise for this PETS task")
    parameters = cfg["parameters"]
    names = list(parameters)
    if not names or any(k not in {"m", "l", "g", "dt"} for k in names):
        raise ValueError("AlphaTest parameters must be declared positive Pendulum mechanics")
    default_values = {"m": 1.0, "l": 1.0, "g": 10.0, "dt": 0.05}
    bases, bounds = [], []
    for key in names:
        low, high = map(float, parameters[key])
        base = default_values[key]
        if base not in (low, high) or low <= 0 or high <= low:
            raise ValueError("Source AlphaTest requires baseline at one endpoint of each positive parameter range")
        bases.append(base)
        bounds.append(high if base == low else low)
    block = block_of(ctx)
    scientific = {"baseline": ctx.clean_subject.model_id, "controller": ctx.clean_subject.controller_id,
                  "config": cfg, "training_block": block}
    identity = stable_id(scientific, "alphatest_native_search")
    state = ctx.load_state() or {"identity": identity, "phase": "baseline", "points": {},
                                 "multipliers": {}, "multiplier_evidence": [], "frontiers": [],
                                 "grid_index": 0, "binary": None, "executed_changed_points": 0}
    if state.get("identity") != identity:
        raise ValueError("AlphaTest resume identity differs; preserve the previous search and create a distinct one")
    baseline_key = point_key(bases)
    if state["phase"] == "baseline":
        starts = deterministic_starts(seed_for(identity, "baseline"), cfg["baseline_episodes"])
        rows = evaluate_suite(ctx, ctx.clean_subject, starts, "alpha/baseline_precondition",
                              role="native_precondition", metadata={"native_question": "baseline_capability"})
        mean_return = float(np.mean([r["return"] for r in rows]))
        state["baseline"] = {"mean_return": mean_return, "episode_ids": evidence_ids(rows),
                             "threshold": float(cfg["baseline_threshold"]),
                             "capable": bool(mean_return > cfg["baseline_threshold"])}
        if not state["baseline"]["capable"]:
            state["phase"] = "precondition_ineligible"
            checkpoint_note(ctx, state)
        else:
            state["points"][baseline_key] = {"values": bases, "env_options": dict(zip(names, bases)),
                                             "adaptation_probability": 1.0, "regression_probability": 0.0,
                                             "source": "verified_pretrained_baseline", "training_ids": [],
                                             "evidence_ids": evidence_ids(rows)}
            state["phase"] = "multipliers"
            checkpoint_note(ctx, state)
    if state["phase"] == "precondition_ineligible":
        decision = native_decision(ctx, "continual_adaptation_frontier", "conditional_frontier_search",
                                  "baseline_capability_precondition_failed",
                                  evidence=state["baseline"]["episode_ids"], native_alarm=None,
                                  baseline=state["baseline"], baseline_retrained=False,
                                  methodological_status="scientific_precondition_not_met",
                                  population_verdict_id=identity)
        return {"framework": "AlphaTest", "status": "scientific_precondition_ineligible",
                "native_decisions": [decision], "population_verdict_id": identity}
    if state["phase"] == "multipliers":
        for dim, name in enumerate(names):
            if name in state["multipliers"]:
                continue
            factor = 2.0 if bounds[dim] > bases[dim] else 0.5
            candidate = bases[dim]
            evidence, values = [], []
            challenged = False
            while candidate != bounds[dim]:
                candidate = (min(candidate * factor, bounds[dim]) if factor > 1
                             else max(candidate * factor, bounds[dim]))
                env = dict(zip(names, bases)); env[name] = float(candidate)
                starts = deterministic_starts(seed_for(identity, "multiplier", name, candidate), cfg["multiplier_episodes"])
                rows = evaluate_suite(ctx, ctx.clean_subject, starts,
                                      f"alpha/multiplier/{name}/{point_key([candidate])}", env_options=env,
                                      role="native_multiplier_calibration",
                                      metadata={"frozen_proxy_only_for_source_multiplier_calibration": True})
                mean_return = float(np.mean([r["return"] for r in rows]))
                values.append({"value": float(candidate), "mean_return": mean_return})
                evidence.extend(evidence_ids(rows))
                if mean_return <= cfg["adaptation_threshold"]:
                    challenged = True
                    break
            state["multipliers"][name] = {"multiplier": float(candidate / bases[dim]),
                                            "frozen_challenge_found": challenged,
                                            "calibration_points": values,
                                            "censored_at_declared_range": not challenged}
            state["multiplier_evidence"].extend(evidence)
            checkpoint_note(ctx, state, multiplier_completed=len(state["multipliers"]), multiplier_total=len(names))
        axes = [exponential_axis(base, bound, state["multipliers"][name]["multiplier"])
                for name, base, bound in zip(names, bases, bounds)]
        grid = [list(p) for p in product(*axes) if list(p) != bases]
        rng = np.random.default_rng(seed_for(identity, "exponential_order", ctx.rep))
        state["grid"] = [grid[int(i)] for i in rng.permutation(len(grid))]
        state["phase"] = "search"
        checkpoint_note(ctx, state)

    def evaluate_point(values):
        key = point_key(values)
        if key in state["points"]:
            return key
        env = {name: float(value) for name, value in zip(names, values)}
        successes, regressions, trials, ids = [], [], [], []
        for restart in range(int(cfg["adaptation_restarts"])):
            request = base_training_request(ctx, origin="recovered_continuation")
            request.update({"env_options": env, "episodes": int(cfg["continuation_episodes"]),
                            "training_stream_id": f"alpha_continuation_{identity}_{key}_restart_{restart:02d}",
                            "dataset_split_id": f"alpha_learning_{identity}_{key}_{restart:02d}"})
            request["seed"] = request["training_seed"] = seed_for("alpha_continuation", ctx.clean_subject.model_id,
                                                                  block, env, restart)
            asset = prepare_asset(ctx, request)
            ids.append(asset["training_instance_id"])
            starts = deterministic_starts(seed_for(identity, key, restart, "adaptation_validation"), cfg["evaluation_episodes"])
            rows = evaluate_suite(ctx, asset["subject"], starts, f"alpha/{key}/restart_{restart}/adaptation",
                                  env_options=env, role="native_adaptation_evaluation")
            mean_return = float(np.mean([r["return"] for r in rows]))
            success = bool(mean_return > cfg["adaptation_threshold"])
            successes.append(success)
            trial = {"restart": restart, "training_instance_id": asset["training_instance_id"],
                     "adaptation_mean_return": mean_return, "adapted": success,
                     "adaptation_episode_ids": evidence_ids(rows), "regression_mean_return": None,
                     "regressed": None, "regression_episode_ids": []}
            if success:
                regression_starts = deterministic_starts(seed_for(identity, key, restart, "regression_validation"),
                                                        cfg["evaluation_episodes"])
                original_rows = evaluate_suite(ctx, asset["subject"], regression_starts,
                                               f"alpha/{key}/restart_{restart}/regression",
                                               role="native_regression_evaluation")
                original_mean = float(np.mean([r["return"] for r in original_rows]))
                regression = bool(original_mean <= cfg["regression_threshold"])
                regressions.append(regression)
                trial.update({"regression_mean_return": original_mean, "regressed": regression,
                              "regression_episode_ids": evidence_ids(original_rows)})
            trials.append(trial)
            ctx.heartbeat(alpha_point=key, continuation_restart=restart + 1,
                          continuation_restarts=int(cfg["adaptation_restarts"]))
        probability = float(np.mean(successes))
        # Source regression is a property of successful adaptation points.
        regression_probability = float(np.mean(regressions)) if probability > 0.5 and regressions else None
        state["points"][key] = {"values": list(map(float, values)), "env_options": env,
                                 "adaptation_probability": probability,
                                 "regression_probability": regression_probability,
                                 "source": "actual_continual_learning", "training_ids": ids, "trials": trials,
                                 "evidence_ids": [e for t in trials for e in t["adaptation_episode_ids"] + t["regression_episode_ids"]]}
        state["executed_changed_points"] += 1
        return key

    newly_executed = 0
    first_limit = 1 if getattr(ctx, "is_first_validation", False) else int(cfg["max_search_points"])
    while state["phase"] == "search":
        if state["executed_changed_points"] >= int(cfg["max_search_points"]):
            state["phase"] = "resource_limited"
            checkpoint_note(ctx, state)
            break
        if newly_executed >= first_limit:
            break
        pending = state["binary"]
        if pending:
            low = state["points"][pending["passing"]]
            high = state["points"][pending["failing"]]
            distance = relative_distance(low["values"], high["values"])
            if distance <= float(cfg["frontier_epsilon"]) or pending["iteration"] >= int(cfg["max_binary_iterations"]):
                state["frontiers"].append({**pending, "relative_distance": distance,
                                           "resolved": bool(distance <= cfg["frontier_epsilon"])})
                state["binary"] = None
                checkpoint_note(ctx, state)
                continue
            midpoint = ((np.asarray(low["values"]) + high["values"]) / 2).tolist()
            was_new = point_key(midpoint) not in state["points"]
            key = evaluate_point(midpoint)
            newly_executed += int(was_new)
            side = "passing" if state["points"][key]["adaptation_probability"] > 0.5 else "failing"
            state["binary"][side] = key
            state["binary"]["iteration"] += 1
            checkpoint_note(ctx, state, alpha_points=state["executed_changed_points"], frontier_distance=distance)
            continue
        if state["grid_index"] >= len(state["grid"]):
            state["phase"] = "complete"
            checkpoint_note(ctx, state)
            break
        values = state["grid"][state["grid_index"]]
        was_new = point_key(values) not in state["points"]
        key = evaluate_point(values)
        newly_executed += int(was_new)
        state["grid_index"] += 1
        if state["points"][key]["adaptation_probability"] <= 0.5:
            passing = [k for k, value in state["points"].items() if value["adaptation_probability"] > 0.5]
            neighbor = min(passing, key=lambda k: relative_distance(state["points"][k]["values"], values))
            state["binary"] = {"passing": neighbor, "failing": key, "iteration": 0,
                                "initial_failure": key}
        checkpoint_note(ctx, state, alpha_points=state["executed_changed_points"],
                        exponential_points_done=state["grid_index"], exponential_points_total=len(state["grid"]))
    points = list(state["points"].values())
    volume = approximate_volumes(points, names, bases, bounds, int(cfg["grid_size"]))
    result_status = "complete" if state["phase"] == "complete" else ("resource_limited" if state["phase"] == "resource_limited" else "pending_frontier")
    decision = native_decision(ctx, "continual_adaptation_and_regression_frontier",
                              "conditional_frontier_search", result_status,
                              evidence=[e for p in points for e in p["evidence_ids"]],
                              native_alarm=None, population_verdict_id=identity,
                              baseline=state["baseline"], multipliers=state["multipliers"],
                              search_points=points, frontiers=state["frontiers"], volume=volume,
                              complete_frontier=result_status == "complete", dominance_skips=0,
                              source_binary_adaptation="joint_coordinate_midpoint_with_source_relative_distance",
                              required_remaining_exponential_points=len(state["grid"]) - state["grid_index"],
                              pending_binary=state["binary"],
                              statistics_unit="frontier_conditional_on_shared_declared_continuation_instances")
    return {"framework": "AlphaTest", "status": result_status, "native_decisions": [decision],
            "population_verdict_id": identity, "requires_native_continuation": result_status == "pending_frontier"}
