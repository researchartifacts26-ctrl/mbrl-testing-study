"""AlphaTest's continual-learning frontier procedure for Dyna-Q / Taxi.

Implements the multiplier, exponential and binary searches, and simultaneous
neighbor interpolation in Biagiola and Tonella, Algorithms 1--4 and Section
3.4. Taxi parameters and success predicates are explicit study adaptations.
"""

from itertools import product
from time import perf_counter, process_time

import numpy as np

from study_io import digest, stable_seed


def default_settings():
    return {
        "reliability_min": 0.1, "step_cost_max": 8.0,
        "adaptation_episodes": 800, "adaptation_restarts": 3,
        "evaluation_starts": 60, "multiplier_evaluation_starts": 30,
        "adaptation_delivery_threshold": 0.8, "regression_delivery_threshold": 0.95,
        "frontier_epsilon": 0.05, "max_search_points": 64,
        "max_binary_iterations": 32, "grid_size": 100,
        "use_dominance": False,
    }


def environment_for(point):
    reliability, step_cost = map(float, point)
    if not 0 <= reliability <= 1 or step_cost <= 0:
        raise ValueError("Illegal Taxi control reliability or step cost")
    return {"slip_probability": 1.0 - reliability, "step_reward": -step_cost,
            "reward_scale": 1.0}


def relative_distance(left, right):
    left, right = np.asarray(left, float), np.asarray(right, float)
    denominator = (np.abs(left) + np.abs(right)) / 2
    terms = np.divide(np.abs(left - right), denominator,
                      out=np.zeros_like(left), where=denominator > 0)
    return float(terms.mean())


def dominates(left, right):
    """A lower reliability or a higher step cost is the declared hard direction."""
    a = np.asarray([-left[0], left[1]], float)
    b = np.asarray([-right[0], right[1]], float)
    return bool(np.all(a >= b) and np.any(a > b))


def exponential_values(start, boundary, multiplier):
    if start <= 0 or boundary <= 0 or multiplier <= 0 or multiplier == 1:
        raise ValueError("AlphaTest uses positive values and a nonunit multiplier")
    decreasing = boundary < start
    if (decreasing and multiplier >= 1) or (not decreasing and multiplier <= 1):
        raise ValueError("Multiplier points away from its declared boundary")
    values = [float(start)]
    while values[-1] != boundary:
        candidate = values[-1] * multiplier
        candidate = max(boundary, candidate) if decreasing else min(boundary, candidate)
        candidate = float(candidate)
        if candidate == values[-1]:
            break
        values.append(candidate)
    return values


def interpolate_neighbors(grid):
    """Source Section 3.4: simultaneous means of the eight adjacent cells."""
    result = np.asarray(grid, float).copy()
    if result.ndim != 2 or not np.isfinite(result).any():
        raise ValueError("Grid interpolation needs a two-dimensional grid with observed points")
    rows, columns = result.shape
    while np.isnan(result).any():
        old = result.copy()
        sums, counts = np.zeros_like(old), np.zeros_like(old)
        for dr, dc in product((-1, 0, 1), repeat=2):
            if dr == dc == 0:
                continue
            src_r = slice(max(0, dr), min(rows, rows + dr))
            src_c = slice(max(0, dc), min(columns, columns + dc))
            dst_r = slice(max(0, -dr), min(rows, rows - dr))
            dst_c = slice(max(0, -dc), min(columns, columns - dc))
            values = old[src_r, src_c]
            present = np.isfinite(values)
            sums[dst_r, dst_c] += np.where(present, values, 0)
            counts[dst_r, dst_c] += present
        fill = np.isnan(old) & (counts > 0)
        if not fill.any():
            raise RuntimeError("The search grid has an unreachable interpolation component")
        result[fill] = sums[fill] / counts[fill]
    return result


def build_volume(points, reliability_min, step_cost_max, grid_size=100):
    if grid_size < 2:
        raise ValueError("A frontier grid needs at least two cells per dimension")
    adaptation_lists, regression_lists = {}, {}
    lo, hi = np.asarray([reliability_min, 1.0]), np.asarray([1.0, step_cost_max])
    if np.any(hi <= lo):
        raise ValueError("Each frontier parameter must have a nonzero range")
    for point in points:
        position = np.rint((np.asarray(point["parameters"]) - lo) / (hi - lo) * (grid_size - 1)).astype(int)
        index = tuple(np.clip(position, 0, grid_size - 1))
        adaptation_lists.setdefault(index, []).append(float(point["adaptation_probability"]))
        if point["regression_probability"] is not None:
            regression_lists.setdefault(index, []).append(float(point["regression_probability"]))
    adaptation = np.full((grid_size, grid_size), np.nan)
    regression = np.full_like(adaptation, np.nan)
    for index, values in adaptation_lists.items():
        adaptation[index] = float(np.mean(values))
    for index, values in regression_lists.items():
        regression[index] = float(np.mean(values))
    observed_a, observed_r = np.isfinite(adaptation), np.isfinite(regression)
    adaptation = interpolate_neighbors(adaptation)
    regression = interpolate_neighbors(regression) if observed_r.any() else regression
    adapted = adaptation > 0.5
    retained = adapted & (regression <= 0.5)
    return {
        "reliability_axis": np.linspace(reliability_min, 1.0, grid_size).tolist(),
        "step_cost_axis": np.linspace(1.0, step_cost_max, grid_size).tolist(),
        "adaptation_probability_grid": adaptation.tolist(),
        "regression_probability_grid": [[float(x) if np.isfinite(x) else None for x in row]
                                         for row in regression],
        "adaptation_observed_cell_mask": observed_a.tolist(),
        "regression_observed_cell_mask": observed_r.tolist(),
        "adaptation_volume_estimate": float(np.mean(adapted)),
        "anti_regression_volume_estimate": float(np.mean(retained)) if observed_r.any() else None,
        "anti_regression_fraction_within_adapted_region": float(retained.sum() / adapted.sum())
        if observed_r.any() and adapted.any() else None,
        "grid_points": int(adaptation.size), "observed_adaptation_cells": int(observed_a.sum()),
        "interpolation": "simultaneous eight-neighbor mean propagation; source Section3.4",
        "estimated_not_executed": True,
    }


def _point_key(parameters):
    return digest([round(float(x), 12) for x in parameters])[:20]


def run_alphatest(ctx):
    from learning_frameworks import block_seed
    from learning_support import train

    settings = default_settings()
    settings.update(ctx.settings)
    lower = float(settings["reliability_min"])
    upper = float(settings["step_cost_max"])
    if not 0 < lower < 1 or upper <= 1:
        raise ValueError("AlphaTest needs 0 < reliability_min < 1 and step_cost_max > 1")
    if settings["adaptation_restarts"] < 1 or settings["evaluation_starts"] < 1:
        raise ValueError("AlphaTest needs independent continuation runs and evaluation episodes")
    source = ctx.training_state
    source_is_primary = source is not None and np.array_equal(np.asarray(source["q"], dtype=np.float32), ctx.q)
    if source is None:
        source = train(ctx, "alphatest/base", seed=block_seed(ctx, "AlphaTest/base"))
    if not source.get("observed_pairs"):
        raise ValueError("AlphaTest requires a complete learned Dyna-Q model and Q checkpoint")
    source_hash = digest({k: v for k, v in source.items() if not k.startswith("_")})
    source_id = source.get("_training_id", source_hash)
    lineage = {"source_training_id": source_id, "source_checkpoint_sha256": source_hash,
               "intervention_scope": "continuation_from_prepared_checkpoint",
               "source_policy_origin": "primary_subject" if source_is_primary else "derived_trained_policy",
               "prepared_condition": ctx.condition,
               "fault_operator_reapplied_during_continuation": False}
    rng = np.random.default_rng(block_seed(ctx, "AlphaTest/search"))
    initial = [1.0, 1.0]
    points = {}
    frontiers = []
    inferred_points = []
    stopped = "exponential_candidates_exhausted"

    def evaluate_policy(key, q, parameters, count, role, training_id=None,
                        policy_origin="derived_trained_policy"):
        local = np.random.default_rng(block_seed(ctx, "AlphaTest/evaluation/" + key))
        episodes = [ctx.evaluate(key + f"/{i:04d}", int(start), q=q, role=role,
                                policy_origin=policy_origin,
                                environment=environment_for(parameters),
                                metadata={"parameters": parameters, **lineage,
                                          "training_id": training_id or source_id})
                    for i, start in enumerate(local.choice(ctx.valid_states, int(count), replace=True))]
        return {"delivery_rate": float(np.mean([e["outcome"]["delivered"] for e in episodes])),
                "success_rate": float(np.mean([e["outcome"].get("success", False) for e in episodes])),
                "mean_return": float(np.mean([e["return"] for e in episodes])),
                "episode_ids": [e["episode_id"] for e in episodes]}

    baseline = evaluate_policy("alphatest/baseline", source["q"], initial,
                               settings["evaluation_starts"], "adaptation_baseline",
                               policy_origin=lineage["source_policy_origin"])
    baseline_passes = baseline["delivery_rate"] >= settings["regression_delivery_threshold"]
    ctx.decision("alphatest/baseline_precondition", {
        "framework": "AlphaTest", "claim": "initial_trained_agent_meets_original_environment_requirement",
        "unit": "plasticity_precondition", "native_alarm": not baseline_passes,
        "evidence_episode_ids": baseline["episode_ids"], "baseline_training_id": source_id,
        **lineage,
        "delivery_rate": baseline["delivery_rate"], "threshold": settings["regression_delivery_threshold"],
        "task_failure_claim": False,
    })
    if not baseline_passes:
        result = {"framework": "AlphaTest", "status": "native_precondition_failed",
                  **lineage,
                  "baseline": baseline, "frontier": None, "plasticity_estimate_available": False,
                  "reason": "A trained baseline meeting the initial requirement is a source precondition."}
        ctx.save("alphatest/result", result)
        return result
    initial_point = {"parameters": initial, "adaptation_probability": 1.0,
                     "regression_probability": 0.0, "inferred": False,
                     "baseline_training_id": source_id, "trials": [], "baseline_evaluation": baseline}
    points[_point_key(initial)] = initial_point

    def infer(parameters):
        if not settings["use_dominance"]:
            return None
        for existing in points.values():
            if (existing["adaptation_probability"] > 0.5 and dominates(existing["parameters"], parameters)) or (
                existing["adaptation_probability"] <= 0.5 and dominates(parameters, existing["parameters"])):
                return {"parameters": list(parameters),
                        "adaptation_probability": existing["adaptation_probability"],
                        "regression_probability": existing["regression_probability"],
                        "inferred": True, "inferred_from": existing["parameters"], "trials": []}
        return None

    def execute_point(parameters):
        key = _point_key(parameters)
        if key in points:
            return points[key]
        cached = ctx.load("alphatest/points/" + key)
        if cached is not None:
            points[key] = cached
            return cached
        guessed = infer(parameters)
        if guessed is not None:
            inferred_points.append(guessed)
            points[key] = guessed
            ctx.save("alphatest/points/" + key, guessed)
            return guessed
        trials = []
        for j in range(int(settings["adaptation_restarts"])):
            trial_key = f"alphatest/point_{key}/clone_{j:02d}"
            continuation = train(
                ctx, trial_key,
                config={"episodes": int(settings["adaptation_episodes"]),
                        "epsilon_start": max(0.01, float(source["epsilon"])),
                        "epsilon_end": 0.01,
                        "epsilon_decay_episodes": max(1, int(settings["adaptation_episodes"]) // 2)},
                seed=block_seed(ctx, f"AlphaTest/continuation/{key}/{j}"),
                initial_state=source, environment=environment_for(parameters),
            )
            adaptation = evaluate_policy(trial_key + "/adaptation", continuation["q"], parameters,
                                         settings["evaluation_starts"], "adapted_trained_policy",
                                         continuation["_training_id"])
            passed = adaptation["delivery_rate"] >= settings["adaptation_delivery_threshold"]
            regression = None
            if passed:
                regression = evaluate_policy(trial_key + "/regression", continuation["q"], initial,
                                             settings["evaluation_starts"], "regression_on_original_environment",
                                             continuation["_training_id"])
            trial = {"training_id": continuation["_training_id"], "adaptation": adaptation,
                     "adapted": bool(passed), "regression": regression,
                     "regressed": bool(regression["delivery_rate"] < settings["regression_delivery_threshold"])
                     if regression is not None else None}
            trials.append(trial)
            ctx.decision(trial_key + "/decision", {
                "framework": "AlphaTest", "claim": "continued_learning_adaptation_and_regression",
                "unit": "continuation_trial", "native_alarm": not passed or trial["regressed"] is True,
                "evidence_episode_ids": adaptation["episode_ids"] +
                (regression["episode_ids"] if regression is not None else []),
                "parameters": list(parameters), "continuation_training_id": continuation["_training_id"],
                **lineage,
                "adapted": bool(passed), "regressed": trial["regressed"],
                "adaptation_threshold": settings["adaptation_delivery_threshold"],
                "regression_threshold": settings["regression_delivery_threshold"],
                "task_failure_claim": False,
            })
            ctx.flush()
        successful = [trial for trial in trials if trial["adapted"]]
        probability = len(successful) / len(trials)
        # Source reports regression probability only for search points that adapt
        # in a majority of continuation trials, and over the successful trials.
        regression_probability = (float(np.mean([t["regressed"] for t in successful]))
                                  if probability > 0.5 else None)
        point = {"parameters": list(parameters), "adaptation_probability": probability,
                 "regression_probability": regression_probability, "inferred": False, "trials": trials}
        points[key] = point
        ctx.save("alphatest/points/" + key, point)
        return point

    multipliers = []
    for dimension, boundary, factor in ((0, lower, 0.5), (1, upper, 2.0)):
        point = initial.copy()
        failure_found = False
        while point[dimension] != boundary:
            value = point[dimension] * factor
            point[dimension] = max(boundary, value) if dimension == 0 else min(boundary, value)
            result = evaluate_policy(f"alphatest/multiplier/{dimension}/{_point_key(point)}",
                                     source["q"], point, settings["multiplier_evaluation_starts"],
                                     "multiplier_calibration_trained_policy",
                                     policy_origin=lineage["source_policy_origin"])
            if result["delivery_rate"] < settings["adaptation_delivery_threshold"]:
                failure_found = True
                break
        multiplier = point[dimension] / initial[dimension]
        multipliers.append(multiplier)
        ctx.save(f"alphatest/multiplier_{dimension}", {
            "dimension": dimension, "value": multiplier, "failure_found": failure_found,
            "boundary_reached": point[dimension] == boundary,
            "bounds_extended": False, "reason": "Prespecified legal Taxi parameter domain",
        })
    values = [exponential_values(1.0, lower, multipliers[0]),
              exponential_values(1.0, upper, multipliers[1])]
    candidates = [list(p) for p in product(*values) if list(p) != initial]
    order = rng.permutation(len(candidates)).tolist()
    candidate_count = len(candidates)
    executed_candidates = 0
    for candidate_index in order:
        if len(points) >= int(settings["max_search_points"]):
            stopped = "search_point_budget_reached"
            break
        failed = execute_point(candidates[candidate_index])
        executed_candidates += 1
        if failed["adaptation_probability"] > 0.5:
            continue
        passed = initial_point
        iterations = 0
        while relative_distance(passed["parameters"], failed["parameters"]) > settings["frontier_epsilon"]:
            if iterations >= settings["max_binary_iterations"] or len(points) >= settings["max_search_points"]:
                break
            proposal = None
            # Source Algorithm4 chooses one endpoint and changes one coordinate.
            # Enumerating the finite possible proposals avoids an infinite retry
            # loop when the random choices repeatedly reproduce existing points.
            available = []
            for endpoint in (passed, failed):
                for dimension in (0, 1):
                    p = list(endpoint["parameters"])
                    p[dimension] = (passed["parameters"][dimension] + failed["parameters"][dimension]) / 2
                    if _point_key(p) not in points:
                        available.append(p)
            if not available:
                break
            proposal = available[int(rng.integers(len(available)))]
            point = execute_point(proposal)
            if point["adaptation_probability"] > 0.5:
                passed = point
            else:
                failed = point
            iterations += 1
        distance = relative_distance(passed["parameters"], failed["parameters"])
        frontier = {"successful": passed["parameters"], "unsuccessful": failed["parameters"],
                    "distance": distance, "epsilon": settings["frontier_epsilon"],
                    "resolved": distance <= settings["frontier_epsilon"], "binary_iterations": iterations}
        frontiers.append(frontier)
        ctx.save(f"alphatest/frontier_{len(frontiers):03d}", frontier)
    before, cpu = perf_counter(), process_time()
    volume = build_volume(list(points.values()), lower, upper, int(settings["grid_size"]))
    ctx.note_cost("alphatest/volume", "native_frontier_interpolation", perf_counter() - before,
                  process_time() - cpu, {"grid_points": volume["grid_points"]})
    result = {
        "framework": "AlphaTest", "status": "complete", "stop_reason": stopped,
        "variant": "continual_DynaQ_exponential_binary_frontier",
        "baseline_training_id": source_id, "initial_baseline": baseline,
        **lineage,
        "search_points": list(points.values()), "frontiers": frontiers, "volume": volume,
        "exponential_candidates": candidate_count, "processed_exponential_candidates": executed_candidates,
        "search_domain_exhausted": executed_candidates == candidate_count,
        "inferred_search_points": len(inferred_points), "settings": settings,
        "native_unit": "environment_parameter_search_point",
    }
    ctx.decision("alphatest/frontier_summary", {
        "framework": "AlphaTest", "claim": "plasticity_in_declared_environment_parameter_domain",
        "unit": "plasticity_assay", "native_alarm": None, "evidence_episode_ids": [],
        "adaptation_volume_estimate": volume["adaptation_volume_estimate"],
        "anti_regression_volume_estimate": volume["anti_regression_volume_estimate"],
        "search_point_count": len(points), "resolved_frontiers": sum(f["resolved"] for f in frontiers),
        "stop_reason": stopped, "task_failure_claim": False,
        **lineage,
        "interpretation": "Continuous capability measures; no universal internal-fault classifier.",
    })
    ctx.save("alphatest/result", result)
    return {k: v for k, v in result.items() if k not in {"volume", "search_points"}}
