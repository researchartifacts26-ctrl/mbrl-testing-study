"""Tabular CUSUM-RL from Li et al., Sections 3.1--3.3, Equations 7--14.

This tests stationarity of the environment's optimal Q function. It does not
test whether the agent's stored Q table, learned model, or planner is faulty.
The trained agent supplies an explicitly exploratory auxiliary behavior policy.
Actual environment transitions form the offline dataset used for fitted Q
iteration and a Gaussian multiplier bootstrap on fitted TD influence terms.
"""

from copy import deepcopy
from time import perf_counter, process_time

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from study_io import stable_seed


def default_settings():
    return {"auxiliary_episodes_per_control": 1500, "behavior_epsilon": 0.5,
            "trajectory_limit": 200, "gamma": 0.99,
            "controls": ["stationary", "reward_scale_change"],
            "reward_scale_after_change": 1.25, "change_episode_fraction": 0.5,
            "split_fractions": [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
            "boundary_fraction": 0.1, "bootstrap_samples": 2000,
            "bootstrap_batch": 32, "alpha": 0.05,
            "fqi_tolerance": 1e-10, "fqi_max_iterations": 5000,
            "td_zero_tolerance": 1e-8, "primary_statistic": "maximum",
            "basis": "lookup_all_400_reachable_nonterminal_states_times_6_actions",
            "require_unique_optimum_for_inference": True}


def transition_arrays(records, states):
    """Keep actual chronological transitions; never add an artificial reset edge.

    Intrinsic termination zeroes bootstrap continuation. Time-limit truncation
    does not. This is the declared episodic specialization of the paper's
    continuing Bellman equation. Reset boundaries are retained in episode IDs.
    """
    state_index = {int(state): i for i, state in enumerate(states)}
    rows = []
    for episode, record in enumerate(records):
        for step, item in enumerate(record["trajectory"]):
            state = int(item["state"])
            if state not in state_index:
                raise ValueError("A current state lies outside the prespecified lookup basis")
            terminal = bool(item["terminated"])
            successor = int(item["next_state"])
            if not terminal and successor not in state_index:
                raise ValueError("A nonterminal successor is absent from the lookup basis")
            action = int(item["action"])
            if not 0 <= action < 6:
                raise ValueError("A Taxi action is outside [0, 5]")
            rows.append((state_index[state], action,
                         0 if terminal else state_index[successor], float(item["reward"]),
                         terminal, episode, step))
    if not rows:
        raise ValueError("CUSUM-RL has no actual transitions")
    values = np.asarray(rows, dtype=float)
    return {"state": values[:, 0].astype(np.int32), "action": values[:, 1].astype(np.int8),
            "next_state": values[:, 2].astype(np.int32), "reward": values[:, 3],
            "terminated": values[:, 4].astype(bool), "episode": values[:, 5].astype(np.int32),
            "step": values[:, 6].astype(np.int16), "states": list(map(int, states)),
            "n_actions": 6}


def fit_tabular(data, begin, end, gamma=0.99, tolerance=1e-10, max_iterations=5000):
    """Solve the lookup-basis estimating equation (11) by fitted Q iteration.

    H = n W = sum phi (phi - gamma phi_next_greedy)' is kept sparse. With
    every state-action row observed and gamma < 1 it is diagonally dominant.
    No pseudo-inverse, invented transition, or ridge fills missing support.
    """
    if not 0 <= gamma < 1 or tolerance <= 0 or max_iterations < 1:
        raise ValueError("Invalid fitted-Q settings")
    count_states, actions = len(data["states"]), int(data["n_actions"])
    dimension = count_states * actions
    state, action = data["state"][begin:end], data["action"][begin:end]
    successor, reward = data["next_state"][begin:end], data["reward"][begin:end]
    terminal = data["terminated"][begin:end]
    pair = state * actions + action
    counts = np.bincount(pair, minlength=dimension)
    coverage = {"observations": int(len(pair)), "basis_dimension": dimension,
                "observed_state_action_pairs": int(np.count_nonzero(counts)),
                "missing_state_action_pairs": int(np.count_nonzero(counts == 0)),
                "minimum_pair_count": int(counts.min()),
                "pair_counts_below_five": int(np.count_nonzero(counts < 5)),
                "missing_pair_indices": np.flatnonzero(counts == 0).astype(int).tolist()}
    if np.any(counts == 0):
        return {"identified": False, "coverage": coverage,
                "reason": "lookup_estimator_not_identified_due_to_missing_state_action_support"}
    q = np.zeros((count_states, actions), dtype=float)
    converged, error = False, None
    for iteration in range(1, int(max_iterations) + 1):
        target = reward + gamma * (~terminal) * np.max(q[successor], axis=1)
        updated = (np.bincount(pair, weights=target, minlength=dimension) / counts).reshape(q.shape)
        error = float(np.max(np.abs(updated - q)))
        q = updated
        if error <= tolerance:
            converged = True
            break
    if not converged:
        return {"identified": False, "coverage": coverage, "reason": "fitted_Q_did_not_converge",
                "iterations": iteration, "last_update_norm": error}
    policy = np.argmax(q, axis=1)
    next_pair = successor * actions + policy[successor]
    active = ~terminal
    continuation = sparse.coo_matrix((np.full(int(np.sum(active)), gamma),
                                      (pair[active], next_pair[active])), shape=(dimension, dimension)).tocsc()
    hessian = sparse.diags(counts.astype(float), format="csc") - continuation
    factor = splu(hessian)
    residual = reward + gamma * active * np.max(q[successor], axis=1) - q[state, action]
    influence_design = sparse.csr_matrix((residual, (pair, np.arange(len(pair)))),
                                         shape=(dimension, len(pair)))
    tied_states = int(np.sum(np.sum(np.isclose(q, np.max(q, axis=1, keepdims=True),
                                               rtol=0, atol=max(1e-8, tolerance * 10)), axis=1) > 1))
    return {"identified": True, "coverage": coverage, "q": q, "factor": factor,
            "influence_design": influence_design, "iterations": iteration,
            "last_update_norm": error, "maximum_absolute_TD_residual": float(np.max(np.abs(residual))),
            "rms_TD_residual": float(np.sqrt(np.mean(residual ** 2))),
            "nonunique_greedy_states": tied_states,
            "bellman_equation_residual": float(np.max(np.abs(np.bincount(pair, weights=residual,
                                                                                       minlength=dimension) / counts)))}


def fit_diagnostics(fit):
    return {key: value for key, value in fit.items()
            if key not in {"q", "factor", "influence_design"}}


def tabular_cusum(data, settings, seed, bootstrap_state=None, save_bootstrap=None):
    """Native statistics plus a shared-multiplier max-over-splits bootstrap.

    The maximum statistic (8) is primary; the empirical L1 statistic (7) is
    descriptive/secondary. The same Gaussian multiplier for an observation is
    reused across every split in a bootstrap draw. Refitting Q to sign-flipped
    rewards, or independently bootstrapping each split, is not this procedure.
    """
    total = len(data["state"])
    fractions = [float(x) for x in settings["split_fractions"]]
    epsilon = float(settings["boundary_fraction"])
    if not fractions or any(not epsilon < x < 1 - epsilon for x in fractions):
        raise ValueError("Prespecified CUSUM splits must be inside the removed boundaries")
    split_points = sorted(set(int(total * fraction) for fraction in fractions))
    if not split_points or any(not 0 < point < total for point in split_points):
        raise ValueError("Too few observations for the prespecified CUSUM grid")
    n_states, n_actions = len(data["states"]), int(data["n_actions"])
    all_pairs = data["state"] * n_actions + data["action"]
    weights = np.bincount(all_pairs, minlength=n_states * n_actions) / total
    fits, diagnostics, observed_max, observed_l1 = [], [], [], []
    for point in split_points:
        left = fit_tabular(data, 0, point, settings["gamma"], settings["fqi_tolerance"], settings["fqi_max_iterations"])
        right = fit_tabular(data, point, total, settings["gamma"], settings["fqi_tolerance"], settings["fqi_max_iterations"])
        diagnostic = {"split": point, "fraction": point / total,
                      "before": fit_diagnostics(left), "after": fit_diagnostics(right)}
        if left["identified"] and right["identified"]:
            scale = float(np.sqrt(point * (total - point)) / total)
            difference = np.abs(left["q"].ravel() - right["q"].ravel())
            statistic_max = scale * float(np.max(difference))
            statistic_l1 = scale * float(weights @ difference)
            diagnostic.update(statistic_maximum=statistic_max, statistic_l1=statistic_l1,
                              scale=scale, maximum_Q_difference=float(np.max(difference)))
            fits.append((point, scale, left, right))
            observed_max.append(statistic_max)
            observed_l1.append(statistic_l1)
        diagnostics.append(diagnostic)
    result = {"native_target": "environment_optimal_Q_stationarity", "observations": total,
              "basis_dimension": n_states * n_actions, "split_diagnostics": diagnostics,
              "prespecified_splits": split_points, "identified_splits": len(fits),
              "primary_statistic": "maximum", "secondary_statistic": "empirical_L1",
              "lookup_basis": True, "gamma": settings["gamma"],
              "episodic_terminal_bootstrap_mask": True,
              "stationary_internal_agent_fault_is_a_null_condition": True,
              "native_alarm": None, "p_value": None, "p_value_l1": None,
              "computed_algorithm_alarm": None, "inference_eligible": False,
              "bootstrap_samples_requested": int(settings["bootstrap_samples"]),
              "bootstrap_samples_computed": 0}
    if len(fits) != len(split_points):
        result.update(status="inconclusive_missing_support_or_FQI_convergence",
                      reason="The complete prespecified split family was not identified; no data-selected reduced-family p-value is reported.",
                      statistic_maximum=max(observed_max) if observed_max else None,
                      statistic_l1=max(observed_l1) if observed_l1 else None)
        return result
    result["statistic_maximum"], result["statistic_l1"] = max(observed_max), max(observed_l1)
    result["estimated_change_index_maximum"] = int(fits[int(np.argmax(observed_max))][0])
    result["nonunique_greedy_state_counts"] = [
        {"split": point, "before": left["nonunique_greedy_states"], "after": right["nonunique_greedy_states"]}
        for point, _, left, right in fits]
    degenerate = all(max(left["maximum_absolute_TD_residual"], right["maximum_absolute_TD_residual"])
                     <= float(settings["td_zero_tolerance"]) for _, _, left, right in fits)
    if degenerate:
        result.update(status="inconclusive_degenerate_multiplier_distribution",
                      reason="All fitted TD residuals are numerically zero; a nominal bootstrap p-value is not manufactured.",
                      finite_data_Q_difference=result["statistic_maximum"],
                      identical_estimated_Q_functions=result["statistic_maximum"] <= settings["td_zero_tolerance"])
        return result
    draws = int(settings["bootstrap_samples"])
    batch_size = int(settings["bootstrap_batch"])
    if draws < 19 or batch_size < 1:
        raise ValueError("CUSUM requires at least 19 multiplier draws and a positive batch size")
    rng = np.random.default_rng(seed)
    maxima, integrals = [], []
    if bootstrap_state is not None:
        if bootstrap_state["observations"] != total or bootstrap_state["split_points"] != split_points:
            raise ValueError("The CUSUM bootstrap checkpoint belongs to different observations or splits")
        maxima, integrals = list(bootstrap_state["maxima"]), list(bootstrap_state["integrals"])
        if len(maxima) != len(integrals) or not 0 <= len(maxima) <= draws:
            raise ValueError("Malformed CUSUM bootstrap checkpoint")
        rng.bit_generator.state = deepcopy(bootstrap_state["rng"])
    while len(maxima) < draws:
        count = min(batch_size, draws - len(maxima))
        noise = rng.standard_normal((total, count))
        maximum, integral = np.zeros(count), np.zeros(count)
        for point, scale, left, right in fits:
            # nW is used, so the equation's division by n cancels exactly.
            left_sample = left["factor"].solve(np.asarray(left["influence_design"] @ noise[:point]))
            right_sample = right["factor"].solve(np.asarray(right["influence_design"] @ noise[point:]))
            delta = np.abs(left_sample - right_sample)
            maximum = np.maximum(maximum, scale * np.max(delta, axis=0))
            integral = np.maximum(integral, scale * (weights @ delta))
        maxima.extend(maximum.tolist())
        integrals.extend(integral.tolist())
        if save_bootstrap is not None:
            save_bootstrap({"observations": total, "split_points": split_points,
                            "maxima": maxima, "integrals": integrals,
                            "rng": deepcopy(rng.bit_generator.state)})
    # Conservative finite-Monte-Carlo tail counts. Strict '>' gives p=0 in
    # deterministic ties; plus-one and '>=' avoid that implementation defect.
    p_value = (1 + sum(value >= result["statistic_maximum"] for value in maxima)) / (draws + 1)
    p_l1 = (1 + sum(value >= result["statistic_l1"] for value in integrals)) / (draws + 1)
    ties = any(left["nonunique_greedy_states"] or right["nonunique_greedy_states"] for _, _, left, right in fits)
    eligible = not (ties and settings["require_unique_optimum_for_inference"])
    result.update(bootstrap_samples_computed=draws, p_value=float(p_value), p_value_l1=float(p_l1),
                  critical_value_maximum=float(np.quantile(maxima, 1 - settings["alpha"], method="higher")),
                  computed_algorithm_alarm=bool(p_value < settings["alpha"]),
                  native_alarm=bool(p_value < settings["alpha"]) if eligible else None,
                  inference_eligible=eligible, alpha=settings["alpha"],
                  status="computed" if eligible else "inconclusive_unique_optimum_assumption",
                  optimal_action_ties_present=ties,
                  reason=("Native fitted-Q multiplier procedure completed; finite-sample calibration remains empirical."
                          if eligible else "The source's unique-optimal-policy linearization assumption is violated by fitted action ties; the computed statistic and bootstrap tail are retained as diagnostics."))
    return result


def run_cusum(ctx):
    settings = {**default_settings(), **ctx.settings}
    controls = list(settings["controls"])
    if not controls or len(controls) != len(set(controls)) or set(controls) - {"stationary", "reward_scale_change"}:
        raise ValueError("Unknown CUSUM validation control")
    for key in ("auxiliary_episodes_per_control", "trajectory_limit", "bootstrap_samples", "bootstrap_batch", "fqi_max_iterations"):
        if isinstance(settings[key], bool) or int(settings[key]) != settings[key] or settings[key] <= 0:
            raise ValueError(f"CUSUM-RL {key} must be a positive integer")
    if not 0 < settings["alpha"] < 1 or settings["primary_statistic"] != "maximum":
        raise ValueError("The declared primary CUSUM statistic is the maximum, at 0 < alpha < 1")
    if settings["basis"] != default_settings()["basis"] or not isinstance(settings["require_unique_optimum_for_inference"], bool):
        raise ValueError("Invalid lookup basis or inference-eligibility setting")
    episodes, limit = int(settings["auxiliary_episodes_per_control"]), int(settings["trajectory_limit"])
    epsilon = float(settings["behavior_epsilon"])
    if episodes < 2 or not 1 <= limit <= 200 or not 0 < epsilon <= 1:
        raise ValueError("CUSUM needs positive auxiliary exploration and at least two trajectories")
    change = int(episodes * float(settings["change_episode_fraction"]))
    if not 0 < change < episodes or settings["reward_scale_after_change"] <= 0:
        raise ValueError("Invalid controlled reward-change settings")
    summaries = []
    for control in controls:
        rng = np.random.default_rng(stable_seed(ctx.seed, "CUSUM-RL", control, "starts"))
        saved = ctx.load(f"cusum/{control}/result")
        if saved is None:
            records = []
            for index in range(episodes):
                state = int(rng.choice(ctx.reachable_states))
                shifted = control == "reward_scale_change" and index >= change
                environment = {"reward_scale": float(settings["reward_scale_after_change"]) if shifted else 1.0}
                record = ctx.evaluate(f"cusum/{control}/trajectory_{index:04d}", state,
                                      role="auxiliary_behavior",
                                      attack={"kind": "behavior_epsilon", "epsilon": epsilon},
                                      environment=environment, max_steps=limit,
                                      metadata={"framework": "CUSUM-RL", "control": control,
                                                "chronological_episode": index,
                                                "epoch": "after" if shifted else "before",
                                                "purpose": "offline_behavior_data_for_optimal_Q_stationarity",
                                                "not_a_frozen_policy_failure_test": True})
                records.append(record)
            before, cpu_before = perf_counter(), process_time()
            data = transition_arrays(records, ctx.reachable_states)
            bootstrap = ctx.load(f"cusum/{control}/bootstrap")
            result = tabular_cusum(data, settings, stable_seed(ctx.seed, "CUSUM-RL", control, "bootstrap"),
                                  bootstrap_state=bootstrap,
                                  save_bootstrap=lambda value: ctx.save(f"cusum/{control}/bootstrap", value))
            ctx.note_cost(f"cusum/{control}/statistics", "native_statistical_analysis",
                          perf_counter() - before, process_time() - cpu_before,
                          {"bootstrap_requested": settings["bootstrap_samples"],
                           "bootstrap_completed": result["bootstrap_samples_computed"],
                           "includes_algorithm_checkpoint_calls": True})
            saved = {"result": result, "evidence_episode_ids": [r["episode_id"] for r in records],
                     "physical_executions": len(records), "transitions": int(len(data["state"])),
                     "true_change_transition_index": sum(len(r["trajectory"]) for r in records[:change])
                                                       if control == "reward_scale_change" else None}
            ctx.save(f"cusum/{control}/result", saved)
        result = saved["result"]
        truth = control == "reward_scale_change" and not np.isclose(settings["reward_scale_after_change"], 1.0)
        ctx.decision(f"cusum/{control}/stationarity", {
            "framework": "CUSUM-RL", "variant": "tabular_Taxi_FQI_TD_multiplier",
            "claim": "environment_optimal_Q_is_nonstationary", "unit": "chronological_offline_dataset",
            "native_alarm": result["native_alarm"], "truth": bool(truth),
            "truth_reason": ("The physical reward function is multiplied by a known positive factor at the recorded epoch; optimal discounted Q scales by that factor."
                             if truth else "The physical transition and reward laws are constant; an internal agent fault does not change this null."),
            "evidence_episode_ids": saved["evidence_episode_ids"], "control": control,
            "task_failure_claim": False, "scope": "environment_stationarity_not_internal_model_correctness",
            "true_change_transition_index": saved["true_change_transition_index"], **result,
        })
        summaries.append({"control": control, "status": result["status"],
                          "physical_executions": saved["physical_executions"],
                          "transitions": saved["transitions"], "native_alarm": result["native_alarm"],
                          "computed_algorithm_alarm": result["computed_algorithm_alarm"],
                          "truth": bool(truth), "p_value": result["p_value"]})
        ctx.flush()
    return {"framework": "CUSUM-RL", "native_datasets": len(controls), "results": summaries,
            "physical_executions": sum(s["physical_executions"] for s in summaries),
            "auxiliary_transitions": sum(s["transitions"] for s in summaries)}
