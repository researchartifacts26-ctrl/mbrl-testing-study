"""Six native statistical/learning methods, with explicit PETS adaptations.

Source locations, operator exclusions and historical differences are in
docs/evidence_learning.md and docs/evidence_learning.json. These entry points
execute real mechanisms and save native evidence; they never turn a population
rejection into a low-return episode or an untrained model into the subject.
"""
from __future__ import annotations
from copy import deepcopy
import numpy as np

from ._learning_stats import (SequentialPermutation, cusum_l1_test, fuzzy_compliance,
                              fuzzy_trend, physical_distance, seed_for, stable_id)
from ._learning_common import (start_from_rng, deterministic_starts, block_of, base_training_request,
                               prepare_asset, training_traces, native_decision, checkpoint_note)


DEFAULTS = {
    "AdaStop": {"scores_per_arm_per_look": 10, "permutations": 10000, "alpha": 0.05,
                "score_population": "independent_episodes_conditional_on_fixed_controllers"},
    "F-Oracle": {"native_blocks": 1, "intended_policies": 10, "anchors": 12, "training_epochs": 20,
                 "state_membership_threshold": 0.1, "window": 5, "convergence_epsilon": 0.01,
                 "oracle_threshold": 0.7, "minimum_supported_epochs": 5,
                 "policy_seed": 72001},
    "CUSUM-RL": {"episodes_per_control": 100, "action_grid": [-2, -1, 0, 1, 2],
                 "behavior_epsilon": 0.5, "gamma": 0.95, "angular_order": 2,
                 "velocity_order": 2, "split_fractions": [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
                 "bootstrap_samples": 2000, "bootstrap_batch": 32, "fqi_iterations": 2000,
                 "fqi_tolerance": 1e-7, "reward_scale_after_change": 1.5,
                 "change_step": 100, "alpha": 0.05},
    "AlphaTest": {"parameters": {"m": [1.0, 4.0], "l": [1.0, 4.0]},
                  "baseline_episodes": 20, "multiplier_episodes": 10,
                  "adaptation_restarts": 3, "continuation_episodes": 20,
                  "evaluation_episodes": 20, "baseline_threshold": -300.0,
                  "adaptation_threshold": -360.0, "regression_threshold": -315.0,
                  "frontier_epsilon": 0.05, "max_binary_iterations": 16,
                  "max_search_points": 64, "grid_size": 51, "use_dominance": False},
    "RLMutation": {"training_blocks": 10, "probabilities": [0.5, 1.0],
                   "evaluation_episodes": 20, "boundary_precision": 0.05,
                   "boundary_depth": 1, "boundary_parameters": {"m": [0.5, 2.0], "l": [0.5, 2.0]},
                   "alpha": 0.05, "effect_threshold": 0.5, "minimum_source_power": 0.8,
                   "include_higher_order": True, "max_higher_order_combinations": 45},
    "μPRL": {"training_blocks": 10, "configurations_per_operator": 5,
             "configuration_seed": 84001, "weak_candidates": 200, "suite_size": 50,
             "strong_candidate_pool": 500, "strong_suite_size": 100,
             "predictor_hidden": 32, "predictor_epochs": 100, "predictor_lr": 0.0003,
             "alpha": 0.05, "kill_rate_threshold": 0.5, "triviality_threshold": 0.9},
}


def settings_for(framework, overrides=None):
    result = deepcopy(DEFAULTS[framework])
    result.update(overrides or {})
    return result


def run_adastop(ctx):
    cfg = settings_for("AdaStop", ctx.config)
    if cfg["score_population"] != DEFAULTS["AdaStop"]["score_population"]:
        raise ValueError("This entry point requires the declared conditional fixed-controller score population")
    n = int(cfg["scores_per_arm_per_look"])
    looks = int(ctx.cap) // (2 * n)
    if looks < 1:
        raise ValueError("AdaStop cap must admit a whole two-arm independent score block")
    base = seed_for("AdaStop", ctx.rep, ctx.condition, ctx.identity)
    tester = SequentialPermutation(n, looks, int(cfg["permutations"]), float(cfg["alpha"]), base)
    generators = [np.random.default_rng(seed_for(base, "score_arm", arm)) for arm in range(2)]
    saved = ctx.load_state()
    history, evidence, scores = [], [], [[], []]
    if saved:
        tester.load_state(saved["tester"])
        history, evidence, scores = saved["history"], saved["evidence"], saved["scores"]
        for rng, state in zip(generators, saved["score_rngs"]):
            rng.bit_generator.state = deepcopy(state)
    for look in range(tester.look, looks):
        if not tester.active:
            break
        block = [[], []]
        for arm, subject in enumerate((ctx.subject, ctx.clean_subject)):
            for j in range(n):
                row = ctx.execute(start_from_rng(generators[arm]), subject=subject,
                                  key=f"adastop/look_{look:03d}/arm_{arm}/score_{j:03d}",
                                  role="native_score", metadata={"arm": arm, "look": look + 1,
                                  "score_unit": "independent_episode_return", "paired_scores": False})
                if row.get("return") is None:
                    raise ValueError("AdaStop requires valid finite native score executions")
                block[arm].append(float(row["return"]))
                scores[arm].append(float(row["return"]))
                evidence.append(row["episode_id"])
        with ctx.cost_scope("tester_statistical_analysis"):
            result = tester.add_block(block)
        history.append(result)
        checkpoint_note(ctx, {"tester": tester.state_dict(), "history": history, "evidence": evidence,
                             "scores": scores, "score_rngs": [deepcopy(r.bit_generator.state) for r in generators]},
                        interim=tester.look, maximum_interims=looks)
        if result["finished"]:
            break
    rejected = tester.decisions[0] in {"left_higher", "left_lower"}
    known_null = str(ctx.condition) in {"clean", "sham"}
    decision = native_decision(ctx, "fixed_controller_return_distributions_differ",
                              "sequential_population_comparison", tester.decisions[0],
                              truth=False if known_null else None,
                              truth_reason="Clean/no-op sham arms have the same controller and independent reset law" if known_null
                              else "A component change alone does not establish a return-law alternative",
                              evidence=evidence, native_alarm=rejected, alpha=cfg["alpha"],
                              score_population=cfg["score_population"], looks=len(history),
                              sample_sizes=[len(x) for x in scores],
                              means=[float(np.mean(x)) for x in scores],
                              identity_permutation_included=True, sequential_step_down=True,
                              training_population_inference=False, nonrejection_is_equivalence=False,
                              interim_results=history)
    return {"framework": "AdaStop", "status": "complete", "native_decisions": [decision]}


def intended_policy_recipe(seed, anchor_count=12):
    rng = np.random.default_rng(seed)
    # Random phase on a regular circle avoids nearly coincident anchor states;
    # actions and angular velocity anchors remain stochastic and preregistered.
    phase = rng.uniform(-np.pi, np.pi)
    theta = (phase + np.arange(anchor_count) * 2 * np.pi / anchor_count + np.pi) % (2 * np.pi) - np.pi
    omega = rng.uniform(-1, 1, size=anchor_count)
    anchors = np.column_stack((theta, omega))
    distances = physical_distance(anchors[:, None], anchors[None, :])
    np.fill_diagonal(distances, np.inf)
    delta = float(np.min(distances))
    return {"kind": "fuzzy_intended", "anchors": anchors.tolist(),
            "actions": rng.uniform(-2, 2, size=anchor_count).tolist(),
            "state_metric": "wrapped_theta_pi_omega_8", "delta": delta, "state_radius": delta / 2,
            "action_scale": 4.0, "reward_scale": 1.0, "reward_offset": -1.0,
            "policy_seed": int(seed), "reward_timing": "pre_action_state"}


def fuzzy_training_request(ctx, cfg, block, policy):
    """One identical flat specification for inspection and actual preparation."""
    recipe = intended_policy_recipe(seed_for(cfg["policy_seed"], block, policy), int(cfg["anchors"]))
    request = base_training_request(ctx, block=block)
    request.update({"reward_policy": recipe, "episodes": int(cfg["training_epochs"]),
                    "dataset_split_id": f"fuzzy_program_block_{block:03d}_policy_{policy:03d}",
                    "training_stream_id": f"fuzzy_program_starts_block_{block:03d}_policy_{policy:03d}_v1"})
    request["seed"] = request["training_seed"] = seed_for("fuzzy_training", block, policy)
    request["operators"] = deepcopy(cfg.get("program_operators", []))
    budget_operators = [o for o in request["operators"] if o["operator"] in {"NEI", "SLS"}]
    if len(budget_operators) > 1:
        raise ValueError("Combining learning-budget operators needs an explicit separately justified exposure profile")
    active_values = {"ILF": ("loss", "l1"), "PAC": ("activation", "tanh"), "POC": ("optimizer", "sgd")}
    for operator in request["operators"]:
        name = operator["operator"]
        if name in active_values:
            field, default = active_values[name]
            request[field] = str(operator.get("value", default)).lower()
        elif name == "NEI":
            value = int(operator["value"])
            if not 0 < value < request["episodes"]:
                raise ValueError("NEI must reduce the positive online learning budget")
            request["episodes"] = value
        elif name == "SLS":
            value, total = int(operator["value"]), request["episodes"] + request["warmup_episodes"]
            if not 0 <= value < total or value == request["warmup_episodes"]:
                raise ValueError("SLS must change the learning boundary while retaining a positive online phase")
            request.update(warmup_episodes=value, episodes=total - value)
    return request


def run_foracle(ctx):
    cfg = settings_for("F-Oracle", ctx.config)
    rows, training_ids = [], []
    # A native program panel is shared across tester repetitions. Its seed is
    # tied to the declared training block, never to ctx.rep or framework text.
    block = block_of(ctx)
    for policy in range(int(cfg["intended_policies"])):
        request = fuzzy_training_request(ctx, cfg, block, policy)
        recipe = request["reward_policy"]
        asset = prepare_asset(ctx, request)
        training_ids.append(asset["training_instance_id"])
        traces = training_traces(asset)
        if any(t.get("phase") == "learning" for t in traces):
            traces = [t for t in traces if t.get("phase") == "learning"]
        elif any(t.get("phase") == "warmup" for t in traces):
            raise ValueError("F-Oracle asset has warmup traces without any actual learning epochs")
        compliance = fuzzy_compliance(traces, recipe, float(cfg["state_membership_threshold"]))
        trend = fuzzy_trend(compliance["series"], int(cfg["window"]), float(cfg["convergence_epsilon"]))
        supported_epochs = len(compliance["series"]) - compliance["zero_support_epochs"]
        support_ok = supported_epochs >= int(cfg["minimum_supported_epochs"])
        row = {"policy_index": policy, "reward_policy_id": stable_id(recipe, "reward_policy"),
               "training_instance_id": asset["training_instance_id"], "recipe": recipe,
               "compliance": compliance, "trend": trend, "support_adequate": support_ok,
               "eligible_supported_epochs": supported_epochs,
               "trace_ids": [t.get("trace_id", t.get("episode_id")) for t in traces]}
        rows.append(row)
        ctx.note({"kind": "fuzzy_policy_trial", **row})
        checkpoint_note(ctx, {"completed_policies": policy + 1, "training_ids": training_ids,
                             "policy_results": rows}, policy_completed=policy + 1,
                        policies_total=int(cfg["intended_policies"]))
    raw = [row["trend"]["native_pass"] for row in rows]
    raw_fraction = float(np.mean(raw)) if all(v is not None for v in raw) else None
    source_pass = raw_fraction >= cfg["oracle_threshold"] if raw_fraction is not None else None
    adequate = all(row["support_adequate"] for row in rows)
    verdict = ("source_non_buggy" if source_pass else "source_buggy") if adequate and source_pass is not None else "inconclusive_support"
    population_id = stable_id({"training_instances": training_ids, "oracle": cfg}, "fuzzy_program_verdict")
    decision = native_decision(ctx, "learning_program_compliance_trend_under_reward_variants",
                              "intended_policy_learning_program_panel", verdict,
                              truth_reason="Fuzzy trend is the native heuristic; no independently validated universal program oracle",
                              evidence=[i for row in rows for i in row["trace_ids"] if i],
                              population_verdict_id=population_id, native_alarm=(not source_pass) if adequate and source_pass is not None else None,
                              source_raw_pass=source_pass, source_raw_passing_fraction=raw_fraction,
                              oracle_threshold=cfg["oracle_threshold"], support_adequate=adequate,
                              training_instance_ids=training_ids, policy_results=rows,
                              reward_is_active_in_planner=True, dynamics_loss_has_no_reward_target=True,
                              paper_discrepancy="Algorithm 2 filters state membership; Eq9/prose instead describe step-membership filtering")
    return {"framework": "F-Oracle", "status": "complete" if adequate else "inconclusive",
            "native_decisions": [decision], "population_verdict_id": population_id}


def run_cusum(ctx):
    cfg = settings_for("CUSUM-RL", ctx.config)
    n = int(cfg["episodes_per_control"])
    if 2 * n > int(ctx.cap):
        raise ValueError("CUSUM auxiliary execution plan exceeds its declared physical episode cap")
    grid = list(map(float, cfg["action_grid"]))
    saved = ctx.load_state() or {}
    decisions = list(saved.get("decisions", []))
    completed_controls = {d["control"] for d in decisions}
    for control in ("stationary", "reward_scale_change"):
        if control in completed_controls:
            continue
        seed = seed_for("cusum_dataset", ctx.rep, control, ctx.identity)
        starts = deterministic_starts(seed, n)
        traces, projections = [], []
        for i, start in enumerate(starts):
            policy = ({"kind": "time_scale", "change_step": int(cfg["change_step"]),
                       "scale": float(cfg["reward_scale_after_change"])} if control != "stationary" else None)
            row = ctx.execute(start, subject=ctx.clean_subject,
                              key=f"cusum/{control}/trajectory_{i:05d}", role="auxiliary_offline_dataset",
                              env_options={"reward_policy": policy} if policy else {},
                              planner_options={"action_grid": grid, "epsilon": float(cfg["behavior_epsilon"])},
                              metadata={"auxiliary_mdp": "explicit_finite_torque_grid",
                                        "action_grid": grid, "control": control,
                                        "native_null": "stationary_optimal_Q_of_grid_restricted_MDP",
                                        "common_endpoint_eligible": False})
            traces.append(row)
            for item in row.get("planner_diagnostics", []):
                if "projection_error" in item:
                    projections.append(float(item["projection_error"]))
            ctx.heartbeat(dataset=control, trajectories=i + 1, dataset_total=n)
        with ctx.cost_scope("tester_fitting_and_native_bootstrap"):
            result = cusum_l1_test(traces, grid, seed_for(seed, "bootstrap"),
                                  splits=cfg["split_fractions"], gamma=float(cfg["gamma"]),
                                  angular_order=int(cfg["angular_order"]), velocity_order=int(cfg["velocity_order"]),
                                  bootstrap_samples=int(cfg["bootstrap_samples"]), bootstrap_batch=int(cfg["bootstrap_batch"]),
                                  max_iterations=int(cfg["fqi_iterations"]), tolerance=float(cfg["fqi_tolerance"]),
                                  heartbeat=ctx.heartbeat)
        dataset_id = stable_id({"episode_ids": [t["episode_id"] for t in traces], "grid": grid, "control": control}, "cusum_dataset")
        eligible = result["p_value"] is not None
        alarm = bool(result["p_value"] < cfg["alpha"]) if eligible else None
        decision = native_decision(ctx, "optimal_Q_stationarity_of_explicit_grid_restricted_MDP",
                                  "independent_chronological_dataset", "reject_stationarity" if alarm else
                                  ("no_change_detected" if eligible else "inconclusive"),
                                  truth=(control != "stationary"),
                                  truth_reason="Stationary physical dynamics/reward null; prespecified time-varying reward-scale alternative",
                                  evidence=[t["episode_id"] for t in traces], native_alarm=alarm,
                                  dataset_split_id=dataset_id, control=control, result=result,
                                  action_grid=grid, inference_on_continuous_subject=False,
                                  projection_count=len(projections),
                                  projection_mean_absolute=float(np.mean(projections)) if projections else None,
                                  projection_max_absolute=float(np.max(projections)) if projections else None,
                                  projection_missing_reason=None if projections else "No projected-controller step diagnostics recorded",
                                  grid_projection_changes_actor=True)
        decisions.append(decision)
        checkpoint_note(ctx, {"completed_controls": len(decisions), "decisions": decisions})
    return {"framework": "CUSUM-RL", "status": "complete", "native_decisions": decisions,
            "output_unit": "offline_dataset", "common_failure_rate_eligible": False}


def run_alphatest(ctx):
    from ._learning_alpha import run_alphatest_native
    return run_alphatest_native(ctx, settings_for("AlphaTest", ctx.config))


def run_rlmutation(ctx):
    from ._learning_population import run_rlmutation_native
    return run_rlmutation_native(ctx, settings_for("RLMutation", ctx.config))


def run_muprl(ctx):
    from ._learning_population import run_muprl_native
    return run_muprl_native(ctx, settings_for("μPRL", ctx.config))


METHODS = {"AdaStop": run_adastop, "F-Oracle": run_foracle, "CUSUM-RL": run_cusum,
           "AlphaTest": run_alphatest, "RLMutation": run_rlmutation, "μPRL": run_muprl}


def planned_training_requests(ctx, framework, block=None):
    """Concrete unique *static* prerequisites, without starting any job.

    AlphaTest changed points and RLMutation HOMs are native-adaptive jobs whose
    exact values depend on earlier source-prescribed decisions. Their bounded
    counts/dependencies are exposed by prerequisite_plan; they cannot be
    presented as already known concrete parameter points.
    """
    from ._learning_population import rlmutation_configurations, muprl_configurations, request_for_configuration
    block = block_of(ctx) if block is None else int(block)
    cfg = settings_for(framework, ctx.config)
    if framework in {"AdaStop", "CUSUM-RL", "AlphaTest"}:
        return []
    baseline = base_training_request(ctx, block=block)
    if framework == "RLMutation":
        return [baseline] + [request_for_configuration(ctx, c, block) for c in rlmutation_configurations(cfg["probabilities"])]
    if framework == "μPRL":
        configurations = muprl_configurations(baseline["episodes"], baseline["warmup_episodes"],
                                             cfg["configurations_per_operator"], cfg["configuration_seed"])
        return [baseline] + [request_for_configuration(ctx, c, block) for c in configurations]
    return [fuzzy_training_request(ctx, cfg, block, policy) for policy in range(int(cfg["intended_policies"]))]


def prerequisite_plan(config=None):
    """Machine-readable workload bounds; costs remain unknown until profiling."""
    from ._learning_population import rlmutation_configurations, muprl_configurations
    config = config or {}
    supplied = config.get("framework_configs", config.get("method_settings", config.get("methods", config)))
    settings = {name: settings_for(name, supplied.get(name, {})) for name in DEFAULTS}
    r, m, f, a, c = (settings[k] for k in ("RLMutation", "μPRL", "F-Oracle", "AlphaTest", "CUSUM-RL"))
    learner = deepcopy(config.get("training_defaults", {}))
    learner.update(supplied.get("learner", {}))
    def effective_learner(name):
        values = {"episodes": 20, "warmup_episodes": 5, "train_batches_per_ep": 50,
                  "batch_size": 256, "learning_rate": 0.001, "loss": "mse",
                  "optimizer": "adam", "activation": "relu", "training_seed_base": 34000}
        overrides = {**learner, **supplied.get(name, {}).get("learner", {})}
        values.update({key: overrides[key] for key in values if key in overrides})
        for key in ("loss", "optimizer", "activation"):
            values[key] = str(values[key]).lower()
        return values
    r_learner, m_learner, f_learner, a_learner = map(effective_learner, ("RLMutation", "μPRL", "F-Oracle", "AlphaTest"))
    online, warmup = int(m_learner["episodes"]), int(m_learner["warmup_episodes"])
    compatible_originals = r_learner == m_learner
    original_jobs = (max(int(r["training_blocks"]), int(m["training_blocks"])) if compatible_originals
                     else int(r["training_blocks"]) + int(m["training_blocks"]))
    first_original_jobs = 1 if compatible_originals else 2
    f_online, f_warmup = int(f["training_epochs"]), int(f_learner["warmup_episodes"])
    for operator in f.get("program_operators", []):
        if operator["operator"] == "NEI":
            f_online = int(operator["value"])
        elif operator["operator"] == "SLS":
            f_online, f_warmup = f_online + f_warmup - int(operator["value"]), int(operator["value"])
    r_configs = rlmutation_configurations(r["probabilities"])
    m_configs = muprl_configurations(online, warmup, m["configurations_per_operator"], m["configuration_seed"])
    hom_pairs = sum(x["operator"] != y["operator"] for x, y in __import__("itertools").combinations(r_configs, 2))
    hom_pairs = min(hom_pairs, int(r["max_higher_order_combinations"])) if r["include_higher_order"] else 0
    max_boundaries = 1 + 4 * (2 ** int(r["boundary_depth"]))
    calibration_steps_bound = 4 * (1 + 32) * (1 + int(r["boundary_depth"]))
    # A conservative explicit upper bound includes every allowed binary step;
    # normal execution usually terminates earlier at boundary_precision.
    max_rl_eval = int(r["evaluation_episodes"]) * int(r["training_blocks"]) * (
        calibration_steps_bound + max_boundaries * (1 + len(r_configs) + hom_pairs))
    max_mu_eval = int(m["training_blocks"]) * (int(m["weak_candidates"]) + 2 * (
        int(m["suite_size"]) + 2 * int(m["strong_suite_size"])))
    plans = [
        {"prerequisite": "shared_original_populations", "consumers": ["RLMutation", "μPRL", "Indago.genuine_training_transfer"],
         "unique_training_jobs": original_jobs, "first_validation_jobs": first_original_jobs,
         "remaining_jobs": max(0, original_jobs - first_original_jobs),
         "shared_original_profiles_compatible": compatible_originals,
         "effective_learner_profiles": {"RLMutation": r_learner, "μPRL": m_learner},
         "origin": "reconstructed_from_start", "per_job_online_episodes": online if compatible_originals else None,
         "per_job_warmup_episodes": warmup if compatible_originals else None,
         "per_online_episode_updates": int(m_learner["train_batches_per_ep"]) if compatible_originals else None,
         "reuse_key_excludes": ["framework", "tester_rep"], "native_unit": "independent_training_seed"},
        {"prerequisite": "RLMutation_first_order", "consumers": ["RLMutation"], "configurations": r_configs,
         "unique_training_jobs": len(r_configs) * int(r["training_blocks"]), "first_validation_jobs": len(r_configs),
         "remaining_jobs": len(r_configs) * (int(r["training_blocks"]) - 1), "per_job_online_episodes": int(r_learner["episodes"]),
         "per_job_warmup_episodes": int(r_learner["warmup_episodes"]), "origin": "full_training_program_mutation",
         "first_block_evaluation_episodes": (1 + len(r_configs)) * int(r["evaluation_episodes"]),
         "population_finalization_requires": "all matched independent first-order blocks and block evidence"},
        {"prerequisite": "RLMutation_higher_order", "consumers": ["RLMutation"], "dynamic": True,
         "condition": "nontrivial source-selected first-order configurations of different operators",
         "training_jobs_upper_bound": hom_pairs * int(r["training_blocks"]), "first_validation_jobs": 0,
         "native_population_evaluation_episodes_upper_bound_including_boundary_search": max_rl_eval,
         "boundary_environments_upper_bound": max_boundaries,
         "dependencies": ["complete_first_order_population", "source_boundary_search", "FOM_nontriviality"]},
        {"prerequisite": "muPRL_matched_configuration_populations", "consumers": ["μPRL"], "configurations": m_configs,
         "unique_training_jobs": len(m_configs) * int(m["training_blocks"]), "first_validation_jobs": len(m_configs),
         "remaining_jobs": len(m_configs) * (int(m["training_blocks"]) - 1),
         "verified_original_prefix_reuse_candidates": sum(c["operator"] == "NEI" for c in m_configs) * int(m["training_blocks"]),
         "per_job_training_budget": f"NEI: {warmup} warmup + declared online prefix; SLS: fixed {online + warmup} total with declared start boundary",
         "first_block_training_start_replay_episodes": (online + warmup) * (1 + len(m_configs)),
         "native_population_evaluation_episodes_upper_bound": max_mu_eval,
         "selection_dependencies": ["actual_original_training_starts", "killability", "triviality", "closest_effective_configuration"],
         "tester_fit_jobs_upper_bound": 2, "tester_fit_type": "neural_failure_predictor_on_training-start_replay"},
        {"prerequisite": "F_Oracle_reward_policy_panel", "consumers": ["F-Oracle"],
         "unique_training_jobs": int(f["native_blocks"]) * int(f["intended_policies"]),
         "first_validation_jobs": int(f["intended_policies"]),
         "remaining_jobs": (int(f["native_blocks"]) - 1) * int(f["intended_policies"]),
         "per_job_online_episodes": f_online, "per_job_warmup_episodes": f_warmup,
         "native_unit": "one_program_verdict_per_independent_reward-policy_panel",
         "dependencies": ["actual_reward-aware_planning_and_online_learning", "logged_pre-action_state/action_epochs"]},
        {"prerequisite": "AlphaTest_continuations", "consumers": ["AlphaTest"], "dynamic": True,
         "first_validation_jobs_upper_bound": int(a["adaptation_restarts"]),
         "training_jobs_upper_bound": int(a["adaptation_restarts"]) * int(a["max_search_points"]),
         "per_job_online_episodes": int(a["continuation_episodes"]),
         "per_job_warmup_episodes": int(a_learner["warmup_episodes"]), "origin": "actual_baseline_weights_recovered_continuation",
         "native_unit": "one_frontier_with_independent_continuation_trials_per_point",
         "dependencies": ["historical_baseline_capability", "multiplier_calibration", "explicit_continuation_data_policy"],
         "first_validation_output": "one_changed_point_then_pending_frontier",
         "native_evaluation_episodes_upper_bound": int(a["baseline_episodes"]) +
             len(a["parameters"]) * 64 * int(a["multiplier_episodes"]) +
             int(a["max_search_points"]) * int(a["adaptation_restarts"]) * 2 * int(a["evaluation_episodes"])},
        {"prerequisite": "CUSUM_auxiliary_datasets_and_fits", "consumers": ["CUSUM-RL"],
         "unique_training_jobs": 0, "native_blocks": 10,
         "physical_episodes_per_block": 2 * int(c["episodes_per_control"]),
         "full_episode_steps": 200, "tester_fit_jobs_per_block": 4 * len(c["split_fractions"]),
         "bootstrap_samples_per_control": int(c["bootstrap_samples"]),
         "dependencies": ["explicit_action_grid_MDP", "actual_chronological_trajectories", "support_and_FQI_premises"]},
        {"prerequisite": "AdaStop_conditional_score_streams", "consumers": ["AdaStop"],
         "unique_training_jobs": 0, "episodes_per_eligible_condition_and_tester_rep_cap": 500,
         "native_unit": "independent_episode_score_conditional_on_fixed_controller",
         "permutations": settings["AdaStop"]["permutations"]},
    ]
    for plan in plans:
        plan.update({"estimated_seconds": None, "estimate_status": "unknown_until_actual_subject_profile",
                     "disk_bytes": None, "ram_bytes": None,
                     "cost_accounting": "exclusive_measured_preparation_learning_fitting_execution_persistence_scopes"})
    return {"protocol": "neural_reuse_v3", "plans": plans,
            "static_unique_training_jobs": original_jobs + len(r_configs) * int(r["training_blocks"]) +
                len(m_configs) * int(m["training_blocks"]) + int(f["native_blocks"]) * int(f["intended_policies"]),
            "first_validation_unique_training_jobs_upper_bound": first_original_jobs + len(r_configs) + len(m_configs) +
                int(f["intended_policies"]) + int(a["adaptation_restarts"]),
            "exact_prefix_reuse_candidates": sum(c["operator"] == "NEI" for c in m_configs) * int(m["training_blocks"]),
            "static_new_full_learning_jobs_if_all_compatible_NEI_prefixes_available": original_jobs +
                len(r_configs) * int(r["training_blocks"]) +
                sum(c["operator"] != "NEI" for c in m_configs) * int(m["training_blocks"]) +
                int(f["native_blocks"]) * int(f["intended_policies"]),
            "training_identity_does_not_include_tester_repetition": True,
            "dynamic_bounds_must_be_costed_before_launch": True}
