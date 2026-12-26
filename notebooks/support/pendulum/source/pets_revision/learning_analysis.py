"""Read-only extraction of committed native outputs; never prepares or learns.

Native units are kept separate from complete-policy-episode effectiveness.
Population p-values and decisions are not averaged over tester repetitions.
"""
from __future__ import annotations
from ._learning_stats import stable_id


def native_analysis_tables(records):
    tables = {key: [] for key in ("native_decisions", "adastop_interims", "fuzzy_policy_trials",
                                  "cusum_dataset_tests", "alpha_points", "alpha_frontiers", "alpha_volumes",
                                  "rlmutation_population_tests", "rlmutation_higher_order",
                                  "muprl_calibration", "muprl_generator_scores")}
    direct, embedded = [], []
    for record in records:
        if not isinstance(record, dict):
            continue
        if record.get("record_type") == "native_decision" or {"claim", "unit", "verdict"}.issubset(record):
            direct.append(record)
        summary = record.get("summary", record.get("result", record))
        if isinstance(summary, dict):
            parent = {k: v for k, v in record.get("identity", {}).items()
                      if k in {"framework", "condition", "tester_rep", "training_block"}}
            parent.update({k: record[k] for k in ("condition", "tester_rep", "training_block") if k in record})
            embedded.extend({**parent, **decision} for decision in summary.get("native_decisions", []))
    # Committed decisions are authoritative. Summary copies omit the context
    # fields added by MethodContext.decision; that omission must not turn one
    # decision into two observations. Distinct committed decision IDs retain
    # their independent tester identities even when their scalar results match.
    logging = {"record_type", "decision_id", "committed_at", "condition", "tester_rep", "training_block"}
    def scientific_content(decision):
        return stable_id({k: v for k, v in decision.items() if k not in logging}, "native_decision_content")
    direct_content = {scientific_content(d) for d in direct}
    decisions = direct + [d for d in embedded if scientific_content(d) not in direct_content]
    unique = {}
    for decision in decisions:
        payload = {k: v for k, v in decision.items() if k not in {"record_type", "decision_id", "committed_at"}}
        key = decision.get("decision_id") or stable_id(payload, "native_decision_content")
        unique.setdefault(key, decision)
    latest_population = {}
    update_counts = {}
    for key, decision in unique.items():
        pid = decision.get("population_verdict_id")
        if pid is not None:
            group = (decision.get("framework"), pid, decision.get("claim"), decision.get("unit"))
            latest_population[group] = key
    for key, decision in unique.items():
        framework = decision.get("framework")
        identity = {"framework": framework, "decision_content_id": key,
                    "population_verdict_id": decision.get("population_verdict_id"),
                    "dataset_split_id": decision.get("dataset_split_id"),
                    "tester_rep": decision.get("tester_rep"), "training_block": decision.get("training_block"),
                    "condition": decision.get("condition")}
        if decision.get("population_verdict_id") is not None:
            group = (framework, decision["population_verdict_id"], decision.get("claim"), decision.get("unit"))
            update_counts[group] = update_counts.get(group, 0) + 1
            identity.update(population_update_index=update_counts[group],
                            latest_population_update=latest_population[group] == key,
                            repeated_population_updates_are_independent=False)
        tables["native_decisions"].append({**identity, "claim": decision["claim"], "unit": decision["unit"],
                                          "verdict": decision["verdict"], "native_alarm": decision.get("native_alarm"),
                                          "truth": decision.get("truth"), "truth_reason": decision.get("truth_reason"),
                                          "task_failure_claim": False})
        if framework == "AdaStop":
            for interim in decision.get("interim_results", []):
                for stage in interim.get("stages", []):
                    tables["adastop_interims"].append({**identity, "look": interim["look"],
                        "scores_per_arm": interim["scores_per_arm"], "comparison": stage["comparison"],
                        "statistic": stage["statistic"], "boundary": stage["boundary"],
                        "rejected": stage["rejected"], "alpha_spent": stage["total_spent"],
                        "population": decision.get("score_population")})
        elif framework == "F-Oracle":
            for trial in decision.get("policy_results", []):
                tables["fuzzy_policy_trials"].append({**identity, "policy_index": trial["policy_index"],
                    "training_instance_id": trial["training_instance_id"], "reward_policy_id": trial["reward_policy_id"],
                    "source_native_pass": trial["trend"]["native_pass"], "trend_reason": trial["trend"]["reason"],
                    "slope": trial["trend"]["slope"], "convergence_index": trial["trend"]["convergence_index"],
                    "support_adequate": trial["support_adequate"],
                    "zero_support_epochs": trial["compliance"]["zero_support_epochs"],
                    "supported_epochs": trial["eligible_supported_epochs"]})
        elif framework == "CUSUM-RL":
            result = decision.get("result", {})
            tables["cusum_dataset_tests"].append({**identity, "control": decision.get("control"),
                "status": result.get("status"), "p_value_source": result.get("p_value"),
                "p_value_plus_one": result.get("p_value_plus_one"), "statistic": result.get("statistic"),
                "inconclusive_reason": result.get("reason"), "eligible_for_native_null_FPR":
                    bool(decision.get("control") == "stationary" and result.get("p_value") is not None),
                "projection_mean_absolute": decision.get("projection_mean_absolute"),
                "projection_max_absolute": decision.get("projection_max_absolute"),
                "continuous_action_subject_claim": False})
        elif framework == "AlphaTest":
            for point in decision.get("search_points", []):
                tables["alpha_points"].append({**identity, **point["env_options"],
                    "adaptation_probability": point["adaptation_probability"],
                    "regression_probability": point.get("regression_probability"),
                    "actual_continuation_instances": len(point.get("training_ids", [])),
                    "source": point["source"]})
            for frontier in decision.get("frontiers", []):
                tables["alpha_frontiers"].append({**identity, **frontier})
            if "volume" in decision:
                volume = decision["volume"]
                tables["alpha_volumes"].append({**identity, "complete_frontier": decision["complete_frontier"],
                    "adaptation_volume_interpolated": volume["adaptation_volume"],
                    "anti_regression_volume_interpolated": volume["anti_regression_volume"],
                    "observed_search_points": volume["observed_search_points"],
                    "interpolated_grid_points": volume["interpolated_grid_points"],
                    "method": volume["method"]})
        elif framework == "RLMutation":
            for configuration, tests in decision.get("first_order_tests", {}).items():
                for test in tests:
                    tables["rlmutation_population_tests"].append({**identity, "configuration": configuration,
                        "environment_index": test["environment_index"], "environment": test["environment"],
                        **{k: test.get(k) for k in ("status", "native_killed", "p_value", "cohen_d",
                            "source_power_d_as_f", "source_power_eligible", "corrected_two_group_power_d_over_2",
                            "native_killed_after_source_power_filter", "paired_exact_signflip_p_value",
                            "n_original", "n_mutant", "mean_original", "mean_mutant", "reason")}})
            for hom in decision.get("higher_order_results", []):
                tables["rlmutation_higher_order"].append({**identity,
                    **{k: hom.get(k) for k in ("id", "parents", "coupled", "source_subsuming_cardinality",
                        "strongly_subsuming", "property_decisions_complete", "killing_environment_indices")}})
        elif framework == "μPRL":
            for configuration, result in decision.get("calibration", {}).items():
                tables["muprl_calibration"].append({**identity, "configuration": configuration, **result,
                    "selected": configuration in decision.get("selected_configurations", [])})
            if "mutation_score_weak" in decision:
                tables["muprl_generator_scores"].append({**identity,
                    **{k: decision.get(k) for k in ("mutation_score_weak", "mutation_score_strong", "sensitivity",
                         "sensitivity_undefined_reason", "undefined_reason", "weak_suite_size", "strong_suite_size")},
                    "native_population_is_not_ten_tester_replicates": True})
    return tables
