"""Read-only cost, discovery-curve and observed-complementarity tables.

No environment, learner, model fitting, trace loading or persistence is used.
Adaptive episodes stay within their tester run. Native population/property units
are not converted into common search effectiveness or efficiency observations.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
import math

import numpy as np
from scipy.stats import rankdata

from .config import SEARCH_FRAMEWORKS
from .util import EvidenceError, digest, stable_seed


COST_SCOPE = "framework_marginal_wall_excluding_shared_preparation_wait_and_native_learning"
ASSOCIATIONS = (("failure_rate", "charged_executions_per_hour"),
                ("distinct_failing_cases", "charged_executions_per_hour"))
TERMINAL = {"completed", "budget_exhausted"}
SET_UNITS = ("observed_exact_failing_cases", "observed_failure_semantic_groups",
             "independently_verified_component_fault_instances",
             "independently_verified_positive_case_fault_units")


def _finite(value):
    return isinstance(value, (int, float, np.number)) and not isinstance(value, (bool, np.bool_)) and math.isfinite(float(value))


def _common_metric(row):
    return row.get("framework") in SEARCH_FRAMEWORKS and row.get("common_comparison_eligible") is True


def _common_outcome(row):
    return (row.get("common_endpoint_eligible") is True and row.get("stage", "production") == "production"
            and row.get("output_role", "tested_subject") == "tested_subject"
            and row.get("oracle_eligible") is True and isinstance(row.get("failure"), bool))


def _run_fields(row):
    return {key: row.get(key) for key in ("run_id", "framework", "condition", "tester_rep",
                                         "model_id", "scientific_config_id", "status")}


def _execution_scope(run, metric):
    sessions = list(getattr(run.get("journal"), "sessions", {}).values()) if run else []
    hardware_ids = sorted({s["hardware_id"] for s in sessions if s.get("hardware_id")})
    profiles = []
    for session in sessions:
        worker = session.get("worker", {})
        profile = {key: worker.get(key) for key in ("gpu_workers", "cpu_workers", "worker_count")}
        if profile not in profiles:
            profiles.append(profile)
    reason = None
    if not metric.get("model_id") or not metric.get("scientific_config_id"):
        reason = "missing_subject_or_scientific_configuration_identity"
    elif not sessions or any(not s.get("hardware_id") for s in sessions):
        reason = "missing_recorded_session_hardware_identity"
    elif len(hardware_ids) != 1:
        reason = "hardware_changed_within_this_run"
    elif len(profiles) != 1 or any(value is None for value in profiles[0].values()):
        reason = "missing_or_changed_concurrency_profile"
    identity = {"model_id": metric.get("model_id"), "scientific_config_id": metric.get("scientific_config_id"),
                "condition": metric.get("condition"), "hardware_ids": hardware_ids,
                "concurrency_profiles": profiles, "cost_scope": COST_SCOPE}
    return {"hardware_ids": hardware_ids, "concurrency_profiles": profiles,
            "comparison_scope_id": digest(identity) if reason is None else None,
            "comparison_scope_reason": reason}


def _cost_effectiveness(runs_by_id, metrics):
    output = []
    for metric in metrics:
        row = {**_run_fields(metric), **_execution_scope(runs_by_id.get(metric["run_id"]), metric),
               "cost_scope": COST_SCOPE, "unit": "observed_tester_run_conditional_on_fixed_subject_assets",
               "whole_run_complete": metric.get("status") in TERMINAL,
               "charged_physical_executions": metric.get("charged_physical_executions"),
               "eligible_task_episodes": metric.get("eligible_task_episodes"),
               "task_failures": metric.get("task_failures"),
               "distinct_failing_cases": metric.get("distinct_failing_cases"),
               "failure_rate": metric.get("failure_rate"),
               "marginal_testing_seconds": metric.get("marginal_testing_seconds"),
               "observed_wall_seconds_lower_bound": metric.get("observed_wall_seconds_lower_bound"),
               "failures_per_hour": None, "distinct_failing_cases_per_hour": None,
               "charged_executions_per_hour": None, "eligible_episodes_per_hour": None,
               "rate_reason": None,
               "amortization": "none; no invented allocation of cold setup or shared preparation",
               "interpretation": "measured marginal yield; not campaign makespan or intrinsic hardware-independent speed"}
        seconds = metric.get("marginal_testing_seconds")
        count_keys = ("charged_physical_executions", "eligible_task_episodes", "task_failures", "distinct_failing_cases")
        if not _common_metric(metric):
            row["rate_reason"] = "native_or_property_units_excluded_from_common_cost_effectiveness"
        elif metric.get("timing_complete") is not True:
            row["rate_reason"] = "incomplete_timing; observed_lower_bound_is_not_an_exact_denominator"
        elif not _finite(seconds) or float(seconds) <= 0:
            row["rate_reason"] = "missing_or_nonpositive_measured_marginal_time"
        elif any(not _finite(metric.get(key)) or metric[key] < 0 for key in count_keys):
            row["rate_reason"] = "missing_or_invalid_observed_counts"
        elif metric["eligible_task_episodes"] == 0:
            row["rate_reason"] = "no_eligible_task_episodes"
        else:
            if not (metric["distinct_failing_cases"] <= metric["task_failures"] <= metric["eligible_task_episodes"]
                    <= metric["charged_physical_executions"]):
                raise EvidenceError("Common cost-effectiveness counts have incompatible denominators")
            factor = 3600. / float(seconds)
            for target, source in (("failures_per_hour", "task_failures"),
                                   ("distinct_failing_cases_per_hour", "distinct_failing_cases"),
                                   ("charged_executions_per_hour", "charged_physical_executions"),
                                   ("eligible_episodes_per_hour", "eligible_task_episodes")):
                row[target] = float(metric[source] * factor)
        output.append(row)
    return output


def _curves(runs, metrics_by_id):
    output = []
    for run in runs:
        metric = metrics_by_id.get(run["run_id"])
        if not metric or not _common_metric(metric):
            continue
        attempts = sorted(getattr(run["journal"], "attempts", {}).values(), key=lambda a: a["physical_index"])
        if [a["physical_index"] for a in attempts] != list(range(1, len(attempts) + 1)):
            raise EvidenceError("Cumulative curves require a contiguous charged physical-attempt ledger")
        outcomes = {}
        for row in run["rows"]:
            index = int(row["physical_execution_index"])
            if index in outcomes or not 1 <= index <= len(attempts):
                raise EvidenceError("A cumulative-curve outcome has a duplicate or uncharged physical index")
            outcomes[index] = row
        eligible = failures = committed = controls = uncommitted = ineligible = 0
        cases, semantics = set(), set()
        semantic_missing = 0
        execution_lower = 0.
        observed_durations = 0
        execution_complete = True
        execution_reason = None
        last_wall_lower = None
        for attempt in attempts:
            index = attempt["physical_index"]
            outcome = outcomes.get(index)
            duration = None
            if outcome is None:
                uncommitted += 1
                duration = attempt.get("recovery_evidence", {}).get("observed_elapsed_seconds_lower_bound")
                execution_complete = False
                execution_reason = "uncommitted_or_interrupted_attempt_has_an_unobserved_duration_tail"
            else:
                committed += 1
                controls += outcome.get("output_role") == "comparison_control"
                duration = outcome.get("execution_seconds")
                if _common_outcome(outcome):
                    eligible += 1
                    if outcome["failure"]:
                        failures += 1
                        if not outcome.get("case_id"):
                            raise EvidenceError("A failing case lacks its canonical identity")
                        cases.add(outcome["case_id"])
                        if outcome.get("semantic_group") is not None:
                            semantics.add(digest(outcome["semantic_group"]))
                        else:
                            semantic_missing += 1
                else:
                    ineligible += 1
            if _finite(duration) and float(duration) >= 0:
                execution_lower += float(duration)
                observed_durations += 1
            else:
                execution_complete = False
                execution_reason = execution_reason or "missing_measured_execution_duration"
            wall = outcome.get("inclusive_elapsed_to_completion_seconds") if outcome else None
            wall_observed = bool(outcome and outcome.get("inclusive_elapsed_to_completion_observed") is True
                                 and _finite(wall) and float(wall) >= 0)
            if _finite(wall) and float(wall) >= 0:
                if last_wall_lower is not None and float(wall) + 1e-6 < last_wall_lower:
                    raise EvidenceError("Observed cumulative framework elapsed time decreases")
                last_wall_lower = float(wall)
            output.append({**_run_fields(metric), "physical_execution_index": index,
                "attempt_id": attempt.get("attempt_id"), "request_key": attempt.get("request_key"),
                "attempt_status": "committed" if outcome else "interrupted" if attempt.get("interrupted") else "uncommitted",
                "role": outcome.get("role", attempt.get("role")) if outcome else attempt.get("role"),
                "output_role": outcome.get("output_role") if outcome else None,
                "cumulative_charged_executions": index, "cumulative_committed_episodes": committed,
                "cumulative_comparison_controls": controls, "cumulative_uncommitted_attempts": uncommitted,
                "cumulative_ineligible_or_control_episodes": ineligible,
                "cumulative_eligible_task_episodes": eligible, "cumulative_task_failures": failures,
                "cumulative_distinct_failing_cases": len(cases),
                "cumulative_observed_failure_semantic_groups": len(semantics),
                "failing_episodes_missing_semantic_evidence": semantic_missing,
                "cumulative_failure_rate": failures / eligible if eligible else None,
                "failure_rate_reason": None if eligible else "no_eligible_task_episodes_yet",
                "cumulative_execution_seconds": execution_lower if execution_complete else None,
                "cumulative_execution_seconds_lower_bound": execution_lower if observed_durations else None,
                "execution_time_reason": None if execution_complete else execution_reason,
                "cumulative_inclusive_wall_seconds": float(wall) if wall_observed else None,
                "cumulative_observed_wall_seconds_lower_bound": last_wall_lower,
                "wall_time_reason": None if wall_observed else "no_completion_boundary_for_this_attempt" if outcome is None else
                    "prior_elapsed_gap_or_missing_observed_wall_boundary",
                "wall_scope": "framework_invocations_including_triggered_preparation; cold_campaign_setup_separate",
                "curve_scope": "all_charged_attempts_and_controls; task_yield_only_from_eligible_tested_subject_outcomes",
                "independent_unit": "tester_run; curve_points_are_dependent_not_independent_samples"})
    return output


def _holm(values):
    result = [None] * len(values)
    previous = 0.
    for rank, (value, index) in enumerate(sorted((p, i) for i, p in enumerate(values) if p is not None)):
        previous = max(previous, min(1., (len(values) - rank) * value))
        result[index] = float(previous)
    return result


def _bootstrap_curve_value(values, indices):
    values = np.asarray(values, float)
    means = values[indices].mean(axis=1)
    low, high = np.quantile(means, [.025, .975])
    return {"mean": float(values.mean()), "ci_low": float(low), "ci_high": float(high),
            "ci_reason": "degenerate_empirical_run_distribution" if low == high else None,
            "reason": None, "n_runs_used": len(values)}


def _aggregate_curves(curves, costs, config):
    """Pointwise run-bootstrap intervals, never bootstrap adaptive episodes."""
    by_run, groups = defaultdict(list), defaultdict(list)
    for row in curves:
        by_run[row["run_id"]].append(row)
    for row in costs:
        if row["framework"] in SEARCH_FRAMEWORKS:
            groups[(row["condition"], row["framework"])].append(row)
    expected = list(config["repetitions"])
    statistics = config.get("statistics", {})
    resamples = int(statistics.get("supplemental_curve_bootstrap_resamples", 2000))
    step = int(statistics.get("supplemental_curve_physical_step", 50))
    time_step = float(statistics.get("supplemental_curve_time_step_seconds", 60.))
    max_time_points = int(statistics.get("supplemental_curve_max_time_points", 50))
    if not 1 <= resamples <= 2000 or step < 1 or not _finite(time_step) or time_step <= 0 or not 2 <= max_time_points <= 100:
        raise EvidenceError("Aggregate curves require 1..2000 run bootstraps, a positive grid step and 2..100 time points")
    mandatory = {300, 500, *map(int, config.get("budgets", {}).get("report_prefixes", []))}
    if any(prefix < 1 for prefix in mandatory):
        raise EvidenceError("Aggregate physical-prefix checkpoints must be positive")
    endpoints = ("cumulative_task_failures", "cumulative_distinct_failing_cases")
    physical_output, time_output = [], []
    for condition in config["conditions"]:
        for framework in SEARCH_FRAMEWORKS:
            rows = groups[(condition, framework)]
            by_rep = {row["tester_rep"]: row for row in rows}
            cohort_reason = None
            if len(expected) != 10 or len(rows) != len(expected) or set(by_rep) != set(expected):
                cohort_reason = "missing_duplicate_or_unplanned_ten_run_set"
            elif any(row["status"] not in TERMINAL for row in rows):
                cohort_reason = "unfinished_tester_run"
            elif any(not row.get("model_id") or not row.get("scientific_config_id") for row in rows):
                cohort_reason = "missing_subject_or_scientific_configuration_identity"
            elif len({row["model_id"] for row in rows}) != 1 or len({row["scientific_config_id"] for row in rows}) != 1:
                cohort_reason = "incompatible_subject_or_scientific_configuration_across_runs"
            ordered = [by_rep[rep] for rep in expected] if cohort_reason is None else []
            maximum = max((len(by_run[row["run_id"]]) for row in rows), default=0)
            minimum = min((len(by_run[row["run_id"]]) for row in ordered), default=0)
            prefixes = sorted({1, *mandatory, *range(step, maximum + 1, step), *([minimum] if minimum else [])})
            model = ordered[0]["model_id"] if ordered else None
            science = ordered[0]["scientific_config_id"] if ordered else None
            seed = stable_seed(config["master_seed"], "physical_curve_run_bootstrap", condition, framework, model, science)
            indices = np.random.default_rng(seed).integers(0, len(expected), (resamples, len(expected)))
            base = {"condition": condition, "framework": framework, "model_id": model,
                "scientific_config_id": science, "observed_runs": len(rows), "required_runs": len(expected),
                "recorded_hardware_ids": sorted({item for row in rows for item in row["hardware_ids"]}),
                "n_runs_used": 0, "mean": None, "ci_low": None, "ci_high": None, "ci_reason": None,
                "ci_level": .95, "ci_method": "run_level_percentile_bootstrap_pointwise_not_simultaneous",
                "bootstrap_resamples": resamples, "bootstrap_seed": int(seed),
                "independent_unit": "one_tester_run_per_declared_repetition",
                "extrapolated": False}
            for prefix in prefixes:
                reached = [row for row in rows if len(by_run[row["run_id"]]) >= prefix]
                reason = cohort_reason or ("not_all_ten_runs_reached_this_charged_physical_prefix" if len(reached) != len(expected) else None)
                for endpoint in endpoints:
                    result = {**base, "physical_execution_prefix": prefix, "endpoint": endpoint,
                        "runs_with_reached_prefix": len(reached), "reason": reason,
                        "scope": "observed_committed_task_yield_at_equal_charged_physical_prefix; attempts_and_controls_charged",
                        "timing_required": False}
                    if reason is None:
                        values = [by_run[row["run_id"]][prefix - 1][endpoint] for row in ordered]
                        result.update(_bootstrap_curve_value(values, indices))
                        result["uncommitted_attempts_in_cohort_prefix"] = sum(
                            by_run[row["run_id"]][prefix - 1]["cumulative_uncommitted_attempts"] for row in ordered)
                    physical_output.append(result)

            # Wall time is comparable only within the recorded execution scope.
            # A contiguous observed prefix ends at the first missing boundary;
            # later notebook timestamps cannot bridge that gap.
            time_reason = cohort_reason
            if time_reason is None and (any(row["comparison_scope_id"] is None for row in ordered)
                    or len({row["comparison_scope_id"] for row in ordered}) != 1):
                time_reason = "missing_or_incompatible_recorded_hardware_concurrency_or_scientific_time_scope"
            observed_prefixes = []
            if time_reason is None:
                for row in ordered:
                    observed = []
                    for point in by_run[row["run_id"]]:
                        value = point["cumulative_inclusive_wall_seconds"]
                        if not _finite(value):
                            break
                        observed.append(point)
                    observed_prefixes.append(observed)
                if any(not points or points[-1]["cumulative_inclusive_wall_seconds"] <= 0 for points in observed_prefixes):
                    time_reason = "no_shared_positive_contiguous_observed_wall_time_support_for_all_ten_runs"
            if time_reason is not None:
                for endpoint in endpoints:
                    time_output.append({**base, "wall_seconds": None, "endpoint": endpoint,
                        "common_observed_support_end_seconds": None, "reason": time_reason,
                        "comparison_scope_id": None,
                        "scope": "aggregate_time_curve_unavailable; retain_observed_per_run_curves"})
                continue
            support_end = min(points[-1]["cumulative_inclusive_wall_seconds"] for points in observed_prefixes)
            # Grid construction is bounded and uses time support only. Outcomes
            # are an observed step function; they are never linearly interpolated.
            number = min(max_time_points, max(2, int(support_end / time_step) + 1))
            grid = np.linspace(0., support_end, number)
            time_seed = stable_seed(config["master_seed"], "wall_curve_run_bootstrap", condition,
                                    framework, ordered[0]["comparison_scope_id"])
            time_indices = np.random.default_rng(time_seed).integers(0, len(expected), (resamples, len(expected)))
            for value in grid:
                selected_points = []
                for points in observed_prefixes:
                    times = np.asarray([p["cumulative_inclusive_wall_seconds"] for p in points])
                    index = int(np.searchsorted(times, value, side="right")) - 1
                    selected_points.append(points[index] if index >= 0 else None)
                for endpoint in endpoints:
                    # Zero at the known run origin/before its first completion
                    # is an observed discovery count, never a missing tail fill.
                    values = [point[endpoint] if point is not None else 0 for point in selected_points]
                    result = {**base, "wall_seconds": float(value), "endpoint": endpoint,
                        "common_observed_support_end_seconds": float(support_end),
                        "bootstrap_seed": int(time_seed), "comparison_scope_id": ordered[0]["comparison_scope_id"],
                        "scope": "known_framework_time_origin_through_common_contiguous_observed_completion_support",
                        "interpolation": "right_continuous_completed_outcome_step_function; no_tail_extrapolation"}
                    result.update(_bootstrap_curve_value(values, time_indices))
                    time_output.append(result)
    return physical_output, time_output


def _rank_permutation(x, y, *, seed, resamples):
    a, b = rankdata(np.asarray(x, float)), rankdata(np.asarray(y, float))
    a -= a.mean(); b -= b.mean()
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    if norm <= 0:
        return {"rho": None, "p_value": None, "reason": "constant_endpoint_ranks"}
    rho = float(np.dot(a, b) / norm)
    rng = np.random.default_rng(seed)
    # Independent continuous random keys generate uniform permutation rows.
    permutations = rng.random((resamples, len(a))).argsort(axis=1)
    simulated = b[permutations] @ a / norm
    extreme = int(np.count_nonzero(np.abs(simulated) >= abs(rho) - 64 * np.finfo(float).eps))
    return {"rho": rho, "p_value": (extreme + 1) / (resamples + 1), "reason": None,
            "permutation_resamples": resamples, "permutation_seed": int(seed),
            "p_value_method": "two_sided_Monte_Carlo_permutation_of_Spearman_average_ranks_add_one",
            "p_value_resolution": 1 / (resamples + 1)}


def _associations(costs, config):
    expected = list(config["repetitions"])
    groups = defaultdict(list)
    for row in costs:
        if row["framework"] in SEARCH_FRAMEWORKS:
            groups[(row["condition"], row["framework"])].append(row)
    output = []
    resamples = int(config.get("statistics", {}).get("supplemental_permutation_resamples", 2000))
    if resamples < 1:
        raise EvidenceError("A positive prospective association permutation budget is required")
    for condition in config["conditions"]:
        family = []
        family_id = f"{condition}/all_prespecified_search_frameworks/effectiveness_vs_execution_throughput"
        for framework in SEARCH_FRAMEWORKS:
            rows = groups[(condition, framework)]
            by_rep = {row["tester_rep"]: row for row in rows}
            for effectiveness, efficiency in ASSOCIATIONS:
                result = {"condition": condition, "framework": framework,
                    "effectiveness_endpoint": effectiveness, "efficiency_endpoint": efficiency,
                    "observed_runs": len(rows), "required_runs": len(expected),
                    "independent_unit": "tester_run_conditional_on_one_subject_configuration_hardware_and_concurrency",
                    "family": family_id, "planned_family_size": len(SEARCH_FRAMEWORKS) * len(ASSOCIATIONS),
                    "rho": None, "p_value": None, "p_holm": None, "reject_exploratory": None,
                    "reason": None, "analysis_status": "exploratory_not_confirmatory",
                    "assumption": "independent_tester_runs_and_exchangeable_efficiency_ranks_under_the_null",
                    "interpretation": "within_framework_association; outcome-dependent_episode_length_and_search_paths_preclude_causal_speed_claims",
                    "avoids_shared_failure_numerator": True}
                if len(expected) != 10 or len(rows) != len(expected) or set(by_rep) != set(expected):
                    result["reason"] = "missing_duplicate_or_unplanned_ten_run_set"
                elif any(row["status"] not in TERMINAL for row in rows):
                    result["reason"] = "unfinished_tester_run"
                elif any(row.get("rate_reason") or not _finite(row.get(effectiveness)) or not _finite(row.get(efficiency)) for row in rows):
                    result["reason"] = "missing_eligible_outcomes_or_complete_positive_marginal_timing"
                elif any(row.get("comparison_scope_id") is None for row in rows):
                    result["reason"] = "missing_or_changed_recorded_hardware_concurrency_or_scientific_identity"
                elif len({row["comparison_scope_id"] for row in rows}) != 1:
                    result["reason"] = "incompatible_subject_configuration_hardware_or_concurrency_across_runs"
                elif len({row["charged_physical_executions"] for row in rows}) != 1:
                    result["reason"] = "unequal_observed_physical_exposure_across_runs"
                else:
                    seed = stable_seed(config["master_seed"], "supplemental_spearman", condition,
                                       framework, effectiveness, efficiency, rows[0]["comparison_scope_id"])
                    result.update(_rank_permutation([by_rep[r][effectiveness] for r in expected],
                        [by_rep[r][efficiency] for r in expected], seed=seed, resamples=resamples))
                    result["comparison_scope_id"] = rows[0]["comparison_scope_id"]
                family.append(result)
        for row, adjusted in zip(family, _holm([row["p_value"] for row in family])):
            row["p_holm"] = adjusted
            row["reject_exploratory"] = adjusted < config["statistics"]["alpha"] if adjusted is not None else None
        output.extend(family)
    return output


def _pareto(costs):
    groups = defaultdict(list)
    for row in costs:
        if (row["framework"] in SEARCH_FRAMEWORKS and row["comparison_scope_id"] is not None
                and row["rate_reason"] is None and row["status"] in TERMINAL):
            groups[(row["comparison_scope_id"], row["charged_physical_executions"])].append(row)
    output = []
    for row in costs:
        for endpoint in ("task_failures", "distinct_failing_cases"):
            reason = row["rate_reason"] or row["comparison_scope_reason"]
            if row["status"] not in TERMINAL:
                reason = reason or "unfinished_tester_run"
            peers = groups[(row["comparison_scope_id"], row["charged_physical_executions"])] if reason is None else []
            if reason is None and len({peer["framework"] for peer in peers}) < 2:
                reason = "no_other_framework_with_compatible_scope_and_observed_budget"
            dominated_by = None
            if reason is None:
                dominated_by = sorted(peer["run_id"] for peer in peers if peer["run_id"] != row["run_id"]
                    and peer[endpoint] >= row[endpoint]
                    and peer["marginal_testing_seconds"] <= row["marginal_testing_seconds"]
                    and (peer[endpoint] > row[endpoint] or peer["marginal_testing_seconds"] < row["marginal_testing_seconds"]))
            output.append({**_run_fields(row), "effectiveness_endpoint": endpoint,
                "effectiveness_value": row.get(endpoint), "minimized_cost": "marginal_testing_seconds",
                "measured_cost_seconds": row.get("marginal_testing_seconds"),
                "comparison_scope_id": row["comparison_scope_id"],
                "charged_physical_executions": row["charged_physical_executions"],
                "compatible_observations": len(peers), "dominated_by_run_ids": dominated_by,
                "observed_nondominated": not dominated_by if dominated_by is not None else None,
                "reason": reason, "unit": "observed_run_point; not_framework_rank_or_statistical_superiority",
                "scope": "same_subject_configuration_condition_hardware_concurrency_cost_definition_and_charged_budget"})
    return output


def _overlap(runs, metrics_by_id, discovery_truth):
    groups = defaultdict(dict)
    source_episodes = {}
    run_group = {}
    for run in runs:
        metric = metrics_by_id.get(run["run_id"])
        if not metric or not _common_metric(metric):
            continue
        if not metric.get("model_id") or not metric.get("scientific_config_id"):
            continue
        scope = (metric["condition"], metric["model_id"], metric["scientific_config_id"])
        entry = groups[scope].setdefault(metric["framework"], {"runs": [], "sets": {name: set() for name in SET_UNITS},
            "tested_component_executions": set(), "known_component_executions": set(),
            "observed_cases": set(), "missing_failure_semantics": 0})
        entry["runs"].append(metric)
        run_group[run["run_id"]] = entry
        for row in run["rows"]:
            if not _common_outcome(row):
                continue
            source_episodes[(run["run_id"], row["episode_id"])] = row
            entry["observed_cases"].add(row["case_id"])
            if row.get("fault_instance_id"):
                entry["tested_component_executions"].add((run["run_id"], row["episode_id"]))
            if row["failure"]:
                entry["sets"][SET_UNITS[0]].add(row["case_id"])
                if row.get("semantic_group") is not None:
                    entry["sets"][SET_UNITS[1]].add(digest(row["semantic_group"]))
                else:
                    entry["missing_failure_semantics"] += 1
    for truth in discovery_truth:
        source_key = (truth.get("source_run_id"), truth.get("source_episode_id"))
        source = source_episodes.get(source_key)
        if source is None:
            continue
        if truth.get("source_case_id") != source["case_id"]:
            raise EvidenceError("Independent component truth does not match its declared source case")
        fault_id = source.get("fault_instance_id")
        if not fault_id:
            continue
        if truth.get("fault_instance_id") not in (None, fault_id):
            raise EvidenceError("Independent component truth refers to a different fault instance")
        entry = run_group[truth["source_run_id"]]
        case_fault = digest([fault_id, source["case_id"]])
        independent_ids = (truth.get("clean_episode_id"), truth.get("faulty_episode_id"))
        replay = (truth.get("replay_verified") is True and all(independent_ids)
                  and len(set((*independent_ids, truth["source_episode_id"]))) == 3)
        known_inactive = truth.get("classification") in ("inactive", "numerically_ineffective")
        if isinstance(truth.get("induced_failure"), bool) and (replay or known_inactive):
            entry["known_component_executions"].add(source_key)
        if truth.get("induced_failure") is True and replay and truth.get("classification") == "behavioural":
            entry["sets"][SET_UNITS[2]].add(fault_id)
            entry["sets"][SET_UNITS[3]].add(case_fault)
    output = []
    for (condition, model, scientific), by_framework in groups.items():
        for left, right in combinations(SEARCH_FRAMEWORKS, 2):
            a, b = by_framework.get(left), by_framework.get(right)
            for unit in SET_UNITS:
                present = a is not None and b is not None and bool(a["observed_cases"]) and bool(b["observed_cases"])
                aset, bset = (a["sets"][unit], b["sets"][unit]) if present else (set(), set())
                union, intersection = aset | bset, aset & bset
                component = unit in SET_UNITS[2:]
                reason = "one_or_both_frameworks_have_no_observed_eligible_run" if not present else None
                if reason is None and component and (not a["tested_component_executions"] or not b["tested_component_executions"]):
                    reason = "no_applicable_observed_component_case_units_on_one_or_both_sides"
                if reason is None and not union:
                    reason = "empty_observed_positive_union"
                left_reps = sorted(r["tester_rep"] for r in a["runs"]) if a else []
                right_reps = sorted(r["tester_rep"] for r in b["runs"]) if b else []
                budgets_a = sorted((r["tester_rep"], r["charged_physical_executions"]) for r in a["runs"]) if a else []
                budgets_b = sorted((r["tester_rep"], r["charged_physical_executions"]) for r in b["runs"]) if b else []
                output.append({"condition": condition, "model_id": model, "scientific_config_id": scientific,
                    "left": left, "right": right, "positive_set_unit": unit,
                    "left_observed_runs": len(a["runs"]) if a else 0, "right_observed_runs": len(b["runs"]) if b else 0,
                    "left_tester_reps": left_reps, "right_tester_reps": right_reps,
                    "left_positive_count": len(a["sets"][unit]) if a else None,
                    "right_positive_count": len(b["sets"][unit]) if b else None,
                    "observed_intersection": len(intersection) if present else None,
                    "observed_union": len(union) if present else None,
                    "left_only_observed_positives": len(aset - bset) if present else None,
                    "right_only_observed_positives": len(bset - aset) if present else None,
                    "observed_positive_jaccard": len(intersection) / len(union) if reason is None else None,
                    "overlap_reason": reason,
                    "same_observed_repetitions_and_physical_budgets": bool(present and left_reps == right_reps and budgets_a == budgets_b),
                    "left_known_component_execution_units": len(a["known_component_executions"]) if a and component else None,
                    "right_known_component_execution_units": len(b["known_component_executions"]) if b and component else None,
                    "left_unknown_component_execution_units": len(a["tested_component_executions"] - a["known_component_executions"]) if a and component else None,
                    "right_unknown_component_execution_units": len(b["tested_component_executions"] - b["known_component_executions"]) if b and component else None,
                    "left_failures_missing_semantic_evidence": a["missing_failure_semantics"] if a and unit == SET_UNITS[1] else None,
                    "right_failures_missing_semantic_evidence": b["missing_failure_semantics"] if b and unit == SET_UNITS[1] else None,
                    "truth_recall": None, "true_fault_overlap": None,
                    "absence_interpretation": "not_observed_positive; not_proof_of_negative_or_undetectable",
                    "scope": "descriptive_unions_of_observed_positives; shared_subject_and_controls_preserve_dependence; no_paired_run_inference",
                    "limitation": "adaptive_suites_and_unequal_or_incomplete_exposure_can_change_overlap; no_exhaustive_fault_truth_denominator"})
    return output


def supplemental_tables(runs, metrics, discovery_truth, config):
    """Return CSV-ready tables without changing inputs or experiment state.

    ``runs`` and ``metrics`` are the existing analysis reader/summarizer outputs.
    ``discovery_truth`` contains the independent matched replay classifications.
    No result is extrapolated beyond charged attempts or missing tester runs.
    """
    runs_by_id = {run["run_id"]: run for run in runs}
    metrics_by_id = {row["run_id"]: row for row in metrics}
    if len(runs_by_id) != len(runs) or len(metrics_by_id) != len(metrics):
        raise EvidenceError("Supplemental analysis refuses duplicate run identities")
    if set(runs_by_id) != set(metrics_by_id):
        raise EvidenceError("Supplemental analysis requires one summary per observed run")
    costs = _cost_effectiveness(runs_by_id, metrics)
    curves = _curves(runs, metrics_by_id)
    physical_curves, time_curves = _aggregate_curves(curves, costs, config)
    return {"measured_cost_effectiveness": costs,
            "cumulative_discovery_curves": curves,
            "aggregate_physical_discovery_curves": physical_curves,
            "aggregate_time_discovery_curves": time_curves,
            "effectiveness_efficiency_associations": _associations(costs, config),
            "descriptive_pareto": _pareto(costs),
            "observed_complementarity": _overlap(runs, metrics_by_id, discovery_truth),
            "supplemental_scope_notes": [
                {"topic": "cost", "note": "Rates use complete positive measured marginal wall time; cold/shared setup is not silently amortized. Native mixed units are excluded."},
                {"topic": "curves", "note": "Every charged physical attempt, control and interrupted attempt remains on the x-axis. Unknown elapsed tails stay null; no extrapolation or episode-level confidence intervals."},
                {"topic": "associations", "note": "Two prospective effectiveness-versus-throughput rank tests per search framework/condition. Require all ten complete compatible runs; constant or missing groups stay undefined. Holm retains the full planned family, including unavailable tests."},
                {"topic": "pareto", "note": "Descriptive observed run points only, within one subject/configuration/condition/hardware/concurrency/cost scope and charged budget. No universal framework ranking or statistical superiority claim."},
                {"topic": "complementarity", "note": "Jaccard concerns observed positive sets only. Unobserved positives and unvalidated cases retain unknown truth; these are not true fault recall or exhaustive fault-overlap estimates."},
                {"topic": "uncertainty", "note": "Aggregate curves require all ten compatible independent tester runs and shared reached support. Intervals bootstrap runs, not adaptive episodes; they are pointwise 95%, not simultaneous bands. Wall-time means use observed step functions only through common contiguous observed support; missing support has a reason, never an extrapolated tail."},
            ]}
