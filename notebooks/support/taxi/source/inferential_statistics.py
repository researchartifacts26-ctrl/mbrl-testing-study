"""Run-level summaries and prespecified comparisons for the Taxi study.

An episode is not an independent replication of an adaptive tester. The
published checkpoint has independent tester runs; retrained conditions have
matched training blocks. Native framework decisions are analyzed elsewhere.
See docs/inferential_statistics.md for the hypotheses and interpretation.
"""

from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
from math import comb
from numbers import Real

import numpy as np


COMPARABLE_FRAMEWORKS = ("QD-Testing", "MDPFuzz", "CureFuzz", "Indago", "GMBT")
PRIMARY_ENDPOINTS = ("failure_rate", "distinct_failing_starts", "failure_type_count")
EFFICIENCY_ENDPOINTS = ("wall_seconds", "framework_overhead_seconds")
EXPERIMENT_FIELDS = ("dataset", "study_id", "task", "environment", "agent")
STRATUM_FIELDS = (*EXPERIMENT_FIELDS, "native_claim", "native_unit", "intervention_scope")
DEFAULT_METRICS = (
    *PRIMARY_ENDPOINTS, "reference_failing_reset_states", "failure_scenario_recall",
    "reference_failure_type_coverage", "common_subject_episodes", "common_task_failures",
    "actual_executions", "environment_transitions", "subject_policy_actions", "all_evaluated_policy_actions", "setup_actions",
    "distinct_evaluated_policies", "initial_configuration_coverage_300",
    "visited_state_coverage_500", "reachable_state_coverage_404",
    "nonterminal_state_coverage_400", "state_action_coverage_2400",
    "auxiliary_inclusive_state_coverage_500", "native_decisions", "native_alarms",
    "native_inconclusive", "wall_seconds", "execution_seconds", "training_seconds",
    "framework_overhead_seconds", "persistence_seconds", "recovery_seconds",
    "independent_alarm_validation_seconds", "independent_trace_validation_seconds",
    "native_wall_without_independent_validation_seconds", "tester_and_validation_residual_seconds",
    "cpu_seconds", "subject_inference_seconds", "all_policy_inference_seconds", "environment_seconds", "oracle_seconds",
    "tester_intervention_seconds", "charged_executions_per_wall_second",
    "wall_seconds_per_common_failure", "first_failure_execution_index",
    "first_failure_wall_seconds", "censoring_execution_count", "censoring_wall_seconds",
)


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and bool(np.isfinite(value))


def _true(value):
    return isinstance(value, (bool, np.bool_)) and bool(value)


def _vector(values):
    if not all(_finite(value) for value in values):
        raise ValueError("Statistical inputs must be finite numbers, without missing observations")
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 1 or result.size == 0:
        raise ValueError("Statistical inputs must be nonempty one-dimensional samples")
    return result


def _seed(seed, *parts):
    data = json.dumps([int(seed), *parts], sort_keys=True, separators=(",", ":"), allow_nan=False)
    return int.from_bytes(sha256(data.encode()).digest()[:8], "little") % (2**32)


@lru_cache(maxsize=8)
def _allocations(total, left_size):
    count = comb(total, left_size)
    if count > 2_000_000:
        raise ValueError("This exact test is configured for ten runs per arm; too many allocations")
    return np.fromiter((i for group in combinations(range(total), left_size) for i in group),
                       dtype=np.int32, count=count * left_size).reshape(count, left_size)


@lru_cache(maxsize=8)
def _signs(size):
    if size > 20:
        raise ValueError("Too many blocks for exhaustive sign permutations")
    bits = (np.arange(2**size, dtype=np.uint32)[:, None] >> np.arange(size, dtype=np.uint32)) & 1
    return bits.astype(np.float64) * 2 - 1


def exact_independent_permutation(left, right):
    """Two-sided exact label test under equality of the run distributions.

    Every allocation, including the observed allocation, is enumerated. This
    is not a mean-only test under arbitrary heteroskedastic distributions.
    """
    left, right = _vector(left), _vector(right)
    joined = np.concatenate((left, right))
    # Centering reduces cancellation when measured times have a large offset.
    joined = joined - joined.mean()
    observed = float(joined[:len(left)].mean() - joined[len(left):].mean())
    sums = joined[_allocations(len(joined), len(left))].sum(axis=1)
    statistics = sums / len(left) - (joined.sum() - sums) / len(right)
    tolerance = 64 * np.finfo(float).eps * float(np.max(np.abs(joined)))
    count = int(np.count_nonzero(np.abs(statistics) >= abs(observed) - tolerance))
    return {"statistic": float(left.mean() - right.mean()), "p_value": count / len(statistics),
            "permutations": len(statistics), "tail_count": count,
            "null": "identical_run_distributions_with_exchangeable_framework_labels"}


def exact_paired_permutation(left, right):
    """Two-sided sign-swap test under within-block label exchangeability."""
    left, right = _vector(left), _vector(right)
    if len(left) != len(right):
        raise ValueError("Paired samples must contain the same training blocks")
    differences = left - right
    observed = float(differences.mean())
    statistics = _signs(len(differences)) @ differences / len(differences)
    tolerance = 64 * np.finfo(float).eps * float(np.max(np.abs(differences)))
    count = int(np.count_nonzero(np.abs(statistics) >= abs(observed) - tolerance))
    return {"statistic": observed, "p_value": count / len(statistics),
            "permutations": len(statistics), "tail_count": count,
            "null": "framework_labels_exchangeable_within_each_independent_training_block"}


def holm_adjust(p_values, family_size=None):
    """Holm adjustment; missing planned tests retain their family positions.

    Unavailable tests act as unreported p=1 for the adjustment. They remain
    missing in the output and are never reported as tested null hypotheses.
    """
    tested = []
    for index, value in enumerate(p_values):
        if value is None:
            continue
        if not _finite(value) or not 0 <= value <= 1:
            raise ValueError("A p-value must be between zero and one or None")
        tested.append((float(value), index))
    size = len(p_values) if family_size is None else int(family_size)
    if size < len(p_values):
        raise ValueError("Family size cannot omit a planned contrast")
    adjusted, previous = [None] * len(p_values), 0.0
    for rank, (value, index) in enumerate(sorted(tested)):
        previous = max(previous, min(1.0, (size - rank) * value))
        adjusted[index] = previous
    return adjusted


def cliffs_delta(left, right):
    left, right = _vector(left), _vector(right)
    return float(np.sign(left[:, None] - right).mean())


def _bootstrap(left, right=None, *, paired=False, n_resamples=10000, seed=0,
               confidence=.95, unavailable=None):
    """Percentile interval for a run mean or a difference of run means."""
    result = {"ci_low": None, "ci_high": None, "ci_confidence_level": confidence,
              "ci_resamples": n_resamples, "ci_seed": int(seed),
              "ci_method": "percentile_bootstrap_linear_quantile",
              "ci_unit": "training_block" if paired else "independent_tester_run"}
    if unavailable:
        return {**result, "ci_status": unavailable}
    if n_resamples < 100 or not 0 < confidence < 1:
        raise ValueError("Use at least 100 resamples and a confidence level between zero and one")
    left = _vector(left)
    right = None if right is None else _vector(right)
    rng = np.random.default_rng(seed)
    if right is not None and paired:
        if len(left) != len(right):
            raise ValueError("Paired bootstrap requires aligned blocks")
        differences = left - right
        draws = differences[rng.integers(0, len(differences), (n_resamples, len(differences)))].mean(axis=1)
    else:
        draws = left[rng.integers(0, len(left), (n_resamples, len(left)))].mean(axis=1)
        if right is not None:
            draws -= right[rng.integers(0, len(right), (n_resamples, len(right)))].mean(axis=1)
    lower, upper = np.quantile(draws, [(1 - confidence) / 2, (1 + confidence) / 2], method="linear")
    if lower == upper:
        return {**result, "ci_status": "unavailable_degenerate_empirical_distribution"}
    return {**result, "ci_low": float(lower), "ci_high": float(upper),
            "ci_status": "approximate_small_sample_interval"}


def _strata(rows):
    return tuple(name for name in STRATUM_FIELDS if any(name in row for row in rows))


def _groups(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(name) for name in fields)].append(row)
    return groups


def _run_index(rows):
    indexed = {}
    for row in rows:
        run = row["run"]
        if not isinstance(run, (int, np.integer)) or isinstance(run, (bool, np.bool_)):
            raise ValueError("Run/block identifiers must be integers")
        if int(run) in indexed:
            raise ValueError(f"Duplicate run/block {run}; never pool multiple experiments as repetitions")
        indexed[int(run)] = row
    return indexed


def _hardware(rows):
    values = []
    for row in rows:
        hardware = row.get("hardware_ids")
        if hardware is None:
            hardware = [row["hardware_id"]] if row.get("hardware_id") is not None else None
        values.append(tuple(sorted(set(hardware))) if hardware is not None else None)
    return values


def _timing_status(left, right=None, paired=False):
    combined = left if right is None else left + right
    if not all(_true(row.get("timing_comparable")) for row in combined):
        return "unavailable_incomplete_or_interrupted_timing"
    left_hardware = _hardware(left)
    right_hardware = [] if right is None else _hardware(right)
    observed = left_hardware + right_hardware
    if all(value is None for value in observed):
        return None  # The caller's explicit timing-comparability flag is the contract.
    if any(value is None or len(value) != 1 for value in observed):
        return "unavailable_missing_or_mixed_hardware"
    if paired and right is not None:
        if any(a != b for a, b in zip(left_hardware, right_hardware)):
            return "unavailable_different_hardware_within_block"
    elif len(set(observed)) != 1:
        return "unavailable_different_hardware_across_independent_runs"
    return None


def _timing_metric(metric):
    return "seconds" in metric or metric == "charged_executions_per_wall_second"


def _pair_status(left, right, required, metric, budget, paired):
    if set(left) != set(required) or set(right) != set(required):
        return "unavailable_missing_or_unplanned_runs"
    ordered_left, ordered_right = [left[i] for i in required], [right[i] for i in required]
    combined = ordered_left + ordered_right
    if not all(_true(row.get("complete")) for row in combined):
        return "unavailable_incomplete_runs"
    if not all(_true(row.get("primary_eligible")) for row in combined):
        return "unavailable_ineligible_primary_endpoint"
    for row in combined:
        # These columns are present in the campaign extractor. Lightweight
        # callers without them explicitly assume this contract in eligibility.
        for field in ("actual_executions", "common_subject_episodes"):
            if field in row and row[field] != budget:
                return "unavailable_unequal_or_unfulfilled_execution_budget"
    if not all(_finite(row.get(metric)) for row in combined):
        return "unavailable_missing_metric"
    if _timing_metric(metric):
        return _timing_status(ordered_left, ordered_right, paired)
    return None


def compare_runs(rows, config):
    """Compare the five compatible initial-state searches, at a fixed budget.

    Returns one row per planned pair and endpoint, including unavailable
    comparisons. Ten complete planned runs (IDs 1..10) are required. Merely
    supplying a verification configuration cannot lower that requirement.
    """
    rows = list(rows)
    settings = config.get("statistics", {})
    alpha = float(settings.get("alpha", .05))
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    primary = tuple(settings.get("primary_endpoints", PRIMARY_ENDPOINTS))
    efficiency = tuple(settings.get("efficiency_endpoints", EFFICIENCY_ENDPOINTS))
    endpoints = primary + efficiency
    if len(set(endpoints)) != len(endpoints):
        raise ValueError("A prespecified endpoint cannot occur in two families")
    selected = [row for row in rows if row.get("framework") in COMPARABLE_FRAMEWORKS
                and row.get("comparison_group") == "initial_state_search"]
    if not selected:
        return []
    fields = (*_strata(selected), "condition")
    required = tuple(range(1, 11))
    results = []
    for stratum, records in sorted(_groups(selected, fields).items(), key=lambda item: repr(item[0])):
        identity = dict(zip(fields, stratum))
        population = identity["condition"]
        paired = population != "published"
        arms = {name: _run_index([row for row in records if row["framework"] == name])
                for name in COMPARABLE_FRAMEWORKS}
        for metric in endpoints:
            family = []
            for left_name, right_name in combinations(COMPARABLE_FRAMEWORKS, 2):
                left, right = arms[left_name], arms[right_name]
                status = _pair_status(left, right, required, metric, config.get("budget", 1500), paired)
                left_values = [float(left[i][metric]) for i in required if i in left and
                               _true(left[i].get("complete")) and _finite(left[i].get(metric))]
                right_values = [float(right[i][metric]) for i in required if i in right and
                                _true(right[i].get("complete")) and _finite(right[i].get(metric))]
                row = {**identity, "endpoint": metric, "framework_left": left_name,
                       "framework_right": right_name, "comparison_group": "initial_state_search",
                       "design": "matched_training_blocks" if paired else "independent_frozen_checkpoint_runs",
                       "test": "exact_paired_sign_swap" if paired else "exact_independent_label_permutation",
                       "test_status": status or "tested", "required_runs_per_framework": 10,
                       "run_ids_left": sorted(left), "run_ids_right": sorted(right),
                       "n_left": len(left_values), "n_right": len(right_values),
                       "values_left": left_values, "values_right": right_values,
                       "mean_left": float(np.mean(left_values)) if left_values else None,
                       "mean_right": float(np.mean(right_values)) if right_values else None,
                       "mean_difference": None, "effect_size": None,
                       "effect_size_name": "matched_win_fraction_with_half_ties" if paired else "Cliffs_delta",
                       "matched_tie_fraction": None, "p_value": None, "p_adjusted": None,
                       "permutations": None, "null": None, "reject_holm": None,
                       "alpha": alpha, "multiplicity": "Holm",
                       "holm_family": {**identity, "endpoint": metric}, "holm_family_size": 10,
                       "direction": "left_minus_right; positive is not necessarily better",
                       "no_rejection_is_not_equivalence": True}
                if status is None:
                    test = exact_paired_permutation(left_values, right_values) if paired else exact_independent_permutation(left_values, right_values)
                    row.update({"mean_difference": test["statistic"], "p_value": test["p_value"],
                                "permutations": test["permutations"], "null": test["null"]})
                    if paired:
                        differences = np.asarray(left_values) - right_values
                        row["effect_size"] = float(np.mean(differences > 0) + .5 * np.mean(differences == 0))
                        row["matched_tie_fraction"] = float(np.mean(differences == 0))
                        if np.all(differences == 0):
                            row["test_status"] = "uninformative_zero_paired_differences"
                    else:
                        row["effect_size"] = cliffs_delta(left_values, right_values)
                        if len(set(left_values + right_values)) == 1:
                            row["test_status"] = "uninformative_constant_endpoint"
                    if not any(left_values + right_values):
                        row["test_status"] = "uninformative_all_zero_endpoint"
                interval_seed = _seed(config.get("master_seed", 2026), "comparison", identity,
                                      metric, left_name, right_name)
                row.update(_bootstrap(left_values, right_values, paired=paired,
                                      n_resamples=int(settings.get("bootstrap_samples", 10000)),
                                      seed=interval_seed, unavailable=status))
                family.append(row)
            adjusted = holm_adjust([row["p_value"] for row in family])
            for row, p_value in zip(family, adjusted):
                row["p_adjusted"] = p_value
                row["reject_holm"] = bool(p_value <= alpha) if p_value is not None else None
            results.extend(family)
    return results


def summarize_runs(rows, n_resamples=10000, seed=2026, metrics=None):
    """Long-form run summaries for every method, without merging native units.

    Means are unweighted means of completed run values. Undefined metrics
    remain missing. Intervals require all ten complete planned repetitions.
    """
    rows = list(rows)
    if not rows:
        return []
    fields = (*_strata(rows), "framework", "condition")
    metrics = tuple(metrics) if metrics is not None else tuple(
        field for field in DEFAULT_METRICS if any(field in row for row in rows))
    if len(set(metrics)) != len(metrics):
        raise ValueError("A summary metric must occur only once")
    result = []
    required = set(range(1, 11))
    for key, group in sorted(_groups(rows, fields).items(), key=lambda item: repr(item[0])):
        identity = dict(zip(fields, key))
        indexed = _run_index(group)
        ordered = [indexed[run] for run in sorted(indexed)]
        complete = [row for row in ordered if _true(row.get("complete"))]
        for metric in metrics:
            values = [float(row[metric]) for row in complete if _finite(row.get(metric))]
            valid_runs = [int(row["run"]) for row in complete if _finite(row.get(metric))]
            status = None
            if set(indexed) != required:
                status = "unavailable_missing_or_unplanned_runs"
            elif len(complete) != 10:
                status = "unavailable_incomplete_runs"
            elif len(values) != 10:
                status = "unavailable_missing_metric"
            elif _timing_metric(metric):
                status = _timing_status(complete)
            quantiles = np.quantile(values, [.25, .5, .75], method="linear") if values else [None] * 3
            summary = {**identity, "metric": metric, "required_runs": 10,
                       "recorded_runs": len(ordered), "complete_runs": len(complete),
                       "valid_runs": len(values), "missing_metric_runs": len(complete) - len(values),
                       "run_ids": valid_runs, "run_values": values,
                       "mean": float(np.mean(values)) if values else None,
                       "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                       "minimum": min(values) if values else None,
                       "maximum": max(values) if values else None,
                       "q25": float(quantiles[0]) if values else None,
                       "median": float(quantiles[1]) if values else None,
                       "q75": float(quantiles[2]) if values else None,
                       "iqr": float(quantiles[2] - quantiles[0]) if values else None,
                       "summary_status": "complete" if status is None else "partial_or_not_comparable",
                       "descriptive_only": True,
                       "sampling_scope": "conditional_on_published_checkpoint" if identity["condition"] == "published"
                            else "independent_training_blocks_with_one_tester_run_per_block"}
            summary.update(_bootstrap(values, paired=identity["condition"] != "published",
                                      n_resamples=int(n_resamples),
                                      seed=_seed(seed, "summary", identity, metric), unavailable=status))
            result.append(summary)
    return result


def compare_fault_detection(detection_rows, run_rows, config):
    """Compare matched binary discoveries of independently validated task faults.

    Only the same five budget-compatible searches enter. A native alarm, an
    injected component, or a missing counterfactual never becomes a discovery.
    Ten independently trained, matched fault blocks are required per contrast.
    A detection means at least one newly failing tested episode in that block;
    it is not a universal sensitivity estimate for all possible internal faults.
    """
    run_rows = list(run_rows)
    merged = []
    for detection in detection_rows:
        if detection.get("framework") not in COMPARABLE_FRAMEWORKS:
            continue
        if detection.get("condition") in {"published", "native_clean", "clean", "sham"}:
            continue
        possible = [row for row in run_rows if all(row.get(key) == detection.get(key)
                    for key in ("framework", "condition", "run")) and
                    all(row.get(key) == detection[key] for key in EXPERIMENT_FIELDS if key in detection)]
        if len(possible) > 1:
            raise ValueError("Counterfactual data require task/agent/study identifiers to resolve matched runs")
        if not possible:
            continue
        source = possible[0]
        observed = detection.get("detected_observable_internal_fault")
        correct_scope = detection.get("intervention_scope") == "matched_planning_exposure_subject_under_the_actual_test_rule"
        boolean_observation = isinstance(observed, (bool, np.bool_))
        merged.append({**source,
                       "complete": _true(source.get("complete")) and _true(detection.get("complete")),
                       "primary_eligible": _true(source.get("primary_eligible")) and correct_scope and
                                           detection.get("native_alarm_claim") is False,
                       "fault_detection": float(observed) if boolean_observation else None})
    settings = {**config.get("statistics", {}), "primary_endpoints": ["fault_detection"],
                "efficiency_endpoints": []}
    comparisons = compare_runs(merged, {**config, "statistics": settings})
    for row in comparisons:
        row["claim"] = "at_least_one_new_task_failure_under_matched_internal_fault_intervention"
        row["detection_scope"] = "the_prespecified_fault_block_population_and_actual_input_search_rule"
        row["risk_difference"] = row["mean_difference"]
        row["discordant_left_only"] = None
        row["discordant_right_only"] = None
        if row["p_value"] is not None:
            pairs = list(zip(row["values_left"], row["values_right"]))
            row["discordant_left_only"] = sum(a == 1 and b == 0 for a, b in pairs)
            row["discordant_right_only"] = sum(a == 0 and b == 1 for a, b in pairs)
            row["test"] = "exact_matched_binary_sign_swap_equivalent_to_exact_McNemar"
    return comparisons
