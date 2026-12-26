"""Run-level, compatibility-gated statistics for saved LunarLander evidence.

This module consumes verified compact run metrics, never experiment objects.
Tester repetitions are the units of analysis conditional on the fixed saved
subject and shared assets. Equal repetition numbers do NOT establish pairing.
Missing/invalid observations remain visible in eligibility tables. No native
alarm, training-population, APFD, cross-task Friedman, or Nemenyi inference is
manufactured here.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
import hashlib
import json
import math
from numbers import Real

import numpy as np
import scipy
from scipy import stats

from .core.schema import FRAMEWORKS, CONDITIONS, LEARNING_FRAMEWORKS


VERSION = "lunar_run_statistics_v1"
DEFAULT_ENDPOINTS = ("failure_rate", "distinct_failing_input_ids", "execution_seconds")
ALLOWED_ENDPOINTS = frozenset(DEFAULT_ENDPOINTS + (
    "task_failures", "common_eligible_episodes", "invocation_wall_seconds",
))
TIME_ENDPOINTS = frozenset({"execution_seconds", "invocation_wall_seconds"})
COUNT_ENDPOINTS = frozenset({"distinct_failing_input_ids", "task_failures", "common_eligible_episodes"})
RUN_SCOPE = "independent tester-run values conditional on one saved subject and shared assets"


class StatisticsError(ValueError):
    """Malformed settings or ambiguous metric identities, not a missing result."""


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and math.isfinite(float(value))


def _settings(settings):
    if settings is None:
        settings = {}
    if not isinstance(settings, dict):
        raise StatisticsError("Analysis settings must be a mapping")
    options = {
        "alpha": 0.05, "bootstrap_resamples": 2000, "bootstrap_seed": 48312,
        "minimum_valid_runs": 2, "require_ten_for_final": True,
        "paired_comparisons": False, "include_head_complete_sensitivity": True,
        "endpoints": list(DEFAULT_ENDPOINTS),
    }
    options.update(settings)
    if "require_ten" in settings:
        if "require_ten_for_final" in settings and settings["require_ten_for_final"] != settings["require_ten"]:
            raise StatisticsError("Conflicting ten-run settings")
        options["require_ten_for_final"] = settings["require_ten"]
    for key in ("require_ten_for_final", "paired_comparisons", "include_head_complete_sensitivity"):
        if type(options[key]) is not bool:
            raise StatisticsError(key + " must be bool")
    if options["paired_comparisons"]:
        raise StatisticsError("This route is explicitly unpaired; equal repetition numbers do not establish pairing")
    if not _finite(options["alpha"]) or not 0 < options["alpha"] < 1:
        raise StatisticsError("alpha must be finite and strictly between zero and one")
    for key, minimum in (("bootstrap_resamples", 1), ("bootstrap_seed", 0), ("minimum_valid_runs", 2)):
        if type(options[key]) is not int or options[key] < minimum:
            raise StatisticsError(key + " must be an integer >= " + str(minimum))
    if options["minimum_valid_runs"] > 10:
        raise StatisticsError("This frozen study has ten planned tester repetitions")
    endpoints = options["endpoints"]
    if (type(endpoints) not in (list, tuple) or not endpoints or len(set(endpoints)) != len(endpoints)
            or any(x not in ALLOWED_ENDPOINTS for x in endpoints)):
        raise StatisticsError("Unsupported or duplicate endpoints")
    options["endpoints"] = list(endpoints)
    options["alpha"] = float(options["alpha"])
    return options


def holm_adjust(pvalues):
    """Holm step-down adjusted p-values, in original order; invalid p is error.

    Callers must define the comparison family before invoking this helper.
    Unknown/null tests cannot silently become p=1 or vanish without reporting.
    """
    values = list(pvalues)
    if any(not _finite(p) or not 0 <= p <= 1 for p in values):
        raise StatisticsError("Holm p-values must be finite real numbers in [0,1]")
    order = sorted(range(len(values)), key=lambda i: (float(values[i]), i))
    adjusted = [None] * len(values)
    previous = 0.0
    for rank, index in enumerate(order):
        previous = max(previous, (len(values) - rank) * float(values[index]))
        adjusted[index] = min(1.0, previous)
    return adjusted


def bootstrap_mean(values, *, seed=48312, samples=2000, alpha=0.05):
    """Percentile bootstrap over independent run values, not episodes."""
    values = list(values)
    if any(not _finite(v) for v in values):
        raise StatisticsError("Bootstrap input contains missing, nonfinite or nonnumeric values")
    if type(samples) is not int or samples < 1 or type(seed) is not int or seed < 0:
        raise StatisticsError("Invalid bootstrap resamples or seed")
    if not _finite(alpha) or not 0 < alpha < 1:
        raise StatisticsError("Invalid bootstrap alpha")
    n = len(values)
    row = {"n": n, "mean": None, "sd": None, "ci_low": None, "ci_high": None,
           "confidence_level": 1.0 - float(alpha), "bootstrap_resamples": samples,
           "bootstrap_seed": seed, "bootstrap_unit": RUN_SCOPE,
           "ci_status": "unavailable_no_valid_runs"}
    if not n:
        return row
    a = np.asarray(values, dtype=float)
    row["mean"] = float(a.mean())
    if n < 2:
        row["ci_status"] = "unavailable_one_run_is_descriptive"
        return row
    row["sd"] = float(a.std(ddof=1))
    rng = np.random.default_rng(seed)
    means = a[rng.integers(0, n, size=(samples, n))].mean(axis=1)
    row["ci_low"] = float(np.quantile(means, alpha / 2))
    row["ci_high"] = float(np.quantile(means, 1 - alpha / 2))
    row["ci_status"] = "computed_percentile_bootstrap"
    return row


def cliffs_delta(a, b):
    """P(A>B)-P(A<B), with ties contributing zero; positive means A is larger."""
    x, y = list(a), list(b)
    if not x or not y or any(not _finite(v) for v in x + y):
        raise StatisticsError("Cliff's delta requires two nonempty finite samples")
    numerator = sum(int(av > bv) - int(av < bv) for av in x for bv in y)
    return float(numerator / (len(x) * len(y)))


def _seed(root_seed, *parts):
    encoded = json.dumps([root_seed, *parts], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return int.from_bytes(hashlib.sha256(encoded.encode("utf-8")).digest()[:8], "big")


def _planned(framework, condition):
    if framework in LEARNING_FRAMEWORKS:
        return condition == "native_learning"
    if framework == "CUSUM-RL":
        return condition == "offline_stationarity"
    return condition in CONDITIONS


def _number_issue(row, field):
    if field not in row:
        return "missing_" + field
    value = row[field]
    if value is None:
        return "null_" + field
    if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)):
        return "nonnumeric_" + field
    if not math.isfinite(float(value)):
        return "nonfinite_" + field
    if value < 0:
        return "negative_" + field
    if field in COUNT_ENDPOINTS and type(value) is not int:
        return "noninteger_" + field
    if field == "failure_rate" and value > 1:
        return "failure_rate_out_of_range"
    return None


def _row_issues(row, endpoint, population):
    issues = []
    for key in ("complete", "comparable_run"):
        if key not in row:
            issues.append("missing_" + key)
        elif type(row[key]) is not bool:
            issues.append("invalid_boolean_" + key)
        elif row[key] is not True:
            issues.append("primary_endpoint_incomplete" if key == "complete" else "run_not_comparable")
    if population == "head_complete":
        if "head_complete" not in row:
            issues.append("missing_head_complete")
        elif type(row["head_complete"]) is not bool:
            issues.append("invalid_boolean_head_complete")
        elif not row["head_complete"]:
            issues.append("head_not_complete")
    n = row.get("common_eligible_episodes")
    if type(n) is not int or n < 0:
        issues.append("missing_or_invalid_common_episode_count")
    elif n == 0:
        issues.append("no_common_eligible_episodes")
    fail = row.get("task_failures")
    if type(fail) is not int or fail < 0:
        issues.append("missing_or_invalid_task_failure_count")
    elif type(n) is int and n >= 0 and fail > n:
        issues.append("task_failures_exceed_eligible_episodes")
    if _finite(row.get("failure_rate")) and type(n) is int and n > 0 and type(fail) is int:
        if not math.isclose(float(row["failure_rate"]), fail / n, rel_tol=1e-10, abs_tol=1e-12):
            issues.append("failure_rate_disagrees_with_verified_run_counts")
    family = row.get("common_endpoint_family")
    if type(family) is not str or not family:
        issues.append("missing_or_invalid_common_endpoint_family")
    cap = row.get("declared_execution_cap")
    if type(cap) is not int or cap < 1:
        issues.append("missing_or_invalid_declared_execution_cap")
    issue = _number_issue(row, endpoint)
    if issue:
        issues.append(issue)
    if endpoint == "distinct_failing_input_ids" and type(row.get(endpoint)) is int and type(fail) is int:
        if row[endpoint] > fail:
            issues.append("distinct_failing_inputs_exceed_task_failures")
    if endpoint in TIME_ENDPOINTS:
        if type(row.get("invocation_timing_complete")) is not bool:
            issues.append("missing_or_invalid_invocation_timing_complete")
        elif row["invocation_timing_complete"] is not True:
            issues.append("incomplete_invocation_timing")
        if endpoint == "execution_seconds" and "execution_timing_complete" in row and row["execution_timing_complete"] is not True:
            issues.append("incomplete_execution_timing")
        if "hardware_identity_complete" in row and row["hardware_identity_complete"] is not True:
            issues.append("hardware_identity_missing_for_some_invocations")
        if "hardware_compatible_within_run" in row and row["hardware_compatible_within_run"] is not True:
            issues.append("hardware_not_verified_compatible_within_run")
        hardware = row.get("hardware_ids")
        if (type(hardware) not in (list, tuple) or len(hardware) != 1
                or type(hardware[0]) is not str or not hardware[0]):
            issues.append("requires_one_recorded_hardware_identity")
    return sorted(set(issues))


def _stratum(row, endpoint):
    return (row["common_endpoint_family"], row["declared_execution_cap"],
            row["hardware_ids"][0] if endpoint in TIME_ENDPOINTS else None)


def _select(rows, endpoint, population, options):
    """Never select an arbitrary subset to manufacture a ten-run cohort."""
    excluded = []
    selected = []
    duplicates = sorted(rep for rep, count in Counter(r["tester_rep"] for r in rows).items() if count > 1)
    if duplicates:
        return [], [{"tester_rep": rep, "reasons": ["duplicate_tester_repetition"]} for rep in duplicates], ["duplicate_tester_repetition"], None
    for row in sorted(rows, key=lambda r: r["tester_rep"]):
        issues = _row_issues(row, endpoint, population)
        if issues:
            excluded.append({"tester_rep": row["tester_rep"], "reasons": issues})
        else:
            selected.append(row)
    strata = {_stratum(r, endpoint) for r in selected}
    group_issues = []
    if len(strata) > 1:
        group_issues.append("mixed_endpoint_family_cap_or_timing_hardware_within_framework")
        return [], excluded, group_issues, None
    key = next(iter(strata)) if strata else None
    n = len(selected)
    required = 10 if options["require_ten_for_final"] else options["minimum_valid_runs"]
    if n < required:
        group_issues.append("fewer_than_" + str(required) + "_eligible_distinct_tester_runs")
    if options["require_ten_for_final"] and n == 10 and {r["tester_rep"] for r in selected} != set(range(1, 11)):
        group_issues.append("ten_run_registry_not_complete")
    if not rows:
        group_issues.append("no_metric_rows")
    return selected, excluded, group_issues, key


def _family(population, condition, endpoint, stratum, suffix="all_eligible_framework_pairs"):
    common, cap, hardware = stratum
    return f"{population}/{condition}/{endpoint}/{common}/cap_{cap}/hardware_{hardware or 'not_a_timing_comparison'}/{suffix}"


def _group_rows(metrics):
    groups = defaultdict(list)
    for row in metrics:
        if type(row) is not dict:
            raise StatisticsError("Each metric row must be an object")
        if row.get("framework") not in FRAMEWORKS:
            raise StatisticsError("Unknown framework identity: " + str(row.get("framework")))
        if type(row.get("condition")) is not str or not row["condition"]:
            raise StatisticsError("Missing condition identity")
        if type(row.get("tester_rep")) is not int or not 1 <= row["tester_rep"] <= 10:
            raise StatisticsError("Tester repetition must be an integer in the frozen 1..10 registry")
        groups[(row["framework"], row["condition"])].append(row)
    conditions = list(CONDITIONS) + sorted({r["condition"] for r in metrics} - set(CONDITIONS))
    return groups, conditions


def _analyze(metrics, options, population):
    grouped, conditions = _group_rows(metrics)
    result = {name: [] for name in ("aggregates", "pairwise", "omnibus", "efficiency", "correlations", "gaps")}
    comparisons = defaultdict(dict)
    for condition in conditions:
        for endpoint in options["endpoints"]:
            for framework in FRAMEWORKS:
                rows = grouped.get((framework, condition), [])
                selected, excluded, issues, stratum = _select(rows, endpoint, population, options)
                if not _planned(framework, condition):
                    issues = sorted(set(issues + ["outside_planned_framework_condition_registry"]))
                    selected = []
                    stratum = None
                eligible = not issues and bool(selected)
                family, cap, hardware = stratum if stratum is not None else (None, None, None)
                seed = _seed(options["bootstrap_seed"], population, condition, framework, endpoint)
                estimate = bootstrap_mean([r[endpoint] for r in selected], seed=seed,
                    samples=options["bootstrap_resamples"], alpha=options["alpha"])
                observed_reps = sorted({r["tester_rep"] for r in rows})
                selected_reps = [r["tester_rep"] for r in selected]
                exclusion_counts = dict(sorted(Counter(reason for r in excluded for reason in r["reasons"]).items()))
                reasons = sorted(set(issues + list(exclusion_counts)))
                status = "computed" if eligible else "descriptive_only" if selected else "unavailable"
                row = {"framework": framework, "condition": condition, "endpoint": endpoint,
                    "population": population, "status": status, **estimate,
                    "n_observed_rows": len(rows), "n_distinct_observed_repetitions": len(observed_reps),
                    "tester_repetitions": selected_reps, "missing_tester_repetitions": sorted(set(range(1, 11)) - set(observed_reps)),
                    "excluded_repetitions": excluded, "reason_counts": exclusion_counts,
                    "reasons": reasons, "inferential_eligible": eligible,
                    "expected_repetitions": 10, "required_runs": 10 if options["require_ten_for_final"] else options["minimum_valid_runs"],
                    "endpoint_family": family, "declared_execution_cap": cap, "hardware_identity": hardware,
                    "comparison_unit": RUN_SCOPE, "pairing": "unpaired_no_pairing_from_repetition_numbers",
                    "scope": "primary endpoint complete; validation/head completion is retained separately" if population == "primary_endpoint_complete" else "sensitivity restricted to saved head_complete=True"}
                result["aggregates"].append(row)
                result["gaps"].append({k: row[k] for k in (
                    "framework", "condition", "endpoint", "population", "status", "n",
                    "n_observed_rows", "inferential_eligible", "expected_repetitions", "required_runs",
                    "tester_repetitions", "missing_tester_repetitions", "excluded_repetitions",
                    "reasons", "reason_counts", "endpoint_family", "declared_execution_cap", "hardware_identity")})
                if eligible:
                    comparisons[(condition, endpoint, stratum)][framework] = [float(r[endpoint]) for r in selected]
    for (condition, endpoint, stratum), groups in sorted(comparisons.items(), key=lambda item: str(item[0])):
        common, cap, hardware = stratum
        family = _family(population, condition, endpoint, stratum)
        pair_rows = []
        for framework_a, framework_b in combinations([f for f in FRAMEWORKS if f in groups], 2):
            a, b = groups[framework_a], groups[framework_b]
            test = stats.mannwhitneyu(a, b, alternative="two-sided", method="auto", use_continuity=True)
            p = float(test.pvalue)
            if not _finite(p):
                raise StatisticsError("Mann-Whitney returned nonfinite p-value for eligible samples")
            pair_rows.append({"population": population, "family": family, "multiplicity_family": family,
                "condition": condition, "endpoint": endpoint, "endpoint_family": common,
                "declared_execution_cap": cap, "hardware_identity": hardware,
                "framework_a": framework_a, "framework_b": framework_b, "n_a": len(a), "n_b": len(b),
                "test": "Mann-Whitney U", "alternative": "two-sided", "method_requested": "auto",
                "U": float(test.statistic), "p_raw": p, "cliffs_delta_a_minus_b": cliffs_delta(a, b),
                "effect_direction": "positive means larger numerical values for framework_a; not an automatic superiority claim",
                "comparison_unit": RUN_SCOPE, "paired": False, "omnibus_screening_applied": False,
                "status": "computed"})
        for row, adjusted in zip(pair_rows, holm_adjust([r["p_raw"] for r in pair_rows])):
            row.update(p_holm=adjusted, alpha=options["alpha"], reject_holm=adjusted <= options["alpha"],
                       reject_0_05=adjusted <= 0.05, family_size=len(pair_rows))
        result["pairwise"].extend(pair_rows)
        omnibus = {"population": population, "family": family, "condition": condition,
            "endpoint": endpoint, "endpoint_family": common, "declared_execution_cap": cap,
            "hardware_identity": hardware, "test": "Kruskal-Wallis", "framework_count": len(groups),
            "frameworks": [f for f in FRAMEWORKS if f in groups], "N": sum(map(len, groups.values())),
            "H": None, "df": len(groups) - 1 if len(groups) >= 3 else None,
            "p_raw": None, "p_holm": None, "reject_holm": None, "alpha": options["alpha"],
            "comparison_unit": RUN_SCOPE, "paired": False}
        if len(groups) >= 3 and len({value for sample in groups.values() for value in sample}) < 2:
            omnibus.update(status="unavailable", reason="all eligible observations are identical; Kruskal-Wallis tie correction is undefined")
        elif len(groups) >= 3:
            try:
                test = stats.kruskal(*groups.values(), nan_policy="raise")
                if not _finite(test.statistic) or not _finite(test.pvalue):
                    omnibus.update(status="unavailable", reason="Kruskal-Wallis returned a nonfinite statistic or p-value")
                else:
                    omnibus.update(H=float(test.statistic), p_raw=float(test.pvalue), status="computed", reason=None)
            except ValueError as exc:
                omnibus.update(status="unavailable", reason=str(exc))
        else:
            omnibus.update(status="unavailable", reason="fewer than three compatible eligible frameworks")
        result["omnibus"].append(omnibus)
    # Explicit omnibus gaps prevent an empty test table from implying success.
    existing = {(r["condition"], r["endpoint"]) for r in result["omnibus"]}
    for condition in conditions:
        for endpoint in options["endpoints"]:
            if (condition, endpoint) not in existing:
                result["omnibus"].append({"population": population, "condition": condition,
                    "endpoint": endpoint, "test": "Kruskal-Wallis", "framework_count": 0,
                    "status": "unavailable", "H": None, "p_raw": None, "p_holm": None,
                    "reject_holm": None, "reason": "no compatible framework group satisfies required repetitions"})
    omnibus_valid = [r for r in result["omnibus"] if _finite(r.get("p_raw"))]
    omnibus_family = population + "/all_eligible_Kruskal_Wallis_strata"
    for row, adjusted in zip(omnibus_valid, holm_adjust([r["p_raw"] for r in omnibus_valid])):
        row.update(p_holm=adjusted, reject_holm=adjusted <= options["alpha"],
                   multiplicity_family=omnibus_family, family_size=len(omnibus_valid))
    result["efficiency"], result["correlations"] = _efficiency(grouped, conditions, options, population)
    return result


def _efficiency(grouped, conditions, options, population):
    efficiency, correlations = [], []
    for condition in conditions:
        for framework in FRAMEWORKS:
            rows = grouped.get((framework, condition), [])
            selected, excluded, issues, stratum = _select(rows, "invocation_wall_seconds", population, options)
            if not _planned(framework, condition):
                issues = sorted(set(issues + ["outside_planned_framework_condition_registry"]))
                selected = []
            # Efficiency requires observed positive invocation time and valid
            # yield/FR/distinct-input values in the same selected tester runs.
            for row in selected:
                reasons = []
                if row["invocation_wall_seconds"] <= 0:
                    reasons.append("nonpositive_invocation_wall_seconds")
                for name in ("task_failures", "failure_rate", "distinct_failing_input_ids"):
                    reason = _number_issue(row, name)
                    if reason:
                        reasons.append(reason)
                if type(row.get("distinct_failing_input_ids")) is int and row["distinct_failing_input_ids"] > row["task_failures"]:
                    reasons.append("distinct_failing_inputs_exceed_task_failures")
                if reasons:
                    issues.extend(reasons)
            base = {"framework": framework, "condition": condition, "population": population,
                    "n": len(selected), "expected_repetitions": 10,
                    "status": "unavailable" if issues or not selected else "computed",
                    "reasons": sorted(set(issues + [reason for e in excluded for reason in e["reasons"]])),
                    "excluded_repetitions": excluded, "comparison_unit": RUN_SCOPE,
                    "time_scope": "tester invocation including child work; do not add overlapping child timers or shared training/preparation costs",
                    "mean_failure_rate": None, "mean_invocation_seconds": None,
                    "total_invocation_seconds": None, "total_task_failures": None,
                    "task_failures_per_hour": None, "distinct_failing_inputs_per_run_hour": None,
                    "seconds_per_task_failure": None, "on_efficiency_frontier": None}
            if base["status"] != "computed":
                efficiency.append(base)
                continue
            family, cap, hardware = stratum
            wall = sum(float(r["invocation_wall_seconds"]) for r in selected)
            failures = sum(r["task_failures"] for r in selected)
            unique_sum = sum(r["distinct_failing_input_ids"] for r in selected)
            base.update(hardware_identity=hardware, endpoint_family=family, declared_execution_cap=cap,
                mean_failure_rate=float(np.mean([r["failure_rate"] for r in selected])),
                mean_invocation_seconds=wall / len(selected), total_invocation_seconds=wall,
                total_task_failures=failures, task_failures_per_hour=3600.0 * failures / wall,
                distinct_failing_inputs_per_run_hour=3600.0 * unique_sum / wall,
                seconds_per_task_failure=wall / failures if failures else None,
                zero_failure_yield=failures == 0,
                distinct_input_scope="sum of within-run distinct failing-input counts; not cross-run or root-fault deduplication")
            efficiency.append(base)
            times = [float(r["invocation_wall_seconds"]) for r in selected]
            yields = [r["task_failures"] for r in selected]
            variable = len(set(times)) > 1 and len(set(yields)) > 1
            test = stats.spearmanr(times, yields) if variable else None
            correlations.append({"framework": framework, "condition": condition, "population": population,
                "hardware_identity": hardware, "endpoint_family": family, "declared_execution_cap": cap,
                "n": len(selected), "test": "Spearman run-level time/yield association",
                "rho": float(test.statistic) if test is not None else None,
                "p_raw": float(test.pvalue) if test is not None else None,
                "p_holm": None, "reject_holm": None, "alpha": options["alpha"],
                "status": "computed" if test is not None else "unavailable",
                "reason": None if test is not None else "constant time or task-failure yield; correlation undefined",
                "p_value_method": "SciPy Spearman asymptotic approximation; small-sample p-values are exploratory",
                "scope": "conditional within-framework association; not causal, not independent adaptive episodes"})
    complete = [r for r in efficiency if r["status"] == "computed"]
    for row in complete:
        peers = [r for r in complete if all(r.get(k) == row.get(k) for k in (
            "condition", "hardware_identity", "endpoint_family", "declared_execution_cap"))]
        row["compatible_framework_count"] = len(peers)
        row["on_efficiency_frontier"] = not any(
            r["mean_failure_rate"] >= row["mean_failure_rate"]
            and r["mean_invocation_seconds"] <= row["mean_invocation_seconds"]
            and (r["mean_failure_rate"] > row["mean_failure_rate"]
                 or r["mean_invocation_seconds"] < row["mean_invocation_seconds"])
            for r in peers) if len(peers) >= 2 else None
        row["frontier_reason"] = None if len(peers) >= 2 else "fewer than two compatible frameworks"
        row["frontier_scope"] = "descriptive Pareto frontier of run means, not a statistical superiority claim"
    valid = [r for r in correlations if _finite(r["p_raw"])]
    family = population + "/all_eligible_framework_condition_time_yield_correlations"
    for row, adjusted in zip(valid, holm_adjust([r["p_raw"] for r in valid])):
        row.update(p_holm=adjusted, reject_holm=adjusted <= options["alpha"],
                   multiplicity_family=family, family_size=len(valid))
    return efficiency, correlations


def analyze_metrics(metrics, settings=None):
    """Return report-ready tables and explicit eligibility for all 18 methods.

    Required metric identity: framework, condition, tester_rep (1..10).
    Endpoint gating uses complete (primary), comparable_run, common episode/
    failure counts, one common endpoint family/cap, and endpoint-specific
    finite values. Timing additionally needs invocation_timing_complete and
    exactly one hardware ID throughout each framework cohort.

    Returned tables: aggregates, pairwise, omnibus, efficiency, correlations,
    gaps. Every framework/condition/endpoint slot has an aggregate and gap row,
    including unavailable and out-of-registry slots. Optional
    head_complete_sensitivity contains the same six tables under the stricter
    saved-head-completion criterion. Neither table bundle changes the input.
    """
    options = _settings(settings)
    metrics = list(metrics)
    result = _analyze(metrics, options, "primary_endpoint_complete")
    result["metadata"] = {
        "version": VERSION, "settings": options, "numpy_version": np.__version__,
        "scipy_version": scipy.__version__, "inferential_unit": RUN_SCOPE,
        "paired": False, "required_final_repetitions": 10,
        "analysis_mode": "ten_distinct_complete_compatible_runs" if options["require_ten_for_final"] else "exploratory_reduced_run_requirement",
        "bootstrap": "two-sided percentile bootstrap of tester-run means; SD uses ddof=1; no CI for n<2",
        "pairwise_multiplicity": "Holm over all eligible framework pairs within condition/endpoint/common-family/cap/hardware/population",
        "omnibus_multiplicity": "additional Holm over all computed Kruskal-Wallis strata within each population",
        "no_omnibus_screening": True,
        "correlation_multiplicity": "Holm over all eligible framework-condition time/yield associations within population",
        "unsupported": ["paired cross-framework tests from matching repetition indices", "episode-level pseudo-replication",
                        "training-population generalization", "cross-task Friedman/Nemenyi without compatible task blocks"],
    }
    if options["include_head_complete_sensitivity"]:
        result["head_complete_sensitivity"] = _analyze(metrics, options, "head_complete")
    else:
        result["head_complete_sensitivity"] = None
    return result

