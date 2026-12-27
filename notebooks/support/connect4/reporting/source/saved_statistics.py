"""Pure, versioned statistics for already verified Connect Four saved observations.

No filesystem, network, policy, training, or original experiment-code imports.
The caller owns input-byte verification. This module preserves the recorded
independent-testers design and replaces the original STARLA run cohort in full.
It does not certify independence, exchangeability, native fidelity, or raw traces.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import itertools
import json
import math

import numpy as np
import scipy
from scipy import stats


SCHEMA = "connect4_corrected_saved_statistics_v1"
FRAMEWORKS = ("CureFuzz", "GMBT", "Indago", "MDPFuzz", "QD-Testing", "STARLA")
CONDITIONS = ("clean", "sham", "dynamics_action_shift", "reward_sign", "backup_player_sign")
ENDPOINTS = ("distinct_failing_cases", "failure_rate", "wall_seconds")
REPETITIONS = tuple(range(1, 11))
MASTER_SEED = 20261110
BOOTSTRAP_RESAMPLES = 10000
ALPHA = 0.05
ORIGINAL = "original_selected_export_non_STARLA"
CORRECTED = "STARLA_selector_v2"
RECORDED_STATISTICS = {
    "expected_tester_repetitions": 10,
    "alpha": ALPHA,
    "primary_endpoint": ENDPOINTS[0],
    "secondary_endpoints": list(ENDPOINTS[1:]),
    "design": "independent_testers",
    "common_frameworks": list(FRAMEWORKS),
    "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
    "family": "all eligible planned pairs per condition and endpoint",
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _missing(value):
    return value is None or value == ""


def _number(value, label, *, optional=False):
    if _missing(value):
        _require(optional, "Missing " + label)
        return None
    _require(not isinstance(value, bool), "Boolean used as numeric " + label)
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError("Invalid numeric " + label) from None
    _require(math.isfinite(result), "Nonfinite " + label)
    return result


def _integer(value, label, minimum=0):
    result = _number(value, label)
    _require(result >= minimum and result.is_integer(), "Invalid integer " + label)
    return int(result)


def _boolean(value, label):
    if type(value) is bool:
        return value
    if value == "True" or value == "true":
        return True
    if value == "False" or value == "false":
        return False
    raise ValueError("Invalid Boolean " + label)


def _hardware(value):
    if _missing(value):
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            raise ValueError("Invalid hardware identity list") from None
    _require(isinstance(value, (list, tuple)) and all(isinstance(v, str) and v for v in value),
             "Invalid hardware identity list")
    _require(len(set(value)) == len(value), "Duplicate hardware identity")
    return sorted(value)


def _validate_context(context):
    if context is None:
        return []
    _require(isinstance(context, dict), "Protocol context must be a dict")
    supplied = context.get("statistics", context)
    _require(isinstance(supplied, dict), "Statistics context must be a dict")
    for key, expected in RECORDED_STATISTICS.items():
        _require(key in supplied and supplied[key] == expected,
                 "Changed/missing recorded statistics setting: " + key)
    if "master_seed" in context:
        _require(context["master_seed"] == MASTER_SEED, "Changed recorded master seed")
    return _hardware(context.get("starla_hardware_ids"))


def _seed_for(master, *parts):
    raw = json.dumps([int(master), *parts], sort_keys=True, ensure_ascii=False,
                     separators=(",", ":"), allow_nan=False).encode()
    return int(hashlib.sha256(raw).hexdigest()[:16], 16) % (2**32 - 1)


def _family(condition, endpoint):
    return condition + "/" + endpoint + "/all_planned_pairs"


def _validate_planned_pairs(rows):
    _require(isinstance(rows, list) and len(rows) == 225, "Expected exactly 225 recorded planned contrasts")
    expected = {(c, e, left, right, _family(c, e))
                for c in CONDITIONS for e in ENDPOINTS
                for left, right in itertools.combinations(FRAMEWORKS, 2)}
    found = set()
    for row in rows:
        _require(isinstance(row, dict), "Invalid planned contrast row")
        key = tuple(row.get(k) for k in ("condition", "endpoint", "left", "right", "family"))
        _require(key in expected, "Unexpected/changed planned contrast key: " + str(key))
        _require(key not in found, "Duplicate planned contrast key: " + str(key))
        _require(_integer(row.get("planned_family_size"), "planned family size", 1) == 15,
                 "Changed planned correction-family size")
        found.add(key)
    _require(found == expected, "Incomplete recorded planned contrast set")


def _assemble_runs(old_rows, starla_rows, starla_hardware):
    _require(isinstance(old_rows, list) and isinstance(starla_rows, list), "Run inputs must be lists")
    selected = []
    old_starla_excluded = 0
    for row in old_rows:
        fw = row.get("framework")
        if fw == "STARLA":
            old_starla_excluded += 1
            continue
        if fw not in FRAMEWORKS:
            continue
        _require(row.get("condition") in CONDITIONS, "Unknown condition in common run input")
        _require(row.get("unit") == "tester_run", "Incompatible original run unit")
        _require(row.get("status") == "complete" and _boolean(row.get("complete"), "complete"),
                 "Incomplete original non-STARLA common run")
        _require(_boolean(row.get("valid_allocated_cap_completion"), "allocated-cap completion"),
                 "Original run did not complete the allocated-cap procedure")
        rep = _integer(row.get("tester_rep"), "tester repetition", 1)
        physical = _integer(row.get("physical_evaluations"), "physical executions", 1)
        eligible = _integer(row.get("common_eligible_executions"), "common eligible executions", 1)
        _require(physical == eligible == (499 if fw == "MDPFuzz" else 500),
                 "Original common denominator/endpoint mismatch: " + fw)
        failure_count = _integer(row.get("verified_failures"), "verified failures")
        rate = _number(row.get("failure_rate"), "failure rate")
        unique = _integer(row.get("distinct_tested_cases"), "distinct tested cases")
        unique_fail = _integer(row.get("distinct_failing_cases"), "distinct failing cases")
        timing_complete = _boolean(row.get("timing_complete"), "timing complete")
        wall = _number(row.get("wall_seconds"), "wall seconds", optional=True)
        _require((wall is None or wall >= 0) and (timing_complete or wall is None),
                 "Uncertified original timing was supplied as a complete timer")
        selected.append({"job_id": row.get("job_id"), "framework": fw,
            "condition": row["condition"], "tester_rep": rep, "source_cohort": ORIGINAL,
            "source_record": "audit/audit_run_metrics.csv", "physical_evaluations": physical,
            "common_eligible_executions": eligible, "verified_failures": failure_count,
            "failure_rate": rate, "distinct_failing_cases": unique_fail,
            "distinct_tested_cases": unique, "wall_seconds": wall,
            "wall_seconds_reason": None if wall is not None else "original_complete_elapsed_measurement_unavailable",
            "timing_complete": timing_complete, "hardware_ids": _hardware(row.get("hardware_ids")),
            "complete": True, "valid_allocated_cap_completion": True})
    _require(len(starla_rows) == 50, "Expected exactly 50 corrected STARLA runs")
    for row in starla_rows:
        _require(row.get("condition") in CONDITIONS, "Unknown corrected STARLA condition")
        _require(row.get("cohort", CORRECTED) == CORRECTED, "Wrong STARLA cohort")
        if "selector_version" in row:
            _require(row["selector_version"] == "STARLA_MOSA_selector_v2", "Wrong STARLA selector version")
        if "status" in row:
            _require(row["status"] == "complete", "Incomplete corrected STARLA run")
        for key in ("complete_execution_receipt", "complete_cap_primary_comparison_eligible"):
            if key in row:
                _require(_boolean(row[key], key), "Incomplete corrected STARLA receipt")
        if "invalid_traces" in row:
            _require(_integer(row["invalid_traces"], "invalid STARLA traces") == 0,
                     "Invalid corrected STARLA traces")
        rep = _integer(row.get("tester_rep"), "STARLA repetition", 1)
        eligible = _integer(row.get("common_fr_eligible_games"), "STARLA eligible games", 1)
        _require(eligible == 500, "STARLA primary denominator differs from 500")
        failure_count = _integer(row.get("task_failures"), "STARLA task failures")
        rate = _number(row.get("descriptive_task_fr"), "STARLA FR")
        unique = _integer(row.get("unique_start_cases"), "STARLA distinct start cases")
        unique_fail = _integer(row.get("unique_failing_start_cases"), "STARLA distinct failing start cases")
        for key in ("elapsed_TTF_seconds", "wall_seconds"):
            _require(_missing(row.get(key)), "Corrected STARLA elapsed time must not be inferred from this handoff")
        selected.append({"job_id": row.get("job_id"), "framework": "STARLA",
            "condition": row["condition"], "tester_rep": rep, "source_cohort": CORRECTED,
            "source_record": row.get("source_member", "starla_cohort_summary.json/jobs"),
            "physical_evaluations": eligible, "common_eligible_executions": eligible,
            "verified_failures": failure_count, "failure_rate": rate,
            "distinct_failing_cases": unique_fail, "distinct_tested_cases": unique,
            "wall_seconds": None, "wall_seconds_reason": "complete_comparable_elapsed_timer_absent_from_STARLA_v2_handoff",
            "timing_complete": False, "hardware_ids": list(starla_hardware),
            "hardware_scope": "caller_supplied_verified_cohort_identity" if starla_hardware else "not_present_in_per_run_summary",
            "complete": True, "valid_allocated_cap_completion": True})
    _require(len(selected) == 300, "Expected exactly 300 current common-cohort runs")
    ids, keys = set(), set()
    for row in selected:
        job = row["job_id"]
        _require(isinstance(job, str) and bool(job), "Missing run identity")
        _require(job not in ids, "Duplicate current run job identity")
        ids.add(job)
        key = (row["framework"], row["condition"], row["tester_rep"])
        _require(key not in keys, "Duplicate current framework/condition/repetition")
        keys.add(key)
        n, failures = row["common_eligible_executions"], row["verified_failures"]
        _require(0 <= failures <= n and math.isclose(row["failure_rate"], failures / n, rel_tol=1e-12, abs_tol=1e-12),
                 "Recorded FR does not reconcile with failure count/eligible games")
        _require(0 <= row["distinct_failing_cases"] <= min(failures, row["distinct_tested_cases"])
                 and 1 <= row["distinct_tested_cases"] <= n,
                 "Distinct-case counts violate observed-case bounds")
    expected = {(fw, c, rep) for fw in FRAMEWORKS for c in CONDITIONS for rep in REPETITIONS}
    _require(keys == expected, "Current run set lacks exact repetitions 1 through 10")
    selected.sort(key=lambda r: (CONDITIONS.index(r["condition"]), FRAMEWORKS.index(r["framework"]), r["tester_rep"]))
    return selected, old_starla_excluded


@lru_cache(maxsize=4)
def _allocations(n, m):
    count = math.comb(n + m, n)
    _require(count <= 1000000, "Exact label permutation exceeds recorded bounded design")
    return np.fromiter((i for combination in itertools.combinations(range(n + m), n) for i in combination),
                       dtype=np.int16, count=count * n).reshape(count, n)


def _independent_exact(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    _require(len(x) > 0 and len(y) > 0 and np.isfinite(np.r_[x, y]).all(), "Finite nonempty run vectors required")
    pooled = np.r_[x, y]
    left_sums = pooled[_allocations(len(x), len(y))].sum(axis=1)
    differences = left_sums / len(x) - (pooled.sum() - left_sums) / len(y)
    observed = float(x.mean() - y.mean())
    return {"test": "exact_independent_label_permutation", "pvalue": float(np.mean(np.abs(differences) >= abs(observed) - 1e-12)),
            "mean_difference": observed, "cliffs_delta": float(np.sign(x[:, None] - y).mean()),
            "allocations": len(differences)}


def _bootstrap_mean(values, seed):
    x = np.asarray(values, dtype=float)
    if len(x) < 2:
        return {"lower": None, "upper": None, "reason": "fewer_than_two_independent_units"}
    _require(np.isfinite(x).all(), "Nonfinite bootstrap input")
    if len(np.unique(x)) == 1:
        return {"lower": None, "upper": None, "reason": "degenerate_empirical_distribution_not_population_certainty"}
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(BOOTSTRAP_RESAMPLES, len(x)))].mean(axis=1)
    lo, hi = np.quantile(means, [.025, .975])
    return {"lower": float(lo), "upper": float(hi), "reason": None}


def _bootstrap_difference(x, y, seed):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    _require(len(x) >= 2 and len(y) >= 2 and np.isfinite(np.r_[x, y]).all(), "Finite independent bootstrap run vectors required")
    rng = np.random.default_rng(seed)
    differences = (x[rng.integers(0, len(x), (BOOTSTRAP_RESAMPLES, len(x)))].mean(axis=1)
                   - y[rng.integers(0, len(y), (BOOTSTRAP_RESAMPLES, len(y)))].mean(axis=1))
    lo, hi = np.quantile(differences, [.025, .975])
    if lo == hi:
        return {"lower": None, "upper": None, "reason": "degenerate_empirical_distribution"}
    return {"lower": float(lo), "upper": float(hi), "reason": None}


def _holm(values):
    adjusted = [None] * len(values)
    previous = 0.0
    for rank, (p, index) in enumerate(sorted((p, i) for i, p in enumerate(values) if p is not None)):
        _require(0 <= p <= 1, "Invalid raw p-value")
        previous = max(previous, min(1.0, (len(values) - rank) * p))
        adjusted[index] = previous
    return adjusted


def _historical_value(row, name):
    aliases = {"pvalue": ("audit_pvalue", "saved_pvalue", "pvalue"),
               "mean_difference": ("audit_mean_difference", "saved_mean_difference", "mean_difference"),
               "cliffs_delta": ("audit_cliffs_delta", "saved_cliffs_delta", "cliffs_delta")}
    for key in aliases[name]:
        if key in row:
            return _number(row[key], "historical " + name, optional=True)
    raise ValueError("Missing original arithmetic-check field: " + name)


def compute_statistics(audit_run_metrics, starla_per_run, planned_pairs, protocol_context=None):
    """Return JSON-serializable corrected-cohort descriptive/inferential records.

    Inputs are already hash-verified dictionaries (CSV strings are supported).
    `planned_pairs` must preserve the original 225 keys and family size 15.
    Optional context is either the exact original statistics dict or
    {statistics: ..., master_seed: 20261110, starla_hardware_ids: [...]}.
    No input dictionary is mutated; no original experiment code is imported.
    """
    starla_hardware = _validate_context(protocol_context)
    _validate_planned_pairs(planned_pairs)
    runs, excluded_old_starla = _assemble_runs(audit_run_metrics, starla_per_run, starla_hardware)
    groups = {(c, fw): [r for r in runs if r["condition"] == c and r["framework"] == fw]
              for c in CONDITIONS for fw in FRAMEWORKS}
    descriptive = []
    for condition in CONDITIONS:
        for endpoint in ENDPOINTS:
            for framework in FRAMEWORKS:
                group = groups[(condition, framework)]
                eligible = [r for r in group if r[endpoint] is not None]
                x = np.array([r[endpoint] for r in eligible], dtype=float)
                ids = [r["tester_rep"] for r in eligible]
                complete = ids == list(REPETITIONS)
                seed = _seed_for(MASTER_SEED, condition, framework, endpoint)
                ci = (_bootstrap_mean(x, seed) if complete else
                      {"lower": None, "upper": None, "reason": "ten_valid_units_required"})
                descriptive.append({"condition": condition, "framework": framework, "endpoint": endpoint,
                    "n": len(x), "expected_runs": 10, "contributing_repetitions": ids,
                    "job_ids": [r["job_id"] for r in eligible], "values": x.tolist(),
                    "source_cohort": group[0]["source_cohort"],
                    "mean": float(x.mean()) if len(x) else None,
                    "sd": float(x.std(ddof=1)) if len(x) > 1 else None,
                    "median": float(np.median(x)) if len(x) else None,
                    "minimum": float(x.min()) if len(x) else None,
                    "maximum": float(x.max()) if len(x) else None,
                    "q25": float(np.quantile(x, .25)) if len(x) else None,
                    "q75": float(np.quantile(x, .75)) if len(x) else None,
                    "ci": ci, "ci_lower": ci["lower"], "ci_upper": ci["upper"],
                    "ci_reason": ci["reason"], "ci_seed": seed,
                    "ci_resamples": BOOTSTRAP_RESAMPLES, "ci_coverage": "pointwise_not_simultaneous",
                    "status": "complete_conditional_descriptive" if complete else "partial_descriptive" if len(x) else "unavailable",
                    "interpretation": ("Observed run times only; mixed hardware/load prevents speed inference."
                                       if endpoint == "wall_seconds" else "Tester repetitions conditional on fixed subject and shared assets; not independent trained agents.")})
    pairwise = []
    unchanged_checks = []
    for old in planned_pairs:
        condition, endpoint, left, right = (old[k] for k in ("condition", "endpoint", "left", "right"))
        a, b = groups[(condition, left)], groups[(condition, right)]
        ar = [r for r in a if r[endpoint] is not None]
        br = [r for r in b if r[endpoint] is not None]
        x, y = [r[endpoint] for r in ar], [r[endpoint] for r in br]
        hardware = sorted({tuple(r["hardware_ids"]) for r in a + b})
        ci_seed = _seed_for(MASTER_SEED, left, right, endpoint)
        result = {"test": "exact_independent_label_permutation", "pvalue": None,
                  "mean_difference": None, "cliffs_delta": None, "allocations": None}
        ci = {"lower": None, "upper": None, "reason": None}
        reason = None
        if endpoint == "wall_seconds":
            reason = ("complete_comparable_elapsed_timer_absent_from_STARLA_v2_handoff" if "STARLA" in (left, right)
                      else "ten_complete_compatible_runs_per_framework_required" if min(len(ar), len(br)) < 10
                      else "incompatible_or_unknown_hardware_for_efficiency_inference" if len(hardware) != 1 or not hardware[0]
                      else "comparable_load_and_concurrency_not_established_in_saved_data_closure")
            ci["reason"] = reason
        else:
            _require(len(ar) == len(br) == 10, "Missing non-time comparison support")
            result = _independent_exact(x, y)
            ci = _bootstrap_difference(x, y, ci_seed)
        historical = {name: _historical_value(old, name) for name in ("pvalue", "mean_difference", "cliffs_delta")}
        check = None
        if endpoint != "wall_seconds" and "STARLA" not in (left, right):
            check = {name: historical[name] is not None and math.isclose(result[name], historical[name], rel_tol=1e-10, abs_tol=1e-12)
                     for name in historical}
            _require(all(check.values()), "Unchanged original arithmetic differs: " + str((condition, endpoint, left, right, check)))
            unchanged_checks.append({"condition": condition, "endpoint": endpoint, "left": left, "right": right,
                                     "checks": check})
        pairwise.append({"condition": condition, "endpoint": endpoint, "left": left, "right": right,
            "family": old["family"], "planned_family_size": 15, "n_left": len(x), "n_right": len(y),
            "left_contributing_repetitions": [r["tester_rep"] for r in ar],
            "right_contributing_repetitions": [r["tester_rep"] for r in br],
            "left_job_ids": [r["job_id"] for r in ar], "right_job_ids": [r["job_id"] for r in br],
            "left_source_cohort": a[0]["source_cohort"], "right_source_cohort": b[0]["source_cohort"],
            **result, "direction": "left_minus_right", "uncertainty": ci,
            "pointwise_ci_lower": ci["lower"], "pointwise_ci_upper": ci["upper"], "ci_reason": ci["reason"],
            "ci_seed": ci_seed, "ci_resamples": BOOTSTRAP_RESAMPLES,
            "reason": reason, "status": "conditional_inference" if result["pvalue"] is not None else "unavailable",
            "hardware_sets": [list(v) for v in hardware],
            "pairing": "independent_not_paired; repetition labels are not common-random-number blocks",
            "assumption": "independent tester runs; exchangeable labels under equal run distributions; conditional on fixed subject/shared assets",
            "historical_raw_statistics": historical, "unchanged_original_arithmetic_check": check})
    families = []
    for family in dict.fromkeys(row["family"] for row in pairwise):
        members = [r for r in pairwise if r["family"] == family]
        _require(len(members) == 15, "Incorrect current correction-family size")
        adjusted = _holm([r["pvalue"] for r in members])
        for row, p in zip(members, adjusted):
            row["holm_pvalue"] = p
            row["reject"] = p <= ALPHA if p is not None else None
        available = sum(r["pvalue"] is not None for r in members)
        families.append({"family": family, "condition": members[0]["condition"], "endpoint": members[0]["endpoint"],
            "planned": 15, "calculated": available, "unavailable": 15 - available,
            "holm_reject": sum(r["reject"] is True for r in members) if available else None, "alpha": ALPHA,
            "status": "conditional_inference" if available == 15 else "unavailable",
            "multiplicity_scope": "within this condition/endpoint only; not across all conditions or endpoints"})
    omnibus = []
    for condition in CONDITIONS:
        for endpoint in ENDPOINTS:
            arrays = [[r[endpoint] for r in groups[(condition, fw)] if r[endpoint] is not None] for fw in FRAMEWORKS]
            value = p = None
            reason = "mixed_hardware_and_missing_corrected_STARLA_elapsed_timers" if endpoint == "wall_seconds" else None
            if endpoint != "wall_seconds":
                if len(np.unique(np.concatenate(arrays))) == 1:
                    value, p, reason = 0.0, 1.0, "uninformative_identical_values"
                else:
                    result = stats.kruskal(*arrays)
                    value, p = float(result.statistic), float(result.pvalue)
            omnibus.append({"condition": condition, "endpoint": endpoint, "frameworks": list(FRAMEWORKS),
                "n_per_framework": {fw: len(x) for fw, x in zip(FRAMEWORKS, arrays)},
                "test": "kruskal_wallis_independent_groups", "statistic": value, "pvalue": p,
                "status": "exploratory_conditional_inference" if p is not None else "unavailable", "reason": reason,
                "multiplicity": "exploratory_unadjusted; not new confirmatory omnibus evidence",
                "assumption": "independent tester-run distributions; not paired blocks or a median-only test"})
    _require(len(unchanged_checks) == 100, "Expected 100 unchanged original non-time contrasts")
    closure = {"current_common_runs": len(runs), "original_STARLA_rows_excluded": excluded_old_starla,
        "corrected_STARLA_runs": 50, "non_STARLA_runs_preserved": 250,
        "descriptive_rows": len(descriptive), "planned_pairwise_rows": len(pairwise),
        "computed_non_time_contrasts": sum(r["pvalue"] is not None for r in pairwise),
        "unavailable_time_contrasts": sum(r["endpoint"] == "wall_seconds" and r["pvalue"] is None for r in pairwise),
        "planned_families": len(families), "valid_non_time_families": sum(f["calculated"] == 15 for f in families),
        "omnibus_non_time_panels": sum(r["pvalue"] is not None for r in omnibus),
        "unchanged_original_contrasts_checked": len(unchanged_checks),
        "unchanged_original_scalar_checks": 3 * len(unchanged_checks),
        "unchanged_original_arithmetic": "passed; raw p/mean difference/Cliff delta only; historical Holm values intentionally not reused",
        "unchanged_checks": unchanged_checks,
        "exact_allocations_10_vs_10": math.comb(20, 10),
        "minimum_10_vs_10_two_sided_exact_p": 2 / math.comb(20, 10),
        "input_identity_scope": "Caller verifies input hashes; this module checks schema, run identities, support, count arithmetic and frozen family keys.",
        "recomputation_scope": "Retrospective corrected-cohort statistical calculation; not preregistration or new experiments.",
        "no_new_experiments": True, "raw_trajectories_replayed": False,
        "protocol": dict(RECORDED_STATISTICS), "master_seed": MASTER_SEED,
        "software": {"numpy": np.__version__, "scipy": scipy.__version__},
        "limits": ["Fixed checkpoint and shared assets, not ten trained agents.",
                   "No old STARLA observations pooled with selector-v2.",
                   "Pointwise bootstrap intervals have small-sample limitations and are not simultaneous intervals.",
                   "Permutation exactness assumes independent exchangeable run labels under equal distributions; arithmetic does not certify this assumption.",
                   "Outcome comparisons concern the procedures as executed; mixed hardware and timing incompleteness prevent elapsed-efficiency claims.",
                   "Unique failing starts are not distinct underlying defects or mutation recall.",
                   "Native alarms, fault-exposure CIs and APFD are outside this module."]}
    _require((closure["computed_non_time_contrasts"], closure["unavailable_time_contrasts"], closure["valid_non_time_families"], closure["omnibus_non_time_panels"])
             == (150, 75, 10, 10), "Unexpected corrected statistical closure support")
    result = {"schema": SCHEMA, "runs": runs, "descriptives": descriptive, "pairwise": pairwise,
              "families": families, "omnibus": omnibus, "closure_summary": closure}
    json.dumps(result, allow_nan=False)
    return result
