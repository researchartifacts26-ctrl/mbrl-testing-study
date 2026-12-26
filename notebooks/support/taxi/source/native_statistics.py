"""Native endpoint extraction without mixing framework claims or sampling units.

Native p-values are never averaged. Population-level mutation inference stays
in mutation_taxi.finalize_learning_assays. This module compares ten matched
clean/fault blocks only within a framework and compatible native assay.
"""

from collections import Counter, defaultdict
import json

import numpy as np

from inferential_statistics import (COMPARABLE_FRAMEWORKS, _bootstrap, _finite, _seed,
                                    _true, exact_paired_permutation, holm_adjust,
                                    summarize_runs)
from study_io import digest


EXPERIMENT = ("dataset", "study_id", "task", "environment", "agent")
POPULATION_METHODS = {"RLMutation", "μPRL"}
SELECTORS = ("control", "target", "arm", "mr_id", "property_id", "oracle_variant",
             "attack", "parameters", "suite")
GROUP_FIELDS = (*EXPERIMENT, "study_fingerprint", "framework", "native_claim", "native_unit",
                "variant", "intervention_scope", "endpoint")

# Continuous outputs are retained in their actual native units. A source
# capability estimate does not acquire an invented binary failure threshold.
CONTINUOUS = {
    ("F-Oracle", "learning_program_conforms_to_reward_policy_trend_heuristics"):
        ("passing_fraction",),
    ("NR-RL", "return_change_under_declared_channel_perturbation"):
        ("mean_return_difference", "mean_task_failure_change"),
    ("AlphaTest", "plasticity_in_declared_environment_parameter_domain"):
        ("adaptation_volume_estimate", "anti_regression_volume_estimate"),
    ("SBF", "return_comparison_with_fuzz_trace"):
        ("policy_minus_reference_return",),
}


def _group(rows, fields):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row.get(field) for field in fields)].append(row)
    return result


def _match(source, runs):
    identity = source.get("identity", source)
    candidates = [row for row in runs if all(row.get(field) == identity.get(field)
                  for field in ("framework", "condition", "run")) and
                  all(row.get(field) == source[field] for field in EXPERIMENT if field in source)]
    if len(candidates) > 1:
        raise ValueError("Native records need task/agent/study identifiers to resolve their run")
    return candidates[0] if candidates else None


def _run_key(run):
    return tuple(run.get(field) for field in (*EXPERIMENT, "framework", "condition", "run"))


def _base(run, summary, config):
    protocol = {"method": config.get("methods", {}).get(run["framework"], {}),
                "saved_settings": summary.get("settings", {}),
                "budget": config.get("budget"), "training_episodes": config.get("training_episodes"),
                "training_epsilon_decay_episodes": config.get("training_epsilon_decay_episodes"),
                "planning_sweeps": config.get("planning_sweeps")}
    return {**{key: run[key] for key in EXPERIMENT if key in run},
            "framework": run["framework"], "condition": run["condition"], "run": int(run["run"]),
            "complete": _true(run.get("complete")),
            "study_fingerprint": summary.get("identity", {}).get("fingerprint", config.get("source_fingerprint")),
            "native_protocol_sha256": digest(protocol)}


def _native_identity(base, record, summary):
    selectors = {key: record[key] for key in SELECTORS if key in record}
    variant = record.get("variant", summary.get("variant", "documented_Taxi_adapter"))
    if selectors:
        variant += " | " + json.dumps(selectors, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {**base, "native_claim": record["claim"], "native_unit": record["unit"],
            "variant": variant, "variant_parameters": selectors,
            "intervention_scope": record.get("intervention_scope", summary.get("intervention_scope", "native_target"))}


def _testable_alarm(framework, claim, selectors):
    if framework == "F-Oracle":
        return claim == "learning_program_conforms_to_reward_policy_trend_heuristics"
    if framework == "DLBT":
        return claim == "conditional_safety_probabilities_differ"
    if framework in {"AlphaTest", "NR-RL", "STARLA", "SBF"}:
        return False  # Dedicated capability/archive endpoints below.
    return framework not in COMPARABLE_FRAMEWORKS and framework not in POPULATION_METHODS


def _endpoint(identity, name, value, status, testable, **details):
    if value is not None and not _finite(value):
        raise ValueError(f"Nonfinite native endpoint: {name}")
    return {**identity, "endpoint": name, "value": float(value) if value is not None else None,
            "endpoint_status": status, "inferential_eligible": bool(testable and status == "applicable"),
            "interpretation": "Within this native claim and assay only; not a universal failure-detection score",
            **details}


def _extract_group(identity, records):
    framework, claim = identity["framework"], identity["native_claim"]
    alarms = [row["native_alarm"] for row in records if type(row.get("native_alarm")) is bool
              and row.get("inference_eligible", True) is not False]
    counts = {"native_decisions": len(records), "conclusive_decisions": len(alarms),
              "native_alarms": sum(alarms), "native_inconclusive": len(records) - len(alarms)}
    status = "applicable" if len(alarms) == len(records) else (
        "partially_inconclusive_native_decisions" if alarms else "no_conclusive_native_decision")
    continuous_without_alarm = ((framework, claim) in CONTINUOUS and framework != "F-Oracle")
    if continuous_without_alarm:
        result = [_endpoint(identity, "native_alarm_fraction", None,
                            "binary_alarm_not_defined_for_continuous_capability", False, **counts)]
    else:
        result = [_endpoint(identity, "native_alarm_fraction", sum(alarms) / len(alarms) if alarms else None,
                            status, _testable_alarm(framework, claim, identity["variant_parameters"]), **counts),
                  _endpoint(identity, "native_conclusive_fraction", len(alarms) / len(records),
                            "applicable", False, **counts)]
    for field in CONTINUOUS.get((framework, claim), ()):
        values = [float(row[field]) for row in records if _finite(row.get(field))]
        status = "applicable" if len(values) == len(records) else (
            "partially_inconclusive_native_values" if values else "native_value_unavailable")
        if framework != "SBF" and len(records) != 1:
            raise ValueError(f"Duplicate {framework} scalar result for one native variant and run")
        result.append(_endpoint(identity, field, float(np.mean(values)) if values else None,
                                status, True, native_decisions=len(records),
                                observed_native_values=len(values),
                                aggregation="mean_of_actual_native_comparisons" if framework == "SBF" else "source_scalar"))
    return result


def _summary_endpoints(base, summary):
    framework = base["framework"]
    if framework == "STARLA":
        identity = _native_identity(base, {"claim": "valid_consistent_episode_exposes_functional_fault",
                                          "unit": "run_archive_summary"}, summary)
        value = summary.get("archive_faults")
        return [_endpoint(identity, "confirmed_archive_fault_count", value,
                          "applicable" if _finite(value) else "native_summary_unavailable", True,
                          archive_replayed=summary.get("archive_replayed"), archive_valid=summary.get("archive_valid"))]
    if framework == "SBF":
        identity = _native_identity(base, {"claim": "avoid_illegal_actions_after_boundary_setup",
                                          "unit": "run_boundary_safety_summary"}, summary)
        tested = summary.get("safety_tested", 0)
        inconclusive = summary.get("safety_inconclusive", 0)
        failures = summary.get("safety_violations", 0)
        status = "applicable" if tested and not inconclusive else (
            "partially_inconclusive_native_decisions" if tested else "no_policy_safety_case_executed")
        if not summary.get("reference_found", False):
            status = "native_reference_not_found"
        return [_endpoint(identity, "safety_violation_fraction", failures / tested if tested else None,
                          status, True, conclusive_decisions=tested, native_inconclusive=inconclusive,
                          reference_found=summary.get("reference_found", False)),
                _endpoint(identity, "reference_found", float(bool(summary.get("reference_found", False))),
                          "applicable", False)]
    return []


def _alarm_rates(identity, records):
    counts = Counter()
    for row in records:
        truth, alarm = row.get("truth"), row.get("native_alarm")
        if type(truth) is bool and type(alarm) is bool and row.get("inference_eligible", True) is not False:
            counts[("T" if truth == alarm else "F") + ("P" if alarm else "N")] += 1
    positives, negatives = counts["TP"] + counts["FN"], counts["FP"] + counts["TN"]
    alarms = counts["TP"] + counts["FP"]
    return {**identity, **{key: counts[key] for key in ("TP", "FP", "TN", "FN")},
            "negative_reference_cases": negatives, "positive_reference_cases": positives,
            "unvalidated_or_inconclusive": len(records) - sum(counts.values()),
            "false_positive_rate": counts["FP"] / negatives if negatives else None,
            "false_negative_rate": counts["FN"] / positives if positives else None,
            "precision": counts["TP"] / alarms if alarms else None,
            "recall": counts["TP"] / positives if positives else None,
            "scope": "This native claim, decision unit, variant and actual validated case set only"}


def _aggregate(rows, config, metrics):
    # summarize_runs already protects task/agent/claim/unit/scope. Prefilter
    # variants and endpoints as well: differing methods are never pooled.
    result = []
    extra_fields = ("study_fingerprint", "variant", "endpoint", "native_protocol_sha256")
    for key, group in _group(rows, extra_fields).items():
        summary = summarize_runs(group, n_resamples=config.get("statistics", {}).get("bootstrap_samples", 10000),
                                 seed=_seed(config.get("master_seed", 2026), "native_aggregate", list(key)),
                                 metrics=metrics)
        for row in summary:
            row.update(dict(zip(extra_fields, key)))
            matching = [source for source in group if all(source.get(field) == row.get(field)
                        for field in (*EXPERIMENT, "framework", "condition", "native_claim", "native_unit", "intervention_scope"))]
            statuses = Counter(source.get("endpoint_status", "target_specific_alarm_validation") for source in matching)
            row["endpoint_status_counts"] = dict(statuses)
            row["inferentially_eligible_runs"] = sum(source.get("inferential_eligible", False) and source["complete"]
                                                    for source in matching)
            row["aggregation_scope"] = "unweighted_run_means_within_one_native_claim_unit_and_variant"
            if any(source.get("endpoint_status", "applicable") != "applicable" for source in matching):
                row["ci_low"] = row["ci_high"] = None
                row["ci_status"] = "unavailable_inconclusive_or_inapplicable_native_endpoint"
        result.extend(summary)
    return result


def _paired_comparisons(endpoints, config):
    conditions = [condition for condition in config.get("conditions", [])
                  if condition not in {"published", "native_clean", "clean", "sham"}]
    if not conditions:
        return []
    required = set(range(1, 11))
    comparisons = []
    groups = _group(endpoints, GROUP_FIELDS)
    for key, rows in sorted(groups.items(), key=lambda item: repr(item[0])):
        # This flag marks a prespecified endpoint family, independently of
        # whether a particular run supplied a conclusive value.
        if not any(row.get("comparison_planned") for row in rows):
            continue
        identity = dict(zip(GROUP_FIELDS, key))
        clean = {row["run"]: row for row in rows if row["condition"] == "clean"}
        for condition in conditions:
            fault = {row["run"]: row for row in rows if row["condition"] == condition}
            status = None
            if set(clean) != required or set(fault) != required:
                status = "unavailable_missing_or_unplanned_blocks"
            combined = list(clean.values()) + list(fault.values())
            if status is None and not all(row["complete"] for row in combined):
                status = "unavailable_incomplete_runs"
            if status is None and len({row["native_protocol_sha256"] for row in combined}) != 1:
                status = "unavailable_mismatched_native_protocol"
            if status is None and not all(row["inferential_eligible"] and _finite(row["value"]) for row in combined):
                status = "unavailable_inconclusive_or_inapplicable_native_endpoint"
            left = [fault[run]["value"] for run in sorted(required) if run in fault and _finite(fault[run]["value"])]
            right = [clean[run]["value"] for run in sorted(required) if run in clean and _finite(clean[run]["value"])]
            row = {**identity, "condition": condition, "reference_condition": "clean",
                   "required_blocks": 10, "fault_blocks": sorted(fault), "clean_blocks": sorted(clean),
                   "fault_values": left, "clean_values": right, "test": "exact_paired_sign_swap",
                   "test_status": status or "tested", "mean_difference": None,
                   "matched_win_fraction": None, "paired_tie_fraction": None,
                   "p_value": None, "p_adjusted": None, "reject_holm": None,
                   "permutations": None, "null": None,
                   "direction": "fault_condition_minus_clean_condition",
                   "interpretation": "Change in this native endpoint under the matched intervention; not universal fault sensitivity",
                   "no_rejection_is_not_equivalence": True}
            if status is None:
                evidence = exact_paired_permutation(left, right)
                differences = np.asarray(left) - right
                row.update(mean_difference=evidence["statistic"], p_value=evidence["p_value"],
                           permutations=evidence["permutations"], null=evidence["null"],
                           matched_win_fraction=float(np.mean(differences > 0) + .5 * np.mean(differences == 0)),
                           paired_tie_fraction=float(np.mean(differences == 0)))
                if np.all(differences == 0):
                    row["test_status"] = "uninformative_zero_paired_differences"
            row.update(_bootstrap(left, right, paired=True,
                                  n_resamples=config.get("statistics", {}).get("bootstrap_samples", 10000),
                                  seed=_seed(config.get("master_seed", 2026), "native_comparison", identity, condition),
                                  unavailable=status))
            comparisons.append(row)
    # Match the main analysis's condition-specific families. Within a
    # condition, all native selectors share one claim/unit/endpoint family.
    family_fields = (*tuple(field for field in GROUP_FIELDS if field != "variant"), "condition")
    for key, family in _group(comparisons, family_fields).items():
        adjusted = holm_adjust([row["p_value"] for row in family])
        for row, value in zip(family, adjusted):
            row.update(p_adjusted=value, alpha=config.get("statistics", {}).get("alpha", .05),
                       multiplicity="Holm within condition/framework/claim/unit/endpoint across native variants",
                       holm_family=dict(zip(family_fields, key)), holm_family_size=len(family),
                       minimum_two_sided_exact_pvalue=2 / 1024,
                       holm_first_step_below_available_p_resolution=(config.get("statistics", {}).get("alpha", .05) / len(family) < 2 / 1024),
                       reject_holm=(bool(value <= config.get("statistics", {}).get("alpha", .05))
                                    if value is not None else None))
    return comparisons


def analyze_native_endpoints(native_summaries, alarm_rows, run_metrics, config):
    """Return native run endpoints, summaries, paired contrasts and applicability.

    Inputs are dictionaries from the existing analysis pipeline, not CSV text.
    The caller saves each returned list as its own table. Native population
    mutation decisions are deliberately delegated to their existing finalizer.
    """
    runs = list(run_metrics)
    if len({_run_key(row) for row in runs}) != len(runs):
        raise ValueError("Duplicate native-analysis run identifiers")
    summaries = {}
    for summary in native_summaries:
        run = _match(summary, runs)
        if run is None:
            continue
        key = _run_key(run)
        if key in summaries:
            raise ValueError("Duplicate native summary for one run")
        summaries[key] = summary
    decisions = defaultdict(list)
    seen = set()
    for record in alarm_rows:
        run = _match(record, runs)
        if run is None:
            raise ValueError("A native decision has no matching run metadata")
        if "key" in record:
            key = (_run_key(run), record["key"])
            if key in seen:
                raise ValueError("Duplicate native decision key")
            seen.add(key)
        decisions[_run_key(run)].append(record)
    endpoints, applicability, alarm_rates = [], [], []
    for run in runs:
        key = _run_key(run)
        summary = summaries.get(key, {})
        base = _base(run, summary, config)
        framework = run["framework"]
        if framework in POPULATION_METHODS:
            applicability.append({**base, "applicability_status": "handled_by_native_population_finalizer",
                                  "reason": "Ten trained pairs produce one population decision; it is not ten independent native decisions"})
            continue
        if framework in COMPARABLE_FRAMEWORKS:
            status = "common_endpoint_inference_in_inferential_statistics"
        elif summary:
            status = "native_endpoint_extraction_available"
        else:
            status = "native_summary_not_yet_available"
        applicability.append({**base, "applicability_status": status,
                              "native_decisions_recorded": len(decisions[key]),
                              "reason": summary.get("stop_reason", "No native score is invented for an unexecuted assay stage")})
        native_groups = defaultdict(list)
        identities = {}
        for record in decisions[key]:
            identity = _native_identity(base, record, summary)
            group_key = tuple(identity[field] for field in ("native_claim", "native_unit", "variant", "intervention_scope"))
            native_groups[group_key].append(record)
            identities[group_key] = identity
        for group_key, records in native_groups.items():
            identity = identities[group_key]
            alarm_rates.append(_alarm_rates(identity, records))
            if framework not in COMPARABLE_FRAMEWORKS:
                extracted = _extract_group(identity, records)
                for row in extracted:
                    row["comparison_planned"] = (row["endpoint"] in CONTINUOUS.get((framework, row["native_claim"]), ())
                        or row["endpoint"] == "native_alarm_fraction" and
                           _testable_alarm(framework, row["native_claim"], row["variant_parameters"]))
                endpoints.extend(extracted)
        if summary and framework not in COMPARABLE_FRAMEWORKS:
            extracted = _summary_endpoints(base, summary)
            for row in extracted:
                row["comparison_planned"] = row["endpoint"] != "reference_found"
            endpoints.extend(extracted)
    # Duplicate endpoint keys would manufacture additional repetitions.
    endpoint_keys = [tuple(row.get(field) for field in (*GROUP_FIELDS, "condition", "run")) for row in endpoints]
    if len(set(endpoint_keys)) != len(endpoint_keys):
        raise ValueError("Duplicate native endpoint within a run")
    return {"native_endpoint_by_run": endpoints,
            "native_endpoint_aggregates": _aggregate(endpoints, config, ["value"]),
            "native_clean_fault_statistics": _paired_comparisons(endpoints, config),
            "native_endpoint_applicability": applicability,
            "native_alarm_rates_by_run": alarm_rates,
            "native_alarm_aggregates": _aggregate(alarm_rates, config,
                ["TP", "FP", "TN", "FN", "false_positive_rate", "false_negative_rate", "precision", "recall"])}
