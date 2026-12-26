"""Per-unit metrics from verified compact rows; no campaign code imports.

The common endpoint is crash OR out-of-bounds for eligible full reset episodes.
Horizon expiry and return <50 are separate descriptive outcomes, not substitute
failures. An episode is not an independent replicate or a distinct root defect.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from .core import schema
from .core.io import EvidenceError
from .events import COMMON_FRAMEWORKS
from .native_assessment import assess_repeatability_decision


COARSE_GRID_DENOMINATOR = 62500
TYPE_FIELDS = ("crash", "out_of_bounds", "timeout", "landing_success")


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def hardware_identity(hardware):
    ignored = {"pid", "process_id", "session_id", "invocation_id", "started_at",
               "timestamp", "worker_id", "hostname"}
    value = {k: v for k, v in (hardware or {}).items() if k not in ignored}
    return schema.digest(value) if value else None


def _primary_complete(head):
    classification = head["summary_classification"]
    complete = head["complete"] is True or classification.get("primary_complete") is True
    status = (head.get("summary") or {}).get("status")
    eligible_status = status in {"complete", "complete_with_recovery_amendment", "validation_pending",
                                "bounded_frontier_search_complete"}
    return bool(complete and eligible_status)


def _reconcile_episodes(episodes, ledger):
    by_index = {}
    episode_ids = set()
    for row in episodes:
        index = row["physical_index"]
        if type(index) is not int or index < 1:
            raise EvidenceError("Invalid committed primary physical attempt index")
        if index in by_index:
            raise EvidenceError("Two committed primary episodes share a physical attempt index")
        if row["episode_id"] in episode_ids:
            raise EvidenceError("Duplicate committed primary episode identity")
        episode_ids.add(row["episode_id"])
        by_index[index] = row
    attempts = ledger["attempts"] if ledger else []
    known, unresolved, readonly_resolved = [], [], []
    if not attempts:
        if episodes:
            raise EvidenceError("Committed episodes have no anchored physical attempt ledger")
        return {"known": known, "unresolved": unresolved, "readonly_resolved": readonly_resolved}
    for ordinal, attempt in enumerate(attempts, 1):
        if type(attempt.get("index")) is not int or attempt["index"] != ordinal:
            raise EvidenceError("Physical attempt ledger is not contiguous")
        row = by_index.get(attempt["index"])
        if row is None:
            if attempt["status"] == "finished":
                raise EvidenceError("Finished physical attempt has no current committed episode")
            unresolved.append(attempt["index"])
            continue
        if attempt.get("request_hash") != row["request_hash"]:
            raise EvidenceError("Attempt/request identity mismatch")
        if attempt.get("episode_id") not in (None, row["episode_id"]):
            raise EvidenceError("Attempt/episode identity mismatch")
        if attempt.get("policy_seed") != row["request_policy_seed"]:
            raise EvidenceError("Attempt/episode policy-seed mismatch")
        if "episode_seed" in attempt and attempt["episode_seed"] != row.get("episode_seed"):
            raise EvidenceError("Attempt/episode reset-seed mismatch")
        if attempt.get("input") is not None and schema.digest(attempt["input"]) != row["input_id"]:
            raise EvidenceError("Attempt/episode input mismatch")
        known.append(attempt["index"])
        if attempt["status"] != "finished":
            readonly_resolved.append(attempt["index"])
    if set(by_index) - {a["index"] for a in attempts}:
        raise EvidenceError("Committed episode lies beyond the physical attempt ledger")
    return {"known": known, "unresolved": unresolved, "readonly_resolved": readonly_resolved}


def _timing(head, episodes):
    invocations = head.get("invocations", [])
    values = [r.get("observed_seconds_lower_bound") for r in invocations]
    all_timed = bool(invocations) and all(r.get("finished") is True for r in invocations)
    all_timed = all_timed and all(finite(x) and x >= 0 for x in values)
    execution_values = [r.get("execution_seconds") for r in episodes]
    execution_complete = bool(episodes) and all(finite(x) and x >= 0 for x in execution_values)
    hardware_values = [hardware_identity(row.get("hardware")) for row in invocations]
    hardware = sorted({h for h in hardware_values if h is not None})
    hardware_complete = bool(invocations) and all(h is not None for h in hardware_values)
    measured = [x for x in values if finite(x) and x >= 0]
    measured_execution = [x for x in execution_values if finite(x) and x >= 0]
    return {"invocation_count": len(invocations), "invocation_timing_complete": bool(all_timed),
            "invocation_seconds_observed_lower_bound": sum(measured) if measured else None,
            "invocation_wall_seconds": sum(values) if all_timed else None,
            "execution_seconds": sum(execution_values) if execution_complete else None,
            "execution_seconds_observed_lower_bound": sum(measured_execution) if measured_execution else None,
            "episode_timing_complete": execution_complete, "hardware_ids": hardware,
            "hardware_identity_complete": hardware_complete,
            "invocations_without_hardware_identity": sum(h is None for h in hardware_values),
            "hardware_compatible_within_run": len(hardware) == 1 and hardware_complete,
            "cost_scope": "parent invocation and child episode timers are alternative views; never add them"}


def _reconcile_validation(rows, ledger, identity=None):
    """Bind every current pair to exactly one physical validation attempt."""
    recorded = {}
    legacy = {}
    for row in rows:
        index = row.get("physical_index")
        if index is None:
            key = row["fault_episode_id"]
            if key in legacy:
                raise EvidenceError("Duplicate legacy validation fault identity")
            legacy[key] = row
        else:
            if type(index) is not int or index < 1 or index in recorded:
                raise EvidenceError("Invalid or duplicate validation physical attempt index")
            recorded[index] = row
    known, unresolved, readonly_resolved, legacy_bound = [], [], [], []
    resolved_rows = {}
    for ordinal, attempt in enumerate(ledger["attempts"], 1):
        if type(attempt.get("index")) is not int or attempt["index"] != ordinal:
            raise EvidenceError("Validation attempt ledger is not contiguous")
        index = attempt["index"]
        fault_id = attempt.get("fault_episode_id")
        row = recorded.get(index)
        imported = attempt.get("imported_from_committed_counterfactual") is True
        if row is None and imported and fault_id in legacy:
            row = legacy.pop(fault_id)
            legacy_bound.append(index)
        if identity is not None and attempt.get("identity_hash") != schema.digest(identity):
            raise EvidenceError("Validation attempt belongs to a different current identity")
        if identity is not None and not imported:
            expected = schema.digest({"validation_unit": identity, "fault_episode": fault_id, "index": index})
            if attempt.get("attempt_id") != expected:
                raise EvidenceError("Validation attempt identity is not canonical for its unit/fault/index")
        if row is None:
            if attempt["status"] == "finished":
                raise EvidenceError("Finished validation attempt has no current committed pair")
            unresolved.append(index)
            continue
        if fault_id != row["fault_episode_id"]:
            raise EvidenceError("Validation ledger joins a different faulty episode")
        if row.get("validation_attempt_id") is None and imported:
            if attempt.get("attempt_id") != schema.digest({"legacy_committed": fault_id}):
                raise EvidenceError("Legacy validation import has an invalid explicit identity")
        elif attempt.get("attempt_id") != row.get("validation_attempt_id"):
            raise EvidenceError("Validation attempt identity mismatch")
        known.append(index)
        resolved_rows[index] = row
        if attempt["status"] != "finished":
            readonly_resolved.append(index)
    if set(recorded) - {a["index"] for a in ledger["attempts"]} or legacy:
        raise EvidenceError("Committed validation pair lies outside the anchored physical ledger")
    return {"known": known, "unresolved": unresolved,
            "readonly_resolved": readonly_resolved, "legacy_explicitly_bound": legacy_bound,
            "rows_by_attempt": resolved_rows}


def _validation_cost(unit, rows, ledger, reconciliation):
    pairs_with_time = [r for r in rows if finite(r.get("wall_seconds")) and r["wall_seconds"] >= 0]
    pair_sum = sum(r["wall_seconds"] for r in pairs_with_time) if pairs_with_time else None
    observed, exact = [], []
    unresolved_observed = []
    for attempt in ledger["attempts"]:
        row = reconciliation["rows_by_attempt"].get(attempt["index"])
        if row is not None and finite(row.get("wall_seconds")) and row["wall_seconds"] >= 0:
            observed.append(row["wall_seconds"])
            exact.append(True)  # committed complete execution duration
        else:
            value = attempt.get("observed_seconds_lower_bound")
            known = finite(value) and value >= 0
            if known:
                observed.append(value)
                unresolved_observed.append(value)
            exact.append(known and attempt.get("timing_complete") is True)
    timing_complete = bool(ledger["attempts"]) and all(exact)
    return {**unit, "record_kind": "independent_validation_episode_sum",
        "recorded_pair_seconds_sum": pair_sum,
        "observed_seconds_lower_bound": sum(observed) if observed else None,
        "physical_attempt_seconds": sum(observed) if timing_complete else None,
        "unresolved_attempt_seconds_observed_lower_bound": sum(unresolved_observed) if unresolved_observed else None,
        "recorded_pairs_with_time": len(pairs_with_time),
        "recorded_pair_timing_complete": bool(rows) and len(pairs_with_time) == len(rows),
        "timing_complete": timing_complete,
        "interrupted_attempts": sum(a["status"] != "finished" for a in ledger["attempts"]),
        "unresolved_physical_attempts": len(reconciliation["unresolved"]),
        "readonly_resolved_ledger_entries": len(reconciliation["readonly_resolved"]),
        "add_to_parent_invocation": False,
        "reason": "Committed-pair durations and disjoint uncommitted-attempt lower bounds; may be nested in tester invocation, so never add to parent wall time"}


def run_metrics(unit, head, episodes, ledger, reconciliation, prefix=None):
    """One run or one actual saved prefix. Missing never becomes numeric zero."""
    selected = sorted((r for r in episodes if prefix is None or r["physical_index"] <= prefix),
                      key=lambda r: r["physical_index"])
    attempts = [r for r in ledger["attempts"] if prefix is None or r["index"] <= prefix]
    eligible = [r for r in selected if r.get("common_eligible") is True and type(r.get("failure")) is bool]
    failed = [r for r in eligible if r["failure"] is True]
    unknown = [i for i in reconciliation["unresolved"] if prefix is None or i <= prefix]
    process_errors = [r for r in selected if r.get("process_error") is not None]
    timing = _timing(head, selected)
    if prefix is not None:
        timing["invocation_wall_seconds"] = None
        timing["invocation_timing_complete"] = False
        timing["cost_scope"] = "saved prefix: full invocation wall is not attributed to the prefix"
    common_framework = unit["framework"] in COMMON_FRAMEWORKS
    primary_complete = _primary_complete(head)
    observed_boundary = max([a["index"] for a in attempts], default=None)
    prefix_reached = prefix is None or observed_boundary == prefix
    complete = primary_complete if prefix is None else prefix_reached
    families = {r.get("common_endpoint_family") for r in eligible}
    caps = {r.get("declared_execution_cap") for r in eligible}
    failed_ids = {r["input_id"] for r in failed}
    action_sets = [r["trace_summary"]["actions"].get("distinct") for r in eligible]
    actions_available = bool(eligible) and all(type(x) is list for x in action_sets)
    actions = set(x for group in action_sets if isinstance(group, list) for x in group)
    coverage_rows = [r["trace_summary"] for r in eligible]
    coverage_available = bool(eligible) and all(r.get("coverage_status") == "computed"
        and r.get("coverage_observations_valid", 0) > 0 for r in coverage_rows)
    cells = {x for r in coverage_rows for x in (r.get("coverage_cell_codes") or [])}
    legacy = [r["historical_return50_failure"] for r in eligible if type(r.get("historical_return50_failure")) is bool]
    comparable = bool(common_framework and complete and eligible and not unknown and not process_errors
                      and len(families) == 1 and None not in families and len(caps) == 1 and None not in caps)
    if not common_framework:
        fr_status, fr_reason = "inapplicable_common_endpoint", "Native/property/intervention/training cohort is not the full-reset discovery endpoint"
    elif not eligible:
        fr_status, fr_reason = "unavailable", "No known eligible primary-subject full task episodes"
    elif not comparable:
        fr_status, fr_reason = "descriptive_partial_or_limited", "Observed episodes are retained; incomplete procedure, interruptions or missing outcomes limit inference"
    else:
        fr_status, fr_reason = "computed", None
    first = failed[0] if failed else None
    unresolved_before = [i for i in unknown if first is None or i < first["physical_index"]]
    errors_before = [r["physical_index"] for r in process_errors if first is None or r["physical_index"] < first["physical_index"]]
    if not common_framework:
        ttf_status, event_at, censor_at = "inapplicable_endpoint", None, None
    elif not eligible:
        ttf_status, event_at, censor_at = "unavailable_no_eligible_followup", None, None
    elif first and not unresolved_before and not errors_before:
        ttf_status, event_at, censor_at = "observed_event", first["physical_index"], None
    elif first:
        ttf_status, event_at, censor_at = "first_observed_failure_earlier_outcomes_unresolved", None, None
    elif complete and not unknown and not process_errors:
        ttf_status, event_at, censor_at = "right_censored_at_known_followup", None, observed_boundary
    else:
        ttf_status, event_at, censor_at = "incomplete_or_interrupted_followup", None, None
    exact_time = first.get("active_wall_seconds_observed_lower_bound") if first and first.get("active_wall_timing_complete") is True and ttf_status == "observed_event" else None
    if not finite(exact_time) or exact_time < 0:
        exact_time = None
    censor_time = timing["invocation_wall_seconds"] if ttf_status == "right_censored_at_known_followup" else None
    row = {**unit, "saved_summary_status": (head.get("summary") or {}).get("status"),
        "saved_reason": (head.get("summary") or {}).get("reason"),
        "head_complete": head["complete"], "primary_complete": primary_complete, "complete": complete,
        "completion_rule": "primary endpoint complete; independent matched validation completion is reported separately",
        "comparable_run": comparable, "status": fr_status, "reason": fr_reason,
        "physical_attempts": len(attempts), "physical_completed": len(selected),
        "unresolved_physical_attempts": len(unknown),
        "readonly_resolved_ledger_entries": sum(prefix is None or i <= prefix for i in reconciliation["readonly_resolved"]),
        "common_eligible_episodes": len(eligible), "task_failures": len(failed) if eligible else None,
        "failure_rate": len(failed) / len(eligible) if eligible else None,
        "distinct_failing_input_ids": len(failed_ids) if eligible else None,
        "distinct_failure_label_count": len({x for r in failed for x in (r.get("labels") or [])}) if eligible else None,
        "distinct_behavioral_failure_groups": len({r["behavior_group_id"] for r in failed if r.get("behavior_group_id")}) if eligible else None,
        "distinct_input_ids": len({r["input_id"] for r in selected}) if selected else None,
        "duplicate_execution_rate": 1-len({r["input_id"] for r in selected})/len(selected) if selected else None,
        "process_errors": len(process_errors), "historical_return50_denominator": len(legacy),
        "historical_return50_failures": sum(legacy) if legacy else None,
        "historical_return50_failure_rate": sum(legacy)/len(legacy) if legacy else None,
        "common_endpoint_family": next(iter(families)) if len(families) == 1 else None,
        "declared_execution_cap": next(iter(caps)) if len(caps) == 1 else None,
        "distinct_actions": len(actions) if actions_available else None,
        "action_coverage": len(actions)/4 if actions_available else None,
        "coarse_observation_bins_visited": len(cells) if coverage_available else None,
        "coarse_observation_bin_denominator": COARSE_GRID_DENOMINATOR,
        "coarse_observation_coverage": len(cells)/COARSE_GRID_DENOMINATOR if coverage_available else None,
        "coverage_scope": "descriptive declared observation-grid occupancy; not reachable/full simulator-state coverage",
        "ttf_status": ttf_status, "ttf_physical_tests": event_at,
        "first_observed_failure_physical_index": first["physical_index"] if first else None,
        "ttf_censor_at_tests": censor_at, "ttf_active_seconds": exact_time, "ttf_censor_at_seconds": censor_time,
        "ttf_seconds_lower_bound": first.get("active_wall_seconds_observed_lower_bound") if first else None,
        "ttf_unresolved_prior_attempts": sorted(set(unresolved_before + errors_before)),
        "ttf_scope": "first eligible task failure located on all physical method attempts; no zero-time substitution",
        "ttf_censoring_limit": "descriptive administrative/procedure follow-up only; independent censoring is not established",
        "prefix": prefix, "prefix_reached": prefix_reached,
        "prefix_note": "observed prefix of frozen 500-cap method, not a separately configured 300-cap experiment" if prefix else None,
        "apfd": None, "apfd_time": None,
        "apfd_reason": "no independently justified ordered test–fault matrix over a fixed fault catalogue",
        "inferential_unit": "tester run, conditional on one saved subject and shared native assets",
        **timing}
    row["seconds_per_task_failure_execution_only"] = timing["execution_seconds"]/len(failed) if failed and timing["execution_seconds"] is not None else None
    if prefix is not None and not prefix_reached:
        # Do not relabel, for example, 187 observed attempts as a 300-test
        # endpoint.  Partial follow-up counts and lower-bound timers remain
        # visible, but requested-prefix numerical endpoints are unavailable.
        row.update(status="not_reached", reason="Requested saved physical prefix was not reached",
                   comparable_run=False, complete=False, ttf_status="prefix_not_reached",
                   observed_partial_prefix_failure_rate=row["failure_rate"],
                   observed_partial_prefix_task_failures=row["task_failures"])
        for field in ("failure_rate", "task_failures", "distinct_failing_input_ids",
                      "distinct_failure_label_count", "distinct_behavioral_failure_groups",
                      "historical_return50_failures", "historical_return50_failure_rate",
                      "distinct_actions", "action_coverage", "coarse_observation_bins_visited",
                      "coarse_observation_coverage", "ttf_physical_tests", "ttf_censor_at_tests",
                      "ttf_active_seconds", "ttf_censor_at_seconds", "execution_seconds",
                      "seconds_per_task_failure_execution_only"):
            row[field] = None
    return row


def _outcome_groups(unit, episodes):
    groups = defaultdict(list)
    for row in episodes:
        cohort = "common_full_reset" if row.get("common_eligible") is True else "other_native_or_intervention_cohort"
        key = (cohort, row.get("policy_origin"), row.get("role"), row.get("comparison_stratum"))
        groups[key].append(row)
    results = []
    for (cohort, policy, role, stratum), rows in sorted(groups.items(), key=lambda x: repr(x[0])):
        known = [r for r in rows if r.get("oracle_eligible") is True and type(r.get("failure")) is bool]
        for kind in TYPE_FIELDS:
            values = [r["outcome"][kind] for r in known if isinstance(r.get("outcome"), dict) and type(r["outcome"].get(kind)) is bool]
            results.append({**unit, "cohort": cohort, "policy_origin": policy, "role": role,
                "comparison_stratum": stratum, "outcome_type": kind, "numerator": sum(values) if values else None,
                "denominator": len(values), "unknown_type_evidence": len(known)-len(values),
                "fraction": sum(values)/len(values) if values else None,
                "status": "computed" if values else "unavailable",
                "note": "labels can overlap; timeout is not a physical failure and observable types are not distinct bugs"})
    if not results:
        results = [{**unit, "status": "unavailable", "reason": "No committed episode outcomes"}]
    return results


def _fault_stages(unit, episodes):
    if unit["condition"] in {"native_learning", "offline_stationarity"}:
        return []
    primary_subject_rows = [r for r in episodes if r.get("policy_origin") == "primary_subject"]
    # AdaStop, for example, executes a clean reference arm inside a faulty unit.
    # It must not enter the denominator for actual execution of that fault.
    rows = [r for r in primary_subject_rows if r.get("executed_condition") == unit["condition"]]
    excluded_other = sum(r.get("executed_condition") is not None and r.get("executed_condition") != unit["condition"] for r in primary_subject_rows)
    excluded_unknown = sum(r.get("executed_condition") is None for r in primary_subject_rows)
    specificities = {r.get("fault_specificity") for r in rows if r.get("fault_specificity") is not None}
    mbrl = {r.get("mbrl_specific") for r in rows if type(r.get("mbrl_specific")) is bool}
    stages = []
    for stage in ("injection_recorded", "component_exercised", "local_value_changed", "altered_latent_consumed"):
        observed = []
        applicable = stage != "altered_latent_consumed" or unit["condition"] == "dynamics_latent_scale"
        for row in rows:
            evidence = row.get("component_evidence")
            if not isinstance(evidence, dict):
                continue
            if stage == "injection_recorded":
                if evidence.get("condition") is not None:
                    observed.append(evidence["condition"] == unit["condition"])
            elif evidence.get("condition") != unit["condition"]:
                continue
            elif stage == "component_exercised":
                n = evidence.get("component_reads")
                if type(n) is int:
                    observed.append(n > 0)
            elif stage == "local_value_changed":
                n = evidence.get("changed_queries")
                if type(n) is int:
                    observed.append(n > 0)
            elif stage == "altered_latent_consumed":
                n = evidence.get("altered_hidden_consumptions_by_subsequent_model_queries")
                if type(n) is int and unit["condition"] == "dynamics_latent_scale":
                    observed.append(n > 0)
        stages.append({**unit, "stage": stage, "numerator": sum(observed) if observed else None,
            "denominator": len(observed), "fraction": sum(observed)/len(observed) if observed else None,
            "missing_probe_episodes": len(rows)-len(observed) if applicable else None,
            "status": "computed" if observed else "unavailable" if applicable else "inapplicable",
            "actual_condition_episode_count": len(rows),
            "excluded_other_executed_condition_episodes": excluded_other,
            "excluded_unknown_executed_condition_episodes": excluded_unknown,
            "mbrl_specific": next(iter(mbrl)) if len(mbrl) == 1 else None,
            "fault_specificity": next(iter(specificities)) if len(specificities) == 1 else None,
            "probe_interpretation": "planner configuration change, not a changed tensor-value probe" if stage == "local_value_changed" and unit["condition"] == "planner_discount_zero" else "recorded source probe",
            "unit_of_observation": "primary-subject episodes actually executed under the assigned condition with this saved probe",
            "scope": "stage-specific denominators; not a nested causal funnel or native recall"})
    return stages


def _matched_groups(unit, validation, episodes):
    if validation["status"] == "not_planned":
        return [{**unit, "status": "not_planned", "known_matched_pairs": None,
                 "induced_failure_rate": None, "reason": "No matched validation unit in the pinned plan"}]
    pairs = validation["rows"]
    keys = [r["fault_episode_id"] for r in pairs]
    if len(set(keys)) != len(keys):
        raise EvidenceError("Duplicate counterfactual for one primary episode")
    groups = defaultdict(list)
    # A stratum with executed primary candidates but no matched records is a
    # coverage gap, not an absent stratum.  Keep it in the result inventory.
    for row in episodes:
        if row.get("counterfactual_eligible") is True:
            groups[row.get("comparison_stratum")]
    for row in pairs:
        groups[row.get("comparison_stratum")].append(row)
    if not groups:
        groups[None] = []
    result = []
    for stratum, rows in groups.items():
        expected = [r for r in episodes if r.get("counterfactual_eligible") is True and r.get("comparison_stratum") == stratum]
        expected_ids = {r["episode_id"] for r in expected}
        outside_candidates = [r for r in rows if r["fault_episode_id"] not in expected_ids]
        verified = [r for r in rows if r.get("verified_match") is True and r["fault_episode_id"] in expected_ids]
        induced = [r for r in verified if r.get("induced_failure") is True]
        inherited = [r for r in verified if r.get("inherited_failure") is True]
        clean_ok = [r for r in verified if r.get("clean_failure") is False]
        action_known = [r for r in verified if type(r.get("behaviour_changed")) is bool]
        total_assigned = len(expected)
        n = len(verified)
        result.append({**unit, "comparison_stratum": stratum,
            "validation_head_complete": validation["head"]["complete"],
            "validation_summary_status": (validation["head"].get("summary") or {}).get("status"),
            "primary_counterfactual_candidates": total_assigned, "saved_pair_records": len(rows),
            "saved_pair_records_outside_candidate_set": len(outside_candidates),
            "known_matched_pairs": n, "saved_source_formula_eligible_pairs": sum(r.get("source_recomputed_external_truth_eligible") is True for r in rows),
            "unresolved_or_unverified_pairs": len(rows)-n,
            "eligible_primary_without_verified_match": total_assigned-n,
            "newly_failing_pairs": len(induced) if n else None,
            "inherited_failing_pairs": len(inherited) if n else None,
            "induced_failure_rate": len(induced)/n if n else None,
            "conditional_induced_given_clean_pass_rate": len(induced)/len(clean_ok) if clean_ok else None,
            "clean_pass_denominator": len(clean_ok),
            "fault_fail_clean_pass": len(induced) if n else None,
            "fault_pass_clean_fail": sum(r["fault_failure"] is False and r["clean_failure"] is True for r in verified) if n else None,
            "fault_fail_clean_fail": len(inherited) if n else None,
            "fault_pass_clean_pass": sum(r["fault_failure"] is False and r["clean_failure"] is False for r in verified) if n else None,
            "behavior_changed_pairs": sum(r["behaviour_changed"] for r in action_known) if action_known else None,
            "behavior_comparison_denominator": len(action_known),
            "matched_pair_coverage": n/total_assigned if total_assigned else None,
            "unknown_pair_bounds_note": "Bounds concern observed eligible primary candidates, not unexecuted future tests",
            "induced_fraction_lower_bound_all_observed_candidates": len(induced)/total_assigned if total_assigned else None,
            "induced_fraction_upper_bound_all_observed_candidates": (len(induced)+total_assigned-n)/total_assigned if total_assigned else None,
            "status": "computed" if n else "unavailable_no_verified_pairs",
            "interpretation": "within-case behavioral exposure, not native detector sensitivity; adaptive pairs are not independent replicates"})
    return result


def _native_summary_records(unit, head, decisions):
    records = []
    decision_hashes = Counter(r["decision_content_sha256"] for r in decisions)
    for category in ("native_decisions", "population_decisions"):
        for i, record in enumerate((head.get("summary") or {}).get(category, [])):
            wrappers = {**unit, "record_category": category, "record_index": i,
                "claim": record.get("claim"), "decision_unit": record.get("unit"),
                "native_alarm": record.get("native_alarm"), "truth": record.get("truth"),
                "saved_status": record.get("status"), "record": record,
                "source_head_payload_sha256": head["payload_sha256"],
                "identical_current_decision_event_count": decision_hashes[schema.digest(record)],
                "scientific_validity": "requires_claim_specific_review"}
            records.append(wrappers)
    return records


def _native_coverage(unit, head, decisions, episodes):
    ids = {r["episode_id"] for r in episodes}
    episode_by_id = {r["episode_id"]: r for r in episodes}
    rows = []
    for record in decisions:
        refs = record.get("decision_evidence_ids", [])
        local = [eid for eid in refs if eid in ids]
        unknown = [eid for eid in refs if eid not in ids]
        nested = record.get("decision")
        finished = nested.get("finished") if isinstance(nested, dict) else None
        status = record.get("status")
        if finished is False:
            outcome = "unfinished_sequential_look"
        elif isinstance(status, str) and (status.startswith("inconclusive") or "pending" in status):
            outcome = status
        elif type(record.get("native_alarm")) is bool:
            outcome = "alarm_recorded_claim_validity_unverified"
        else:
            outcome = "no_resolved_native_alarm"
        rows.append({**record, "native_outcome_status": outcome,
            "referenced_current_local_episode_count": len(local),
            "referenced_ids_not_resolved_in_this_unit": unknown,
            "reference_resolution_note": "Other IDs may name shared assets or other units; unresolved is not absent truth",
            "is_final_sequential_look": None, "independent_truth": None,
            "independent_truth_reason": "No independent aligned native-target annotation supplied",
            "confusion_class": None, "false_positive_rate": None, "recall": None})
        if unit["framework"] == "MDPMorph":
            rows[-1]["repeatability_assessment"] = assess_repeatability_decision(record, episode_by_id)
    if unit["framework"] == "AdaStop" and rows:
        looks = [r.get("decision", {}).get("look") for r in rows if isinstance(r.get("decision"), dict)]
        known = [x for x in looks if type(x) is int]
        last = max(known) if known else None
        for row in rows:
            row["is_final_sequential_look"] = row.get("decision", {}).get("look") == last if last is not None else None
    return rows


def summarize_unit(unit, primary, validation):
    episodes = [r for r in primary["rows"] if r["record_type"] == "episode"]
    decisions = [r for r in primary["rows"] if r["record_type"] == "decision"]
    reconciled = _reconcile_episodes(episodes, primary["ledger"])
    metrics = run_metrics(unit, primary["head"], episodes, primary["ledger"], reconciled)
    prefixes = [run_metrics(unit, primary["head"], episodes, primary["ledger"], reconciled, p)
                for p in (300, 500)] if unit["framework"] in COMMON_FRAMEWORKS else []
    matched = _matched_groups(unit, validation, episodes)
    # Independent validation has its own ledger and costs, not a tester-budget denominator.
    val_ledger = validation.get("ledger") or {"attempts": [], "statuses": {}}
    val_reconciled = {"known": [], "unresolved": [], "readonly_resolved": [],
                      "legacy_explicitly_bound": [], "rows_by_attempt": {}}
    if validation["status"] != "not_planned":
        val_reconciled = _reconcile_validation(validation["rows"], val_ledger,
                                               validation["head"].get("identity"))
    coverage = {**unit, "head_complete": primary["head"]["complete"],
        "primary_endpoint_complete": metrics["primary_complete"],
        "saved_summary_status": metrics["saved_summary_status"],
        "saved_reason": metrics["saved_reason"], "primary_event_count": len(primary["rows"]),
        "committed_episodes": len(episodes), "committed_decisions": len(decisions),
        "physical_attempts": len(primary["ledger"]["attempts"]), "attempt_statuses": primary["ledger"]["statuses"],
        "unresolved_physical_attempts": len(reconciled["unresolved"]),
        "readonly_resolved_ledger_entries": len(reconciled["readonly_resolved"]),
        "validation_status": validation["status"], "validation_complete": validation["head"]["complete"] if validation.get("head") else None,
        "validation_event_count": len(validation["rows"]) if validation["status"] != "not_planned" else None,
        "validation_physical_attempts": len(val_ledger["attempts"]) if validation["status"] != "not_planned" else None,
        "validation_attempt_statuses": val_ledger["statuses"],
        "validation_unresolved_physical_attempts": len(val_reconciled["unresolved"]),
        "validation_readonly_resolved_ledger_entries": len(val_reconciled["readonly_resolved"]),
        "validation_explicit_legacy_bindings": len(val_reconciled["legacy_explicitly_bound"]),
        "source_current_head_payload": primary["head"]["payload_sha256"],
        "verification": "current event chain, request identities, physical ledgers and matched joins checked",
        "native_validity_inferred_from_completion": False}
    invocations = [{**unit, "record_kind": "tester_invocation", **row,
                    "hardware_identity": hardware_identity(row.get("hardware")),
                    "add_to_child_costs": False} for row in primary["head"].get("invocations", [])]
    invocations.append(_validation_cost(unit, validation["rows"], val_ledger, val_reconciled))
    products = {"unit": unit, "coverage": coverage, "metrics": metrics, "prefixes": prefixes,
        "failure_types": _outcome_groups(unit, episodes), "fault_stages": _fault_stages(unit, episodes),
        "matched": matched, "native_decisions": _native_coverage(unit, primary["head"], decisions, episodes),
        "native_summary_records": _native_summary_records(unit, primary["head"], decisions),
        "cost_invocations": invocations, "primary_head": primary["head"],
        "validation_head": validation.get("head"),
        "missing_field_counts": dict(Counter(k for row in episodes for k in row.get("missing_fields", []))),
        "verification_times": {"primary": primary.get("source_rechecked_at"), "validation": validation.get("source_rechecked_at")}}
    return products
