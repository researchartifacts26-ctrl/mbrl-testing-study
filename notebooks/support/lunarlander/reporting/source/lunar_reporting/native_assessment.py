"""Claim-specific assessment of current, already verified compact records.

This module executes no policy, imports no evaluated campaign code, and invents
no independent truth. A saved Boolean alarm is not a validated defect verdict.
Operational-control rates require explicit, claim-aligned identity attestations
from the caller; a clean/sham label or saved ``truth=False`` alone is insufficient.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
import re

from .native_review import FRAMEWORKS, review_native


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _same_known(a, b, kind=str):
    if type(a) is not kind or type(b) is not kind:
        return None
    if kind is str and (not a or not b):
        return None
    return a == b


def _strings(value):
    if type(value) is str:
        return [value]
    if type(value) is list:
        return [s for item in value for s in _strings(item)]
    return []


def _episode_references(decision):
    # Explicit native episode fields take precedence over mixed asset/input IDs.
    for name in ("evidence_episode_ids", "episode_ids"):
        if name in decision:
            return list(dict.fromkeys(_strings(decision[name])))
    return list(dict.fromkeys(_strings(decision.get("decision_evidence_ids", []))))


def _task_reference_outcome(rows, all_resolved):
    if not all_resolved or not rows:
        return "unresolved_or_missing_references"
    known = [r.get("failure") for r in rows if r.get("oracle_eligible") is True]
    if any(value is True for value in known):
        return "at_least_one_task_failure"
    if len(known) == len(rows) and all(value is False for value in known):
        return "all_referenced_task_outcomes_pass"
    return "task_outcome_unknown_or_ineligible"


def _relation_trace(episode, relation):
    trace = episode.get("trace_summary") or {}
    if relation == "MR5":
        return "rewards", trace.get("rewards") or {}
    # The evaluated observations() prefers non-null physical observations.
    physical = trace.get("physical_observations") or {}
    if physical.get("status") not in {None, "missing", "null"}:
        return "physical_observations", physical
    return "observations", trace.get("observations") or {}


def assess_repeatability_decision(decision, episode_by_id):
    """Check one MR4/MR5 saved rule and exact literal trace agreement.

    Different hashes do not establish a numeric norm: dtype/shape normalization
    and tolerance can matter. Equal literal hashes establish agreement of the
    captured sequences, not a general simulator/controller determinism premise.
    """
    relation = decision.get("relation")
    ids = _episode_references(decision)
    rows = [episode_by_id[eid] for eid in ids if eid in episode_by_id]
    resolved = len(ids) == 2 and len(rows) == 2
    out = {
        "claim": "seeded_trajectory_repeatability", "relation": relation,
        "evidence_episode_ids": ids, "references_complete": resolved,
        "matched_input": None, "matched_policy_seed": None,
        "matched_controller_identity": None, "primary_subject_origins": None,
        "source_followup_roles_verified": None, "pair_identity_verified": False,
        "selected_trace_fields": [], "literal_trace_hashes_equal": None,
        "direct_literal_equality_verified": False,
        "direct_maximum_absolute_difference": None,
        "saved_measurement_rule_alarm": None, "saved_rule_agreement": None,
        "direct_equality_saved_rule_agreement": None,
        "normative_repeatability_truth": None,
        "normative_truth_reason": "Same input/seed and observed agreement do not independently establish simulator/controller determinism.",
        "primary_task_reference_outcome": _task_reference_outcome(rows, resolved),
        "primary_task_outcome_is_native_truth": False, "issues": [],
    }
    if relation not in {"MR4", "MR5"}:
        out["issues"].append("unsupported_repeatability_relation")
        return out
    shape = decision.get("shape_matches")
    difference = decision.get("maximum_absolute_difference")
    tolerance = decision.get("tolerance")
    alarm = decision.get("native_alarm")
    if shape is False:
        out["saved_measurement_rule_alarm"] = True
    elif (shape is True and _finite(difference) and difference >= 0
          and _finite(tolerance) and tolerance >= 0):
        out["saved_measurement_rule_alarm"] = difference > tolerance
    if type(alarm) is bool and type(out["saved_measurement_rule_alarm"]) is bool:
        out["saved_rule_agreement"] = alarm is out["saved_measurement_rule_alarm"]
        if not out["saved_rule_agreement"]:
            out["issues"].append("saved_alarm_disagrees_with_shape_difference_tolerance_rule")
    if not resolved:
        out["issues"].append("exact_source_followup_references_unresolved")
        return out
    source, follow = rows
    out["matched_input"] = _same_known(source.get("input_id"), follow.get("input_id"))
    out["matched_policy_seed"] = _same_known(source.get("request_policy_seed"), follow.get("request_policy_seed"), int)
    out["matched_controller_identity"] = _same_known(source.get("controller_identity_sha256"), follow.get("controller_identity_sha256"))
    out["primary_subject_origins"] = (source.get("policy_origin") == follow.get("policy_origin") == "primary_subject")
    out["source_followup_roles_verified"] = (
        source.get("request_role", source.get("role")) == "metamorphic_source"
        and follow.get("request_role", follow.get("role")) == "metamorphic_followup")
    out["pair_identity_verified"] = all(out[k] is True for k in (
        "matched_input", "matched_policy_seed", "matched_controller_identity",
        "primary_subject_origins", "source_followup_roles_verified"))
    selected = [_relation_trace(row, relation) for row in rows]
    out["selected_trace_fields"] = [name for name, _ in selected]
    first, second = [value for _, value in selected]
    literal = all(v.get("status") == "literal_json_list" and type(v.get("count")) is int
                  and v["count"] >= 0 and type(v.get("sha256")) is str for v in (first, second))
    if literal:
        equal = first["sha256"] == second["sha256"]
        out["literal_trace_hashes_equal"] = equal
        if equal and first["count"] != second["count"]:
            out["issues"].append("equal_trace_hash_inconsistent_element_count")
        elif equal:
            out["direct_literal_equality_verified"] = True
            out["direct_maximum_absolute_difference"] = 0.0
            if type(alarm) is bool and shape is not None and difference is not None:
                agrees = shape is True and difference == 0 and alarm is False
                out["direct_equality_saved_rule_agreement"] = agrees
                if not agrees:
                    out["issues"].append("equal_literal_traces_disagree_with_saved_measurements_or_alarm")
    return out


def _outcome(row):
    status = row.get("status", row.get("saved_status"))
    if isinstance(status, str) and (status.startswith("inconclusive") or "pending" in status):
        return status
    if status in {"scientific_precondition_unmet", "missing_artifact", "baseline_acceptance_precondition_failed"}:
        return status
    if row.get("framework") == "CUSUM-RL" and row.get("inference_eligible") is not True:
        return "inconclusive_native_prerequisites"
    if row.get("framework") == "FS":
        return "study_added_property_not_native_FS"
    if type(row.get("native_alarm")) is bool:
        return "saved_alarm" if row["native_alarm"] else "saved_no_alarm"
    return "native_alarm_unresolved"


def _control_key(row):
    return (row.get("framework"), row.get("unit_id"), row.get("claim"), row.get("relation"))


def _verified_control_evidence(evidence, row):
    if _control_key(evidence) != _control_key(row):
        return False
    if evidence.get("condition") != row.get("condition"):
        return False
    flags = ("verified_same_native_target_law", "source_hash_verified", "episode_identities_verified")
    valid = (all(evidence.get(k) is True for k in flags)
             and evidence.get("truth_basis") == "programmed_native_control"
             and evidence.get("native_null_truth") is False
             and type(evidence.get("source_sha256")) is str
             and re.fullmatch(r"[0-9a-f]{64}", evidence["source_sha256"]) is not None
             and bool(_strings(evidence.get("evidence_ids"))))
    if row.get("framework") == "MDPMorph":
        valid = valid and evidence.get("determinism_premise_verified") is True
    return valid


def _operational_rates(rows, controls):
    evidence = defaultdict(list)
    for control in controls:
        evidence[_control_key(control)].append(control)
    groups = defaultdict(list)
    for row in rows:
        if row.get("condition") in {"clean", "sham"} or row.get("control") == "stationary":
            if row["selected_for_inference"] is False and row.get("framework") != "AdaStop":
                continue
            if row.get("framework") == "AdaStop" and not row.get("is_final_sequential_look"):
                continue
            groups[(row["framework"], row.get("claim"), row.get("relation"),
                    row.get("condition"), row.get("control"))].append(row)
    result = []
    for key, candidates in sorted(groups.items(), key=lambda item: _canonical(item[0])):
        verified = [r for r in candidates if any(_verified_control_evidence(e, r) for e in evidence[_control_key(r)])]
        conclusive = [r for r in verified if r["selected_for_inference"] is True
                      and r["assessment_outcome"] in {"saved_alarm", "saved_no_alarm"}
                      and not r["assessment_issues"]]
        alarms = sum(r["native_alarm"] is True for r in conclusive)
        result.append({"framework": key[0], "claim": key[1], "relation": key[2],
            "condition": key[3], "control": key[4],
            "candidate_terminal_records": len(candidates),
            "identity_verified_records": len(verified),
            "identity_unverified_records": len(candidates)-len(verified),
            "nonconclusive_or_conflicted_verified_records": len(verified)-len(conclusive),
            "eligible_operational_control_decisions": len(conclusive),
            "operational_control_alarms": alarms if conclusive else None,
            "operational_control_alarm_rate": alarms/len(conclusive) if conclusive else None,
            "distinct_eligible_tester_units": len({r["unit_id"] for r in conclusive}),
            "truth_basis": "programmed_native_control_conditional_on_supplied_identity_evidence",
            "independent_truth_verified": False, "independent_false_positive_rate": None,
            "status": "descriptive_operational_control_rate" if conclusive else "unavailable_no_verified_conclusive_native_null_controls",
            "dependence_note": "Decision records can share inputs, assets or tester units; this is not an independent-sample estimator or pooled confidence interval."})
    return result


def assess_native(decisions, summary_records=(), *, episodes=(), control_identity_evidence=()):
    """Assess compact current decisions and exact saved-summary wrappers.

    ``control_identity_evidence`` is an explicit list of caller-verified records,
    never inferred from a framework label. Required fields are documented in
    ``_verified_control_evidence``. Independent truth remains unknown even when
    a conditional programmed-native-null operational rate can be computed.
    """
    decisions, summary_records, episodes = list(decisions), list(summary_records), list(episodes)
    controls = list(control_identity_evidence)
    _canonical([decisions, summary_records, episodes, controls])
    by_episode, issues = {}, []
    for row in episodes:
        eid = row.get("episode_id")
        if type(eid) is not str or not eid:
            raise ValueError("Episode reference has no episode_id")
        if eid in by_episode and _canonical(row) != _canonical(by_episode[eid]):
            raise ValueError("Conflicting compact episode reference: " + eid)
        by_episode[eid] = row
    rows, fingerprints = [], {}
    for index, original in enumerate(decisions):
        if original.get("framework") not in FRAMEWORKS or not original.get("unit_id"):
            raise ValueError("Unknown framework or missing unit identity")
        for key in ("native_alarm", "saved_truth"):
            if original.get(key) is not None and type(original[key]) is not bool:
                raise ValueError(key + " must be Boolean or null")
        row = dict(original)
        row.update({"assessment_outcome": _outcome(row), "selected_for_inference": True,
                    "assessment_issues": [], "independent_truth": None,
                    "independent_truth_verified": False, "confusion_class": None,
                    "false_positive_rate": None, "recall": None})
        row["analysis_record_id"] = row.get("analysis_record_id") or _digest({"unit_id": row["unit_id"], "decision": original})
        fingerprint = _digest(original)
        rid = row["analysis_record_id"]
        if rid in fingerprints:
            if fingerprints[rid] == fingerprint:
                issues.append({"kind": "duplicate_identical_compact_decision", "analysis_record_id": rid})
                continue
            row["assessment_issues"].append("conflicting_compact_decision_identity")
            row["selected_for_inference"] = False
            for previous in rows:
                if previous["analysis_record_id"] == rid:
                    previous["assessment_issues"].append("conflicting_compact_decision_identity")
                    previous["selected_for_inference"] = False
        fingerprints[rid] = fingerprint
        refs = _episode_references(row)
        resolved = [by_episode[eid] for eid in refs if eid in by_episode]
        row["reference_assessment"] = {
            "requested_reference_count": len(refs), "resolved_episode_count": len(resolved),
            "unresolved_reference_ids": [eid for eid in refs if eid not in by_episode],
            "resolution_scope": "supplied compact episode records only; unknown references may name shared assets",
            "primary_task_reference_outcome": _task_reference_outcome(resolved, bool(refs) and len(refs) == len(resolved)),
            "primary_task_outcome_is_native_truth": False,
        }
        if not episodes and "referenced_current_local_episode_count" in row:
            row["reference_assessment"]["verified_extractor_local_reference_count"] = row["referenced_current_local_episode_count"]
            row["reference_assessment"]["extractor_unresolved_reference_ids"] = row.get("referenced_ids_not_resolved_in_this_unit")
            if refs and row["referenced_current_local_episode_count"] == len(refs) and not row.get("referenced_ids_not_resolved_in_this_unit"):
                row["reference_assessment"]["primary_task_reference_outcome"] = "resolved_current_local_episodes_task_outcome_not_carried"
        if row["framework"] == "MDPMorph":
            repeat = row.get("repeatability_assessment")
            if not isinstance(repeat, dict):
                repeat = assess_repeatability_decision(row, by_episode)
            row["repeatability_assessment"] = repeat
            row["assessment_issues"].extend(repeat.get("issues", []))
            row["reference_assessment"]["primary_task_reference_outcome"] = repeat.get("primary_task_reference_outcome")
            if repeat.get("saved_rule_agreement") is False or repeat.get("direct_equality_saved_rule_agreement") is False:
                row["assessment_outcome"] = "native_rule_evidence_conflict"
                row["selected_for_inference"] = False
        if row["framework"] in {"F-Oracle", "RLMutation", "μPRL", "FS"}:
            row["selected_for_inference"] = False
            row["inference_selection_reason"] = (
                "use_unique_shared_block_summary" if row["framework"] == "F-Oracle" else
                "use_nested_population_rule_not_pair_row" if row["framework"] in {"RLMutation", "μPRL"} else
                "study_added_property_is_not_native_FS")
        if row["framework"] == "CUSUM-RL" and row["assessment_outcome"].startswith("inconclusive"):
            row["selected_for_inference"] = False
        rows.append(row)
    ada = defaultdict(list)
    for row in rows:
        if row["framework"] == "AdaStop":
            ada[row["unit_id"]].append(row)
    for unit_id, looks in ada.items():
        values = [(r.get("decision") or {}).get("look") for r in looks]
        valid = all(type(v) is int and v >= 1 for v in values)
        last = max(values) if valid else None
        finals = [r for r in looks if (r.get("decision") or {}).get("look") == last] if valid else []
        variants = {r.get("decision_content_sha256") or _digest({k: r.get(k) for k in ("native_alarm", "decision", "claim", "saved_truth")}) for r in finals}
        selected = finals[0] if len(variants) == 1 and finals else None
        for row in looks:
            row["is_final_sequential_look"] = row in finals
            row["selected_for_inference"] = row is selected
            if not valid:
                row["assessment_outcome"] = "saved_final_look_unavailable"
            elif row not in finals:
                row["assessment_outcome"] = "interim_sequential_look"
            elif len(variants) != 1:
                row["assessment_outcome"] = "conflicting_saved_last_look"
                row["assessment_issues"].append("conflicting_saved_last_look")
            elif (row.get("decision") or {}).get("finished") is not True:
                row["assessment_outcome"] = "unfinished_saved_sequential_decision"
                row["selected_for_inference"] = False
            if row["assessment_issues"]:
                row["selected_for_inference"] = False
    data = {"records": summary_records, "validity_established": False,
            "deduplicated_for_inference": False, "note": "Exact wrappers from the current head's saved summary; separate from compact native event records."}
    summary = review_native(data, _digest(data))
    summary["source_path"] = "canonical_current_summary_projection"
    summary["source_hash_scope"] = "SHA256 of canonical UTF-8 projection bytes, not a claim about one uploaded source file"
    cross = Counter((r["framework"], r.get("condition"), r.get("claim"), r.get("relation"), r["assessment_outcome"],
                     r.get("native_alarm"), r["reference_assessment"].get("primary_task_reference_outcome"),
                     r["selected_for_inference"]) for r in rows)
    crosstabs = [{"framework": k[0], "condition": k[1], "claim": k[2], "relation": k[3], "native_outcome": k[4],
                 "saved_native_alarm": k[5], "primary_task_reference_outcome": k[6],
                 "selected_for_inference": k[7], "record_count_not_sample_size": count,
                 "independent_confusion_matrix": False}
                for k, count in sorted(cross.items(), key=lambda item: _canonical(item[0]))]
    coverage = []
    for fw in FRAMEWORKS:
        selected_rows = [r for r in rows if r["framework"] == fw]
        saved = [r for r in summary_records if r["framework"] == fw]
        declared_summary = next(r for r in summary["framework_summary"] if r["framework"] == fw)
        coverage.append({**declared_summary, "framework": fw, "compact_decision_records": len(selected_rows),
                         "exact_summary_records": len(saved),
                         "assessment_outcome_counts": dict(Counter(r["assessment_outcome"] for r in selected_rows)),
                         "status": "evidence_present" if selected_rows or saved else "not_present_in_supplied_native_evidence",
                         "absence_is_zero_outcomes": False, "native_validity_certified": False})
    controls_table = _operational_rates(rows, controls)
    reference_rules = [
        {"framework": "MDPMorph", "claim": "seeded_trajectory_repeatability",
         "required_reference": "Exact source/follow-up input, policy seed, controller and selected MR4/MR5 traces",
         "verified_scope": "Saved shape/difference/tolerance calculation and equal literal trace hashes can be checked; unequal hashes do not reconstruct a numerical norm.",
         "truth_limit": "General determinism is not independently established by one observed pair; task failure is not repeatability truth."},
        {"framework": "AdaStop", "claim": "fixed_checkpoint_return_distribution_difference",
         "required_reference": "Final finished sequential look and verified same-law control construction",
         "verified_scope": "Interim and unfinished looks excluded; claim-matched explicit identity attestations required for operational native-null rates.",
         "truth_limit": "A component intervention does not independently establish a return-distribution change."},
        {"framework": "CUSUM-RL", "claim": "environment_optimal_Q_stationarity",
         "required_reference": "Eligible identified FQI/support splits; shared-control dataset identity",
         "verified_scope": "Inconclusive or ineligible saved rules are not negative alarms.",
         "truth_limit": "Synthetically changed rewards do not independently establish changed optimal Q; diagnostic encoding recovery does not establish identification."},
        {"framework": "F-Oracle", "claim": "learning_program_fuzzy_reward_compliance_trend",
         "required_reference": "Unique training block and its three policies, not every consumer row",
         "verified_scope": "Identical shared-block summaries can be deduplicated; conflicts remain unresolved.",
         "truth_limit": "Short-run learning nonimprovement alone has no independent defect truth."},
        {"framework": "RLMutation", "claim": "trained_original_mutant_population_return_difference",
         "required_reference": "Exact original/mutant training-pair membership and nested population power rule",
         "verified_scope": "Population complete does not override an inconclusive nested source-power rule.",
         "truth_limit": "Training branches, not held-out episodes or reused consumer rows, are the independent population units."},
        {"framework": "μPRL", "claim": "test_generator_adequacy_under_nontrivial_killable_mutants",
         "required_reference": "Complete populations, killability, nontriviality and eligible held-out weak/strong suites",
         "verified_scope": "Unavailable sensitivity remains null; diagnostic availability is not evidence of nontriviality.",
         "truth_limit": "A fitted predictor does not establish stronger held-out adequacy."},
    ]
    return {"schema": "muzero_lunarlander_current_native_assessment_v1",
            "decision_assessments": rows, "claim_reference_crosstabs": crosstabs,
            "reference_crosstabs": crosstabs, "operational_controls": controls_table,
            "operational_control_rates": controls_table, "reference_rules": reference_rules,
            "summary_review": summary, "framework_coverage": coverage,
            "framework_summary": coverage,
            "issues": issues + summary["issues"],
            "independent_truth_verified": False, "native_validity_certified": False,
            "interpretation": "Saved native rules, execution status and reference coverage are audited separately. Primary task failure is contextual evidence, not aligned truth for another native claim."}


def assess_native_products(products, *, control_identity_evidence=()):
    """Convenience entry point for the reporting runner's compact unit products."""
    products = list(products)
    return assess_native(
        [r for product in products for r in product.get("native_decisions", [])],
        [r for product in products for r in product.get("native_summary_records", [])],
        episodes=[r for product in products for r in product.get("episodes", [])],
        control_identity_evidence=control_identity_evidence)
