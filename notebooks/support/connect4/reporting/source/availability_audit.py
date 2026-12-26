"""Reason-coded reporting availability and native outcomes from saved evidence.

Pure transformations only: no files, policies, models, experiments or new
statistics are evaluated here. Call AFTER the current statistical amendment has
updated ``data`` and ``tables``. Counts describe the supplied objects, not a
hard-coded earlier release. Repeated presentations of a cell in a table and a
figure must not be added together as independent missing observations.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import math

from report_io import CONDITIONS, ORDER


SCHEMA = "connect4_reason_coded_availability_v1"
LEGEND = [
    {"code": "OUT", "meaning": "Outside the declared common assay; native-role evidence is separate."},
    {"code": "NE", "meaning": "Condition or auxiliary-job cell not evaluated/allocated in this export."},
    {"code": "UD", "meaning": "Required data, verification, or current derived result unavailable."},
    {"code": "INC", "meaning": "An attempted native procedure did not yield a conclusive decision."},
]


def _number(value):
    if value is None or isinstance(value, bool) or value == "":
        return None
    try:
        value = float(value)
    except (ValueError, TypeError):
        return None
    return value if math.isfinite(value) else None


def _integer(value):
    value = _number(value)
    return int(value) if value is not None and value >= 0 and value.is_integer() else None


def _counts(value):
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        return {}
    result = {}
    for key, count in value.items():
        parsed = _integer(count)
        if parsed is None:
            raise ValueError("Invalid saved native-status count: " + str(key))
        result[str(key)] = parsed
    return result


def _rows(tables, table_id):
    table = next((t for t in tables if t.get("id") == table_id), None)
    return table.get("rows", []) if table else []


def classify_missing(framework, condition, status, reason, *, jobs=None):
    """Classify a missing cell, preserving its supplied status and scope.

    ``jobs`` means ALLOCATED/RECORDED jobs, never ``eligible_runs`` or the common
    denominator. Pass S3 ``selected_jobs`` for F1/F3/symptoms; pass observed
    ``jobs`` for timing coverage. Zero eligible common runs alone is not proof
    that a condition was unallocated. Do not call this helper for numeric cells,
    especially measured zero. An available status returns an empty display code.
    """
    del framework, condition  # No framework-name-based scientific exclusions.
    status = str(status or "").lower()
    reason = str(reason or "").lower()
    if _integer(jobs) == 0:
        return {"code": "NE", "reason_category": "no_allocated_or_recorded_jobs"}
    if status in {"not_applicable", "not_evaluated", "not_allocated"}:
        return {"code": "NE", "reason_category": "condition_not_evaluated"}
    if "inconclusive" in status:
        return {"code": "INC", "reason_category": "inconclusive_native_procedure"}
    if status.startswith("available"):
        return {"code": "", "reason_category": "available"}
    outside = (
        "does not enter this common cohort", "no eligible common cohort",
        "no eligible matched common-cohort", "no games eligible for this common",
        "native role/endpoint/population", "outside the common assay",
    )
    if any(phrase in reason for phrase in outside):
        return {"code": "OUT", "reason_category": "outside_common_assay"}
    if "handoff" in status or "label" in reason and any(v in reason for v in ("absent", "unavailable", "missing")):
        category = "required_labels_unavailable"
    elif "clock" in reason or "timer" in reason:
        category = "required_clock_unavailable"
    elif "unverified" in status or "independent" in reason and "reference" in reason:
        category = "required_reference_verification_unavailable"
    else:
        category = "required_data_unavailable"
    return {"code": "UD", "reason_category": category}


def _native_panel(data, tables, amendments):
    saved = {r["framework"]: r for r in (_rows(tables, "S5") or data.get("native_summary", []))}
    accuracy = {r["framework"]: r for r in _rows(tables, "S7")}
    panel = []
    for framework in ORDER:
        row = saved.get(framework)
        entry = {
            "framework": framework,
            "decision_unit": row.get("native_units", "Not supplied") if row else "Not supplied",
            "observed_outcome": "No saved native-outcome ledger supplied.",
            "status": "required_data_unavailable",
            "scope": "No absence is converted to zero, and no native accuracy is inferred.",
            "source": "tables/S5.csv (original ledger)" if row else "No supplied row",
            "evidence_version": "original_base_unchanged_implementation",
            "native_alarm_count": None,
            "native_alarm_decisions": None,
            "recorded_status_counts": {},
            "native_accuracy_status": accuracy.get(framework, {}).get("accuracy_status", "unavailable"),
        }
        if row:
            statuses = _counts(row.get("native_statuses"))
            entry["recorded_status_counts"] = statuses
            records = _integer(row.get("records"))
            true, false = _integer(row.get("alarm_true")), _integer(row.get("alarm_false"))
            parts = [f"{count:,} {status}" for status, count in statuses.items()]
            entry.update(
                observed_outcome="; ".join(parts) + (f" ({records:,} saved event records)." if records is not None else "."),
                status="recorded_native_observations",
                scope="Saved event rows, including any preparation/interim rows, are not independent experiments or a common-assay rank. Missing Boolean alarm fields are not negative alarms.",
            )
            if true is not None and false is not None and true + false > 0:
                entry.update(native_alarm_count=true, native_alarm_decisions=true + false)
                entry["observed_outcome"] = f"{true:,}/{true + false:,} recorded Boolean native alarms; " + entry["observed_outcome"]
            if framework == "pi-Fuzz" and {"violation", "not_violated"} <= statuses.keys():
                total = statuses["violation"] + statuses["not_violated"]
                entry.update(
                    decision_unit="certified metamorphic-pair decision record",
                    observed_outcome=f"{statuses['violation']:,}/{total:,} records labelled violation; preparation rows are separate.",
                    status="observed_relation_outcomes",
                    scope="Relation-output counts, not independently confirmed faults or accuracy. Stored reference values are not independent merely because they match violation status.",
                )
            elif framework == "DLBT" and {"rejected", "not_rejected"} <= statuses.keys():
                total = statuses["rejected"] + statuses["not_rejected"]
                entry.update(
                    decision_unit="coverage-goal policy-pair decision record",
                    observed_outcome=f"{statuses['rejected']:,}/{total:,} decision records labelled rejected; automata-learning preparation rows are separate.",
                    status="observed_statistical_decisions",
                    scope="Recorded native rejection outputs; repeated goal/episode records are not independent trained agents and do not establish fault-detection accuracy.",
                )
            elif framework == "AdaStop" and entry["native_alarm_decisions"] is not None:
                entry.update(
                    decision_unit="final sequential controller comparison",
                    observed_outcome=f"{true:,}/{true + false:,} final Boolean alarm outputs; sequential interim records are not extra final decisions.",
                    status="observed_native_alarms",
                    scope="Score-distribution comparisons. Identical-law control agreement is limited evidence; no general native recall/accuracy claim.",
                )
            elif framework == "F-Oracle" and entry["native_alarm_decisions"] is not None:
                entry.update(
                    decision_unit="learning-program reward-policy trial-set verdict",
                    observed_outcome=f"{true:,}/{true + false:,} recorded trial-set alarm outputs; constituent learning trials are separate.",
                    status="observed_native_alarms",
                    scope="Learning-trend/reward-policy verdicts, not common game-loss FR or independently validated fault accuracy.",
                )
            elif framework == "FS":
                entry["scope"] = "Generic problem-property suite only; tabular TD/BDL conformance is not established for this neural MuZero subject. Passing suites can coexist with lost games."
            elif framework == "SBF":
                entry["scope"] = "Boundary/policy-versus-bounded-reference observations. The scripted winning reference is not the MuZero policy; do not pool its outcomes into policy FR."
            elif framework == "NR-RL":
                entry["scope"] = "Unattacked/observation-attack robustness pairs have separately recorded role outcomes. Observation records are not Boolean fault alarms."
            elif framework == "RLMutation":
                entry["status"] = "inconclusive_population_results" if any("inconclusive" in k for k in statuses) else "recorded_native_observations"
                entry["scope"] = "Training-mutant populations, power gates and higher-order selection retain their own units. Inconclusive/absent retained constituents are not zero mutation effectiveness."
            elif framework == "AlphaTest":
                entry["scope"] = "Calibration, continuation trials and frontier status remain distinct. Derived original/mutant evaluations are not a clean frozen-policy performance estimate."
        panel.append(entry)

    by_framework = {r["framework"]: r for r in panel}
    native = amendments.get("native_closure", {})
    mdp = native.get("mdpmorph")
    if mdp:
        pairs, violations = _integer(mdp.get("pairs")), _integer(mdp.get("pair_violations"))
        if pairs is None or violations is None or violations > pairs:
            raise ValueError("Invalid MDPMorph saved pair counts")
        by_framework["MDPMorph"].update(
            decision_unit="coupled same-state/full-random-tape MR4/MR5 pair",
            observed_outcome=f"{violations:,}/{pairs:,} recorded pair violations.",
            status=mdp.get("status", "recorded_subset_outcomes"),
            scope=mdp.get("interpretation", "Evaluated relation subset only; not full-method accuracy."),
            source="protocol/reporting_amendments.json:native_closure.mdpmorph; " + mdp.get("source_member", "saved MDPMorph closure"),
            evidence_version="later_native_verification_authoritative_for_subset",
            native_alarm_count=None, native_alarm_decisions=None,
            recorded_pair_violations=violations, recorded_pairs=pairs,
            recorded_status_counts={},
        )
    cusum = native.get("cusum")
    if cusum:
        datasets, fits, decisions = (_integer(cusum.get(k)) for k in ("datasets", "fits", "valid_native_decisions"))
        if None in (datasets, fits, decisions) or decisions > datasets:
            raise ValueError("Invalid CUSUM saved feasibility counts")
        fit_reasons = _counts(cusum.get("fit_reasons"))
        by_framework["CUSUM-RL"].update(
            decision_unit="chronological dataset with declared fit/split prerequisites",
            observed_outcome=f"{decisions:,}/{datasets:,} datasets with a valid native decision; {fits:,} attempted fits.",
            status=cusum.get("status", "inconclusive_native_procedure"),
            scope=cusum.get("interpretation", "Unavailable native decision is not a negative alarm."),
            source="protocol/reporting_amendments.json:native_closure.cusum; " + cusum.get("source_member", "saved CUSUM closure"),
            evidence_version="later_native_feasibility_verification",
            native_alarm_count=cusum.get("native_alarm_count"), native_alarm_decisions=decisions,
            fit_reason_counts=fit_reasons, recorded_status_counts={},
        )
    mu = amendments.get("muprl")
    if mu:
        pairs, alarms, retained = (_integer(mu.get(k)) for k in ("calibration_pairs", "native_calibration_alarms", "retained_configurations"))
        configs = mu.get("configurations", [])
        if None in (pairs, alarms, retained) or alarms > pairs or retained > len(configs):
            raise ValueError("Invalid muPRL saved calibration/filter counts")
        by_framework["μPRL"].update(
            decision_unit="matched calibration pair; separately, mutant-configuration filter",
            observed_outcome=f"{alarms:,}/{pairs:,} calibration alarm outputs; {retained:,}/{len(configs):,} configurations retained. Downstream generator adequacy is not measured." if mu.get("generator_effectiveness_measured") is False else f"{alarms:,}/{pairs:,} calibration alarm outputs; {retained:,}/{len(configs):,} configurations retained. See the supplied generator evidence separately.",
            status="calibration_measured_generator_unmeasured" if mu.get("generator_effectiveness_measured") is False else mu.get("status", "recorded_calibration"),
            scope=mu.get("interpretation", "Calibration/filtering and generator adequacy are separate measurements."),
            source="protocol/reporting_amendments.json:muprl; " + mu.get("source_member", "saved muPRL closure"),
            evidence_version="later_saved_evidence_retry_authoritative_for_calibration",
            native_alarm_count=alarms, native_alarm_decisions=pairs,
            recorded_status_counts={},
        )
    starla = amendments.get("starla")
    if starla:
        runs = starla.get("per_run", [])
        games = [_integer(r.get("common_fr_eligible_games")) for r in runs]
        if any(v is None for v in games):
            raise ValueError("Invalid STARLA-v2 saved game counts")
        by_framework["STARLA"].update(
            decision_unit="selector-v2 complete tester run and primary-game observation",
            observed_outcome=f"{len(runs):,} saved completed runs; {sum(games):,} eligible primary games. Common losses/illegal actions are reported in S3.",
            status="recorded_selector_v2_task_outcomes",
            scope="Corrected selector-v2 replaces original STARLA observations; cohorts are not pooled. Task failures do not establish classifier usefulness or a calibrated native binary alarm.",
            source="tables/STARLA_v2_repetitions.csv; protocol/reporting_amendments.json:starla",
            evidence_version="STARLA_selector_v2",
            native_alarm_count=None, native_alarm_decisions=None,
            recorded_status_counts={},
        )
    return panel


def build_availability(data: dict, tables: list[dict], amendments: dict, base_extra: dict | None = None) -> dict:
    """Describe current missingness and native outputs without changing inputs.

    ``base_extra`` is reserved for already decoded audit evidence; none is needed
    for the implemented counts. No optional source is treated as newly verified.
    The result's ``common_cell_classification`` is the context needed to classify
    F3/symptom cells without guessing allocation from a framework's name.
    """
    del base_extra
    counts = Counter()
    affected = defaultdict(set)
    descriptions = {}
    cells = []
    common = data.get("common", [])
    common_by_key = {(r.get("framework"), r.get("condition")): r for r in common}

    def add(artifact, metric, category, code, count=1, *, unit="cells", framework=None, description="", source=""):
        if _integer(count) is None:
            raise ValueError("Invalid availability count")
        key = (artifact, metric, category, code, unit, source)
        counts[key] += count
        descriptions[key] = description
        if framework:
            affected[key].add(framework)

    def classification(row, value_key, *, use_common=True):
        if _number(row.get(value_key)) is not None:
            return {"code": "", "reason_category": "observed_zero" if _number(row[value_key]) == 0 else "available"}
        fw, cond = row.get("framework"), row.get("condition")
        base = common_by_key.get((fw, cond), {}) if use_common else {}
        if base and _number(base.get("mean_fr")) is None:
            return classify_missing(fw, cond, base.get("metric_status"), base.get("reason"), jobs=base.get("selected_jobs"))
        return classify_missing(fw, cond, row.get("metric_status", row.get("status")), row.get("reason"), jobs=base.get("selected_jobs"))

    def one_cell(artifact, metric, row, result, source, *, row_label=None):
        add(artifact, metric, result["reason_category"], result["code"], framework=row.get("framework"), source=source)
        cells.append({"artifact": artifact, "row": row_label or row.get("condition"), "column": row.get("framework"), **result})

    common_classifications = []
    for row in common:
        result = classification(row, "mean_fr")
        for artifact in ("F1", "S3"):
            one_cell(artifact, "common_failure_fraction", row, result, "tables/S3.csv")
        common_classifications.append({"framework": row.get("framework"), "condition": row.get("condition"), "selected_jobs": row.get("selected_jobs"), **result})
        ci = result
        if _number(row.get("mean_fr")) is not None:
            ci = ({"code": "", "reason_category": "available"} if _number(row.get("ci_lower")) is not None and _number(row.get("ci_upper")) is not None
                  else {"code": "UD", "reason_category": "interval_not_computed_or_supplied"})
        one_cell("S3", "confidence_interval", row, ci, "tables/S3.csv")

    for row in data.get("matched_summary", []):
        if (_integer(row.get("eligible_runs")) or 0) > 0 and _integer(row.get("runs_with_induced")) is not None:
            result = {"code": "", "reason_category": "observed_zero" if row["runs_with_induced"] == 0 else "available"}
        else:
            result = classification({**row, "unavailable_value": None}, "unavailable_value")
        for artifact in ("F3", "S4"):
            one_cell(artifact, "matched_run_exposure", row, result, "tables/S4.csv")

    plotted_symptoms = {"loss", "immediate_blunder", "missed_immediate_block", "missed_immediate_win"}
    for row in data.get("symptoms", []):
        result = classification(row, "rate")
        one_cell("S17", "failure_symptom_fraction", row, result, "tables/S17.csv", row_label=f"{row.get('condition')}/{row.get('symptom')}")
        if row.get("symptom") in plotted_symptoms:
            if row.get("condition") in CONDITIONS[2:]:
                one_cell("SF1", "failure_symptom_fraction", row, result, "tables/S17.csv", row_label=f"{row.get('condition')}/{row.get('symptom')}")
            elif row.get("condition") == "clean":
                one_cell("SF4", "failure_symptom_fraction", row, result, "tables/S17.csv", row_label=f"clean/{row.get('symptom')}")

    for row in _rows(tables, "S16"):
        result = classification(row, "mean_prefix_fr")
        if result["code"] == "UD" and _integer(row.get("prefix_reached")) == 0:
            base = common_by_key.get((row.get("framework"), row.get("condition")), {})
            if _number(base.get("mean_fr")) is not None:
                result = {"code": "NE", "reason_category": "executed_prefix_not_reached"}
        one_cell("S16", "prefix_failure_fraction", row, result, "tables/S16.csv", row_label=f"{row.get('condition')}/{row.get('prefix_N')}")

    for row in data.get("timing_coverage", []):
        jobs, complete = _integer(row.get("jobs")), _integer(row.get("complete_timers"))
        if jobs == 0:
            result = {"code": "NE", "reason_category": "no_recorded_auxiliary_jobs" if row.get("cohort") == "auxiliary" else "no_recorded_jobs"}
        elif jobs is not None and complete is not None:
            result = {"code": "", "reason_category": "observed_zero" if complete == 0 else "available"}
        else:
            result = {"code": "UD", "reason_category": "full_timer_coverage_not_certified"}
        for artifact in ("SF3", "S14_timing_coverage"):
            one_cell(artifact, "complete_timer_coverage", row, result, "tables/S14_timing_coverage.csv", row_label=row.get("cohort"))

    for row in data.get("ttf_summary", []):
        fw = row.get("framework")
        for field, category, code in (("event_observed", "event_observed", ""), ("right_censored", "right_censored", ""), ("unavailable", "no_eligible_common_event_endpoint", "OUT")):
            count = _integer(row.get(field))
            if count is not None:
                add("S13", "common_event_status", category, code, count, unit="jobs", framework=fw, source="tables/S13.csv")
        for field, category, code in (("timed_events", "elapsed_event_clock_available", ""), ("clock_missing_on_event", "elapsed_event_clock_unavailable", "UD")):
            count = _integer(row.get(field))
            if count is not None:
                add("S13", "elapsed_clock_on_observed_event", category, code, count, unit="jobs", framework=fw, source="tables/S13.csv")

    for row in _rows(tables, "S7"):
        status = str(row.get("accuracy_status", "unavailable"))
        category = "native_reference_validation_unverified" if status == "unverified" else "native_reference_accuracy_unavailable" if status == "unavailable" else "native_reference_status_" + status
        add("S7", "independently_validated_native_accuracy", category, "UD" if status in {"unverified", "unavailable"} else "", framework=row.get("framework"), source="tables/S7.csv")

    native_panel = _native_panel(data, tables, amendments)
    native = amendments.get("native_closure", {})
    if native.get("cusum"):
        c = native["cusum"]
        n, valid = _integer(c.get("datasets")), _integer(c.get("valid_native_decisions"))
        if n is not None and valid is not None:
            add("Native_CUSUM", "dataset_decision_availability", "inconclusive_fit_prerequisites", "INC", n - valid, unit="datasets", framework="CUSUM-RL", source="protocol/reporting_amendments.json:native_closure.cusum")
    if amendments.get("muprl", {}).get("generator_effectiveness_measured") is False:
        add("Native_muPRL", "generator_adequacy", "downstream_generator_not_measured", "UD", unit="configured pipelines", framework="μPRL", source="protocol/reporting_amendments.json:muprl")

    common_frameworks = {r.get("framework") for r in common if _number(r.get("mean_fr")) is not None}
    excluded = [f for f in ORDER if f not in common_frameworks]
    role_rows = [r for r in data.get("native_roles", []) if r.get("framework") in excluded and (_integer(r.get("verified_executions")) or 0) > 0]
    with_roles = [f for f in excluded if any(r.get("framework") == f for r in role_rows)]
    role_coverage = {
        "outside_common_framework_count": len(excluded),
        "outside_common_frameworks": excluded,
        "frameworks_with_separate_game_role_observations": with_roles,
        "frameworks_with_separate_game_role_observations_count": len(with_roles),
        "frameworks_without_supplied_game_role_rows": [f for f in excluded if f not in with_roles],
        "role_condition_groups": len(role_rows),
        "any_observed_role_failure": any((_integer(r.get("observable_failures")) or 0) > 0 for r in role_rows),
        "source": "tables/S3_native_roles.csv (original role-specific evidence)",
        "scope": "Outside the common assay does not mean no observed failures. Role-conditioned game fractions remain descriptive; no pooling with common-run FR or native-alarm accuracy. Original STARLA role rows are superseded, not used here.",
    }
    inventory = []
    for key, count in counts.items():
        artifact, metric, category, code, unit, source = key
        inventory.append({"artifact": artifact, "metric": metric, "reason_category": category, "code": code, "count": count, "unit": unit, "frameworks": [f for f in ORDER if f in affected[key]], "description": descriptions[key], "source": source})
    return {
        "schema": SCHEMA,
        "inventory": inventory,
        "figure_cells": cells,
        "common_cell_classification": common_classifications,
        "legend": LEGEND,
        "native_panel": native_panel,
        "native_role_coverage": role_coverage,
        "scope": {
            "source_data_modified": False, "experiments_executed": False,
            "statistics_recomputed_by_this_module": False,
            "counting_rule": "Per artifact and metric. Repeated table/figure views are not independent observations and must not be totalled together.",
            "version_rule": "Original unchanged methods retain their actual saved records. STARLA-v2, MDPMorph/CUSUM verification and muPRL retry use their supplied authoritative amendments without pooling versions.",
            "accuracy_rule": "Observed outcomes, valid zero, inconclusive decisions and unmeasured native accuracy remain different quantities.",
        },
    }
