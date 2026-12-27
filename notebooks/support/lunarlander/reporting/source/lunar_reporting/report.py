"""Build the LunarLander publication contribution from current unit products."""
from __future__ import annotations

import importlib.metadata
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

from .core import schema
from .core.io import atomic_bytes, read_bytes, read_json, sha256, utc_now, write_csv, write_json
from .events import COMMON_FRAMEWORKS
from .metrics import finite
from .native_assets import collect_native_asset_metadata
from .native_review import review_native
from .render import FRAMEWORK_ORDER, TABLE_TITLES, FIGURE_TITLES, render_report
from .statistics import analyze_metrics


def _flatten(value, prefix=""):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from _flatten(child, prefix + "." + key if prefix else key)
    else:
        yield {"setting": prefix, "value": value, "source": "current frozen manifest"}


def _pool(rows, keys, numerator="numerator", denominator="denominator"):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(k) for k in keys)].append(row)
    result = []
    for key, selected in sorted(groups.items(), key=lambda x: repr(x[0])):
        known = [r for r in selected if finite(r.get(numerator)) and finite(r.get(denominator)) and r[denominator] > 0]
        n, d = sum(r[numerator] for r in known), sum(r[denominator] for r in known)
        result.append({**dict(zip(keys, key)), "numerator": n if d else None, "denominator": d,
                       "fraction": n/d if d else None, "source_rows": len(selected), "known_source_rows": len(known),
                       "status": "computed" if d else "unavailable",
                       "scope": "pooled descriptive counts; no episode-level independent-sample inference"})
    return result


def measurement_rules():
    return [
        {"endpoint": "Common task failure", "definition": "crash OR out_of_bounds", "denominator": "known eligible full-reset primary-subject episodes", "limit": "horizon and return<50 are not substituted physical failures"},
        {"endpoint": "Common framework cohort", "definition": ", ".join(sorted(COMMON_FRAMEWORKS)), "denominator": "framework-specific eligible episode counts", "limit": "Other native, intervention and training cohorts stay separate"},
        {"endpoint": "Execution completion", "definition": "saved current head complete flag", "denominator": "830 planned primary units", "limit": "Completion does not certify native validity"},
        {"endpoint": "Common-endpoint completion amendment", "definition": "complete primary procedure may contribute despite pending independent validation", "denominator": "known complete primary-endpoint runs", "limit": "frozen head-complete sensitivity retained; no experiment changed"},
        {"endpoint": "Cross-framework inference", "definition": "Mann-Whitney U plus Holm for all eligible pairs in each declared family; Kruskal-Wallis omnibus", "denominator": "10 distinct comparable tester runs per framework", "limit": "equal repetition numbers do not establish pairing; tests are conditional on shared subject/assets"},
        {"endpoint": "Uncertainty", "definition": "2000-resample percentile bootstrap of run means; run SD", "denominator": "independent tester-run values; at least two", "limit": "few-run intervals descriptive; no training-population generalization"},
        {"endpoint": "Matched task effect", "definition": "fault fails and exact matched clean run passes", "denominator": "verified within-case matched pairs", "limit": "behavioral exposure, not native detector recall; adaptive pairs not independent replicates"},
        {"endpoint": "Native validity", "definition": "claim-specific prerequisites and aligned reference evidence", "denominator": "conclusive native decision units after shared-asset/sequential-look handling", "limit": "clean/sham labels alone do not establish an independent negative"},
        {"endpoint": "First task failure", "definition": "first eligible failure located in all physical method attempts", "denominator": "verified chronological physical follow-up", "limit": "unknown earlier attempts make exact TTF unresolved"},
        {"endpoint": "Censoring", "definition": "no failure by known complete follow-up boundary", "denominator": "complete known eligible follow-up", "limit": "interrupted/inapplicable follow-up is not a zero-time censored observation"},
        {"endpoint": "Cost", "definition": "parent invocation and child execution/native-training views", "denominator": "measured timer coverage and unique training identities", "limit": "do not add overlapping timers; unknown or lost work is not zero"},
        {"endpoint": "Failure diversity", "definition": "observable crash/out-of-bounds labels and declared behavioral groups", "denominator": "eligible episodes/runs with available fields", "limit": "not distinct root causes; labels may overlap"},
        {"endpoint": "Budget sensitivity", "definition": "saved physical prefixes at 300 and 500", "denominator": "actual reached prefix of same frozen run", "limit": "not a separately configured 300-budget method or independent run"},
        {"endpoint": "APFD / APFD-time", "definition": "requires fixed independently justified fault catalogue and ordered test-fault mapping", "denominator": "not supplied", "limit": "unavailable; failure rate is not APFD"},
        {"endpoint": "Combined configuration analysis", "definition": "requires compatible completed per-configuration contributions", "denominator": "only LunarLander is handled here", "limit": "deferred; no combined seven-configuration Results/Discussion"},
    ]


def reporting_gaps():
    return [
        {"item": "Independent native-target ground truth", "status": "not_supplied", "effect": "No generic native precision/recall/FPR is certified; construction controls are labelled separately"},
        {"item": "Historical base training", "status": "not_verified", "effect": "Subject is reconstructed_declared; saved training-step counter is not a verified training history"},
        {"item": "Checkpoint/model bytes", "status": "not_opened_by_reporting", "effect": "Metadata and routes can bind claims, but do not certify model file availability or binary replication"},
        {"item": "APFD / APFD-time", "status": "unsupported_input", "effect": "No fixed fault catalogue and ordered test-fault matrix"},
        {"item": "Causal architecture comparison", "status": "out_of_scope", "effect": "Agent, task and architecture vary together across the wider study"},
        {"item": "Independent model-free comparison", "status": "not_run", "effect": "No new model-free experiment is added"},
        {"item": "Full original reviewer/manuscript reconciliation", "status": "source_documents_not_supplied_in_this_handoff", "effect": "No fabricated line-by-line response to unseen reviews"},
        {"item": "Combined root integration", "status": "not_verified", "effect": "Standalone adapter is tested; existing Taxi-only dispatcher/verifier is not silently enabled or altered"},
        {"item": "Full replication archive", "status": "incomplete_model_and_environment_assets", "effect": "A source/report archive plus Drive pointers is not the full experimental archive"},
        {"item": "LaTeX compilation", "status": "not_required_for_ReportLab_PDF", "effect": "PDF tablebooks are generated directly; TeX fragments are exported but not claimed to have compiled"},
    ]


def _figure_specs(metrics, matched, fault_stages, failure_types):
    specs = {}
    conditions = list(schema.CONDITIONS)
    cells = []
    for fw, condition in itertools.product(FRAMEWORK_ORDER, conditions):
        runs = [r for r in metrics if r["framework"] == fw and r["condition"] == condition and r["comparable_run"] and finite(r["failure_rate"])]
        value = sum(r["failure_rate"] for r in runs)/len(runs) if runs else None
        cells.append({"framework": fw, "column": condition, "value": value,
            "status": "computed" if runs else "inapplicable" if fw not in COMMON_FRAMEWORKS else "unavailable",
            "n_runs": len(runs), "reason": "Mean of available comparable primary-endpoint runs; inference additionally requires ten" if runs else "No eligible complete common-endpoint runs",
            "source": "numerical/run_metrics.csv", "aggregation": "unweighted mean of run failure fractions"})
    specs["F1"] = {"columns": conditions, "cells": cells, "value_kind": "percent", "vmin": 0, "vmax": 1,
                   "note": "Comparable primary-endpoint runs only. Run counts are in the CSV. Native cohorts are not ranked here."}
    stages = _pool(fault_stages, ("condition", "stage"))
    specs["F2"] = {"row_key": "condition", "rows": conditions,
        "columns": ["injection_recorded", "component_exercised", "local_value_changed", "altered_latent_consumed"],
        "cells": [{"condition": r["condition"], "column": r["stage"], "value": r["fraction"],
                   "numerator": r["numerator"], "denominator": r["denominator"] if r["denominator"] else None,
                   "status": r["status"], "source": "numerical/fault_stages.csv"} for r in stages],
        "value_kind": "percent", "vmin": 0, "vmax": 1,
        "note": "Condition-record, component-read, local-change and latent-consumption probes have separate denominators. Planner-discount local change is a recorded configuration change, not a tensor-change probe. Not a nested funnel."}
    fault_conditions = conditions[1:]
    cells = []
    for fw, condition in itertools.product(FRAMEWORK_ORDER, fault_conditions):
        runs = [r for r in matched if r["framework"] == fw and r["condition"] == condition and
                r.get("comparison_stratum") == "ordinary_task" and finite(r.get("induced_failure_rate"))]
        value = sum(r["induced_failure_rate"] for r in runs)/len(runs) if runs else None
        cells.append({"framework": fw, "column": condition, "value": value,
            "status": "computed" if runs else "unavailable", "n_runs": len(runs),
            "source": "numerical/matched_run_effects.csv",
            "reason": "Within-run verified matched pairs; not native recall",
            "aggregation": "unweighted mean of available run-specific matched newly-failing fractions"})
    specs["F3"] = {"columns": fault_conditions, "cells": cells, "value_kind": "percent", "vmin": 0, "vmax": 1,
                   "note": "Ordinary-task matched pairs only. Partial pairing and uncertainty remain explicit in S4 and the data."}
    ordinary = [r for r in failure_types if r.get("cohort") == "common_full_reset"]
    types = _pool(ordinary, ("framework", "condition", "outcome_type"))
    def type_figure(conds, kinds, note):
        columns = [c + " / " + k for c in conds for k in kinds]
        data = [{"framework": r["framework"], "column": r["condition"] + " / " + r["outcome_type"],
                 "value": r["fraction"], "status": r["status"], "numerator": r["numerator"],
                 "denominator": r["denominator"] if r["denominator"] else None,
                 "source": "numerical/failure_types.csv"} for r in types if r["condition"] in conds and r["outcome_type"] in kinds]
        return {"columns": columns, "cells": data, "value_kind": "percent", "vmin": 0, "vmax": 1, "note": note}
    specs["SF1"] = type_figure(conditions[2:], ["crash", "out_of_bounds"],
                              "All four injected conditions retained. Pooled descriptive episode fractions; observable labels may overlap.")
    specs["SF4"] = type_figure(["clean", "sham"], ["crash", "out_of_bounds", "timeout", "landing_success"],
                              "Baseline common cohort. Timeout is a separate outcome, not a physical failure. Other cohorts remain in S17.")
    ttf_states = ["observed_event", "right_censored_at_known_followup",
                  "first_observed_failure_earlier_outcomes_unresolved",
                  "incomplete_or_interrupted_followup", "unavailable_no_eligible_followup"]
    ttf_cells = []
    for fw, state in itertools.product(FRAMEWORK_ORDER, ttf_states):
        runs = [r for r in metrics if r["framework"] == fw and r["condition"] in conditions]
        eligible_family = fw in COMMON_FRAMEWORKS
        count = sum(r["ttf_status"] == state for r in runs) if runs and eligible_family else None
        ttf_cells.append({"framework": fw, "column": state, "value": count,
            "status": "computed" if count is not None else "unavailable" if eligible_family else "inapplicable",
            "source": "numerical/run_metrics.csv"})
    specs["SF2"] = {"columns": ttf_states, "cells": ttf_cells, "value_kind": "count", "vmin": 0,
                    "note": "Counts of run observation states. No artificial zero-time censoring or pooled survival inference."}
    clock_fields = ["invocation_recorded", "invocation_complete", "episode_timing_complete", "single_recorded_hardware"]
    clock_cells = []
    for fw in FRAMEWORK_ORDER:
        runs = [r for r in metrics if r["framework"] == fw]
        values = [sum(r["invocation_count"] > 0 for r in runs),
                  sum(r["invocation_timing_complete"] for r in runs),
                  sum(r["episode_timing_complete"] for r in runs),
                  sum(r["hardware_compatible_within_run"] for r in runs)]
        for key, n in zip(clock_fields, values):
            clock_cells.append({"framework": fw, "column": key, "value": n/len(runs) if runs else None,
                "numerator": n if runs else None, "denominator": len(runs) or None,
                "status": "computed" if runs else "unavailable", "source": "numerical/run_metrics.csv"})
    specs["SF3"] = {"columns": clock_fields, "cells": clock_cells, "value_kind": "percent", "vmin": 0, "vmax": 1,
                    "note": "Measurement coverage, not a speed ranking. A hardware identity within a run does not establish comparability across runs."}
    # Renderer never transforms data: explicitly convert fractions to percent.
    for spec in specs.values():
        if spec.get("value_kind") == "percent":
            for cell in spec["cells"]:
                if cell["value"] is not None:
                    cell["value"] *= 100.0
                    cell["display_transformation"] = "100 × source fraction"
            spec["vmax"] = 100
        spec["column_labels"] = {column: column.replace("_", " ") for column in spec["columns"]}
    return specs


def _mdp_summary(decisions):
    selected = [r for r in decisions if r["framework"] == "MDPMorph"]
    grouped = defaultdict(list)
    for row in selected:
        grouped[(row["condition"], row.get("relation"), row["tester_rep"])].append(row)
    return [{"condition": c, "relation": relation, "tester_rep": rep, "decision_records": len(rows),
             "alarm_records": sum(r.get("native_alarm") is True for r in rows),
             "no_alarm_records": sum(r.get("native_alarm") is False for r in rows),
             "unresolved_alarm_records": sum(type(r.get("native_alarm")) is not bool for r in rows),
             "scope": "seeded repeatability, not task correctness or detection of every injected component fault"}
            for (c, relation, rep), rows in sorted(grouped.items(), key=lambda x: repr(x[0]))]


def _gmbt_summary(products):
    rows = []
    for product in products:
        if product["unit"]["framework"] != "GMBT":
            continue
        summary = product["primary_head"].get("summary") or {}
        norms = summary.get("novelty_gradient_norms")
        values = [x for x in norms if finite(x)] if isinstance(norms, list) else []
        rows.append({**product["unit"], "variant": summary.get("variant"),
            "gradient_norm_records": len(values) if isinstance(norms, list) else None,
            "positive_gradient_norm_records": sum(x > 0 for x in values) if values else None,
            "gradient_norm_min": min(values) if values else None, "gradient_norm_max": max(values) if values else None,
            "generated_cases": summary.get("generated_cases"),
            "pending_untuned_generated_paths": summary.get("pending_untuned_generated_paths"),
            "guidance_is_study_estimator": summary.get("guidance_is_study_estimator"),
            "input_transform": summary.get("input_transform"),
            "scope": "saved tuning diagnostics and audited code; positive norm is not proof of causal outcome improvement",
            "source_head_payload_sha256": product["primary_head"]["payload_sha256"]})
    return rows


def _coverage_summary(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["framework"], row["condition"])].append(row)
    return [{"framework": fw, "condition": condition, "planned_units": len(group),
             "head_complete": sum(r["head_complete"] for r in group),
             "primary_complete": sum(r["primary_endpoint_complete"] for r in group),
             "physical_attempts": sum(r["physical_attempts"] for r in group),
             "committed_episodes": sum(r["committed_episodes"] for r in group),
             "unresolved_attempts": sum(r["unresolved_physical_attempts"] for r in group),
             "status_counts": dict(Counter(r["saved_summary_status"] for r in group))}
            for (fw, condition), group in sorted(grouped.items())]


def _prefix_summary(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["framework"], row["condition"], row["prefix"])].append(row)
    result = []
    for (fw, condition, prefix), group in sorted(grouped.items()):
        selected = [r for r in group if r["prefix_reached"] and finite(r.get("failure_rate"))]
        result.append({"framework": fw, "condition": condition, "prefix": prefix,
            "runs_reached_with_known_endpoint": len(selected), "planned_runs": len(group),
            "mean_failure_rate": sum(r["failure_rate"] for r in selected)/len(selected) if selected else None,
            "known_eligible_episodes": sum(r["common_eligible_episodes"] for r in selected),
            "status": "descriptive_saved_prefix" if selected else "unavailable",
            "limit": "same frozen 500-cap method; not an independent 300-cap experiment"})
    return result


def _native_assessment(products, decisions, summaries):
    from .native_assessment import assess_native_products
    return assess_native_products(products)


def build_report(output_root, plan, analysis_id):
    output = Path(output_root)
    products = []
    for unit in plan["units"]:
        name = unit["unit_id"]
        receipt = read_json(output / "unit_products", name + ".receipt.json")
        raw = read_bytes(output / "unit_products", name + ".json.gz")
        if receipt["analysis_id"] != analysis_id or receipt["sha256"] != sha256(raw):
            raise ValueError("Report input product identity/checksum mismatch")
        product = schema.decode_json_bytes(raw)
        if product.get("analysis_id") != analysis_id or product["unit"] != unit:
            raise ValueError("Report input unit differs")
        products.append(product)
    return build_report_from_products(output, plan, analysis_id, products)


def build_report_from_products(output, plan, analysis_id, products):
    """Separate data-to-report function, also exercised with labelled test fixtures."""
    output = Path(output)
    publication = output / "publication"
    numerical = publication / "numerical"
    numerical.mkdir(parents=True, exist_ok=True)
    manifest = plan["manifest"]
    metrics = [p["metrics"] for p in products]
    coverage = [p["coverage"] for p in products]
    def combined(key):
        return [r for p in products for r in p.get(key, [])]
    matched, stages, types = combined("matched"), combined("fault_stages"), combined("failure_types")
    decisions, summary_records = combined("native_decisions"), combined("native_summary_records")
    native_input = {"records": summary_records, "validity_established": False,
        "deduplicated_for_inference": False, "note": "Current-head summary records; exact raw-event agreement is recorded separately"}
    native_review = review_native(native_input, schema.digest(native_input))
    native_assessment = _native_assessment(products, decisions, summary_records)
    from .native_statistics_review import review_native_statistics
    native_statistics = review_native_statistics(summary_records, coverage)
    native_assets = collect_native_asset_metadata(plan["targeted"])
    resolved_native_costs = [row for row in native_assets["assets"]
        if row.get("cost_resolved_for_captured_metadata") is True
        and finite(row.get("recorded_spent_seconds_lower_bound"))]
    native_cost_lower_bound = (native_assets["recorded_spent_seconds_lower_bound_resolved_subtotal"]
                               if resolved_native_costs else None)
    statistics = analyze_metrics(metrics, manifest["scientific_config"]["analysis"])
    implementation = read_json(Path(__file__).parent / "assets", "FRAMEWORK_IMPLEMENTATION.json")
    fidelity = implementation["frameworks"] if isinstance(implementation, dict) else implementation
    stage_summary = _pool(stages, ("condition", "stage"))
    data_tables = {"run_metrics": metrics, "execution_coverage": coverage,
        "matched_run_effects": matched, "fault_stages": stages, "fault_stage_summary": stage_summary,
        "failure_types": types, "native_decisions": decisions,
        "native_population_outcomes": native_review["native_populations"],
        "cost_invocations": combined("cost_invocations"), "budget_prefixes": combined("prefixes"),
        "gmbt_guidance": _gmbt_summary(products), "mdpmorph_decision_summary": _mdp_summary(decisions),
        "native_unique_training_costs": native_assets["assets"],
        "native_recovery_receipts": native_assets["receipts"], "shared_calibration_costs": native_assets["shared_calibrations"],
        "native_summary_event_bindings": [{k: r.get(k) for k in ("unit_id", "framework", "condition", "tester_rep",
            "record_category", "record_index", "identical_current_decision_event_count", "source_head_payload_sha256")} for r in summary_records],
        "native_statistics_verification": native_statistics["verification_rows"],
        "native_population_multiplicity": native_statistics["multiplicity"],
    }
    for key in ("aggregates", "pairwise", "omnibus", "efficiency", "correlations", "gaps"):
        data_tables["statistics_" + key] = statistics.get(key, [])
    for key, value in native_assessment.items():
        if isinstance(value, list) and all(isinstance(r, dict) for r in value):
            data_tables["native_assessment_" + key] = value
    # Never round the numerical source tables.
    for name, rows in data_tables.items():
        write_csv(numerical / (name + ".csv"), rows)
        write_json(numerical / (name + ".json.gz"), rows, compressed=True)
    write_json(numerical / "native_summary_review.json", native_review)
    write_json(numerical / "native_claim_assessment.json", native_assessment)
    write_json(numerical / "native_asset_cost_review.json", native_assets)
    write_json(numerical / "statistical_analysis.json", statistics)
    write_json(numerical / "native_statistical_verification.json", native_statistics)
    write_json(numerical / "frozen_manifest.json", manifest)
    write_json(numerical / "saved_report_freshness.json", plan["saved_report_bindings"])
    fw_scope = []
    for fw in FRAMEWORK_ORDER:
        unit_rows = [r for r in coverage if r["framework"] == fw]
        run_rows = [r for r in metrics if r["framework"] == fw]
        fw_scope.append({"framework": fw, "planned_units": len(unit_rows),
            "head_complete_units": sum(r["head_complete"] for r in unit_rows),
            "primary_endpoint_complete_units": sum(r["primary_endpoint_complete"] for r in unit_rows),
            "saved_status_counts": dict(Counter(r["saved_summary_status"] for r in unit_rows)),
            "common_endpoint": "eligible_subject_to_run_checks" if fw in COMMON_FRAMEWORKS else "separate_native_or_intervention_cohort",
            "comparable_common_runs": sum(r["comparable_run"] for r in run_rows),
            "native_decision_records": sum(r["framework"] == fw for r in decisions),
            "native_validity": "claim_specific; not inferred from completion",
            "source": "current verified unit products"})
    t1 = [
        {"item": "Reporting identity", "value": schema.REPORTING_ID, "scope": "MuZero–LunarLander only"},
        {"item": "Campaign", "value": manifest["study_id"], "scope": "current frozen identity"},
        {"item": "Subject", "value": manifest["subject_id"], "scope": "one reused checkpoint; reconstructed_declared"},
        {"item": "Verified primary units", "value": len(products), "scope": "event-read coverage, not native validity"},
        {"item": "Saved head-complete units", "value": sum(r["head_complete"] for r in coverage), "scope": "completed primary and required validation stages"},
        {"item": "Primary procedure complete units", "value": sum(r["primary_endpoint_complete"] for r in coverage), "scope": "independent matched-validation status remains separate"},
        {"item": "Historical reports", "value": "not reused for current numerical values", "scope": "available historical report bindings are separately recorded in saved_report_freshness.json"},
    ]
    environment = [{"setting": "reporting." + name, "value": importlib.metadata.version(name), "source": "reporting runtime, not evaluated experiment"}
                   for name in ("numpy", "scipy", "matplotlib", "reportlab")]
    native_rows = native_assessment.get("framework_summary", native_assessment.get("summary", []))
    if not isinstance(native_rows, list) or not native_rows:
        native_rows = native_review["framework_summary"]
    references = native_assessment.get("reference_crosstabs", native_assessment.get("operational_controls", []))
    if not references:
        references = [{"framework": fw, "status": "unavailable_independent_truth", "false_positive_rate": None,
                       "recall": None, "reason": "No aligned independent native-target reference; operational controls, if resolved, are separately scoped"}
                      for fw in FRAMEWORK_ORDER]
    gaps = reporting_gaps()
    cost_gaps = [{**r["unit"], "item": "run_timing", "status": "incomplete_or_incompatible",
                  "invocation_timing_complete": r["metrics"]["invocation_timing_complete"],
                  "hardware_ids": r["metrics"]["hardware_ids"],
                  "reason": "Clock coverage or within-run hardware identity is incomplete"}
                 for r in products if not r["metrics"]["invocation_timing_complete"] or not r["metrics"]["hardware_compatible_within_run"]]
    cost_gaps += [{"item": "native_asset_metadata", "status": "unresolved", **r} for r in native_assets["gaps"] + native_assets["conflicts"]]
    if not native_assets["assets"]:
        cost_gaps.append({"item": "native_asset_metadata", "status": "unavailable",
            "reason": "No native training asset metadata was captured in the selected root; absence is not zero training cost"})
    cost_gaps += [{"item": "historical_training_and_billed_compute", "status": "unavailable",
                  "reason": "Captured receipts do not establish pre-campaign training, hidden lost work or billed compute"}]
    rules = measurement_rules()
    native_cost_table = [{"view": "native_training_lower_bound", "group": r["category"],
        "condition": "native_learning", "seconds": r["recorded_spent_seconds_lower_bound"] if r["resolved_cost_identities"] else None,
        "known_units": r["resolved_cost_identities"], "total_units": r["unique_training_identities"],
        "status": "captured_metadata_only" if r["resolved_cost_identities"] else "unavailable",
        "scope": "unique training identity; not additive to parent invocation"}
        for r in native_assets["category_costs"]]
    for fw in FRAMEWORK_ORDER:
        selected = [r for r in metrics if r["framework"] == fw]
        timed = [r for r in selected if finite(r.get("invocation_seconds_observed_lower_bound"))]
        native_cost_table.append({"view": "tester_invocation_lower_bound", "group": fw,
            "condition": "all_planned_conditions", "seconds": sum(r["invocation_seconds_observed_lower_bound"] for r in timed) if timed else None,
            "known_units": len(timed), "total_units": len(selected),
            "status": "recorded_lower_bound" if timed else "unavailable",
            "scope": "parent view includes nested child work; hardware and complete-clock gates govern comparisons"})
    common_aggregate = [r for r in statistics.get("aggregates", []) if r["endpoint"] == "failure_rate"]
    tables = {
        "T1": t1, "T2": list(_flatten(manifest["scientific_config"])), "T3": fw_scope,
        "T4": stage_summary, "T5": rules, "S1": fidelity, "S2": _coverage_summary(coverage), "S3": common_aggregate,
        "S4": matched, "S5": native_rows, "S6": references,
        "S7": native_assessment.get("reference_rules", []) or [
            {"framework": fw, "native_truth": "claim-specific, not inferred from clean/sham or an injected condition",
             "accuracy_eligibility": "requires valid conclusive decision, aligned reference and justified independent units"}
            for fw in FRAMEWORK_ORDER],
        "S8": [{"relation": "MR4", "mechanism": "same-input same-per-pair-seed state-trajectory repeatability",
                "limit": "MR1–MR3 not run; declared fixed pair_policy_seed173 is not read by the executed function"},
               {"relation": "MR5", "mechanism": "same-input same-per-pair-seed reward-trajectory repeatability",
                "limit": "repeatability does not establish task correctness; no new relations added"}],
        "S9": data_tables["mdpmorph_decision_summary"], "S10": data_tables["gmbt_guidance"],
        "S11": statistics.get("gaps", []),
        "S12": [{"framework": fw, "condition": c,
                 "complete_common_runs": sum(r["framework"] == fw and r["condition"] == c and r["comparable_run"] for r in metrics),
                 "verified_matching_runs": sum(r["framework"] == fw and r["condition"] == c and (r.get("known_matched_pairs") or 0) > 0 for r in matched),
                 "cross_condition_rep_labels_imply_pairing": False,
                 "scope": "Within-case fault/clean pairing is distinct from independent tester-run comparisons"}
                for fw, c in itertools.product(FRAMEWORK_ORDER, schema.CONDITIONS)],
        "S13": [{k: r.get(k) for k in ("framework", "condition", "tester_rep", "ttf_status",
                    "ttf_physical_tests", "ttf_censor_at_tests", "ttf_active_seconds", "ttf_censor_at_seconds",
                    "first_observed_failure_physical_index", "ttf_seconds_lower_bound",
                    "ttf_unresolved_prior_attempts", "ttf_scope", "ttf_censoring_limit")} for r in metrics],
        "S14": native_cost_table,
        "S15": cost_gaps, "S16": _prefix_summary(combined("prefixes")),
        "S17": _pool(types, ("framework", "condition", "cohort", "policy_origin", "role", "outcome_type")),
        "S18": [r for r in native_review["native_populations"] if r["framework"] == "μPRL"],
        "S19": gaps,
        "S20": [{"item": "current_event_verification", "status": "completed_for_selected_units", "value": len(products),
                  "scope": "Checksummed current head references, events, request IDs, ledgers and exact matched joins"},
                 {"item": "source_snapshot", "status": "non_atomic", "value": "per-file checks recorded", "scope": "No global filesystem snapshot claimed"},
                 {"item": "old_report_binding", "status": "stale_or_partial", "value": plan["saved_report_bindings"], "scope": "Not substituted for new numerical results"},
                 {"item": "binary_model_replication", "status": "not_certified", "value": None, "scope": "Model bytes were not read"},
                 {"item": "root_adapter", "status": "standalone_adapter_only", "value": None, "scope": "Existing shared Taxi dispatcher/verifier integration remains unverified"}],
        "S21": environment + list(_flatten(manifest["scientific_config"]["subject"], "recorded_experiment.subject")),
        "S23": list(_flatten({"base_seed": manifest["scientific_config"]["base_seed"],
                 "tester_repetitions": manifest["scientific_config"]["tester_repetitions"],
                 "native_continuation": manifest["scientific_config"]["native"],
                 "subject": manifest["scientific_config"]["subject"],
                 "identity": manifest["subject"]["identity"]})),
    }
    tables["S22"] = [{"id": key, "title": TABLE_TITLES[key], "rows": len(tables.get(key, [])),
                      "status": "generated_with_row_level_scope", "data_format": "CSV/JSON", "missing_is_zero": False}
                     for key in TABLE_TITLES]
    for row in tables["S22"]:
        if row["id"] == "S22":
            row["rows"] = len(tables["S22"])
    specs = _figure_specs(metrics, matched, stages, types)
    meta = _display_metadata(tables)
    context = {"analysis_id": analysis_id, "campaign": manifest["study_id"], "subject_id": manifest["subject_id"],
               "generated_at": utc_now(), "no_new_experiments": True,
               "completion_is_not_validity": True, "root_integration_verified": False,
               "synthetic_fixture": plan.get("synthetic_fixture") is True,
               "data": "current Drive journals; no old report values copied"}
    if context["synthetic_fixture"]:
        context.update(title="SYNTHETIC TEST FIXTURE — NOT EMPIRICAL RESULTS",
            status="synthetic_workflow_smoke_test_only",
            scope_note="Artificial records exercise reporting contracts only. They are not campaign measurements, scientific findings or publication evidence.",
            data="artificial test records; no empirical source journals read")
        for figure_id, spec in specs.items():
            spec["title"] = "SYNTHETIC TEST — " + FIGURE_TITLES[figure_id]
            spec["note"] = "SYNTHETIC FIXTURE; NOT EMPIRICAL RESULTS. " + spec.get("note", "")
    rendering = render_report(publication, tables, specs, table_metadata=meta, report_metadata=context)
    _write_narrative(publication, manifest, coverage, metrics, matched, statistics, native_assets, gaps, native_statistics,
                     synthetic_fixture=context["synthetic_fixture"])
    write_json(publication / "REPORT_STATUS.json", {"status": "synthetic_workflow_smoke_test_only" if context["synthetic_fixture"] else "current_saved_evidence_report_generated",
        "analysis_id": analysis_id, "current_primary_units": len(products), "table_slots": len(tables),
        "figure_slots": len(specs), "paper_ready_certified": False,
        "synthetic_fixture": context["synthetic_fixture"],
        "remaining_claim_limits": gaps, "atomic_snapshot": False,
        "renderer_manifest": "render_manifest.json", "new_experiments": 0,
        "full_experimental_replication_archive_complete": False})
    return {"publication_root": str(publication), "table_slots": len(tables), "figure_slots": len(specs),
            "numerical_table_count": len(data_tables), "native_cost_lower_bound": native_cost_lower_bound,
            "claim_limits": len(gaps), "paper_ready_certified": False,
            "rendered_figures": sum(bool(r["outputs"]) for r in rendering["figures"])}


def _display_metadata(tables):
    cols = {
        "T1": ["item", "value", "scope"],
        "T2": ["setting", "value", "source"],
        "T3": ["framework", "planned_units", "head_complete_units", "primary_endpoint_complete_units", "common_endpoint"],
        "T4": ["condition", "stage", "numerator", "denominator", "fraction"],
        "T5": ["endpoint", "definition", "denominator", "limit"],
        "S1": ["framework", "actual_implementation_variant", "reviewed_fidelity_limits", "reporting_unit"],
        "S2": ["framework", "condition", "planned_units", "head_complete", "physical_attempts", "status_counts"],
        "S3": ["framework", "condition", "n", "mean", "ci_low", "ci_high", "status"],
        "S4": ["framework", "condition", "tester_rep", "known_matched_pairs", "newly_failing_pairs", "inherited_failing_pairs"],
        "S9": ["condition", "relation", "tester_rep", "decision_records", "alarm_records", "unresolved_alarm_records"],
        "S10": ["condition", "tester_rep", "gradient_norm_records", "positive_gradient_norm_records", "generated_cases"],
        "S11": ["framework", "condition", "endpoint", "n", "status", "reasons"],
        "S13": ["framework", "condition", "tester_rep", "ttf_status", "ttf_physical_tests", "ttf_censor_at_tests"],
        "S14": ["view", "group", "seconds", "known_units", "total_units", "scope"],
        "S16": ["framework", "condition", "prefix", "runs_reached_with_known_endpoint", "mean_failure_rate", "status"],
        "S17": ["framework", "condition", "cohort", "outcome_type", "numerator", "denominator"],
        "S19": ["item", "status", "effect"], "S22": ["id", "title", "rows", "status"],
        "S21": ["setting", "value", "source"], "S23": ["setting", "value", "source"],
    }
    result = {}
    for key, rows in tables.items():
        fields = list(dict.fromkeys(k for row in rows for k in row))
        requested = cols.get(key, fields[:6])
        # A valid partial handoff may contain only explicit not-planned rows.
        # Do not invent absent numeric fields or pass nonexistent columns to
        # the strict renderer; preserve the status/reason in that display.
        absent = [name for name in requested if rows and name not in fields]
        display = [name for name in requested if name not in absent]
        if absent:
            display += [name for name in ("status", "reason") if name in fields and name not in display]
        notes = "The CSV/JSON contains every row and column at full precision. PDF/LaTeX is a labelled display view. Unavailable values are not zero."
        if absent:
            notes += " Optional fields absent from all supplied records: " + ", ".join(absent) + "."
        result[key] = {"display_columns": display, "max_display_rows": None,
                       "status": "generated_with_explicit_eligibility", "notes": notes}
    return result


def _write_narrative(root, manifest, coverage, metrics, matched, statistics, native_assets, gaps, native_statistics,
                     *, synthetic_fixture=False):
    complete = sum(r["head_complete"] for r in coverage)
    primary = sum(r["primary_endpoint_complete"] for r in coverage)
    valid = [r for r in metrics if r["comparable_run"]]
    ttf = dict(Counter(r["ttf_status"] for r in metrics))
    resolved_native_costs = [row for row in native_assets["assets"]
        if row.get("cost_resolved_for_captured_metadata") is True
        and finite(row.get("recorded_spent_seconds_lower_bound"))]
    if resolved_native_costs:
        native_hours = native_assets["recorded_spent_seconds_lower_bound_resolved_subtotal"]/3600
        native_cost_sentence = (
            f"Captured native-training metadata accounts for a deduplicated lower bound of {native_hours:.4f} hours "
            f"over {len(resolved_native_costs)} resolved training identities. "
            "Recovery additions and reused prefixes are reconciled by training identity in the metadata review; "
            "a derived prefix is not a second training job. This subtotal is not full historical training, billed compute "
            "or a sum to add to enclosing tester invocation time.")
    else:
        native_cost_sentence = (
            "No resolved native-training cost is available from the selected metadata collection. "
            "An empty or wholly unresolved collection does not establish zero training time. "
            "Historical training, billed compute and unrecorded work remain unavailable.")
    baseline_sentences = []
    for condition in ("clean", "sham"):
        rows = [r for r in statistics.get("aggregates", []) if r["condition"] == condition and
                r["endpoint"] == "failure_rate" and r["n"] > 0 and finite(r.get("mean"))]
        entries = []
        for row in rows:
            value = f"{row['framework']} {100*row['mean']:.2f}% (n={row['n']}"
            if finite(row.get("ci_low")) and finite(row.get("ci_high")):
                value += f"; 95% run-bootstrap CI {100*row['ci_low']:.2f}–{100*row['ci_high']:.2f}%"
            entries.append(value + ")")
        baseline_sentences.append(condition.capitalize() + " condition: " +
            ("; ".join(entries) + "." if entries else "no complete comparable run estimates are available."))
    ordinary_pairs = [r for r in matched if r.get("comparison_stratum") == "ordinary_task" and (r.get("known_matched_pairs") or 0) > 0]
    paired_n = sum(r["known_matched_pairs"] for r in ordinary_pairs)
    induced_n = sum(r["newly_failing_pairs"] for r in ordinary_pairs)
    inherited_n = sum(r["inherited_failing_pairs"] for r in ordinary_pairs)
    stat_rows = statistics.get("pairwise", [])
    n_reject = sum(r.get("reject_0_05") is True for r in stat_rows)
    native_mult = native_statistics.get("multiplicity", [])
    paragraphs = [
        "# MuZero–LunarLander: current saved-evidence analysis",
        "This report describes one saved MuZero–LunarLander campaign. It does not combine the seven study configurations. The report was rebuilt from current saved journals. It runs no training or experiments.",
        "## Evidence and execution",
        f"The report reads {len(coverage)} planned primary units. The saved heads mark {complete} units complete. The primary procedure is complete in {primary} units. These counts do not establish valid native conclusions. Current status reasons and independent validation coverage are in T3 and S2.",
        "The subject is reconstructed_declared. Its checkpoint identity and declared settings are preserved. Historical base training is not independently verified. The physical task-failure rule is crash or out-of-bounds. Reaching the horizon is not a task failure. Wrapped return below 50 is a separate diagnostic.",
        "## RQ1: failure exposure",
        f"There are {len(valid)} comparable primary-endpoint run records across the common discovery frameworks and conditions. S3 aggregates eligible comparable run values with explicit counts and eligibility status. The full run summaries, including excluded or unresolved runs and their denominators, remain in numerical/run_metrics.csv. F1 plots only comparable primary-endpoint runs. Native property, intervention and trained-policy cohorts are separate. No 18-way common-endpoint ranking is asserted.",
        " ".join(baseline_sentences) + " These are descriptive run means. Counts below ten do not enter the final cross-framework comparisons.",
        "## RQ2: discovery efficiency",
        "S13 locates the first task failure in physical attempt order. It distinguishes observed failures, known completed follow-up without a failure, interruptions and unavailable endpoints. An unknown earlier attempt prevents an exact first-failure claim. A missing clock is not replaced by zero. APFD and APFD-time are unavailable without a fixed fault catalogue and an ordered test-fault matrix.",
        "Recorded first-failure status counts: " + json.dumps(ttf, ensure_ascii=False, sort_keys=True) + ".",
        "## RQ3: variation across configurations",
        "This is the LunarLander contribution only. Combined configuration comparisons and manuscript Results/Discussion remain deferred. Architecture, agent and task differences cannot be treated as a causal architecture effect.",
        "## RQ4: computational cost",
        native_cost_sentence,
        "S14 and S15 separate measured clocks, unique training assets and cost gaps. Hardware and timer coverage gate efficiency comparisons. Parent invocation timers and child episode/training timers are alternative views.",
        "## RQ5: stability",
        "Uncertainty is computed across tester runs, not adaptive episodes. The frozen comparison plan is unpaired across frameworks. Equal tester repetition labels do not create a paired experiment. Final cross-framework tests require ten comparable runs. Pairwise families include all eligible methods, use Mann-Whitney U and Holm correction, and retain effect sizes. Omnibus tests and skipped comparisons are exported. Native training assets can be shared across tester suites and are not counted as new independent training replications.",
        "The current common-endpoint analysis separates primary completion from independent validation completion. A separate head-complete sensitivity retains the older completion gate. This is a reporting amendment, not an experimental change.",
        f"The primary-endpoint comparison set contains {len(stat_rows)} eligible pairwise contrasts. Of these, {n_reject} pass their stated family-specific Holm threshold. Each row identifies its condition, endpoint, sample size, compatible budget and hardware requirement. This count is not a new global pooled hypothesis test.",
        "## RQ6: observable failure diversity",
        "S17 reports observed crash, out-of-bounds, timeout and landing outcomes by cohort. Failure labels can overlap. Declared behavioral groups and observation-space bins are descriptive. They are not counts of distinct root defects or coverage of every reachable simulator state.",
        "## RQ7: injected component effects",
        "T4 and F2 distinguish recorded condition, component exercise, local change and later consumption of altered latent state. The planner-discount local-change field records a configuration change rather than a measured tensor change. Each stage has its own denominator. S4 and F3 use exact saved fault/clean joins with reset, input and policy-seed checks. Newly failing matched cases are behavioral exposure, not native detector recall. Inherited failures and unmatched candidates remain visible.",
        f"The ordinary-task stratum contains {paired_n} verified matched pairs, including {induced_n} newly failing pairs and {inherited_n} inherited failing pairs. These pooled counts describe exposure only. Unmatched candidates and intervention strata remain separate.",
        "## Native fidelity and limits",
        "S1 records the evaluated implementation of every framework. GMBT uses a reverse-path score-function estimator. This analysis does not repair or replace it. MDPMorph runs MR4 and MR5 with the same seed within a pair; the declared fixed pair seed is not used by the execution function. STARLA's initialization-only data are a documented adaptation, not evidence of full source-equivalent training-data fidelity.",
        "F-Oracle consumers share training blocks. AdaStop's final continuing looks are unfinished, not conclusive negatives. CUSUM support/FQI failures remain inconclusive. Mutation-population completion is separate from native power, killability and sensitivity. Generic native FPR, recall or precision is not inferred from clean/sham labels or injected faults.",
        f"The native arithmetic review contains {len(native_statistics.get('verification_rows', []))} population reconciliation rows and {len(native_mult)} declared family-correction rows. Source-native verdicts remain separate from corrected p-values. Raw episode-mean binding and training independence are not inferred from an arithmetic match.",
        "## Reproduction and remaining limits",
        "The source package and notebook reproduce this analysis from saved Drive evidence. They do not contain empirical datasets or model binaries. The standalone adapter is separate from the existing Taxi-only root dispatcher; combined-root integration is not claimed. The report includes CSV/JSON data, PDF tablebooks, PDF/SVG/PNG figures and LaTeX fragments. PDFs are generated directly, not claimed as successful LaTeX compilations.",
        "Remaining claim limits are listed in S19 and REPORT_STATUS.json. Completing report generation does not certify scientific validity or a complete experimental archive.",
    ]
    if synthetic_fixture:
        paragraphs.insert(0, "# SYNTHETIC TEST FIXTURE — NOT EMPIRICAL RESULTS\n\n"
            "The artificial records below test output structure and eligibility handling only. "
            "All numbers are synthetic and must not be used as campaign results or publication evidence.")
    atomic_bytes(root / "ANALYSIS_README.md", ("\n\n".join(paragraphs) + "\n").encode("utf-8"))
