"""Integrate verified saved-data calculations into the existing RQ presentation.

Only report objects are amended. The prior inputs, raw experiment files and
historical result objects remain untouched. No experimental modules are loaded.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
import math
from pathlib import Path

from availability_audit import build_availability
from editorial_content import rq_findings
from report_io import ORDER
from observation_integration import apply_saved_observations
from saved_oracle import compute_oracle_sensitivity
from saved_statistics import compute_statistics


def _require(test, message):
    if not test:
        raise ValueError(message)


def _csv(raw):
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))


def _set(table, rows, *, note=None, columns=None, title=None):
    table["rows"] = copy.deepcopy(rows)
    table["display_rows"] = copy.deepcopy(rows)
    if note is not None:
        table["notes"] = note
    if columns is not None:
        table["columns"] = [{"key": key, "label": label} for key, label in columns]
    if title is not None:
        table["title"] = title


def complete_saved_analysis(data, tables, amendments, values, starla_zip, *, observations=None):
    """Amend a newly copied presentation using its verified input bytes."""
    tm = {t["id"]: t for t in tables}
    plan = json.loads(Path(__file__).with_name("analysis_amendment.json").read_text())
    original_config = json.loads(values["protocol/evaluated_config_notebook.json"])
    original_subject = json.loads(values["audit/input_verification.json"])["subject"]
    starla = amendments["starla"]
    _require(starla["subject_contract"] == original_subject,
             "Corrected cohort has a different subject/controller/weights contract")
    matching_keys = ["agent", "environment", "subject", "statistics", "opening", "opponent", "split"]
    for key in matching_keys:
        _require(original_config[key] == starla["scientific_config"][key],
                 "Corrected common cohort differs in its physical or statistical contract: " + key)
    original_manifest = json.loads(values["publication_manifest.json"])
    original_inventory = {row["path"]: row for row in original_manifest["outputs"]}
    extra_names = ["audit/audit_run_metrics.csv", "audit/complete_cohort_descriptive.csv",
                   "audit/statistics_reconciliation.csv", "audit/oracle_sensitivity_saved_outcomes.csv"]
    for name in extra_names:
        record, raw = original_inventory[name], values[name]
        _require(len(raw) == record["bytes"] and hashlib.sha256(raw).hexdigest() == record["sha256"],
                 "Saved analysis input differs from its original publication inventory: " + name)
    recovery = apply_saved_observations(data, tables, amendments, observations) if observations is not None else None
    print("Recomputing the 225 recorded contrasts; ineligible time contrasts remain unavailable.", flush=True)
    stat = compute_statistics(
        _csv(values["audit/audit_run_metrics.csv"]), starla["per_run"],
        _csv(values["audit/statistics_reconciliation.csv"]),
        {"statistics": original_config["statistics"], "master_seed": original_config["master_seed"],
         "starla_hardware_ids": starla["hardware_ids"]},
    )
    print("Reconciling recorded outcomes under the three descriptive oracle rules; no new games.", flush=True)
    oracle = compute_oracle_sensitivity(_csv(values["audit/oracle_sensitivity_saved_outcomes.csv"]), starla, starla_zip,
                                        observations=observations)
    fr_lookup = {(r["framework"], r["condition"]): r for r in stat["descriptives"] if r["endpoint"] == "failure_rate"}
    for row in data["common"]:
        key = (row["framework"], row["condition"])
        if key not in fr_lookup:
            continue
        updated = fr_lookup[key]
        _require(updated["n"] == row["n_complete_runs"] == 10, "Current common support differs")
        for field, target in [("mean_fr", "mean"), ("sd_fr", "sd")]:
            _require(math.isclose(row[field], updated[target], rel_tol=1e-12, abs_tol=1e-12),
                     "Saved/current descriptive value differs: " + str((key, field)))
        if row["framework"] == "STARLA":
            row.update(ci_lower=updated["ci_lower"], ci_upper=updated["ci_upper"], ci_reason=updated["ci_reason"],
                       interval_scope="pointwise 95% run bootstrap; 10000 resamples; conditional on fixed subject/shared calibration")
        else:
            for field in ["ci_lower", "ci_upper"]:
                _require(row[field] is not None and updated[field] is not None and
                         math.isclose(row[field], updated[field], rel_tol=1e-12, abs_tol=1e-12),
                         "Unchanged common confidence interval differs: " + str((key, field)))
        row["interval_display"] = (f"[{row['ci_lower']:.4f}, {row['ci_upper']:.4f}]"
                                   if row["ci_lower"] is not None else "Unavailable")
    _set(tm["S3"], data["common"], note=(
        "Unweighted complete-run FR, sample SD and pointwise 95% percentile bootstrap intervals (10,000 run-level resamples). "
        "All six eligible implementations have ten runs per condition. Corrected STARLA-v2 intervals are recomputed; unchanged-method "
        "means/SD/intervals reconcile with the original export. MDPFuzz uses its actual 499-game denominator, not 500. "
        "These are fixed-subject tester repetitions, not independently trained agents or simultaneous intervals. "
        "Other roles are reported separately below; no native-role fraction is inserted into common FR."))
    omnibus = {(r["condition"], r["endpoint"]): r for r in stat["omnibus"]}
    families = []
    for row in stat["families"]:
        o = omnibus[(row["condition"], row["endpoint"])]
        families.append({**row, "omnibus_status": o["status"], "omnibus_current_p": o["pvalue"],
                         "omnibus_reason": o["reason"], "evidence_version": "current_original_nonSTARLA_plus_selector_v2"})
    data["statistics_families"] = families
    _set(tm["S11"], families, title="Corrected-cohort statistical comparisons", note=(
        "The original 225 planned contrasts remain in 15 condition/endpoint families of 15 pairs. "
        "All 150 non-time contrasts are recomputed using independent tester runs; 75 hardware-incomparable time contrasts remain unavailable. "
        "The recorded primary endpoint is distinct failing start cases, not distinct defects; FR is a recorded secondary endpoint. "
        "Exact independent-label mean-difference permutations, Cliff's delta, pointwise 10,000-resample bootstrap intervals and whole-family Holm "
        "correction (alpha .05) use the original calculation contract. Old STARLA is replaced, not pooled. Omnibus tests are exploratory "
        "Kruskal-Wallis and unadjusted across panels. Full contrasts and support are in current_pairwise_statistics.csv; this family table is not a stability ranking."))
    coverage = []
    for fw in ORDER:
        rows = [r for r in stat["pairwise"] if fw in (r["left"], r["right"])]
        coverage.append({"framework": fw, "within_condition_planned_contrasts": len(rows),
                         "with_valid_current_p": sum(r["pvalue"] is not None for r in rows),
                         "unavailable_time_contrasts": sum(r["endpoint"] == "wall_seconds" for r in rows),
                         "status": "50 non-time contrasts available; 25 time contrasts unavailable" if rows else "OUT: separate role, outside this common comparison",
                         "unit": "independent tester run conditional on fixed subject/shared assets" if rows else "see native procedure unit",
                         "clean_fault_matched_inference": "not declared; these compare frameworks within each condition"})
    _set(tm["S12"], coverage, title="Current within-condition inference coverage and native scope",
         columns=[("framework", "Framework"), ("within_condition_planned_contrasts", "Participating contrasts"),
                  ("with_valid_current_p", "Current p available"), ("status", "Scope")],
         note="Each pair appears under both participating methods; do not sum rows as independent contrasts. Repetition numbers are not pairing certificates. "
              "No cross-condition paired test, cross-task Friedman/Nemenyi ranking, causal algorithm effect or RL-versus-MBRL comparison is introduced. "
              "Native outcomes use their own decision units and are not assigned common-comparison p-values.")
    for tid in ["S11", "S12"]:
        tm[tid]["status"] = "current_saved_data_recomputation_with_explicit_limits"
        tm[tid]["evidence_version"] = "original_nonSTARLA_plus_STARLA_selector_v2"
    for row in tm["T5"]["rows"]:
        if row["metric"] == "Statistical unit":
            row["limit"] = ("Ten independent tester runs conditional on the fixed subject and shared assets; not ten trained agents. "
                            "Current families use corrected STARLA-v2 only; numerical exactness does not establish exchangeability or full method fidelity.")
    _set(tm["T5"], tm["T5"]["rows"])
    for row in tm["S19"]["rows"]:
        if row["item"] == "Updated cohort significance comparisons":
            row.update(status="completed_from_saved_run_evidence",
                       reason="150 non-time contrasts and 10 exploratory omnibus panels recomputed; all 225 original planned contrasts retained. "
                              "All 75 time contrasts remain unavailable under the original hardware/clock gate. Original STARLA statistics remain historical only.")
        elif row["item"] == "Common oracle rule sensitivity":
            row.update(status="completed_for_available_current_outcomes",
                       reason="Primary loss-or-illegal and expanded common-plus-draw rules are available for 300 current common runs. "
                              + ("Loss-only is now available for all 300 runs after the 20 STARLA-v2 clean/sham runs were reconciled with explicit saved loss/illegal flags. "
                                 if recovery else "Loss-only is available for 280 runs; 20 STARLA-v2 clean/sham runs lack separate loss/illegal flags. ")
                              + "Scores alone do not recover tactical labels or elapsed clocks. No games or thresholds were retuned.")
        elif row["item"] == "Mixed-hardware omnibus efficiency inference":
            row.update(item="Elapsed-time inference",
                       status="unavailable_under_hardware_clock_gate",
                       reason="Current time comparisons are withheld: all 75 planned pairwise contrasts and five omnibus panels lack "
                              "eligible complete-cohort hardware/clock support. Original mixed-hardware calculations remain historical only; "
                              "no current elapsed-time p-value is asserted.")
    tm["S19"]["rows"].extend([
        {"item": "Corrected STARLA uncertainty intervals", "status": "completed_from_saved_runs",
         "reason": "Five FR and five distinct-failing-start pointwise mean intervals recomputed from ten saved tester runs per condition."},
        {"item": "Native-only common-assay gaps", "status": "role_specific_reporting_not_imputation",
         "reason": "OUT cells mark incompatible common-assay roles, not zero failures or missing native results. "
                   "Separate native outcome and game-role summaries retain their own populations and units."},
        {"item": "STARLA-v2 primary clean/sham labels and discovery clocks",
         "status": "recovered_from_verified_saved_export" if recovery else "unavailable_in_review_handoff",
         "reason": ("The returned saved-observation export supplies 10,000 clean/sham primary-game records and 50 eligible first-failure active marginal clocks. "
                    "Saved verdicts, order, counts and pinned run identities reconcile. No new games or independent trajectory replay occurred. "
                    "Full cost coverage and the 75 mixed-hardware time contrasts remain unavailable."
                    if recovery else "Primary execution records were omitted from the v2 review ZIP. Recovery would require a separate read-only export of existing journals, "
                    "not new experiments. Matched clean counterparts and nested cost totals are not substitutes.")},
    ])
    _set(tm["S19"], tm["S19"]["rows"], title="Analysis closure, oracle sensitivity and remaining limits")
    for row in tm["S20"]["rows"]:
        if row["identity"] == "Correction lineage":
            row["value"] = "Original evidence preserved; corrected STARLA-v2 replaces old STARLA in current descriptives and planned common comparisons."
            row["verification"] = "Subject/controller and task/statistical contracts match; saved-run/oracle reconciliation only, no policy replay or new hypothesis family."
    _set(tm["S20"], tm["S20"]["rows"])
    data["saved_statistics"] = stat
    data["saved_oracle_sensitivity"] = oracle
    data["revision"].update(
        analysis_amendment=plan,
        starla_policy="Original STARLA excluded from current descriptive/inferential views; original source snapshot archived, never pooled.",
        statistical_policy="Recorded independent-tester families recomputed from current saved runs, with hardware-incomparable time contrasts withheld.",
        statistical_closure={k: v for k, v in stat["closure_summary"].items() if k != "unchanged_checks"},
        oracle_closure=oracle["closure_summary"],
        cohort_contract_check={"status": "matched", "subject_contract_equal": True, "matching_config_keys": matching_keys,
                               "does_not_certify": "historical execution lineage, identical hardware or upstream-author equivalence"},
    )
    data["evidence_scope_by_key"].update(
        statistics_families="Current saved-data comparisons: original non-STARLA plus corrected selector-v2, original planned families.",
        saved_statistics="Current 300-run dataset and all225 planned contrasts; no original STARLA observations pooled.",
        saved_oracle_sensitivity="Current eligible saved-outcome reclassification; unavailable separate labels remain null.",
    )
    availability = build_availability(data, tables, amendments)
    data["availability_audit"] = availability
    classifications={(r['framework'],r['condition']):r for r in availability['common_cell_classification']}
    for row in data['common']:
        c=classifications[(row['framework'],row['condition'])]
        row['availability_code']=c['code']
        row['availability_reason_category']=c['reason_category']
        row['display_status']='Available' if not c['code'] else c['code']
        if row['mean_fr'] is None:
            row['mean_sd_display']=c['code']
            row['interval_display']=c['code']
    _set(tm['S3'],data['common'])
    for column in tm['S3']['columns']:
        if column['key']=='metric_status': column['key']='display_status'
    data["rq_findings"] = rq_findings(data, amendments)
    for result in data["rq_findings"]:
        if result["id"] == "RQ1":
            result["findings"].append(
                "S11/S12 now summarize the current saved-data comparison: 150 non-time contrasts across six compatible implementations, "
                "using the original planned families. This is not an 18-way native-effectiveness ranking. The native outcome panel separately "
                "reports recorded alarms, violations, passes and inconclusive decisions at their actual units.")
        elif result["id"] == "RQ2":
            missing='; '.join(f"{r['framework']} {r['clock_missing_on_event']}" for r in data['ttf_summary'] if r.get('clock_missing_on_event',0))
            result["findings"].append("Current event-index summaries remain available, but the following observed events lack eligible elapsed clocks: "+missing+". No time is imputed.")
        elif result["id"] == "RQ4":
            result["findings"].append("All 75 planned elapsed-time contrasts remain unavailable because the complete cohorts do not satisfy hardware/clock comparability. This is a resolved eligibility decision, not a deferred p-value calculation.")
        elif result["id"] == "RQ5":
            result["findings"].append("All 30 compatible common-cohort FR summaries now have pointwise 95% run-bootstrap intervals. "
                                      "Between-method hypothesis tests are reported separately; their rejection counts do not measure stability.")
        elif result["id"] == "RQ6" and not recovery:
            result["findings"].append("Saved STARLA-v2 scores recover draws for the separate oracle-sensitivity analysis, not the missing clean/sham tactical labels. Fault-condition labels remain recorded-verdict summaries, not independent raw-trace replay.")
    data["source_tables"] = tables
    return {"statistics": stat, "oracle": oracle, "availability": availability,
            "cohort_contract_check": data["revision"]["cohort_contract_check"], "plan": plan,
            "observation_recovery": recovery}
