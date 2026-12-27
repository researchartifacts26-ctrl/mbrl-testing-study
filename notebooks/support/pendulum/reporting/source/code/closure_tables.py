"""Publication adapter for the completed saved-data PETS evidence.

All original inputs remain immutable. The adapter replaces outdated v1 claim
boundaries, preserving the shared T1-T5/S1-S23 and seven-figure layout.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import json
import math
import statistics

from harmonized_tables import build_tables as legacy_tables, FRAMEWORKS, CONDITIONS, FAULTS
from recompute_evidence_tables import recompute as recompute_evidence

HISTORICAL_TABLES = {
    "remaining_publication_gaps", "publication_readiness", "metric_readiness",
    "statistical_resolution", "framework_endpoint_decisions", "counterfactual_audit",
    "run_failure_rate_intervals", "measurement_gaps", "native_population_outcomes",
    "status_lineage_audit",
}


def groups(rows, *keys):
    out = defaultdict(list)
    for row in rows:
        out[tuple(row[k] for k in keys)].append(row)
    return out


def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def fixed_panel_recompute(panel):
    """Reaggregate the independently selected panel from 60 normalized cases."""
    rows = panel["case_rows"]
    if len(rows) != 60 or Counter(r["condition"] for r in rows) != {c: 12 for c in CONDITIONS}:
        raise ValueError("Expected 60 fixed-panel observations, 12 per condition")
    if len({(r["condition"], r["fixed_case_index"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate fixed-panel case")
    result = []
    for (condition,), cases in groups(rows, "condition").items():
        for r in cases:
            for field in ("fault_failure", "clean_failure", "internal_changed", "behaviour_changed", "draw_consumption_verified_matched"):
                if type(r[field]) is not bool:
                    raise ValueError("Invalid fixed-panel Boolean")
            for prefix in ("fault", "clean"):
                v = r[prefix + "_return"]
                if type(v) not in (int, float) or not math.isfinite(v):
                    raise ValueError("Nonfinite fixed-panel return")
                if r[prefix + "_failure"] != (v <= -300):
                    raise ValueError("Fixed-panel oracle disagreement")
        result.append(dict(condition=condition, fixed_cases=len(cases),
                           internal_changed=sum(r["internal_changed"] for r in cases),
                           action_sequence_changed=sum(r["behaviour_changed"] for r in cases),
                           recorded_draw_match=sum(r["draw_consumption_verified_matched"] for r in cases),
                           fault_failures=sum(r["fault_failure"] for r in cases),
                           clean_failures=sum(r["clean_failure"] for r in cases),
                           new_failures=sum(r["fault_failure"] and not r["clean_failure"] for r in cases),
                           inherited_failures=sum(r["fault_failure"] and r["clean_failure"] for r in cases),
                           fault_pass_clean_fail=sum(not r["fault_failure"] and r["clean_failure"] for r in cases),
                           both_pass=sum(not r["fault_failure"] and not r["clean_failure"] for r in cases)))
    expected = {r["condition"]: r for r in panel["summary_rows"]}
    for r in result:
        if any(expected[r["condition"]][k] != v for k, v in r.items()):
            raise ValueError("Fixed-panel aggregate disagrees with source audit")
    return sorted(result, key=lambda r: CONDITIONS.index(r["condition"]))


def closure_limits():
    return [
        dict(id="APFD_BY_DESIGN", classification="CLOSED_NOT_ESTIMABLE_BY_DESIGN",
             issue="A fixed 12-start fault-observability panel exists, but a common ordered test-by-distinct-fault detection matrix across frameworks does not.",
             required_action="Report APFD/APFD-time as not estimable for this assay. Use observed FR, committed first-failure counts and prefix-budget results; do not relabel repeated low-return episodes as distinct faults."),
        dict(id="HISTORICAL_COST", classification="CLOSED_SCOPED_MEASUREMENT",
             issue="All observed session receipts are recovered. Common-run active clocks are closed for 332/350 runs; 349/350 first-failure clocks have no prior missing tail. None includes every historical shared/preparation cost.",
             required_action="Publish scoped active/session costs and missingness by runtime identity. Do not claim full end-to-end cost, cross-GPU speed superiority, or reconstruct lost tails using a rerun."),
        dict(id="INFERENCE_SCOPE", classification="CLOSED_POSTHOC_CONDITIONAL_ANALYSIS",
             issue="The tester streams are independent, not paired by repetition labels. Source/runtime allocation is observational and sparse. No hardware-overlap contrast passes the preserved 342-slot Holm correction.",
             required_action="Retain all 350 runs descriptively. Present pair-specific source-by-runtime overlap tests as post-hoc, conditional on exchangeability within the documented strata, with effect CIs withheld for singleton cells. Non-rejection is not equivalence."),
        dict(id="NATIVE_ACCURACY", classification="CLOSED_CLAIM_RESTRICTION",
             issue="Native kills, relation violations, alarms and inconclusive decisions have different targets. Their source operational references do not establish universal detector accuracy.",
             required_action="Report each native rule, unit, denominator and eligibility result separately. Not-killed is not proven equivalent; no eligible mutant population gives undefined generator scores, not zero."),
        dict(id="COUNTERFACTUAL_SCOPE", classification="CLOSED_SOURCE_VERDICT_RECOVERY",
             issue="All 4,228 selected cases have recovered source-recorded strong matching verdicts and exact episode scalar links; full trace arrays were not newly replayed.",
             required_action="Use induced/inherited terminology only within these selected, saved-matched cases and disclose the validation level. Do not extrapolate a population causal sensitivity rate."),
        dict(id="MDPMORPH_OPTIONAL_HELDOUT", classification="OPTIONAL_EXACT_ONE_FILE_ENRICHMENT",
             issue="The shared nine thresholds and 45,000 testing decisions are verified. Twelve detailed held-out validation rows are omitted from the supplied compact/metadata archives.",
             required_action="The notebook provides an optional pinned one-file, read-only recovery. Until supplied, withhold held-out relation alarm estimates. Zero fitting-reference alarms are not independent FPR; this does not invalidate the observed testing results."),
        dict(id="ONE_CONFIGURATION", classification="CLOSED_SCOPE_BOUNDARY",
             issue="This package is the PETS-style deterministic-delta-ensemble/Pendulum contribution, not the entire seven-configuration revised paper or a canonical probabilistic-PETS replication.",
             required_action="Integrate the common reporting slots with the other configurations later. Preserve the exact model/planner adaptation and fixed-controller limitation in the manuscript."),
    ]


def findings(analysis, evidence, native, guidance, stats):
    cem = next(r for r in analysis["tables"]["condition_pooled_return_distributions"] if r["condition"] == "cem_low_elites")
    n = cem.get("finite_returns", cem.get("episodes"))
    return {
        "RQ1": f"Seven frameworks contribute 350 complete eligible common-endpoint tester runs, while all 18 framework slots remain visible. FR is failure exposure among generated tests, not detector accuracy. CEM reverse elites yields 100% failure in all 70 common runs ({n:,} episodes). Its best observed return is still below -1,346, so modest changes around the retained -300 threshold do not remove saturation. This assay cannot rank the seven frameworks by CEM FR.",
        "RQ2": "First failure is measured by the verified one-based committed evaluation index, scope_index + 1. All 350 common runs have a first event. Prefixes 50/100/250/300 are attained by all 350; 500 is attained by 312, with 38 MDPFuzz runs ending at 499. The 50/100/250 grid is retrospective. Recorded active time through the first failure has no prior missing tail for 349 runs, but is not full end-to-end TTF. APFD/APFD-time are not estimable without a common ordered test-by-distinct-fault matrix; the independent 12-start observability panel does not supply that matrix.",
        "RQ3": "This is one fixed-controller PETS-Pendulum configuration. Taxi and Connect Four supply the reporting structure and evidence roles, not transplanted outcomes, oracles or test assumptions. The saved subject is a PETS-style deterministic delta ensemble without a probabilistic variance head. Its effective saved planner/runtime configuration and the declared native-retraining settings are documented; the historical original training recipe is not reconstructed. No independent-agent or algorithm-only generalization is established.",
        "RQ4": "All 1,027 observed saved session receipts were recovered. Of the 350 common runs, 332 have closed recorded active method clocks and 11 span multiple runtime identities. Shared preparation/training/import costs and unobserved interruption tails are not fully allocable. Five runtime identities cover A100 40 GB, A100 80 GB, L4 and two T4 profiles. Report these scoped observations and missingness; do not pool them into an uncontrolled speed ranking.",
        "RQ5": "The ten repetitions are independent tester streams conditional on saved assets, not matched pairs or ten independently trained agents. Full-cohort means, sample SDs and ranges remain descriptive. A documented post-hoc analysis compares independent run FR within shared source-by-runtime strata, using pair-specific overlap weights and exact label enumeration. The unchanged global 342-slot Holm family contains 105 computed and 237 held contrasts; no contrast rejects at 0.05. In fact the available 108-4,320 exact allocations make the first Holm threshold unattainable even under the optimistic 1/4,320 p-value bound. This is a resolution limitation, not equivalence or a power calculation. All overlap effect intervals are withheld because each comparison has a singleton positive-weight cell. The earlier paired analysis is superseded; source-only mixed-runtime results remain explicitly assumption-dependent sensitivity.",
        "RQ6": "Observed low-return symptoms, distinct physical starts and distinct defects remain different quantities. Normal 200-step truncation is context, not failure by itself. The recorded failure-type tables preserve their overlapping labels. Mutation labels also do not establish unique effective fault types: M and Ra partly overlap at the learned-dynamics consumer, which does not train on reward targets.",
        "RQ7": "The independent preselected 12-start panel shows internal and action-sequence changes for all three faults; only CEM reverse elites adds new task failures on that panel (11/12). Its saved final-RNG check is weaker than the selected-case matching protocol. Separately, all 4,228 selected cases have recovered source-recorded request/initial-state/RNG/planner-draw matching verdicts and verified scalar links: CEM has 940 induced and 460 inherited failures; delta 0.9 has 0 induced and 384 inherited; member lock has 22 induced and 393 inherited. Those are selected-case counts, not population sensitivity. Native mutation tests, GMBT guidance and MDPMorph relations are reported in their own units (S9/S10/S18), not converted to common task-failure accuracy.",
    }


def build(analysis, comparison, prefix, design, evidence, native, guidance, stats, fixed_panel):
    derived = deepcopy(analysis)
    derived["original_summary_before_closure"] = deepcopy(analysis["summary"])
    derived["summary"].update(
        saved_data_analysis_complete=True,
        all_required_publication_analyses_completed=True,
        new_significance_tests_performed=True,
        publication_ready="SUPPORTED_CLAIMS_WITH_DOCUMENTED_LIMITS",
        scientific_validity_finalized=False,
        full_rng_trace_matching_verified=False,
        source_recorded_counterfactual_match_verdicts_recovered=4228,
        optional_mdpmorph_heldout_details_recovered=False,
        closure_scope="Saved-data analysis only; author approval and cross-configuration integration remain",
    )
    derived["summary"]["original_projection_hold_counts_nonexclusive"] = derived["summary"].pop("hold_counts_nonexclusive", {})
    derived["table_version_scope"] = {
        "tables": "Original projection tables except remaining_publication_gaps; current publication tables are tables/publication_tables.json",
        "historical_only_tables": sorted(HISTORICAL_TABLES),
        "current_statistical_inference": "statistics/HARDWARE_OVERLAP_STATISTICS.json",
        "current_native_recomputation": "native_recomputation/",
        "current_native_score_refits": "native_score_refits/",
        "current_evidence_status": "evidence/ and tables/S19.csv",
    }
    derived["closure_findings"] = findings(analysis, evidence, native, guidance, stats)
    limits = closure_limits()
    derived["summary"]["remaining_publication_gaps"] = limits
    derived["tables"]["remaining_publication_gaps"] = limits
    derived["closure_version"] = "pets_saved_data_publication_closure_v2"
    ev = recompute_evidence(evidence)
    if len(evidence["counterfactual_cases"]) != 4228 or any(r["status"] != "matched" for r in evidence["counterfactual_cases"]):
        raise ValueError("Selected-case attribution requires the full frozen matched cohort")
    panel = fixed_panel_recompute(fixed_panel)
    product = legacy_tables(analysis, additional={**design, "comparison": comparison, "prefix_evidence": prefix})
    byid = {t["id"]: t for t in product["tables"]}
    for row in byid["T3"]["rows"]:
        if row[0] == "STARLA":
            row[2] = "Native/scoped mixed-actor sampling and fit-inconclusive endpoints remain separate. A/member_lock_0/rep3 is record-complete with incomplete final-session cost; no unresolved missing experiment."
    for row in byid["S1"]["rows"]:
        if row[0] == "STARLA":
            row[1] = row[1].replace(
                "retained ledger dispute stays unresolved",
                "A/member_lock_0/rep3 is record-complete with incomplete final-session cost",
            )

    def replace(tid, title, columns, rows, note, sources, status="SUPPORTED_SAVED_DATA_SCOPE"):
        keys, labels = zip(*columns)
        table = byid[tid]
        table.update(title=title, columns=list(labels), column_keys=list(keys),
                     rows=[[r.get(k) for k in keys] if isinstance(r, dict) else list(r) for r in rows],
                     notes=note, source_tables=sources, status=status)
        if any(len(r) != len(keys) for r in table["rows"]):
            raise ValueError("Closure table width mismatch: " + tid)

    cfg = evidence["effective_configuration"]
    sc, subject = cfg["scientific_config"], cfg["historical_subject"]
    planner = subject["effective_planner"]
    replace("T2", "Pendulum effective design and settings", [("setting", "Setting"), ("value", "Verified saved configuration")], [
        ["Subject", subject["agent"]], ["Task / horizon", "Pendulum-v1; 200 steps"],
        ["Primary oracle", "Full-horizon finite base task return <= -300; ordinary horizon truncation alone is not a failure"],
        ["Inference unit", "Independent tester run conditional on the saved controller; not an independently trained agent"],
        ["Study seed", sc["seed"]], ["Ensemble / hidden / input / output", subject["effective_architecture"]],
        ["CEM planner", planner], ["Reward timing", subject["reward_timing"]],
        ["Numerics / sampling", "Model float32; planning samples float64; identity normalization; one ensemble member per candidate population per CEM iteration"],
        ["Testing / calibration caps", [sc["evaluation_cap"], sc["calibration_cap"]]],
        ["Native / population caps", [sc["native_evaluation_cap"], sc["native_population_evaluation_cap"]]],
        ["Controller backend", sc["controller_backend"]], ["Fixed starts / selected CF cap", [sc["validation_starts"], sc["counterfactual_per_unit"]]],
        ["Observed common coverage", "7 frameworks x 5 conditions x 10 tester repetitions; 174,962 episodes, 499 or 500 per run"],
        ["Faults", "Reverse CEM elite ordering; dynamics delta x 0.9; ensemble member lock 0"],
        ["Runtime", "5 saved runtime IDs; not one homogeneous GPU; full metadata S21"],
    ], "Actual A/B campaign manifests and subject settings are hash-bound and reconciled. CEM reverse elites selects the lowest predicted-return elites; the 0.2 elite fraction is unchanged. No probabilistic-variance head is claimed.", ["effective_campaign_configuration", "run_metrics"])

    t4 = []
    product["figure_data"]["F2"] = []
    for r in panel:
        if r["condition"] not in FAULTS:
            continue
        t4.append([r["condition"], r["fixed_cases"], r["internal_changed"], r["action_sequence_changed"], r["new_failures"], r["inherited_failures"]])
        for key, label in (("internal_changed", "Internal change"), ("action_sequence_changed", "Action divergence"), ("new_failures", "Fault fail / clean pass")):
            product["figure_data"]["F2"].append(dict(row=r["condition"], column=label, numerator=r[key], denominator=r["fixed_cases"], value=100*r[key]/r["fixed_cases"], status="SAVED_FIXED_PANEL", reason="Independent fixed starts; source-recorded final RNG equality; no new trace replay"))
    replace("T4", "Independent fixed-input fault-observability panel", [("condition", "Fault"), ("fixed_cases", "Fixed starts"), ("internal_changed", "Internal changes"), ("action_sequence_changed", "Action changes"), ("new_failures", "New failures"), ("inherited_failures", "Inherited failures")], t4,
            "Twelve preselected starts, not 12 independent defects; A/B copies counted once. All 12 saved final-RNG checks match per condition, but the full request/layout checks used for F3 are not part of this panel. Clean/sham have zero internal/action changes and one baseline failure each. Full panel and generated-cohort instrumentation have separate exports. This is not a framework detection matrix or APFD denominator.", ["independent_fixed_panel.case_rows"])
    product["figure_specs"]["F2"].update(column_order=["Internal change", "Action divergence", "Fault fail / clean pass"], caption=byid["T4"]["notes"])

    replace("T5", "Measurement, inference and claim rules", [("metric", "Metric / claim"), ("rule", "Rule"), ("status", "Disposition")], [
        ["Common FR", "Equal-weight run mean; actual 499/500 denominators. Fixed-controller generated-test failure exposure.", "Supported descriptive"],
        ["Common comparisons", "Independent run labels within shared source x single-runtime strata; pair-specific information weights; exact two-sided enumeration; unchanged 342-slot Holm family.", "Post-hoc conditional; 0 rejections"],
        ["Paired Friedman / Nemenyi / sign-flip", "Repetition labels are not matched blocks. Do not impose repeated-measures tests on independent framework streams.", "Not applicable to this tester design"],
        ["Uncertainty", "Sample SD/range retained. Overlap effect CIs withheld for singleton weighted cells. Source-only empirical bootstrap sensitivity is separately labelled.", "Not zero uncertainty"],
        ["APFD / APFD-time", "Independent panel exists but not the required common ordered test-by-distinct-fault matrix.", "Not estimable by design"],
        ["Efficiency", "Committed first-failure counts and attained prefixes; 349 first-failure active clocks have no prior missing tail.", "Scoped, not full end-to-end TTF"],
        ["Native tests", "Preserve each native decision rule and calibration unit, distinct from common FR multiplicity correction.", "Algorithm outcomes, not universal accuracy"],
        ["Mutation scores", "No eligible calibrated mutant set means undefined generator score, not zero.", "Native eligibility resolved"],
    ], "All replacements are documented post-campaign analyses of frozen evidence, not preregistration claims. Missing, inapplicable, inconclusive, underflow-zero and measured zero remain distinct.", ["statistical_contract", "native.rules", "fixed_panel.apfd_closure", "timing_summary"])

    # Correct full-cohort uncertainty labels: hardware-mixture intervals are not
    # homogeneous-platform or independent-agent confidence statements.
    for r in byid["S3"]["rows"]:
        r[5] = None
        if r[2]:
            r[6] = "DESCRIPTIVE_MEAN_SD; FULL_COHORT_MIXED_RUNTIME_CI_WITHHELD"
    byid["S3"]["notes"] = "Unweighted complete-run FR and sample SD. All 350 runs remain descriptive, including 11 mixed-runtime runs. Full-cohort CIs are withheld here because the hardware mixture is not a common homogeneous platform. Earlier 2,000-resample intervals are archived; 10,000-resample A/B-stratified empirical intervals are assumption-dependent sensitivity only. Degenerate CEM values do not establish zero population uncertainty."
    for r in product["figure_data"]["F1"]:
        if r["value"] is not None:
            r["interval95_percent"] = None
            r["reason"] += "; full-cohort hardware-mixture CI withheld; descriptive only"

    cases_by = groups(evidence["counterfactual_cases"], "framework", "condition")
    s4, cells = [], []
    for fw in FRAMEWORKS:
        for condition in FAULTS:
            rr = cases_by.get((fw, condition), [])
            if not rr:
                s4.append([fw, condition, 0, 0, None, None, None, None, "NOT_EVALUATED_SELECTED_CASES"])
                cells.append(dict(row=condition, column=fw, value=None, numerator=None, denominator=None, status="not_evaluated", missing_code="NE", reason="No selected saved-matched cases"))
                continue
            counts = [sum(r["fault_failure"] and not r["clean_failure"] for r in rr), sum(r["fault_failure"] and r["clean_failure"] for r in rr), sum(not r["fault_failure"] and r["clean_failure"] for r in rr), sum(not r["fault_failure"] and not r["clean_failure"] for r in rr)]
            s4.append([fw, condition, len({r["parent_store_id"] for r in rr}), len(rr), *counts, "SAVED_STRONG_MATCH_VERDICT_VERIFIED"])
            cells.append(dict(row=condition, column=fw, numerator=counts[0], denominator=len(rr), value=100*counts[0]/len(rr), status="SAVED_STRONG_MATCH_SELECTED_CASES", reason="Source-recorded strong matching and exact scalar links; no fresh raw trace replay", inherited_failures=counts[1], fault_pass_clean_fail=counts[2], both_pass=counts[3]))
    replace("S4", "Selected saved-matched failure attribution", [("framework", "Framework"), ("condition", "Fault"), ("parent_stores", "Parent stores"), ("selected_cases", "Cases"), ("induced", "Induced"), ("inherited", "Inherited"), ("opposite", "Fault pass / clean fail"), ("both_pass", "Both pass"), ("status", "Matching evidence")], s4,
            "359 recovered terminal summaries and 4,228 cases exactly match compact hash commitments and episode scalar links. Source-recorded initial-state, full-request, before/after RNG and planner-draw checks all pass. Full trace arrays were not replayed here. Cases were selected, not randomly sampled; induced/inherited attribution is restricted to these saved pairs, not full-population sensitivity or detector accuracy. Native/scoped parents remain distinct from the seven-framework common cohort.", ["counterfactual_cases", "counterfactual_terminal_bindings"])
    product["figure_data"]["F3"] = cells
    product["figure_specs"]["F3"]["caption"] = byid["S4"]["notes"]

    morph_by = groups(guidance["tables"]["mdpmorph_relation_run_results"], "condition", "relation")
    threshold_by = {r["relation"]: r for r in guidance["tables"]["mdpmorph_numeric_thresholds"]}
    s9 = []
    for (c, relation), rr in sorted(morph_by.items()):
        tr = threshold_by[relation]
        s9.append([c, relation, sum(r["groups"] for r in rr), sum(r["pass"] for r in rr), sum(r["violated"] for r in rr), tr["threshold"], tr["direction"], "Verified numeric decisions; stochastic calibrated variant"])
    replace("S9", "MDPMorph numeric thresholds and relation outcomes", [("condition", "Condition"), ("relation", "Relation"), ("decisions", "Decisions"), ("pass", "Pass"), ("violated", "Violated"), ("threshold", "Threshold"), ("direction", "Direction"), ("scope", "Scope")], s9,
            "All 45,000 numeric decisions agree with the shared nine thresholds and terminal totals: 42,963 pass and 2,037 violated. Calibration used 16 fitting inputs and 4 held-out inputs (240/60 executions). The 12 detailed held-out rows remain optional missing evidence; zero fitted-reference alarms are not independent FPR. Native deterministic-policy theorems are not claimed for stochastic PETS. All exact threshold and per-run rows are in full_precision/.", ["mdpmorph_numeric_thresholds", "mdpmorph_relation_run_results"])
    replace("S10", "Verified GMBT guidance and adaptation", [("item", "Guidance item"), ("value", "Saved evidence / interpretation")], [
        ["Variant", "GMBT_corrected_discrete_novelty_score_function"], ["Validated runs", 50],
        ["Joint updates", "7/run; 350 total"], ["Nonzero novelty updates", "3-7/run; all 50 runs exercised nonzero guidance"],
        ["Generated / normal episodes", "244 / 256 per run"], ["Generated after first nonzero guide", "212 per run"],
        ["Evidence", "All terminal summaries match original chunks and projected commitments; per-event guidance telemetry reconciled"],
        ["Fidelity", "Explicit on-policy reverse-path score-function estimator with return-to-go credit assignment; report this implemented adaptation, not unchanged author artifact"],
        ["Unfinished cycle", "20 generated + 32 normal episodes in final partial cycle; fixed 500-episode budget boundary, not an incomplete tester run"],
        ["Limit", "Guidance was exercised; no unguided ablation establishes its incremental benefit"],
    ], "This closes the former guidance-telemetry gap. Retain estimator and credit-assignment details in the methods; high FR alone was not used as proof of guidance.", ["gmbt_guidance_runs", "gmbt_joint_optimizer_updates"])

    ss = stats["tables"]["condition_summary"]
    replace("S11", "Independent-run exact overlap inference", [("condition", "Condition"), ("original_family_slots", "Planned"), ("computed_overlap_contrasts", "Computed"), ("held_slots", "Held"), ("allocation_count_range", "Allocations"), ("Holm_rejections_at_0p05", "Holm rejects"), ("global_Holm_family_size", "Family"), ("effect_CIs_withheld_singleton", "CI withheld")], ss,
            "Documented post-hoc exact independent-label permutations within shared source A/B x exact single-runtime ID. Normalized pair weights proportional to nL*nR/(nL+nR) are outcome-independent. All 342 original slots are retained, including 237 held slots with p=1 only for adjustment, not observed p-values. No contrast rejects at alpha .05. With at most 4,320 allocations, even 1/4,320 exceeds .05/342; rejection is resolution-limited, not evidence of equivalence or a post-hoc power estimate. The 350-run descriptive cohort is unchanged. This is observational, conditional on within-stratum exchangeability, not randomized assignment. All overlap CIs are withheld for singleton weighted cells. Original paired tests are superseded; source-only mixed-runtime sensitivity is archived separately.", ["hardware_overlap_statistics", "HARDWARE_OVERLAP_CONTRACT"])
    valid_stats = [r for r in stats["tables"]["hardware_overlap_comparisons"] if r["exact_two_sided_p"] is not None]
    replace("S12", "Pair-specific effects and corrected comparisons", [("condition", "Condition"), ("left_framework", "Left"), ("right_framework", "Right"), ("n_left_overlap", "nL"), ("n_right_overlap", "nR"), ("overlap_FR_difference_percentage_points", "FR L-R (pp)"), ("overlap_weighted_cliffs_delta", "Weighted stratum Cliff delta"), ("exact_two_sided_p", "Exact p"), ("holm_adjusted_p", "Holm p")], valid_stats,
            "105 eligible within-condition pairs; each pair has its own provenance-defined overlap (5-10 runs per side), not a full-ten-run common estimand. Positive differences mean more generated tests failed on the left. P-values condition on the stated within-stratum exchangeability null. None is an independent-agent effect, unique-defect yield or native accuracy. All 342 slots, exclusions, weights, exact p fractions and held reasons are in statistics/; no CIs are printed because each weighted comparison includes a singleton cell.", ["hardware_overlap_comparisons", "hardware_overlap_strata", "hardware_overlap_exclusions"])

    timing_by = groups([r for r in evidence["timing_rows"] if r["comparison_candidate"]], "framework")
    first_by = groups(prefix["first_failure_physical_rows"], "framework")
    s13, s14 = [], []
    for fw in FRAMEWORKS:
        rr, pp = timing_by.get((fw,), []), first_by.get((fw,), [])
        s13.append([fw, len(rr), len(pp), median(r["first_failure_charged_evaluation_count"] for r in pp), sum(r["first_failure_recorded_active_clock_no_prior_tail"] for r in rr), median(r["first_failure_recorded_active_seconds"] for r in rr if r["first_failure_recorded_active_clock_no_prior_tail"]), 0])
    replace("S13", "First-failure counts and recorded active clocks", [("framework", "Framework"), ("common_runs", "Common runs"), ("events", "Count-verified events"), ("median_count", "Median committed count"), ("no_prior_tail", "Clock without prior tail"), ("median_active", "Pooled median active seconds"), ("end_to_end", "End-to-end TTF measurements (n)")], s13,
            "All 350 common runs have observed first failures. Active-clock medians pool conditions and runtime profiles, use only no-prior-tail observations, and are descriptive, not a speed ranking or an unbiased full-run timing sample. MDPMorph B/clean/rep9 has only a lower bound of 204.40711070799443 seconds before its first event. A later interruption can leave first-failure time observed while total active time is incomplete. Full end-to-end TTF is not available; zero in its coverage column counts available measurements, not zero elapsed time.", ["prefix.first_failure_physical_rows", "timing_rows"])
    for key, rr in sorted(groups([r for r in evidence["timing_rows"] if r["comparison_candidate"]], "framework", "source", "condition").items()):
        closed = [r for r in rr if r["closed_recorded_active_method_wall_seconds"] is not None]
        s14.append([*key, len(rr), len(closed), median(r["closed_recorded_active_method_wall_seconds"] for r in closed), sum(r["mixed_session_hardware"] for r in rr), sorted({h for r in rr for h in r["session_hardware_ids"]})])
    replace("S14", "Recorded common-run active costs, stratified by source", [("framework", "Framework"), ("source", "Source"), ("condition", "Condition"), ("runs", "Runs"), ("closed", "Closed clocks"), ("median_seconds", "Median active seconds"), ("mixed", "Mixed runtime"), ("runtime_ids", "Runtime identities")], s14,
            "332/350 closed recorded MethodContext active clocks. These summaries may still contain different single-runtime profiles within a source; exact per-run runtime IDs and exclusive ledgers are exported. Do not interpret the pooled descriptive medians as controlled speed comparisons. Original episode-exclusive component sums are separately preserved; never add nested/overlapping clocks. Shared training/preparation/import allocation and interruption tails are not included.", ["timing_rows", "recorded_session_costs"])
    incomplete = [r for r in evidence["timing_rows"] if r["comparison_candidate"] and (r["closed_recorded_active_method_wall_seconds"] is None or r["mixed_session_hardware"])]
    replace("S15", "Common-run cost limitations and runtime transitions", [("framework", "Framework"), ("source", "Source"), ("condition", "Condition"), ("tester_rep", "Rep"), ("recorded_session_receipts_closed", "Receipts closed"), ("first_failure_recorded_active_clock_no_prior_tail", "First clock observed"), ("mixed_session_hardware", "Mixed runtime"), ("store_id", "Store identity")], incomplete,
            "Exact store IDs and session rows are exported. Every observed session receipt is present; unresolved values reflect genuine historical tails/coverage rather than a missing metadata file. Outside the common cohort, STARLA A/member0/rep3 is record-complete (500 evaluations) but final-session cost-incomplete (499 in its running receipt). No new episode or receipt repair is required for that disposition.", ["timing_rows", "STARLA_resolution"])
    cells = []
    for fw in FRAMEWORKS:
        rr = timing_by.get((fw,), [])
        for key, label in (("closed_recorded_active_method_wall_seconds", "Closed active clock"), ("first_failure_recorded_active_clock_no_prior_tail", "First clock without prior tail"), ("mixed_session_hardware", "Mixed runtime")):
            n = sum(r[key] is not None if key.endswith("seconds") else r[key] is True for r in rr)
            cells.append(dict(row=label, column=fw, value=100*n/len(rr) if rr else None, numerator=n if rr else None, denominator=len(rr) if rr else None, status="OBSERVED" if rr else "outside_common", missing_code="" if rr else "OUT", reason="Common-run clock coverage, not complete end-to-end cost"))
    product["figure_data"]["SF3"] = cells
    product["figure_specs"]["SF3"].update(row_order=["Closed active clock", "First clock without prior tail", "Mixed runtime"], caption="332 closed active clocks, 349 first-failure clocks without prior tail, 11 mixed-runtime runs; overlapping indicators across the 350 common runs. Not a speed ranking.")
    product["figure_specs"]["SF2"]["caption"] += " Recovered session clocks support 349 recorded-active first-failure observations (S13), not full end-to-end TTF."

    s18 = []
    for r in native["tables"]["rlmutation_first_order_summary"]:
        s18.append(["RLMutation", r["configuration"], r["training_blocks"], r["native_environments"], r["native_killed_environments"], r["native_not_killed_environments"], 0, r["selected_for_HOM_parent_set"], r["native_state"]])
    for r in native["tables"]["muprl_configuration_calibration"]:
        s18.append(["μPRL", r["configuration"], r["observed_pairs"], r["eligible_pairs"], r["killed_pairs_numerator"], r["not_killed_eligible_pairs"], r["weaker_original_pairs_excluded"], r["selected_for_generator_comparison"], r["classification"]])
    replace("S18", "Native mutant killing and selection dispositions", [("framework", "Method"), ("configuration", "Configuration"), ("blocks", "Blocks"), ("denominator", "Env. / eligible pairs"), ("killed", "Killed"), ("not_killed", "Not killed"), ("excluded", "Weaker exclusions"), ("selected", "Selected"), ("disposition", "Disposition")], s18,
            "RLMutation: 10 configurations in 7 operator families, 9 boundary environments, 10 training blocks; eight killed in all 9, ILF_l1/PAC_tanh in none. No nontrivial FO/HOM parents, so no HOM results is a completed native outcome. μPRL: 10 configurations in 2 operator families; one killed pair (NEI_online_2/block2), two weaker-original exclusions, zero configurations at the >=0.5 population killability threshold. No eligible generator set means strong/weak scores and sensitivity are null. Native units are not common tester repetitions. All 90 GLM, 28 boundary-search and 100 μPRL pair tests are supplied; 37 first-order plus one boundary-search p-values are stored numerical-underflow zeros. Each GLM group has 10 training-block mean scores, not independent episode replicates. Source GLM/power and paired diagnostics remain separate. M/Ra consumer overlap prevents interpreting 10 labels as 10 distinct effective faults.", ["native_closure.tables", "native_closure.rules"])

    close_rows = [["Data integrity", "CLOSED", "6,072 archive files; 995 compact stores / 576,277 records verified"],
                  ["Native omitted arrays", "CLOSED", "90 RLMutation tests, 28 search decisions and 100 μPRL pair details recovered"],
                  ["GMBT guidance", "CLOSED", "50/50 runs exercised nonzero score-function guidance"],
                  ["MDPMorph testing", "CLOSED", "9 thresholds and 45,000 numeric decisions reconciled"],
                  ["STARLA final-session dispute", "CLOSED_SCOPED", "500 records complete; final-session cost remains incomplete; common eligibility unchanged"],
                  ["Analysis / reporting", "COMPLETE_WITH_DECLARED_SCOPE", "All shared table/figure slots, native details and post-hoc statistics generated; no experimental rerun"]]
    close_rows += [[r["id"], r["classification"], r["issue"] + " " + r["required_action"]] for r in limits]
    replace("S19", "Publication closure and explicit exclusions", [("item", "Item"), ("status", "Disposition"), ("reason", "Evidence / manuscript instruction")], close_rows,
            "A closed limitation is not a missing experiment and must not be hidden. The optional MDPMorph held-out rows may enrich calibration reporting; without them, held-out alarm estimates are withheld. Scientific author approval and integration with the remaining configurations are outside this saved-data computation.", ["evidence_closure", "native_closure", "hardware_overlap_statistics", "fixed_panel"])
    for r in byid["S20"]["rows"]:
        if r[0] == "STARLA unresolved unit":
            r[:] = ["STARLA record/cost disposition", "A/member_lock_0/tester_rep3", "Record-complete 500 evaluations; final session running at 499. Cost remains incomplete; no evidence mutation."]
    byid["S20"]["rows"] += [["Recovered metadata archive", evidence["verification"]["audit_export_manifest_sha256"], "All 6,072 manifested files checked; binds later ordered plan"], ["Strong selected CF verdicts", 4228, "All request/draw verdicts and scalar links verified; original raw arrays not replayed"]]
    hw = []
    for r in ev["hardware_profiles"]:
        h = next(s["hardware"] for s in evidence["session_rows"] if s["hardware_id"] == r["hardware_id"])
        hw.append([r["hardware_id"], r["device"], h["cpu_count"], r["python"], r["packages"], r["saved_session_receipts"]])
    replace("S21", "Recorded experimental runtime identities", [("hardware_id", "Runtime ID"), ("device", "Device"), ("cpus", "CPUs"), ("python", "Python"), ("packages", "Recorded packages"), ("sessions", "Receipts")], hw,
            "Five exact identities, not collapsed by GPU marketing name. Each has torch_threads=1, CUDA 13.0 and Linux 6.6.159+ / glibc 2.39 in the saved metadata. IDs include platform/packages/CPU count/GPU memory, not physical GPU UUID. Runtime differences remain within A/B. Current report-runtime versions are separately recorded; do not install original experimental packages just to regenerate these analyses.", ["session_rows.hardware"])
    for row in byid["S22"]["rows"]:
        if row[0] in HISTORICAL_TABLES:
            row[0] = "historical_" + row[0]
    byid["S22"]["notes"] += " Files prefixed historical_ preserve original projection status, old intervals, population omission flags or paired-test assumptions for audit only. They are superseded by statistics/, native_recomputation/, native_score_refits/, evidence/ and S19; they are not current closure or confidence-interval conclusions. Original source JSON remains unmodified in archive/."
    training = [["Testing", "Study seed / repeats", f"{sc['seed']}; A reps 1-5 and B reps 6-10; independent context-derived streams"],
                ["Subject", "Model", subject["agent"]], ["Subject", "Architecture", subject["effective_architecture"]],
                ["Planner", "Effective numeric configuration", planner], ["Planner", "Reward and sampling", [subject["reward_timing"], subject["ensemble_sampling"]]],
                ["Training", "Source-recorded defaults", sc["training_defaults"]], ["Training", "Origin", sc["training_origin"]],
                ["Indago", "Transfer request", sc["method_settings"]["Indago"]], ["Native", "Required independent training blocks", sc["native_population_required"]],
                ["Lineage", "Corrected C population", "Imports blocks 1-9; adds block 10; do not count imported training twice"],
                ["No opponent", "Pendulum", "No Connect Four opponent or Taxi planning settings imported"],
                ["Snapshot identifiers", "Scientific / source / subject", [cfg["scientific_config_id"], cfg["source_id"], cfg["subject_id"]]]]
    replace("S23", "Effective training, inference and seed contract", [("section", "Section"), ("setting", "Setting"), ("value", "Saved actual contract")], training,
            "Campaign manifests, checkpoint metadata and supplied source settings are reconciled; historical model loading is separate from bounded native retraining. The saved controller is not a probabilistic variance-head PETS implementation. Common tester repetition is not independent model-training replication. Full JSON and source definitions preserve exact values and provenance.", ["effective_configuration", "native.training_asset_consumer_ledger"])

    # Replace stale high-level inventories while retaining original analysis in
    # archive/ for audit, never silently treating old limitations as current.
    derived["closure_limitations"] = limits
    for t in product["tables"]:
        for a in product["alignment"]:
            if a["id"] == t["id"]:
                a.update(title=t["title"], status=t["status"], rows=len(t["rows"]), source_tables=t["source_tables"])
    product["summary"].update(saved_data_analysis_complete=True, new_significance_tests=True,
                              all_required_publication_analyses_completed=True,
                              scientific_validity_finalized=False,
                              optional_mdpmorph_heldout_details_missing=True,
                              publication_ready="SUPPORTED_CLAIMS_WITH_DOCUMENTED_LIMITS")
    product["version"] = "pets_publication_closure_tables_v2"
    return product, derived, ev, panel
