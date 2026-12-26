"""Fill observed display values from the already verified CSV calculations."""

from __future__ import annotations

from collections import Counter
import copy
import math
import re
import statistics


def word(value):
    names = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
             "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
             "eighteen", "nineteen")
    if isinstance(value, int) and 0 <= value < len(names):
        return names[value]
    if isinstance(value, int) and 20 <= value < 100:
        tens = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
        return tens[value // 10] + ("-" + names[value % 10] if value % 10 else "")
    return str(value)


def refresh(data, tables, base, amendments, closure, observations, store, modules):
    tm = {table["id"]: table for table in tables}
    starla = amendments["starla"]
    jobs = store.get("starla_job_summaries")
    expected = store.get("archives/starla/STARLA_EXPECTED_JOBS")
    runs = starla["per_run"]
    n = len(runs)
    statuses = Counter(row["status"] for row in jobs)
    games = sum(row["common_fr_eligible_games"] for row in runs)
    physical = [row["common_fr_eligible_games"] for row in runs]
    raw_mdp = store.get("archives/native_closure/mdpmorph/summary")
    raw_cusum = store.get("archives/native_closure/cusum/stage_result")["report_validation"]["aggregate"]
    raw_mu = store.get("archives/muprl/muprl/muprl_saved_evidence_closure")
    native, mu = amendments["native_closure"], amendments["muprl"]
    mdp, cusum = native["mdpmorph"], native["cusum"]
    mdp.update(jobs=sum(row["index_complete"] for row in raw_mdp["jobs"]),
               pairs=sum(row["metamorphic_pairs_verified"] for row in raw_mdp["jobs"]),
               pair_violations=sum(row["pair_violations"] for row in raw_mdp["jobs"]))
    mdp["pair_violation_rate"] = mdp["pair_violations"] / mdp["pairs"] if mdp["pairs"] else None
    cusum.update(datasets=len(raw_cusum["datasets"]), fits=sum(raw_cusum["fit_reasons"].values()),
                 valid_native_decisions=raw_cusum["native_decisions_available"])
    configs = raw_mu["checks"]["native_training_replay_and_filters"]["calibration"]["configurations"]
    mu.update(matched_training_blocks=len(raw_mu["blocks"]), calibration_pairs=sum(len(c["pair_audits"]) for c in configs),
              retained_configurations=sum(c["selection_eligible"] for c in configs))
    starla["selector_degeneracy"]["runs"] = n
    data["revision"]["selector_degeneracy"]["runs"] = n
    for row in starla["common_summaries"]:
        row["eligible_games"] = sum(r["common_fr_eligible_games"] for r in runs if r["condition"] == row["condition"])
    for row in starla["symptoms"] + starla["all_game_symptoms"]:
        if row["count"] is not None:
            row["eligible_games"] = sum(r["common_fr_eligible_games"] for r in runs if r["condition"] == row["condition"])
            row["rate"] = row["count"] / row["eligible_games"]
    for row in data["symptoms"]:
        if row["framework"] == "STARLA" and row["count"] is not None:
            row["eligible_games"] = sum(r["common_fr_eligible_games"] for r in runs if r["condition"] == row["condition"])
            row["rate"] = row["count"] / row["eligible_games"]

    stat = closure["statistics"]
    lookup = {(r["framework"], r["condition"]): r for r in stat["descriptives"] if r["endpoint"] == "failure_rate"}
    for row in data["common"]:
        fresh = lookup.get((row["framework"], row["condition"]))
        if fresh is None:
            continue
        for field, source in [("mean_fr", "mean"), ("sd_fr", "sd"), ("ci_lower", "ci_lower"), ("ci_upper", "ci_upper")]:
            if not math.isclose(row[field], fresh[source], rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError("Fresh common statistic differs from verified presentation")
            row[field] = fresh[source]
        row["mean_sd_display"] = f"{row['mean_fr']:.4f} +/- {row['sd_fr']:.4f}"
        row["interval_display"] = f"[{row['ci_lower']:.4f}, {row['ci_upper']:.4f}]"
        if row["framework"] == "STARLA":
            group = [r for r in runs if r["condition"] == row["condition"]]
            row.update(n_complete_runs=len(group), selected_jobs=len(group),
                       eligible_games=sum(r["common_fr_eligible_games"] for r in group),
                       physical_min=min(r["common_fr_eligible_games"] for r in group),
                       physical_max=max(r["common_fr_eligible_games"] for r in group))

    clock = next(row for row in data["ttf_summary"] if row["framework"] == "STARLA")
    events = [row for row in runs if row["TTF_execution_index"] is not None and not row["TTF_right_censored"]]
    clock.update(jobs=n, event_observed=len(events), right_censored=sum(row["TTF_right_censored"] for row in runs),
                 unavailable=sum(row["TTF_execution_index"] is None and not row["TTF_right_censored"] for row in runs),
                 median_event_execution=statistics.median(row["TTF_execution_index"] for row in events) if events else None)
    for row in data["timing_coverage"]:
        if row["framework"] == "STARLA":
            row["jobs"] = sum(job["unit"] == ("tester_run" if row["cohort"] == "main" else "auxiliary") for job in expected)
    for row in tm["T1"]["rows"]:
        if row["item"] == "Current STARLA descriptive cohort":
            row["value"] = f"{statuses['complete']} complete selector-v2 jobs; {games:,} primary games"
    for row in tm["T3"]["rows"]:
        if row["framework"] == "STARLA":
            row.update(complete=statuses["complete"], inconclusive=statuses["inconclusive_data"],
                       common=f"{sum(r['common_fr_eligible_games'] > 0 for r in runs)} v2 jobs with common games")
    for row in tm["S2"]["rows"]:
        if row["framework"] == "STARLA":
            row.update(planned_jobs=len(expected), completed_jobs=statuses["complete"],
                       inconclusive_jobs=statuses["inconclusive_data"], physical_executions=games,
                       common_eligible_games=games, physical_min=min(physical), physical_max=max(physical))
    new_counterparts = sum(row["independent_counterfactual_games_new"] for row in runs)
    cached_counterparts = sum(row["independent_counterfactual_games_reused"] for row in runs)
    tm["S2"]["notes"] = (f"Current primary procedure views: original export for other frameworks; selector-v2 replaces original STARLA rows. Its {games:,} primary games exclude {new_counterparts:,} new counterpart games, {cached_counterparts:,} cached lookups and {starla['calibration']['inherited_games']:,} inherited calibration games; those work scopes remain separate. Do not sum rows into an independently verified new campaign receipt.")
    for row in tm["S16"]["rows"]:
        if row["framework"] == "STARLA":
            row["selected_jobs"] = sum(r["condition"] == row["condition"] for r in runs)

    deg = starla["selector_degeneracy"]
    premise = mdp["premise"]
    method = starla["executed_config"]["methods"]["STARLA"]
    notes = {
        "STARLA": (f"{statuses['complete']} completed jobs, sharing inherited condition-specific calibration. {deg['constant_RF_probability_runs']}/{n} guided probability sequences are constant; {deg['guided_all_zero_feature_episodes']:,}/{deg['guided_episodes']:,} guided episodes have all-zero abstraction features. High common FR does not establish useful classifier guidance or full author-artifact equivalence."),
        "MDPMorph": (f"{mdp['pairs']:,} same-state/same-random-tape pairs had {word(mdp['pair_violations'])} recorded violations. Changing the seed changes actions in {premise['different_seed_action_disagreement_cases']}/{mdp['premise_cases']} premise cases and policy vectors in {premise['different_seed_policy_vector_disagreement_cases']}/{mdp['premise_cases']}; state-only determinism is not established. The tolerance is domain-specified, not trained. Omitted relations remain not evaluated; systematic repeatable defects can pass."),
        "CUSUM-RL": (f"Later declared representation/splits/budget: {cusum['datasets']} datasets, {cusum['fits']} attempted fits, "
                     + ("no identified fit or available native decision" if cusum['identified_fits'] == 0 and cusum['valid_native_decisions'] == 0 else f"{cusum['identified_fits']} identified fits and {cusum['valid_native_decisions']} available native decisions")
                     + ". This is inconclusive feasibility, not zero native fault detection; author-core equivalence remains unestablished. Changed opponents do not establish the target Q* alternative."),
        "μPRL": (f"{word(mu['matched_training_blocks']).capitalize()} matched training blocks and {word(len(mu['configurations']))} mutation configurations yield {word(mu['calibration_pairs'])} calibration comparisons, {word(mu['native_calibration_alarms'])} native calibration alarms and "
                 + ("no retained configuration" if not mu['retained_configurations'] else f"{mu['retained_configurations']} retained configurations")
                 + ". Generator adequacy, mutation scores and sensitivity are unmeasured, not zero. Likely-equivalent is a filter category, not proved equivalence. SDF affects training under the common evaluation discount 1.0.")}
    for row in data["fidelity"]:
        framework = row["framework"]
        if framework in notes:
            old = row["adaptations"]
            row.update(adaptations=notes[framework], claim_boundary=notes[framework])
            row["limitations"] = [notes[framework] if value == old else value for value in row["limitations"]]
            if framework == "STARLA":
                row["implemented_procedure"] = f"Corrected nondominated selector-v2 with {method['population_size']} initial and {method['evaluation_cap'] - method['population_size']} guided primary games per job; task-specific abstraction/RF feedback."
    fmap = {row["framework"]: row for row in data["fidelity"]}
    for row in tm["T3"]["rows"]:
        if row["framework"] in notes:
            row["limitation"] = notes[row["framework"]]
    for row in tm["S1"]["rows"]:
        if row["framework"] in notes:
            source = fmap[row["framework"]]
            row.update(adaptation=source["adaptations"], procedure=source["implemented_procedure"], limitations=source["limitations"])
    tm["S9"]["notes"] = (f"Each pair contributes to MR4 and MR5; do not add relation checks as independent pairs. Later saved-premise verification corroborates {mdp['pairs']:,} pairs with {word(mdp['pair_violations'])} violations, not an additional {mdp['pairs']:,} pairs. Different random tapes changed actions in {premise['different_seed_action_disagreement_cases']}/{mdp['premise_cases']} and policy vectors in {premise['different_seed_policy_vector_disagreement_cases']}/{mdp['premise_cases']} premise cases. Systematic repeatable defects can pass.")
    reasons = cusum["fit_reasons"]
    for row in data["revision"]["native_amendments"]:
        if row["framework"] == "MDPMorph":
            row.update(unit=f"{mdp['pairs']:,} coupled MR4/MR5 pairs", outcome=f"{mdp['pair_violations']:,} observed pair violations")
        elif row["framework"] == "CUSUM-RL":
            row.update(unit=f"{cusum['datasets']} datasets / {cusum['fits']} attempted fits", outcome=f"{cusum['valid_native_decisions']} valid native decisions; inconclusive")
            row["interpretation"] = f"{reasons['singular_or_uncovered_sieve_design']} support/rank failures, {reasons['FQI_nonconvergence']} nonconvergences and {reasons['FQI_nonfinite']} nonfinite fits. Native effectiveness and false-positive rate unavailable, not zero."
        elif row["framework"] == "μPRL":
            row.update(unit=f"{mu['calibration_pairs']} calibration comparisons / {len(mu['configurations'])} configurations", outcome=f"{mu['native_calibration_alarms']} calibration alarms; {mu['retained_configurations']} retained configurations")

    for row in tm["S12"]["rows"]:
        pairs = [p for p in stat["pairwise"] if row["framework"] in (p["left"], p["right"])]
        if pairs:
            valid = sum(p["pvalue"] is not None for p in pairs)
            unavailable_time = sum(p["endpoint"] == "wall_seconds" and p["pvalue"] is None for p in pairs)
            row["status"] = f"{valid} non-time contrasts available; {unavailable_time} time contrasts unavailable"
    valid_pairs = sum(r["pvalue"] is not None for r in stat["pairwise"])
    time_pairs = sum(r["endpoint"] == "wall_seconds" and r["pvalue"] is None for r in stat["pairwise"])
    valid_omnibus = sum(r["pvalue"] is not None for r in stat["omnibus"])
    time_omnibus = sum(r["endpoint"] == "wall_seconds" and r["pvalue"] is None for r in stat["omnibus"])
    protocol = stat["closure_summary"]["protocol"]
    common_methods = {r["framework"] for r in stat["runs"]}
    run_support = {r["n"] for r in stat["descriptives"] if r["endpoint"] == "failure_rate"}
    if len(run_support) != 1:
        raise ValueError("Common descriptive supports differ")
    common_n = run_support.pop()
    mdpfuzz_games = {r["common_eligible_executions"] for r in stat["runs"] if r["framework"] == "MDPFuzz"}
    if len(mdpfuzz_games) != 1:
        raise ValueError("Recorded MDPFuzz denominators differ")
    tm["S3"]["notes"] = (f"Unweighted complete-run FR, sample SD and pointwise 95% percentile bootstrap intervals ({protocol['bootstrap_resamples']:,} run-level resamples). All {word(len(common_methods))} eligible implementations have {word(common_n)} runs per condition. Corrected STARLA-v2 intervals are recomputed; unchanged-method means/SD/intervals reconcile with the original export. MDPFuzz uses its actual {mdpfuzz_games.pop()}-game denominator, not {method['evaluation_cap']}. These are fixed-subject tester repetitions, not independently trained agents or simultaneous intervals. Other roles are reported separately below; no native-role fraction is inserted into common FR.")
    family_sizes = {r["planned"] for r in stat["families"]}
    if len(family_sizes) != 1:
        raise ValueError("Original family sizes differ")
    tm["S11"]["notes"] = (f"The original {len(stat['pairwise'])} planned contrasts remain in {len(stat['families'])} condition/endpoint families of {family_sizes.pop()} pairs. All {valid_pairs} non-time contrasts are recomputed using independent tester runs; {time_pairs} hardware-incomparable time contrasts remain unavailable. The recorded primary endpoint is distinct failing start cases, not distinct defects; FR is a recorded secondary endpoint. Exact independent-label mean-difference permutations, Cliff's delta, pointwise {protocol['bootstrap_resamples']:,}-resample bootstrap intervals and whole-family Holm correction (alpha .05) use the original calculation contract. Old STARLA is replaced, not pooled. Omnibus tests are exploratory Kruskal-Wallis and unadjusted across panels. Full contrasts and support are in current_pairwise_statistics.csv; this family table is not a stability ranking.")
    for row in tm["T5"]["rows"]:
        if row["metric"] == "Statistical unit":
            row["limit"] = (f"{word(common_n).capitalize()} independent tester runs conditional on the fixed subject and shared assets; not {word(common_n)} trained agents. Current families use corrected STARLA-v2 only; numerical exactness does not establish exchangeability or full method fidelity.")
    recovery = data["starla_observation_recovery"]
    recovery["recovered_symptom_cells"] = sum(r["framework"] == "STARLA" and r["condition"] in {"clean", "sham"} and r["count"] is not None for r in data["symptoms"])
    indago_missing = next(r["clock_missing_on_event"] for r in data["ttf_summary"] if r["framework"] == "Indago")
    tm["S13"]["notes"] = (f"Median execution index is among observed common-failure events, not a survival-adjusted estimate. All {recovery['eligible_clocks']} STARLA-v2 first-failure active marginal clocks are now available from the verified saved export. {word(indago_missing).capitalize()} Indago observed events still lack eligible clocks. These are not native-alarm clocks; no-common-endpoint jobs remain unavailable, not censored. Recovered clocks do not restore full cost-timer coverage or cross-framework hardware comparability. See the separate STARLA clock summary for values in seconds.")
    tm["S17"]["notes"] = (f"Overlapping observable labels, not underlying defects. Numerators count labels on common failing games; denominators are all common-eligible games. STARLA-v2 clean/sham labels are recovered from {recovery['primary_label_records']:,} verified saved primary-execution records. Fault-condition labels retain the prior saved counterpart-verdict source. No fresh independent episode replay was performed; historical STARLA symptoms are never substituted.")
    tm["S15"]["notes"] = tm["S15"]["notes"].replace("Fifty first-failure", f"{word(recovery['eligible_clocks']).capitalize()} first-failure")
    sdf = next(r for r in mu["configurations"] if r["configuration_id"].startswith("SDF"))
    nei = next(r for r in mu["configurations"] if r["configuration_id"].startswith("NEI"))
    tm["S18"]["notes"] = (f"The later retry verifies {mu['saved_assets_verified']} saved assets and {mu['physical_case_arm_records_verified']:,} case-arm records for calibration/filtering. SDF excludes {word(sdf['weaker_original_pairs'])} weaker-original pairs under the specified paper profile; NEI retains {word(nei['filter_eligible_pairs'])} eligible comparisons. Neither mutation configuration passes filtering. Likely-equivalent is not proven equivalence. An empty retained set leaves mutation scores, sensitivity and downstream generator adequacy unmeasured, not zero.")
    totals = {r["oracle"]: r for r in closure["oracle"]["closure_summary"]["current_totals"]}
    primary_runs = totals["declared_loss_or_illegal"]["available_runs"]
    loss_runs = totals["loss_only"]["available_runs"]
    fr_intervals = [r for r in stat["descriptives"] if r["framework"] == "STARLA" and r["endpoint"] == "failure_rate" and r["ci_lower"] is not None]
    case_intervals = [r for r in stat["descriptives"] if r["framework"] == "STARLA" and r["endpoint"] == "distinct_failing_cases" and r["ci_lower"] is not None]
    old_starla = next(r for r in base["source_tables"] if r["id"] == "T3")
    old_inconclusive = next(r["inconclusive"] for r in old_starla["rows"] if r["framework"] == "STARLA")
    for row in tm["S19"]["rows"]:
        name = row["item"]
        if name == "Original STARLA initialization outcomes":
            row["reason"] = f"{word(old_inconclusive).capitalize()} old inconclusive initializations remain historical. Selector-v2 completed all {statuses['complete']} jobs; this report did not perform that rerun."
        elif name == "Updated cohort significance comparisons":
            row["reason"] = f"{valid_pairs} non-time contrasts and {valid_omnibus} exploratory omnibus panels recomputed; all {len(stat['pairwise'])} original planned contrasts retained. All {time_pairs} time contrasts remain unavailable under the original hardware/clock gate. Original STARLA statistics remain historical only."
        elif name == "Common oracle rule sensitivity":
            row["reason"] = f"Primary loss-or-illegal and expanded common-plus-draw rules are available for {primary_runs} current common runs. Loss-only is now available for all {loss_runs} runs after the {recovery['complete_primary_label_jobs']} STARLA-v2 clean/sham runs were reconciled with explicit saved loss/illegal flags. Scores alone do not recover tactical labels or elapsed clocks. No games or thresholds were retuned."
        elif name == "Elapsed-time inference":
            row["reason"] = f"Current time comparisons are withheld: all {time_pairs} planned pairwise contrasts and {word(time_omnibus)} omnibus panels lack eligible complete-cohort hardware/clock support. Original mixed-hardware calculations remain historical only; no current elapsed-time p-value is asserted."
        elif name == "Corrected STARLA uncertainty intervals":
            support = {r["n"] for r in fr_intervals + case_intervals}
            if len(support) != 1:
                raise ValueError("Corrected interval supports differ")
            row["reason"] = f"{word(len(fr_intervals)).capitalize()} FR and {word(len(case_intervals))} distinct-failing-start pointwise mean intervals recomputed from {word(support.pop())} saved tester runs per condition."
        elif name == "STARLA-v2 primary clean/sham labels and discovery clocks":
            row["reason"] = f"The returned saved-observation export supplies {recovery['primary_label_records']:,} clean/sham primary-game records and {recovery['eligible_clocks']} eligible first-failure active marginal clocks. Saved verdicts, order, counts and pinned run identities reconcile. No new games or independent trajectory replay occurred. Full cost coverage and the {time_pairs} mixed-hardware time contrasts remain unavailable."

    tm["S3"]["rows"] = copy.deepcopy(data["common"])
    tm["S13"]["rows"] = copy.deepcopy(data["ttf_summary"])
    for tid in ["T1", "T3", "T5", "S1", "S2", "S3", "S9", "S12", "S13", "S16", "S18", "S19"]:
        tm[tid]["display_rows"] = copy.deepcopy(tm[tid]["rows"])
    from availability_audit import build_availability
    closure["availability"] = build_availability(data, tables, amendments)
    data["availability_audit"] = closure["availability"]
    data["source_tables"] = tables
    for key in ["common", "matched_summary", "symptoms", "ttf_summary", "timing_coverage", "native_summary", "native_roles", "panel", "opponents"]:
        data["evidence_scope_by_key"][key] = data["evidence_scope_by_key"].get(key, "Historical saved observations.") + " Available table reductions are freshly evaluated from retained CSV measurements; historical raw-index validation is not repeated."
    for result in data["rq_findings"]:
        for i, text in enumerate(result["findings"]):
            if text.startswith("S11/S12 now summarize"):
                result["findings"][i] = f"S11/S12 now summarize the current saved-data comparison: {valid_pairs} non-time contrasts across {word(len(common_methods))} compatible implementations, using the original planned families. This is not an {len(fmap)}-way native-effectiveness ranking. The native outcome panel separately reports recorded alarms, violations, passes and inconclusive decisions at their actual units."
            elif text.startswith("All 75 planned elapsed-time contrasts"):
                result["findings"][i] = f"All {time_pairs} planned elapsed-time contrasts remain unavailable because the complete cohorts do not satisfy hardware/clock comparability. This is a resolved eligibility decision, not a deferred p-value calculation."
            elif text.startswith("All 30 compatible common-cohort FR summaries"):
                count = sum(r["mean_fr"] is not None and r["ci_lower"] is not None and r["ci_upper"] is not None for r in data["common"])
                result["findings"][i] = f"All {count} compatible common-cohort FR summaries now have pointwise 95% run-bootstrap intervals. Between-method hypothesis tests are reported separately; their rejection counts do not measure stability."
    return {"status": "observed_display_values_from_csv_calculations",
            "current_common_descriptives": "Fresh unchanged saved_statistics output for every eligible framework/condition",
            "count_fields": ["T1", "T3", "S1", "S2", "S3", "S9", "S12", "S13", "S16", "S18", "S19", "native_verification_amendment", "native_outcome_overview"],
            "historical_metadata": "Archive incompleteness, trace replay, source identity, recorded runtime and schema-inventory receipts remain explicitly historical; they are not newly validated measurements.",
            "scientific_calculations_changed": False, "original_source_modified": False,
            "reference_output_used_as_calculation_input": False}


def figure_builder(function, data, io_view):
    """Keep the original renderer and derive its two observed caption counts."""
    original = function.__globals__["heatmap"]
    jobs = next(row["jobs"] for row in data["ttf_summary"] if row["framework"] == "STARLA")
    games = next(row["eligible_games"] for row in data["common"]
                 if row["framework"] == "STARLA" and row["condition"] == "clean")

    def heatmap(rows, row_order, column_order, output, stem, caption, **options):
        if stem == "SF2_connect4_first_event_status":
            caption, count = re.subn(r"(STARLA uses )\d+( completed selector-v2 jobs)",
                                     lambda match: f"{match[1]}{jobs}{match[2]}", caption)
            if count != 1:
                raise ValueError("Original first-event caption changed")
        elif stem == "SF4_connect4_clean_symptoms":
            caption, count = re.subn(r"(all )[\d,]+( eligible clean games)",
                                     lambda match: f"{match[1]}{games:,}{match[2]}", caption)
            if count != 1:
                raise ValueError("Original symptom caption changed")
        return original(rows, row_order, column_order, output, stem, caption, **options)

    return io_view(function, heatmap=heatmap)
