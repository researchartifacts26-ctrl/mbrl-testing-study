"""Fill measured display cells from the recalculated CartPole tables."""

import json


def words(value):
    value = int(value)
    small = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
             "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
             "eighteen", "nineteen")
    tens = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
    if 0 <= value < len(small):
        return small[value]
    if 20 <= value < 100:
        return tens[value // 10] + ("-" + small[value % 10] if value % 10 else "")
    return str(value)


def native_rows(data, report):
    claims = data["native_claims_all_conditions"]
    coverage = data["native_job_coverage"].set_index("framework_key")
    findings = data["native_audit"]["findings"]

    def count(fw, scope, column="record_count", unit=None):
        rows = claims[(claims.framework == fw) & (claims.scope == scope)]
        if unit is not None:
            rows = rows[rows.unit == unit]
        if rows.empty:
            raise ValueError("Missing native reporting cohort: " + fw + "/" + scope)
        return int(rows[column].sum())

    def jobs(fw, column="exported_tester_jobs"):
        return int(coverage.loc[fw, column])

    indago = coverage.loc["Indago"]
    if indago.blocked_missing_artifact != indago.planned_tester_jobs or indago.charged_physical_executions:
        raise ValueError("The saved Indago prerequisite wording no longer applies")
    cusum = count("CUSUM-RL", "dataset", unit="chronological_dataset")
    if count("CUSUM-RL", "dataset", "inconclusive") != cusum or count("CUSUM-RL", "dataset", "resolved_binary_denominator"):
        raise ValueError("The saved CUSUM inconclusive wording no longer applies")
    if jobs("DLBT", "inconclusive") != jobs("DLBT"):
        raise ValueError("The saved overall DLBT status wording no longer applies")
    prefix_count = count("STARLA", "native_unit", unit="STARLA_mutation_prefix")
    if count("STARLA", "native_unit", "inconclusive", "STARLA_mutation_prefix") != prefix_count:
        raise ValueError("The saved STARLA invalid-prefix wording no longer applies")
    gmbt = findings["GMBT"]
    noninitial = gmbt["fits"] - gmbt["initial_fits"]
    if noninitial != gmbt["noninitial_guidance_active"]:
        raise ValueError("The saved GMBT active-guidance wording no longer applies")
    morph = claims[(claims.framework == "MDPMorph") & (claims.scope == "native_unit") &
                   (claims.unit == "metamorphic_pair")].set_index("subtype")
    if set(morph.index) != {"MR2", "MR4", "MR5"} or morph.record_count.nunique() != 1:
        raise ValueError("The saved shared MDPMorph pair denominator no longer applies")
    morph_pairs = int(morph.record_count.iloc[0])
    alpha = findings["AlphaTest"]
    filt = data["native_muprl_filter"]
    scores = count("μPRL", "mutation_score", "numeric")
    if scores != len(data["native_muprl_mutation_scores"]):
        raise ValueError("Mutation score table and claim ledger disagree")

    text = {
        "AdaStop": ("Final sequential comparison", f"{count('AdaStop','native_unit','positive')} differences; {count('AdaStop','native_unit','negative')} non-rejections across {jobs('AdaStop')} jobs."),
        "F-Oracle": ("Trials; program suite", f"{count('F-Oracle','reward_policy_trial','positive')}/{count('F-Oracle','reward_policy_trial')} trial alarms; {count('F-Oracle','program_suite','positive')}/{count('F-Oracle','program_suite')} suite alarm. The two levels are not interchangeable."),
        "CUSUM-RL": (f"{words(cusum).capitalize()} chronological dataset", f"{words(count('CUSUM-RL','dataset','inconclusive')).capitalize()} inconclusive support/fitting result; no binary stationarity verdict."),
        "DLBT": ("Final directional goals", f"{count('DLBT','final_goal','positive')}/{count('DLBT','final_goal')} goals detect a difference; {count('DLBT','final_goal','inconclusive')} inconclusive. All {jobs('DLBT','inconclusive')} overall jobs are inconclusive."),
        "QD-Testing": ("MAP-Elites archive", f"{count('QD-Testing','job_diagnostic',unit='archive_measurement')} final archive diagnostics; common task FR is reported separately. Occupancy/elites are not distinct defects."),
        "STARLA": ("Replayed candidates", f"{count('STARLA','native_unit','positive','actually_replayed_STARLA_candidate'):,} positive, {count('STARLA','native_unit','negative','actually_replayed_STARLA_candidate'):,} negative, {count('STARLA','native_unit','inconclusive','actually_replayed_STARLA_candidate'):,} invalid/unresolved. Another {prefix_count:,} invalid mutation-prefix records are separate."),
        "Indago": ("Prerequisite status", f"All {jobs('Indago','planned_tester_jobs')} planned jobs blocked by missing compatible chronological training history; no native outcome."),
        "AlphaTest": ("Adaptation points / blocks", f"{alpha['adaptation_points']} measured points; {alpha['adapted']}/{alpha['continuation_blocks']} block-level adaptation successes; {alpha['regressions']}/{alpha['regression_denominator']} eligible regressions; {words(alpha['frontier_pairs'])} bounded frontier. Not a generic alarm rate."),
        "NR-RL": ("Paired robustness profile", f"{count('NR-RL','native_unit','numeric','paired_robustness_profile'):,} numeric profile results; no generic binary native alarm is defined."),
        "SBF": ("Reference and performance pairs", f"{count('SBF','native_unit',unit='DFS_reference')} DFS-reference records; {count('SBF','native_unit','numeric','reference_policy_performance_pair'):,} numeric performance comparisons. Search/reference results are not correctness proofs."),
        "MDPFuzz": ("Corpus/crash diagnostics", f"{count('MDPFuzz','job_diagnostic',unit='corpus_measurement')} final corpus measurements; common task FR reported separately. Corpus crashes are not independently identified defects."),
        "pi-Fuzz": ("Relaxation case", f"{count('pi-Fuzz','native_unit','positive'):,}/{count('pi-Fuzz','native_unit'):,} recorded relaxation alarms. Witness validation is recorded, not independently replayed here."),
        "GMBT": ("Guidance fitting", f"{gmbt['fits']} fit diagnostics: {gmbt['initial_fits']} initial fits and {noninitial} noninitial fits. Noninitial fits record active corrected guidance; no causal benefit of guidance is established."),
        "CureFuzz": ("Seed/probe unit", f"{count('CureFuzz','native_unit','numeric','seed_with_physical_robustness_probe'):,} numeric seed-with-robustness-probe records; common FR uses physical episodes, not seed records."),
        "RLMutation": ("Operator × environment FOM", f"{count('RLMutation','FOM_population','positive')} killed, {count('RLMutation','FOM_population','negative')} not killed, {count('RLMutation','FOM_population','inconclusive')} inconclusive across {count('RLMutation','FOM_population')} units. Source GLM/power rule retained."),
        "FS": ("Property verdict", f"{count('FS','native_unit','positive','property_case')}/{count('FS','native_unit','resolved_binary_denominator','property_case'):,} property alarms; tabular TD-update specification inapplicable. Properties are not whole-policy correctness."),
        "MDPMorph": ("Relation verdict", f"{count('MDPMorph','native_unit','positive','metamorphic_pair')}/{count('MDPMorph','native_unit','resolved_binary_denominator','metamorphic_pair'):,} MR2/MR4/MR5 alarms across {morph_pairs:,} episode pairs; deterministic agreement is not absence of task failures."),
        "μPRL": ("Filtering; suite population", f"{int(filt.eligible_after_filtering.eq(True).sum())}/{len(filt)} retained configurations; {count('μPRL','suite_configuration_population','positive')}/{count('μPRL','suite_configuration_population')} suite-population kills. {words(scores).capitalize()} numeric mutation scores; 50-case subsuites, not full campaigns.")}
    return [[report.display_fw(fw), *text[fw]] for fw in report.FRAMEWORKS]


def rows(table, data, report):
    key = table["key"]
    result = [list(row) for row in table["rows"]]
    controller_ids = {value: key for key, value in report.SHORTCTRL.items()}
    if key in {"CP-P1", "CP-R2"}:
        for row in result:
            selected = data["job_metrics"]
            selected = selected[(selected.controller == controller_ids[row[0]]) &
                                (selected.framework == row[1]) & (selected.condition == "clean") &
                                (selected.valid_common_episodes > 0)]
            row[-1] = f"{len(selected)} / {int(selected.valid_common_episodes.sum()):,}"
    elif key == "CP-R4":
        stats = data["statistics_all_pairs"]
        stats = stats[(stats.metric == "fr") & (stats.test == "Kruskal-Wallis")].set_index("controller")
        for row in result:
            item = stats.loc[controller_ids[row[0]]]
            row[1] = f"{len(json.loads(item.frameworks))} / {int(item.n_per_framework)}"
    elif key == "CP-R7":
        result = native_rows(data, report)
    elif key == "CP-R10":
        efficiency = data["efficiency"].query("condition=='clean'").set_index(["controller", "framework"])
        for row in result:
            item = efficiency.loc[(controller_ids[row[0]], row[1])]
            for column, prefix in ((4, 300), (5, 500)):
                row[column] = (f"{report.num(item[f'mean_prefix{prefix}_fr'],percent=True)} "
                               f"({report.integer(item[f'runs_prefix{prefix}_fr'])}/{report.integer(item.runs)})")
    elif key == "CP-R21":
        matched = data["fault_observed_matches_summary"]
        for row in result:
            selected = matched[(matched.framework == row[0]) & (matched.controller == "declared_mcts25")]
            if set(selected.condition) != set(report.CONDITIONS) - {"clean"}:
                raise ValueError("Matched comparison coverage differs from the saved table definition")
            if selected.matched_pairs.nunique() != 1 or selected.matched_pairs.sum() or selected.mean_new_fr_pct.notna().any():
                raise ValueError("The saved unavailable matched-rate table definition no longer applies")
            row[1] = f"Sham and {words(len(selected)-1)} perturbations"
            row[2] = f"{int(selected.matched_pairs.iloc[0])} in each comparison"
            row[3] = "Unavailable"
    return result
