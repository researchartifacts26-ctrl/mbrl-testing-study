"""Publication tables from recorded Taxi evidence; no new hypothesis tests.

PDF and LaTeX use the same table objects. Numbers are selected or explicitly
summarized by code, never typed from an assistant's narrative.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evidence import csv, load_json, stage_file, write_json

CONDITIONS = ["published", "native_clean", "clean", "sham", "model_transition_repeat",
              "model_reward_sign", "model_premature_terminal", "model_missed_terminal", "planner_successor_min"]
COND_LABEL = {"published": "Published Q", "native_clean": "Native baseline", "clean": "Clean", "sham": "Sham",
              "model_transition_repeat": "Transition repeat", "model_reward_sign": "Reward sign",
              "model_premature_terminal": "Premature terminal", "model_missed_terminal": "Missed terminal",
              "planner_successor_min": "Successor min"}
PRIMARY = ["QD-Testing", "MDPFuzz", "CureFuzz", "Indago", "GMBT"]

def num(value, digits=3):
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return "NA"
    if isinstance(value, (bool, np.bool_)):
        return "Yes" if value else "No"
    if isinstance(value, str):
        return value
    if isinstance(value, (int, np.integer)):
        return f"{value:,}"
    return f"{float(value):,.{digits}f}"


def label(value):
    return COND_LABEL.get(value, str(value).replace("_", " "))


def finite_range(values, digits=0):
    vals = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    if vals.empty:
        return "NA"
    if vals.min() == vals.max():
        return num(vals.min(), digits)
    return f"{num(vals.min(), digits)} to {num(vals.max(), digits)}"


def build_tables(config_dir, output_dir):
    config_dir, output_dir = Path(config_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base = config_dir / "inputs/revised"
    table_dir = base / "tables"
    campaign = load_json(base / "provenance/campaign_manifest.json")
    config = campaign["definition"]["config"]
    spec = campaign["definition"]["specification"]
    frameworks = config["frameworks"]
    scope_records = load_json(config_dir / "protocol/framework_scope.json")
    scopes = {r["framework"]: r["scope"] for r in scope_records}
    registry = load_json(config_dir.parents[1] / "study_registry.json")
    frames = {}
    sources = {}

    def data(name, stage=None, keys=None):
        path = stage_file(config_dir, stage, name + ".csv") if stage else table_dir / (name + ".csv")
        if path not in frames:
            frames[path] = csv(path, keys)
        sources[name] = str(path.relative_to(config_dir))
        return frames[path].copy()

    def table(ident, title, columns, rows, note, refs, group="supplement", widths=None):
        if any(len(row) != len(columns) for row in rows):
            raise ValueError(f"Bad table width: {ident}")
        result = dict(id=ident, title=title, columns=columns,
                      rows=[[str(v) for v in row] for row in rows], note=note,
                      sources=[sources.get(r, r) for r in refs], group=group,
                      widths=widths or [1] * len(columns))
        tables.append(result)
        pd.DataFrame(result["rows"], columns=columns).to_csv(output_dir / f"{ident}.csv", index=False)
        return result

    tables = []
    runs = data("run_metrics", keys=["framework", "condition", "run"])
    cov = data("framework_run_coverage", keys=["framework", "condition", "run"])
    aggregates = data("run_aggregates", keys=["framework", "condition", "metric"])
    episode = data("drive_episode_run_summary", "reporting", ["framework", "condition", "run"])
    ttf = data("drive_ttf_by_run", "reporting", ["framework", "condition", "run"])
    if set(frameworks) != set(runs.framework.unique()):
        raise ValueError("The observed framework registry differs from the study configuration")
    if not set(runs.condition).issubset(CONDITIONS):
        raise ValueError("Unknown condition: update the documented mapping before reporting")
    if runs.duplicated(["framework", "condition", "run"]).any():
        raise ValueError("Repeated run keys")

    rows = [[r["agent"], r["task"], "Included here" if r["id"] == "dynaq_taxi" else "Not processed here",
             spec["environment"] if r["id"] == "dynaq_taxi" else "Verify from that campaign"] for r in registry["configurations"]]
    table("T1", "Study configurations and evidence coverage", ["Agent", "Task", "This release", "Version evidence"], rows,
          "Only Taxi is populated. Other entries define the planned structure, not verified results or execution status. Do not copy Taxi settings to them.",
          ["study_registry.json", "inputs/revised/provenance/campaign_manifest.json"], "main", [1.0,1.1,1.1,1.8])

    design = [["Subject", "Dyna-Q on " + spec["environment"]], ["Environment version", "Gymnasium " + spec["gymnasium"]],
      ["Policy", spec["policy"]], ["Common task requirement", spec["primary_requirement"]],
      ["Domains", f'{len(spec["reset_states"])} reset states; {spec["encoded_observation_states"]} encoded states; 6 actions'],
      ["Horizon", str(spec["horizon"]) + " policy steps"],
      ["Baseline cohort", "One published frozen Q-table; repeated tester runs. Learning-native methods use native_clean."],
      ["Matched cohort", str(config["repetitions"]) + " independently trained blocks; clean, sham and five injected faults"],
      ["Training episodes per block", num(config["training_episodes"])],
      ["Exploration decay / snapshots", f'{config["training_epsilon_decay_episodes"]} / {config["training_snapshot_every"]} episodes'],
      ["Post-training planning", str(config["planning_sweeps"]) + " x observed-pair count sampled updates, with replacement"],
      ["Master seed", str(config["master_seed"])],
      ["Configured top-level budget", str(config["budget"]) + "; native units and auxiliary costs differ by method"],
      ["Execution order", "Baseline first; shuffled framework-condition units within each training block"],
      ["Recorded complete units", num(int(runs.complete.sum())) + "; each unit is a framework-condition-repetition record"]]
    table("T2", "Taxi design and settings", ["Item", "Recorded setting"], design,
          "Settings come from the revised campaign manifest, not the submitted manuscript. A top-level budget is not proof of equal physical work across all 18 native workflows.",
          ["inputs/revised/provenance/campaign_manifest.json", "run_metrics"], "main", [1.3,3.7])

    rows=[]
    for fw in frameworks:
        d=runs[runs.framework==fw]
        common=int(d.failure_rate.notna().sum())
        native=cov[cov.framework==fw]
        statuses="; ".join(f'{k.replace("native_", "").replace("_", " ")}: {v}' for k,v in native.native_status.value_counts().items())
        rows.append([fw, f"{common}/{len(d)}", "Yes" if fw in PRIMARY else "No", scopes[fw]])
    table("T3", "Framework scope in the revised Taxi campaign", ["Framework", "Common endpoint runs", "Equal-budget inference", "Scope or limit"], rows,
          "Run availability is not method validity. Between-framework common-endpoint inference uses the five initial-state methods only; other between-framework common-endpoint comparisons are descriptive. Separate within-framework native/adapted contrasts are listed in S12. The code includes added FS properties and study-side statistical corrections, so these data cannot be called 18 unchanged native methods. No new change is introduced here.",
          ["run_metrics", "framework_run_coverage", "inputs/revised/provenance/study_config.json", "protocol/framework_scope.json", "protocol/gmbt_retention_decision.json"], "main", [1,0.85,0.85,3.4])

    obs=data("fault_observability_summary","provenance",["condition"])
    obs=obs[obs.condition.isin(CONDITIONS[4:])]
    rows=[[label(r.condition),num(int(r.blocks_with_verified_saved_identity)),num(int(r.activated_blocks_among_verified)),
           num(int(r.local_target_effect_blocks_among_verified)),num(int(r.greedy_policy_change_blocks_among_verified)),
           num(int(r.new_reset_failure_blocks_among_verified))] for r in obs.itertuples()]
    table("T4", "Fault activation and observed effects", ["Fault", "Verified blocks", "Activated", "Local effect", "Greedy policy change", "New reset failure"], rows,
          "Counts refer to verified blocks and the saved standard-reset census. These are not framework detections and are not a strict funnel. Missed-terminal was exercised but had no measured local effect. A zero here does not prove no effect under every native intervention.",
          ["fault_observability_summary"], "main", [1.9,0.8,0.8,0.8,1.1,1.1])

    table("T5", "Measurement and comparison rules", ["Quantity", "Rule", "Limit"], [
      ["Common failure rate", "Failed eligible policy episodes / eligible policy episodes, calculated per run", "Do not pool different native denominators or count auxiliary walks as task failures"],
      ["Matched fault exposure", "Faulty policy fails and matched clean policy passes", "Behavioral exposure, not native-alarm recall"],
      ["Native alarm agreement", "TP/FP/TN/FN only against a recorded, matching reference target", "Reference correctness must be established before a detection-accuracy claim"],
      ["Time to first task failure", "Saved physical-execution index or comparable recorded time; right-censor applicable no-event runs", "N/A when the endpoint does not apply; no observed-only mean"],
      ["Cost", "Recorded invocation/phase totals with coverage and hardware identity", "Nested or parallel times are not end-to-end elapsed duration"]],
      "A clean-policy comparison is not a universal negative oracle. Missing, inconclusive and not-applicable values remain distinct from a measured zero.",
      ["inputs/validation/reporting", "inputs/revised/provenance/study_config.json"], "main", [1.0,2.0,2.1])

    settings=[]
    for key,value in sorted(config["statistics"].items()):
        settings.append(["Study analysis",key.replace("_"," "),json.dumps(value,ensure_ascii=False) if isinstance(value,(dict,list)) else str(value)])
    for fw in frameworks:
        for key,value in sorted(config["methods"][fw].items()):
            settings.append([fw,key.replace("_"," "),json.dumps(value,ensure_ascii=False) if isinstance(value,(dict,list)) else str(value)])
    table("S1", "Configured framework and analysis settings", ["Framework / scope", "Parameter", "Value"], settings,
          "These are configured values, not proof that every branch or endpoint was used. Actual eligibility and test fields remain in the contrast CSVs. Local variants and operator exclusions are retained. MR4/MR5 use exact integer mismatch d <= 0 (equivalent to d < 1), not a strict d < 0 test.",
          ["inputs/revised/provenance/study_config.json"], widths=[1,1.8,3.2])

    rows=[]
    for fw in frameworks:
        for condition in CONDITIONS:
            d=runs[(runs.framework==fw)&(runs.condition==condition)]
            if d.empty: continue
            n=cov[(cov.framework==fw)&(cov.condition==condition)]
            statuses="; ".join(f"{k.replace('native_','').replace('_',' ')} ({v})" for k,v in n.native_status.value_counts().items())
            rows.append([fw,label(condition),str(len(d)),str(int(d.complete.sum())),finite_range(d.actual_executions),
                         finite_range(d.common_subject_episodes), statuses])
    table("S2", "Execution coverage and physical denominators", ["Framework", "Condition", "Runs", "Complete", "Physical executions", "Common episodes", "Native status"], rows,
          "Ranges are across repetitions. A completed execution may still have a failed precondition or an inconclusive native result. Published Q and native baseline are different cohorts.",
          ["run_metrics","framework_run_coverage"], widths=[1,1.4,.45,.55,.9,.9,1.8])

    rows=[]
    for fw in frameworks:
        for condition in CONDITIONS:
            d=aggregates[(aggregates.framework==fw)&(aggregates.condition==condition)&(aggregates.metric=="failure_rate")]
            if d.empty: continue
            r=d.iloc[0]
            ci=f'{num(100*r.ci_low,2)} to {num(100*r.ci_high,2)}' if pd.notna(r.ci_low) and pd.notna(r.ci_high) else ("Degenerate" if "degenerate" in str(r.ci_status) else "NA")
            rows.append([fw,label(condition),str(int(r.valid_runs)),num(100*r["mean"],2),num(100*r.sd,2),
                         f'{num(100*r.minimum,2)} to {num(100*r.maximum,2)}' if pd.notna(r.minimum) else "NA",ci])
    table("S3", "Common task outcomes across runs", ["Framework", "Condition", "Valid runs", "Mean %", "SD pp", "Range %", "Saved 95% CI %"], rows,
          "Equal weights are given to runs, not episodes. SD is in percentage points. Degenerate denotes an unavailable bootstrap interval, not a zero-width confidence statement. Values outside the five-method cohort are descriptive. No positive result implies broader correctness.",
          ["run_aggregates"], widths=[1.1,1.45,.6,.65,.65,1.1,1.2])

    matched=data("drive_matched_condition_summary","reporting",["framework","condition"])
    rows=[[r.framework,label(r.condition),num(r.recorded_blocks,0),num(r.valid_pair_blocks,0),num(r.new_failure_blocks,0),num(r.not_evaluable_blocks,0)] for r in matched.itertuples()]
    table("S4", "Matched behavioral fault exposure", ["Framework","Fault","Recorded blocks","Evaluable blocks","New failure blocks","Not evaluable"], rows,
          "Each positive block has at least one matched newly failing input. Denominators exclude unassessed evidence; they are not silently set to ten. This table is not a detector confusion matrix.",
          ["drive_matched_condition_summary"], widths=[1.1,1.8,.8,.8,.8,.8])

    native=data("drive_native_confusion_by_run","reporting")
    native["scope_class"]=np.where((native.framework=="FS") & (native.native_claim=="observed_learned_model_agrees_with_deterministic_Taxi_semantics"),
                                     "Study-added MBRL property", "Recorded native/adapted target")
    keys=["framework","native_unit","scope_class"]
    counts=["raw_decisions","classified_cases","unknown_reference_cases","inconclusive_alarm_cases","explicitly_ineligible_cases"]
    grouped=native.groupby(keys,dropna=False)[counts].sum(min_count=1).reset_index()
    rows=[[r.framework,label(r.native_unit),r.scope_class,*[num(int(r[c])) for c in counts]] for _,r in grouped.iterrows()]
    table("S5", "Native decisions and reference coverage", ["Framework","Native unit","Scope","Rows","With ref.","Ref. absent","Inconcl.","Inelig."], rows,
          "Rows are recorded decisions across conditions. With ref. means classified cases; Ref. absent means unknown reference; Inconcl. means inconclusive alarms; Inelig. means ineligible cases. Units and targets differ. This is coverage, not pooled detection accuracy. Inconclusive and ineligible rows are not negatives. Full claim/variant/run records remain in the input CSV.",
          ["drive_native_confusion_by_run"], widths=[1.05,1.55,1.25,.85,.85,.85,.9,.85])

    known=native[native.classified_cases>0].copy()
    known["claim_key_text"]=known["native_claim"]
    for ix,row in known[known.framework=="MDPMorph"].iterrows():
        variant=str(row.variant)
        try: relation=json.loads(variant.split(" | ",1)[1])["mr_id"]
        except (IndexError,KeyError,ValueError) as error: raise ValueError("MDPMorph relation cannot be identified from variant") from error
        if relation not in {"MR4","MR5"}: raise ValueError("Unknown MDPMorph relation")
        known.loc[ix,"claim_key_text"]=str(row.native_claim)+" ("+relation+")"
    keys=["framework","condition","claim_key_text","native_unit","variant","truth_basis","intervention_scope"]
    g=known.groupby(keys,dropna=False)[["TP","FP","TN","FN","inconclusive_alarm_cases"]].sum(min_count=1).reset_index()
    # Claims remain in the machine-readable table; a numbered key saves width in print.
    claim_keys={c:f"C{i+1}" for i,c in enumerate(sorted(g.claim_key_text.unique()))}
    rows=[[r.framework,label(r.condition),claim_keys[r.claim_key_text],*[num(int(r[c])) for c in ["TP","FP","TN","FN","inconclusive_alarm_cases"]]] for _,r in g.iterrows()]
    table("S6", "Operational alarm-reference cross-tabulations", ["Framework","Condition","Claim","TP","FP","TN","FN","Inconclusive"], rows,
          "These counts are agreement with saved references, not independently established general fault-detection accuracy. In particular, MDPMorph negatives mean repeatable executions. The two MR decisions from a pair are dependent. No cross-framework pooling is permitted. Claim keys are defined in S7.",
          ["drive_native_confusion_by_run"], widths=[1.1,1.45,.55,.7,.6,.8,.6,.8])
    table("S7", "Native-reference claim definitions", ["Key","Recorded claim","Recorded unit"],
          [[claim_keys[c],c,"; ".join(sorted(g[g.claim_key_text==c].native_unit.unique()))] for c in sorted(claim_keys)],
          "For a matching, validated reference: precision = TP/(TP+FP), recall = TP/(TP+FN), FPR = FP/(FP+TN), specificity = TN/(TN+FP). A zero denominator makes the rate undefined. Report reference validation and decision units before interpreting these as accuracy measures.",
          ["drive_native_confusion_by_run"], widths=[.5,3.2,2])

    relations=load_json(config_dir / "protocol/mdpmorph_scope.json")
    table("S8", "MDPMorph relation selection and limits", ["MR","Used","Relation","Taxi rationale"],
          [[r["mr"],"Yes" if r["selected"] else "No",r["relationship"],r["taxi_reason"]] for r in relations],
          "This is a retrospective explanation of the implemented subset, not a preregistration claim. MR2 is potentially applicable but was not validated here. Other omitted relations are not declared universally impossible. Source: Li et al., MDPMorph (2025), Sections III and IV-D.",
          ["protocol/mdpmorph_scope.json","https://valerio-terragni.github.io/assets/pdf/li-issre-2025.pdf"], widths=[.6,.45,1.9,3.4])

    mdp=data("mdpmorph_native_decision_discrepancies","mdpmorph")
    rows=[]
    for mr,d in mdp.groupby("mr_id"):
        rows.append([mr,num(len(d)),num(int((d.status=="agrees").sum())),num(int((d.status!="agrees").sum())),num(int(d.original_native_alarm.fillna(False).astype(bool).sum()))])
    table("S9", "Recorded MDPMorph decision audit", ["MR","Decisions","Agreement","Other status","Native alarms"],rows,
          "The source filename contains 'discrepancies' but includes every comparison. Agreement reconstructs the logged exact-repeatability decision. It is not a replay of the Q policy or a task-fault truth audit. MR4 and MR5 share pairs.",
          ["mdpmorph_native_decision_discrepancies"], widths=[.7,1,1,1,1])

    diagnostic=load_json(stage_file(config_dir,"gmbt","gmbt_gradient_diagnostic.json"))
    # Direct-key access makes a changed diagnostic schema fail visibly.
    rows=[["Evaluated variant",config["methods"]["GMBT"]["variant"]],
          ["Diagnostic scope",str(diagnostic.get("scope","unrecorded"))],
          ["Parameter equality after novelty change",str(diagnostic["archived_changing_novelty_leaves_parameters_bitwise_equal"])],
          ["Maximum parameter difference",str(diagnostic["archived_max_parameter_difference"])],
          ["Updates per synthetic fit",str(diagnostic["synthetic_optimizer_updates_per_fit"])],
          ["Policy executions in diagnostic",str(diagnostic["policy_executions"])],
          ["Reporting decision","Retain revised artifact-derived results; do not claim an effectively novelty-guided paper method"]]
    table("S10", "GMBT artifact limitation", ["Item","Evidence or decision"],rows,
          "This is a saved bounded software diagnostic, not a new detection experiment. The user-supplied upstream code has the same detached scalar pattern, but pinned upstream byte identity was not reverified. No guidance correction or replacement campaign is included.",
          ["inputs/validation/gmbt", "protocol/gmbt_retention_decision.json"], widths=[1.6,4.2])

    stats=load_json(stage_file(config_dir,"statistics","statistics_audit_summary.json"))
    rows=[]
    for name,s in stats["analysis_checks"].items():
        mismatches=sum(c["mismatches"] for c in s["checks"].values())
        rows.append([name.replace("_"," "),num(s["rows"]),num(s.get("p_values_available")),num(s.get("nondegenerate_tested")),num(s.get("holm_rejections")),num(mismatches)])
    table("S11", "Saved statistical reconciliation", ["Table family","Rows","p available","Nondegenerate","Holm rejections","Check mismatches"],rows,
          "This reconciles saved study-level statistics. It does not independently re-execute all native algorithms. Missing p-values and degenerate comparisons are retained. Complete contrasts, run vectors, effects, intervals and exact Holm family IDs remain in the companion CSVs; no significant-only or top-five selection is applied.",
          ["inputs/validation/statistics"], widths=[2.3,.65,.8,.9,.9,.9])
    d=data("statistics_native_inference_summary","statistics")
    cols=["framework","planned_contrasts","p_values_available","nondegenerate_tests","holm_rejections","resolution_limited_rows"]
    table("S12", "Native/adapted clean-fault inference coverage", ["Framework","Contrasts","p available","Nondegenerate","Holm rejections","Resolution limited"],
          [[str(r[cols[0]]),*[num(int(r[c])) for c in cols[1:]]] for _,r in d.iterrows()],
          "These within-framework contrasts use recorded native/adapted endpoints, not a common accuracy ranking. FS includes study-added MBRL properties; its aggregate must not be interpreted as unchanged native FS. Saved contrasts and Holm families are preserved. Resolution-limited non-rejections do not establish equivalence.",
          ["statistics_native_inference_summary"], widths=[1.3,.8,.8,1,1,1])

    rows=[]
    for (fw,condition),d in ttf.groupby(["framework","condition"],sort=False):
        event=d.status.eq("observed_failure")
        cens=d.status.eq("right_censored_no_failure")
        rows.append([fw,label(condition),str(len(d)),str(int(event.sum())),str(int(cens.sum())),str(int((~(event|cens)).sum())),
                     finite_range(d.loc[event,"execution_time_or_censor"]),finite_range(d.loc[cens,"execution_time_or_censor"])])
    table("S13", "Time-to-first-task-failure events and censoring", ["Framework","Condition","Runs","Events","Censored","Other/NA","Event index range","Censor index range"],rows,
          "Indices count physical executions, not elapsed seconds. CSV order is not used as chronology. No observed-only mean TTF or all-framework efficiency rank is computed. Full per-run time and wall-comparability status are supplied in drive_ttf_by_run.csv.",
          ["drive_ttf_by_run"], widths=[1,1.4,.45,.5,.6,.6,1.1,1.1])

    costs=data("drive_cost_by_hardware_scope","reporting")
    metrics=["unique_invocations","measured_intervals","missing_interval_count","known_measured_subtotal_seconds"]
    g=costs.groupby(["cost_scope","hardware_id"],dropna=False)[metrics].sum(min_count=1).reset_index()
    hardware={x:f"H{i+1}" for i,x in enumerate(sorted(costs.hardware_id.dropna().unique()))}
    table("S14", "Recorded cost intervals by scope and hardware identity", ["Scope","Hardware","Invocations","Measured","Missing","Measured subtotal s"],
          [[label(r.cost_scope),hardware.get(r.hardware_id,"Unknown"),num(int(r.unique_invocations)),num(int(r.measured_intervals)),num(int(r.missing_interval_count)),num(r.known_measured_subtotal_seconds,2)] for r in g.itertuples()],
          "Subtotals sum recorded invocation intervals within scope and hardware. They are NOT end-to-end study duration and must not be added across nested scopes. Hardware IDs identify recorded contexts, not proof of comparable machines. Full IDs remain in the input table.",
          ["drive_cost_by_hardware_scope"], widths=[2.1,.6,.85,.8,.7,1.3])
    gaps=data("cost_measurement_gaps")
    g=gaps.groupby(["cost_scope","issue"],dropna=False).size().reset_index(name="rows")
    table("S15", "Recorded cost gaps", ["Scope","Issue","Records"],
          [[label(r.cost_scope),label(r.issue),num(int(r.rows))] for r in g.itertuples()],
          "Different gap types may describe overlapping work. Do not add gap counts as a number of lost executions. Current validation receipts do not replace missing historical timing measurements.",
          ["cost_measurement_gaps"], widths=[1.2,3.5,.7])

    prefix=data("budget_prefixes")
    g=prefix.groupby(["framework","condition","charged_execution_budget"],dropna=False).agg(
        recorded=("run","count"), valid=("failure_rate","count"),mean_FR=("failure_rate","mean"),mean_common=("common_subject_episodes","mean"),mean_distinct=("distinct_failing_starts","mean")).reset_index()
    table("S16", "Recorded budget-prefix summaries", ["Framework","Condition","Physical prefix","Runs/valid FR","Mean common episodes","Mean FR %","Mean distinct failing starts"],
          [[r.framework,label(r.condition),num(int(r.charged_execution_budget)),f"{r.recorded}/{r.valid}",num(r.mean_common,1),num(100*r.mean_FR,2),num(r.mean_distinct,2)] for r in g.itertuples()],
          "Prefixes include charged auxiliary and follow-up executions. This is a descriptive budget analysis, not oracle-threshold sensitivity. A missing common endpoint remains NA. Native budgets remain method-specific.",
          ["budget_prefixes"], widths=[1,1.4,.8,.8,1,1,1])

    symptoms=data("drive_episode_symptom_summary","reporting")
    kinds=["illegal_pickup","illegal_dropoff","timeout","policy_loop"]
    pivot=symptoms.pivot(index=["framework","condition"],columns="symptom",values="mean_run_rate")
    rows=[[fw,label(condition),*[num(100*row.get(k,np.nan),2) for k in kinds]] for (fw,condition),row in pivot.iterrows()]
    table("S17", "Episode symptom rates", ["Framework","Condition","Illegal pickup %","Illegal dropoff %","Timeout %","Policy loop %"],rows,
          "Mean per-run percentages among eligible common episodes. Symptoms can overlap and do not sum to 100%. A loop is a recorded symptom, not a separate claim of an injected internal fault.",
          ["drive_episode_symptom_summary"], widths=[1,1.4,1,1,1,1])

    mu=data("muprl_overall")
    table("S18", "Recorded muPRL mutation outcomes", ["Condition","Selected operators","Weak score","Strong score","Sensitivity","Status"],
          [[label(r.condition),num(int(r.selected_operators)),num(r.weak_mutation_score),num(r.strong_mutation_score),num(r.sensitivity),label(r.sensitivity_status)] for r in mu.itertuples()],
          "Undefined scores are not zero effectiveness. This study uses the recorded restricted Taxi applicability and test correction; no further operators or reruns were added.",
          ["muprl_overall"], widths=[1.4,.7,.7,.7,.7,2])

    table("S19", "Unreported or deferred quantities", ["Quantity","Status","Reason"],[
      ["APFD / time-weighted APFD","Not computed","No validated fixed fault universe, detection ordering and cost convention in the current package"],
      ["Oracle-threshold sensitivity","Not established by this release","No sensitivity table was found in the supplied Taxi outputs; the primary semantic oracle is not a reward cutoff"],
      ["Cross-agent consistency","Deferred","Requires the six other verified configuration outputs; task/architecture effects remain confounded"],
      ["Model-free versus MBRL causal comparison","Not estimated","No controlled model-free comparator; discussion may compare concepts, not claim measured superiority"],
      ["End-to-end elapsed campaign time","Unavailable","Recorded invocation subtotals do not recover all missing, nested, restarted or parallel wall time"],
      ["General native-alarm accuracy","Not independently established by this reporting audit","Even classifiable saved references were not independently revalidated here; most native targets lack a matching reference"]],
      "These are evidence limits, not numerical zeros. No new experiment is authorized by this report.",
      ["inputs/validation/reporting","protocol/unified_reporting_contract.json"], widths=[1.4,1.5,3])

    provenance=load_json(stage_file(config_dir,"provenance","provenance_summary.json"))
    pkeys=[("Source files", "source_files_verified","source_files_expected"),
           ("Training checkpoint identities","training_blocks_with_verified_checkpoint_identity","training_blocks_expected"),
           ("Condition identities","condition_blocks_with_verified_saved_identity","condition_blocks_expected"),
           ("Saved model/reference receipts","model_reference_receipts_verified","training_blocks_expected")]
    table("S20", "Saved provenance and verification scope", ["Check","Verified","Expected"],
          [[a,num(provenance[b]),num(provenance[c])] for a,b,c in pkeys],
          "The saved audit checked identities and completion receipts. It did not independently rerun references or reverify every raw journal chain. Source hashes do not certify paper-method fidelity. The local release separately verifies file receipts before rendering.",
          ["inputs/validation/provenance"], widths=[3,1,1])

    runtime=load_json(config_dir / "inputs/validation/run_context.json")["runtime"]
    production=campaign["definition"]
    names=sorted(set(production["packages"])|set(runtime["packages"]))
    table("S21", "Recorded execution environments", ["Component","Campaign manifest","Later validation runtime"],
          [["Python",production["python"],runtime["python"]]]+[[name,production["packages"].get(name,"Not recorded"),runtime["packages"].get(name,"Not recorded")] for name in names],
          "These are distinct recorded contexts, not a single dependency lock. The report-generation environment is recorded separately in reproduction_manifest.json. Do not describe the validation runtime as the original campaign runtime.",
          ["inputs/revised/provenance/campaign_manifest.json","inputs/validation/run_context.json"], widths=[1.3,1.8,1.8])

    # Preserve complete numerical tables for machine-readable replication.
    inventory=[]
    for path in sorted(table_dir.glob("*.csv")):
        if path.stat().st_size<=1:
            rows_count=0; columns=[]
        else:
            raw=csv(path); rows_count=len(raw); columns=list(raw.columns)
        inventory.append({"file":str(path.relative_to(config_dir)),"rows":rows_count,"columns":columns,
                          "status":"empty_export" if not columns else "recorded"})
    write_json(output_dir / "data_dictionary.json",inventory)
    table("S22", "Complete machine-readable result tables", ["File","Rows","Status"],
          [[Path(r["file"]).name,num(r["rows"]),r["status"].replace("_"," ")] for r in inventory],
          "All source columns and rows are preserved under inputs/revised/tables. This PDF presents the listed publication tables; it does not typeset millions of raw observations or every contrast. Full pairwise and native contrasts are retained without significance filtering. Column schemas are in data_dictionary.json.",
          ["inputs/revised/tables"], widths=[3.7,1,1])

    tree=ast.parse((config_dir / "source/campaign/train_dynaq.py").read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="default_training_config")
    returned=next(n.value for n in fn.body if isinstance(n,ast.Return))
    defaults={}
    for key,value in zip(returned.keys,returned.values):
        try: defaults[ast.literal_eval(key)]=ast.literal_eval(value)
        except (ValueError,TypeError): pass
    training_keys=["alpha","gamma","planning_steps","epsilon_start","epsilon_end","q_initial_value","q_dtype"]
    training_rows=[[key.replace("_"," "),str(defaults[key]),"Source default"] for key in training_keys]
    training_rows += [["Episodes",str(config["training_episodes"]),"Campaign setting"],
                      ["Exploration decay episodes",str(config["training_epsilon_decay_episodes"]),"Campaign setting"],
                      ["Snapshot interval episodes",str(config["training_snapshot_every"]),"Campaign setting"],
                      ["Post-training planning",str(config["planning_sweeps"])+" x observed-pair count sampled updates","With replacement; separate from per-transition planning"],
                      ["Training seeds","42 for block 1; stable_seed(42, dynaq_training, run) thereafter","Source rule; per-checkpoint numeric seed receipts are outside the attached summary"],
                      ["Tester seed","stable_seed(master_seed, framework, run, tester)","Condition is excluded to support matched inputs"]]
    table("S23", "Subject training and seed settings", ["Parameter","Setting","Evidence scope"],training_rows,
          "Static source inspection only; the trainer is not imported or run. The seed hash uses canonical JSON and the first eight SHA256 bytes, little-endian, modulo 2^32. Training blocks and the frozen published checkpoint must not be pooled.",
          ["source/campaign/train_dynaq.py","source/campaign/study_io.py","source/campaign/campaign.py","inputs/revised/provenance/campaign_manifest.json"], widths=[1.3,2.3,2])

    write_json(output_dir / "publication_tables.json",tables)
    return tables
