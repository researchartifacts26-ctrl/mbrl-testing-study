"""Deterministic PETS adapter for the recovered 28-table/seven-figure contract.

No source write, experiment, imputation, oracle change or new inference is made.
Inputs are typed analysis evidence and separately verified optional additions.
"""
from collections import Counter, defaultdict
import hashlib
import json
import math
import statistics

VERSION = "pets_harmonized_tables_v1"
FRAMEWORKS = ("QD-Testing", "MDPFuzz", "CureFuzz", "Indago", "GMBT", "STARLA",
              "NR-RL", "pi-Fuzz", "SBF", "MDPMorph", "DLBT", "AdaStop",
              "CUSUM-RL", "F-Oracle", "AlphaTest", "RLMutation", "μPRL", "FS")
CONDITIONS = ("clean", "sham", "cem_low_elites", "dyn_delta_0p9", "member_lock_0")
FAULTS = CONDITIONS[2:]
RQS = {
 "RQ1": "How effective are existing RL testing frameworks at exposing observable failures in MBRL agents?",
 "RQ2": "How efficiently do the frameworks expose failures in terms of executed test cases and, where comparable, elapsed time?",
 "RQ3": "How do framework effectiveness and efficiency vary across the selected MBRL agent–task configurations?",
 "RQ4": "What are the computational costs of applying existing RL testing frameworks to MBRL agents?",
 "RQ5": "How stable are the testing results across repeated trials?",
 "RQ6": "Which types of observable failures do the frameworks expose, and how does failure diversity vary across frameworks?",
 "RQ7": "To what extent do the frameworks expose the observable consequences of selected injected MBRL-specific faults?",
}
RQ_TABLES = {"RQ1": {"S3","S5","S6","S7"}, "RQ2": {"S13","S16"},
 "RQ3": {"T1","T2","T3","S21","S23"}, "RQ4": {"S14","S15","S21"},
 "RQ5": {"S2","S3","S11","S12","S13"}, "RQ6": {"S17"},
 "RQ7": {"T4","S4","S5","S6","S7"}}

def _json(v):
    return json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)

def _groups(rows, *keys):
    out = defaultdict(list)
    for r in rows:
        out[tuple(r.get(k) for k in keys)].append(r)
    return out

def _sum(rows, key):
    return sum(r.get(key, 0) or 0 for r in rows)

def _num(v):
    return type(v) in (int, float) and math.isfinite(v)

def _median(v):
    v = [x for x in v if _num(x)]
    return statistics.median(v) if v else None

def _cell(row, column, num=None, den=None, value=None, status="OBSERVED", reason="", **kw):
    if value is None and _num(num) and _num(den) and den > 0:
        value = 100*num/den
    return dict(row=row, column=column, numerator=num, denominator=den,
                value=value, status=status, reason=reason, **kw)

def _missing(row, col, reason, code="UD"):
    return _cell(row, col, status="UNAVAILABLE", reason=reason, missing_code=code)

def build_tables(analysis, additional=None):
    """Build all aligned slots. Optional keys: comparison, prefix_evidence.

    Additional source-audited design_settings, framework_settings,
    gmbt_guidance, runtime_metadata and training_contract may enrich definitions.
    """
    additional = additional or {}
    if not isinstance(analysis, dict) or not isinstance(analysis.get("tables"), dict):
        raise ValueError("Expected typed PETS ANALYSIS.json")
    src = analysis["tables"]
    for name in ("run_metrics","framework_endpoint_decisions","run_failure_rate_intervals",
                 "native_claim_summary","native_claim_condition_summary","activation_audit",
                 "failure_taxonomy","timing_audit","matched_case_return_effects"):
        if not isinstance(src.get(name), list):
            raise ValueError("Required table missing: " + name)
    runs = src["run_metrics"]
    run_ids = [r.get("store_id") for r in runs]
    if None in run_ids or len(run_ids) != len(set(run_ids)):
        raise ValueError("Missing/duplicate unit store identity")
    candidates = [r for r in runs if r.get("comparison_candidate") is True]
    for r in candidates:
        n, f = r.get("primary_eligible_episodes"), r.get("failures")
        if type(n) is not int or type(f) is not int or n <= 0 or not 0 <= f <= n:
            raise ValueError("Invalid candidate denominator")
        if r.get("declared_complete") is not True:
            raise ValueError("Incomplete store in common cohort")
    endpoint = {r["framework"]: r for r in src["framework_endpoint_decisions"]}
    if len(endpoint) != len(src["framework_endpoint_decisions"]):
        raise ValueError("Duplicate framework endpoint mapping")
    fg = _groups(runs, "framework")
    fc = _groups(candidates, "framework", "condition")
    ig = _groups(src["run_failure_rate_intervals"], "framework", "condition")
    if any(len(v) > 1 for v in ig.values()):
        raise ValueError("Multiple variants/profiles cannot be pooled in one common cell")
    prefix = additional.get("prefix_evidence", {})
    physical = {r["store_id"]: r for r in prefix.get("first_failure_physical_rows", [])}
    distinct = {r["store_id"]: r for r in prefix.get("run_distinctness_rows", [])}
    if physical and set(physical) != {r["store_id"] for r in candidates}:
        raise ValueError("Physical-prefix evidence does not match common candidate stores")
    for r in candidates:
        p = physical.get(r["store_id"])
        if p and (p.get("failures") != r["failures"] or p.get("eligible_episodes") != r["primary_eligible_episodes"]):
            raise ValueError("Physical-prefix outcomes disagree with retained run")
    definitions = {d["definition_id"]: d["implemented_definition"] for d in analysis.get("source_definition_evidence", {}).get("definitions", [])}
    tables, alignment = [], []
    figure_data = {k: [] for k in ("F1","F2","F3","SF1","SF2","SF3","SF4")}
    def add(tid,title,columns,rows,notes,sources,status="SUPPORTED_WITH_SCOPE"):
        keys, labels = zip(*columns)
        values = [[r.get(k) for k in keys] if isinstance(r, dict) else list(r) for r in rows]
        if any(len(r) != len(keys) for r in values):
            raise ValueError("Row width mismatch " + tid)
        rqs = [q for q, ids in RQ_TABLES.items() if tid in ids]
        tables.append(dict(id=tid,title=title,columns=list(labels),column_keys=list(keys),
                           rows=values,notes=notes,source_tables=list(sources),rq_ids=rqs,status=status))
        alignment.append(dict(id=tid,title=title,status=status,rq_ids=rqs,source_tables=list(sources),
                              rows=len(values),contract="Taxi/Connect4 slot; PETS-specific units and evidence"))
    s = analysis.get("summary", {})
    add("T1","Selected subject and evidence coverage",[("item","Item"),("value","Observed value"),("status","Verification scope")],[
        ["Configuration","PETS-Pendulum","One agent-task contribution; no algorithm-only effect"],
        ["Retained records",s.get("records_summarized"),"All record types, not episode count"],
        ["Episode records",s.get("episode_scalar_rows"),"Saved observations, not independent repetitions"],
        ["Unit stores",len(runs),"Native blocks/populations and tester jobs retain their own units"],
        ["Selected counterfactual stores",s.get("counterfactual_stores"),"Selected validation, not extra repetitions"],
        ["Framework slots",len(FRAMEWORKS),"All common/native/scoped statuses visible"],
        ["Whole-evaluation candidate runs",len(candidates),"Seven frameworks x five conditions x ten tester repetitions"],
        ["Independent training replication",None,"Common results condition on saved controller; tester runs are not new trained agents"]],
        "Byte/schema checks bind the evidence snapshot, not blanket native-method scientific validity. Counts have different units and must not be added.",
        ["analysis.summary","run_metrics","framework_endpoint_decisions"])
    design=[["Primary oracle",definitions.get("primary_task_oracle")],
        ["Common actor eligibility",definitions.get("primary_actor_eligibility")],
        ["Conditions",list(CONDITIONS)],["Episode horizon",200],
        ["Recorded candidate episode counts",sorted({r["primary_eligible_episodes"] for r in candidates})],
        ["Inference unit","Tester repetition conditional on the saved fixed controller"],
        ["Fault implementation",definitions.get("fault_conditions")],
        ["Primary threshold","-300, equality included; retained unchanged"]]
    design += [[r.get("setting"),r.get("value")] for r in additional.get("design_settings",[])]
    add("T2","Pendulum design and settings",[("setting","Setting"),("value","PETS-Pendulum contract")],design,
        "Actual denominators are used, including recorded 499-episode runs. CEM reverses elite ordering, not the elite fraction. No Taxi/Connect4 settings are transferred.",
        ["source_definition_evidence","run_metrics"])
    add("T3","Framework scope and comparison eligibility",[("framework","Framework"),("complete","Complete flags"),("scope","Evaluated scope"),("common","Common endpoint")],[
        [fw,endpoint.get(fw,{}).get("declared_status_counts_preserved",{}).get("complete"),
         endpoint.get(fw,{}).get("endpoint_interpretation","Unavailable"),
         {"candidate_runs":endpoint.get(fw,{}).get("common_comparison_candidate_runs"),
          "decision":endpoint.get(fw,{}).get("decision","UNAVAILABLE")}] for fw in FRAMEWORKS],
        "All eighteen remain visible; completed workflow need not be a conclusive native decision. Common-cohort eligibility is determined by scope/identity/status, not result rank.",
        ["framework_endpoint_decisions"])
    candidate_by_id={r["store_id"]:r for r in candidates}
    common_acts=[r for r in src["activation_audit"] if r.get("comparison_candidate") is True
                 and r.get("cohort")=="whole_evaluation_comparison_candidate"]
    if {r["store_id"] for r in common_acts} != set(candidate_by_id) or len(common_acts)!=len(candidates):
        raise ValueError("Common activation cohort does not exactly match candidate stores")
    for r in common_acts:
        if r.get("episodes") != candidate_by_id[r["store_id"]]["primary_eligible_episodes"]:
            raise ValueError("Common activation denominator disagrees with eligible run")
    acts=_groups(common_acts,"condition")
    t4=[]
    for c in FAULTS:
        rr=acts.get((c,),[]); den=_sum(rr,"episodes") if rr else None
        read=_sum(rr,"component_read_true") if rr else None
        change=_sum(rr,"changed_internal_true") if rr else None
        t4.append([c,read,change,den,None,None])
        for label,n in (("Component read",read),("Internal change",change)):
            figure_data["F2"].append(_cell(c,label,n,den,reason="Generated common-cohort instrumentation; not a fixed held-out panel or detector recall"))
        for label in ("Action divergence","Causal new failure"):
            figure_data["F2"].append(_missing(c,label,"Required action/RNG/counterfactual verification is not established"))
    add("T4","Injected-fault effects in the recorded common cohort",[("condition","Condition"),("component_read","Read episodes"),("local_component_change","Internal-change episodes"),("episodes","Eligible episodes"),("tested_action_sequence_change","Matched action divergence"),("new_observable_failure","Causal new failures")],t4,
        "This is generated common-cohort evidence, not the Taxi/Connect4 fixed-panel estimand. Stages are not a strict funnel. Selected matched-input outcomes appear in S4/F3 without causal certification.",
        ["activation_audit"])
    rules=[[r.get("metric"),r.get("definition"),r.get("status")] for r in src.get("metric_readiness",[])]
    rules += [["Degenerate intervals","Source retained; zero-width empirical bootstrap not displayed as no uncertainty","INTERVAL_UNAVAILABLE_DEGENERATE"],
              ["Statistical families","Prior PETS comparisons preserved; no replacement test/family","NO_NEW_INFERENCE"],
              ["Cross-configuration synthesis","Align endpoint, cohort, units and cost eligibility first","ONE_CONFIGURATION_CONTRIBUTION"]]
    add("T5","Measurement and interpretation rules",[("metric","Metric"),("rule","Rule"),("limit","Limit")],rules,
        "Post-campaign reporting alignment changes neither results nor preregistration history. Zero, unavailable, not applicable, inconclusive and invalid stay distinct.",["metric_readiness","analysis.protocol"])
    fs=additional.get("framework_settings",{})
    add("S1","Framework mechanisms, settings and fidelity",[("framework","Framework"),("procedure","Implemented endpoint/procedure"),("adaptation","Adaptation/evidence limit")],[
        [fw,fs.get(fw,{}).get("procedure",endpoint.get(fw,{}).get("endpoint_interpretation")),
         fs.get(fw,{}).get("adaptation","Endpoint/source-linked scope; complete paper-to-code numeric settings not reconstructed from aggregate rates.")] for fw in FRAMEWORKS],
        "Not certification of unchanged upstream equivalence. Configuration-specific native targets and variants are retained; another task's fidelity findings are not copied.",
        ["framework_endpoint_decisions","source_definition_evidence"],"SOURCE_SCOPED_NOT_UPSTREAM_CERTIFICATION")
    coverage=[]
    for fw in FRAMEWORKS:
        rr=fg.get((fw,),[]); counts=Counter(r.get("declared_status") for r in rr)
        cr=[r for r in rr if r.get("comparison_candidate") is True]
        dr=[distinct[r["store_id"]] for r in cr if r["store_id"] in distinct]
        coverage.append([fw,len(rr),counts.get("complete",0) if rr else None,
                          sum(v for k,v in counts.items() if str(k).startswith("inconclusive")) if rr else None,
                          _sum(rr,"episode_count") if rr else None,
                          _sum(cr,"primary_eligible_episodes") if rr else None,
                          dict(counts),_median(d.get("duplicate_rate") for d in dr)])
    add("S2","Execution coverage and recorded denominators",[("framework","Framework"),("planned_jobs","Observed unit stores"),("completed_jobs","Complete flags"),("inconclusive_jobs","Inconclusive"),("physical_executions","Retained episode records"),("common_eligible_games","Whole-cohort episodes"),("all_statuses","All statuses"),("median_within_run_duplicate_rate","Median within-run duplicate fraction")],coverage,
        "Retained episode records are not a certified count of new physical work: C includes imported native lineage. Selected counterfactual stores excluded. Exact start-case duplicate rate, where supplied, excludes stochastic seeds and is not fault diversity.",
        ["run_metrics","status_lineage_audit","prefix_evidence.run_distinctness_rows"])
    s3=[]
    for fw in FRAMEWORKS:
        for c in CONDITIONS:
            rr=fc.get((fw,c),[]); ir=ig.get((fw,c),[{}])[0]
            if rr:
                rates=[r["failures"]/r["primary_eligible_episodes"] for r in rr]
                mean=statistics.mean(rates); sd=statistics.stdev(rates) if len(rates)>1 else None
                low,high=ir.get("bootstrap_percentile95_low"),ir.get("bootstrap_percentile95_high")
                deg=len(set(rates))==1
                ci=None if deg or low is None or high is None else [100*low,100*high]
                status="DESCRIPTIVE_COMMON; INTERVAL_UNAVAILABLE_DEGENERATE" if deg else "DESCRIPTIVE_COMMON"
                num,den=_sum(rr,"failures"),_sum(rr,"primary_eligible_episodes")
                s3.append([fw,c,len(rr),100*mean,None if sd is None else 100*sd,ci,status])
                figure_data["F1"].append(_cell(fw,c,num,den,100*mean,status,
                    "Unweighted mean run FR; pooled numerator/denominator are bookkeeping only",
                    tester_runs=len(rr),sd_percent=None if sd is None else 100*sd,
                    interval95_percent=ci,preserved_source_interval=[low,high]))
            else:
                s3.append([fw,c,0,None,None,None,"NO_COMMON_COHORT; NATIVE/SCOPED_SEPARATE"])
                figure_data["F1"].append(_missing(fw,c,"Outside whole-evaluation common comparison","OUT"))
    add("S3","Common outcomes and separate native-role outcomes",[("framework","Framework"),("condition","Condition"),("n_complete_runs","Eligible tester runs"),("mean_fr_percent","Mean FR (%)"),("sd_fr_percentage_points","Sample SD (pp)"),("interval_display","95% interval (%)"),("display_status","Status")],s3,
        "Unweighted complete-run FR and sample SD. Unchanged source pointwise intervals use 2,000 run-level resamples, not Connect4's 10,000. All degenerate intervals are withheld only in this presentation, with original values retained. No native/scoped fraction is inserted into common FR. Fixed-controller runs are not independent trained subjects.",
        ["run_metrics","run_failure_rate_intervals"])
    pg=_groups([r for r in src["matched_case_return_effects"] if r.get("paired_complete_numeric_outcome_eligible") is True],"framework","condition")
    s4=[]
    for fw in FRAMEWORKS:
        for c in FAULTS:
            rr=pg.get((fw,c),[])
            if not rr:
                s4.append([fw,c,None,None,None,None,None,None,None,"NO_SELECTED_VALIDATION_CASES"])
                figure_data["F3"].append(_missing(fw,c,"No selected complete matched-case evidence","NE"))
                continue
            ff=sum(r.get("fault_failure") is True and r.get("clean_failure") is True for r in rr)
            fp=sum(r.get("fault_failure") is True and r.get("clean_failure") is False for r in rr)
            pf=sum(r.get("fault_failure") is False and r.get("clean_failure") is True for r in rr)
            pp=sum(r.get("fault_failure") is False and r.get("clean_failure") is False for r in rr)
            parents={r.get("parent_store_id") for r in rr}
            new={r.get("parent_store_id") for r in rr if r.get("fault_failure") is True and r.get("clean_failure") is False}
            s4.append([fw,c,len(parents),len(new),len(rr),fp,ff,pf,pp,"SELECTED_CASE_DESCRIPTIVE; FULL_RNG_UNVERIFIED"])
            figure_data["F3"].append(_cell(fw,c,fp,len(rr),status="SELECTED_CASE_DESCRIPTIVE",
                reason="Fault-fail/clean-pass among selected request-matched cases; not causal attribution or native recall",
                both_failed=ff,fault_passed_clean_failed=pf,both_passed=pp,parent_stores=len(parents)))
    add("S4","Selected matched-case outcomes and attribution limits",[("framework","Framework"),("condition","Fault"),("eligible_runs","Parent stores"),("runs_with_induced","Stores with fault-fail/clean-pass"),("matched_pairs","Selected cases"),("induced_failures","Fault fail/clean pass"),("inherited_failures","Both fail"),("fault_pass_clean_fail","Fault pass/clean fail"),("both_pass","Both pass"),("status","Attribution status")],s4,
        "The historical slot is matched behavioral exposure, but outcomes here are not labelled causally induced/inherited. Full RNG/initial-state/planner-draw equality remains unverified. These selected cases are not population FPR/sensitivity or additional repetitions.",
        ["matched_case_return_effects","counterfactual_audit"])
    native=src["native_claim_summary"]; ng=_groups(native,"framework","execution_variant","stage","claim","unit")
    s5=[]; s7=[]
    for key,rr in sorted(ng.items(),key=lambda kv:str(kv[0])):
        verdict=Counter()
        for r in rr: verdict.update(r.get("verdicts",{}))
        s5.append([*key,_sum(rr,"records"),_sum(rr,"alarm_true"),_sum(rr,"alarm_false"),_sum(rr,"alarm_unknown"),dict(verdict)])
        s7.append([key[0],key[3],key[4],key[1],"GENERAL_ACCURACY_NOT_ESTABLISHED"," | ".join(sorted({str(r.get("truth_reason")) for r in rr}))])
    add("S5","Native decisions and reference coverage",[("framework","Framework"),("variant","Variant"),("stage","Stage"),("claim","Claim"),("unit","Decision unit"),("records","Records"),("alarm_true","Alarm=true"),("alarm_false","Alarm=false"),("alarm_missing","Alarm absent"),("native_statuses","Stored verdicts")],s5,
        "Interim/dependent decisions are not independent trials. Claims, units and recovery variants remain separate. Missing Boolean alarms are not reconstructed from favorable verdict labels.",["native_claim_summary"])
    s6=[]
    for r in src["native_claim_condition_summary"]:
        den=r.get("known_binary_negative_truth_decisions",0); applicable=r.get("false_positive_rate_applicable") is not False
        rate=r.get("declared_truth_negative_alarm_fraction") if den and applicable else None
        status="STORED_REFERENCE_DISAGREEMENT_ONLY" if rate is not None else "UNDEFINED_NO_ELIGIBLE_BINARY_NEGATIVE_PAIRS"
        if not applicable: status="NOT_APPLICABLE_TO_NATIVE_TARGET"
        s6.append([r.get("framework"),r.get("condition"),r.get("claim"),r.get("unit"),r.get("execution_variant"),
                   den,r.get("fp"),rate,r.get("negative_truth_abstentions"),r.get("truth_unknown"),status])
    add("S6","Operational alarm-reference cross-tabs",[("framework","Framework"),("condition","Condition"),("claim","Claim"),("unit","Unit"),("variant","Variant"),("negative_reference_denominator","Known-negative binary pairs"),("false_alarm_count","Stored false alarms"),("operational_false_alarm_fraction","Negative-reference disagreement"),("abstentions","Negative-truth abstentions"),("unknown_truth","Unknown truth"),("accuracy_status","Rate status")],s6,
        "Stored claim-specific operational references, not general detector accuracy. Null alarms are abstentions, not true negatives. Clean task failures are never detector false positives. A nonempty truth_reason alone is not independent truth validation.",["native_claim_condition_summary"])
    add("S7","Native claim definitions and accuracy eligibility",[("framework","Framework"),("target","Native claim"),("unit","Unit"),("variant","Variant"),("accuracy_status","Accuracy status"),("reason","Stored truth rationale/boundary")],s7,
        "Injected MBRL faults need not be positive truth for every native target; clean need not be negative. Operational cross-tabs and native procedure outcomes are separate from accuracy.",["native_claim_summary","framework_endpoint_decisions"])
    morph=[r for r in native if r.get("framework")=="MDPMorph"]
    s8=[]
    for (rel,),rr in sorted(_groups(morph,"claim").items()):
        s8.append([rel,"OBSERVED_SAVED_RELATION_CLAIM",_sum(rr,"records")," | ".join(sorted({str(r.get("truth_reason")) for r in rr}))])
    add("S8","MDPMorph evaluated relations and rationale limits",[("relation","Relation"),("audit_classification","Evaluated scope"),("records","Saved claim records"),("interpretation","Rationale/limit")],s8,
        "PETS records nine relation claims, unlike the Connect4 MR4/MR5 subset. Saved consistency verdicts do not prove deterministic-policy premises or task correctness.",["native_claim_summary"])
    s9=[]
    for key,rr in sorted(_groups(morph,"condition","claim","execution_variant").items()):
        verdict=Counter()
        for r in rr: verdict.update(r.get("verdicts",{}))
        s9.append([*key,_sum(rr,"records"),verdict.get("pass",0),verdict.get("violated",0),dict(verdict),None])
    add("S9","MDPMorph saved relation-outcome audit",[("condition","Condition"),("relation","Relation"),("variant","Variant"),("pair_records","Relation claim records"),("relation_pass","Pass verdict"),("violated","Violated verdict"),("all_verdicts","All verdicts"),("threshold","Per-relation threshold")],s9,
        "Claim records can overlap, not independent pairs. Pass/violated are saved verdicts, not synthesized native_alarm fields or independently verified errors. Numeric thresholds are unavailable in aggregate input; none is borrowed from another task.",["native_claim_summary"])
    s10=[["Common candidate runs",sum(r["framework"]=="GMBT" for r in candidates)],
         ["Evaluated endpoint",endpoint.get("GMBT",{}).get("endpoint_interpretation")],
         ["Original source identity",analysis.get("source_definition_evidence",{}).get("declared_original_source_id")],
         ["Guidance telemetry","Unavailable in aggregate input; neither FR nor component read proves active guidance"],
         ["Cross-configuration variant","PETS retained; not Taxi detached-guidance or Connect4 score-function substitution"]]
    s10 += [[r.get("item"),r.get("value")] for r in additional.get("gmbt_guidance",[])]
    add("S10","Retained GMBT variant and guidance evidence",[("item","Guidance item"),("value","Observed value/limit")],s10,
        "Endpoint/source binding is supported; numerical guide-strength and paper-to-code fidelity require their own evidence. No correction or retraining is performed.",["framework_endpoint_decisions","source_definition_evidence"],"GUIDANCE_TELEMETRY_LIMITED")
    comparisons=additional.get("comparison",{}).get("tables",{}).get("paired_FR_comparisons",[])
    cg=_groups(comparisons,"condition")
    s11=[]
    for c in CONDITIONS:
        rr=cg.get((c,),[])
        valid=[r for r in rr if _num(r.get("exact_signflip_two_sided_p"))]
        s11.append([c,"Common FR; prior exploratory paired sign-flip",len(rr) if rr else None,
                    len(valid) if rr else None,len(rr)-len(valid) if rr else None,
                    sum(r.get("holm_below_0p05_exploratory") is True for r in valid) if rr else None,
                    sorted({r.get("holm_family_size_including_held") for r in rr}) if rr else None,
                    "Preserved exploratory; pairing/exchangeability not established"])
    add("S11","Preserved exploratory statistical comparisons",[("condition","Condition"),("endpoint","Endpoint/test"),("planned","Saved family slots"),("calculated","Saved p-values"),("held","Held slots"),("holm_reject","Recorded Holm rejections"),("family_size","Whole family size"),("status","Status")],s11,
        "No tests recomputed and no family narrowed. The original 342-slot Holm family reserves held slots as p=1 for adjustment only, not as measured p-values. With ten signs, the minimum two-sided p is 2/1024 and the best first adjusted p is .66796875; non-rejection is not equivalence. This differs from other configurations' inference contracts and is explicitly a preserved exploratory analysis, not a common confirmatory test.",
        ["additional.comparison.tables.paired_FR_comparisons","statistical_resolution"],"PRESERVED_EXPLORATORY_ASSUMPTIONS_UNVALIDATED" if comparisons else "COMPARISON_ARTIFACT_UNAVAILABLE")
    s12=[]
    for fw in FRAMEWORKS:
        rr=[r for r in comparisons if fw in (r.get("left_framework"),r.get("right_framework"))]
        s12.append([fw,sum(r["framework"]==fw for r in candidates),len(rr) if comparisons else None,
                    sum(_num(r.get("exact_signflip_two_sided_p")) for r in rr) if comparisons else None,
                    "Fixed-controller exploratory common FR only; no independent-agent/general native inference"])
    add("S12","Within-condition inference coverage and native scope",[("framework","Framework"),("common_runs","Common runs"),("within_condition_planned_contrasts","Saved contrast participation"),("with_valid_current_p","Saved p available"),("status","Scope")],s12,
        "Each pair appears under both participating frameworks; do not sum as independent contrasts. Repetition labels alone do not certify pairing or exchangeability. No cross-task ranking or replacement inference introduced.",["additional.comparison.tables.paired_FR_comparisons","run_metrics"])
    s13=[]
    for fw in FRAMEWORKS:
        rr=fg.get((fw,),[]); cr=[r for r in rr if r.get("comparison_candidate") is True]
        events=[r for r in cr if r.get("first_failure_eligible_ordinal") is not None]
        noevent=len(cr)-len(events); outside=len(rr)-len(cr)
        pr=[physical[r["store_id"]] for r in events if r["store_id"] in physical]
        s13.append([fw,len(rr),len(events),noevent,outside,
                    _median(r.get("first_failure_eligible_ordinal") for r in events),
                    _median(r.get("first_failure_charged_evaluation_count") for r in pr),
                    len(pr),sum(_num(r.get("ttf_active_lower_bound_seconds")) for r in events),
                    sum(_num(r.get("exact_ttf_seconds")) for r in events)])
        for col,n in (("Observed common failure",len(events)),("No failure in eligible sequence",noevent),("Not common-comparison eligible",outside)):
            figure_data["SF2"].append(_cell(fw,col,n if rr else None,len(rr) if rr else None,
                reason=("Unit-store status; committed evaluation counts separately verified for the common candidates" if physical else
                        "Unit-store status; first failure is positioned by eligible ordinal only; physical evaluation counts are unavailable")))
    add("S13","First-failure events, execution counts and clocks",[("framework","Framework"),("jobs","Unit stores"),("event_observed","Observed common event"),("right_censored","No common event observed"),("unavailable","Not common eligible"),("median_first_failure_eligible_ordinal","Median eligible ordinal"),("median_first_failure_charged_evaluation_count","Median committed evaluation count"),("physical_count_verified_runs","Physical count verified"),("lower_bound_events","Lower-bound clocks"),("timed_events","Exact TTF available")],s13,
        "The median is event-only, not survival-adjusted. Eligible ordinal and one-based committed evaluation count are distinct definitions. Where separately verified prefix evidence is supplied, both are reported without assuming they are interchangeable. The committed evaluation count excludes calibration, native and generation scopes and uncommitted interrupted work. Missing/inapplicable endpoints are not censored. Lower bounds are not exact TTF.",
        ["run_metrics","first_failure_audit","prefix_evidence.first_failure_physical_rows"])
    timing=src["timing_audit"]; tbyid={r["store_id"]:r for r in timing}
    s14=[]
    for key,rr in sorted(_groups(timing,"source","kind","stage","framework").items(),key=lambda kv:str(kv[0])):
        scopes=defaultdict(float)
        for r in rr:
            for k,v in r.get("exclusive_cost_sums_seconds",{}).items():
                if _num(v): scopes[k]+=v
        for scope,secs in sorted(scopes.items()): s14.append([*key,scope,secs,len(rr)])
    add("S14","Recorded computational work and timing scopes",[("origin","Source"),("kind","Store kind"),("stage","Stage"),("framework","Framework"),("scope","Observed episode component"),("observed_seconds","Recorded seconds"),("segments","Contributing stores")],s14,
        "Exclusive observed component sums only, not full method runtime or makespan. Do not add episode-wall or cumulative active clocks to these components. Unrecorded setup/training/generation excluded; A/B and corrected/imported C stay separate. No controlled speed ranking.",["timing_audit","status_lineage_audit"])
    gaps=[r for r in timing if r.get("missing_tail_episodes",0) or r.get("invalid_or_missing_active_time_count",0) or r.get("invalid_or_missing_episode_wall_count",0)]
    add("S15","Timing gaps and exact-runtime limits",[("framework","Framework"),("condition","Condition"),("tester_rep","Tester rep"),("kind","Store kind"),("source","Source"),("missing_tail_episodes","Missing-tail markers"),("invalid_or_missing_episode_wall_count","Missing episode-wall fields"),("store_id","Store identity")],gaps,
        "Missing intervals are not imputed, zero-filled or reconstructed from timestamps. Absence of a missing-tail marker is not proof of full-method coverage or comparable hardware.",["timing_audit"])
    for fw in FRAMEWORKS:
        rr=[tbyid[r["store_id"]] for r in fg.get((fw,),[]) if r["store_id"] in tbyid]
        for col,key,predicate in (("No recorded missing tail","missing_tail_episodes",lambda v:v==0),
                                  ("Recorded missing tail","missing_tail_episodes",lambda v:_num(v) and v>0),
                                  ("Episode-wall fields complete","invalid_or_missing_episode_wall_count",lambda v:v==0)):
            figure_data["SF3"].append(_cell(fw,col,sum(predicate(r.get(key)) for r in rr) if rr else None,len(rr) if rr else None,
                reason="Store field-coverage indicator; columns overlap and do not certify full runtime"))
    pref=prefix.get("prefix_summary_rows",[])
    s16=[[r.get("framework"),r.get("condition"),r.get("prefix_budget"),r.get("candidate_runs"),r.get("prefix_attained_runs"),
           r.get("unattained_runs"),r.get("numeric_FR_runs"),r.get("mean_run_FR_at_prefix"),
           r.get("mean_distinct_failing_inputs_at_prefix")] for r in pref]
    if not s16:
        s16=[[fw,c,None,len(fc.get((fw,c),[])),None,None,None,None,None] for fw in FRAMEWORKS for c in CONDITIONS]
    add("S16","Recorded prefix-budget observations",[("framework","Framework"),("condition","Condition"),("prefix_N","Evaluation prefix"),("candidate_runs","Candidate runs"),("prefix_reached","Reached"),("unattained","Unattained"),("common_observed_runs","Numeric prefix FR runs"),("mean_prefix_fr","Mean prefix FR (fraction)"),("mean_distinct_failing_inputs","Mean distinct failing starts")],s16,
        "Each supported prefix uses actual committed evaluation indices; a 499-execution run never supplies a fabricated 500-execution prefix. Means use only attained runs, with the number reaching the prefix explicit. FR is a fraction from 0 to 1. Prefixes are nested views of the same trials, not independent repetitions. The 50/100/250 diagnostic grid is post hoc; the original 300/500 slots are retained when supplied. Failing start cases are not independent defects.",
        ["prefix_evidence.prefix_summary_rows"],"SUPPORTED_RECORDED_PREFIXES" if pref else "UNAVAILABLE_ORDERED_BUDGET_EVIDENCE")
    tax=[r for r in src["failure_taxonomy"] if r.get("comparison_candidate") is True
         and r.get("cohort")=="whole_evaluation_comparison_candidate"]
    for r in tax:
        if r.get("store_id") not in candidate_by_id or r.get("episodes") != candidate_by_id[r["store_id"]]["primary_eligible_episodes"]:
            raise ValueError("Common taxonomy cohort/denominator does not match eligible run")
    tg=_groups(tax,"framework","condition","label")
    s17=[]
    for (fw,c,label),rr in sorted(tg.items()):
        n=_sum(rr,"episodes"); f=_sum(rr,"failure_true_count")
        s17.append([fw,c,label,_sum(rr,"count"),f,n,f/n if n else None,
                    "CONTEXT_NOT_FAILURE" if label=="normal_horizon_truncation" else "OBSERVABLE_OUTCOME"])
    add("S17","Observable symptoms and distinctness limits",[("framework","Framework"),("condition","Condition"),("symptom","Label"),("all_label_count","All occurrences"),("count","Label on failed episodes"),("eligible_games","Eligible episodes"),("rate","Failed-label/eligible fraction"),("status","Meaning")],s17,
        "Labels can overlap and are not causal-defect counts. Normal 200-step truncation is context, not failure, and is excluded from figures. Exact distinct failing start inputs are separately exported in prefix evidence, not substituted for failure-type diversity. Missing support is not zero.",
        ["failure_taxonomy","prefix_evidence.run_distinctness_rows"])
    labels=sorted({r["label"] for r in tax if r["label"]!="normal_horizon_truncation"})
    for fw in FRAMEWORKS:
        for label in labels:
            rr=[r for r in tax if r["framework"]==fw and r["label"]==label and r["condition"] in FAULTS]
            figure_data["SF1"].append(_cell(fw,label,_sum(rr,"failure_true_count"),_sum(rr,"episodes"),
                reason="Injected-fault conditions only; pooled descriptive symptom fraction") if rr else _missing(fw,label,"Outside common symptom cohort","OUT"))
        for c in CONDITIONS[:2]:
            for label in labels:
                rr=tg.get((fw,c,label),[])
                figure_data["SF4"].append(_cell(fw,c+": "+label,_sum(rr,"failure_true_count"),_sum(rr,"episodes"),
                    reason="Clean/sham task symptom, never detector false-positive count") if rr else _missing(fw,c+": "+label,"Outside common symptom cohort","OUT"))
    s18=[[r.get("framework"),r.get("configuration"),r.get("observed_pairs"),r.get("eligible_pairs"),r.get("kill_rate"),
          r.get("killable"),r.get("trivial"),None,None,r.get("status")] for r in src.get("native_mutant_calibration",[])]
    for r in src.get("native_population_outcomes",[]):
        s18.append([r.get("framework"),"POPULATION: "+str(r.get("native_verdict")),r.get("training_blocks_declared_by_decision"),
                     None,None,r.get("selected_configurations_count"),None,r.get("mutation_score_strong"),
                     r.get("mutation_score_weak"),r.get("execution_variant")])
    add("S18","Native mutation-population outcomes and limits",[("framework","Framework"),("configuration","Mutation/population"),("blocks","Observed matched blocks"),("eligible","Filter-eligible pairs"),("alarms","Calibration kill fraction"),("retained","Killable/selected count"),("trivial","Trivial"),("mutation_score_strong","Strong score"),("mutation_score_weak","Weak score"),("generator","Status/variant")],s18,
        "μPRL's ten completed calibration configurations are not killable; an empty selected population leaves strong/weak scores undefined, not zero. The calibration kill fraction is not a generator mutation score. The RLMutation C terminal result is distinct from the original A error; imported blocks 1–9 are not new C training. Omitted detailed GLM arrays remain unavailable.",
        ["native_mutant_calibration","native_population_outcomes","status_lineage_audit"])
    s19=[[r.get("item"),r.get("status"),r.get("completed_output")] for r in src.get("publication_readiness",[])]
    s19 += [[r.get("metric"),r.get("status"),r.get("definition")] for r in src.get("metric_readiness",[])]
    s19 += [[r.get("id"),r.get("classification"),r.get("issue")] for r in src.get("remaining_publication_gaps",[])]
    s19 += [["Threshold sensitivity","COMPUTED_SAME_SAVED_CASES","Primary threshold -300 unchanged; alternative thresholds do not rerun adaptive test generation"],
            ["Publication alignment","28_SLOTS_AND_7_FIGURE_TYPES","Presentation complete; not scientific approval of every optional claim"]]
    add("S19","Analysis closure, oracle sensitivity and remaining limits",[("item","Item"),("status","Status"),("reason","Evidence/missing prerequisite")],s19,
        "The absence of an optional metric need not prevent honestly scoped publication; it does prevent unsupported claims. Harmonization is not experimental or scientific finalization.",
        ["publication_readiness","metric_readiness","remaining_publication_gaps","threshold_sensitivity_groups"])
    sd=analysis.get("source_definition_evidence",{})
    s20=[["Original source identity",sd.get("declared_original_source_id"),sd.get("binding_scope")],
          ["Recomputed source manifest",sd.get("source_manifest_digest_recomputed"),sd.get("source_extraction_method")],
          ["Embedded original package",sd.get("embedded_execution_package_sha256"),"Not independent runtime-monkeypatch attestation"]]
    for key in ("study_id","source_id","scientific_config_id","subject_id","model_id","controller_id","oracle_id","taxonomy_id","execution_variant"):
        s20.append([key,sorted({r[key] for r in runs if r.get(key) is not None}),"Distinct identities preserved; not silently pooled"])
    s20 += [["C lineage","Imported blocks 1–9; new block 10","Preserve original execution statuses and the separate population"],
            ["STARLA unresolved unit","A/member_lock_0/tester_rep3","External session-ledger dispute retained; no automatic upgrade"]]
    add("S20","Evidence identity and correction lineage",[("identity","Identity"),("value","Value"),("verification","Evidence scope")],s20,
        "Source-hash binding certifies specific retained bytes, not blanket dynamic replay equivalence. Recovery variants and selected evidence stay attributable.",
        ["source_definition_evidence","run_metrics","status_lineage_audit"])
    runtime=additional.get("runtime_metadata",[])
    s21=[[r.get("scope"),r.get("device"),r.get("python"),r.get("packages"),r.get("status")] for r in runtime]
    if not s21:
        s21=[["Original A/B experiment",None,None,None,"Runtime metadata not in aggregate input"],
             ["Corrected/imported C lineage",sorted({x for r in src.get("status_lineage_audit",[]) if r.get("source")=="C" for x in r.get("observed_gpu_names",[])}),None,None,"Device names only; not timing comparability"],
             ["Report generation","CPU-capable; no controller execution","Captured by report builder","Standard-library transformations; plotting/PDF dependencies separately logged","Not experimental dependencies"]]
    add("S21","Experimental and reporting environments",[("scope","Scope"),("device","Device"),("python","Python"),("packages","Recorded packages"),("status","Evidence status")],s21,
        "Reporting runtime is not substituted for experimental runtime. Hardware model names alone do not establish equal load/concurrency or comparable elapsed-time cost.",["status_lineage_audit"],"RUNTIME_EVIDENCE_PARTIAL")
    s22=[]
    for name,rows in sorted(src.items()):
        fields=sorted({k for r in rows if isinstance(r,dict) for k in r})
        s22.append([name,len(rows),fields,len(_json(rows).encode())])
    add("S22","Retained analysis-export inventory",[("file","Analytical source table"),("rows","Rows"),("columns","Typed fields"),("bytes","Canonical JSON bytes")],s22,
        "Typed aggregate schema, not an assertion that every raw asset is included. Byte counts are for canonical JSON, not original CSV sizes. Store IDs and semantic units govern joins; sources and outputs are separately checksummed.",["analysis.tables"])
    s23=[["Common subject","Replications","Saved-controller tester repetitions; not new independently trained agents"],
         ["Native population","Units","Training blocks and population results are separate from tester runs"],
         ["Testing","Repetition IDs",sorted({r["tester_rep"] for r in candidates if r.get("tester_rep") is not None})],
         ["Testing","Pairing/RNG","Shared integer IDs/seeds alone do not prove exchangeability or independent trials"],
         ["Counterfactual validation","Source-defined matching",definitions.get("counterfactual_matching")],
         ["Planner","CEM fault",definitions.get("fault_cem_low_elites")],
         ["Training/planner","Full numeric settings","Not reconstructed from aggregate rates; exact source audit required"]]
    s23 += [[r.get("section"),r.get("setting"),r.get("value")] for r in additional.get("training_contract",[])]
    add("S23","Training, inference and seed contract",[("section","Section"),("setting","Setting"),("value","Recorded/source-audited contract")],s23,
        "Pendulum has no opponent. No Connect4 player/opponent settings or Taxi planning assumptions are imported. Historical training, bounded native learning and fixed-controller testing are distinct.",["source_definition_evidence","run_metrics","status_lineage_audit"],"NUMERIC_SETTINGS_PARTIAL")
    captions={
      "F1":"Unweighted mean per-run FR. Native/scoped framework slots remain visible as unavailable. This is not an eighteen-framework ranking or detector-accuracy comparison.",
      "F2":"Stage-specific instrumentation in the generated common cohort, not a fixed held-out panel. These stages are not a strict funnel and do not estimate causal recall.",
      "F3":"Fraction of selected matched-input/request cases with a fault failure and clean pass. This is not run-level exposure, causal attribution, detector recall or a population estimate.",
      "SF1":"Observable symptoms in the injected-fault common cohort. Normal horizon truncation is excluded; symptom labels are not underlying defects.",
      "SF2":("Recorded first-common-failure/censoring and scope status across unit stores. For the common-comparison candidates, separately reverified contiguous per-evaluation scope indices establish one-based committed evaluation-execution counts (S13). Those counts exclude other budget scopes and uncommitted work and are not elapsed time. Restricted or otherwise non-common-eligible stores are not coded as no-failure runs. Exact TTF remains unavailable." if physical else
              "Recorded first-common-failure/censoring and scope status across unit stores. First failures are positioned by eligible ordinal; committed evaluation-execution counts are unavailable without separately verified ordered evidence. Restricted or otherwise non-common-eligible stores are not coded as no-failure runs. Exact TTF remains unavailable."),
      "SF3":"Overlapping indicators of recorded field coverage, not exact runtime, equal hardware or full-method cost coverage.",
      "SF4":"Clean/sham task symptoms, never detector false positives."}
    # The shared publication layout has eighteen framework columns, not rows.
    for fid, cells in figure_data.items():
        if fid != "F2":
            for cell in cells:
                cell["row"],cell["column"]=cell["column"],cell["row"]
    specs={fid:dict(row_order=list(FAULTS) if fid=="F2" else list(dict.fromkeys(r["row"] for r in figure_data[fid])),
                   column_order=list(dict.fromkeys(r["column"] for r in figure_data[fid])) if fid=="F2" else list(FRAMEWORKS),
                   caption=caption,units="Percent (%)") for fid,caption in captions.items()}
    expected=["T"+str(i) for i in range(1,6)]+["S"+str(i) for i in range(1,24)]
    if [r["id"] for r in tables]!=expected:
        raise AssertionError("Table slot sequence")
    return dict(version=VERSION,tables=tables,alignment=alignment,figure_data=figure_data,figure_specs=specs,
        summary=dict(configuration="PETS-Pendulum",table_slots=28,figure_slots=7,
                     framework_slots=list(FRAMEWORKS),research_questions=RQS,
                     eligible_common_runs=len(candidates),unit_stores=len(runs),
                     original_analysis_sha256=hashlib.sha256(_json(analysis).encode()).hexdigest(),
                     original_analysis_hash_scope="SHA-256 of canonical JSON serialization, not original file bytes; file-byte hashes are recorded separately by the report builder",
                     publication_ready=False,scientific_validity_finalized=False,new_experiments_started=False,
                     primary_oracle_changed=False,new_significance_tests=False,
                     all_required_publication_analyses_completed=False,same_reporting_contract=True,
                     same_environment_oracles=False,comparison_artifact_supplied=bool(comparisons),
                     physical_prefix_evidence_supplied=bool(physical)))
