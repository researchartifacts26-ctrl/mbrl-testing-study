"""Read committed evidence only; export partial, first-run and final reviews.

This module has no learner, framework-runner or environment execution import.
Writing is restricted to the explicitly selected analysis output directory.
"""
from __future__ import annotations
import collections
import html
import json
from pathlib import Path
import time
import zipfile
import numpy as np
import pandas as pd
from .config import FRAMEWORKS
from .persistence import CommitStore
from .statistics import bootstrap_mean,compare_independent,apfd_from_matrix,censoring_summary
from .util import digest,hash_file,atomic_json,atomic_bytes,read_json,now,plain,EvidenceError,seed_from


def _csv(rows,path):
    frame=pd.DataFrame(rows)
    frame.to_csv(path,index=False)
    return frame


def _unit_summary(store,identity):
    records=store.records()
    all_episodes=[r for r in records if r.get("record_type")=="episode"]
    episodes=sorted([r for r in all_episodes if r.get("budget_scope")=="evaluation"],key=lambda r:r["scope_index"])
    primary=[r for r in episodes if r.get("primary_endpoint_eligible") and r.get("subject_id")==identity.get("subject_id")
             and r.get("failure") is not None]
    failures=[r for r in primary if r["failure"]]
    physical_time=float(sum(r.get("wall_seconds",0.) for r in episodes)) if episodes else None
    first=failures[0] if failures else None
    verified=False;ttf_reason="no_observed_primary_failure_censored"
    if first:
        trace=store.read_trace(first)
        total=float(np.sum(trace.get("base_rewards",trace["rewards"])))
        verified=len(trace["actions"])==200 and abs(total-float(first["task_return"]))<=1e-7 and total<=-300.
        if not verified:raise EvidenceError("First failure disagrees with its complete saved trace")
        ttf_reason=None
    first_index=int(first["scope_index"])+1 if first else None
    ttf_physical=sum(r["wall_seconds"] for r in episodes if r["scope_index"]<first_index) if first_index is not None else None
    prefixes={}
    for n in (300,500):
        charged=[r for r in episodes if r["scope_index"]<n]
        selected=[r for r in primary if r["scope_index"]<n]
        prefixes[f"charged_prefix_{n}_reached"]=len(charged)>=n
        prefixes[f"eligible_primary_at_prefix_{n}"]=len(selected) if len(charged)>=n else None
        prefixes[f"FR_at_charged_prefix_{n}"]=float(np.mean([r["failure"] for r in selected])) if len(charged)>=n and selected else None
        prefixes[f"prefix_{n}_reason"]=None if len(charged)>=n and selected else "actual_charged_prefix_not_reached_or_no_compatible_primary_outcomes"
    sessions=[]
    for p in (store.root/"sessions").glob("*.json"):
        sessions.append(read_json(p))
    timing_gap=any(s.get("unobserved_tail_possible",True) for s in sessions)
    observed_active=sum(s["observed_wall_lower_bound_seconds"] for s in sessions) if sessions else None
    generation_fitting=sum(r["exclusive_seconds"] for s in sessions for r in s.get("exclusive_cost_ledger",[])
                          if any(w in r["scope"] for w in ["generation","fitting","statistical"])) if sessions else None
    summaries=[r for r in records if r.get("record_type")=="method_summary"]
    status=summaries[-1]["status"] if summaries else "running_or_interrupted"
    result={**{k:identity.get(k) for k in ["framework","condition","tester_rep","training_block","stage","subject_id","controller_id","fault_instance_id"]},
        "unit_id":store.identity_hash,"status":status,"charged_evaluation_executions":len(episodes),
        "total_all_scope_physical_executions":len(all_episodes),"eligible_primary_executions":len(primary),
        "primary_failures":len(failures),"primary_FR":len(failures)/len(primary) if primary else None,
        "primary_FR_reason":None if primary else "no_compatible_full_horizon_primary_actor_outcomes",
        "distinct_failing_inputs":len({r["input_id"] for r in failures}),
        "distinct_failing_semantic_groups":len({r["semantic_group"] for r in failures}),
        "semantic_grouping":"angle8_velocity4_v1; input-region diversity, not root-fault diversity",
        "primary_input_duplicates":len(primary)-len({r["input_id"] for r in primary}),
        "duplicate_rate":1-len({r["input_id"] for r in primary})/len(primary) if primary else None,
        "invalid_action_count":sum(r.get("invalid_action",False) for r in all_episodes),
        "process_error_count":sum(r.get("process_error") is not None for r in all_episodes),
        "generation_invalid_count":None,"generation_invalid_reason":"Use method-specific generator rejection counters; invalid actions are a different unit",
        "state_region_coverage":len({r["semantic_group"] for r in primary})/32 if primary else None,
        "native_coverage":summaries[-1].get("summary",{}).get("archive_coverage") if summaries else None,
        "TTF_event":bool(first),"TTF_first_failure_trace_verified":verified,
        "TTF_charged_execution_index":first_index,"TTF_execution_seconds":ttf_physical,
        "TTF_active_seconds_lower_bound":first.get("active_time_lower_bound_seconds") if first else None,
        "TTF_active_timing_gap":first.get("active_time_has_missing_tail") if first else None,
        "TTF_censor_at_charged_count":None if first else len(episodes),
        "TTF_censor_at_execution_seconds":None if first else physical_time,"TTF_reason":ttf_reason,
        "physical_execution_seconds":physical_time,"observed_active_seconds_lower_bound":observed_active,
        "active_time_complete":bool(sessions) and not timing_gap,"missing_timing_tail":timing_gap,
        "tester_generation_fitting_exclusive_seconds":generation_fitting,
        "primary_failures_per_execution_second":len(failures)/physical_time if primary and physical_time and physical_time>0 else None,
        "active_failure_efficiency":len(failures)/observed_active if primary and observed_active and not timing_gap else None,
        "active_failure_efficiency_reason":None if primary and observed_active and not timing_gap else "no_eligible_primary_outcomes_or_incomplete_active_timing",
        "APFD":None,"APFDc":None,"APFD_reason":"No complete ordered test-by-independent-fault detection matrix for this unit",
        **prefixes}
    return result,all_episodes,records,summaries[-1].get("summary",{}) if summaries else None


def _flatten_decision(row,unit):
    alarm=row.get("native_alarm")
    if alarm is None and isinstance(row.get("verdict"),bool):alarm=row["verdict"]
    return {"unit_id":unit,"decision_id":row.get("decision_id"),"framework":row.get("framework"),
        "condition":row.get("condition"),"tester_rep":row.get("tester_rep"),"claim":row.get("claim"),
        "native_unit":row.get("unit"),"verdict":row.get("verdict"),"native_alarm":alarm,
        "truth":row.get("truth"),"truth_reason":row.get("truth_reason"),
        "evidence_count":len(row.get("evidence_ids",[])),"population_verdict_id":row.get("population_verdict_id"),
        "dataset_split_id":row.get("dataset_split_id"),"p_value":row.get("p_value",row.get("result",{}).get("p_value") if isinstance(row.get("result",{}),dict) else None)}


def _plots(endpoints,output,colors):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figures=[]
    if endpoints.empty or "primary_FR" not in endpoints:return figures
    eligible=endpoints[endpoints.primary_FR.notna()]
    clean=eligible[eligible.condition=="clean"]
    if not clean.empty:
        means=clean.groupby("framework").primary_FR.mean().reindex([x for x in FRAMEWORKS if x in set(clean.framework)])
        fig,ax=plt.subplots(figsize=(max(8,len(means)*.63),4.5),layout="constrained")
        ax.bar(means.index,means.values,color=[colors["FRAMEWORK_COLORS"][x] for x in means.index])
        ax.set(ylabel="Recorded primary task failure rate",ylim=(0,1),title="PETS-style / Pendulum — clean condition")
        ax.tick_params(axis="x",labelrotation=50);ax.spines[["top","right"]].set_visible(False)
        path=output/"clean_failure_rates.png";fig.savefig(path,dpi=170);plt.close(fig);figures.append(path)
    if not eligible.empty:
        table=eligible.pivot_table(index="framework",columns="condition",values="primary_FR",aggfunc="mean")
        table=table.reindex([x for x in FRAMEWORKS if x in table.index]);data=table.to_numpy(float)
        fig,ax=plt.subplots(figsize=(max(7,len(table.columns)*1.35),max(5,len(table)*.36)),layout="constrained")
        cmap=plt.get_cmap("viridis").copy();cmap.set_bad("#e5e7eb")
        image=ax.imshow(np.ma.masked_invalid(data),vmin=0,vmax=1,cmap=cmap,aspect="auto")
        ax.set_xticks(range(len(table.columns)),table.columns,rotation=30,ha="right");ax.set_yticks(range(len(table)),table.index)
        ax.set_title("Mean primary task failure rate, kept separate by condition")
        for i in range(len(table)):
            for j in range(len(table.columns)):
                ax.text(j,i,f"{data[i,j]:.2f}" if np.isfinite(data[i,j]) else "—",ha="center",va="center",color="white" if np.isfinite(data[i,j]) and data[i,j]<.55 else "black",fontsize=8)
        fig.colorbar(image,ax=ax,label="Task failure rate")
        path=output/"failure_rate_by_condition.png";fig.savefig(path,dpi=170);plt.close(fig);figures.append(path)
    return figures


def analyze(result_root,output_root,*,repetitions=(1,),final=False,bootstrap_resamples=2000,permutation_resamples=9999):
    root=Path(result_root).resolve();outbase=Path(output_root).resolve()
    if outbase==root or root in outbase.parents:raise EvidenceError("Read-only analysis output must be outside raw evidence tree")
    reps=sorted(set(int(x) for x in repetitions));tag="all_10_repetitions" if reps==list(range(1,11)) else "rep_"+"_".join(f"{x:02d}" for x in reps)
    output=outbase/tag;output.mkdir(parents=True,exist_ok=True)
    manifest=read_json(root/"manifest.json") if (root/"manifest.json").exists() else None
    endpoints=[];decisions=[];taxonomy=[];scope_costs=[];progress=[];native=[];native_records=[];sample_evidence=[];unit_refs=[]
    seen={};unit_paths={};training_ids=set();fit_ids=set();last_print=time.monotonic();sample_count=collections.Counter()
    paths=sorted((root/"units").glob("*/commit_manifest.json")) if (root/"units").exists() else []
    for index,path in enumerate(paths):
        m=read_json(path);identity=m["identity"]
        if identity.get("tester_rep") is not None and identity["tester_rep"] not in reps:continue
        if manifest and (identity["source_id"]!=manifest["source_id"] or identity["scientific_config_id"]!=manifest["scientific_config_id"]):
            raise EvidenceError("Analysis refuses mixed source/configuration identities")
        uid=m["identity_hash"]
        if uid in seen:
            if seen[uid]!=m["last_hash"]:raise EvidenceError("Duplicate unit ID with conflicting evidence")
            continue
        seen[uid]=m["last_hash"]
        unit_paths[uid]=path.parent
        store=CommitStore(path.parent,identity,read_only=True)
        summary,episodes,records,native_summary=_unit_summary(store,identity)
        endpoints.append(summary);unit_refs.append({"unit_id":uid,"identity":identity,"last_hash":m["last_hash"],"record_count":m["event_count"]})
        progress.append({k:summary.get(k) for k in ["framework","condition","tester_rep","training_block","stage","status","charged_evaluation_executions","total_all_scope_physical_executions","missing_timing_tail"]})
        if native_summary:native.append({"unit_id":uid,"identity":identity,"result":native_summary})
        for row in records:
            if row.get("record_type")=="native_decision":decisions.append(_flatten_decision(row,uid))
            if row.get("record_type") in {"native_decision","method_summary"}:
                native_records.append({**row,"identity":identity})
            if row.get("record_type_detail")=="training_asset_consumer":training_ids.add(row["training_instance_id"])
            if row.get("mechanism")=="tester_fit_asset":fit_ids.add(row["fit_id"])
        for label,count in collections.Counter(x for e in episodes for x in e.get("taxonomy_labels",[])).items():
            taxonomy.append({"unit_id":uid,"framework":identity["framework"],"condition":identity["condition"],
                "tester_rep":identity.get("tester_rep"),"label":label,"count":count,"multilabel":True})
        for scope,group in itertools_group(episodes,"budget_scope"):
            scope_costs.append({"unit_id":uid,"framework":identity["framework"],"condition":identity["condition"],
                "scope":scope,"physical_executions":len(group),"execution_seconds":sum(e["wall_seconds"] for e in group),
                "timing_complete":all(e.get("wall_seconds") is not None for e in group)})
        candidates=([next((e for e in episodes if e.get("failure") is True),None),episodes[0] if episodes else None])
        for e in candidates:
            if e is None or sample_count[identity["framework"]]>=2:continue
            if any(x["episode_id"]==e["episode_id"] for x in sample_evidence):continue
            sample_evidence.append({"episode_id":e["episode_id"],"unit_id":uid,"store_root":str(store.root),"record":e})
            sample_count[identity["framework"]]+=1
        if time.monotonic()-last_print>25:
            print(f"Read-only review: {index+1}/{len(paths)} committed unit manifests inspected",flush=True);last_print=time.monotonic()
    expected=read_json(root/"expected_units.json") if (root/"expected_units.json").exists() else []
    expected=[j for j in expected if j.get("tester_rep") is None or j["tester_rep"] in reps]
    present={digest({k:x.get(k) for k in ["framework","condition","tester_rep","training_block","stage"]}) for x in endpoints}
    for j in expected:
        if digest(j) not in present:progress.append({**j,"status":"not_started","charged_evaluation_executions":0,
            "total_all_scope_physical_executions":0,"missing_timing_tail":None})
    counts=collections.Counter(r["status"] for r in progress)
    epframe=_csv(endpoints,output/f"endpoints_{tag}.csv")
    _csv(progress,output/f"progress_{tag}.csv");_csv(decisions,output/f"native_decisions_{tag}.csv")
    _csv(taxonomy,output/f"failure_taxonomy_{tag}.csv");_csv(scope_costs,output/f"physical_cost_scopes_{tag}.csv")
    atomic_json(output/f"native_results_{tag}.json",native)
    from .learning_analysis import native_analysis_tables
    for name,rows in native_analysis_tables(native_records).items():
        _csv(rows,output/f"native_{name}_{tag}.csv")
    groups=collections.defaultdict(list)
    for row in decisions:groups[(row["framework"],row["claim"],row["native_unit"])].append(row)
    confusion=[]
    for (framework,claim,unit),rows in groups.items():
        negatives=[r for r in rows if r["truth"] is False and isinstance(r["native_alarm"],bool)]
        fp=sum(r["native_alarm"] for r in negatives)
        confusion.append({"framework":framework,"claim":claim,"native_unit":unit,"false_positive_numerator":fp,
            "known_negative_decision_denominator":len(negatives),"FPR":fp/len(negatives) if negatives else None,
            "FPR_reason":None if negatives else "no_independent_known_negative_truth_for_this_claim_and_decision_unit",
            "unknown_truth_count":sum(r["truth"] is None for r in rows),
            "unknown_or_pending_alarm_count":sum(not isinstance(r["native_alarm"],bool) for r in rows),
            "shared_controls_retained":True,"inferential_independence_assumed":False})
    _csv(confusion,output/f"claim_specific_false_positives_{tag}.csv")
    thresholds=manifest["scientific_config"].get("thresholds",[-400,-350,-300,-250]) if manifest else [-400,-350,-300,-250]
    sensitivities=[]
    for ref in unit_refs:
        d=unit_paths[ref["unit_id"]]
        store=CommitStore(d,ref["identity"],read_only=True)
        eligible=[r for r in store.records() if r.get("record_type")=="episode" and r.get("budget_scope")=="evaluation" and r.get("primary_endpoint_eligible") and r.get("subject_id")==ref["identity"].get("subject_id") and r.get("failure") is not None]
        for threshold in thresholds:
            n=len(eligible);f=sum(r["task_return"]<=threshold for r in eligible)
            sensitivities.append({"unit_id":ref["unit_id"],"framework":ref["identity"]["framework"],"condition":ref["identity"]["condition"],
                "tester_rep":ref["identity"].get("tester_rep"),"threshold":threshold,"operator":"<=","eligible_trace_count":n,
                "failure_count":f,"FR":f/n if n else None,"same_saved_traces":True,"primary":threshold==-300.})
    _csv(sensitivities,output/f"threshold_sensitivity_{tag}.csv")
    aggregates=[];inferential=[];survival=[]
    if not epframe.empty:
        for (framework,condition),g in epframe[epframe.tester_rep.notna()].groupby(["framework","condition"]):
            for metric in ["primary_FR","distinct_failing_inputs","physical_execution_seconds","active_failure_efficiency"]:
                vals=g[metric].dropna().to_numpy(float)
                summary=bootstrap_mean(vals,seed_from(framework,condition,metric),bootstrap_resamples)
                aggregates.append({"framework":framework,"condition":condition,"metric":metric,"valid_runs":len(vals),
                    "expected_runs":10,"ten_valid_observations":len(vals)==10,"estimand":"conditional_on_fixed_subject_fault_and_shared_preparation",**summary})
            if g.eligible_primary_executions.sum()>0:
                samples=[{"duration":r.TTF_charged_execution_index if r.TTF_event else r.TTF_censor_at_charged_count,"event":bool(r.TTF_event)} for r in g.itertuples()]
                survival.append({"framework":framework,"condition":condition,**censoring_summary(samples)})
        if len(reps)>=2:
            for condition,g in epframe[(epframe.tester_rep.notna()) & (epframe.status=="complete")].groupby("condition"):
                vals={name:part.primary_FR.dropna().tolist() for name,part in g.groupby("framework")}
                inference=compare_independent(vals,seed=seed_from(condition,"inference"),resamples=permutation_resamples,
                    family=f"pets_pendulum/{condition}/primary_FR/all_eligible_framework_pairs")
                inferential.append({"condition":condition,"endpoint":"primary_FR",**inference})
    _csv(aggregates,output/f"run_aggregates_{tag}.csv")
    atomic_json(output/f"inference_{tag}.json",inferential if len(reps)>1 else {"status":"descriptive_only","reason":"one_repetition"})
    atomic_json(output/f"censored_TTF_{tag}.json",survival)
    exposure=[];catalogue=root/"independent_validation/fault_catalogue.json"
    if catalogue.exists():
        for condition,row in read_json(catalogue).items():
            for case in row["cases"]:exposure.append({"condition":condition,"fault_instance_id":row["fault_instance_id"],**case})
    _csv(exposure,output/f"independent_fault_exposure_{tag}.csv")
    colors=read_json(Path(__file__).parent.parent/"configs/visual_identity.json")
    figures=_plots(epframe,output,colors)
    finished_populations={r["framework"] for r in progress if r.get("stage")=="native_population" and
                          (r["status"]=="complete" or r["status"].startswith("inconclusive") or r["status"]=="no_eligible_nontrivial_killable_mutants")}
    def resolved(row):
        status=row["status"]
        return status in {"complete","operator_ineligible","methodologically_ineligible","scientific_precondition_ineligible","ineligible"} or status.startswith("inconclusive") or status=="no_eligible_nontrivial_killable_mutants" or (status=="pending_population" and row["framework"] in finished_populations)
    unresolved=[r for r in progress if not resolved(r)]
    project=root.parents[3] if len(root.parents)>3 else root.parent
    asset_costs=[];asset_index=project/"agents/pets/pendulum/native_learning/training_index.json"
    asset_rows=read_json(asset_index).get("assets",{}) if asset_index.exists() else {}
    for tid in sorted(training_ids):
        a=asset_rows.get(tid)
        asset_costs.append({"asset_id":tid,"kind":"native_learning","metadata_available":a is not None,
            "status":a.get("status") if a else "missing_cost_export",
            "physical_training_reused_prefix":bool(a and a.get("prefix_reuse")),
            "observed_episode_segments_seconds":a.get("wall_seconds") if a else None,
            "timing_gap":a.get("timing_missing_tail") if a else None,
            "native_updates":a.get("total_updates") if a else None,"online_transitions":a.get("online_transition_count") if a else None,
            "cost_relation":"unique_asset_owner; native consumer resolution timers are inclusive references, do not add them again",
            "cost_reason":a.get("cost_reason") if a else "native_asset_metadata_not_available_in_this_export"})
    for fid in sorted(fit_ids):
        path=project/"artifacts/pets_pendulum/tester_fits"/fid/"manifest.json"
        a=read_json(path) if path.exists() else None
        asset_costs.append({"asset_id":fid,"kind":"tester_fit","metadata_available":a is not None,
            "inclusive_creation_seconds":a.get("new_fit_wall_seconds") if a else None,
            "cost_relation":"inclusive_asset_creation; may contain physical calibration executions already in scope table; never sum parent and children",
            "cost_reason":None if a else "shared_fit_manifest_missing"})
    _csv(asset_costs,output/f"unique_preparation_costs_{tag}.csv")
    all_frameworks_visible=set(r["framework"] for r in endpoints)==set(FRAMEWORKS)
    final_ready=bool(expected) and not unresolved and reps==list(range(1,11)) and all_frameworks_visible
    report_manifest={"analysis_id":digest([unit_refs,reps]),"created_at":now(),"source_root":str(root),
        "read_only_raw_evidence":True,"learning_launched":False,"repetitions":reps,"selected_tag":tag,
        "study_identity":{k:manifest.get(k) for k in ["study_id","source_id","scientific_config_id","subject_id"]} if manifest else None,
        "unit_refs":unit_refs,"duplicate_conflicts":0,"status_counts":dict(counts),"expected_units":len(expected),
        "inspected_units":len(unit_refs),"final_aggregation_ready":final_ready,"unresolved_units":unresolved,
        "all_eighteen_frameworks_have_committed_evidence":all_frameworks_visible,
        "native_verdicts_not_copied_into_independent_repetitions":True,
        "timing_gap_units":sum(bool(r["missing_timing_tail"]) for r in endpoints),"representative_trace_count":len(sample_evidence),
        "APFD_status":"undefined_unless_validated_ordered_test_fault_matrix_supplied",
        "architecture_task_confound":"This subject cannot establish a universal causal architecture ranking"}
    report_manifest["unique_training_asset_ids"]=sorted(training_ids);report_manifest["unique_fitted_asset_ids"]=sorted(fit_ids)
    atomic_json(output/f"analysis_manifest_{tag}.json",report_manifest)
    title=f"PETS–Pendulum review: {tag}"
    notices=["This review reads committed evidence only. It never launches training or modifies experiment state.",
        "One repetition is descriptive. Native populations/frontiers can remain pending even when a tester block has finished.",
        "The primary oracle is the complete 200-step return ≤ −300, including equality. Normal truncation and negative individual rewards are not faults.",
        "Primary-actor outcomes, sensor/action robustness, setup-controlled traces, native properties and population verdicts retain separate units.",
        "Unknown truth stays unknown. False-positive denominators are specific to the exact native claim and decision unit.",
        "Incomplete active time is an observed lower bound, never an imputed zero. Shared preparation, native learning and makespan are distinct costs.",
        "APFD/APFDc are undefined without a justified fault catalogue and an ordered detection matrix. Failing episodes are not independent faults.",
        "Threshold sensitivity uses the same eligible saved traces at −400, −350, −300 and −250; it does not retune a tester."]
    head="""<!doctype html><meta charset='utf-8'><style>body{font:15px/1.55 system-ui,sans-serif;max-width:1280px;margin:35px auto;padding:0 22px;color:#162338}h1,h2{color:#153c5b}table{border-collapse:collapse;font-size:12px;display:block;overflow:auto}th,td{border:1px solid #d9e1ea;padding:6px 9px;text-align:left}th{background:#edf3f7}img{max-width:100%}.notice{background:#f1f6fb;padding:18px;border-left:4px solid #6A3D9A}code{background:#edf1f5;padding:2px 4px}</style>"""
    body=f"<h1>{html.escape(title)}</h1><p>Generated {now()}. Inspected {len(unit_refs)} committed units; {len(unresolved)} selected planned units remain unresolved.</p>"
    body+="<div class='notice'><ul>"+"".join(f"<li>{html.escape(x)}</li>" for x in notices)+"</ul></div>"
    body+="<h2>Progress and methodological status</h2>"+pd.DataFrame(progress).to_html(index=False,escape=True)
    if not epframe.empty:
        cols=["framework","condition","tester_rep","training_block","status","charged_evaluation_executions","eligible_primary_executions","primary_FR","distinct_failing_inputs","TTF_event","TTF_charged_execution_index","physical_execution_seconds","missing_timing_tail"]
        body+="<h2>Recorded endpoints</h2>"+epframe[cols].to_html(index=False,escape=True,na_rep="undefined")
    body+="<h2>Claim-specific false-positive evidence</h2>"+pd.DataFrame(confusion).to_html(index=False,escape=True,na_rep="unknown")
    for fig in figures:body+=f"<h2>{html.escape(fig.stem.replace('_',' ').title())}</h2><img src='{fig.name}'>"
    body+="<h2>Statistics and practical limits</h2><p>Run-level bootstrap intervals are conditional on the fixed subject and shared assets. Independent run-label permutation tests use Holm correction within each condition/endpoint family. Equal repetition numbers do not establish pairing. A separate paired-block function requires an explicit verified matching manifest; population p-values are never averaged.</p>"
    body+="<p>The full trace archive remains in the experiment directory. The diagnostic ZIP includes the analysis identity manifest, complete native summaries, tables, figures and representative full traces with their source hashes.</p>"
    atomic_bytes(output/f"PETS_Pendulum_Review_{tag}.html",(head+body).encode())
    diagnostic=output/f"PETS_Pendulum_Diagnostics_{tag}.zip"
    with zipfile.ZipFile(diagnostic,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(output.iterdir()):
            if p.is_file() and p!=diagnostic and p.suffix!=".zip":z.write(p,p.name)
        for sample in sample_evidence:
            record=sample["record"];source=Path(sample["store_root"])/record["trace"]["path"]
            if hash_file(source)!=record["trace"]["sha256"]:raise EvidenceError("Representative trace corrupted")
            z.write(source,f"representative_traces/{sample['episode_id']}.npz")
            z.writestr(f"representative_traces/{sample['episode_id']}.json",json.dumps(plain(record),ensure_ascii=False,allow_nan=False))
    print(f"Read-only review saved: {output}\nDiagnostic ZIP: {diagnostic}\nFinal aggregation ready: {final_ready}",flush=True)
    return {"output_directory":str(output),"report":str(output/f"PETS_Pendulum_Review_{tag}.html"),
            "diagnostic_zip":str(diagnostic),"manifest":report_manifest,"endpoints":epframe}


def itertools_group(rows,key):
    groups=collections.defaultdict(list)
    for row in rows:groups[row[key]].append(row)
    return groups.items()
