"""Read-only analysis of committed CartPole revision evidence.

An analysis snapshot follows each captured HEAD, verifies hashes and never opens
a writer or learner.  Exports go only to the caller's designated output folder.
Native decisions and heterogeneous method-controlled executions are not pooled
into a common episode failure rate.  Missing timing/truth is never zero-filled.
"""
from __future__ import annotations

import base64
import collections
import copy
import csv
import gzip
import hashlib
import html
import io
import itertools
import json
import math
import time
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from .config import FRAMEWORKS
from .storage import CommitStore, ConflictError, AnalysisStateUnavailable
from .util import digest, plain, read_json, sha256, utcnow, write_json


FRAMEWORK_COLORS={
 "AdaStop":"#808000","F-Oracle":"#000080","CUSUM-RL":"#DDA0DD","DLBT":"#008000",
 "MDPMorph":"#B56576","QD-Testing":"#580F41","STARLA":"#069AF3","Indago":"#40E0D0",
 "AlphaTest":"#9A0EEA","NR-RL":"#9ACD32","SBF":"#FE420F","MDPFuzz":"#EE82EE",
 "pi-Fuzz":"#808080","GMBT":"#C79FEF","CureFuzz":"#E50000","RLMutation":"#15B01A",
 "FS":"#DAA520","μPRL":"#3357A6"}
ENVIRONMENT_COLOR="#009E73"
SEMANTIC_FAILURE_LABELS=("cart_left_boundary","cart_right_boundary","pole_fall_left","pole_fall_right",
                         "nonfinite_physical_state","invalid_action")
COMPLETE_STATUSES={"complete","completed","exhausted_native_pool","complete_native_grid","complete_native_population",
                   "complete_declared_search_budget","complete_declared_continuation_population","computed_episodic_adaptation"}
ANALYSIS_VERSION="cartpole_analysis_v1"


def _finite(value):
    try:return math.isfinite(float(value))
    except (ValueError,TypeError):return False


def bootstrap_mean(values,seed=20261112,resamples=2000):
    x=np.asarray(values,float)
    if not len(x):return {"mean":None,"ci_low":None,"ci_high":None,"n":0,"reason":"no_valid_runs"}
    if not np.isfinite(x).all():raise ValueError("Bootstrap observations must be finite actual run metrics")
    if len(x)==1:return {"mean":float(x[0]),"ci_low":None,"ci_high":None,"n":1,"reason":"one_run_descriptive_only"}
    rng=np.random.default_rng(seed)
    means=x[rng.integers(0,len(x),(resamples,len(x)))].mean(1)
    lo,hi=np.quantile(means,[.025,.975])
    return {"mean":float(x.mean()),"ci_low":float(lo),"ci_high":float(hi),"n":len(x),"reason":None}


def holm_adjust(pvalues):
    """Holm step-down over the complete prespecified finite comparison family."""
    p=np.asarray(pvalues,float)
    if p.ndim!=1 or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError("Holm input must be finite probabilities")
    order=np.argsort(p,kind="stable");adjusted=np.empty(len(p));last=0.
    for rank,i in enumerate(order):
        last=max(last,min(1.,float((len(p)-rank)*p[i])));adjusted[i]=last
    return adjusted.tolist()


def paired_exact_sign_flip(left,right):
    """Two-sided mean-difference sign flip; paired exchangeability is required."""
    a,b=np.asarray(left,float),np.asarray(right,float)
    if a.shape!=b.shape or a.ndim!=1 or not len(a) or not np.isfinite(a-b).all():
        raise ValueError("Paired sign flips need matched finite run observations")
    d=a-b
    if len(d)>20:raise ValueError("Exact enumeration bounded at 20 paired blocks; use a separately specified Monte Carlo test")
    observed=abs(float(d.mean()));extreme=0;total=2**len(d)
    for mask in range(total):
        signs=1-2*np.asarray([(mask>>i)&1 for i in range(len(d))])
        extreme+=abs(float((signs*d).mean()))>=observed-1e-12
    return {"p_value":extreme/total,"mean_difference":float(d.mean()),"n_pairs":len(d),
            "paired_superiority":float(np.mean(d>0)+.5*np.mean(d==0)),
            "assumption":"sign exchangeability/symmetry of paired run differences under the null"}


def cliffs_delta(left,right):
    a,b=np.asarray(left,float),np.asarray(right,float)
    if not len(a) or not len(b):return None
    return float(np.mean(a[:,None]>b[None,:])-np.mean(a[:,None]<b[None,:]))


def apfd_metrics(detection_matrix,fault_ids,test_ids,costs=None,validation=None):
    """Classical equal-fault APFD/APFDc for an independently validated matrix.

    Undetected faults leave the classical values undefined; coverage is reported
    explicitly rather than assigning an invented detection position or clipping.
    """
    result={"APFD":None,"APFDc":None,"reason":None,"detected_faults":0,
            "catalogue_faults":len(fault_ids),"ordered_tests":len(test_ids),"fault_coverage":None}
    required=("independent_fault_truth","ordered_tests_match","detections_are_fault_specific")
    if not validation or not all(validation.get(k) is True for k in required):
        result["reason"]="unvalidated_ordered_test_fault_matrix";return result
    if len(set(fault_ids))!=len(fault_ids) or len(set(test_ids))!=len(test_ids):
        raise ValueError("Test and fault identities must be unique in the declared matrix")
    matrix=np.asarray(detection_matrix)
    if matrix.shape!=(len(test_ids),len(fault_ids)) or matrix.dtype.kind!="b":
        raise ValueError("Detection matrix must be a boolean N-test by M-fault array")
    n,m=matrix.shape
    if n==0 or m==0:result["reason"]="empty_test_or_fault_catalogue";return result
    detected=matrix.any(0);result["detected_faults"]=int(detected.sum());result["fault_coverage"]=float(detected.mean())
    if not detected.all():result["reason"]="catalogue_contains_undetected_faults";return result
    first=matrix.argmax(0)+1
    result["APFD"]=float(1-first.sum()/(n*m)+1/(2*n))
    if costs is None:result["APFDc_reason"]="missing_actual_test_costs";return result
    t=np.asarray(costs,float)
    if t.shape!=(n,) or not np.isfinite(t).all() or np.any(t<0) or t.sum()<=0:
        raise ValueError("APFDc costs must be finite, nonnegative actual costs with a positive total")
    suffix=np.cumsum(t[::-1])[::-1]
    result["APFDc"]=float(np.mean((suffix[first-1]-.5*t[first-1])/t.sum()))
    result["APFDc_reason"]=None
    return result


def _configuration_id(row):
    # Exact float64 physical state is a configuration identity, not a root fault.
    if isinstance(row.get("input_id"),str) and row["input_id"]:
        return row["input_id"]
    state=row.get("initial_snapshot",{}).get("physical_state",row.get("request",{}).get("start"))
    req=row.get("request",{})
    return digest({"physical_start":state,"elapsed_steps":req.get("elapsed_steps",0),
                   "environment_parameters":req.get("env_parameters",{}),
                   "request_intervention":{k:v for k,v in req.items()
                       if k not in {"request_id","role","seed","pair_id","parent_index","source_request_id"}}})


def _valid_common(row):
    if not row.get("common_endpoint_eligible",False):return False,"method_specific_execution"
    if row.get("charged_physical_executions",1)!=1 or row.get("reused",False):
        return False,"cached_or_nonfresh_execution"
    if row.get("invalid_action") or row.get("process_error"):
        return False,"invalid_action_or_process_error"
    truth=row.get("independent_truth",{}).get("failure")
    if truth not in (True,False) or row.get("oracle_agrees_with_independent_truth") is not True:
        return False,"unknown_or_disagreeing_independent_truth"
    if not truth and not row.get("success",False):return False,"incomplete_survival_observation"
    return True,None


def _distance_groups(points,radius=.1,scale=(2.4,3.,12*math.pi/180,3.5)):
    """Order-independent connected components under a declared distance rule.

    This is a descriptive semantic grouping of final physical states, not
    inferred root causes or exact equivalence classes of agent faults.
    """
    if not points:return 0
    x=np.asarray(points,float)/np.asarray(scale,float)
    if x.ndim!=2 or x.shape[1]!=4 or not np.isfinite(x).all():return None
    n=len(x);parent=np.arange(n)
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return int(i)
    for i in range(n):
        near=np.flatnonzero(np.linalg.norm(x[i+1:]-x[i],axis=1)<=radius)+i+1
        for j in near:
            a,b=find(i),find(j)
            if a!=b:parent[b]=a
    return len({find(i) for i in range(n)})


def _flatten_cells(records):
    result=[]
    for r in records:
        rr={}
        for k,v in plain(r).items():
            rr[k]=json.dumps(v,sort_keys=True,ensure_ascii=False,allow_nan=False) if isinstance(v,(dict,list)) else v
        result.append(rr)
    return result


def _write_table(output,name,records,columns=()):
    frame=pd.DataFrame(_flatten_cells(records))
    if frame.empty and columns:frame=pd.DataFrame(columns=columns)
    frame.to_csv(output/name,index=False)
    return frame


def _job_fields(identity,job_id):
    return {"job_id":job_id,"framework":identity.get("framework","unknown"),
            "controller":identity.get("controller",identity.get("controller_id","unknown")),
            "condition":identity.get("condition","unknown"),"tester_rep":identity.get("tester_rep"),
            "subject_id":identity.get("subject_id"),"scientific_id":identity.get("scientific_id"),
            "comparison_group":identity.get("comparison_group"),
            "paired_block_id":identity.get("paired_block_id"),
            "pairing_verified":identity.get("pairing_verified",False),
            "independent_tester_trials":identity.get("independent_tester_trials",False)}


def _native_decisions(state):
    out=[]
    engine=state.get("engine",{}) if isinstance(state,dict) else {}
    for container in (state,engine,engine.get("state",{}) if isinstance(engine,dict) else {}):
        if not isinstance(container,dict):continue
        for k in ("native_decisions","native_results"):
            values=container.get(k,[])
            if isinstance(values,list):out.extend(v for v in values if isinstance(v,dict))
            elif isinstance(values,dict):out.append(values)
    # Some engines store native summaries only, e.g. sequential population tests.
    if not out and isinstance(state,dict) and isinstance(state.get("native_summary"),dict):
        out.append(state["native_summary"])
    unique={digest(v):v for v in out}
    return list(unique.values())


def _timing_rows(manifests,fields):
    rows=[];segments=[];seen=set();gap=False
    for manifest in manifests:
        timing=manifest.get("timings",{})
        if not timing:
            gap=True;continue
        entries=timing if isinstance(timing,list) else timing.get("segments",[timing])
        for t in entries:
            if not isinstance(t,dict):gap=True;continue
            sid=t.get("segment_id",f"commit_{manifest['sequence']}")
            if sid in seen:continue
            seen.add(sid)
            actual=next((t[k] for k in ("segment_wall_seconds","observed_active_seconds","wall_seconds","elapsed_seconds") if _finite(t.get(k))),None)
            complete=t.get("timing_complete",t.get("complete"))
            if actual is None:gap=True
            if complete is not True or t.get("missing_active_time",False):gap=True
            rows.append({**fields,"scope":"job_commit_segment","phase":t.get("phase","job_active_segment"),
                         "segment_id":sid,"seconds":actual,"timing_complete":complete,
                         "exclusive_parent":None,"raw_timing":t})
            if actual is not None:segments.append(float(actual))
    return rows,(sum(segments) if segments else None),gap


def _job_recovery_exports(directory,root,fields):
    """A valid restored HEAD cannot erase an audited unknown-time interval."""
    costs=[];notes=[];snapshots=[];gaps=0
    for path in sorted((directory/"recovery").glob("*.json")):
        try:
            receipt=read_json(path)
            snapshots.append({"path":str(path.relative_to(root)),"sha256":sha256(path),"kind":"job_recovery_receipt"})
            if not receipt.get("timing_gap",False):continue
            gaps+=1
            notes.append({**fields,"severity":"audited_recovery_timing_gap","integrity_status":"audited_recovery",
                "path":str(path.relative_to(root)),"reason":receipt.get("reason"),
                "recovered_sequence":receipt.get("recovered_sequence"),"unknown_lost_active_seconds":None,
                "error":"Recovery preserved valid committed evidence; lost active time is unknown, not zero"})
            costs.append({**fields,"scope":"job_recovery_unknown_time","phase":"interrupted_active_work",
                "recovery_receipt":str(path.relative_to(root)),"seconds":None,"timing_complete":False,
                "timing_gap":True,"unknown_lost_active_seconds":None,"exclusive_parent":"campaign_runtime_session",
                "repeated_work_boundary":receipt.get("repeated_work"),"observed_commit_segments_remain_lower_bounds":True})
        except (OSError,ValueError,KeyError,TypeError) as exc:
            gaps+=1
            notes.append({**fields,"severity":"unreadable_recovery_receipt","path":str(path),"error":str(exc)})
            costs.append({**fields,"scope":"job_recovery_unknown_time","phase":"unreadable_recovery_receipt",
                          "seconds":None,"timing_complete":False,"timing_gap":True})
    return costs,notes,snapshots,gaps


def _job_metrics(rows,identity,job_id,state,manifests,duplicate_count=0):
    fields=_job_fields(identity,job_id);common=[];unknown=[];physical=0;cost_valid=[];role_counts=collections.Counter()
    fail_states=[];fail_configs=set();native_fail_configs=set();all_configs=set();first_index=None;first_time=None;elapsed=0.;time_gap=False
    labels=collections.Counter();exposure=collections.Counter();cost_children=collections.defaultdict(list)
    for index,row in enumerate(rows,1):
        req=row.get("request",{});role_counts[req.get("role","unspecified")]+=1
        physical+=int(row.get("charged_physical_executions",1))
        cost=row.get("cost",{});wall=cost.get("execution_wall_seconds")
        if _finite(wall):cost_valid.append(float(wall));elapsed+=float(wall)
        else:time_gap=True
        for k in ("agent_inference_seconds","environment_seconds","setup_generation_seconds","other_execution_seconds"):
            if _finite(cost.get(k)):cost_children[k].append(float(cost[k]))
        if _finite(row.get("tester_generation_seconds")):elapsed+=float(row["tester_generation_seconds"])
        eligible,reason=_valid_common(row)
        domain=identity.get("native_unit")
        if identity.get("framework") in {"FS","MDPMorph"} or (domain and domain!="initial_state_policy_episode"):
            eligible,reason=False,"native_unit_not_common_reset_episode"
        config_id=_configuration_id(row);all_configs.add(config_id)
        # Native domains retain their observed exact failing inputs even when
        # their execution unit cannot enter a common reset-episode comparison.
        if (row.get("physical_failure") is True and row.get("charged_physical_executions",1)>0
                and not row.get("reused",False) and not row.get("process_error") and not row.get("invalid_action")
                and row.get("independent_truth",{}).get("failure") is True
                and row.get("oracle_agrees_with_independent_truth") is True):
            native_fail_configs.add(config_id)
        if eligible:
            common.append((physical,row));
            if row["independent_truth"]["failure"]:
                fail_configs.add(config_id)
                states=row.get("trace",{}).get("states",[])
                if states:fail_states.append(states[-1])
                if first_index is None:first_index=physical;first_time=None if time_gap else elapsed
        elif row.get("common_endpoint_eligible",False):unknown.append(reason)
        for label in set(row.get("failure_labels",[])):
            labels[(label,"common_valid" if eligible else "method_specific_or_unknown")]+=1
        activation=row.get("activation",{})
        for component,n in activation.get("component_calls",{}).items():
            if n:exposure[(component,"read_executions")]+=1
        for component,v in activation.get("internal_changes",{}).items():
            if v.get("changed"):exposure[(component,"changed_executions")]+=1
    valid=len(common);failed=sum(bool(r["independent_truth"]["failure"]) for _,r in common)
    native_failed=sum(r.get("physical_failure") is True and r.get("charged_physical_executions",1)>0 and not r.get("reused",False) for r in rows)
    engine=state.get("engine",{}) if isinstance(state,dict) else {}
    if isinstance(engine.get("state"),dict):engine=engine["state"]
    # A method's scientific summary is more specific than a scheduler's cap flag
    # (e.g. SBF can exhaust its budget without finding a required DFS reference).
    status=state.get("status",state.get("native_summary",{}).get("status",
              engine.get("status",manifests[-1].get("status","unknown") if manifests else "unstarted")))
    stopping=engine.get("stop_reason")
    if stopping and status=="ready":status=stopping
    observed_execution=sum(cost_valid) if cost_valid else None
    timing,cumulative,gap=_timing_rows(manifests,fields)
    execution_timing_complete=len(cost_valid)==len(rows) and bool(rows)
    metric={**fields,"status":status,"scientifically_complete":status in COMPLETE_STATUSES,
            "committed_physical_executions":physical,"committed_rows":len(rows),"duplicate_rows_removed":duplicate_count,
            "valid_common_episodes":valid,"common_physical_failures":failed,
            "task_failure_rate":failed/valid if valid else None,"task_failure_rate_reason":None if valid else "no_eligible_complete_independently_verified_common_episode",
            "native_physical_failure_executions":native_failed,"native_physical_failure_yield":native_failed/physical if physical else None,
            "exact_distinct_inputs":len(all_configs),"exact_distinct_failing_configurations":len(fail_configs),
            "native_exact_distinct_failing_configurations":len(native_fail_configs),
            "native_configuration_unit":identity.get("native_unit","recorded_native_execution_input"),
            "configuration_identity_rule":"recorded exact input_id; canonical unrounded physical state and full declared request intervention fallback",
            "semantic_final_state_groups":_distance_groups(fail_states),"semantic_distance_radius":.1,
            "semantic_distance_scale":[2.4,3.,12*math.pi/180,3.5],
            "grouping_claim":"connected components of final physical states; descriptive, not root faults",
            "unknown_or_incomplete_common_outcomes":len(unknown),"unknown_outcome_reasons":dict(collections.Counter(unknown)),
            "invalid_generation_attempts":engine.get("invalid_generated",engine.get("invalid_generation_attempts")),
            "duplicate_generation_attempts":engine.get("duplicate_generated"),
            "tests_to_first_verified_failure":first_index,"ttf_censored":first_index is None,
            "ttf_censor_at_physical_executions":physical if first_index is None else None,
            "ttf_marginal_execution_seconds_lower_bound":first_time,
            "ttf_censor_seconds_lower_bound":observed_execution if first_index is None else None,
            "ttf_total_seconds":None,"ttf_total_seconds_reason":"complete_preparation_generation_and_recovery_allocation_not_established",
            "observed_execution_seconds":observed_execution,"execution_timing_complete":execution_timing_complete,
            "observed_job_active_seconds_lower_bound":cumulative,"job_active_timing_complete":not gap and status in COMPLETE_STATUSES,
            "seconds_per_valid_common_episode":observed_execution/valid if valid and execution_timing_complete else None,
            "APFD":None,"APFDc":None,"apfd_reason":"no_independently_validated_ordered_test_fault_matrix",
            "roles":dict(role_counts),"paired_block_id":identity.get("paired_block_id"),
            "pairing_verified":identity.get("pairing_verified",False),
            "independent_tester_trials":identity.get("independent_tester_trials",False),
            "last_commit_sha256":manifests[-1].get("_manifest_hash") if manifests else None}
    # The actual 300 charged-execution prefix is a view of this configured run.
    prefix=[r for i,r in common if i<=300]
    metric.update(prefix300_reached=physical>=300,prefix300_valid_common_episodes=len(prefix) if physical>=300 else None,
                  prefix300_physical_failures=sum(r["independent_truth"]["failure"] for r in prefix) if physical>=300 else None,
                  prefix300_task_failure_rate=sum(r["independent_truth"]["failure"] for r in prefix)/len(prefix) if physical>=300 and prefix else None,
                  prefix300_interpretation="actual first 300 charged executions; not a separately configured short run")
    type_rows=[{**fields,"failure_type":label,"scope":scope,"count":n,
                "denominator":valid if scope=="common_valid" else len(rows)-valid,
                "multi_label":True,"label_is_primary_failure":label in SEMANTIC_FAILURE_LABELS} for (label,scope),n in sorted(labels.items())]
    exposure_rows=[{**fields,"component":component,"measure":measure,"executions":n,
                    "denominator":len(rows),"claim":"observed component exposure, not behavioural fault detection"} for (component,measure),n in sorted(exposure.items())]
    costs=[{**fields,"scope":"physical_execution","phase":"execution_wall_seconds","seconds":observed_execution,
            "timing_complete":execution_timing_complete,"exclusive_parent":"job_active_segment","n_observed":len(cost_valid),"n_expected":len(rows)}]
    costs.extend({**fields,"scope":"physical_execution_child","phase":k,"seconds":sum(v),
                  "timing_complete":len(v)==len(rows),"exclusive_parent":"execution_wall_seconds",
                  "n_observed":len(v),"n_expected":len(rows)} for k,v in cost_children.items())
    costs.extend(timing)
    return metric,type_rows,exposure_rows,costs


def aggregate_statistics(metrics,final=False,minimum_runs=10,expected_frameworks=None):
    """Run-level inference within declared compatible endpoint groups only."""
    output=[]
    valid=[m for m in metrics if m.get("task_failure_rate") is not None and m.get("comparison_group")
           and m.get("framework") not in {"FS","MDPMorph"} and m.get("scientifically_complete")]
    grouped=collections.defaultdict(list)
    for r in valid:
        grouped[(r["comparison_group"],r.get("controller"),r.get("condition"),r.get("subject_id"),r.get("scientific_id"))].append(r)
    from scipy.stats import kruskal,mannwhitneyu,friedmanchisquare
    for key,records in grouped.items():
        group,controller,condition,subject,scientific=key
        base={"comparison_group":group,"controller":controller,"condition":condition,"subject_id":subject,
              "scientific_id":scientific,"metric":"run_task_failure_rate","independent_unit":"tester_run"}
        by=collections.defaultdict(list)
        for r in records:by[r["framework"]].append(r)
        for name,rr in sorted(by.items()):
            values=[r["task_failure_rate"] for r in rr];ci=bootstrap_mean(values,int(digest([key,name])[:8],16))
            output.append({**base,"test":"run_mean_bootstrap","framework_a":name,**ci,
                           "interpretation":"conditional on declared fixed subject and shared assets; tester-run resampling",
                           "inference_status":"descriptive_first_or_partial_review" if not final else "eligible" if len(values)>=minimum_runs else "insufficient_expected_runs"})
        if not final:
            output.append({**base,"test":"omnibus","inference_status":"not_run_descriptive_review"});continue
        expected=set((expected_frameworks or {}).get(group,by.keys()))-{"FS","MDPMorph"}
        if expected-set(by):
            output.append({**base,"test":"omnibus","inference_status":"pending_all_comparable_frameworks",
                           "incomplete_frameworks":sorted(expected-set(by))});continue
        eligible={name:rr for name,rr in by.items() if len(rr)>=minimum_runs}
        if len(eligible)<2:
            output.append({**base,"test":"omnibus","inference_status":"pending_complete_run_counts","minimum_runs":minimum_runs});continue
        # Never select a top-five subset. Any missing framework is exposed.
        if set(eligible)!=set(by):
            output.append({**base,"test":"omnibus","inference_status":"pending_all_comparable_frameworks",
                           "incomplete_frameworks":sorted(set(by)-set(eligible))});continue
        names=sorted(eligible);allind=all(r.get("independent_tester_trials") is True for rr in eligible.values() for r in rr)
        paired=all(r.get("pairing_verified") is True and r.get("paired_block_id") for rr in eligible.values() for r in rr)
        blocks={name:{r["paired_block_id"]:r for r in rr} for name,rr in eligible.items()} if paired else {}
        if paired and any(len(blocks[n])!=len(eligible[n]) for n in names):
            output.append({**base,"test":"omnibus","inference_status":"duplicate_paired_block_identity"});continue
        paired=paired and all(set(blocks[n])==set(blocks[names[0]]) for n in names)
        pairs=[]
        if paired:
            order=sorted(blocks[names[0]]);arrays=[[blocks[n][b]["task_failure_rate"] for b in order] for n in names]
            if len(names)>=3:
                if np.all(np.asarray(arrays)==np.asarray(arrays)[0]):stat,p=0.,1.
                else:
                    test=friedmanchisquare(*arrays);stat,p=float(test.statistic),float(test.pvalue)
                output.append({**base,"test":"Friedman","statistic":stat,"p_value":p,"frameworks":names,
                               "matched_blocks":len(order),"inference_status":"computed",
                               "assumptions":"complete matched independent tester blocks; compatible outcomes"})
            for a,b in itertools.combinations(names,2):
                test=paired_exact_sign_flip([blocks[a][x]["task_failure_rate"] for x in order],
                                           [blocks[b][x]["task_failure_rate"] for x in order])
                pairs.append({**base,"test":"paired_exact_sign_flip","framework_a":a,"framework_b":b,**test,
                              "inference_status":"computed"})
        elif allind:
            arrays=[[r["task_failure_rate"] for r in eligible[n]] for n in names]
            if len(names)>=3:
                if len(set(itertools.chain.from_iterable(arrays)))==1:stat,p=0.,1.
                else:
                    test=kruskal(*arrays);stat,p=float(test.statistic),float(test.pvalue)
                output.append({**base,"test":"Kruskal-Wallis","statistic":stat,"p_value":p,"frameworks":names,
                               "inference_status":"computed","assumptions":"independent conditional tester trials; compares distributions; shapes matter for location interpretations"})
            for a,b in itertools.combinations(names,2):
                x=[r["task_failure_rate"] for r in eligible[a]];y=[r["task_failure_rate"] for r in eligible[b]]
                test=mannwhitneyu(x,y,alternative="two-sided",method="auto")
                pairs.append({**base,"test":"Mann-Whitney-U","framework_a":a,"framework_b":b,
                              "statistic":float(test.statistic),"p_value":float(test.pvalue),"cliffs_delta":cliffs_delta(x,y),
                              "n_a":len(x),"n_b":len(y),"mean_difference":float(np.mean(x)-np.mean(y)),
                              "inference_status":"computed","assumptions":"independent conditional tester trials; no training-population inference"})
        else:
            output.append({**base,"test":"omnibus","inference_status":"independent_or_matched_block_metadata_missing"})
        if pairs:
            corrected=holm_adjust([r["p_value"] for r in pairs])
            for r,p in zip(pairs,corrected):
                r.update(p_holm=p,reject_holm_005=p<=.05,multiplicity_family="all pairwise framework comparisons in this compatible group and metric",
                         family_size=len(pairs));output.append(r)
    return output


def _validation_exports(root,representatives,limit):
    records=[];errors=[];snapshots=[];costs=[];execution_ids={}
    validation=root/"validation"
    if not validation.exists():return records,errors,snapshots,costs
    for identity_path in sorted(validation.glob("*/*/identity.json")):
        directory=identity_path.parent;identity=read_json(identity_path)
        try:
            store=CommitStore(directory,identity,readonly=True)
            if not store.head:continue
            snapshots.append({"path":str(directory.relative_to(root)),"HEAD":{k:v for k,v in store.head.items() if k!="manifest"}})
            for pair in store.rows():
                clean,faulty=pair.get("clean",{}),pair.get("faulty",{})
                row={"validation_pair_id":pair.get("validation_pair_id"),"controller":identity.get("controller",directory.parent.name),
                     "fault":identity.get("fault",identity.get("condition",directory.name)),
                     "clean_episode_id":clean.get("episode_id"),"faulty_episode_id":faulty.get("episode_id"),
                     "activation_status":pair.get("activation_status","unresolved"),
                     "induced_failure":pair.get("induced_failure"),"inherited_failure":pair.get("inherited_failure"),
                     "same_initial_state":pair.get("same_initial_state"),"action_changed":pair.get("action_changed"),
                     "initial_policy_changed":pair.get("initial_policy_changed"),"root_search_changed":pair.get("root_search_changed"),
                     "internal_changed":pair.get("internal_changed"),
                     "clean_physical_failure":clean.get("physical_failure"),"faulty_physical_failure":faulty.get("physical_failure"),
                     "mbrl_specific":pair.get("mbrl_specific"),"fault_instance_id":pair.get("fault_instance_id"),
                     "truth_unit":"matched component/planner intervention","is_framework_detection":False}
                records.append(row)
                for arm,evidence in (("clean",clean),("faulty",faulty)):
                    eid=evidence.get("episode_id")
                    if not eid:continue
                    fingerprint=digest(evidence)
                    if eid in execution_ids:
                        if execution_ids[eid]!=fingerprint:
                            errors.append({"path":str(directory),"severity":"conflicting_validation_execution_identity",
                                           "episode_id":eid,"error":"Shared control identity has different physical evidence/cost payloads"})
                        continue
                    execution_ids[eid]=fingerprint;cost=evidence.get("cost",{});value=cost.get("execution_wall_seconds")
                    costs.append({"scope":"unique_independent_validation_execution","episode_id":eid,"phase":"matched_fault_validation",
                                  "controller":row["controller"],"fault":row["fault"],"arm":arm,
                                  "seconds":value if _finite(value) else None,"physical_executions":1,
                                  "timing_complete":_finite(value),"exclusive_parent":"campaign_runtime_session",
                                  "count_once_across_shared_control_pairs":True})
                if len(representatives)<limit:representatives.append({"kind":"validation_pair","source":str(directory.relative_to(root)),"evidence":pair})
        except (ConflictError,OSError,ValueError,KeyError) as exc:
            errors.append({"path":str(directory),"error":str(exc),"severity":"integrity_failure"})
    return records,errors,snapshots,costs


_CONFIRMATION_REQUEST_METADATA={"request_id","role","dataset_split_id","parent_index","source_request_id"}


def _confirmation_request(request):
    return {k:v for k,v in request.items() if k not in _CONFIRMATION_REQUEST_METADATA}


class _CounterfactualAssets:
    """One receipt read and one evidence verification per unique clean control.

    Cost-only receipts do not cause full trace loads. Referenced confirmations
    are verified once and retain a compact truth/identity summary. Only bounded
    representative pairs reload a full trace for the diagnostic export.
    """
    def __init__(self,root):
        self.root=root;self.assets={};self.verified={};self.costs=[];self.snapshots=[];self.errors=[]
        for path in sorted((root/"assets/counterfactual_controls").glob("*.json")):
            try:
                meta=read_json(path);aid=meta.get("artifact_id")
                if aid!=path.stem or digest(meta.get("identity"))!=aid:
                    raise ConflictError("Counterfactual manifest filename, artifact identity and digest disagree")
                if aid in self.assets:raise ConflictError("Duplicate counterfactual artifact identity")
                self.assets[aid]=meta
                self.snapshots.append({"path":str(path.relative_to(root)),"sha256":sha256(path),
                                       "asset_id":aid,"evidence_sha256":meta.get("sha256")})
                value=meta.get("cost",{}).get("execution_wall_seconds")
                self.costs.append({"scope":"unique_generated_failure_confirmation","asset_id":aid,
                    "phase":"independent_clean_counterfactual","seconds":value if _finite(value) else None,
                    "physical_executions":meta.get("physical_executions"),"timing_complete":_finite(value),
                    "exclusive_parent":"producer_job_active_segment","producer_job_id":meta.get("producer_job_id"),
                    "producer_framework":meta.get("producer_framework"),"count_once_across_consumers":True,
                    "physical_execution_cost":True,"cost_allocation":"unique produced control; no per-consumer duplication"})
            except (ConflictError,OSError,ValueError,KeyError,TypeError) as exc:
                self.errors.append({"path":str(path.relative_to(root)),"severity":"counterfactual_asset_integrity_failure","error":str(exc)})

    def _trace(self,aid):
        meta=self.assets[aid];path=self.root/"assets/counterfactual_controls"/(aid+".json.gz")
        payload=path.read_bytes()
        if len(payload)!=meta.get("bytes") or hashlib.sha256(payload).hexdigest()!=meta.get("sha256"):
            raise ConflictError("Counterfactual evidence byte count or SHA256 mismatch: "+aid)
        return json.loads(gzip.decompress(payload))

    def check(self,confirmation,row):
        aid=confirmation.get("clean_artifact_id")
        if not isinstance(aid,str) or aid not in self.assets:
            raise ConflictError("Missing independently saved clean counterfactual manifest")
        for key,suffix in (("manifest_path",".json"),("evidence_path",".json.gz")):
            expected="assets/counterfactual_controls/"+aid+suffix
            if confirmation.get(key)!=expected:
                raise ConflictError("Counterfactual pointer does not match its immutable artifact identity")
        meta=self.assets[aid]
        expected={"subject_id":row.get("subject_id"),"controller_id":row.get("controller_id"),
                  "clean_request":_confirmation_request(row.get("request",{})),
                  "oracle":row.get("oracle_id"),"source_code_id":row.get("source_code_id")}
        if meta.get("identity")!=expected:
            raise ConflictError("Counterfactual identity does not match the generated case and controller")
        if aid not in self.verified:
            try:
                clean=self._trace(aid)
                identity=meta["identity"]
                if (clean.get("condition")!="clean" or clean.get("subject_id")!=identity["subject_id"]
                        or clean.get("controller_id")!=identity["controller_id"]
                        or clean.get("oracle_id")!=identity["oracle"]
                        or _confirmation_request(clean.get("request",{}))!=identity["clean_request"]):
                    raise ConflictError("Saved clean execution does not match its counterfactual identity")
                self.verified[aid]={k:clean.get(k) for k in ("episode_id","initial_snapshot","physical_failure","success",
                    "independent_truth","oracle_agrees_with_independent_truth","invalid_action","process_error")}
                self.verified[aid]["actions_digest"]=digest(clean.get("trace",{}).get("actions",[]))
                self.snapshots.append({"path":"assets/counterfactual_controls/"+aid+".json.gz",
                    "sha256":meta["sha256"],"bytes":meta["bytes"],"asset_id":aid,"verified_clean_evidence":True})
            except (ConflictError,OSError,ValueError,KeyError,TypeError,EOFError) as exc:
                self.verified[aid]={"error":str(exc)}
        clean=self.verified[aid]
        if "error" in clean:raise ConflictError(clean["error"])
        if (confirmation.get("clean_episode_id")!=clean.get("episode_id")
                or confirmation.get("matched_initial_state") is not True
                or clean.get("initial_snapshot")!=row.get("initial_snapshot")):
            raise ConflictError("Counterfactual execution or initial-state match is unverified")
        return clean

    def representative(self,confirmation,row,fields,source_head):
        aid=confirmation["clean_artifact_id"]
        return {"kind":"generated_failure_confirmation_pair",**fields,"source_HEAD":source_head,
                "confirmation":confirmation,"clean_artifact_manifest":self.assets[aid],
                "faulty":row,"clean":self._trace(aid)}


def _fault_discovery(rows,identity,job_id,metric,assets,representatives,source_head,representative_limit=3):
    """Catalogue discovery requires matched independent, non-inherited truth."""
    fields=_job_fields(identity,job_id);counts=collections.Counter();reasons=collections.Counter()
    observed=set();discovered=set();controls=set();fault_types=set();specific=set()
    active_condition=identity.get("condition") not in {None,"clean","sham"}
    for row in rows:
        if not active_condition:continue
        fid=row.get("fault_instance_id")
        if fid:observed.add(fid)
        if (row.get("physical_failure") is not True or row.get("reused",False)
                or row.get("charged_physical_executions",1)<=0):continue
        counts["fault_condition_failure_executions"]+=1
        c=row.get("counterfactual_confirmation",{});status="unresolved"
        if c.get("fault_type"):fault_types.add(c["fault_type"])
        if isinstance(c.get("mbrl_specific"),bool):specific.add(c["mbrl_specific"])
        if not c:
            reasons["missing_independent_confirmation"]+=1
        else:
            try:
                clean=assets.check(c,row);controls.add(c["clean_artifact_id"])
                agrees=(row.get("oracle_agrees_with_independent_truth") is True
                    and row.get("independent_truth",{}).get("failure") is True
                    and clean.get("oracle_agrees_with_independent_truth") is True
                    and not row.get("invalid_action") and not row.get("process_error")
                    and not clean.get("invalid_action") and not clean.get("process_error"))
                matched=(fid is not None and c.get("fault_instance_id")==fid
                    and c.get("validation_excluded_from_search_feedback") is True)
                changed=any(v.get("changed") for v in row.get("activation",{}).get("internal_changes",{}).values())
                if (agrees and matched and c.get("status")=="verified_induced_failure"
                        and c.get("induced_failure") is True and c.get("independent_truth") is True
                        and c.get("internal_changed") is True and changed and clean.get("success") is True
                        and clean.get("physical_failure") is False and clean.get("independent_truth",{}).get("failure") is False):
                    status="verified_induced_failure";discovered.add(fid)
                elif (agrees and matched and c.get("status")=="inherited_failure" and c.get("inherited_failure") is True
                        and clean.get("physical_failure") is True and clean.get("independent_truth",{}).get("failure") is True):
                    status="inherited_failure"
                else:reasons["matched_evidence_does_not_establish_declared_induced_or_inherited_failure"]+=1
                # One representative per verified interpretation reserves room
                # for contrasting inherited and induced outcomes across jobs.
                if status not in representatives and len(representatives)<min(3,representative_limit):
                    representatives[status]=assets.representative(c,row,fields,source_head)
            except (ConflictError,OSError,ValueError,KeyError,TypeError,EOFError) as exc:
                reasons["counterfactual_evidence_integrity_or_matching_failure"]+=1
                assets.errors.append({**fields,"episode_id":row.get("episode_id"),
                    "severity":"counterfactual_confirmation_integrity_failure","error":str(exc)})
        counts[status]+=1
    return {**fields,"run_status":metric["status"],"scientifically_complete":metric["scientifically_complete"],
            "discovery_unit":"distinct seeded component/planner fault identity with matched induced physical failure",
            "scope":"committed generated cases; conditional on this subject, controller and injected fault catalogue",
            "fault_type":next(iter(fault_types)) if len(fault_types)==1 else sorted(fault_types),
            "mbrl_specific":next(iter(specific)) if len(specific)==1 else None,
            "observed_seeded_fault_ids":sorted(observed),"distinct_seeded_fault_ids_observed":len(observed),
            "discovered_seeded_fault_ids":sorted(discovered),"distinct_seeded_faults_discovered":len(discovered),
            "fault_condition_failure_executions":counts["fault_condition_failure_executions"],
            "verified_induced_failure_confirmations":counts["verified_induced_failure"],
            "inherited_failure_confirmations":counts["inherited_failure"],
            "unresolved_failure_confirmations":counts["unresolved"],"unresolved_reasons":dict(reasons),
            "unique_clean_confirmation_controls":len(controls),"catalogue_applicable":active_condition,
            "failing_episodes_are_root_faults":False,"shared_confirmation_costs_allocated_per_consumer":False}


def _shared_cost_exports(root):
    """Read each shared asset once; never expand its cost by consumer framework."""
    costs=[];snapshots=[];errors=[]
    native_root=root/"assets/native"
    training_segments=sorted(native_root.glob("training/*/cost_segments/*.json"))
    training_with_segments={p.parent.parent.name for p in training_segments}
    for path in sorted((native_root/"training").glob("*/completed.json")) if (native_root/"training").exists() else []:
        data=read_json(path);training_id=data.get("training_id",path.parent.name)
        snapshots.append({"path":str(path.relative_to(root)),"sha256":sha256(path),"training_id":training_id})
        inherited=bool(data.get("prefix_reuse",{}).get("exact_prefix")) if data.get("prefix_reuse") else False
        for phase,value in data.get("exclusive_cost",{}).items():
            costs.append({"scope":"native_training_lineage" if inherited else
                          "native_training_cumulative_reconciliation" if training_id in training_with_segments else "unique_native_training",
                          "training_id":training_id,"phase":phase,"seconds":value if _finite(value) else None,
                          "exclusive_parent":"native_training_asset","timing_complete":None,
                          "timing_reason":"observed saved learner costs; interrupted uncommitted work may be missing",
                          "count_once_across_consumers":True,"inherited_prefix_cost":inherited,
                          "physical_execution_cost":not inherited and training_id not in training_with_segments,
                          "aggregate_not_additive":training_id in training_with_segments,
                          "origin":data.get("origin"),"exposure_window":data.get("exposure_window")})
        if inherited and training_id not in training_with_segments:
            for phase,value in data.get("physical_training_cost_this_invocation",{}).items():
                costs.append({"scope":"unique_native_training_after_exact_prefix_reuse","training_id":training_id,
                              "phase":phase,"seconds":value if _finite(value) else None,
                              "exclusive_parent":"native_training_asset","timing_complete":None,
                              "count_once_across_consumers":True,"physical_execution_cost":True,
                              "reuse_evidence":data["prefix_reuse"]})
    seen_segments=set()
    for path in training_segments:
        data=read_json(path);sid=data.get("cost_segment_id",path.stem)
        if sid in seen_segments:
            errors.append({"path":str(path),"severity":"duplicate_native_training_cost_segment","segment_id":sid});continue
        seen_segments.add(sid);training_id=data.get("training_id",path.parent.parent.name)
        value=data.get("observed_wall_seconds_lower_bound")
        complete=data.get("complete") is True and not data.get("missing_active_time_possible",False)
        base={"training_id":training_id,"segment_id":sid,"count_once_across_consumers":True,
              "reused_inference_asset":data.get("reused",False),"wall_is_lower_bound":not complete,
              "timing_gap":not complete,"timing_complete":complete and _finite(value),"physical_execution_cost":True}
        costs.append({**base,"scope":"unique_native_training_invocation","phase":"invocation_wall_seconds",
                      "seconds":value if _finite(value) else None,"exclusive_parent":"native_pipeline_session"})
        children={"persistence":data.get("persistence_seconds_observed"),"load_prepare":data.get("load_prepare_seconds_observed"),
                  **data.get("learning_seconds_observed",{})}
        for phase,seconds in children.items():
            costs.append({**base,"scope":"native_training_invocation_child","phase":phase,
                          "seconds":seconds if _finite(seconds) else None,"timing_complete":complete and _finite(seconds),
                          "exclusive_parent":"invocation_wall_seconds","parent_segment_id":sid})
        snapshots.append({"path":str(path.relative_to(root)),"sha256":sha256(path),"segment_id":sid,"training_id":training_id})
    for path in sorted(native_root.glob("training/*/recovery/*.json")):
        data=read_json(path)
        if not data.get("timing_gap",False):continue
        training_id=data.get("training_id",path.parent.parent.name)
        costs.append({"scope":"native_training_recovery_unknown_time","training_id":training_id,
                      "phase":"interrupted_native_learning","seconds":None,"timing_complete":False,"timing_gap":True,
                      "exclusive_parent":"native_pipeline_session","recovery_receipt":str(path.relative_to(root))})
        snapshots.append({"path":str(path.relative_to(root)),"sha256":sha256(path),"training_id":training_id})
        errors.append({"severity":"audited_native_recovery_timing_gap","path":str(path.relative_to(root)),
                       "training_id":training_id,"reason":data.get("reason"),"missing_active_seconds":None})
    evaluation_paths=set((native_root/"evaluations").glob("*.json")) if (native_root/"evaluations").exists() else set()
    evaluation_paths.update(native_root.glob("assays/*/evaluations/*.json"))
    # New native exports contain compact receipts. Avoid reloading bulky arrays
    # solely to recover already recorded top-level cost metadata.
    receipt_paths={p.with_name(p.name.replace(".cost.json",".json")):p for p in evaluation_paths if p.name.endswith(".cost.json")}
    evaluation_paths={receipt_paths.get(p,p) for p in evaluation_paths if not p.name.endswith(".cost.json")} | set(receipt_paths.values())
    seen=set();completed_evaluations=set()
    for path in sorted(evaluation_paths):
        if not path.name.endswith(".cost.json") and (native_root/"evaluations/in_progress"/path.stem/"progress.json").exists():
            # A raw-file write without its final commit receipt is not a second
            # completed suite. Its durable individual cases remain the source.
            continue
        data=read_json(path);identity=digest(data.get("identity",{}))
        if identity in seen:
            errors.append({"path":str(path),"severity":"duplicate_shared_evaluation_asset","identity":identity});continue
        seen.add(identity);aid=data.get("artifact_id",identity)
        completed_evaluations.add(aid)
        snapshots.append({"path":str(path.relative_to(root)),"sha256":sha256(path),"asset_id":aid})
        gap=bool(data.get("cost",{}).get("timing_gap",False) or data.get("cost",{}).get("wall_is_lower_bound",False))
        costs.append({"scope":"unique_native_evaluation","asset_id":aid,"phase":data.get("native_cost_role","native_evaluation"),
                      "seconds":data.get("exclusive_wall_seconds"),"physical_executions":data.get("physical_executions"),
                      "exclusive_parent":"native_pipeline_session","timing_complete":_finite(data.get("exclusive_wall_seconds")) and not gap,
                      "timing_gap":gap,"wall_is_lower_bound":gap,"row_cost_missing":data.get("cost",{}).get("row_cost_missing"),
                      "count_once_across_consumers":True,"physical_execution_cost":True})
    for path in sorted(native_root.glob("evaluations/in_progress/*/progress.json")):
        progress=read_json(path);aid=progress.get("artifact_id",path.parent.name)
        # The final receipt supersedes both the cumulative progress timer and
        # its per-case costs, even during the small publication window before
        # progress is marked superseded and individual case files are removed.
        if aid in completed_evaluations:continue
        snapshots.append({"path":str(path.relative_to(root)),"sha256":sha256(path),"asset_id":aid,"pending_native_evaluation":True})
        valid_cases=0;case_ids=set()
        for entry in progress.get("cases",[]):
            try:
                index=int(entry["index"])
                if index<0 or index in case_ids:raise ConflictError("Invalid or duplicate native score-case index")
                case_ids.add(index);evidence=path.parent/f"case_{index:05d}.json";raw=evidence.read_bytes()
                if hashlib.sha256(raw).hexdigest()!=entry.get("sha256"):raise ConflictError("Native partial score case SHA256 mismatch")
                row=json.loads(raw);value=row.get("cost",{}).get("execution_wall_seconds");valid_cases+=1
                costs.append({"scope":"native_evaluation_case_child","asset_id":aid,"case_index":index,
                    "episode_id":row.get("episode_id"),"phase":"committed_native_score_episode",
                    "seconds":value if _finite(value) else None,"timing_complete":_finite(value),"case_executions":1,
                    "exclusive_parent":"unique_native_evaluation_in_progress","count_once_across_consumers":True,
                    "physical_execution_cost":True,"evidence_sha256":entry["sha256"]})
            except (ConflictError,OSError,ValueError,KeyError,TypeError) as exc:
                errors.append({"path":str(path.relative_to(root)),"asset_id":aid,"severity":"native_partial_evaluation_integrity_failure","error":str(exc)})
        wall=progress.get("observed_wall_seconds_lower_bound")
        gap=bool(progress.get("timing_gap",False) or progress.get("status") in {"running","new"})
        costs.append({"scope":"unique_native_evaluation_in_progress","asset_id":aid,"phase":"native_score_suite_observed_wall",
            "seconds":wall if _finite(wall) else None,"physical_executions":valid_cases if valid_cases==len(progress.get("cases",[])) else None,
            "verified_committed_case_executions":valid_cases,
            "reported_completed_cases":progress.get("completed_cases"),"planned_cases":progress.get("planned_cases"),
            "native_status":progress.get("status"),"timing_complete":False,"timing_gap":gap,"wall_is_lower_bound":True,
            "exclusive_parent":"native_pipeline_session","count_once_across_consumers":True,"physical_execution_cost":True,
            "pending_native_evaluation":True,"observed_interval_complete":not gap and _finite(wall)})
    cusum_paths=set(native_root.glob("assays/*/cusum/episode_*.json"))
    cusum_receipts={p.with_name(p.name.replace(".cost.json",".json")):p for p in cusum_paths if p.name.endswith(".cost.json")}
    cusum_paths={cusum_receipts.get(p,p) for p in cusum_paths if not p.name.endswith(".cost.json")} | set(cusum_receipts.values())
    for path in sorted(cusum_paths):
        data=read_json(path);c=data.get("cost",{});value=data.get("exclusive_wall_seconds",c.get("execution_wall_seconds"))
        costs.append({"scope":"unique_native_dataset_collection","asset_id":data.get("artifact_id",data.get("episode_id",str(path.relative_to(root)))),
                      "phase":"CUSUM-RL_auxiliary_episode","seconds":value if _finite(value) else None,
                      "physical_executions":1,"exclusive_parent":"native_pipeline_session","timing_complete":_finite(value),
                      "count_once_across_consumers":True,"physical_execution_cost":True})
    for path in sorted((root/"assets/indago").glob("*.json")) if (root/"assets/indago").exists() else []:
        data=read_json(path);value=data.get("fit_wall_seconds")
        costs.append({"scope":"unique_tester_fitting","asset_id":data.get("asset_id",path.stem),"phase":"Indago_predictor_fit",
                      "seconds":value if _finite(value) else None,"exclusive_parent":"campaign_runtime_session",
                      "timing_complete":_finite(value),"count_once_across_consumers":True,"physical_execution_cost":True})
        snapshots.append({"path":str(path.relative_to(root)),"sha256":sha256(path),"asset_id":data.get("asset_id")})
    for path in sorted((root/"jobs").glob("*/cost_receipts/*.json")) if (root/"jobs").exists() else []:
        data=read_json(path)
        costs.append({"scope":"commit_persistence","job_id":path.parent.parent.name,"phase":"commit_persistence",
                      "commit_sha256":data.get("commit_sha256"),"session_id":data.get("session_id"),
                      "seconds":data.get("exclusive_seconds"),"timing_complete":_finite(data.get("exclusive_seconds")),
                      "exclusive_parent":"job_active_segment","physical_execution_cost":True,
                      "measurement":data.get("measurement")})
    for path in sorted((root/"status/sessions").glob("*.json")) if (root/"status/sessions").exists() else []:
        data=read_json(path);value=data.get("invocation_elapsed_lower_bound_seconds")
        costs.append({"scope":"campaign_runtime_session","session_id":data.get("session_id",path.stem),
                      "phase":"session_elapsed","seconds":value if _finite(value) else None,
                      "timing_complete":data.get("timing_complete",False),"exclusive_parent":None,
                      "physical_execution_cost":True,"not_isolated_framework_efficiency":True,
                      "concurrent_sessions_must_not_be_summed_as_makespan":True})
    return costs,snapshots,errors


def native_truth_summary(decisions):
    """Count false alarms only when alarm and independent truth name one claim/unit."""
    grouped=collections.defaultdict(lambda:collections.Counter())
    for d in decisions:
        claim=d.get("claim",d.get("native_claim","unspecified"));unit=d.get("unit",d.get("native_unit","unspecified"))
        key=(d.get("framework","unknown"),claim,unit);counts=grouped[key];counts["decisions"]+=1
        alarm=d.get("native_alarm");truth=d.get("independent_truth")
        comparable=d.get("truth_claim")==claim and d.get("truth_unit")==unit and truth in (True,False)
        if alarm not in (True,False) or not comparable:
            counts["unknown_or_noncomparable_truth"]+=1;continue
        counts["tp" if alarm and truth else "fp" if alarm and not truth else "fn" if truth else "tn"]+=1
    rows=[]
    for (framework,claim,unit),counts in grouped.items():
        negatives=counts["fp"]+counts["tn"]
        rows.append({"framework":framework,"claim":claim,"unit":unit,**dict(counts),
                     "false_positive_numerator":counts["fp"],"false_positive_denominator":negatives,
                     "false_positive_rate":counts["fp"]/negatives if negatives else None,
                     "reason":None if negatives else "no_independent_comparable_negative_truth_units"})
    return rows


def _summary(metrics,completeness,native):
    rows=[]
    for framework in FRAMEWORKS:
        mm=[r for r in metrics if r["framework"]==framework]
        cc=[r for r in completeness if r.get("framework")==framework]
        nn=[r for r in native if r.get("framework")==framework]
        rows.append({"framework":framework,"code_entry_available":True,"planned_jobs":len(cc),
                     "committed_jobs":len(mm),"scientifically_complete_jobs":sum(r["scientifically_complete"] for r in mm),
                     "physical_executions":sum(r["committed_physical_executions"] for r in mm),
                     "valid_common_episodes":sum(r["valid_common_episodes"] for r in mm),
                     "native_decisions":len(nn),"statuses":dict(collections.Counter(r.get("status","unknown") for r in cc)),
                     "run_completion_is_code_completion":False,
                     "mean_failure_rate":None,"mean_failure_rate_reason":"conditions/controllers/native units are not pooled"})
    return rows


def efficiency_summary(metrics,expected_repetitions=10):
    """Descriptive all-run cost aggregation, with missing timing counts exposed."""
    grouped=collections.defaultdict(list);out=[]
    for r in metrics:grouped[(r["framework"],r["controller"],r["condition"],r.get("subject_id"),r.get("scientific_id"))].append(r)
    for key,rr in sorted(grouped.items(),key=lambda x:str(x[0])):
        framework,controller,condition,subject,scientific=key
        complete=[r for r in rr if r["scientifically_complete"]]
        for metric,complete_field in (("observed_execution_seconds","execution_timing_complete"),
                                       ("seconds_per_valid_common_episode","execution_timing_complete"),
                                       ("observed_job_active_seconds_lower_bound","job_active_timing_complete")):
            values=[r[metric] for r in complete if r.get(complete_field) is True and _finite(r.get(metric))]
            ci=bootstrap_mean(values,int(digest([key,metric])[:8],16))
            out.append({"framework":framework,"controller":controller,"condition":condition,"subject_id":subject,
                        "scientific_id":scientific,"metric":metric,**ci,"sd":float(np.std(values,ddof=1)) if len(values)>1 else None,
                        "expected_repetitions":expected_repetitions,"committed_run_count":len(rr),
                        "complete_scientific_run_count":len(complete),"missing_or_incomplete_timing_count":len(complete)-len(values),
                        "all_ten_valid_observations":len(values)==expected_repetitions,
                        "population":"conditional tester runs on the recorded hardware; shared setup/native costs are separate",
                        "no_missing_time_imputed":True})
    return out


def _figures(output,metrics,types,exposure):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files=[];grouped=collections.defaultdict(list)
    for r in metrics:
        if r.get("task_failure_rate") is not None and r.get("comparison_group") and r["framework"] not in {"FS","MDPMorph"}:
            grouped[(str(r["comparison_group"]),r["controller"],r["condition"])].append(r)
    for number,(group,rows) in enumerate(sorted(grouped.items())):
        by=collections.defaultdict(list)
        for r in rows:by[r["framework"]].append(r["task_failure_rate"])
        names=[n for n in FRAMEWORKS if n in by]
        fig,ax=plt.subplots(figsize=(max(7,len(names)*.55),4.5),layout="constrained")
        means=[np.mean(by[n]) for n in names]
        ax.bar(np.arange(len(names)),means,color=[FRAMEWORK_COLORS[n] for n in names],edgecolor="#333",linewidth=.5)
        ax.set_xticks(np.arange(len(names)),[f"{n}\n(n={len(by[n])})" for n in names],rotation=45,ha="right")
        ax.set_ylim(0,1);ax.set_ylabel("Physical task failure rate per valid complete episode")
        ax.set_title(f"CartPole | {group[1]} | {group[2]}\n{group[0]}",fontsize=10)
        path=output/f"failure_rates_{number:02d}.png";fig.savefig(path,dpi=160);plt.close(fig);files.append(path)
    # Component validation is separate from framework detection rates.
    validation=[r for r in exposure if r.get("validation_pair_id")]
    if validation:
        counts=collections.Counter(r["activation_status"] for r in validation)
        fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
        ax.bar(list(counts),list(counts.values()),color=ENVIRONMENT_COLOR)
        ax.set_ylabel("Matched validation pairs");ax.set_title("Component/planner exposure status (not framework detections)")
        ax.tick_params(axis="x",rotation=30);path=output/"fault_validation_status.png";fig.savefig(path,dpi=160);plt.close(fig);files.append(path)
    return files


def _report(output,summary,metrics,completeness,statistics,errors,figures,manifest,final,native=None,efficiency=None,truth=None,discovery=None):
    def table(rows,maxrows=60):
        if not rows:return "<p>No committed observations for this table.</p>"
        return pd.DataFrame(_flatten_cells(rows[:maxrows])).to_html(index=False,escape=True,border=0)+(
            f"<p>{len(rows)-maxrows} further rows are in the CSV export.</p>" if len(rows)>maxrows else "")
    title="MuZero CartPole: final evidence review" if final else "MuZero CartPole: partial / first-repetition review"
    selected=[{k:r.get(k) for k in ("framework","controller","condition","tester_rep","status","committed_physical_executions",
                                   "valid_common_episodes","task_failure_rate","exact_distinct_failing_configurations",
                                   "native_exact_distinct_failing_configurations",
                                   "tests_to_first_verified_failure","ttf_censored","execution_timing_complete","prefix300_reached")} for r in metrics]
    pending=[r for r in completeness if r.get("status") not in COMPLETE_STATUSES]
    native_overview=[{k:r.get(k) for k in ("framework","native_unit","unit","status","native_alarm","native_killed","verdict",
                                         "training_blocks","required_pairs","reason","scope")} for r in (native or [])]
    images="".join(f'<figure><img src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}" alt="{html.escape(p.stem)}"></figure>' for p in figures)
    body=f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title><style>
body{{font:15px/1.55 system-ui,sans-serif;color:#172e34;background:#f4f7f8;max-width:1500px;margin:auto;padding:28px}}
h1,h2{{color:#135949}}.card{{background:white;padding:22px;margin:18px 0;border-radius:10px;border:1px solid #d9e4e7;overflow:auto}}
table{{border-collapse:collapse;font-size:12px;width:100%}}th,td{{padding:8px;border-bottom:1px solid #dfe7e9;text-align:left;vertical-align:top}}
th{{background:#e9f3f0}}img{{max-width:100%;height:auto}}code{{background:#edf2f4;padding:2px 4px}}.flag{{color:#9d321e;font-weight:600}}
</style><h1>{html.escape(title)}</h1><p>Generated {html.escape(manifest['created_at'])}; analysis version {ANALYSIS_VERSION}.
This report follows immutable committed evidence snapshots. It does not launch tests, training or repairs.</p>
<section class="card"><h2>What can currently be concluded</h2>
<p>{len(metrics)} jobs have committed evidence. {len(pending)} planned jobs remain incomplete, blocked, inconclusive or unstarted.
{len(errors)} integrity warnings require review. Code availability and successful scientific execution are separate statements.</p>
<p>The common episode rate uses only full eligible policy executions with independently reconstructed physical truth.
Surviving to the 500-step CartPole-v1 limit is success; truncation and the historical return-350 diagnostic are distinct fields.
Native population/property decisions, sensor/action interventions and tester-controlled setup paths are reported separately.</p>
<p>Exact failing configuration counts and normalized final-state groupings describe behavior. Neither is a root-fault count.
APFD/APFDc remain undefined without a validated ordered test–fault detection matrix. No-failure TTF observations are censored.</p></section>
<section class="card"><h2>All eighteen frameworks</h2>{table(summary)}</section>
<section class="card"><h2>Per-run evidence</h2>{table(selected)}</section>
<section class="card"><h2>Verified seeded-fault discovery</h2>
<p>Discovery counts distinct injected component/planner fault identities for which this tester generated at least one failing case
whose independently executed matching clean control survived. The immutable control identity, evidence hash, initial state,
physical truth and observed internal fault activation are checked. Repeated induced failures retain one catalogue discovery;
inherited failures and unresolved confirmations do not establish a new discovered fault. These are conditional seeded-fault
claims, not counts of unknown real-world root causes. Clean controls are charged once across all consumers.</p>
{table(discovery or [])}</section>
<section class="card"><h2>Readiness and pending dependencies</h2>{table(pending)}</section>
<section class="card"><h2>Native outcomes and comparable truth</h2>
<p>These decisions retain their native population/property/robustness units. A missing or pending verdict is not a negative result.
False-positive denominators are formed only when independently established truth describes the same claim and unit as the alarm.</p>
{table(native_overview)}{table(truth or [])}</section>
<section class="card"><h2>Statistics and uncertainty</h2>
<p>The independent unit is a declared tester run conditional on its fixed subject and shared assets. Episodes within an adaptive run are not independent repetitions.
The first-repetition review is descriptive. Final inferential comparisons require all declared comparable frameworks to have the expected valid runs.
Matching repetition numbers alone does not authorize paired tests. Holm families contain all pairwise comparisons in each compatible group and metric.</p>{table(statistics)}</section>
<section class="card"><h2>Cost interpretation</h2><p>Execution-wall cost is a parent scope; inference, environment and other execution timers are its children and must not be added to it.
Committed active-time segments are observed lower bounds. Unknown interrupted time is missing, not zero. Campaign makespan is not isolated framework efficiency.
Preparation/native-learning costs are separate shared scopes. This review does not invent an amortization or allocate shared costs arbitrarily.</p>{table(efficiency or [])}</section>
<section class="card"><h2>Actual 300-execution prefix</h2><p>Prefix fields exist only when the observed charged physical stream reaches 300, including initialization and auxiliary/native cases.
They are a prefix of the 500-cap configuration and do not establish equivalence to a separately configured short-budget method.</p></section>
<section class="card"><h2>Integrity and source snapshots</h2>{table(errors)}<p>Full identities, file hashes, source HEADs and export hashes are in the diagnostic manifest. Representative raw traces are included in the ZIP; full evidence remains at its original experiment path.</p></section>
<section class="card"><h2>Figures</h2>{images or '<p>No compatible observed common endpoint is available yet.</p>'}</section>
</html>"""
    (output/"report.html").write_text(body,encoding="utf-8")


def review(project_root,repetition=None,output_dir=None,final=False,representative_limit=24,expected_repetitions=10):
    """Export a verified read-only snapshot of a study root.

    Pass the directory containing jobs/ and workload_plan.json. ``output_dir``
    must be a separate local/export directory, not an evidence directory.
    Native verdicts may remain pending even when a physical cap was consumed.
    """
    root=Path(project_root).resolve()
    if not root.is_dir():raise FileNotFoundError(root)
    if isinstance(representative_limit,bool) or int(representative_limit)!=representative_limit or representative_limit<0:
        raise ValueError("representative_limit must be a nonnegative integer")
    if output_dir is None:raise ValueError("Supply output_dir explicitly; analysis never writes into production evidence by default")
    output=Path(output_dir).resolve()
    if output==root or output.is_relative_to(root/"jobs") or output.is_relative_to(root/"native") or output.is_relative_to(root/"validation") or output.is_relative_to(root/"status") or output.is_relative_to(root/"assets"):
        raise ValueError("Analysis output directory cannot be an experiment evidence/state directory")
    output.mkdir(parents=True,exist_ok=True)
    plan=read_json(root/"workload_plan.json") if (root/"workload_plan.json").exists() else {}
    planned=plan.get("jobs",[]) if isinstance(plan,dict) else []
    if isinstance(planned,dict):planned=[dict(v,job_id=k) for k,v in planned.items()]
    expected={str(j.get("job_id",j.get("id"))):j for j in planned if j.get("job_id",j.get("id")) is not None}
    metrics=[];type_rows=[];exposure=[];discovery=[];costs=[];native=[];completeness=[];errors=[];snapshots=[];representatives=[]
    counterfactuals=_CounterfactualAssets(root);confirmation_representatives={}
    global_ids={};observed_jobs=set();scientific_units={}
    progress_at=time.monotonic()
    jobs=root/"jobs"
    for identity_path in sorted(jobs.glob("*/identity.json")) if jobs.exists() else []:
        if time.monotonic()-progress_at>=30:
            print(f"[review] checked_jobs={len(observed_jobs)} committed_jobs={len(metrics)} unique_test_executions={len(global_ids)} integrity_issues={len(errors)}",flush=True)
            progress_at=time.monotonic()
        directory=identity_path.parent;job_id=directory.name;identity=read_json(identity_path)
        if repetition is not None and identity.get("tester_rep")!=int(repetition):continue
        observed_jobs.add(job_id);fields=_job_fields(identity,job_id)
        unit=digest({k:fields[k] for k in ("framework","controller","condition","tester_rep","subject_id","scientific_id")})
        if unit in scientific_units:
            errors.append({**fields,"severity":"duplicate_scientific_unit","other_job":scientific_units[unit],
                           "reason":"Duplicate exports cannot become additional independent tester runs"})
            completeness.append({**fields,"status":"duplicate_scientific_unit","scientifically_complete":False})
            continue
        scientific_units[unit]=job_id
        try:
            store=CommitStore(directory,identity,readonly=True)
            if not store.head:
                completeness.append({**fields,"status":"unstarted","reason":"identity exists but no durable commit"});continue
            snapshot={"job_id":job_id,"identity":identity,"HEAD":{k:v for k,v in store.head.items() if k!="manifest"}}
            snapshots.append(snapshot);manifests=store.manifests()
            for m in manifests:
                if m.get("identity_hash")!=store.identity_hash:raise ConflictError("Ancestor commit has a different identity")
                for f in m.get("files",[]):
                    p=directory/f["path"]
                    if not p.is_file() or p.stat().st_size!=f["bytes"]:raise ConflictError("Committed file missing or wrong size: "+str(p))
            state=store.analysis_state() or {};rows=[];seen={};duplicates=0
            for row in store.rows():
                eid=row.get("episode_id",row.get("execution_id"))
                if not eid:raise ConflictError("Committed physical row lacks a stable execution identity")
                fingerprint=digest(row)
                if eid in seen:
                    if seen[eid]!=fingerprint:raise ConflictError("Conflicting payloads share execution ID "+eid)
                    duplicates+=1;continue
                seen[eid]=fingerprint
                if eid in global_ids and global_ids[eid][0]!=fingerprint:
                    raise ConflictError("Conflicting cross-job execution ID "+eid)
                if eid in global_ids:
                    errors.append({**fields,"severity":"duplicate_physical_identity","episode_id":eid,
                                   "other_job":global_ids[eid][1],"reason":"Do not count as fresh independent executions in campaign totals"})
                else:global_ids[eid]=(fingerprint,job_id)
                rows.append(row)
            metric,tt,ee,cc=_job_metrics(rows,identity,job_id,state,manifests,duplicates)
            recovery_costs,recovery_notes,recovery_snapshots,recovery_gaps=_job_recovery_exports(directory,root,fields)
            metric.update(recovery_timing_gap=bool(recovery_gaps),recovery_timing_gap_receipts=recovery_gaps)
            if recovery_gaps:
                metric["job_active_timing_complete"]=False
                metric["unknown_recovery_active_seconds"]=None
                metric["recovery_timing_reason"]="audited recovery leaves unknown lost active time even if the restored commit was closed or complete"
            cc.extend(recovery_costs);errors.extend(recovery_notes);snapshots.extend(recovery_snapshots)
            metric["last_commit_sha256"]=store.head["sha256"]
            metrics.append(metric);type_rows.extend(tt);exposure.extend(ee);costs.extend(cc)
            discovery.append(_fault_discovery(rows,identity,job_id,metric,counterfactuals,
                                               confirmation_representatives,store.head["sha256"],representative_limit))
            completeness.append({**fields,"status":metric["status"],"committed_rows":len(rows),
                                 "scientifically_complete":metric["scientifically_complete"],
                                 "expected_tester_repetitions":expected_repetitions,
                                 "timing_complete":metric["job_active_timing_complete"],
                                 "reason":state.get("reason",state.get("engine",{}).get("blocking_reasons"))})
            for d in _native_decisions(state):native.append({**fields,**plain(d)})
            # Bounded representative failures and success/control rows, all full traces.
            candidates=[r for r in rows if r.get("physical_failure") is True][:1]+[r for r in rows if r.get("success") is True][:1]
            if not candidates:candidates=rows[:1]
            for r in candidates:
                if len(representatives)>=representative_limit:break
                representatives.append({"kind":"job_execution","job_id":job_id,"source_HEAD":store.head["sha256"],"evidence":r})
        except AnalysisStateUnavailable as exc:
            errors.append({**fields,"severity":"unsupported_analysis_state_schema","error":str(exc)})
            completeness.append({**fields,"status":"unsupported_analysis_state_schema","scientifically_complete":False,
                                 "reason":str(exc),"resume_state_deserialized":False})
        except (ConflictError,OSError,ValueError,KeyError,TypeError) as exc:
            errors.append({**fields,"severity":"integrity_failure","error":str(exc)})
            completeness.append({**fields,"status":"integrity_failure","scientifically_complete":False,"reason":str(exc)})
    # Workload entries expose blockers and unstarted jobs even without state files.
    for job_id,job in sorted(expected.items()):
        identity=job.get("identity",job)
        if repetition is not None and identity.get("tester_rep")!=int(repetition):continue
        if job_id in observed_jobs:continue
        path=root/"status"/"jobs"/(job_id+".json")
        status=read_json(path) if path.exists() else {}
        completeness.append({**_job_fields(identity,job_id),"status":status.get("status",job.get("status","unstarted")),
                             "reason":status.get("reason",job.get("reason",job.get("prerequisite"))),
                             "scientifically_complete":False,"expected_tester_repetitions":expected_repetitions})
    native_observed=set()
    for result_path in sorted((root/"native").glob("*/result.json")) if (root/"native").exists() else []:
        result=read_json(result_path);framework=result.get("framework",result_path.parent.name)
        native_observed.add(framework)
        records=result.get("decisions",result.get("native_results",[]))
        if isinstance(records,dict):records=[records]
        if not records:records=[result]
        for r in records:
            value=plain(r) if isinstance(r,dict) else {"verdict":r,"status":result.get("status","unknown")}
            native.append({"framework":framework,"native_artifact":str(result_path.relative_to(root)),
                           "native_artifact_sha256":sha256(result_path),**value})
        completeness.append({"job_id":"native/"+framework,"framework":framework,"status":result.get("status","unknown"),
                             "native_unit":result.get("unit","native_learning_or_population"),
                             "reason":result.get("reason"),"scientifically_complete":result.get("status") in COMPLETE_STATUSES,
                             "not_a_tester_repetition":True})
    for native_plan in plan.get("native_plan",[]):
        framework=native_plan.get("framework")
        if not framework or framework in native_observed:continue
        reason="Declared native pipeline has no committed result yet; it is not a negative finding"
        if plan.get("provenance_gates",{}).get("native_learning_enabled") is False and framework!="CUSUM-RL":
            reason="Native learning disabled pending inspection of the explicit continuation workload"
        record={"framework":framework,"native_unit":"native_learning_or_dataset_pipeline","status":"not_executed",
                "native_alarm":None,"reason":reason,"not_a_tester_repetition":True}
        native.append(record)
        completeness.append({"job_id":"native/"+framework,"scientifically_complete":False,**record})
    # Prioritize a bounded set of matched confirmation pairs, including inherited
    # failures when present. A full campaign cannot crowd these out with its
    # earlier generic success/failure examples.
    representatives=(list(confirmation_representatives.values())+representatives)[:representative_limit]
    costs.extend(counterfactuals.costs);snapshots.extend(counterfactuals.snapshots);errors.extend(counterfactuals.errors)
    validation,validation_errors,validation_snapshots,validation_costs=_validation_exports(root,representatives,representative_limit)
    exposure.extend(validation);errors.extend(validation_errors);snapshots.extend(validation_snapshots)
    costs.extend(validation_costs)
    shared_costs,shared_snapshots,shared_errors=_shared_cost_exports(root)
    costs.extend(shared_costs);snapshots.extend(shared_snapshots);errors.extend(shared_errors)
    truth_summary=native_truth_summary(native)
    expected_groups=collections.defaultdict(set)
    for r in completeness:
        if r.get("comparison_group") and r.get("framework"):
            expected_groups[r["comparison_group"]].add(r["framework"])
    statistics=aggregate_statistics(metrics,final=final,minimum_runs=expected_repetitions,
                                    expected_frameworks=expected_groups)
    efficiency=efficiency_summary(metrics,expected_repetitions)
    summary=_summary(metrics,completeness,native)
    for name,records,cols in (
        ("summary.csv",summary,("framework",)),("per_run_metrics.csv",metrics,("job_id","framework","tester_rep")),
        ("failure_types.csv",type_rows,("framework","failure_type","count")),
        ("fault_exposure.csv",exposure,("framework","component","activation_status")),
        ("fault_discovery.csv",discovery,("framework","controller","condition","tester_rep","distinct_seeded_faults_discovered","inherited_failure_confirmations","unresolved_failure_confirmations")),
        ("native_decisions.csv",native,("framework","unit","status","native_alarm")),
        ("native_truth_summary.csv",truth_summary,("framework","claim","unit","false_positive_rate")),
        ("costs.csv",costs,("framework","scope","phase","seconds","timing_complete")),
        ("efficiency_summary.csv",efficiency,("framework","metric","n","mean","missing_or_incomplete_timing_count")),
        ("completeness.csv",completeness,("job_id","framework","status","reason")),
        ("statistics.csv",statistics,("comparison_group","test","inference_status")),
        ("integrity.csv",errors,("severity","job_id","error"))):
        _write_table(output,name,records,cols)
    figures=_figures(output,metrics,type_rows,exposure)
    manifest={"analysis_version":ANALYSIS_VERSION,"created_at":utcnow(),"source_root":str(root),
              "selected_tester_repetition":repetition,"final_requested":bool(final),"expected_tester_repetitions":expected_repetitions,
              "source_snapshots":snapshots,"integrity_issues":errors,"unique_physical_execution_ids":len(global_ids),
              "unique_physical_execution_scope":"selected tester jobs; shared validation/native execution costs separately itemized",
              "representative_trace_count":len(representatives),"representative_limit":representative_limit,
              "source_state_mutated":False,"native_learning_launched":False,
              "resume_state_deserialized":False,"analysis_state_source":"hash-committed JSON projection",
              "all_eighteen_frameworks_visible":True,"analysis_did_not_execute_subject":True,
              "methodological_notes":{"APFD":"requires validated ordered test-fault matrix; failing episodes are not faults",
                   "TTF":"no-failure observations are censored","timing":"observed segments; no zero imputation",
                   "diversity":"exact configurations and declared semantic distance groups are separate",
                   "seeded_fault_discovery":"distinct catalogue IDs with hash-verified matching clean-control survival; inherited or unresolved failures are not discoveries",
                   "inference":"run-level conditional estimates; no adaptive-episode pseudo-replication"}}
    raw_path=output/"representative_traces.json.gz"
    raw_path.write_bytes(gzip.compress(json.dumps(plain(representatives),allow_nan=False,separators=(",",":")).encode(),mtime=0))
    _report(output,summary,metrics,completeness,statistics,errors,figures,manifest,final,native,efficiency,truth_summary,discovery)
    created=[output/n for n in ("summary.csv","per_run_metrics.csv","failure_types.csv","fault_exposure.csv","fault_discovery.csv",
               "native_decisions.csv","native_truth_summary.csv","costs.csv","efficiency_summary.csv","completeness.csv","statistics.csv","integrity.csv",
               "representative_traces.json.gz","report.html")]+figures
    manifest["exports"]=[{"filename":p.name,"bytes":p.stat().st_size,"sha256":sha256(p)} for p in sorted(created)]
    write_json(output/"manifest.json",manifest)
    suffix=f"rep_{int(repetition):02d}" if repetition is not None else "all_repetitions"
    zip_path=output/f"MuZero_CartPole_Diagnostics_{suffix}.zip"
    with zipfile.ZipFile(zip_path,"w",zipfile.ZIP_DEFLATED) as archive:
        for item in manifest["exports"]:archive.write(output/item["filename"],item["filename"])
        archive.write(output/"manifest.json","manifest.json")
    return {"output_dir":str(output),"report":str(output/"report.html"),"diagnostic_zip":str(zip_path),
            "manifest":str(output/"manifest.json"),"committed_jobs":len(metrics),"integrity_issues":len(errors),
            "unique_physical_executions":len(global_ids),"summary":summary,
            "complete_native_results":sum(r.get("scientifically_complete",False) for r in completeness),
            "remaining_or_inconclusive_jobs":sum(r.get("status") not in COMPLETE_STATUSES for r in completeness)}
