"""Read committed evidence; never launch simulation or learning from analysis."""
from __future__ import annotations
import itertools
import json
import math
import shutil
import time
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from .config import FRAMEWORKS, planned_units, default_config
from .io import IntegrityError, digest, file_hash, read_json, write_json, load_envelope
from .persistence import UnitStore


def hardware_identity(hardware):
    """Identity of recorded performance-relevant hardware/software, excluding PID."""
    ignored={"pid","process_id","session_id","invocation_id","started_at","timestamp","worker_id","hostname"}
    stable={k:v for k,v in (hardware or {}).items() if k not in ignored}
    return digest(stable) if stable else None


def _read_store(path,verify=True):
    """Let the journal recover its previous valid head without rewriting evidence."""
    path=Path(path); errors=[]
    for name in ("commit.json.gz","commit.previous.json.gz"):
        try:
            head=load_envelope(path/name)
            store=UnitStore(path,head["identity"],readonly=True)
            if verify:store.verify(deep=True)
            return store
        except (OSError,EOFError,ValueError,KeyError,IntegrityError) as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    raise IntegrityError("No readable current/previous committed history: "+"; ".join(errors))


OBSERVATION_COVERAGE_DEFINITION={
    "id":"lunar_coarse_observation_grid_v1",
    "fields":["x","y","vx","vy","angle","angular_velocity","left_contact","right_contact"],
    "scales":[1.,1.,2.,2.,math.pi,2.,1.,1.],
    "finite_boundaries":[-1.,-.25,.25,1.],"continuous_bins_per_dimension":5,
    "contact_bins":2,"cartesian_bin_count":5**6*4,
    "meaning":"Descriptive occupancy of a declared observation-space grid; not full simulator state coverage, reachable-state coverage or distinct root faults"}


def _observation_cells(results):
    cells=set();steps=0
    for result in results:
        trace=result.get("trace",{})
        values=trace.get("physical_observations",trace.get("observations",result.get("observations",[])))
        array=np.asarray(values,dtype=float)
        if array.size==0 or array.size%8:continue
        array=array.reshape(-1,8);array=array[np.isfinite(array).all(axis=1)]
        steps+=len(array)
        continuous=np.digitize(array[:,:6]/np.asarray(OBSERVATION_COVERAGE_DEFINITION["scales"][:6]),[-1.,-.25,.25,1.])
        codes=np.column_stack([continuous,(array[:,6:]>=.5).astype(int)])
        cells.update(map(tuple,np.unique(codes,axis=0).tolist()))
    return cells,steps


def _behaviour_group(result):
    trace=result.get("trace",{})
    actions=trace.get("actions",result.get("actions",[]))
    n=len(actions)
    duration="1_100" if n<=100 else "101_300" if n<=300 else "301_600" if n<=600 else "601_1000" if n<=1000 else "over_1000"
    obs=trace.get("physical_observations",trace.get("observations",result.get("observations",[])))
    last=np.asarray(obs[-1],float).reshape(-1).tolist() if len(obs) else []
    cells,_=_observation_cells([{"observations":[last]}]) if len(last)==8 else (set(),0)
    labels=sorted(result.get("labels",[]))
    group={"labels":labels,"duration_bin":duration,"terminal_observation_cell":list(next(iter(cells))) if cells else None,
           "definition":"failure-label set + predeclared duration bin + terminal coarse physical-observation cell; behavioral grouping only"}
    return digest(group),group


def _compact_trace(unit,result,reference):
    keep=("episode_id","input_id","input","case","condition","role","return","raw_return","failure","labels",
          "outcome","component_evidence","reset_evidence","cost","process_error")
    value={k:result.get(k) for k in keep if k in result};indices={}
    for name in ("trace","policy_features"):
        value[name]={}
        for key,items in (result.get(name,{}) or {}).items():
            if isinstance(items,(list,tuple,np.ndarray)):
                n=len(items);selected=list(range(n)) if n<=40 else list(range(20))+list(range(n-20,n))
                value[name][key]=[items[i] for i in selected];indices[f"{name}.{key}"]=selected
            else:value[name][key]=items
    return {**unit,"result":value,"full_immutable_evidence":reference,"sampled_indices":indices,
            "noncontiguous_excerpt":True,"full_trace_in_experiment_folder":True}


def _bounded_trace_samples(candidates,maximum=36):
    """Round-robin framework allocation: bounded globally, not per 830 units."""
    selected=[];queues={f:[r for r in candidates if r["framework"]==f] for f in FRAMEWORKS}
    while len(selected)<maximum and any(queues.values()):
        for framework in FRAMEWORKS:
            if queues[framework] and len(selected)<maximum:selected.append(queues[framework].pop(0))
    return selected


def _evidence_ids(value):
    found=set()
    id_fields={"episode_id","episode_ids","evidence_episode_ids","evidence_ids","evidence_ids_exact",
               "dataset_split_id","training_instance_id","original_training_id","mutant_training_id",
               "original_mutant_pair_id","population_verdict_id","reference_id","input_ids"}
    def flatten(v):
        if isinstance(v,str):found.add(v)
        elif isinstance(v,(list,tuple,set)):
            for x in v:flatten(x)
    def visit(v):
        if isinstance(v,dict):
            for k,x in v.items():
                if k in id_fields:flatten(x)
                elif isinstance(x,(dict,list,tuple)):visit(x)
        elif isinstance(v,(list,tuple)):
            for x in v:visit(x)
    visit(value);return sorted(found)


def annotate_decisions(decisions,annotations):
    """Independent truth joins require exact claim/unit and evidence identity."""
    indexed={};evidence={}
    for row in decisions:
        indexed.setdefault(row["decision_id"],[]).append(row)
        key=(row.get("claim"),row.get("unit"),tuple(_evidence_ids(row)))
        evidence.setdefault(key,[]).append(row)
    applied={}
    for annotation in annotations:
        if type(annotation.get("truth")) is not bool or not annotation.get("claim") or not annotation.get("unit"):
            raise IntegrityError("Truth annotation needs boolean truth and exact claim/unit")
        if not annotation.get("evidence_reference") or not annotation.get("adjudicator") or not annotation.get("rationale"):
            raise IntegrityError("Truth annotation needs evidence_reference, adjudicator and rationale")
        if annotation.get("decision_id"):
            matches=indexed.get(annotation["decision_id"],[])
        elif annotation.get("evidence_ids_exact"):
            key=(annotation["claim"],annotation["unit"],tuple(sorted(set(annotation["evidence_ids_exact"]))))
            matches=evidence.get(key,[])
        else:raise IntegrityError("Truth annotation needs decision_id or nonempty evidence_ids_exact")
        if not matches:raise IntegrityError("Truth annotation did not resolve to an exact decision in the selected evidence")
        signatures={digest({**{k:r.get(k) for k in ("claim","unit","native_alarm")},"evidence_ids":_evidence_ids(r)}) for r in matches}
        if len(signatures)!=1:raise IntegrityError("Truth annotation has ambiguous decisions; use an exact decision_id")
        for row in matches:
            if row.get("claim")!=annotation["claim"] or row.get("unit")!=annotation["unit"]:
                raise IntegrityError("Independent truth claim/unit differs from the target decision")
            if annotation.get("evidence_ids_exact") and sorted(set(annotation["evidence_ids_exact"]))!=_evidence_ids(row):
                raise IntegrityError("Independent truth evidence list differs from the identified decision")
            previous=applied.get(row["decision_id"])
            if previous is not None and previous!=annotation["truth"]:
                raise IntegrityError("Conflicting independent truth annotations")
            if type(row.get("truth")) is bool and row["truth"]!=annotation["truth"]:
                raise IntegrityError("Independent truth conflicts with stored control truth; adjudicate explicitly instead of overwriting")
            applied[row["decision_id"]]=annotation["truth"]
            row["truth"]=annotation["truth"];row["truth_reason"]=annotation["rationale"]
            row["independent_truth_annotation"]={k:annotation.get(k) for k in ("evidence_reference","provenance","adjudicator","rationale")}
    for row in decisions:
        a,t=row.get("native_alarm"),row.get("truth")
        row["confusion_class"]={(True,True):"TP",(True,False):"FP",(False,True):"FN",(False,False):"TN"}.get((a,t)) if type(a) is bool and type(t) is bool else None
    return decisions


def deduplicate_native_decisions(decisions):
    selected=[];interims={}
    for row in decisions:
        if row.get("framework")=="AdaStop" and isinstance(row.get("decision"),dict) and "look" in row["decision"]:
            key=(row["unit_id"],row.get("claim"),row.get("unit"))
            if key not in interims or row["decision"]["look"]>interims[key]["decision"]["look"]:interims[key]=row
        else:selected.append(row)
    selected+=list(interims.values());groups={}
    for row in selected:
        ids=_evidence_ids(row)
        key=digest({"framework":row["framework"],"claim":row.get("claim"),"unit":row.get("unit"),
                    "evidence_ids":ids or [row["decision_id"]]})
        consumer={k:row.get(k) for k in ("unit_id","tester_rep","condition","decision_id")}
        if key in groups:
            old=groups[key]
            for field in ("native_alarm","truth"):
                if type(old.get(field)) is bool and type(row.get(field)) is bool and old[field]!=row[field]:
                    raise IntegrityError("Same native evidence has conflicting decisions/truth")
                if old.get(field) is None and row.get(field) is not None:old[field]=row[field]
            old["consumers"].append(consumer)
        else:groups[key]={**row,"independent_evidence_id":key,"evidence_ids_exact":ids,"consumers":[consumer]}
    for row in groups.values():
        a,t=row.get("native_alarm"),row.get("truth")
        row["confusion_class"]={(True,True):"TP",(True,False):"FP",(False,True):"FN",(False,False):"TN"}.get((a,t)) if type(a) is bool and type(t) is bool else None
        row["reused_consumer_count"]=len(row["consumers"])
    return list(groups.values())


def native_asset_costs(root):
    rows=[];seen={}
    for path in sorted((Path(root)/"native_assets").glob("*/complete.json")):
        asset=read_json(path);aid=asset.get("training_instance_id",asset.get("spec",{}).get("training_instance_id"))
        if not aid:raise IntegrityError(f"Native completed asset lacks identity: {path}")
        if aid in seen:
            if seen[aid]!=digest(asset):raise IntegrityError("Conflicting completed native artifact identities")
            continue
        seen[aid]=digest(asset);prefix=asset.get("prefix_reused_from")
        observed=asset.get("observed_seconds_lower_bound")
        value=asset.get("additional_native_training_seconds") if prefix else observed
        rows.append({"training_instance_id":aid,"scope":"unique_native_learning_including_selfplay_optimization_and_persistence",
            "training_seed":asset.get("spec",{}).get("training_seed"),"claim_scope":asset.get("spec",{}).get("claim_scope"),
            "mutations":asset.get("spec",{}).get("mutations"),"episodes":asset.get("episodes"),"updates":asset.get("updates"),
            "unique_physical_learning_seconds_observed_lower_bound":value if _finite(value) else None,
            "timing_complete":not bool(asset.get("timing_incomplete",True)),"prefix_reused_from":prefix,
            "new_learning_job":not bool(prefix),"prefix_exposure_seconds_not_added":observed if prefix else None,
            "add_to_parent_invocation_wall":False,"source_path":str(path),
            "weight_hash":asset.get("inference_weights_sha256"),
            "interpretation":"Count this asset once; source-prefix cost belongs to its original. Enclosing invocation wall is an alternative cost view, not an additive term."})
    return rows


def _finite(value):
    try:
        return value is not None and np.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _json_cell(value):
    if isinstance(value, (dict, list, tuple, set)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return value


def _write_table(path, rows, columns=None):
    frame = pd.DataFrame([{k: _json_cell(v) for k, v in row.items()} for row in rows], columns=columns)
    frame.to_csv(path, index=False)
    return frame


def bootstrap_mean(values, seed=48312, samples=2000):
    a = np.asarray([v for v in values if _finite(v)], dtype=float)
    if not len(a):
        return {"n": 0, "mean": None, "sd": None, "ci_low": None, "ci_high": None, "reason": "no valid repetition values"}
    out = {"n": len(a), "mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a)>1 else None}
    if len(a) < 2:
        out.update(ci_low=None, ci_high=None, reason="one repetition is descriptive")
    else:
        rng = np.random.default_rng(seed)
        means = a[rng.integers(0,len(a),size=(samples,len(a)))].mean(axis=1)
        out.update(ci_low=float(np.quantile(means,.025)), ci_high=float(np.quantile(means,.975)),
                   reason="percentile bootstrap of independent tester-run values conditional on saved subject/assets")
    return out


def holm_adjust(pvalues):
    pvalues = np.asarray(pvalues, dtype=float)
    if not len(pvalues):
        return []
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues))
    last = 0.0
    for j,index in enumerate(order):
        last = max(last, (len(pvalues)-j)*pvalues[index])
        adjusted[index] = min(1.,last)
    return adjusted.tolist()


def cliffs_delta(a,b):
    a,b = np.asarray(a,float),np.asarray(b,float)
    return float((np.greater.outer(a,b).sum()-np.less.outer(a,b).sum())/(len(a)*len(b)))


def population_multiplicity(populations,coverage):
    """Keep source verdicts and add explicit complete-family corrected evidence."""
    completed={r["unit_id"] for r in coverage if r.get("complete")}
    groups={};result=[]
    for row in populations:
        if row.get("framework")=="RLMutation":groups.setdefault(row["unit_id"],[]).append(row)
    for uid,rows in groups.items():
        for test in ("source_Gaussian_GLM","paired_training_block_signflip"):
            raw=[r.get("native",{}).get("p_value") if test=="source_Gaussian_GLM" else r.get("paired_signflip_p_value") for r in rows]
            complete=uid in completed and all(r.get("status")!="population_pending" for r in rows)
            adjusted=holm_adjust([p if _finite(p) else 1. for p in raw]) if complete else [None]*len(rows)
            for row,p,adj in zip(rows,raw,adjusted):
                valid=complete and _finite(p)
                result.append({"framework":row["framework"],"condition":row["condition"],"tester_rep":row["tester_rep"],
                    "unit_id":uid,"population_verdict_id":row["population_verdict_id"],"operator":row.get("operator"),
                    "point":row.get("point"),"test":test,"family":f"{uid}/{test}/all_declared_operators_and_environment_points",
                    "family_size":len(rows),"p_raw":p,"p_holm":adj if valid else None,
                    "holm_reject_0_05":bool(adj<=.05) if valid else None,
                    "source_native_alarm":row.get("native_alarm"),"status":"computed" if valid else "incomplete_family_or_undefined_test",
                    "interpretation":"Source verdict retained separately; repeated tester suites share trained agents and are not averaged into a population p-value"})
    return result


def apfd_from_detection_matrix(matrix, costs=None, fault_ids=None, test_ids=None):
    """Standard APFD/APFDc only for an identified completely detected fault set.

    Equal fault severities. APFDc assumes detection halfway through the detecting
    test. Undetected faults and incomplete/unknown matrix cells are not invented.
    """
    a = np.asarray(matrix, dtype=object)
    if a.ndim != 2 or min(a.shape) == 0:
        return {"apfd": None, "apfdc": None, "reason": "empty or absent ordered test-fault matrix"}
    n,m = a.shape
    if fault_ids is None or len(set(fault_ids)) != m or test_ids is None or len(test_ids)!=n:
        return {"apfd": None, "apfdc": None, "reason": "explicit distinct fault catalogue and ordered test identities required"}
    if any(v is None or not isinstance(v,(bool,np.bool_,int,np.integer)) or int(v) not in {0,1} for v in a.flat):
        return {"apfd": None, "apfdc": None, "reason": "unknown or invalid detection matrix cells"}
    a = a.astype(bool)
    if not np.all(a.any(axis=0)):
        return {"apfd": None, "apfdc": None, "reason": "standard complete-detection APFD not defined: catalogue includes undetected faults", "detected_faults": int(a.any(axis=0).sum()), "catalogue_size":m}
    first = np.argmax(a,axis=0)
    apfd = 1-float(np.sum(first+1))/(n*m)+1/(2*n)
    result = {"apfd":apfd,"apfdc":None,"fault_count":m,"test_count":n,"reason":None}
    if costs is not None:
        costs = np.asarray(costs,dtype=float)
        if costs.shape != (n,) or not np.isfinite(costs).all() or (costs<0).any() or costs.sum()<=0:
            result["apfdc_reason"] = "positive finite total and one measured nonnegative cost per test required"
        else:
            prior = np.r_[0.,np.cumsum(costs)[:-1]]
            result["apfdc"] = float(np.mean(1-(prior[first]+.5*costs[first])/costs.sum()))
    return result


def _episodes(store):
    return [store.read(i)["result"] for i in range(len(store.head["events"])) if store.read(i).get("record_type") == "episode"]


def _legacy_failure(result):
    outcome = result.get("outcome",{})
    for key in ("historical_failure_return50", "historical_return50_failure", "legacy_failure", "performance_below_50"):
        if key in outcome:
            return outcome[key]
        if key in result:
            return result[key]
    if result.get("oracle_eligible") and _finite(result.get("return")):
        return float(result["return"]) < 50.0
    return None


def _unit_metrics(unit,store,episodes,prefix=None):
    if prefix is not None:
        episodes=[r for r in episodes if r.get("physical_index",0)<=prefix]
    eligible=[r for r in episodes if r.get("common_eligible") and r.get("failure") is not None]
    failed=[r for r in eligible if r["failure"]]
    physical_n = len(episodes)
    invocations=store.head.get("invocations",[])
    timed=bool(invocations) and all(v.get("finished") for v in invocations)
    invocation_wall=sum(v.get("observed_seconds_lower_bound",0) for v in invocations)
    legacy=[_legacy_failure(r) for r in eligible]
    legacy=[v for v in legacy if v is not None]
    first=failed[0] if failed else None
    durations=[r.get("execution_seconds") for r in episodes]
    known_execution=sum(float(t) for t in durations if _finite(t))
    times_complete=len(durations)==sum(_finite(t) for t in durations)
    labels={lab for r in failed for lab in r.get("labels",[])}
    cells,observations=_observation_cells(eligible)
    actions={int(a) for r in eligible for a in r.get("trace",{}).get("actions",r.get("actions",[])) if isinstance(a,(int,np.integer)) and 0<=int(a)<4}
    families={r.get("common_endpoint_family","complete_reset_episode_discovery") for r in eligible}
    hardware_ids=sorted({h for v in invocations if (h:=hardware_identity(v.get("hardware",{}))) is not None})
    caps={r.get("declared_execution_cap") for r in eligible if r.get("declared_execution_cap") is not None}
    row={**unit, "status":(store.head.get("summary") or {}).get("status","running"),
         "complete":store.head.get("complete",False),"physical_completed":physical_n,
         "common_eligible_episodes":len(eligible),"task_failures":len(failed),
         "failure_rate":len(failed)/len(eligible) if eligible else None,
         "failure_rate_reason":None if eligible else "no eligible primary-subject complete task episodes",
         "historical_return50_failure_rate":sum(legacy)/len(legacy) if legacy else None,
         "distinct_failing_input_ids":len({r["input_id"] for r in failed}),
         "distinct_failure_label_count":len(labels),
         "distinct_input_ids":len({r.get("input_id") for r in episodes}),
         "duplicate_execution_rate":1-len({r.get("input_id") for r in episodes})/len(episodes) if episodes else None,
         "process_errors":sum(r.get("process_error") is not None for r in episodes),
         "ttf_physical_tests":first.get("physical_index") if first else None,
         "ttf_censored":not bool(first),"ttf_censor_at_tests":physical_n,
         "ttf_active_seconds":first.get("active_wall_seconds_observed_lower_bound") if first and first.get("active_wall_timing_complete") else None,
         "ttf_time_reason":None if first and first.get("active_wall_timing_complete") else "no verified failure or incomplete active timing",
         "execution_seconds":known_execution if times_complete else None,
         "invocation_seconds_observed_lower_bound":invocation_wall,
         "invocation_timing_complete":timed,
         "invocation_wall_seconds":invocation_wall if timed and prefix is None else None,
         "seconds_per_task_failure_execution_only":known_execution/len(failed) if failed and times_complete else None,
         "apfd":None,"apfdc":None,"apfd_reason":"episode failures are not a fault catalogue; a complete independently justified test-fault matrix is required",
         "prefix":prefix,"prefix_configuration_note":"actual prefix of the frozen 500-cap run; not a separately configured 300-cap method" if prefix else None,
         "hardware_ids":hardware_ids,"hardware_compatible_within_run":len(hardware_ids)==1,
         "common_endpoint_family":next(iter(families)) if len(families)==1 else None,
         "declared_execution_cap":next(iter(caps)) if len(caps)==1 else None,
         "coarse_observation_bins_visited":len(cells) if eligible else None,
         "coarse_observation_bin_denominator":OBSERVATION_COVERAGE_DEFINITION["cartesian_bin_count"],
         "coarse_observation_coverage":len(cells)/OBSERVATION_COVERAGE_DEFINITION["cartesian_bin_count"] if eligible else None,
         "observation_coverage_samples":observations,"observation_coverage_definition":OBSERVATION_COVERAGE_DEFINITION["id"],
         "distinct_actions":len(actions) if eligible else None,"action_coverage":len(actions)/4 if eligible else None,
         "distinct_behavioral_failure_groups":len({_behaviour_group(r)[0] for r in failed}),
         "inferential_unit":"tester_rep conditional on fixed verified subject and shared assets"}
    return row


def compare_runs(metrics,require_ten=True):
    rows=[]; omnibus=[]
    conditions=sorted({r["condition"] for r in metrics})
    for condition in conditions:
        for endpoint in ("failure_rate","distinct_failing_input_ids","execution_seconds"):
            compatible={}
            for framework in FRAMEWORKS:
                selected=[r for r in metrics if r["condition"]==condition and r["framework"]==framework and r["complete"] and _finite(r.get(endpoint)) and r["common_eligible_episodes"]>0]
                reps={r["tester_rep"] for r in selected}
                if (len(selected)==len(reps)==10) or (not require_ten and len(selected)==len(reps) and len(selected)>=2):
                    family_ids={r.get("common_endpoint_family") for r in selected}
                    caps={r.get("declared_execution_cap") for r in selected}
                    if len(family_ids)!=1 or None in family_ids or len(caps)!=1 or None in caps:
                        continue
                    hardware=None
                    if endpoint.endswith("seconds"):
                        hs={tuple(r.get("hardware_ids",[])) for r in selected}
                        if not all(r["invocation_timing_complete"] for r in selected) or len(hs)!=1 or len(next(iter(hs)))!=1:
                            continue
                        hardware=next(iter(hs))[0]
                    key=(next(iter(family_ids)),next(iter(caps)),hardware)
                    compatible.setdefault(key,{})[framework]=[r[endpoint] for r in selected]
            if not compatible:
                omnibus.append({"family":f"{condition}/{endpoint}","p":None,"reason":"no complete compatible framework groups"})
            for (endpoint_family,cap,hardware),groups in compatible.items():
                family=f"{condition}/{endpoint}/{endpoint_family}/cap_{cap}/hardware_{hardware or 'not_a_timing_comparison'}/all_eligible_framework_pairs"
                family_rows=[]
                for a,b in itertools.combinations(groups,2):
                    x,y=groups[a],groups[b]
                    test=stats.mannwhitneyu(x,y,alternative="two-sided",method="auto")
                    family_rows.append({"family":family,"condition":condition,"endpoint":endpoint,
                        "framework_a":a,"framework_b":b,"n_a":len(x),"n_b":len(y),
                        "endpoint_family":endpoint_family,"declared_execution_cap":cap,"hardware_identity":hardware,
                        "test":"Mann-Whitney U, conditional tester-run distributions","p_raw":float(test.pvalue),
                        "cliffs_delta_a_minus_b":cliffs_delta(x,y),"comparison_unit":"independent tester runs, not adaptive episodes",
                        "scope":"conditional on shared saved subject/assets; no training-population generalization"})
                adjusted=holm_adjust([r["p_raw"] for r in family_rows])
                for row,p in zip(family_rows,adjusted):
                    row["p_holm"]=p;row["reject_0_05"]=p<=.05
                rows.extend(family_rows)
                if len(groups)>=3:
                    try:
                        test=stats.kruskal(*groups.values())
                        omnibus.append({"family":family,"test":"Kruskal-Wallis","p":float(test.pvalue),"framework_count":len(groups),"frameworks":list(groups)})
                    except ValueError as exc:
                        omnibus.append({"family":family,"p":None,"reason":str(exc)})
                else:
                    omnibus.append({"family":family,"p":None,"reason":"fewer than three frameworks with required valid repetitions and compatible endpoint/hardware"})
    return rows,omnibus


def efficiency_analyses(metrics):
    """Ten compatible completed tester runs; no cross-hardware efficiency ranking."""
    complete=[];skipped=[];correlations=[]
    for framework,condition in sorted({(r["framework"],r["condition"]) for r in metrics}):
        rows=[r for r in metrics if (r["framework"],r["condition"])==(framework,condition)]
        hs={tuple(r.get("hardware_ids",[])) for r in rows};families={r.get("common_endpoint_family") for r in rows};caps={r.get("declared_execution_cap") for r in rows}
        good=(len(rows)==len({r["tester_rep"] for r in rows})==10 and all(r.get("complete") and r.get("common_eligible_episodes",0)>0 and r.get("invocation_timing_complete") and _finite(r.get("invocation_wall_seconds")) and r["invocation_wall_seconds"]>0 for r in rows))
        good=good and len(hs)==1 and len(next(iter(hs)))==1 and len(families)==1 and None not in families and len(caps)==1 and None not in caps
        if not good:
            skipped.append({"framework":framework,"condition":condition,"status":"unavailable","reason":"requires ten distinct complete compatible tester runs with complete timing, one recorded hardware class, and the same common endpoint/cap"});continue
        wall=sum(r["invocation_wall_seconds"] for r in rows);fail=sum(r["task_failures"] for r in rows)
        row={"framework":framework,"condition":condition,"status":"computed","n":10,
            "hardware_identity":next(iter(hs))[0],"endpoint_family":next(iter(families)),"declared_execution_cap":next(iter(caps)),
            "mean_failure_rate":float(np.mean([r["failure_rate"] for r in rows])),
            "mean_invocation_seconds":wall/10,"task_failures_per_hour":3600*fail/wall,
            "distinct_failing_inputs_per_run_hour":3600*sum(r["distinct_failing_input_ids"] for r in rows)/wall,
            "scope":"tester invocation including its child work; excludes separately recorded cold import and externally shared training/preparation; do not add child timers"}
        complete.append(row)
        x=np.asarray([r["invocation_wall_seconds"] for r in rows],float);y=np.asarray([r["task_failures"] for r in rows],float)
        valid=np.ptp(x)>0 and np.ptp(y)>0
        test=stats.spearmanr(x,y) if valid else None
        correlations.append({"framework":framework,"condition":condition,"hardware_identity":row["hardware_identity"],
            "endpoint_family":row["endpoint_family"],"n":10,"test":"Spearman across independent tester-run time/yield pairs",
            "rho":float(test.statistic) if valid else None,"p_raw":float(test.pvalue) if valid else None,
            "reason":None if valid else "constant time or failure yield; correlation undefined",
            "interpretation":"conditional association; adaptive episodes are not independent samples and correlation does not establish causality"})
    for row in complete:
        peers=[r for r in complete if all(r[k]==row[k] for k in ("condition","hardware_identity","endpoint_family","declared_execution_cap"))]
        row["compatible_framework_count"]=len(peers)
        row["on_efficiency_frontier"]=not any(r["mean_failure_rate"]>=row["mean_failure_rate"] and r["mean_invocation_seconds"]<=row["mean_invocation_seconds"] and (r["mean_failure_rate"]>row["mean_failure_rate"] or r["mean_invocation_seconds"]<row["mean_invocation_seconds"]) for r in peers) if len(peers)>=2 else None
        row["frontier_reason"]=None if len(peers)>=2 else "fewer than two compatible frameworks"
    valid=[r for r in correlations if _finite(r["p_raw"])]
    for row,p in zip(valid,holm_adjust([r["p_raw"] for r in valid])):
        row["p_holm"]=p;row["multiplicity_family"]="all eligible framework-condition time/yield correlations in this subject export"
    return complete+skipped,correlations


def cross_task_friedman(table,task_col="task",method_col="framework",value_col="value"):
    """Task-block analysis only after compatible subject-level aggregates exist.

    Completeness must be resolved before calling; one row per task/framework.
    This does not turn task-confounded architectures into causal comparisons.
    """
    frame=pd.DataFrame(table)
    if frame.duplicated([task_col,method_col]).any():
        raise ValueError("Aggregate tester repetitions within a subject before task-block inference")
    pivot=frame.pivot(index=task_col,columns=method_col,values=value_col)
    if pivot.isna().any().any() or pivot.shape[0]<3 or pivot.shape[1]<3:
        return {"status":"unavailable","reason":"at least three complete compatible task blocks and three frameworks are required"}
    test=stats.friedmanchisquare(*[pivot[c].to_numpy() for c in pivot])
    ranks=pivot.rank(axis=1,method="average",ascending=False).mean()
    k,n=pivot.shape[1],pivot.shape[0]
    nemenyi=[]
    for a,b in itertools.combinations(pivot.columns,2):
        q=abs(ranks[a]-ranks[b])/math.sqrt(k*(k+1)/(6*n))
        p=float(stats.studentized_range.sf(q*math.sqrt(2),k,np.inf))
        nemenyi.append({"a":a,"b":b,"mean_rank_a":float(ranks[a]),"mean_rank_b":float(ranks[b]),"p_nemenyi":p})
    return {"status":"computed","friedman_statistic":float(test.statistic),"p":float(test.pvalue),"tasks":n,"frameworks":k,"posthoc":nemenyi,"limitation":"task blocks remain architecture-task confounded"}


def analyze(root,repetitions=None,output_root=None,verify=True):
    root=Path(root)
    if not root.exists():
        raise FileNotFoundError(root)
    reps=set(repetitions or range(1,11))
    label=f"rep_{next(iter(reps)):02d}" if len(reps)==1 else "campaign"
    out=Path(output_root) if output_root else root/"reviews"/(label+"_"+time.strftime("%Y%m%dT%H%M%S",time.gmtime()))
    out.mkdir(parents=True,exist_ok=True)
    manifest=read_json(root/"manifest.json") if (root/"manifest.json").exists() else {}
    expected=read_json(root/"expected_units.json") if (root/"expected_units.json").exists() else planned_units(default_config())
    expected=[u for u in expected if u["tester_rep"] in reps]
    coverage=[];metrics=[];episodes_index=[];diversity=[];decisions=[];counterfactuals=[];costs=[];prefixes=[];trace_samples=[];raw_refs=[]
    population_decisions=[];hom_relationships=[];shared_costs=[];behavior_groups=[];trace_counts={};fault_activation=[]
    exact_sets={};fault_sets={}
    for unit in expected:
        path=root/"units"/unit["unit_id"]
        if not (path/"commit.json.gz").exists() and not (path/"commit.previous.json.gz").exists():
            coverage.append({**unit,"recorded":False,"complete":False,"status":"not_started"})
            continue
        store=_read_store(path,verify=verify)
        head=store.head
        if manifest and head["identity"].get("study_fingerprint")!=manifest["study_fingerprint"]:
            raise IntegrityError("Mixed study identities in analysis")
        summary=store.head.get("summary") or {}
        coverage.append({**unit,"recorded":True,"complete":store.head["complete"],"status":summary.get("status","running"),"reason":summary.get("reason"),"summary":summary})
        episodes=_episodes(store)
        metric=_unit_metrics(unit,store,episodes)
        metrics.append(metric)
        for row in summary.get("population_decisions",[]):
            value={**unit,**row,"claim":row.get("claim","trained_mutant_population_adequacy"),
                   "unit":row.get("unit","trained_population_and_test_suite")}
            value.setdefault("decision_id",value.get("population_verdict_id",digest(value)))
            population_decisions.append(value)
        hom_relationships.extend({**unit,**r} for r in summary.get("higher_order_relationships",[]))
        for index,cost in enumerate(head.get("shared_asset_costs",[])):
            shared_costs.append({**unit,**cost,"cost_record_index":index,"add_to_parent_invocation_wall":False})
        raw_refs.append({"unit_id":unit["unit_id"],"commit_hash":digest(head),"event_count":len(head["events"]),"source_path":str(path)})
        attempt_path=path/"physical_attempts.json.gz"
        attempts=load_envelope(attempt_path) if attempt_path.exists() else []
        metric["physical_attempts"]=len(attempts)
        metric["interrupted_attempts"]=sum(a["status"]!="finished" for a in attempts)
        for prefix in (300,500):
            if len(attempts)>=prefix:
                prefixes.append(_unit_metrics(unit,store,episodes,prefix))
            else:
                prefixes.append({**unit,"prefix":prefix,"status":"not_reached","physical_attempts":len(attempts)})
        episode_fault_metadata={}
        for result in episodes:
            row={**unit,**{k:result.get(k) for k in ("episode_id","input_id","physical_index","role","policy_origin","return","failure","labels","oracle_eligible","common_eligible","common_endpoint_family","counterfactual_eligible","comparison_stratum","budget_scope","declared_execution_cap","process_error","execution_seconds","condition")}}
            row["historical_return50_failure"]=_legacy_failure(result)
            row["component_evidence"]=result.get("component_evidence",result.get("fault_evidence"))
            component=row["component_evidence"] or {};recipe=component.get("recipe",{})
            specificity={"mbrl_specific":recipe.get("mbrl_specific"),"fault_specificity":recipe.get("fault_specificity")}
            row.update(specificity);episode_fault_metadata[result["episode_id"]]=specificity
            if component:
                fault_activation.append({**unit,"episode_id":result["episode_id"],"input_id":result.get("input_id"),
                    **specificity,**{k:component.get(k) for k in ("fault_id","status","model_queries","component_reads","changed_queries","altered_hidden_consumptions_by_subsequent_model_queries","max_finite_abs_change")},
                    "recipe":recipe,"interpretation":"Internal activation is distinct from a verified paired behavioral consequence; a value head is shared with model-free methods"})
            row["trace_reference"]=str(path/"events")
            episodes_index.append(row)
            if result.get("common_eligible") and result.get("failure"):
                exact_sets.setdefault((unit["framework"],unit["condition"]),set()).add(result["input_id"])
            trace_key=(unit["framework"],unit["condition"])
            if trace_counts.get(trace_key,0)<2 and (result.get("failure") or result.get("process_error") or trace_counts.get(trace_key,0)==0):
                trace_samples.append(_compact_trace(unit,result,{"unit_path":str(path),"episode_id":result["episode_id"]}))
                trace_counts[trace_key]=trace_counts.get(trace_key,0)+1
        primary=[r for r in episodes if r.get("common_eligible")]
        grouped={}
        for result in primary:
            if not result.get("failure"):continue
            gid,definition=_behaviour_group(result)
            grouped.setdefault(gid,{**unit,"behavior_group_id":gid,"definition":definition,"count":0,"example_episode_ids":[]})
            grouped[gid]["count"]+=1
            if len(grouped[gid]["example_episode_ids"])<3:grouped[gid]["example_episode_ids"].append(result["episode_id"])
        behavior_groups.extend(grouped.values())
        label_union=sorted({l for r in episodes for l in r.get("labels",[])})
        for label_ in label_union:
            for origin,rows in (("common_primary",primary),("all_native_roles_descriptive",episodes)):
                n=sum(label_ in r.get("labels",[]) for r in rows)
                diversity.append({**unit,"label":label_,"population":origin,"count":n,"denominator":len(rows),"prevalence":n/len(rows) if rows else None,"multilabel_counts_overlap":True})
        for i in range(len(head["events"])):
            event=store.read(i)
            if event.get("record_type")=="decision":
                decision=event["decision"]
                alarm,truth=decision.get("native_alarm"),decision.get("truth")
                classification=None
                if isinstance(alarm,bool) and isinstance(truth,bool):
                    classification={ (True,True):"TP",(True,False):"FP",(False,True):"FN",(False,False):"TN"}[(alarm,truth)]
                decisions.append({**unit,**decision,"decision_id":decision.get("decision_id",digest(decision)),"confusion_class":classification})
        for invocation in head.get("invocations",[]):
            costs.append({**unit,"scope":"invocation_wall_including_child_costs","add_to_child_timers":False,**invocation})
        val_path=root/"validation_units"/unit["unit_id"]
        if (val_path/"commit.json.gz").exists() or (val_path/"commit.previous.json.gz").exists():
            vstore=_read_store(val_path,verify=verify);vhead=vstore.head
            for i in range(len(vhead["events"])):
                row=vstore.read(i)
                counterfactuals.append({**unit,**episode_fault_metadata.get(row.get("fault_episode_id"),{}),**{k:v for k,v in row.items() if k!="clean"},"clean_failure":row["clean"].get("failure"),"clean_return":row["clean"].get("return")})
                if row.get("induced_failure"):
                    fault_sets.setdefault(unit["framework"],set()).add(unit["condition"])
    # Truth annotations are read-only evidence. Annotations outside the selected
    # repetition export remain unapplied and visible, never silently attached.
    annotations_path=root/"independent_truth_annotations.json"
    annotations=read_json(annotations_path) if annotations_path.exists() else []
    if isinstance(annotations,dict):annotations=annotations.get("annotations",[])
    if not isinstance(annotations,list):raise IntegrityError("Independent truth annotations must be a list")
    all_decisions=decisions+population_decisions
    decision_ids={r["decision_id"] for r in all_decisions}
    known_evidence={(r.get("claim"),r.get("unit"),tuple(_evidence_ids(r))) for r in all_decisions}
    relevant=[];annotation_status=[]
    for annotation in annotations:
        if not isinstance(annotation,dict) or type(annotation.get("truth")) is not bool or not annotation.get("claim") or not annotation.get("unit"):
            raise IntegrityError("Every independent truth annotation needs boolean truth and exact claim/unit")
        present=annotation.get("decision_id") in decision_ids if annotation.get("decision_id") else (annotation.get("claim"),annotation.get("unit"),tuple(sorted(set(annotation.get("evidence_ids_exact",[]))))) in known_evidence
        if present:
            relevant.append(annotation)
            annotation_status.append({"decision_id":annotation.get("decision_id"),"evidence_ids_exact":annotation.get("evidence_ids_exact"),"status":"applied","reason":"exact claim/unit and evidence identity verified"})
        else:annotation_status.append({"decision_id":annotation.get("decision_id"),"status":"not_applied","reason":"not present in selected committed evidence; check selection and exact identity"})
    annotate_decisions(all_decisions,relevant)
    independent_decisions=deduplicate_native_decisions(all_decisions)
    triage=[{"decision_id":r["decision_id"],"evidence_ids_exact":_evidence_ids(r),"claim":r.get("claim"),"unit":r.get("unit"),
             "truth":None,"evidence_reference":"","adjudicator":"","rationale":"",
             "instruction":"Assign a boolean only after independent evidence establishes truth for this exact claim and unit"}
            for r in independent_decisions if type(r.get("truth")) is not bool]
    write_json(out/"manual_triage_template.json",triage)
    unique_training_costs=native_asset_costs(root)
    trace_samples=_bounded_trace_samples(trace_samples)
    aggregates=[]
    for framework,condition in sorted({(r["framework"],r["condition"]) for r in metrics}):
        for endpoint in ("failure_rate","historical_return50_failure_rate","distinct_failing_input_ids","distinct_behavioral_failure_groups","coarse_observation_coverage","action_coverage","execution_seconds","invocation_wall_seconds","seconds_per_task_failure_execution_only"):
            rows=[r for r in metrics if r["framework"]==framework and r["condition"]==condition and r["complete"]]
            values=[r.get(endpoint) for r in rows]
            aggregates.append({"framework":framework,"condition":condition,"endpoint":endpoint,**bootstrap_mean(values),"expected_n":10,"all_ten_valid":sum(_finite(v) for v in values)==10})
    pairs,omnibus=compare_runs(metrics,require_ten=True)
    efficiency,correlations=efficiency_analyses(metrics)
    overlaps=[]
    for a,b in itertools.combinations(sorted(exact_sets),2):
        if a[1]!=b[1]:continue
        x,y=exact_sets[a],exact_sets[b];union=x|y
        overlaps.append({"framework_a":a[0],"framework_b":b[0],"condition":a[1],"exact_input_intersection":len(x&y),"exact_input_union":len(union),"jaccard":len(x&y)/len(union) if union else None,"meaning":"configuration overlap; not distinct root faults"})
    fpr=[]
    keys={(r["framework"],r.get("claim"),r.get("unit")) for r in independent_decisions}
    for framework,claim,unit_ in keys:
        rs=[r for r in independent_decisions if (r["framework"],r.get("claim"),r.get("unit"))==(framework,claim,unit_)]
        fp=sum(r["confusion_class"]=="FP" for r in rs);tn=sum(r["confusion_class"]=="TN" for r in rs)
        fpr.append({"framework":framework,"claim":claim,"unit":unit_,"false_positives":fp,"verified_negative_denominator":fp+tn,"fpr":fp/(fp+tn) if fp+tn else None,"unknown_truth":sum(r["confusion_class"] is None for r in rs),"reason":None if fp+tn else "no independently verified negative truth for this same claim/unit"})
    mbrl=[]
    for framework,condition,rep,stratum in sorted({(r["framework"],r["condition"],r["tester_rep"],r.get("comparison_stratum","ordinary_task")) for r in counterfactuals}):
        rs=[r for r in counterfactuals if (r["framework"],r["condition"],r["tester_rep"],r.get("comparison_stratum","ordinary_task"))==(framework,condition,rep,stratum)]
        eligible=[r for r in rs if r.get("external_truth_eligible")]
        specificity={r.get("fault_specificity") for r in rs};specific={r.get("mbrl_specific") for r in rs}
        mbrl.append({"framework":framework,"condition":condition,"tester_rep":rep,"comparison_stratum":stratum,
            "fault_specificity":next(iter(specificity)) if len(specificity)==1 else None,
            "mbrl_specific":next(iter(specific)) if len(specific)==1 else None,
            "matched_cases":len(rs),"verified_pairs":len(eligible),"induced_failures":sum(bool(r.get("induced_failure")) for r in eligible),"inherited_failures":sum(bool(r.get("inherited_failure")) for r in eligible),"behaviour_changed":sum(bool(r.get("behaviour_changed")) for r in eligible),"unresolved_pairs":len(rs)-len(eligible),"scope":"study-added acting-time component/planner fault panel; specificity is recorded per intervention"})
    tables={"framework_run_coverage":coverage,"run_metrics":metrics,"run_aggregates":aggregates,
            "episode_index":episodes_index,"failure_diversity":diversity,"native_decisions":decisions,
            "native_alarm_validation":fpr,"matched_counterfactuals":counterfactuals,"mbrl_detection_by_run":mbrl,
            "cost_invocations":costs,"budget_prefixes":prefixes,"pairwise_statistics":pairs,
            "omnibus_statistics":omnibus,"failing_input_complementarity":overlaps,
            "native_population_decisions":population_decisions,"higher_order_relationships":hom_relationships,
            "native_population_statistics":population_multiplicity(population_decisions,coverage),
            "fault_activation":fault_activation,
            "independent_native_evidence":independent_decisions,"truth_annotation_status":annotation_status,
            "unique_native_learning_costs":unique_training_costs,"shared_asset_costs":shared_costs,
            "behavioral_failure_groups":behavior_groups,"efficiency_frontier_and_scalar":efficiency,
            "efficiency_correlations":correlations}
    for name,rows in tables.items():_write_table(out/(name+".csv"),rows)
    from .io import save_envelope
    save_envelope(out/"representative_traces.json.gz",trace_samples)
    write_json(out/"raw_evidence_references.json",raw_refs)
    write_json(out/"coverage_definitions.json",OBSERVATION_COVERAGE_DEFINITION)
    status={"subject":manifest.get("subject"),"study_fingerprint":manifest.get("study_fingerprint"),"repetitions":sorted(reps),
            "expected_units":len(expected),"recorded_units":sum(r["recorded"] for r in coverage),
            "completed_units":sum(r["complete"] for r in coverage),"all_requested_complete":bool(expected) and all(r["complete"] for r in coverage),
            "analysis_generated_at":time.time(),"read_only_evidence":True,"raw_verified":verify,
            "source_hash":file_hash(__file__),"native_population_verdicts_not_averaged":True,
            "no_APFD_without_matrix":True,"cross_task_friedman":"not run: only one subject in this export",
            "native_population_decisions_exported":len(population_decisions),"independent_native_evidence_units":len(independent_decisions),
            "unique_native_learning_assets":len(unique_training_costs),"new_native_learning_jobs":sum(r["new_learning_job"] for r in unique_training_costs),
            "representative_trace_count":len(trace_samples),"representative_trace_global_cap":36,"trace_field_maximum_sample_points":40,
            "architecture_comparison_limit":"MuZero and LunarLander remain confounded; matched component results are conditional mechanism evidence"}
    write_json(out/"analysis_manifest.json",status)
    _figures(out,metrics,diversity)
    report=f"# MuZero LunarLander review — {label}\n\n{status['completed_units']} of {status['expected_units']} planned units complete; {status['recorded_units']} started.\n\n"
    report+="## Interpretation\n\nThe first repetition is descriptive. Ten tester runs condition on the declared checkpoint and reusable assets; they are not ten independently trained agents. Task failures, low returns, time limits, process errors, native alarms and population verdicts remain separate. No-failure TTF is censored. APFD/APFDc are unavailable without a justified ordered test–fault matrix.\n\n"
    report+="The physical terminal oracle and the historical wrapped-return-below-50 oracle are exported separately. Actual 300 prefixes come from the 500-cap configuration. Do not merge these results numerically with the earlier five-run study until source, environment, reward scale, method adaptation and budgets have been reconciled.\n\n"
    report+="Native confusion counts require independent truth for the exact claim/unit. Component consequence counts require verified paired reset evidence. Missing truth is retained. Timing gaps are reported as observed lower bounds; child costs must not be added to enclosing wall times.\n\n"
    report+="Native population and higher-order verdicts are exported separately from episode/individual alarms. Reused native learning evidence is deduplicated while preserving its consumers. Independent truth can be supplied in independent_truth_annotations.json using the exported exact decision IDs and same claim/unit; manual_triage_template.json provides unresolved cases. Descriptive observation/action coverage and behavioral groups do not count root faults. Timing comparisons and efficiency frontiers require ten complete compatible runs on the same recorded hardware class; PID is excluded from that hardware identity.\n\n"
    report+="## Files\n\nSee framework_run_coverage.csv for precise per-method blockers and population-pending states, run_metrics.csv for repetition-level endpoints, mbrl_detection_by_run.csv for paired component consequences, and representative_traces.json.gz for spot-check evidence. Full immutable traces remain in the experiment folder.\n"
    (out/"REVIEW.md").write_text(report,"utf-8")
    zip_path=out/(f"MuZero_LunarLander_Diagnostics_{label}.zip")
    with zipfile.ZipFile(zip_path,"w",zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(out.iterdir()):
            if path.is_file() and path!=zip_path:archive.write(path,path.name)
    return {**status,"output_dir":str(out),"diagnostic_zip":str(zip_path),"tables":list(tables)}


def _figures(out,metrics,diversity):
    if not metrics:return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    palette_path=Path(__file__).resolve().parents[2]/"configs"/"visual_identity.json"
    palette=read_json(palette_path).get("FRAMEWORK_COLORS",{}) if palette_path.exists() else {}
    clean=[r for r in metrics if r["condition"]=="clean" and r["common_eligible_episodes"] and r["failure_rate"] is not None]
    if clean:
        labels=[fw for fw in FRAMEWORKS if any(r["framework"]==fw for r in clean)]
        means=[np.mean([r["failure_rate"] for r in clean if r["framework"]==fw]) for fw in labels]
        fig,ax=plt.subplots(figsize=(9,max(3,.4*len(labels))))
        ax.barh(labels,means,color=[palette.get(fw,"#777777") for fw in labels])
        ax.set(xlabel="Mean physical terminal failure rate across available tester runs",xlim=(0,1),title="MuZero–LunarLander · partial availability shown")
        ax.invert_yaxis();fig.tight_layout()
        for ext in ("png","svg","pdf"):fig.savefig(out/("failure_rates."+ext),dpi=160)
        plt.close(fig)
    selected=[r for r in diversity if r["population"]=="common_primary" and r["condition"]=="clean"]
    if selected:
        frame=pd.DataFrame(selected).pivot_table(index="framework",columns="label",values="prevalence",aggfunc="mean")
        fig,ax=plt.subplots(figsize=(max(8,.75*len(frame.columns)),max(3,.4*len(frame))))
        im=ax.imshow(frame.to_numpy(),vmin=0,vmax=1,cmap="Blues",aspect="auto")
        ax.set_xticks(range(len(frame.columns)),frame.columns,rotation=45,ha="right");ax.set_yticks(range(len(frame.index)),frame.index)
        ax.set_title("Multi-label outcome prevalence · overlapping labels")
        fig.colorbar(im,ax=ax,label="Prevalence");fig.tight_layout()
        for ext in ("png","svg","pdf"):fig.savefig(out/("failure_types."+ext),dpi=160)
        plt.close(fig)
