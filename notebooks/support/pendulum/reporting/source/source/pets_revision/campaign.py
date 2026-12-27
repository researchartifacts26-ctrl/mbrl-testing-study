"""Preflight, disposable profiling, bounded native scheduling and resumable runs."""
from __future__ import annotations
import copy
from dataclasses import asdict
from pathlib import Path
import time
import uuid
import numpy as np
import torch
from .config import StudyConfig,FRAMEWORKS,FAULTS,eligible_conditions,LEARNING_METHODS,NATIVE_DATA_METHODS
from .context import MethodContext
from .persistence import Heartbeat,CommitStore
from .planning import build_workload_plan,print_plan,source_identity,freeze_adaptations
from .subject import load_subject,selected_inventory
from .task import verify_environment_convention,physical_observation,rollout,ORACLE,TAXONOMY
from .training import TrainingManager
from .util import (atomic_json,read_json,now,digest,seed_from,plain,hardware,hash_file,
                   synchronize,PrerequisiteBlocked,EvidenceError,BudgetExhausted)


def registry():
    from .methods_guided import METHODS as guided
    from .methods_learning import METHODS as learning
    from .methods_fuzz import DISPATCH as fuzz
    result={**guided,**learning,**fuzz}
    if set(result)!=set(FRAMEWORKS):raise EvidenceError("Exactly eighteen executable framework dispatches are required")
    return result


def audit_root(config):return Path(config.project_root)/"artifacts"/"pets_pendulum"/config.study_id


def source_review(subject):
    obs=physical_observation([.7,.2]);seed=7411
    reference=copy.copy(subject);reference.backend="reference"
    action_r,diag_r=reference.plan(obs,np.random.RandomState(seed),diagnostics=True)
    action_b,diag_b=subject.plan(obs,np.random.RandomState(seed),diagnostics=True)
    checks={"candidate_draw_hashes_equal":all(a["candidate_sha256"]==b["candidate_sha256"] for a,b in zip(diag_r["iterations"],diag_b["iterations"])),
            "model_assignments_equal":all(a["used_member"]==b["used_member"] for a,b in zip(diag_r["iterations"],diag_b["iterations"])),
            "elite_hashes_equal":all(a["elite_indices_sha256"]==b["elite_indices_sha256"] for a,b in zip(diag_r["iterations"],diag_b["iterations"])),
            "action_equal":bool(np.array_equal(action_r,action_b)),
            "action_abs_difference":float(abs(action_r[0]-action_b[0])),"reference_action":action_r.tolist(),"selected_action":action_b.tolist(),
            "scope":"one_actual_checkpoint_planning_case; full episode behaviour checked separately"}
    if not all(checks[k] for k in ["candidate_draw_hashes_equal","model_assignments_equal","elite_hashes_equal","action_equal"]):
        raise PrerequisiteBlocked("Batched controller failed actual-checkpoint semantic preservation; select the historical reference backend before production",
                                  category="optimization_semantics",details=checks)
    return checks


def preflight(config):
    config.validate();out=audit_root(config)/"preflight";out.mkdir(parents=True,exist_ok=True)
    sid,_=source_identity();status={"mode":"preflight","source_id":sid,"started_at":now(),"production_executed":False,
        "source_modified":False,"inventory":selected_inventory(config.source_dir)}
    with Heartbeat(Path(config.local_work_root)/"status.json",{"task":"pets_pendulum","mode":"preflight"},
                   config.heartbeat_seconds,durable_path=out/"status.json") as hb:
        try:
            t=time.perf_counter();subject,manifest=load_subject(config,heartbeat=hb)
            synchronize(subject.device);status["cold_import_seconds"]=time.perf_counter()-t
            freeze_adaptations(config,subject)
            status.update(subject=manifest,subject_id=subject.subject_id,controller_verification=source_review(subject),
                          environment_verification=verify_environment_convention())
            if not status["environment_verification"]["matches_pretransition"]:raise EvidenceError("Installed simulator reward convention failed")
            # Preflight only observes internal intervention reads at one fixed input.
            exposure={}
            for condition in config.conditions:
                fault=subject.clone(FAULTS[condition]);action,diag=fault.plan(physical_observation([.7,.2]),np.random.RandomState(7411),diagnostics=True)
                exposure[condition]={"action":action.tolist(),"diagnostics":diag,"external_truth":"not_yet_validated"}
            status.update(status="ready_for_profile",inference_restored=True,internal_exposure_probe=exposure)
            plan=build_workload_plan(config,subject)
        except PrerequisiteBlocked as e:
            status.update(status="blocked",category=e.category,reason=str(e),details=e.details,inference_restored=False)
            plan=build_workload_plan(config,None)
        except Exception as e:
            status.update(status="error",category="preflight_verification_error",exception=type(e).__name__,
                          reason=str(e),inference_restored=False)
            plan=build_workload_plan(config,None)
        atomic_json(out/"preflight_report.json",status);atomic_json(out/"workload_plan.json",plan)
        atomic_json(out/"resolved_config.json",asdict(config));print_plan(plan)
        print(f"Preflight status: {status['status']}\nReport: {out/'preflight_report.json'}",flush=True)
    return status


def profile(config):
    config.validate();out=audit_root(config)/"profiles";out.mkdir(parents=True,exist_ok=True)
    sid,_=source_identity();profile_id=digest([config.study_id,sid,now(),uuid.uuid4().hex])
    directory=out/profile_id
    with Heartbeat(Path(config.local_work_root)/"status.json",{"task":"pets_pendulum","mode":"profile"},
                   config.heartbeat_seconds,durable_path=directory/"status.json") as hb:
        t0=time.perf_counter();subject,manifest=load_subject(config,heartbeat=hb);synchronize(subject.device)
        import_time=time.perf_counter()-t0;freeze_adaptations(config,subject)
        check=source_review(subject)
        print("Disposable profile budget: 2 full 200-step episodes (historical + updated clone), 2 dynamics updates per ensemble member, 8 DDPM fitter updates. None are production observations.",flush=True)
        ident={"kind":"disposable_profile","profile_id":profile_id,"source_id":sid,"subject_id":subject.subject_id}
        store=CommitStore(directory/"evidence",ident,owner=f"worker_{config.worker_id}")
        start={"theta":.35,"omega":.15,"env_seed":61001,"planner_seed":61002,"elapsed_steps":0}
        hb.update(phase="profile_clean_episode")
        clean=rollout(subject,start,heartbeat=hb,metadata={"primary_task_eligible":False})
        if clean["process_error"]:raise EvidenceError(f"Profile episode failed: {clean['process_error']}")
        cloned=subject.clone(learning=True);x=np.concatenate([clean["observations"][:-1],clean["actions"]],axis=1)
        y=clean["observations"][1:]-clean["observations"][:-1]
        x=torch.as_tensor(x,dtype=cloned.dtype,device=cloned.device);y=torch.as_tensor(y,dtype=cloned.dtype,device=cloned.device)
        if cloned.normalization.get("kind")=="standard":
            norm=cloned.normalization
            x=(x-torch.as_tensor(norm["input_mean"],dtype=x.dtype,device=x.device))/torch.as_tensor(norm["input_std"],dtype=x.dtype,device=x.device)
            y=(y-torch.as_tensor(norm["target_mean"],dtype=y.dtype,device=y.device))/torch.as_tensor(norm["target_std"],dtype=y.dtype,device=y.device)
        before=[p.detach().clone() for p in subject.model.parameters()]
        synchronize(cloned.device);t=time.perf_counter();updates=0
        for member in cloned.model.models:
            opt=torch.optim.Adam(member.parameters(),lr=1e-3)
            for _ in range(2):
                opt.zero_grad(set_to_none=True);loss=torch.nn.functional.mse_loss(member(x[:64]),y[:64]);loss.backward();opt.step();updates+=1
                hb.update(phase="profile_disposable_continuation",update=updates)
        synchronize(cloned.device);update_time=time.perf_counter()-t
        cloned.checkpoint_hash=digest(["disposable_profile",profile_id]);cloned.origin="disposable_profile_clone";cloned.refresh_identity()
        updated=rollout(cloned,start,heartbeat=hb,metadata={"primary_task_eligible":False})
        if updated["process_error"]:raise EvidenceError(f"Profile clone episode failed: {updated['process_error']}")
        if not all(torch.equal(a,b) for a,b in zip(before,subject.model.parameters())):raise EvidenceError("Disposable probe modified baseline")
        from .fuzz_math import DiffusionGenerator
        hb.update(phase="profile_DDPM_fitting")
        fit=DiffusionGenerator(seed=61003,steps=50,widths=(256,512,256),learning_rate=1e-3)
        data=np.random.default_rng(61004).uniform(-1,1,(1000,2));t=time.perf_counter()
        for update in range(8):fit.pretrain_step(data,64);hb.update(update=update+1)
        fit_time=time.perf_counter()-t
        tracebytes=0
        for name,result in [("clean",clean),("clone",updated)]:
            pointer=store.save_trace(result,name)
            public={k:v for k,v in result.items() if k not in {"observations","observed_observations","physical_states","actions","proposed_actions","rewards","base_rewards"}}
            public.update(record_type="profile_episode",name=name,trace=pointer,production_eligible=False)
            store.append(public);tracebytes+=pointer["bytes"]+len(__import__("gzip").compress(__import__("json").dumps(plain(public)).encode()))
        report={"profile_id":profile_id,"source_id":sid,"subject_id":subject.subject_id,"scientific_config_id":config.scientific_id,
                "status":"complete","production_observations":0,"selected_checkpoint_verified":True,
                "actual_historical_checkpoint_verified":bool(manifest["historical_hash_matches"]),
                "disposable_clone":True,"baseline_unchanged":True,"hardware":hardware(),"controller_verification":check,
                "declared_budget":{"full_episodes":2,"steps_per_episode":200,"dynamics_updates_per_member":2,"DDPM_updates":8},
                "measurements":{"cold_import_seconds":import_time,"clean_episode_seconds":clean["wall_seconds"],
                    "continued_episode_seconds":updated["wall_seconds"],"dynamics_update_seconds":update_time/updates,
                    "dynamics_updates_measured":updates,"environment_step_seconds":clean["exclusive_costs"]["environment_interaction"]/200,
                    "DDPM_update_seconds":fit_time/8,"episode_evidence_bytes":int(tracebytes/2)},
                "not_measured":["full_native_learning_job","all_framework_fits","population_filtering","recovery_overhead","campaign_makespan"],
                "data_usage":"Only bounded development-cost probes; never used as held-out production or fault-validation outcomes",
                "complete_at":now()}
        atomic_json(directory/"profile_report.json",report)
        atomic_json(out/"latest_profile.json",report)
        plan=build_workload_plan(config,subject,report);atomic_json(directory/"workload_plan.json",plan)
        atomic_json(audit_root(config)/"profiled_workload_plan.json",plan);print_plan(plan)
        print("Profile saved. Review profiled_workload_plan.json before selecting validate_first.",flush=True)
    return report


def expected_jobs(config):
    from .methods_learning import DEFAULTS
    jobs=[]
    for name in config.frameworks:
        if name in LEARNING_METHODS or name in NATIVE_DATA_METHODS:
            blocks=([config.first_training_block] if config.mode=="validate_first" else list(config.native_blocks))
            if name=="AlphaTest":blocks=[1]
            if name=="F-Oracle":blocks=list(range(1,int(config.method_settings.get(name,{}).get("native_blocks",DEFAULTS[name]["native_blocks"]))+1))
            for b in blocks:
                jobs.append({"framework":name,"condition":"clean","tester_rep":None,"training_block":b,"stage":"native_block"})
        else:
            reps=[config.first_rep] if config.mode=="validate_first" else list(config.tester_repetitions)
            for condition in eligible_conditions(name,config.conditions):
                for rep in reps:jobs.append({"framework":name,"condition":condition,"tester_rep":rep,"training_block":None,"stage":"testing"})
    if config.mode=="continue_campaign":
        for name in ["RLMutation","μPRL"]:
            if name in config.frameworks:jobs.append({"framework":name,"condition":"clean","tester_rep":None,"training_block":None,"stage":"native_population"})
    # Prepare shared originals before transfer consumers; native population stays last.
    priority={"RLMutation":0,"μPRL":1,"F-Oracle":2,"AlphaTest":3}
    return sorted(jobs,key=lambda j:(j["stage"]=="native_population",0 if j["framework"]=="RLMutation" and j["training_block"]==1 else 1,
                                    j["tester_rep"] or 0,priority.get(j["framework"],10),FRAMEWORKS.index(j["framework"]),j["condition"]))


def job_id(job):return digest(job)


def _job_identity(config,job,subject,source_id):
    return {"study_id":config.study_id,"scientific_config_id":config.scientific_id,"source_id":source_id,
            "subject_id":subject.subject_id,"controller_id":subject.controller_id,"model_id":subject.model_id,
            "fault_instance_id":digest(FAULTS[job["condition"]]),"oracle_id":ORACLE["id"],"taxonomy_id":TAXONOMY["id"],**job}


def _read_population_rows(root,framework):
    rows=[]
    idx=Path(root)/"progress.json"
    if not idx.exists():return rows
    for entry in read_json(idx).get("jobs",{}).values():
        if entry["job"]["framework"]!=framework or entry["job"]["stage"]!="native_block":continue
        rows.append(entry.get("result",{}))
    return rows


def assert_control_catalogue(catalogue, *, expected_conditions=None):
    """Require matched, unchanged controls before accepting a validation panel.

    A control can legitimately fail the task. It must reproduce that baseline
    failure, return and draw stream without an intervention or behavioural change.
    This gate checks both fresh and cached catalogues; it never repairs evidence.
    """
    violations=[]

    def reject(condition,reason,case=None):
        row={"condition":condition,"reason":reason}
        if case is not None:row["input_id"]=case.get("input_id")
        violations.append(row)

    if not isinstance(catalogue,dict):
        reject("catalogue","expected a condition mapping")
        catalogue={}
    for condition in dict.fromkeys(["clean",*(expected_conditions or ())]):
        if condition not in catalogue:reject(condition,"required validation condition is missing")
    clean_cases=catalogue.get("clean",{}).get("cases",[]) if isinstance(catalogue.get("clean",{}),dict) else []
    if not isinstance(clean_cases,list):clean_cases=[]
    clean_by_input={r.get("input_id"):r for r in clean_cases if isinstance(r,dict) and isinstance(r.get("input_id"),str)}
    clean_ids=[r.get("input_id") for r in clean_cases if isinstance(r,dict)]
    for condition in ("clean","sham"):
        if condition not in catalogue:continue
        entry=catalogue[condition]
        cases=entry.get("cases") if isinstance(entry,dict) else None
        if not isinstance(cases,list) or not cases:
            reject(condition,"control cases must be a nonempty list")
            continue
        ids=[r.get("input_id") for r in cases if isinstance(r,dict)]
        if (len(ids)!=len(cases) or any(not isinstance(i,str) or not i for i in ids)
                or len(set(i for i in ids if isinstance(i,str)))!=len(ids)):
            reject(condition,"control input IDs must be present and unique")
        if condition=="sham" and ids!=clean_ids:
            reject(condition,"sham inputs must match the ordered clean inputs")
        for case in cases:
            if not isinstance(case,dict):continue
            for field,wanted in (("behaviour_changed",False),("internal_changed",False),
                                 ("draw_consumption_verified_matched",True),("induced_failure",False)):
                if case.get(field) is not wanted:reject(condition,f"{field} must be {wanted}",case)
            clean_failure=case.get("clean_failure");fault_failure=case.get("fault_failure")
            if type(clean_failure) is not bool or type(fault_failure) is not bool or clean_failure!=fault_failure:
                reject(condition,"control failure labels must be boolean and equal",case)
            if type(clean_failure) is bool and case.get("inherited_failure") is not clean_failure:
                reject(condition,"inherited failure must equal the baseline failure",case)
            clean_return=case.get("clean_return");fault_return=case.get("fault_return")
            try:
                equal_return=bool(np.isfinite(clean_return) and np.isfinite(fault_return) and clean_return==fault_return)
            except (TypeError,ValueError):equal_return=False
            if not equal_return:reject(condition,"control returns must be finite and exactly equal",case)
            if condition=="clean" and (not case.get("clean_episode_id") or case.get("clean_episode_id")!=case.get("fault_episode_id")):
                reject(condition,"clean self-comparison must identify the same saved episode",case)
            if condition=="sham":
                input_id=case.get("input_id")
                baseline=clean_by_input.get(input_id) if isinstance(input_id,str) else None
                if baseline is None or any(case.get(k)!=baseline.get(k) for k in ("clean_episode_id","clean_return","clean_failure")):
                    reject(condition,"sham must reference the corresponding saved clean baseline",case)
    if violations:
        raise PrerequisiteBlocked(
            f"Independent validation controls failed ({len(violations)} issue(s)); inspect the saved catalogue before starting native learning or testers",
            category="control_validation_mismatch",details={"violations":violations})


def validate_fault_panel(config,subject,source_id,hb):
    validation_root=config.result_root/"independent_validation"
    cached=validation_root/"fault_catalogue.json";cache_manifest=validation_root/"catalogue_manifest.json"
    if cached.exists() and cache_manifest.exists():
        m=read_json(cache_manifest)
        if m["source_id"]!=source_id or m["scientific_config_id"]!=config.scientific_id or hash_file(cached)!=m["sha256"]:
            raise EvidenceError("Independent fault-validation cache identity/hash conflict")
        results=read_json(cached)
        assert_control_catalogue(results,expected_conditions=config.conditions)
        hb.update(phase="independent_validation_reused",reused=True)
        return results
    starts=[];rng=np.random.default_rng(seed_from(config.seed,"independent_fault_panel"))
    for _ in range(config.validation_starts):
        starts.append({"theta":float(rng.uniform(-np.pi,np.pi)),"omega":float(rng.uniform(-1,1)),
                       "env_seed":int(rng.integers(2**31-1)),"planner_seed":int(rng.integers(2**31-1)),"elapsed_steps":0})
    by_condition={};results={}
    for condition in dict.fromkeys(["clean",*config.conditions]):
        active=subject.clone(FAULTS[condition]);identity={"kind":"independent_fault_validation","condition":condition,
            "source_id":source_id,"subject_id":active.subject_id,"scientific_config_id":config.scientific_id,
            "dataset_split_id":"validation_fixed_before_framework_outcomes"}
        ctx=MethodContext(config,"panel_validation",condition,0,active,subject,validation_root/condition,
                          identity=identity,heartbeat=hb)
        rows=[]
        for i,start in enumerate(starts):
            rows.append(ctx.execute(start,key=f"validation/{i}",role="independent_validation",budget_scope="validation",
                metadata={"dataset_split_id":"validation_fixed_before_framework_outcomes","primary_task_eligible":False}))
        ctx.finish({"validation_cases":len(rows)});by_condition[condition]=rows
    for condition,rows in by_condition.items():
        cells=[]
        for clean,fault in zip(by_condition["clean"],rows):
            same_shape=clean["actions"].shape==fault["actions"].shape
            behavioural=not same_shape or not np.allclose(clean["actions"],fault["actions"],atol=1e-6,rtol=0)
            active=fault["activation"]["component_read"]
            changed=fault["activation"]["changed_internal"]
            status="behavioural" if behavioural else ("masked" if changed else ("numerically_ineffective_or_noop" if active else "inactive"))
            matched=clean["planner_rng_after"]==fault["planner_rng_after"] and clean["environment_rng_after"]==fault["environment_rng_after"]
            cells.append({"input_id":clean["input_id"],"clean_episode_id":clean["episode_id"],"fault_episode_id":fault["episode_id"],
                "clean_failure":clean["failure"],"fault_failure":fault["failure"],"induced_failure":bool(fault["failure"] and not clean["failure"]),
                "inherited_failure":bool(fault["failure"] and clean["failure"]),"behaviour_changed":behavioural,
                "internal_changed":changed,"status":status,"clean_return":clean["task_return"],"fault_return":fault["task_return"],
                "comparison_unit":"fixed_input_and_corresponding_draw_stream", "same_integer_seeds_alone_used_as_truth":False})
            cells[-1]["draw_consumption_verified_matched"]=matched
            if not matched:
                cells[-1].update(status="unresolved_matching",induced_failure=None,inherited_failure=None)
        results[condition]={"fault_instance_id":digest(FAULTS[condition]),"recipe":FAULTS[condition],"cases":cells,
            "behavioural_cases":sum(c["behaviour_changed"] for c in cells),"induced_failures":sum(c["induced_failure"] is True for c in cells),
            "inherited_failures":sum(c["inherited_failure"] is True for c in cells),"unsuccessful_injections_retained":True}
    try:
        assert_control_catalogue(results,expected_conditions=config.conditions)
    except PrerequisiteBlocked as exc:
        failed=validation_root/f"fault_catalogue_failed_{uuid.uuid4().hex}.json"
        atomic_json(failed,results)
        exc.details["failed_catalogue"]=str(failed)
        atomic_json(failed.with_name(failed.stem+"_report.json"),
                    {"category":exc.category,"reason":str(exc),"details":exc.details,"at":now()})
        print(f"Control validation blocked further execution. Evidence retained: {failed}",flush=True)
        raise
    atomic_json(cached,results);atomic_json(cache_manifest,{"source_id":source_id,"scientific_config_id":config.scientific_id,"sha256":hash_file(cached)})
    return results


def _counterfactual_sample(config,ctx,subject,source_id,hb):
    if ctx.condition in {"clean","sham"} or ctx.identity.get("stage")!="testing":return None
    episodes=[r for r in ctx.store.records() if r.get("record_type")=="episode" and r.get("primary_endpoint_eligible")
              and r.get("subject_id")==ctx.subject.subject_id and r.get("failure") is not None]
    # A predeclared early-execution sample avoids choosing only successful injections.
    selected=episodes[:config.counterfactual_per_unit]
    ident={"kind":"framework_counterfactual_validation","source_id":source_id,"parent_unit":ctx.store.identity_hash,
           "dataset_split_id":"independent_reexecution_of_prespecified_first_cases",
           "comparison_protocol":"primary_request_and_actual_draw_consumption_v2"}
    validation=MethodContext(config,ctx.framework,ctx.condition,ctx.rep,subject,subject,ctx.root/"counterfactual_validation",
                              identity=ident,heartbeat=hb)
    replay_fields=("action_prefix","env_options","state_overrides","planner_options","hook_spec")
    request_fields={"key","subject_id","start","role","metadata","budget_scope","scope_index",*replay_fields}

    def same(a,b):
        return digest(a)==digest(b)

    def complete_task(row):
        value=row.get("task_return")
        return (row.get("oracle_eligible") is True and row.get("oracle_id")==ORACLE["id"]
                and row.get("steps")==ORACLE["horizon"] and row.get("start",{}).get("elapsed_steps")==0
                and row.get("process_error") is None and isinstance(row.get("failure"),bool)
                and isinstance(value,(int,float)) and np.isfinite(value)
                and row["failure"]==(value<=ORACLE["threshold"]))

    def draw_layout(row):
        # CEM resets mean/std at each action. Its first candidate matrix therefore
        # verifies the corresponding Gaussian draws even after physical states
        # diverge. Later matrices may differ because the fault changes elites;
        # compare their draw counts/positions and sampled (not forced) members.
        steps=row.get("planner_diagnostics")
        if not isinstance(steps,list) or len(steps)!=ORACLE["horizon"]:return None
        layout=[]
        for step in steps:
            iterations=step.get("iterations")
            if not isinstance(iterations,list) or len(iterations)!=subject.cfg.num_iters:return None
            members=[]
            for i,item in enumerate(iterations):
                member=item.get("sampled_member")
                if item.get("iteration")!=i or not isinstance(member,int) or not 0<=member<subject.cfg.ensemble_size:return None
                members.append(member)
            first=iterations[0].get("candidate_sha256") if iterations else None
            if not isinstance(first,str) or len(first)!=64:return None
            layout.append([first,members])
        return layout

    output=[]
    for i,fault in enumerate(selected):
        row={"fault_episode_id":fault["episode_id"],"clean_episode_id":None,"input_id":fault["input_id"],
             "fault_failure":fault["failure"],"clean_failure":None,"fault_return":fault.get("task_return"),"clean_return":None,
             "induced_failure":None,"inherited_failure":None,"behaviour_changed":None,"observed_action_difference":None,
             "status":"unresolved_matching","primary_request_verified":False,"request_replay_verified":False,
             "draw_consumption_verified_matched":False,"same_integer_seeds_alone_used_as_truth":False,
             "truth_scope":"unresolved; no induced/inherited task truth assigned","matching_reasons":[]}
        reasons=row["matching_reasons"]
        req=fault.get("request")
        if not isinstance(req,dict) or not request_fields.issubset(req) or set(req)-request_fields:
            reasons.append("incomplete_or_unrecognized_execution_request")
        else:
            if req["subject_id"]!=ctx.subject.subject_id or not same(req["start"],fault["start"]):
                reasons.append("fault_request_subject_or_start_mismatch")
            # A declared primary flag does not certify an intervention actor.
            # Mirroring the Gaussian draw tape retains the stochastic policy and
            # must be replayed. Reward programs, action grids, hooks, prefixes,
            # physical overrides and changed environments are different actors.
            if any(req.get(k) for k in ("action_prefix","env_options","state_overrides")) or req.get("hook_spec") is not None:
                reasons.append("request_intervention_is_not_primary_actor")
            planner=req.get("planner_options")
            if planner is not None and (not isinstance(planner,dict) or set(planner)-{"rng_mirror"}):
                reasons.append("planner_request_is_not_primary_controller")
            metadata=req.get("metadata")
            if not isinstance(metadata,dict) or not metadata.get("primary_task_eligible",True) or not metadata.get("common_endpoint_eligible",True):
                reasons.append("request_metadata_excludes_primary_endpoint")
        if not complete_task(fault):reasons.append("fault_full_task_oracle_not_verified")
        if (subject.subject_id!=ctx.clean_subject.subject_id or subject.condition.get("kind")!="clean"
                or not same(asdict(subject.cfg),asdict(ctx.subject.cfg))):
            reasons.append("clean_reference_or_planner_configuration_mismatch")
        if reasons:
            output.append(row);continue
        row["primary_request_verified"]=True
        replay={k:copy.deepcopy(req[k]) for k in replay_fields}
        clean=validation.execute(copy.deepcopy(req["start"]),key=f"counterfactual/{fault['episode_id']}",role="counterfactual_validation",
            subject=subject,budget_scope="validation",**replay,
            metadata={**copy.deepcopy(req["metadata"]),"primary_task_eligible":False,"common_endpoint_eligible":False,
                      "matched_fault_episode_id":fault["episode_id"],"source_request_id":fault.get("request_id")})
        row.update(clean_episode_id=clean["episode_id"],clean_failure=clean.get("failure"),clean_return=clean.get("task_return"))
        clean_req=clean.get("request",{})
        replay_ok=(clean.get("subject_id")==subject.subject_id and clean.get("input_id")==fault["input_id"]
                   and same(clean.get("start"),req["start"])
                   and all(k in clean_req and same(clean_req[k],req[k]) for k in replay_fields))
        row["request_replay_verified"]=replay_ok
        if not replay_ok:reasons.append("clean_execution_request_replay_mismatch")
        if not complete_task(clean):reasons.append("clean_full_task_oracle_not_verified")
        traces=ctx.store.read_trace(fault)
        if not np.array_equal(np.asarray(traces["physical_states"])[0],np.asarray(clean["physical_states"])[0]):
            reasons.append("initial_physical_state_mismatch")
        draws_ok=True
        for field in ("planner_rng_before","planner_rng_after","environment_rng_before","environment_rng_after"):
            if fault.get(field) is None or clean.get(field) is None:
                draws_ok=False;reasons.append("missing_"+field)
            elif not same(fault[field],clean[field]):
                draws_ok=False;reasons.append(field+"_mismatch")
        fault_layout,clean_layout=draw_layout(fault),draw_layout(clean)
        if fault_layout is None or clean_layout is None:
            draws_ok=False;reasons.append("missing_corresponding_planner_draw_layout")
        elif not same(fault_layout,clean_layout):
            draws_ok=False;reasons.append("corresponding_planner_draw_layout_mismatch")
        row["draw_consumption_verified_matched"]=draws_ok
        actions=np.asarray(traces["actions"])
        changed=actions.shape!=clean["actions"].shape or not np.allclose(actions,clean["actions"],atol=1e-6,rtol=0)
        row["observed_action_difference"]=changed
        if not reasons:
            row.update(status="matched",induced_failure=bool(fault["failure"] and not clean["failure"]),
                       inherited_failure=bool(fault["failure"] and clean["failure"]),behaviour_changed=changed,
                       truth_scope="this verified matched full-episode task outcome only")
        output.append(row)
    validation.finish({"matched_cases":output});atomic_json(ctx.root/"counterfactual_summary.json",output);return output


def run(config):
    config.validate()
    if config.mode=="preflight":return preflight(config)
    if config.mode=="profile":return profile(config)
    if config.mode=="analyze_only":
        from .analysis import analyze
        return analyze(config.result_root,config.report_root,repetitions=config.tester_repetitions)
    merge_marker=config.result_root/"merge_manifest.json"
    if merge_marker.exists():
        merged=read_json(merge_marker)
        if (not isinstance(merged,dict) or merged.get("schema")!="pets_completed_export_merge_v1" or
                merged.get("status")!="complete" or merged.get("mode")!="resume" or
                merged.get("continuation_allowed") is not True):
            raise EvidenceError("This is an analysis-only merged archive. Continue each source campaign in its original tree, or perform a verified resume import with all required native assets.")
    sid,sourcefiles=source_identity();root=config.result_root;root.mkdir(parents=True,exist_ok=True)
    with Heartbeat(Path(config.local_work_root)/"status.json",{"task":"pets_pendulum","mode":config.mode,
                   "worker_id":config.worker_id},config.heartbeat_seconds,durable_path=root/f"status_worker_{config.worker_id}.json") as hb:
        subject,subject_manifest=load_subject(config,heartbeat=hb);freeze_adaptations(config,subject)
        subject_manifest={k:v for k,v in subject_manifest.items() if k not in {"import_reused"}}
        profilepath=audit_root(config)/"profiles/latest_profile.json"
        prof=read_json(profilepath) if profilepath.exists() else None
        if prof and (prof["subject_id"]!=subject.subject_id or prof["source_id"]!=sid or prof["scientific_config_id"]!=config.scientific_id):
            raise EvidenceError("Saved profile belongs to different code, subject or scientific settings")
        if prof and prof["hardware"]["hardware_id"]!=hardware()["hardware_id"] and not config.development:
            raise PrerequisiteBlocked("Hardware or package runtime changed; rerun the bounded profile for valid cost estimates before continuing",category="profile_hardware_mismatch")
        plan=build_workload_plan(config,subject,prof);print_plan(plan)
        atomic_json(audit_root(config)/f"workload_{config.mode}_worker_{config.worker_id}.json",plan)
        if config.require_profile_for_learning and prof is None and not config.development:
            raise PrerequisiteBlocked("The restored subject has no compatible bounded profile. Run MODE='profile' before long execution.",category="unmeasured_workload")
        frozen={"schema":"pets_study_v3","study_id":config.study_id,"source_id":sid,"source_files":sourcefiles,
                "scientific_config":config.scientific(),"scientific_config_id":config.scientific_id,
                "historical_subject":subject_manifest,"subject_id":subject.subject_id,"oracle":ORACLE,"taxonomy":TAXONOMY,
                "environment_implementation":{"gymnasium_version":__import__("importlib.metadata",fromlist=["version"]).version("gymnasium"),
                    "environment":"Pendulum-v1","horizon":200},
                "worker_count":config.worker_count,"training_worker_id":config.training_worker_id,
                "fixed_frameworks":FRAMEWORKS,"faults":FAULTS}
        manifest_path=root/"manifest.json"
        if manifest_path.exists():
            previous=read_json(manifest_path)
            if digest(previous)!=digest(frozen):raise EvidenceError("Incompatible production resume or worker partition; prior evidence retained")
        else:atomic_json(manifest_path,frozen)
        manager=TrainingManager(config,subject,sid,hb,prof)
        jobs=expected_jobs(config)
        # The full target inventory is preserved even when validate_first selects one block.
        full=copy.deepcopy(config);full.mode="continue_campaign";full.tester_repetitions=tuple(range(1,11));full.native_blocks=tuple(range(1,11))
        expected_path=root/"expected_units.json"
        existing_expected=read_json(expected_path) if expected_path.exists() else []
        expected_union={job_id(j):j for j in existing_expected}
        expected_union.update({job_id(j):j for j in expected_jobs(full)})
        atomic_json(expected_path,list(expected_union.values()))
        progress_path=root/f"progress_worker_{config.worker_id}.json"
        progress=read_json(progress_path) if progress_path.exists() else {"study_id":config.study_id,"jobs":{},"source_id":sid}
        if config.worker_count==1:progress_path=root/"progress.json";progress=read_json(progress_path) if progress_path.exists() else progress
        if "validation" in config.stages and config.worker_id==config.training_worker_id:
            validate_fault_panel(config,subject,sid,hb)
        methods=registry()
        for job in jobs:
            jid=job_id(job)
            native=job["stage"]!="testing"
            if native:
                if config.worker_id!=config.training_worker_id:continue
            elif int(jid[:16],16)%config.worker_count!=config.worker_id:continue
            if job["stage"]=="native_population" and "native_population" not in config.stages:continue
            if job["stage"]=="testing" and "testing" not in config.stages:continue
            if job["stage"]=="native_block" and "preparation" not in config.stages:continue
            old=progress["jobs"].get(jid)
            if old and (old["status"] in {"complete","scientific_precondition_ineligible","methodologically_ineligible","operator_ineligible","ineligible","no_eligible_nontrivial_killable_mutants"} or old["status"].startswith("inconclusive") or (old["status"]=="pending_population" and job["stage"]=="native_block")):
                continue
            active=subject.clone(FAULTS[job["condition"]])
            ident=_job_identity(config,job,active,sid);rep=job["tester_rep"] or job["training_block"] or 1
            ctx=MethodContext(config,job["framework"],job["condition"],rep,active,subject,root/"units"/jid,
                identity=ident,heartbeat=hb,training_manager=manager,training_block=job["training_block"],population_phase=job["stage"]=="native_population")
            if job["stage"]=="native_population":
                ctx.population_records=[e.get("result",{}) for e in progress["jobs"].values()
                    if e["job"]["framework"]==job["framework"] and e["job"]["stage"]=="native_block"]
                ctx.prior_native_results=ctx.population_records
            try:
                with ctx.cost_scope("tester_execution"):
                    result=methods[job["framework"]](ctx)
                rawstatus=str(result.get("status","complete"))
                status="complete" if rawstatus in {"complete","completed","finished"} else rawstatus
                if "pending" in rawstatus and "population" in rawstatus:status="pending_population"
                ctx.finish(result,status)
                if "validation" in config.stages:_counterfactual_sample(config,ctx,subject,sid,hb)
            except (PrerequisiteBlocked,BudgetExhausted) as exc:
                status="blocked" if isinstance(exc,PrerequisiteBlocked) else "resource_limited"
                result={"status":status,"reason":str(exc),"category":getattr(exc,"category","resource_budget"),"details":getattr(exc,"details",{})}
                ctx.finish(result,status)
            except Exception as exc:
                result={"status":"process_error","exception":type(exc).__name__,"reason":str(exc)};status="process_error"
                ctx.finish(result,status)
                progress["jobs"][jid]={"job":job,"status":status,"result":result,"path":str(ctx.root),"last_commit":ctx.store.index["last_hash"]}
                atomic_json(progress_path,progress)
                raise
            progress["jobs"][jid]={"job":job,"status":status,"result":result,"path":str(ctx.root),"last_commit":ctx.store.index["last_hash"]}
            progress.update(updated_at=now(),last_job=jid);atomic_json(progress_path,progress)
            print(f"Committed {job['framework']} {job['condition']} rep={job['tester_rep']} block={job['training_block']}: {status}",flush=True)
        if "review" in config.stages:
            from .analysis import analyze
            report=analyze(root,config.report_root,repetitions=[config.first_rep] if config.mode=="validate_first" else config.tester_repetitions)
        else:report={"progress":str(progress_path)}
        if config.mode=="validate_first":
            print(f"First validation saved. To continue: keep STUDY_ID='{config.study_id}' and all scientific settings unchanged; set MODE='continue_campaign', REPETITIONS=list(range(1,11)), then rerun the configuration and execution cells. Pending native populations/frontier work remain explicit.",flush=True)
    return report


def progress_snapshot(config):
    root=config.result_root
    files=[root/"progress.json",*sorted(root.glob("progress_worker_*.json")),*sorted(root.glob("status_worker_*.json"))]
    return {str(p.name):read_json(p) for p in files if p.exists()}
