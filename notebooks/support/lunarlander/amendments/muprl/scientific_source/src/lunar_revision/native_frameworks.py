"""Native learning/statistical assays with explicit, different inference units.

All expensive learning is content-addressed and prepared once per scientific
identity. Population decisions remain pending until independent training blocks
exist. Runtime component interventions are not cross-multiplied into learning.
"""
from __future__ import annotations

from copy import deepcopy
from itertools import combinations
import json
from pathlib import Path
import numpy as np

from .native_learning import (make_job_spec, ensure_learning_asset, load_asset_network,
    default_learning_settings, operator_configurations, identity, seed_for,
    atomic_json, OPERATOR_LEDGER, build_learning_plan)
from .native_statistics import (SequentialPermutation, fuzzy_trend,
    paired_binary_evidence, rlmutation_distribution, exact_paired_mean, linear_fqi_cusum)


METHODS = ("AdaStop", "F-Oracle", "CUSUM-RL", "AlphaTest", "RLMutation", "μPRL")


def default_settings(framework):
    table = {
        "AdaStop": {"scores_per_arm_per_look": 10, "permutations": 9999, "alpha": 0.05},
        "CUSUM-RL": {"auxiliary_trajectories": 24, "behavior_epsilon": 0.5,
                      "window_steps": 64, "split_fractions": [0.25,0.5,0.75],
                      "bootstrap_samples": 1999, "alpha": 0.05,
                      "controls": ["stationary", "reward_scale_change"],
                      "positive_reward_scale": 1.25},
        "F-Oracle": {"intended_policies": 3, "reference_states": 6,
                     "reference_episodes": 3, "state_threshold": 0.1,
                     "window": 3, "convergence_epsilon": 0.01, "passing_fraction": 0.8,
                     "reward_scale": 1.0},
        "AlphaTest": {"parameters": ["gravity", "side_engine_power"],
                       "origin": [-10.0,0.6], "bounds": [[-15.0,-5.0],[0.3,0.9]],
                       "adaptation_restarts": 3, "evaluation_episodes": 10,
                       "adaptation_success_fraction": 0.8, "regression_success_fraction": 0.8,
                       "multiplier": 1.5, "frontier_epsilon": 0.05,
                       "max_points": 6, "max_binary_iterations": 6, "grid_size": 50,
                       "use_dominance": False},
        "RLMutation": {"evaluation_episodes": 10, "boundary_calibration_episodes": 4,
                       "boundary_max_iterations": 4, "boundary_precision": 0.05,
                       "parameters": ["gravity", "side_engine_power"],
                       "origin": [-10.0,0.6], "bounds": [[-15.0,-5.0],[0.3,0.9]],
                       "max_boundary_points": 9, "boundary_refinement_depth": 1,
                       "max_higher_order_mutants": 1, "alpha": 0.05,
                       "effect_threshold": 0.5, "power_threshold": 0.8},
        "μPRL": {"suite_size": 10, "candidate_pool_size": 30,
                 "reference_replay_cases": 10, "predictor_hidden": 16,
                 "predictor_epochs": 100, "alpha": 0.05,
                 "kill_rate_threshold": 0.5, "triviality_threshold": 0.9},
    }
    return deepcopy(table[framework])


from .native_learning import learning_settings


def declared_native_evaluation_caps(config):
    """Pure preflight bounds; needs no checkpoint identity or artifact access."""
    settings={name:{**default_settings(name),**config.get("framework_settings",{}).get(name,{})} for name in METHODS}
    L=learning_settings(config);blocks=int(L["training_blocks"])
    ops=operator_configurations(config.get("native",{}));rl=settings["RLMutation"];mu=settings["μPRL"];al=settings["AlphaTest"]
    boundary_queries=1+4*(2**int(rl["boundary_refinement_depth"]))* (1+int(rl["boundary_max_iterations"]))
    rl_calls=blocks*int(rl["boundary_calibration_episodes"])*boundary_queries
    rl_calls+=2*blocks*(len(ops["RLMutation"])+int(rl["max_higher_order_mutants"]))*int(rl["max_boundary_points"])*int(rl["evaluation_episodes"])
    replay=min(int(L["training_episodes"]),int(mu["reference_replay_cases"]))
    return {"RLMutation":rl_calls,"μPRL":2*blocks*len(ops["μPRL"])*(replay+2*int(mu["suite_size"])),
            "AlphaTest":2*int(al["max_points"])*int(al["adaptation_restarts"])*int(al["evaluation_episodes"]),
            "F-Oracle":int(settings["F-Oracle"]["reference_episodes"]),
            "CUSUM-RL":int(settings["CUSUM-RL"]["auxiliary_trajectories"]),"AdaStop":int(config["episode_budget"])}


def native_plan(config, subject_manifest):
    aligned = deepcopy(config)
    aligned.setdefault("native", {})["learning"] = learning_settings(config)
    aligned["seed_base"] = config.get("base_seed", config.get("seed_base", 20261112))
    plan = build_learning_plan(aligned, subject_manifest)
    fs = {name: {**default_settings(name), **config.get("framework_settings", {}).get(name,{})} for name in METHODS}
    L = learning_settings(config)
    plan["first_block_maximum_learning"] = {
        "mutation_unique_jobs": 1+sum(len(x) for x in operator_configurations(config.get("native",{})).values()),
        "F_Oracle_jobs": fs["F-Oracle"]["intended_policies"],
        "AlphaTest_jobs_upper_bound": fs["AlphaTest"]["max_points"]*fs["AlphaTest"]["adaptation_restarts"],
        "RLMutation_HOM_jobs_upper_bound": fs["RLMutation"]["max_higher_order_mutants"],
        "episodes_per_full_job": L["training_episodes"],
        "updates_per_full_job": L["training_episodes"]*L["updates_per_episode"],
        "resource_gate": "profile_frozen and allow_native_learning required; bounded reduced-exposure profile remains a prospective study condition"}
    plan["maximum_native_evaluation_calls"] = declared_native_evaluation_caps(config)
    plan["framework_settings"] = fs
    blocks=int(L["training_blocks"])
    ops=operator_configurations(config.get("native",{}))
    rl=fs["RLMutation"];mu=fs["μPRL"];al=fs["AlphaTest"]
    # Conservative bounds include every binary boundary query and all declared
    # FOM/HOM population evaluations. Native population units have their own
    # physical caps; the common inference endpoint still uses its 500 cap.
    boundary_queries=1+4*(2**int(rl["boundary_refinement_depth"]))* (1+int(rl["boundary_max_iterations"]))
    rl_calls=blocks*int(rl["boundary_calibration_episodes"])*boundary_queries
    rl_calls+=2*blocks*(len(ops["RLMutation"])+int(rl["max_higher_order_mutants"]))*int(rl["max_boundary_points"])*int(rl["evaluation_episodes"])
    replay=min(int(L["training_episodes"]),int(mu["reference_replay_cases"]))
    mu_calls=2*blocks*len(ops["μPRL"])*(replay+2*int(mu["suite_size"]))
    alpha_calls=2*int(al["max_points"])*int(al["adaptation_restarts"])*int(al["evaluation_episodes"])
    plan["native_evaluation_caps"]=declared_native_evaluation_caps(config)
    alpha_jobs=max(0,int(al["max_points"])-1)*int(al["adaptation_restarts"])*int(config.get("tester_repetitions",10))
    fuzzy_jobs=int(fs["F-Oracle"]["intended_policies"])*blocks
    hom_jobs=int(rl["max_higher_order_mutants"])*blocks
    lazy=alpha_jobs+fuzzy_jobs+hom_jobs
    plan["lazy_unique_learning_upper_bound"]={"AlphaTest":alpha_jobs,"F-Oracle":fuzzy_jobs,"RLMutation_HOM":hom_jobs,
        "bound_assumption":"Each queried adaptation point is distinct across tester trials; exact identities can reduce this upper bound"}
    plan["maximum_total_learning_episodes"]=plan["unique_selfplay_episodes"]+lazy*int(L["training_episodes"])
    plan["maximum_total_learning_updates"]=plan["unique_optimizer_updates"]+lazy*int(L["training_episodes"])*int(L["updates_per_episode"])
    plan["maximum_learning_time_seconds"]=None
    plan["maximum_learning_time_status"]="unknown_until_actual_checkpoint_continuation_profile"
    return plan


def _settings(ctx, name):
    return {**default_settings(name), **getattr(ctx,"framework_config",{})}


def _block_ids(ctx):
    native = ctx.config.get("native", {})
    return list(map(int, native.get("active_training_blocks", [native.get("first_block", 1)])))


def _training_seed(ctx, block):
    return seed_for(ctx.config.get("base_seed", 20261112), "native_training", int(block))


def _asset(ctx, block, mutation=None, environment=None, reward_policy=None, restart=0):
    training_seed = _training_seed(ctx, block) if restart == 0 else seed_for(_training_seed(ctx, block),"restart",restart)
    spec = make_job_spec(ctx.subject.subject_manifest, learning_settings(ctx.config), training_seed,
                         environment=environment, mutation=mutation, reward_policy=reward_policy)
    owner=int(ctx.config.get("native",{}).get("learning_owner_index",0))
    owns_learning=int(ctx.config.get("worker_count",1))==1 or int(ctx.config.get("worker_index",0))==owner
    asset=ensure_learning_asset(ctx.subject, spec, ctx.native_asset_root,
                 progress=ctx.progress,
                 allow_new_learning=bool(ctx.config.get("profile_frozen",False) and
                                         ctx.config.get("allow_native_learning",False) and owns_learning))
    if asset.get("status")=="pending_workload_review" and not owns_learning:
        asset["status"]="pending_single_owner_native_preparation"
        asset["required_action"]=f"Native learning owner worker_index={owner} must prepare this exact artifact; inference workers only read committed assets"
    return asset


def _controller(ctx, asset):
    return {"network": load_asset_network(ctx.subject, asset),
            "training_instance_id": asset["training_instance_id"],
            "policy_origin": "derived_trained_policy", "condition_override": "clean"}


def _return(record):
    value = record.get("return",record.get("total_reward"))
    if value is None or not np.isfinite(value) or record.get("process_error"):
        raise ValueError("Native inference cannot turn a process error/missing score into zero return")
    return float(value)


def _failed(record):
    value = record.get("failure")
    if type(value) is not bool or not record.get("oracle_eligible",False):
        raise ValueError("Native mutation killing needs a conclusive declared behavioral oracle")
    return value


def _case(ctx, label, index, parameters=None):
    return {"seed": seed_for(ctx.seed,label,index), "parameters": dict(parameters or {})}


def _pending(framework, assets, state=None):
    return {"framework": framework, "status": "pending_native_preparation",
            "complete": False, "native_alarm": None,
            "pending_assets": [{k:a.get(k) for k in ("status","training_instance_id","spec","required_action")} for a in assets],
            "state": state or {},
            "reason": "Code path exists; genuine native learning assets have not been executed or imported"}


def run_adastop(ctx, state=None):
    settings = _settings(ctx,"AdaStop")
    n = int(settings["scores_per_arm_per_look"])
    looks = ctx.budget//(2*n)
    if looks < 1:
        raise ValueError("AdaStop needs one complete independent two-arm score block")
    state = deepcopy(state or {"looks":[], "test_state":None})
    test = SequentialPermutation(n, looks, int(settings["permutations"]), float(settings["alpha"]),
                                 seed_for(ctx.seed,"permutations"))
    if state["test_state"]:
        test.load_state(state["test_state"])
    while test.look < looks and test.active and ctx.remaining >= 2*n:
        scores, ids = [[],[]], [[],[]]
        for arm in range(2):
            for j in range(n):
                # Independent reset/search streams in the two score populations;
                # matched counterfactual data are a distinct validation endpoint.
                case = _case(ctx,f"adastop_arm_{arm}",test.look*n+j)
                ctl = {"controller_id": "adastop_clean_reference", "condition_override": "clean",
                       "policy_origin":"primary_subject"} if arm == 0 else None
                result = ctx.execute(case, role="native_evaluation", controller=ctl,
                                     policy_seed=seed_for(ctx.seed,"adastop",arm,test.look,j))
                scores[arm].append(_return(result)); ids[arm].append(result["episode_id"])
        decision = test.add_block(scores)
        row = {"framework":"AdaStop", "claim":"fixed_checkpoint_return_distribution_difference",
               "unit":"independent_episode_score_population_conditional_on_checkpoints",
               "native_alarm":any(x in {"left_higher","left_lower"} for x in decision["decisions"]),
               "truth":False if ctx.condition in {"clean","sham"} else None,
               "truth_reason":"identical controller score laws" if ctx.condition in {"clean","sham"} else "A component change need not alter the return distribution",
               "episode_ids":ids, "decision":decision,
               "adaptation":"episode-level conditional assay; not an independent-training-algorithm comparison"}
        ctx.decision(row)
        state["looks"].append(row); state["test_state"]=test.state_dict()
        ctx.checkpoint(state)
    return {"framework":"AdaStop", "status":"complete", "complete":True,
            "native_decisions":state["looks"], "sequential_looks":len(state["looks"]),
            "conditional_population":True, "unused_episode_budget":ctx.remaining}


def run_cusum(ctx, state=None):
    settings = _settings(ctx,"CUSUM-RL")
    state = deepcopy(state or {"trajectories":[], "decisions":[], "bootstrap":{}})
    count = int(settings["auxiliary_trajectories"])
    while len(state["trajectories"]) < count and ctx.remaining:
        i = len(state["trajectories"])
        case = _case(ctx,"cusum_auxiliary",i)
        result = ctx.execute(case,role="calibration",intervention={"behavior_epsilon":float(settings["behavior_epsilon"])},
                             policy_seed=seed_for(ctx.seed,"cusum_behavior",i))
        if result.get("process_error"):
            return {"framework":"CUSUM-RL","status":"inconclusive_process_error","complete":False,
                    "native_alarm":None,"episode_id":result["episode_id"]}
        trace = result.get("trace",result)
        state["trajectories"].append({"observations":trace["observations"],"actions":trace["actions"],
                                      "rewards":trace["rewards"],"terminated":result.get("terminated",False),
                                      "episode_id":result["episode_id"]})
        ctx.checkpoint(state)
    if len(state["trajectories"]) < count:
        return {"framework":"CUSUM-RL","status":"insufficient_auxiliary_budget","complete":False}
    done = {r["control"] for r in state["decisions"]}
    for control in settings["controls"]:
        if control in done:
            continue
        data = deepcopy(state["trajectories"])
        if control == "reward_scale_change":
            change = int(settings["window_steps"])//2
            for t in data:
                t["rewards"] = list(t["rewards"])
                for j in range(change,len(t["rewards"])):
                    t["rewards"][j] *= float(settings["positive_reward_scale"])
        elif control != "stationary":
            raise ValueError("Unknown predeclared CUSUM control")
        def save_bootstrap(value):
            state["bootstrap"][control] = value
            ctx.checkpoint(state)
        result = linear_fqi_cusum(data,settings,seed_for(ctx.seed,"cusum_bootstrap",control),
                                 state["bootstrap"].get(control),save_bootstrap)
        result.update(control=control, dataset_split_id=identity({"episodes":[t["episode_id"] for t in data],"control":control}),
                      truth=False if control == "stationary" else None,
                      truth_reason="Time-invariant environment reward/transition mechanism" if control == "stationary" else
                                   "Declared reward-law change positive control; actual optimal-Q change must be established",
                      shared_control_dataset=True,
                      synthetic_control=control != "stationary")
        ctx.decision(result); state["decisions"].append(result); ctx.checkpoint(state)
    return {"framework":"CUSUM-RL","status":"complete","complete":True,"native_decisions":state["decisions"],
            "common_failure_rate":None,"reason":"Offline dataset stationarity is a separate native endpoint"}


def _reference_states(ctx, settings):
    reference_seed=seed_for(ctx.config.get("base_seed",20261112),"fuzzy_fixed_reference",
                            ctx.subject.subject_manifest["identity"])
    def builder():
        pool=[]; episode_ids=[]
        for i in range(int(settings["reference_episodes"])):
            record=ctx.execute({"seed":seed_for(reference_seed,i),"parameters":{}},role="calibration",
                               policy_seed=seed_for(reference_seed,"search",i))
            if record.get("process_error"):
                raise ValueError("Fuzzy reference collection failed")
            pool.extend(np.asarray(record.get("observations") or record.get("trace",{}).get("observations",[])).reshape(-1,8).tolist())
            episode_ids.append(record["episode_id"])
        pool=np.unique(np.asarray(pool,float),axis=0)
        scales=np.array([1,1,2,2,np.pi,2,1,1])
        if len(pool)<int(settings["reference_states"]):
            raise ValueError("Too few distinct reachable fuzzy reference states")
        selected=[0]
        while len(selected)<int(settings["reference_states"]):
            distances=np.linalg.norm((pool[:,None]-pool[np.asarray(selected)][None])/scales,axis=2).min(axis=1)
            distances[selected]=-1
            selected.append(int(np.argmax(distances)))
        return {"reference_states":pool[selected].tolist(),"scales":scales.tolist(),
                "episode_ids":episode_ids,"role":"training_calibration_not_heldout"}
    return ctx.calibration("fuzzy_reachable_references",builder,{"settings":settings,"seed":reference_seed,
                           "subject":ctx.subject.subject_manifest["identity"]})


def run_foracle(ctx,state=None):
    settings=_settings(ctx,"F-Oracle")
    state=deepcopy(state or {"records":[],"reference":None})
    if state["reference"] is None:
        state["reference"]=_reference_states(ctx,settings);ctx.checkpoint(state)
    for block in _block_ids(ctx):
        if any(r["training_block"]==block for r in state["records"]):
            continue
        policy_results=[]; assets=[]
        for i in range(int(settings["intended_policies"])):
            # Policies depend on the training block, not the consuming tester.
            rng=np.random.default_rng(seed_for(_training_seed(ctx,block),"fuzzy_policy",i))
            policy={"reference_states":state["reference"]["reference_states"],
                    "scales":state["reference"]["scales"],
                    "intended_actions":rng.integers(0,4,len(state["reference"]["reference_states"])).tolist(),
                    "state_threshold":settings["state_threshold"],"reward_scale":settings["reward_scale"],
                    "compliance_definition":"Algorithm_2_state_membership_selection; Eq9 ambiguity disclosed"}
            asset=_asset(ctx,block,reward_policy=policy);assets.append(asset)
            if asset.get("status")!="complete":
                continue
            series=[x["compliance"] for x in asset["learning_logs"]]
            trend=fuzzy_trend(series,int(settings["window"]),float(settings["convergence_epsilon"]))
            policy_results.append({"policy_id":identity(policy),"training_instance_id":asset["training_instance_id"],
                                   "series":series,"trend":trend,
                                   "selected_step_counts":[x["selected_fuzzy_steps"] for x in asset["learning_logs"]]})
        if len(policy_results)<int(settings["intended_policies"]):
            return _pending("F-Oracle",[a for a in assets if a.get("status")!="complete"],state)
        complete=all(r["trend"]["native_pass"] is not None for r in policy_results)
        passing=sum(r["trend"]["native_pass"] is True for r in policy_results)/len(policy_results)
        coverage=all(any(x>0 for x in r["selected_step_counts"]) for r in policy_results)
        row={"framework":"F-Oracle","training_block":block,"claim":"learning_program_fuzzy_reward_compliance_trend",
             "unit":"independent_training_block_with_intended_policy_family","policy_results":policy_results,
             "passing_fraction":passing,"native_alarm":bool(passing<float(settings["passing_fraction"])) if complete and coverage else None,
             "status":"computed" if complete and coverage else "inconclusive_fuzzy_support_or_exposure",
             "truth":None,"truth_reason":"A short non-improving continuation is not independently established as a code defect",
             "origin":"verified_pretrained_continuation_window","tester_repetition":ctx.tester_rep}
        ctx.decision(row);state["records"].append(row);ctx.checkpoint(state)
    required=int(learning_settings(ctx.config)["training_blocks"])
    blocks_complete=len({r["training_block"] for r in state["records"]})
    return {"framework":"F-Oracle","status":"complete" if blocks_complete>=required else "population_pending",
            "complete":blocks_complete>=required,"native_decisions":state["records"],
            "independent_training_blocks_complete":blocks_complete,"independent_training_blocks_required":required,
            "native_p_values_are_not_averaged":True}


def relative_distance(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    den=(np.abs(a)+np.abs(b))/2
    return float(np.mean(np.divide(np.abs(a-b),den,out=np.zeros_like(a),where=den>0)))


def _parameter_dict(settings,point):
    return dict(zip(settings["parameters"],map(float,point)))


def _volume(points,settings):
    size=int(settings.get("grid_size",50));bounds=np.asarray(settings["bounds"],float)
    grids=[np.full((size,size),np.nan),np.full((size,size),np.nan)]
    for p in points:
        xy=np.rint((np.asarray(p["point"])-bounds[:,0])/(bounds[:,1]-bounds[:,0])*(size-1)).astype(int)
        for g,name in zip(grids,["adaptation_probability","anti_regression_probability"]):
            if p[name] is not None:g[tuple(np.clip(xy,0,size-1))]=p[name]
    result=[]
    for grid in grids:
        observed=np.isfinite(grid)
        if not observed.any():result.append(None);continue
        while np.isnan(grid).any():
            old=grid.copy();sumv=np.zeros_like(grid);count=np.zeros_like(grid)
            for dr in (-1,0,1):
                for dc in (-1,0,1):
                    if dr==dc==0:continue
                    sr=slice(max(0,dr),min(size,size+dr));sc=slice(max(0,dc),min(size,size+dc))
                    tr=slice(max(0,-dr),min(size,size-dr));tc=slice(max(0,-dc),min(size,size-dc))
                    vals=old[sr,sc];present=np.isfinite(vals)
                    sumv[tr,tc]+=np.where(present,vals,0);count[tr,tc]+=present
            fill=np.isnan(old)&(count>0)
            if not fill.any():break
            grid[fill]=sumv[fill]/count[fill]
        result.append({"volume_fraction":float(np.mean(grid>0.5)),"grid":grid.tolist(),
                       "observed_cells":int(observed.sum()),"interpolated_cells":int((~observed).sum()),
                       "interpretation":"neighbor-interpolated conditional capability estimate, not measured success at every grid cell"})
    return {"adaptation":result[0],"anti_regression":result[1]}


def run_alphatest(ctx,state=None):
    settings=_settings(ctx,"AlphaTest")
    if settings["use_dominance"]:
        raise ValueError("No MuZero LunarLander monotonic-difficulty premise was established; dominance shortcut cannot be assumed")
    state=deepcopy(state or {"points":[],"frontiers":[],"queue":[],"initialized":False})
    if any(p.get("claim")=="baseline_acceptance_precondition" and not p["adapted"] for p in state["points"]):
        return {"framework":"AlphaTest","status":"baseline_acceptance_precondition_failed","complete":False,
                "native_alarm":None,"points":state["points"],
                "reason":"Persisted baseline acceptance failed; changing the criterion requires a separately declared scientific profile"}
    block=_block_ids(ctx)[0]
    if not state["initialized"]:
        origin=list(settings["origin"])
        state["queue"]=[{"point":origin,"kind":"origin","previous":None}]
        for axis in range(2):
            for bound in settings["bounds"][axis]:
                point=origin.copy()
                factor=float(settings["multiplier"])
                candidate=origin[axis]*factor if abs(bound)>abs(origin[axis]) else origin[axis]/factor
                point[axis]=max(min(candidate,max(origin[axis],bound)),min(origin[axis],bound))
                state["queue"].append({"point":point,"kind":"exponential","axis":axis,"bound":bound,"previous":origin})
        state["initialized"]=True;ctx.checkpoint(state)
    while state["queue"] and len(state["points"])<int(settings["max_points"]):
        entry=state["queue"][0];point=entry["point"]
        if any(np.allclose(p["point"],point,atol=0,rtol=0) for p in state["points"]):
            state["queue"].pop(0);ctx.checkpoint(state);continue
        if entry["kind"]=="origin":
            if ctx.remaining<int(settings["evaluation_episodes"]):break
            observations=[ctx.execute(_case(ctx,"alphatest_origin",j,_parameter_dict(settings,point)),role="native_evaluation")
                          for j in range(int(settings["evaluation_episodes"]))]
            success=float(np.mean([not _failed(r) and not r.get("truncated",False) for r in observations]))
            accepted=success>=float(settings["adaptation_success_fraction"])
            row={"framework":"AlphaTest","training_block":None,"point":point,
                 "adaptation_probability":1.0 if accepted else 0.0,"anti_regression_probability":1.0 if accepted else None,
                 "adapted":accepted,"restarts":[],"origin_success_fraction":success,
                 "claim":"baseline_acceptance_precondition","unit":"frozen_baseline_episode_set","native_alarm":None,
                 "source_checkpoint_reused_without_training":True}
            ctx.decision(row);state["points"].append(row);state["queue"].pop(0);ctx.checkpoint(state)
            if not accepted:
                return {"framework":"AlphaTest","status":"baseline_acceptance_precondition_failed","complete":False,
                        "native_alarm":None,"points":state["points"],"reason":"Cannot assume adaptation origin succeeds when held-out baseline evaluation does not"}
            continue
        needed=2*int(settings["evaluation_episodes"])*int(settings["adaptation_restarts"])
        if ctx.remaining<needed:break
        results=[];pending=[]
        for restart in range(int(settings["adaptation_restarts"])):
            asset=_asset(ctx,block,environment=_parameter_dict(settings,point),restart=restart)
            if asset.get("status")!="complete":pending.append(asset);continue
            controller=_controller(ctx,asset)
            changed=[];original=[]
            for j in range(int(settings["evaluation_episodes"])):
                changed.append(ctx.execute(_case(ctx,f"alpha_{identity(point)}_{restart}",j,_parameter_dict(settings,point)),
                                           role="native_evaluation",controller=controller))
                original.append(ctx.execute(_case(ctx,f"alpha_regression_{restart}",j,_parameter_dict(settings,settings["origin"])),
                                            role="native_evaluation",controller=controller))
            # Explicit task success required; low-return diagnostic is separate.
            ca=np.mean([not _failed(x) and not x.get("truncated",False) for x in changed])
            oa=np.mean([not _failed(x) and not x.get("truncated",False) for x in original])
            results.append({"training_instance_id":asset["training_instance_id"],"restart":restart,
                            "adapted":bool(ca>=settings["adaptation_success_fraction"]),
                            "nonregressed":bool(oa>=settings["regression_success_fraction"]),
                            "changed_success_fraction":float(ca),"original_success_fraction":float(oa),
                            "episode_ids":[r["episode_id"] for r in changed+original]})
        if pending:return _pending("AlphaTest",pending,state)
        pa=float(np.mean([r["adapted"] for r in results]))
        ar=[r["nonregressed"] for r in results if r["adapted"]]
        row={"framework":"AlphaTest","training_block":block,"point":point,
             "adaptation_probability":pa,"anti_regression_probability":float(np.mean(ar)) if ar else None,
             "adapted":pa>0.5,"restarts":results,"claim":"adaptation_and_regression_after_genuine_continuation",
             "unit":"environment_point_times_independent_adaptation_restart","native_alarm":None}
        ctx.decision(row);state["points"].append(row);state["queue"].pop(0)
        if entry["kind"]=="exponential" and row["adapted"] and point[entry["axis"]]!=entry["bound"]:
            axis=entry["axis"];bound=entry["bound"];candidate=list(point);factor=float(settings["multiplier"])
            candidate[axis]=point[axis]*factor if abs(bound)>abs(point[axis]) else point[axis]/factor
            candidate[axis]=max(min(candidate[axis],max(point[axis],bound)),min(point[axis],bound))
            state["queue"].insert(0,{"point":candidate,"kind":"exponential","axis":axis,"bound":bound,"previous":point})
        if entry.get("previous") is not None:
            prev=next((p for p in state["points"] if p["point"]==entry["previous"]),None)
            if prev and prev["adapted"]!=row["adapted"]:
                distance=relative_distance(prev["point"],point)
                if distance<=float(settings["frontier_epsilon"]):
                    state["frontiers"].append({"left":prev["point"],"right":point,"distance":distance})
                elif entry.get("depth",0)<int(settings["max_binary_iterations"]):
                    middle=((np.asarray(prev["point"])+np.asarray(point))/2).tolist()
                    # Retain both endpoints; next binary query references an
                    # evaluated opposite endpoint after seeing its predicate.
                    state["queue"].insert(0,{"point":middle,"kind":"binary","previous":prev["point"],
                                            "opposite":point,"depth":entry.get("depth",0)+1})
        if entry.get("opposite") is not None:
            other=next(p for p in state["points"] if p["point"]==entry["opposite"])
            if other["adapted"]!=row["adapted"] and relative_distance(other["point"],point)>settings["frontier_epsilon"]:
                state["queue"].insert(0,{"point":((np.asarray(other["point"])+point)/2).tolist(),"kind":"binary",
                                        "previous":point,"opposite":other["point"],"depth":entry.get("depth",0)+1})
        ctx.checkpoint(state)
    return {"framework":"AlphaTest","status":"bounded_frontier_search_complete","complete":True,
            "points":state["points"],"frontier_pairs":state["frontiers"],"unqueried_points":state["queue"],
            "volumes":_volume(state["points"],settings) if state["points"] else None,
            "search_exhausted":not state["queue"],"point_budget":settings["max_points"],
            "dominance_shortcut_used":False,"scope":"finite continuation-window plasticity, conditional on recovered checkpoint"}


def _pair_evaluate(ctx,original,mutant,cases,label):
    left,right=[],[];oc,mc=_controller(ctx,original),_controller(ctx,mutant)
    for i,case in enumerate(cases):
        # Matching episode/search seeds does not imply identical trajectories;
        # the saved traces establish where policies and physical outcomes split.
        seed=seed_for(ctx.seed,label,i)
        left.append(ctx.execute(case,role="native_evaluation",controller=oc,policy_seed=seed))
        right.append(ctx.execute(case,role="native_evaluation",controller=mc,policy_seed=seed))
    return left,right


def _population_file(ctx,method,records):
    root=Path(ctx.native_asset_root).parent/"native_population_evidence"/method
    root.mkdir(parents=True,exist_ok=True)
    p=root/f"tester_{ctx.tester_rep:02d}_{identity(records)[:16]}.json"
    atomic_json(p,{"framework":method,"tester_rep":ctx.tester_rep,"records":records})
    return str(p)


def run_rlmutation(ctx,state=None):
    settings=_settings(ctx,"RLMutation")
    state=deepcopy(state or {"records":[],"boundaries":None,"boundary_state":None,"hom":[]})
    blocks=_block_ids(ctx);operators=operator_configurations(ctx.config.get("native",{}))["RLMutation"]
    assets={};pending=[]
    for block in blocks:
        original=_asset(ctx,block);assets[(block,"original")]=original
        if original.get("status")!="complete":pending.append(original)
        for op in operators:
            asset=_asset(ctx,block,mutation=op);assets[(block,identity(op))]=asset
            if asset.get("status")!="complete":pending.append(asset)
    if pending:return _pending("RLMutation",pending,state)
    # Native boundary generation compares populations of genuine originals.
    # One block can yield descriptive evidence; it cannot decide a population
    # frontier or nontrivial HOM predicates.
    required=int(learning_settings(ctx.config)["training_blocks"])
    if len(blocks)<required:
        points=[settings["origin"]]
        boundary_status="pending_independent_original_population"
    else:
        points,boundary_status=_rlmutation_boundaries(ctx,assets,blocks,settings,state)
    for block in blocks:
        original=assets[(block,"original")]
        for op in operators:
            mutant=assets[(block,identity(op))]
            for point in points:
                key=identity({"block":block,"op":op,"point":point})
                if any(r["record_id"]==key for r in state["records"]):continue
                n=int(settings["evaluation_episodes"])
                if ctx.remaining<2*n:
                    return _mutation_result(ctx,"RLMutation",state,required,boundary_status)
                cases=[_case(ctx,"rlmutation_suite",j,_parameter_dict(settings,point)) for j in range(n)]
                left,right=_pair_evaluate(ctx,original,mutant,cases,f"rlmutation_{key}")
                row={"framework":"RLMutation","record_id":key,"training_block":block,"tester_rep":ctx.tester_rep,
                     "operator":op,"point":point,"original_training_id":original["training_instance_id"],
                     "mutant_training_id":mutant["training_instance_id"],
                     "original_mutant_pair_id":identity([original["training_instance_id"],mutant["training_instance_id"]]),
                     "original_mean_return":float(np.mean([_return(r) for r in left])),
                     "mutant_mean_return":float(np.mean([_return(r) for r in right])),
                     "binary":paired_binary_evidence([_failed(r) for r in left],[_failed(r) for r in right]),
                     "episode_ids":[r["episode_id"] for r in left+right],"native_alarm":None,
                     "claim":"trained_original_mutant_performance_difference","unit":"independent_training_pair",
                     "scope":learning_settings(ctx.config)["scope"]}
                ctx.decision(row);state["records"].append(row);ctx.checkpoint(state)
    # HOM is constructed only after the source's nontrivial FOM predicate is
    # known, not by unconditionally training a combination for every defect.
    population=finalize_mutation_records(state["records"],required)
    candidate_ops=[]
    for op in operators:
        rows=[r for r in population if r.get("operator")==op and r.get("status")=="complete"]
        kills=[r["native"]["native_killed"] for r in rows if r["native"]["native_killed"] is not None]
        if kills and any(kills) and not all(kills):candidate_ops.append(op)
    for pair in list(combinations(candidate_ops,2))[:int(settings["max_higher_order_mutants"])]:
        _run_hom_pair(ctx,state,blocks,pair,points,settings)
    return _mutation_result(ctx,"RLMutation",state,required,boundary_status)


def _rlmutation_boundaries(ctx,assets,blocks,settings,state):
    if state.get("boundaries") is not None:
        return state["boundaries"],"computed"
    plan=deepcopy(state.get("boundary_state") or {"origin_scores":None,"points":[settings["origin"]],
                  "queue":[],"cache":{},"refinement":0,"decisions":[]})
    n=int(settings["boundary_calibration_episodes"])
    def save():
        state["boundary_state"]=plan;ctx.checkpoint(state)
    def evaluate(point):
        key=identity(point)
        if key in plan["cache"]:return plan["cache"][key]
        if ctx.remaining<n*len(blocks):return None
        means=[]
        for block in blocks:
            ctl=_controller(ctx,assets[(block,"original")])
            scores=[_return(ctx.execute(_case(ctx,f"bounds_{block}",j,_parameter_dict(settings,point)),
                                       role="calibration",controller=ctl)) for j in range(n)]
            means.append(float(np.mean(scores)))
        plan["cache"][key]=means;save();return means
    if plan["origin_scores"] is None:
        plan["origin_scores"]=evaluate(settings["origin"])
        if plan["origin_scores"] is None:return [settings["origin"]],"budget_exhausted_before_boundary_calibration"
        for axis in range(2):
            for limit in settings["bounds"][axis]:
                point=list(settings["origin"]);point[axis]=limit
                plan["queue"].append({"low":settings["origin"],"high":point,"candidate":point,
                                      "iteration":0,"outer_test":True})
        save()
    while len(plan["points"])<int(settings["max_boundary_points"]):
        if not plan["queue"]:
            if plan["refinement"]>=int(settings["boundary_refinement_depth"]):break
            origin=np.array(settings["origin"],float)
            distinct=list({identity(p):p for p in plan["points"] if p!=settings["origin"]}.values())
            if len(distinct)<2:break
            ordered=sorted(distinct,key=lambda p:float(np.arctan2(*(np.asarray(p)-origin)[::-1])))
            for a,b in zip(ordered,ordered[1:]+ordered[:1]):
                point=((np.asarray(a)+b)/2).tolist()
                if identity(point) in plan["cache"]:continue
                plan["queue"].append({"low":settings["origin"],"high":point,"candidate":point,
                                      "iteration":0,"outer_test":True})
            plan["refinement"]+=1;save()
            if not plan["queue"]:break
        item=plan["queue"][0];scores=evaluate(item["candidate"])
        if scores is None:return plan["points"],"budget_exhausted_during_boundary_search"
        decision=rlmutation_distribution(plan["origin_scores"],scores,settings["alpha"],
                                         settings["effect_threshold"],settings["power_threshold"])
        plan["decisions"].append({"point":item["candidate"],"population":decision})
        different=decision["native_killed"]
        if different is None:
            plan["queue"].pop(0);save();continue
        if item["outer_test"] and not different:
            plan["points"].append(item["candidate"]);plan["queue"].pop(0);save();continue
        if different:item["high"]=item["candidate"]
        else:item["low"]=item["candidate"]
        item["outer_test"]=False;item["iteration"]+=1
        if item["iteration"]>=int(settings["boundary_max_iterations"]) or relative_distance(item["high"],item["low"])<=settings["boundary_precision"]:
            plan["points"].append(item["low"]);plan["queue"].pop(0)
        else:
            item["candidate"]=((np.asarray(item["low"])+item["high"])/2).tolist()
        save()
    state["boundaries"]=list({identity(p):p for p in plan["points"]}.values());save()
    return state["boundaries"],"computed_bounded_binary_boundary_and_midpoint_refinement"


def _run_hom_pair(ctx,state,blocks,operators,points,settings):
    for block in blocks:
        original=_asset(ctx,block);mutant=_asset(ctx,block,mutation=list(operators))
        if mutant.get("status")!="complete":return
        for point in points:
            key=identity({"block":block,"hom":operators,"point":point})
            if any(r["record_id"]==key for r in state["hom"]):continue
            n=int(settings["evaluation_episodes"])
            if ctx.remaining<2*n:return
            cases=[_case(ctx,"rlmutation_suite",j,_parameter_dict(settings,point)) for j in range(n)]
            left,right=_pair_evaluate(ctx,original,mutant,cases,f"hom_{key}")
            row={"framework":"RLMutation","record_id":key,"training_block":block,"tester_rep":ctx.tester_rep,
                 "operator":{"HOM":list(operators)},"point":point,"original_training_id":original["training_instance_id"],
                 "mutant_training_id":mutant["training_instance_id"],
                 "original_mean_return":float(np.mean([_return(r) for r in left])),
                 "mutant_mean_return":float(np.mean([_return(r) for r in right])),
                 "episode_ids":[r["episode_id"] for r in left+right],"native_alarm":None,
                 "claim":"higher_order_mutant_difference","unit":"independent_training_pair"}
            ctx.decision(row);state["hom"].append(row);ctx.checkpoint(state)


def _mutation_result(ctx,method,state,required,boundary_status=None):
    rows=state["records"]+state.get("hom",[])
    path=_population_file(ctx,method,rows)
    population=finalize_mutation_records(rows,required)
    pending=any(r["status"]=="population_pending" for r in population) or not population
    hom_relationships=[]
    if method=="RLMutation":
        definitions={identity(r["operator"]):r["operator"] for r in rows if "HOM" in r["operator"]}
        for hom_id,definition in definitions.items():
            hom_rows=[r for r in population if identity(r["operator"])==hom_id]
            constituent_rows=[[r for r in population if r["operator"]==op] for op in definition["HOM"]]
            all_rows=hom_rows+[r for family in constituent_rows for r in family]
            known=bool(hom_rows and all(constituent_rows)) and all(r["status"]=="complete" and r["native"]["native_killed"] is not None for r in all_rows)
            if not known:
                hom_relationships.append({"operator":definition,"status":"pending_population_or_inconclusive_killing"});continue
            th={identity(r["point"]) for r in hom_rows if r["native"]["native_killed"]}
            ti=[{identity(r["point"]) for r in family if r["native"]["native_killed"]} for family in constituent_rows]
            union=set().union(*ti);intersection=set.intersection(*ti)
            hom_relationships.append({"operator":definition,"status":"computed","hom_killing_cases":sorted(th),
                "constituent_killing_sets":[sorted(x) for x in ti],"coupled":bool(th and th&union),
                "subsuming":bool(th and len(th)<len(union)),"strongly_subsuming":bool(th and th<intersection),
                "unit":"native environmental test configurations with independent-population killing decisions"})
    return {"framework":method,"status":"population_pending" if pending else "complete",
            "complete":not pending,"native_decisions":rows,"population_decisions":population,
            "population_evidence_path":path,"boundary_status":boundary_status,
            "independent_training_blocks_required":required,"higher_order_relationships":hom_relationships,
            "unused_episode_budget":ctx.remaining,"operator_ledger":OPERATOR_LEDGER,
            "scope":"continuation_window; historical full-training mutations not reproduced"}


def run_muprl(ctx,state=None):
    settings=_settings(ctx,"μPRL")
    state=deepcopy(state or {"records":[],"calibration":{}})
    operators=operator_configurations(ctx.config.get("native",{}))["μPRL"]
    for block in _block_ids(ctx):
        original=_asset(ctx,block)
        for op in operators:
            mutant=_asset(ctx,block,mutation=op)
            pending=[a for a in [original,mutant] if a.get("status")!="complete"]
            if pending:return _pending("μPRL",pending,state)
            key=identity({"block":block,"op":op})
            if any(r["record_id"]==key for r in state["records"]):continue
            n=int(settings["suite_size"])
            replay_cases=original["training_environment_inputs"][:int(settings["reference_replay_cases"])]
            minimum=2*(len(replay_cases)+2*n)
            if ctx.remaining<minimum:return _mutation_result(ctx,"μPRL",state,int(learning_settings(ctx.config)["training_blocks"]))
            train_l,train_r=_pair_evaluate(ctx,original,mutant,replay_cases,f"muprl_training_replay_{key}")
            train_binary=paired_binary_evidence([_failed(r) for r in train_l],[_failed(r) for r in train_r],settings["alpha"])
            easy=[c for c,r in zip(replay_cases,train_l) if not _failed(r)]
            trivial_success=float(np.mean([_failed(r) for r,l in zip(train_r,train_l) if not _failed(l)])) if easy else None
            # Weak and strong suites are freshly executed. A learned predictor
            # uses calibration outcomes only; their test seeds are disjoint.
            candidates=[_case(ctx,"muprl_candidate",j,{"initial_force_x":float(-1000+2000*j/max(1,int(settings["candidate_pool_size"])-1)),
                        "initial_force_y":float(1000*np.sin(j))}) for j in range(int(settings["candidate_pool_size"]))]
            X=np.array([case_features(c) for c in replay_cases]); y=np.array([_failed(r) for r in train_r],float)
            model=fit_failure_predictor(X,y,int(settings["predictor_hidden"]),int(settings["predictor_epochs"]),seed_for(ctx.seed,key,"predictor"))
            probs=predict_failure(model,np.array([case_features(c) for c in candidates]))
            strong=[candidates[i] for i in np.argsort(-probs,kind="stable")[:n]]
            weak=[]
            for j in range(n):
                c=_case(ctx,"muprl_weak",j)
                weak.append(c)
            suites={}
            for name,cases in [("weak",weak),("strong",strong)]:
                left,right=_pair_evaluate(ctx,original,mutant,cases,f"muprl_{key}_{name}")
                suites[name]={"binary":paired_binary_evidence([_failed(r) for r in left],[_failed(r) for r in right],settings["alpha"]),
                              "episode_ids":[r["episode_id"] for r in left+right],"input_ids":[identity(c) for c in cases]}
            row={"framework":"μPRL","record_id":key,"training_block":block,"tester_rep":ctx.tester_rep,
                 "operator":op,"original_training_id":original["training_instance_id"],"mutant_training_id":mutant["training_instance_id"],
                 "original_mutant_pair_id":identity([original["training_instance_id"],mutant["training_instance_id"]]),
                 "training_replay":train_binary,"triviality_original_success_cases":len(easy),
                 "triviality_mutant_failure_fraction":trivial_success,"suites":suites,
                 "predictor":model,
                 "native_alarm":None,"claim":"test_generator_adequacy_under_native_mutations",
                 "unit":"independent_training_pair","scope":"continuation_window"}
            ctx.decision(row);state["records"].append(row);ctx.checkpoint(state)
    return _mutation_result(ctx,"μPRL",state,int(learning_settings(ctx.config)["training_blocks"]))


def case_features(case):
    p=case.get("parameters",{})
    return [float(p.get("gravity",-10))/10,float(p.get("side_engine_power",0.6)),
            float(p.get("initial_force_x",0))/1000,float(p.get("initial_force_y",0))/1000]


def fit_failure_predictor(X,y,hidden,epochs,seed):
    """Small neural failure predictor fitted to real mutant replay outcomes."""
    X,y=np.asarray(X,float),np.asarray(y,float)
    if X.ndim!=2 or len(X)!=len(y) or not len(y):raise ValueError("Invalid failure predictor training data")
    rng=np.random.default_rng(seed)
    W1=rng.normal(0,0.2,(X.shape[1],hidden));b1=np.zeros(hidden);W2=rng.normal(0,0.2,hidden);b2=0.0
    for _ in range(epochs):
        H=np.tanh(X@W1+b1);p=1/(1+np.exp(-np.clip(H@W2+b2,-30,30)));d=(p-y)/len(y)
        gW2=H.T@d;gb2=float(d.sum());dh=d[:,None]*W2*(1-H*H)
        W1-=0.01*(X.T@dh);b1-=0.01*dh.sum(axis=0);W2-=0.01*gW2;b2-=0.01*gb2
    return {"W1":W1.tolist(),"b1":b1.tolist(),"W2":W2.tolist(),"b2":b2,
            "training_examples":len(y),"positive_examples":int(y.sum()),"epochs":epochs,
            "status":"fit" if 0<y.sum()<len(y) else "single_class_calibration_uninformative",
            "feature_support_rank":int(np.linalg.matrix_rank(X-X.mean(axis=0))),
            "validation_note":"No claim of strong-suite superiority without measured held-out adequacy"}


def predict_failure(model,X):
    z=np.tanh(np.asarray(X)@np.asarray(model["W1"])+np.asarray(model["b1"]))@np.asarray(model["W2"])+model["b2"]
    return 1/(1+np.exp(-np.clip(z,-30,30)))


def finalize_mutation_records(records,required_blocks=10):
    groups={}
    for row in records:
        group=(row["framework"],identity(row["operator"]),identity(row.get("point",{})),row.get("tester_rep"))
        groups.setdefault(group,[]).append(row)
    result=[]
    for group,rows in groups.items():
        unique={}
        for row in rows:
            key=(row["original_training_id"],row["mutant_training_id"])
            if key in unique and identity(unique[key])!=identity(row):
                raise ValueError("Conflicting native evidence for one training pair/tester suite")
            unique[key]=row
        rows=list(unique.values())
        base={"framework":group[0],"operator":rows[0]["operator"],"point":rows[0].get("point"),
              "tester_rep":group[3],"independent_pairs":len(rows),"required_pairs":required_blocks,
              "claim":"trained_original_mutant_population_return_difference" if group[0]=="RLMutation" else "test_generator_adequacy_under_nontrivial_killable_mutants",
              "unit":"independent_training_population_and_declared_test_suite",
              "training_pairs":[{"original_training_id":a,"mutant_training_id":b} for a,b in sorted(unique)],
              "episode_ids":sorted({eid for row in rows for eid in row.get("episode_ids",[])}),
              "population_verdict_id":identity({"group":group,"training_pairs":sorted(unique)})}
        if len(rows)<required_blocks:
            result.append({**base,"status":"population_pending","native_alarm":None});continue
        if group[0]=="RLMutation":
            x=[r["original_mean_return"] for r in rows];y=[r["mutant_mean_return"] for r in rows]
            native=rlmutation_distribution(x,y)
            result.append({**base,"status":"complete","native":native,"native_alarm":native["native_killed"],
                           "paired_signflip_p_value":exact_paired_mean(x,y),
                           "multiplicity":"Raw source p-values; root analysis defines Holm families across operators/environments"})
        else:
            def kr(items):
                eligible=[r for r in items if not r["excluded_original_weaker"]]
                return sum(r["native_pair_killed"] for r in eligible)/len(eligible) if eligible else None
            killability=kr([r["training_replay"] for r in rows])
            trivial=[r["triviality_mutant_failure_fraction"] for r in rows if r["triviality_mutant_failure_fraction"] is not None]
            # Source Section IV.B.2: average across pairs of mutant failures
            # on the subset where the original succeeded; strict >90% is trivial.
            reliable=all(r["triviality_mutant_failure_fraction"] is not None for r in rows)
            triviality=float(np.mean(trivial)) if trivial else None
            suites={name:kr([r["suites"][name]["binary"] for r in rows]) for name in ("weak","strong")}
            killable=killability is not None and killability>=0.5
            nontrivial=triviality is not None and triviality<=0.9 and reliable
            sensitivity=(max(0,suites["strong"]-suites["weak"])/suites["strong"]
                         if killable and nontrivial and suites["strong"] and suites["weak"] is not None else None)
            result.append({**base,"status":"complete" if reliable else "complete_inconclusive_triviality_no_original_success",
                           "killability_rate":killability,"killable":killable,
                           "likely_equivalent_within_declared_exposure":not killable,
                           "triviality_diagnostic":triviality,"triviality_established":reliable,
                           "killing_rates":suites,"sensitivity":sensitivity,"native_alarm":None,
                           "reason":"Native triviality is undefined where an original has no successful training replay cases" if not reliable else None})
    return result


def run_native(framework,ctx,state=None):
    dispatch={"AdaStop":run_adastop,"F-Oracle":run_foracle,"CUSUM-RL":run_cusum,
              "AlphaTest":run_alphatest,"RLMutation":run_rlmutation,"μPRL":run_muprl}
    return dispatch[framework](ctx,state)
