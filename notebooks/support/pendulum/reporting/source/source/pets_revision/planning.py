"""Inspect exact reusable prerequisites before scheduling any long execution."""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import copy
import numpy as np
from .config import FRAMEWORKS,FAULTS,eligible_conditions,LEARNING_METHODS,NATIVE_DATA_METHODS
from .subject import PETSConfig
from .training import canonical_request,prefix_identity
from .util import digest,hash_file,read_json,atomic_json,now,plain


def source_identity():
    directory=Path(__file__).parent
    files={p.name:hash_file(p) for p in sorted(directory.glob("*.py"))}
    return digest(files),files


def freeze_adaptations(config,subject):
    from ._learning_common import base_training_request
    config.method_settings=copy.deepcopy(config.method_settings)
    indago=config.method_settings.setdefault("Indago",{})
    indago.setdefault("provenance_mode","genuine_training_transfer")
    if indago["provenance_mode"]=="genuine_training_transfer" and not indago.get("training_request"):
        donor=SimpleNamespace(config=config.method_settings.get("RLMutation",{}),clean_subject=subject,training_block=1,study_config=config)
        indago["training_request"]=base_training_request(donor,block=1)
    return config


def build_workload_plan(config,subject=None,profile=None):
    # A dry preview must never freeze an assumed architecture into the caller's
    # later real-checkpoint configuration. Runtime adaptation is explicit.
    config=copy.deepcopy(config)
    from .methods_learning import DEFAULTS as LDEFAULTS,prerequisite_plan,planned_training_requests
    from .methods_guided import workload_plan as guided_plan
    from .methods_fuzz import workload_for_fuzz
    source_id,source_files=source_identity()
    restored=subject is not None
    if subject is None:
        subject=SimpleNamespace(cfg=PETSConfig(),checkpoint_hash=config.expected_checkpoint_sha256,
                                model_id="unverified_expected_historical_checkpoint",subject_id="unverified",
                                normalization={"kind":"identity"})
    freeze_adaptations(config,subject)
    index_path=Path(config.project_root)/"agents/pets/pendulum/native_learning/training_index.json"
    assets=read_json(index_path)["assets"] if index_path.exists() else {}
    requests={}
    for name in ["RLMutation","μPRL","F-Oracle"]:
        if name not in config.frameworks:continue
        settings=config.method_settings.get(name,{})
        blocks=range(1,int(settings.get("native_blocks",LDEFAULTS[name].get("native_blocks",1)))+1) if name=="F-Oracle" else config.native_blocks
        for block in blocks:
            ctx=SimpleNamespace(framework=name,config=settings,clean_subject=subject,training_block=block,study_config=config)
            for raw in planned_training_requests(ctx,name,block):
                effective=canonical_request(raw,config,source_id,subject);tid=digest(effective)
                row=requests.setdefault(tid,{"training_instance_id":tid,"request":effective,"consumer_request":raw,
                    "consumers":[],"existing_complete_asset":assets.get(tid,{}).get("status")=="complete",
                    "prefix_reuse_eligible":any(o.get("operator")=="NEI" for o in effective["operators"]),
                    "training_block":block,"source_rationale":"See source-to-code ledger for real learner site and native population unit"})
                if name not in row["consumers"]:row["consumers"].append(name)
    if "Indago" in config.frameworks and config.method_settings["Indago"].get("training_request"):
        raw=config.method_settings["Indago"]["training_request"]
        effective=canonical_request(raw,config,source_id,subject);tid=digest(effective)
        row=requests.setdefault(tid,{"training_instance_id":tid,"request":effective,"consumer_request":raw,
            "consumers":[],"existing_complete_asset":assets.get(tid,{}).get("status")=="complete",
            "prefix_reuse_eligible":False,"training_block":1,"source_rationale":"Actual learning history for declared predictor transfer"})
        row["consumers"].append("Indago")
    methods=[]
    guided={r["framework"]:r for r in guided_plan(config.method_settings,config.evaluation_cap)}
    fuzz=workload_for_fuzz(config.method_settings)
    if isinstance(fuzz,dict):fuzz=[{"framework":k,**v} for k,v in fuzz.items()]
    fuzz={r["framework"]:r for r in fuzz}
    for name in FRAMEWORKS:
        native=name in LEARNING_METHODS or name in NATIVE_DATA_METHODS
        if name in {"F-Oracle","AlphaTest"}:units=1
        else:units=len(config.native_blocks) if native else len(config.tester_repetitions)
        conds=eligible_conditions(name,config.conditions)
        record={"framework":name,"selected":name in config.frameworks,"conditions":conds,
            "output_unit":"native_learning_or_dataset_unit" if native else "tester_repetition",
            "independent_unit_count":units,"repetitions_do_not_mean_training_repetitions":True,
            "evaluation_cap_per_unit":config.evaluation_cap,
            "native_evaluation_separate_cap":config.native_evaluation_cap,
            "native_population_evaluation_separate_cap":config.native_population_evaluation_cap,
            "calibration_separate_cap":config.calibration_cap}
        if name in guided:record["native_budget_plan"]=guided[name]
        if name in fuzz:record["native_budget_plan"]=fuzz[name]
        if not native:
            cap=record.get("native_budget_plan",{}).get("fresh_execution_upper_bound",config.evaluation_cap)
            record["fresh_execution_upper_bound"]=units*len(conds)*cap
        methods.append(record)
    native_summary=prerequisite_plan({"method_settings":config.method_settings})
    native=native_summary.get("plans",native_summary.get("methods",[]))
    for row in requests.values():
        r=row["request"]
        row.update(environment_steps=200*(int(r["episodes"])+int(r["warmup_episodes"])),
                   optimizer_steps=int(r["episodes"])*int(r["train_batches_per_ep"])*subject.cfg.ensemble_size,
                   first_validation_required=row["training_block"]==config.first_training_block or "F-Oracle" in row["consumers"],
                   time_estimate_seconds=None,time_estimate_status="unknown_until_restored_subject_profile")
        if profile and profile.get("measurements"):
            m=profile["measurements"]
            estimate=int(r["episodes"])*m["continued_episode_seconds"]+row["optimizer_steps"]*m["dynamics_update_seconds"]
            estimate+=int(r["warmup_episodes"])*200*m["environment_step_seconds"]
            row.update(time_estimate_seconds=[estimate,2*estimate],time_estimate_status="extrapolated_operational_scenarios_not_confidence_interval",
                       measured_basis=profile["profile_id"],unestimated_components=["persistence","native_fitting","recovery","architecture-specific_training_variability"])
    for row in native:
        row["selected"]=any(c.split(".")[0] in config.frameworks for c in row.get("consumers",[]))
        row["scheduled_stages"]=[s for s in config.stages if s in {"preparation","native_population"}]
        if profile and profile.get("measurements"):
            bound=row.get("native_population_evaluation_episodes_upper_bound_including_boundary_search",row.get("native_population_evaluation_episodes_upper_bound",row.get("native_evaluation_episodes_upper_bound")))
            if bound is not None:
                row["evaluation_cost_seconds_scenario"]=bound*profile["measurements"]["clean_episode_seconds"]
                row["estimate_status"]="upper_work_count_times_one_measured_episode; not a completion-time guarantee"
    first=[r for r in requests.values() if r["first_validation_required"]]
    new=[r for r in requests.values() if not r["existing_complete_asset"]]
    totalfresh=sum(m.get("fresh_execution_upper_bound",0) for m in methods if m["selected"])
    validation_executions=len(set(["clean",*config.conditions]))*config.validation_starts if "validation" in config.stages else 0
    plan={"protocol":"neural_reuse_v3","generated_at":now(),"study_id":config.study_id,"source_id":source_id,
          "subject_restored":restored,"subject_id":subject.subject_id,"scientific_config_id":config.scientific_id,
          "source_files":source_files,"scientific_config":config.scientific(),
          "exact_static_prerequisites":list(requests.values()),"native_dependency_bounds":native,"native_workload_summary":native_summary,
          "budget_table":methods,"fault_recipes":{k:FAULTS[k] for k in config.conditions},
          "summary":{"unique_static_asset_ids":len(requests),"existing_complete_static_assets":len(requests)-len(new),
                     "new_static_assets_missing":len(new),"potential_exact_prefix_reuses":sum(r["prefix_reuse_eligible"] for r in new),
                     "new_physical_static_learning_jobs_upper_if_prefix_reuse_verified":sum(not r["prefix_reuse_eligible"] for r in new),
                     "first_validation_static_assets":len(first),"first_validation_potential_prefix_reuses":sum(r["prefix_reuse_eligible"] for r in first),
                     "first_validation_new_physical_static_jobs_upper":sum(not r["existing_complete_asset"] and not r["prefix_reuse_eligible"] for r in first),
                     "adaptive_AlphaTest_first_block_upper":3 if "AlphaTest" in config.frameworks else 0,
                     "common_testing_physical_execution_upper_bound":totalfresh,
                     "independent_panel_validation_executions":validation_executions,
                     "per_unit_counterfactual_validation_cap":config.counterfactual_per_unit,
                     "all_native_and_fitting_costs_included_in_total_bound":False,
                     "total_makespan_seconds":None,"total_makespan_reason":"Unknown until subject/fitter/learning/persistence costs and adaptive prerequisites are observed"},
          "first_validation":{"tester_rep":config.first_rep,"native_block":config.first_training_block,
                              "native_frontier_stops_after_one_changed_point":True,
                              "population_verdicts_pending_until_independent_blocks":True,
                              "training_job_ceiling":config.max_new_training_jobs_first},
          "profile":profile,"resource_notes":[
              "500 is a physical evaluation cap; it is not the cap on native training or population-level units.",
              "The N=300 analysis uses the actual prefix where reached; native paired executions remain separately identified.",
              "Static unique asset count includes NEI prefix aliases. Their compatibility must be verified at actual reuse.",
              "RLMutation higher-order and AlphaTest frontier requests are data-adaptive; each realized request is written before it starts.",
              "One active GPU worker, resident immutable subject; no claimed speedup without this task's profile.",
              "Disk estimates include full 200-step traces and retained previous checkpoints; replay snapshots grow during training."]}
    if profile and profile.get("measurements"):
        size=profile["measurements"].get("episode_evidence_bytes",0)
        plan["resource_estimates"]={"common_testing_trace_bytes_scenario":totalfresh*size,
            "single_active_model_bytes":sum(p.numel()*p.element_size() for p in subject.model.parameters()) if hasattr(subject,"model") else None,
            "native_training_storage_bytes":None,"native_storage_reason":"Depends on retained replay checkpoints and dynamic native jobs; not inferred from a weights-only checkpoint"}
    return plan


def print_plan(plan):
    s=plan["summary"]
    print("\nWORKLOAD PLAN — inspect before long execution",flush=True)
    for k,v in s.items():print(f"  {k}: {v}",flush=True)
    print("  First validation also includes shared fits, independent fault validation, one AlphaTest changed point (up to 3 continuations), and first-block native evaluation.",flush=True)
    print("  Native learning, calibration, native-population evaluation and held-out validation have separate visible budgets.",flush=True)
    if not plan["subject_restored"]:print("  BLOCKED: expected configuration only; actual checkpoint has not been restored.",flush=True)
