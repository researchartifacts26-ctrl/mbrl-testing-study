"""Finite, dependency-aware campaign orchestration. Shared source is read-only."""
from __future__ import annotations
import copy
import inspect
import json
import os
import platform
import shutil
import time
import traceback
import zipfile
from pathlib import Path
import numpy as np
from .config import FRAMEWORKS, NATIVE, LEARNING, default_config, validate_config, scientific_config, resolve_agents_root, planned_units
from .io import IntegrityError, digest, file_hash, load_envelope, save_envelope, write_json, read_json
from .persistence import UnitStore
from .progress import Progress, hardware_info, memory_snapshot
from .context import ExperimentContext, BudgetExhausted, normalize_result

SHARED_PREPARATION_FRAMEWORKS = {"DLBT", "GMBT", "Indago"}


def assigned_worker_index(config, framework, unit_id):
    """Give shared mutable producers one owner, then shard independent units."""
    count = int(config["worker_count"])
    if framework in LEARNING:
        owner = int(config["native"].get("learning_owner_index", 0))
    elif framework in SHARED_PREPARATION_FRAMEWORKS:
        owner = int(config.get("preparation_owner_index", 0))
    else:
        return int(unit_id, 16) % count
    if not 0 <= owner < count:
        raise ValueError("A declared preparation/learning owner is outside worker_count")
    return owner


def package_root():
    return Path(__file__).resolve().parents[2]


def source_manifest():
    root = package_root()
    files = {}
    for sub in ("src", "vendor"):
        for path in sorted((root / sub).rglob("*")):
            if path.is_file() and path.suffix in {".py", ".json"} and "__pycache__" not in path.parts:
                files[str(path.relative_to(root))] = file_hash(path)
    return {"files": files, "source_id": digest(files)}


def study_root(config):
    return Path(config["project_root"]) / config["task"] / config["study_id"]


def save_diagnostics(root, extra=None, name="MuZero_LunarLander_Preflight_Diagnostics.zip"):
    root = Path(root)
    target = root / name
    files = [p for p in root.rglob("*") if p.is_file() and p != target and p.suffix in {".json", ".txt", ".md", ".csv"}]
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, str(path.relative_to(root)))
        for path in extra or []:
            if Path(path).is_file():
                archive.write(path, "source/" + Path(path).name)
    return target


def budget_table(config):
    from .native_frameworks import declared_native_evaluation_caps
    native_caps = declared_native_evaluation_caps(config)
    rows = []
    for framework in FRAMEWORKS:
        native_unit = framework in LEARNING or framework == "CUSUM-RL"
        paired_validation = framework not in NATIVE and framework not in {"DLBT", "FS"}
        rows.append({"framework": framework,
                     "charged_physical_execution_cap": native_caps[framework] if native_unit else config["episode_budget"],
                     "common_endpoint_physical_cap": config["episode_budget"],
                     "execution_scope": "native_population_or_adaptation" if native_unit else "inference_or_property_assay",
                     "historical_lunarlander_cap": 300, "actual_prefixes": config["prefixes"],
                     "tester_repetitions": 10, "common_endpoint_cap_is_increase": config["episode_budget"] > 300,
                     "native_cap_comparable_to_historical_episode_cap": False if native_unit else None,
                     "native_learning_budget_separate": framework in LEARNING,
                     "native_property_or_population_units_separate": framework in {"DLBT", "FS", "AdaStop", "CUSUM-RL", "F-Oracle", "RLMutation", "μPRL"},
                     "matched_validation_cap_separate": config["validation"]["max_extra_executions_per_unit"] if paired_validation else 0,
                     "matched_validation_scope": "eligible ordinary or observation/action-intervention episodes" if paired_validation else "native claims/property windows have distinct validation requirements",
                     "all_source_followup_initialization_probe_executions_charged": True})
    return rows


def make_workload_plan(config, subject_manifest=None):
    manifest = subject_manifest or {"subject_id": "unverified", "checkpoint_sha256": config["subject"].get("checkpoint_sha256")}
    units = planned_units(config)
    plan = {"schema": "lunar_workload_v1", "subject": manifest,
            "production_execution_is_authorized_by_request": True,
            "scientific_profile_frozen": config["profile_frozen"],
            "full_base_retraining_scheduled": False,
            "unique_prerequisites": [
                {"name": "subject_import", "consumers": FRAMEWORKS, "reuse": "one verified local staged checkpoint and resident network per worker", "required_files": "inference weights, effective config and source; replay/optimizer not required for inference"},
                {"name": "chronological_training_history", "consumers": ["Indago", "STARLA"], "required_consumers": ["Indago"], "optional_consumers": ["STARLA"], "default_STARLA_path": "source-permitted physically executed initialization episodes; missing historical training logs do not block this alternative", "reuse": "immutable provenance-matched logs; must precede held-out tests", "status": "external evidence checked at runtime"},
                {"name": "CUSUM_trajectory_bank", "consumers": ["CUSUM-RL"], "reuse": "identified independent dataset blocks with action/support evidence", "status": "source-dependent preconditions checked"},
                {"name": "native_learning_bank", "consumers": ["RLMutation", "μPRL", "F-Oracle", "AlphaTest"], "reuse": "exact learner/checkpoint/seed/operator/data/config stream identity; no framework-name duplication"}],
            "nominal_500_product_not_native_budget": len(units)*config["episode_budget"],
            "planned_units": units, "budget_table": budget_table(config),
            "runtime_estimate": {"status": "unknown_until_profile", "not_a_speedup_claim": True},
            "memory_estimate": {"status": "unknown_until_profile", "measurement": "Profile saves process RSS, process lifetime peak RSS, Torch CUDA allocator snapshots and resident model parameter bytes", "limit": "Bounded probe measurements do not bound all tester archives, replay or full-campaign RAM"},
            "disk_estimate": "Measured trace bytes per executed profile episode, then extrapolated; model recipes avoid full copies",
            "cost_equation": "unique preparation + unique native learning + fresh execution + independent validation + persistence/recovery",
            "first_repetition_native_blocks": [config["native"].get("first_block", 1)],
            "production_native_blocks": list(range(1, config["native"].get("training_blocks", 10)+1))}
    from .search_frameworks import settings_for, SEARCH_FRAMEWORKS
    plan["effective_search_settings"] = {name:{**settings_for(name), **config.get("framework_settings",{}).get(name,{})} for name in SEARCH_FRAMEWORKS}
    try:
        from .native_frameworks import native_plan
        plan["native_learning"] = native_plan(config, manifest)
    except (ImportError, KeyError, TypeError, ValueError) as exc:
        plan["native_plan_status"] = {"status": "not_resolved", "reason": str(exc)}
    plan["physical_workload_bounds"] = declared_physical_workload(config, units, plan.get("native_learning"))
    plan["maximum_testing_attempts_if_every_planned_unit_eligible"] = plan["physical_workload_bounds"]["primary_physical_cap_sum"]
    plan["worker_ownership"] = {"learning_owner_index":int(config["native"].get("learning_owner_index",0)),
        "shared_preparation_owner_index":int(config.get("preparation_owner_index",0)),
        "shared_preparation_frameworks":sorted(SHARED_PREPARATION_FRAMEWORKS),
        "remaining_jobs":"unit_id modulo worker_count",
        "cross_account_assets":"Only verified immutable exports/imports share artifacts; matching MyDrive path strings do not share writable state",
        "coordination":"explicit ownership; no cross-account Drive filesystem locks"}
    return plan


def declared_physical_workload(config, units=None, native=None):
    """Finite prospective caps derived from implemented procedures, not results.

    All eighteen rows remain present. Missing source artifacts can prevent work;
    these arithmetic bounds never turn a blocked pipeline into an executed one.
    """
    from .native_frameworks import declared_native_evaluation_caps, default_settings
    from .native_learning import learning_settings, operator_configurations
    from .search_frameworks import settings_for
    units = planned_units(config) if units is None else units
    native_caps = declared_native_evaluation_caps(config)
    rows = []
    for name in FRAMEWORKS:
        selected = [u for u in units if u["framework"] == name]
        n = len(selected)
        native_unit = name in LEARNING or name == "CUSUM-RL"
        physical_cap = int(native_caps[name] if native_unit else config["episode_budget"])
        procedure_per_unit = physical_cap
        shared_preparation = 0
        note = "Declared physical cap; source-specific early stopping and missing prerequisites can reduce actual execution"
        if name == "NR-RL":
            cfg = {**settings_for(name), **config.get("framework_settings",{}).get(name,{})}
            procedure_per_unit = min(physical_cap, int(cfg["starts"])*(1+18*len(cfg["strengths"])))
            note = "Controls plus 18 observation/action perturbation profiles per strength and start"
        elif name == "FS":
            cfg = {**settings_for(name), **config.get("framework_settings",{}).get(name,{})}
            procedure_per_unit = min(physical_cap,int(cfg["property_cases"])) if cfg.get("run_study_muzero_properties",True) else 0
            note = "Study-added one-decision properties only; no established native FS-to-MuZero specification mapping"
        elif name == "DLBT":
            cfg = {**settings_for(name), **config.get("framework_settings",{}).get(name,{})}
            procedure_per_unit = max(0,physical_cap-2*int(cfg["learning_per_arm"]))
            distinct_conditions = {u["condition"] for u in selected}
            shared_preparation = int(cfg["learning_per_arm"])*len(distinct_conditions|{"clean"}) if n else 0
            note = "Fresh safety executions after the reserved abstraction budget, plus each compatible condition's shared abstraction collected once"
        counterfactual_units = sum(u["condition"] not in {"clean","native_learning","offline_stationarity"} for u in selected)
        counterfactual_possible = name not in NATIVE and name not in {"DLBT","FS"}
        validation_cap = int(config["validation"]["max_extra_executions_per_unit"]) if counterfactual_possible and config["validation"]["matched_clean_for_all_fault_episodes"] else 0
        rows.append({"framework":name,"planned_units":n,"primary_cap_per_unit":physical_cap,
            "primary_cap_sum":n*physical_cap,"procedure_fresh_executions_per_unit_bound":procedure_per_unit,
            "shared_preparation_physical_executions_bound":shared_preparation,
            "procedure_execution_sum_bound_before_recovery":n*procedure_per_unit+shared_preparation,
            "counterfactual_eligible_unit_count":counterfactual_units if counterfactual_possible else 0,
            "counterfactual_cap_per_eligible_unit":validation_cap,
            "counterfactual_physical_cap_sum":counterfactual_units*validation_cap,
            "counterfactual_case_count_bound_before_recovery":counterfactual_units*min(validation_cap,procedure_per_unit),
            "scope_note":note})
    # Counting declared recipes does not invent a checkpoint or asset ID.
    # Actual job identities are resolved by native_plan once provenance exists.
    learning = learning_settings(config)
    ops = operator_configurations(config.get("native",{}))
    recipes = {digest(None):None}
    for values in ops.values():
        recipes.update({digest(value):value for value in values})
    blocks = int(learning["training_blocks"])
    physical_jobs = blocks*sum(value is None or value.get("operator") != "NEI" for value in recipes.values())
    derived_assets = blocks*sum(value is not None and value.get("operator") == "NEI" for value in recipes.values())
    fs = {name:{**default_settings(name),**config.get("framework_settings",{}).get(name,{})} for name in ("AlphaTest","F-Oracle","RLMutation")}
    lazy_jobs = max(0,int(fs["AlphaTest"]["max_points"])-1)*int(fs["AlphaTest"]["adaptation_restarts"])*int(config["tester_repetitions"])
    lazy_jobs += int(fs["F-Oracle"]["intended_policies"])*blocks + int(fs["RLMutation"]["max_higher_order_mutants"])*blocks
    max_episodes = (physical_jobs+lazy_jobs)*int(learning["training_episodes"])
    max_updates = max_episodes*int(learning["updates_per_episode"])
    if native is not None:
        physical_jobs = sum(j.get("physical_new_episodes",0)>0 for j in native["unique_jobs"])
        derived_assets = sum(j.get("exact_prefix_reuse",False) for j in native["unique_jobs"])
        max_episodes = int(native["maximum_total_learning_episodes"])
        max_updates = int(native["maximum_total_learning_updates"])
    primary = sum(r["primary_cap_sum"] for r in rows)
    validation = sum(r["counterfactual_physical_cap_sum"] for r in rows)
    return {"kind":"prospective_finite_resource_bounds_not_completed_work", "rows":rows,
        "primary_physical_cap_sum":primary,
        "procedure_execution_bound_before_recovery":sum(r["procedure_execution_sum_bound_before_recovery"] for r in rows),
        "counterfactual_physical_cap_sum":validation,
        "counterfactual_case_bound_before_recovery":sum(r["counterfactual_case_count_bound_before_recovery"] for r in rows),
        "primary_plus_counterfactual_physical_cap_sum":primary+validation,
        "base_unique_new_learning_jobs":physical_jobs,
        "derived_exact_prefix_assets_without_new_learning":derived_assets,
        "lazy_new_learning_jobs_upper_bound":lazy_jobs,
        "maximum_new_selfplay_episodes":max_episodes,
        "maximum_new_optimizer_updates":max_updates,
        "native_asset_identities_resolved":native is not None,
        "total_including_native_selfplay_episode_ceiling":primary+validation+max_episodes,
        "assumptions":["All declared scientific prerequisites become eligible; this does not claim they currently exist",
            "Independent validation consumes its own finite physical cap, including interrupted attempts",
            "Shared preparation is reused only under compatible identities and single-owner scheduling",
            "Lazy adaptation points are distinct in the upper bound; exact compatible identities may reduce work",
            "Optimizer fitting, persistence, imports, native population statistics and simulator/model failures are separate costs"]}


def _subject_manifest(subject):
    value = getattr(subject, "subject_manifest", getattr(subject, "manifest", {}))
    return value() if callable(value) else value


def profile_workload_projection(config, measured_episodes, bounds):
    """Transparent scenarios from actual profile measurements, never a promise.

    Compressed full traces have a fixed envelope as well as a per-step payload.
    Thus both observed-length and linear horizon scenarios are provided. Neither
    is a confidence interval or a guaranteed upper bound on eventual disk use.
    """
    samples = [r for r in measured_episodes if r.get("steps", 0) > 0 and
               r.get("seconds", -1) >= 0 and r.get("bytes", 0) > 0]
    if not samples:
        return {"status":"unmeasured", "physical_workload_bounds":bounds,
                "reason":"No nonempty development execution has both measured time and compressed trace bytes"}
    seconds_per_action = [r["seconds"]/r["steps"] for r in samples]
    bytes_per_action = [r["bytes"]/r["steps"] for r in samples]
    bytes_per_episode = [r["bytes"] for r in samples]
    horizon = int(config["horizon"])
    def observed_range(values, scale=1):
        return [float(min(values)*scale), float(max(values)*scale)]
    def scenario(count):
        action_scale = int(count)*horizon
        return {"physical_executions":int(count), "steps_per_execution_assumption":horizon,
                "serial_execution_seconds_at_horizon":observed_range(seconds_per_action,action_scale),
                "serial_execution_days_at_horizon":observed_range(seconds_per_action,action_scale/86400),
                "compressed_trace_GB_if_sampled_episode_lengths_recur":observed_range(bytes_per_episode,count/1e9),
                "compressed_trace_GB_linear_horizon_scenario":observed_range(bytes_per_action,action_scale/1e9)}
    primary = int(bounds["primary_physical_cap_sum"])
    validation = int(bounds["counterfactual_physical_cap_sum"])
    procedure = int(bounds["procedure_execution_bound_before_recovery"])
    matched_cases = int(bounds["counterfactual_case_bound_before_recovery"])
    return {"status":"measured_development_extrapolation", "physical_workload_bounds":bounds,
        "sample_count":len(samples), "sampled_episode_steps":[int(r["steps"]) for r in samples],
        "measured_episode_length_range":observed_range([r["steps"] for r in samples]),
        "measured_episode_wall_seconds_per_action_range":observed_range(seconds_per_action),
        "measured_compressed_trace_bytes_per_episode_range":observed_range(bytes_per_episode),
        "measured_compressed_trace_bytes_per_action_range":observed_range(bytes_per_action),
        "primary_cap_scenario":scenario(primary),
        "independent_validation_cap_scenario":scenario(validation),
        "combined_physical_cap_scenario":scenario(primary+validation),
        "procedure_and_case_count_scenario_before_recovery":scenario(procedure+matched_cases),
        "additional_native_selfplay_episode_ceiling":bounds["maximum_new_selfplay_episodes"],
        "additional_native_optimizer_update_ceiling":bounds["maximum_new_optimizer_updates"],
        "scope":"Prospective complete eighteen-method matrix; selected invocation subsets and scientifically blocked pipelines execute less",
        "interpretation":[
            "Ranges are the minimum and maximum observed profile rates, not confidence intervals or runtime guarantees",
            "The full-horizon scenario assigns every physical attempt the task horizon; property windows and early terminals are shorter",
            "Serial durations are computational work scenarios; worker speedup, GPU gains and Colab session availability are unmeasured",
            "Trace storage is only a partial subtotal: optimizer/replay snapshots, algorithm state, shared datasets, manifests and exports are excluded",
            "Linear trace scaling assumes the measured compression/payload rate persists; it is not a guaranteed disk upper bound",
            "Native self-play/optimizer work and tester fitting remain additional costs; this clean-controller sample cannot establish their durations",
            "Interrupted attempts may consume caps without a complete trace; repeated imports, persistence, analysis and recovery time are excluded"]}


def _recover(config, progress, purpose):
    from .subject import recover_subject
    root = resolve_agents_root(config)
    profile = copy.deepcopy(config["subject"])
    profile["horizon"] = config["horizon"]
    profile["performance_threshold"] = float(config["oracle"]["legacy_threshold"])
    profile["primary_oracle"] = "physical_terminal" if config["oracle"]["common_failure"] == "crash_or_out_of_bounds" else "historical_return50"
    return recover_subject(root, Path(config["local_work_root"]) / "restored", profile,
                           device=config["device"], progress=progress, purpose=purpose)


def preflight(config, progress=None):
    config = validate_config(copy.deepcopy(config))
    root = study_root(config) / "reviews" / "preflight"
    root.mkdir(parents=True, exist_ok=True)
    progress = progress or (lambda *a, **kw: None)
    report = {"mode": "preflight", "task": config["task"], "at": time.time(), "hardware": hardware_info(),
              "source": source_manifest(), "configuration": config, "production_executed": False,
              "historical_checkpoint_tested_locally_by_package_author": False}
    subject = None
    try:
        progress(phase="artifact_verification")
        from .provenance import inventory_subject
        report["selected_subject_inventory"] = inventory_subject(resolve_agents_root(config))
        subject = _recover(config, progress, "preflight")
        report["subject"] = _subject_manifest(subject)
        progress(phase="preflight_component_verification")
        report["component_verification"] = subject.verify_components(progress=progress)
        report.update(status="restored", subject=_subject_manifest(subject))
    except Exception as exc:
        report.update(status="blocked", error={"type": type(exc).__name__, "message": str(exc)}, traceback=traceback.format_exc())
        if getattr(exc, "component_report", None) is not None:
            report["component_verification"] = exc.component_report
        # A failed post-load check must never leak a usable subject to run(),
        # which otherwise could enter profiling or production after a blocked report.
        subject = None
        report["next_step"] = "Inspect the exact missing evidence in this diagnostic. No random model, environment upgrade, filename-digit selection or silent source reconstruction is permitted."
    manifest = report.get("subject")
    report["workload_plan"] = make_workload_plan(config, manifest)
    write_json(root / "preflight_report.json", report)
    write_json(root / "workload_plan.json", report["workload_plan"])
    write_json(root / "budget_table.json", report["workload_plan"]["budget_table"])
    zip_path = save_diagnostics(root)
    print(f"Preflight {report['status']}. Diagnostic ZIP: {zip_path}", flush=True)
    return report, subject


def profile(config, subject, progress):
    root = study_root(config) / "development" / ("profile_" + str(int(time.time())))
    root.mkdir(parents=True, exist_ok=True)
    spec = config["profile"]
    from .context import _controller_identity
    started = time.monotonic()
    memory_before = memory_snapshot()
    results = []
    progress(phase="development_device_comparison", condition="clean", completed_steps=0)
    device_profile = subject.profile_devices(max_actions=8) if hasattr(subject, "profile_devices") else {"status":"unavailable"}
    write_json(root / "device_comparison.json", device_profile)
    actions_left = int(spec["max_policy_actions"])
    for i in range(int(spec["max_episodes"])):
        if actions_left <= 0:
            break
        seed = int(spec["seed"])+i
        case = {"seed": seed, "parameters": {}}
        window = min(config["horizon"], actions_left)
        intervention = {"native_window_steps": window} if window < config["horizon"] else None
        tick = time.monotonic()
        result = subject.run_episode(case, condition="clean", policy_seed=seed+1000,
                                    intervention=intervention, progress=progress)
        result = normalize_result(result, case, "clean", {"policy_origin": "primary_subject"})
        result["development_only"] = True
        result["wall_seconds"] = time.monotonic()-tick
        actions_left -= len(result["actions"])
        save_envelope(root / f"probe_{i:02d}.json.gz", result)
        results.append({"steps": len(result["actions"]), "seconds": result["wall_seconds"],
                        "bytes": (root / f"probe_{i:02d}.json.gz").stat().st_size,
                        "episode_cost_breakdown":result.get("cost",{}),
                        "full_horizon_permitted": intervention is None})
    total_steps = sum(r["steps"] for r in results)
    timing = [r["seconds"]/r["steps"] for r in results if r["steps"]]
    planning_rates = [r["episode_cost_breakdown"]["agent_inference_planning_seconds"]/r["steps"]
                      for r in results if r["steps"] and "agent_inference_planning_seconds" in r["episode_cost_breakdown"]]
    tester_fit = {"status":"no_observed_states", "development_only":True}
    if results:
        from .search_support import RND
        first_probe = load_envelope(root/"probe_00.json.gz")
        observed = np.asarray(first_probe["observations"], dtype=np.float32).reshape(-1,8)[:32]
        if len(observed):
            fit_tick = time.monotonic()
            predictor = RND(int(spec["seed"])+100)
            predictor.observe(observed)
            tester_fit = {"status":"measured", "method":"CureFuzz RND representative fitting",
                "updates":len(observed), "wall_seconds":time.monotonic()-fit_tick,
                "data_role":"development profile observations only", "not_reused_in_production":True,
                "scope_limit":"does not estimate all eighteen methods' fitting costs"}
    learning_probe = {"status": "not_requested", "development_only": True}
    if int(spec.get("max_learning_updates", 0)) > 0:
        from .native_frameworks import learning_settings
        from .native_learning import make_job_spec, ensure_learning_asset
        bounded = learning_settings(config)
        bounded.update(training_episodes=int(spec.get("max_learning_episodes",1)),
                       updates_per_episode=int(spec["max_learning_updates"]),
                       checkpoint_updates=1, development_only=True)
        if bounded["training_episodes"] != 1:
            raise ValueError("The development learning probe is bounded to one complete episode; changing it needs an explicit new probe definition")
        job = make_job_spec(_subject_manifest(subject), bounded, int(spec["seed"])+50000)
        learning_tick = time.monotonic()
        progress(phase="development_learning_probe", reused=False)
        try:
            asset = ensure_learning_asset(subject, job, root/"disposable_learning", progress=progress,
                        stop_after_updates=int(spec["max_learning_updates"]), allow_new_learning=True)
            learning_probe = {"status": asset["status"], "development_only": True,
                "wall_seconds":time.monotonic()-learning_tick, "episodes":asset.get("episodes"),
                "updates":asset.get("updates"), "training_instance_id":job["training_instance_id"],
                "origin": "disposable clone of recovered checkpoint; fresh declared optimizer/replay",
                "not_a_convergence_claim": True, "not_used_in_production": True}
        except Exception as exc:
            learning_probe = {"status":"blocked", "error_type":type(exc).__name__, "reason":str(exc),
                "observed_seconds_lower_bound":time.monotonic()-learning_tick, "development_only": True}
    report = {"mode": "profile", "subject": _subject_manifest(subject), "hardware": hardware_info(),
              "development_only": True, "predeclared_budget": spec, "results": results,
              "observed_wall_seconds": time.monotonic()-started, "cold_restore_included": False,
              "learning_probe": learning_probe,
              "planning_seconds_per_action_range": [min(planning_rates), max(planning_rates)] if planning_rates else None,
              "episode_wall_seconds_per_action_range": [min(timing), max(timing)] if timing else None,
              "full_episode_upper_horizon_seconds_extrapolated": [config["horizon"]*min(timing), config["horizon"]*max(timing)] if timing else None,
              "measured_total_actions": total_steps,
              "device_comparison": device_profile,
              "representative_tester_fit": tester_fit,
              "speedup_vs_historical": None, "speedup_reason": "No comparable paired historical timing benchmark",
              "one_gpu_worker_default": True, "batching_enabled": False,
              "cpu_worker_scaling": "unmeasured; adding workers requires independent jobs and memory/time profiling"}
    report["memory_observations"] = {"before_profile": memory_before, "after_profile": memory_snapshot(),
        "resident_model_parameter_bytes": sum(p.numel()*p.element_size() for p in subject.network.parameters()) if hasattr(subject, "network") else None,
        "limit": "Model parameter bytes exclude activations, search trees, tester state, optimizer/replay and Python overhead; observed probe memory is not a full-campaign bound"}
    plan = make_workload_plan(config, _subject_manifest(subject))
    report["workload_projection"] = profile_workload_projection(config, results, plan["physical_workload_bounds"])
    write_json(root / "profile_report.json", report)
    write_json(study_root(config) / "reviews" / "latest_profile.json", report)
    print("Saved actual profile:", root / "profile_report.json", flush=True)
    return report


def freeze_study(config, subject):
    root = study_root(config)
    root.mkdir(parents=True, exist_ok=True)
    subject_def = _subject_manifest(subject)
    # Transient paths/device placement are recorded but must not define identity.
    subject_id = subject_def.get("subject_id", digest(subject_def))
    manifest = {"protocol": config["protocol"], "task": config["task"], "study_id": config["study_id"],
                "source": source_manifest(), "scientific_config": scientific_config(config),
                "subject_id": subject_id, "subject": subject_def}
    manifest["study_fingerprint"] = digest({k:v for k,v in manifest.items() if k != "subject"})
    path = root / "manifest.json"
    if path.exists():
        old = read_json(path)
        if old["study_fingerprint"] != manifest["study_fingerprint"]:
            raise IntegrityError("Scientific configuration/source/subject changed: preserve previous results and choose a distinct study_id")
        return old
    write_json(path, manifest)
    write_json(root / "expected_units.json", planned_units(config))
    write_json(root / "workload_plan.json", make_workload_plan(config, subject_def))
    return manifest


def validate_counterfactuals(ctx):
    if ctx.condition in {"clean", "native_learning", "offline_stationarity"}:
        return {"complete": True, "status": "not_applicable"}
    identity = dict(ctx.store.identity, unit_id=ctx.store.identity["unit_id"]+"_validation", role="independent_validation")
    validation_store = UnitStore(ctx.study_root / "validation_units" / ctx.store.identity["unit_id"], identity)
    known = {}
    for i in range(len(validation_store.head["events"])):
        event = validation_store.read(i)
        if event.get("record_type") != "counterfactual":
            raise IntegrityError("Unexpected record in independent validation history")
        if event["fault_episode_id"] in known:
            raise IntegrityError("Duplicate counterfactual history for one faulty episode")
        known[event["fault_episode_id"]] = event
    attempts_path = validation_store.root / "physical_attempts.json.gz"
    attempts = load_envelope(attempts_path) if attempts_path.exists() else []
    changed = False
    for attempt in attempts:
        if attempt.get("identity_hash") != digest(identity):
            raise IntegrityError("Independent validation attempt belongs to another identity")
        if attempt["status"] == "started":
            committed = known.get(attempt["fault_episode_id"])
            if committed is not None and committed.get("validation_attempt_id") == attempt["attempt_id"]:
                attempt.update(status="finished", observed_seconds_lower_bound=committed["wall_seconds"],
                               reconciled_from_durable_counterfactual=True, timing_complete=True)
            else:
                attempt.update(status="interrupted_unknown_outcome", agent_failure=None, timing_complete=False)
            changed = True
    # Preserve older committed validation exports if they predate attempt logs:
    # their recorded completed executions still consume the physical cap.
    logged = {a["fault_episode_id"] for a in attempts if a["status"] == "finished"}
    for fault_id, row in known.items():
        if fault_id not in logged:
            attempts.append({"index":len(attempts)+1, "identity_hash":digest(identity),
                "attempt_id":row.get("validation_attempt_id",digest({"legacy_committed":fault_id})),
                "fault_episode_id":fault_id, "status":"finished", "agent_failure":None,
                "observed_seconds_lower_bound":row.get("wall_seconds"),
                "timing_complete":row.get("wall_seconds") is not None,
                "imported_from_committed_counterfactual":True})
            changed = True
    if changed:
        save_envelope(attempts_path, attempts)
    candidates = []
    for i in range(len(ctx.store.head["events"])):
        event = ctx.store.read(i)
        if event.get("record_type") == "episode":
            result = event["result"]
            if result.get("counterfactual_eligible", result.get("common_eligible")):
                candidates.append(event)
    expected_ids = {event["result"]["episode_id"] for event in candidates}
    if set(known) - expected_ids:
        raise IntegrityError("Validation history refers to an absent/incompatible primary episode")
    physical_cap = int(ctx.config["validation"]["max_extra_executions_per_unit"])
    executed = 0
    for event in candidates:
        result = event["result"]
        if result["episode_id"] in known:
            continue
        if len(attempts) >= physical_cap:
            break
        ctx.progress(phase="independent_validation", validation_completed=len(known))
        tick = time.monotonic()
        request = event["request"]
        replay_kwargs = copy.deepcopy(request.get("kwargs", {}))
        if any(isinstance(value,dict) and "transform_id" in value for value in replay_kwargs.values()):
            raise IntegrityError("Independent validation cannot reconstruct a callable transform from its identity alone; register a reproducible transform implementation before validating this request")
        attempt = {"index":len(attempts)+1, "identity_hash":digest(identity),
            "attempt_id":digest({"validation_unit":identity,"fault_episode":result["episode_id"],"index":len(attempts)+1}),
            "fault_episode_id":result["episode_id"], "status":"started", "started_at":time.time(),
            "episode_seed":request["input"].get("seed"), "policy_seed":request["policy_seed"],
            "agent_failure":None, "observed_seconds_lower_bound":0.0,
            "timing_complete":False, "completed_steps":0,
            "budget_scope":"independent_validation_physical_execution"}
        attempts.append(attempt)
        save_envelope(attempts_path, attempts)
        last_durable_progress = [tick]
        def validation_progress(*args, **kwargs):
            update = dict(args[0]) if args and isinstance(args[0], dict) else {}
            update.update(kwargs)
            ctx.progress(**update)
            now = time.monotonic()
            if now-last_durable_progress[0] >= min(60, float(ctx.config.get("heartbeat_seconds",30))):
                attempt["observed_seconds_lower_bound"] = now-tick
                attempt["completed_steps"] = int(update.get("step",update.get("completed_steps",attempt["completed_steps"])))
                save_envelope(attempts_path, attempts)
                invocation_id = getattr(ctx,"invocation_id",None)
                if invocation_id:
                    ctx.store.mark_elapsed(invocation_id,now-ctx.invocation_started,finished=False)
                last_durable_progress[0] = now
        try:
            clean = ctx.subject.run_episode(request["input"], condition="clean", policy_seed=request["policy_seed"],
                                           intervention=request.get("intervention"), progress=validation_progress, **replay_kwargs)
        except (KeyboardInterrupt, SystemExit):
            attempt.update(status="interrupted_unknown_outcome", observed_seconds_lower_bound=time.monotonic()-tick,
                           timing_complete=True, agent_failure=None)
            save_envelope(attempts_path, attempts)
            raise
        except Exception as exc:
            attempt.update(status="process_error", observed_seconds_lower_bound=time.monotonic()-tick,
                           timing_complete=True, agent_failure=None,
                           process_error={"type":type(exc).__name__,"message":str(exc)})
            save_envelope(attempts_path, attempts)
            raise
        clean = normalize_result(clean, request["input"], "clean", {"policy_origin": "clean_reference"})
        same_reset = result.get("reset_evidence") is not None and clean.get("reset_evidence") is not None and digest(result["reset_evidence"]) == digest(clean["reset_evidence"])
        eligible = bool(same_reset and result.get("oracle_eligible") and clean.get("oracle_eligible"))
        row = {"record_type": "counterfactual", "fault_episode_id": result["episode_id"],
               "validation_attempt_id":attempt["attempt_id"], "physical_index":attempt["index"],
               "budget_scope":"independent_validation_physical_execution",
               "fault_condition": ctx.condition, "input_id": result["input_id"], "clean": clean,
               "comparison_stratum": result.get("comparison_stratum", "ordinary_task"),
               "actual_reset_match": same_reset, "matching_reason": "verified complete reset evidence" if same_reset else "reset evidence missing or different; same integer seed alone is insufficient",
               "induced_failure": bool(result["failure"] and not clean["failure"]) if eligible else None,
               "inherited_failure": bool(result["failure"] and clean["failure"]) if eligible else None,
               "behaviour_changed": bool(result.get("actions") != clean.get("actions")) if isinstance(result.get("actions"), list) and isinstance(clean.get("actions"), list) else not np.array_equal(result.get("actions", []), clean.get("actions", [])),
               "external_truth_eligible": eligible, "wall_seconds": time.monotonic()-tick}
        validation_store.append(row)
        attempt.update(status="finished", observed_seconds_lower_bound=row["wall_seconds"],
                       timing_complete=True, completed_steps=int(clean.get("steps",len(clean.get("actions",[])))))
        save_envelope(attempts_path, attempts)
        invocation_id = getattr(ctx,"invocation_id",None)
        if invocation_id:
            ctx.store.mark_elapsed(invocation_id,time.monotonic()-ctx.invocation_started,finished=False)
        known[result["episode_id"]] = row
        executed += 1
    required = len(candidates)
    complete = len(known) == required
    summary = {"complete":complete, "status":"complete" if complete else
               ("validation_physical_cap_exhausted" if len(attempts)>=physical_cap else "validation_pending"),
               "validated":len(known), "required":required, "new_executions":executed,
               "physical_attempts":len(attempts), "declared_physical_cap":physical_cap,
               "interrupted_attempts":sum(a["status"]=="interrupted_unknown_outcome" for a in attempts),
               "process_error_attempts":sum(a["status"]=="process_error" for a in attempts),
               "truth_resolved":sum(bool(r.get("external_truth_eligible")) for r in known.values()),
               "truth_unresolved":sum(not bool(r.get("external_truth_eligible")) for r in known.values()),
               "unvalidated_fault_episode_ids":sorted(expected_ids-set(known))}
    validation_store.finish(summary)
    return summary


def run_campaign(config, subject, progress):
    if not config["profile_frozen"]:
        raise RuntimeError("The executable workload plan is saved. Review preflight/profile and freeze the scientific profile before validate_first; no long production work has started.")
    manifest = freeze_study(config, subject)
    root = study_root(config)
    if config["mode"] == "validate_first":
        selected_reps = {config["first_repetition"]}
        config["native"]["active_training_blocks"] = [config["native"].get("first_block",1)]
    else:
        selected_reps = set(config.get("selected_repetitions") or range(1,11))
        config["native"].setdefault("active_training_blocks", list(range(1,config["native"].get("training_blocks",10)+1)))
    if "preparation" in config["stages"] and "testing" not in config["stages"]:
        from .native_learning import prepare_native
        prepared = prepare_native(subject, root/"native_assets", config,
                    block_ids=config["native"]["active_training_blocks"], progress=progress)
        write_json(root/"preparation_stage_report.json", prepared)
    results = []
    for unit in planned_units(config):
        if unit["framework"] not in config["frameworks"] or unit["tester_rep"] not in selected_reps:
            continue
        if unit["condition"] not in {"native_learning", "offline_stationarity"} and unit["condition"] not in config["conditions"]:
            continue
        assigned_worker = assigned_worker_index(config, unit["framework"], unit["unit_id"])
        if assigned_worker != config["worker_index"]:
            continue
        if "testing" not in config["stages"] and not any((root/"units"/unit["unit_id"]/name).exists()
                                                        for name in ("commit.json.gz","commit.previous.json.gz")):
            results.append({**unit,"complete":False,"status":"testing_stage_not_selected"})
            continue
        identity = {**unit, "task": config["task"], "study_id": config["study_id"],
                    "study_fingerprint": manifest["study_fingerprint"], "subject_id": manifest["subject_id"],
                    "source_id": manifest["source"]["source_id"],
                    "worker_assignment": {"worker_count": config["worker_count"], "worker_index": config["worker_index"]}}
        store = UnitStore(root / "units" / unit["unit_id"], identity)
        progress(**unit, phase="unit_start")
        previous_summary = store.head.get("summary") or {}
        primary_complete = previous_summary.get("primary_complete", store.head["complete"])
        requires_validation = unit["condition"] not in {"clean", "native_learning", "offline_stationarity"} and config["validation"]["matched_clean_for_all_fault_episodes"]
        validation_complete = not requires_validation or previous_summary.get("independent_validation", {}).get("complete", False)
        if primary_complete and validation_complete:
            progress(reused=True)
            results.append({**unit, **store.head["summary"], "reused": True})
            continue
        if not primary_complete and "testing" not in config["stages"]:
            results.append({**unit,**previous_summary,"complete":False,"status":"testing_stage_not_selected"})
            continue
        ctx = ExperimentContext(config, subject, store, progress, unit, root)
        invocation = store.begin_invocation(hardware_info())
        tick = time.monotonic()
        ctx.invocation_id, ctx.invocation_started = invocation, tick
        try:
            if primary_complete:
                summary = copy.deepcopy(previous_summary)
                summary["complete"] = True
                summary["status"] = summary.get("method_status", "complete")
            elif unit["framework"] in NATIVE:
                from .native_frameworks import run_native
                summary = run_native(unit["framework"], ctx, state=ctx.state)
            else:
                from .search_frameworks import run_search
                summary = run_search(unit["framework"], ctx, state=ctx.state)
            summary = dict(summary or {})
            summary.setdefault("complete", summary.get("status") == "complete")
            summary.setdefault("status", "complete" if summary["complete"] else "pending")
            summary["primary_complete"] = summary["complete"]
            summary["method_status"] = summary["status"]
            # Flush the final algorithm state before publishing any completion marker.
            ctx.checkpoint(ctx.state or {})
            if requires_validation:
                summary["complete"] = False
                store.finish(summary)
            if "validation" in config["stages"]:
                summary["independent_validation"] = validate_counterfactuals(ctx)
            validation_complete = not requires_validation or summary.get("independent_validation", {}).get("complete", False)
            summary["complete"] = bool(summary["primary_complete"] and validation_complete)
            if summary["primary_complete"] and not validation_complete:
                summary["status"] = "validation_pending"
            store.mark_elapsed(invocation, time.monotonic()-tick, finished=True)
            store.finish(summary)
        except BudgetExhausted as exc:
            summary = {**copy.deepcopy(store.head.get("summary") or {}), "complete": False,
                       "status": "budget_exhausted_mid_native_unit", "reason": str(exc)}
            store.mark_elapsed(invocation, time.monotonic()-tick, finished=True)
            store.finish(summary)
        except (KeyboardInterrupt, SystemExit):
            store.mark_elapsed(invocation, time.monotonic()-tick, finished=True)
            progress(phase="stopped_at_recoverable_boundary")
            raise
        except Exception as exc:
            prior = copy.deepcopy(store.head.get("summary") or {})
            summary = {**prior, "complete": False,
                       "status": "validation_blocked" if prior.get("primary_complete") else "blocked",
                       "error_type": type(exc).__name__, "reason": str(exc), "traceback": traceback.format_exc()}
            store.mark_elapsed(invocation, time.monotonic()-tick, finished=True)
            store.finish(summary)
        results.append({**unit, **summary})
        write_json(root / "progress_index.json", {"updated_at": time.time(), "units_this_invocation": results,
                   "expected_unit_count": len(planned_units(config)), "note": "Committed per-unit heads are authoritative; this compact index is for monitoring"})
    if "review" not in config["stages"] and config["mode"] != "validate_first":
        return {"status":"selected_stages_finished","output_dir":str(root),"units":results}
    from .analysis import analyze
    report = analyze(root, repetitions=sorted(selected_reps), output_root=root / "reviews" / (f"rep_{min(selected_reps):02d}" if len(selected_reps)==1 else "campaign"))
    print("Review exported:", report["diagnostic_zip"], flush=True)
    if config["mode"] == "validate_first":
        print('First selected repetition has stopped for review. To continue compatible work: MODE = "continue_campaign"; keep STUDY_ID and the frozen scientific configuration. Completed compatible work is reused. Native population verdicts may remain pending until all declared blocks exist.', flush=True)
    return report


def run(config):
    config = validate_config(copy.deepcopy(config))
    if config["mode"] == "analyze_only":
        from .analysis import analyze
        return analyze(study_root(config), repetitions=config.get("selected_repetitions"))
    import torch
    torch.set_num_threads(int(config["cpu_threads"]))
    local = Path(config["local_work_root"])
    local.mkdir(parents=True, exist_ok=True)
    status = study_root(config) / "status" / f"{config['worker_id']}.json"
    with Progress(status, config["heartbeat_seconds"]) as progress:
        report, subject = preflight(config, progress)
        if config["mode"] == "preflight" or subject is None:
            return report
        if config["mode"] == "profile":
            return profile(config, subject, progress)
        return run_campaign(config, subject, progress)
