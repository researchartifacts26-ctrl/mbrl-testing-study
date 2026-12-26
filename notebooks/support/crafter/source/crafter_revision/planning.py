"""Inspectable eligibility and unique-work planning before expensive execution."""
from __future__ import annotations

from .config import FRAMEWORKS, SEARCH_FRAMEWORKS, scientific_config
from .util import digest, read_json
from pathlib import Path

NATIVE_ONLY = {"F-Oracle", "AlphaTest", "RLMutation", "μPRL"}
FAMILIES = {
    "AdaStop": "sequential_score_comparison", "F-Oracle": "learning_compliance",
    "CUSUM-RL": "optimal_Q_stationarity", "DLBT": "automata_learning_differential_safety",
    "QD-Testing": "quality_diversity_search", "STARLA": "genetic_episode_search",
    "Indago": "training_history_guided_search", "AlphaTest": "continual_adaptation_boundary",
    "NR-RL": "observation_robustness", "SBF": "state_based_fuzzing",
    "MDPFuzz": "sensitivity_density_fuzzing", "pi-Fuzz": "relaxation_based_metamorphic_avoidability",
    "GMBT": "generative_diffusion_search", "CureFuzz": "curiosity_guided_fuzzing",
    "RLMutation": "learning_program_mutation", "FS": "formal_property_testing",
    "MDPMorph": "metamorphic_testing", "μPRL": "mutation_adequacy",
}


def eligibility(config, subject_description=None):
    capabilities = (subject_description or {}).get("capabilities", {})
    rows = []
    for framework in FRAMEWORKS:
        if framework in NATIVE_ONLY:
            conditions = ["native"]
            native_question = "source_defined_learning_or_mutation_with_declared_origin_and_independent_blocks"
            unit = "training_block_or_population_verdict"
            prerequisites = ["complete_original_learner", "compatible_replay_and_rng", "matched_saved_native_assets_or_declared_jobs"]
        elif framework == "CUSUM-RL":
            conditions = ["native_stationarity"]
            native_question = "chronological_optimal_Q_stationarity_with_support_checks"
            unit = "chronological_dataset"
            prerequisites = ["chronological_dataset", "FQI_fit", "bootstrap_and_support_checks"]
        elif framework == "AdaStop":
            conditions = list(config["conditions"])
            native_question = "conditional_fixed_checkpoint_score_distribution_comparison"
            unit = "independent_score_comparison_trial"
            prerequisites = ["valid_independent_episode_scores", "preserved_score_order"]
        else:
            conditions = list(config["conditions"])
            native_question = "native_property" if framework == "FS" else "valid_input_generation_and_external_task_failure"
            unit = "independent_tester_trial_conditional_on_subject"
            prerequisites = ["verified_trained_subject", "valid_environment_reset"]
            if framework in {"DLBT", "GMBT", "CureFuzz"}:
                prerequisites.append("tester_model_fit")
            if framework == "Indago":
                prerequisites.append("genuine_learning_history")
            if framework == "STARLA":
                prerequisites.append("source_valid_all_action_Q_abstraction_and_policy_contract")
            if framework in {"SBF", "pi-Fuzz"}:
                prerequisites.append("complete_state_history_identity")
        for condition in conditions:
            status, reason = "requires_runtime_preflight", None
            if framework == "STARLA" and capabilities.get("native_q_vector") is False:
                status, reason = "scientifically_inapplicable_current_profile", "Native Dreamer acting has no source-defined Q action vector; logits/scalar V are not substitutes"
            elif framework == "pi-Fuzz" and not config["frameworks"].get(framework, {}).get("relaxation_contract"):
                status, reason = "unsupported_contract_in_evaluated_profile", "No justified nontrivial Crafter relaxation transform is instantiated by this adapter; this is not intrinsic framework impossibility"
            elif framework == "Indago" and not config["reference"].get("training_history_manifest"):
                status, reason = "pending_external_artifact", "Requires genuine identified learning history; frozen calibration is not equivalent"
            elif framework == "CUSUM-RL":
                status, reason = "held_native_contract_review", "Current adapter uses episode-index time; native within-trajectory time-axis equivalence and Markov/action support remain unresolved, independently of whether chronological data are linked"
            elif framework in NATIVE_ONLY:
                status, reason = "pending_native_asset_check", "Reuse genuine saved learning assets or expose the exact bounded learner job; no hidden full training"
            rows.append({"framework": framework, "family": FAMILIES[framework], "condition": condition,
                         "native_question": native_question, "output_unit": unit,
                         "statistical_unit": unit, "required_inputs": prerequisites,
                         "code_entry_point": ("crafter_revision.search.run_framework" if framework in SEARCH_FRAMEWORKS
                                              else "crafter_revision.native.run_framework"),
                         "execution_status": status, "precondition_reason": reason, "capabilities_seen": capabilities,
                         "intrinsic_framework_incompatibility_established": False,
                         "interpretation_scope": "this tested subject, task, representation, adapter, and declared artifacts",
                         "not_a_claim_of_execution": True})
    return rows


def jobs(config, subject_identity, *, reps=None, frameworks=None, conditions=None):
    wanted_f = set(frameworks or FRAMEWORKS)
    wanted_c = set(conditions) if conditions else None
    selected_reps = reps or config["repetitions"]
    rows = []
    scientific_id = digest(scientific_config(config))
    for row in eligibility(config):
        if row["framework"] not in wanted_f or (wanted_c is not None and row["condition"] not in wanted_c):
            continue
        # Native populations/chronological datasets are not ten copies of one
        # population verdict. Independent learning blocks have their own IDs.
        native_unit = row["framework"] in NATIVE_ONLY or row["framework"] == "CUSUM-RL"
        execution_reps = [config["first_rep"]] if native_unit and config["first_rep"] in selected_reps else [] if native_unit else selected_reps
        for rep in execution_reps:
            # Native block identities are independent of these tester trial IDs.
            identity = {"study_id": config["study_id"], "subject_id": config["subject_id"],
                        "model_id": subject_identity["model_id"], "scientific_config_id": scientific_id,
                        "framework": row["framework"], "condition": row["condition"], "tester_rep": int(rep),
                        "output_unit": row["output_unit"]}
            def dependency_id(value):
                if not value:
                    return None
                if isinstance(value, dict):
                    return digest(value)
                path = Path(value)
                return digest(read_json(path)) if path.is_file() else {"unresolved_external_manifest": str(path)}
            if native_unit and row["framework"] != "CUSUM-RL":
                native = config["native_learning"]
                identity["native_exposure"] = {"steps": native.get("steps"), "max_updates": native.get("max_updates"),
                                              "origin": dependency_id(native.get("source_training_manifest")),
                                              "replay": dependency_id(native.get("replay_manifest"))}
                identity["tester_rep_is_execution_anchor_only"] = True
            if row["framework"] == "Indago":
                identity["history_dataset_id"] = dependency_id(config["reference"].get("training_history_manifest"))
            if row["framework"] == "CUSUM-RL":
                identity["chronological_dataset_id"] = dependency_id(config["reference"].get("chronological_dataset_manifest"))
                identity["tester_rep_is_execution_anchor_only"] = True
            rows.append({**row, "tester_rep": int(rep), "identity": identity, "job_id": digest(identity)})
    return rows


def workload_plan(config, subject_description, *, existing=None, profile=None):
    identity = subject_description.get("identity", subject_description)
    identity.setdefault("model_id", subject_description.get("model_id", "unrestored_subject"))
    all_jobs = jobs(config, identity)
    first_jobs = jobs(config, identity, reps=[config["first_rep"]])
    eligibility_rows = eligibility(config, subject_description)
    budgets = []
    for framework in FRAMEWORKS:
        budgets.append({"framework": framework, "eligible_conditions": [r["condition"] for r in eligibility_rows if r["framework"] == framework],
                        "common_physical_execution_cap": config["budgets"]["physical_evaluations"],
                        "charged_roles": "initialization,search,probes,source,followup,native_evaluation/replay when applicable",
                        "report_prefixes": config["budgets"]["report_prefixes"],
                        "native_budget": config["frameworks"].get(framework, {}).get("native_evaluation_cap"),
                        "native_learning_budget": "separate unique job list; not multiplied by tester repetition",
                        "independent_validation_cap": config["budgets"]["independent_validation_episodes"]})
    unique = [
        {"kind": "checkpoint_import", "identity": identity.get("model_id"), "consumers": list(FRAMEWORKS),
         "execution": "once_per_runtime_with_persistent_verified_inference_cache", "full_retraining": False},
        {"kind": "calibration_reference", "episodes": config["reference"]["calibration_episodes"],
         "identity": "model+condition+environment+split+oracle", "consumers": "compatible tester fits only", "full_retraining": False},
        {"kind": "independent_fault_validation", "worlds": config["reference"]["validation_worlds"],
         "conditions": config["conditions"], "additional_clean_replay": True,
         "identity": "model+fault_recipe+environment+validation_split", "full_retraining": False},
        {"kind": "framework_discovery_validation", "sampling": "first18_distinct_failed_cases_and_first3_nonfailed_cases",
         "physical_executions_per_case": 3, "per_completed_eligible_fault_run_cap": 64,
         "scope": "independent_clean_clean_replay_fault_replay; no feedback to search", "full_retraining": False},
    ]
    native_jobs, native_error = [], None
    try:
        from .native import learning_plan
        native_jobs = learning_plan(config, identity)
    except ImportError as exc:
        native_error = str(exc)
    sample_seconds = (profile or {}).get("episode_seconds")
    eligibility_by_key = {(r["framework"], r["condition"]): r for r in eligibility_rows}
    max_physical = sum(min(config["budgets"]["physical_evaluations"],
                          config["frameworks"].get(j["framework"], {}).get("native_evaluation_cap", 500))
                       for j in all_jobs if j["framework"] not in NATIVE_ONLY and j["framework"] != "CUSUM-RL"
                       and eligibility_by_key[(j["framework"], j["condition"])]["execution_status"] == "requires_runtime_preflight")
    estimate = None
    if sample_seconds:
        lo, hi = min(sample_seconds), max(sample_seconds)
        estimate = [max_physical * lo, max_physical * hi]
    from .native_readiness_v2 import native_readiness_report
    return {"plan_id": digest({"config": scientific_config(config), "subject": identity}),
            "subject_identity": identity, "eligibility": eligibility_rows, "budget_table": budgets,
            "native_readiness_v2": native_readiness_report(config, subject_description),
            "unique_preparation": unique, "native_learning_jobs": native_jobs,
            "native_plan_error": native_error, "first_repetition": config["first_rep"],
            "first_repetition_jobs": first_jobs, "all_tester_job_count": len(all_jobs),
            "maximum_common_physical_executions": max_physical,
            "first_repetition_native_blocks": config["native_learning"].get("blocks_this_invocation", [1]),
            "native_population_schedule": "one native job per framework; independent training blocks and tester repetitions are distinct",
            "runtime_estimate_seconds": estimate,
            "estimate_status": "extrapolated_from_this_subject_profile" if estimate else "unknown_until_real_subject_profile",
            "memory_disk_estimate": {"inference_import": "measured_selected_archive_bytes_and_runtime_RSS",
                                     "replay": "unknown_until_explicit_native_manifest", "trace_storage": "measure_profile_compressed_bytes_per_episode"},
            "existing_artifacts": existing or [],
            "work_equation": "unique preparation + unique native learning + fresh tests + independent validation + persistence/recovery",
            "scope_warning": "A pending native path is not a completed native result. Genuine learning requires the declared origin, exact job selection, and explicit bounded caps; it is never replaced with weight noise."}
