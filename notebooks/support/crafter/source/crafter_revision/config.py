"""Prospective settings. Scientific changes create a new study identity."""
from copy import deepcopy
from pathlib import Path
from .util import EvidenceError, digest

FRAMEWORKS = ("AdaStop", "F-Oracle", "CUSUM-RL", "DLBT", "QD-Testing", "STARLA",
              "Indago", "AlphaTest", "NR-RL", "SBF", "MDPFuzz", "pi-Fuzz", "GMBT",
              "CureFuzz", "RLMutation", "FS", "MDPMorph", "μPRL")
SEARCH_FRAMEWORKS = ("DLBT", "QD-Testing", "STARLA", "Indago", "NR-RL", "SBF",
                     "MDPFuzz", "pi-Fuzz", "GMBT", "CureFuzz", "MDPMorph")
NATIVE_FRAMEWORKS = tuple(x for x in FRAMEWORKS if x not in SEARCH_FRAMEWORKS)
MODES = ("preflight", "profile", "validate_first", "continue_campaign", "analyze_only")

DEFAULT = {
    "protocol": "neural_reuse_v3", "schema_version": 1,
    "study_id": "dreamerv3_crafter_revision_v1", "subject_id": "dreamerv3_crafter",
    "master_seed": 20261110, "repetitions": list(range(1, 11)), "first_rep": 1,
    "episode": {"max_steps": 540, "image_size": [64, 64], "action_count": 17,
                "prefix_max_steps": 32, "native_setup_max_steps": 540, "store_observations": True,
                "store_semantic_state": True, "mode": "eval",
                "horizon_origin": "original notebook MAX_STEPS_DEFAULT; uniform corrected profile"},
    "environment": {"reproducibility_profile": "stable_chunk_order_v1", "historical_profile": "historical_native",
                    "crafter_version": "1.2.2", "size": [64, 64], "native_time_limit": 10000,
                    "coupling_claim": "deterministic_replay_and_common_prefix_only"},
    "oracle": {"version": "crafter_external_v1", "primary": "death_or_no_achievement",
               "achievement_origin": "policy_handover",
               "minimum_distinct_achievements": 1, "stagnation_window": 200,
               "diagnostic_return_threshold": 3.0,
               "sensitivity_achievement_thresholds": [1, 2, 3],
               "framework_exemptions": [], "early_stop_on_stagnation": False},
    "budgets": {"physical_evaluations": 500, "report_prefixes": [300, 500],
                "independent_validation_episodes": 64,
                "profile_episodes": 3, "profile_max_total_steps": 1620,
                "profile_learning_updates": 0},
    "reference": {"calibration_episodes": 40, "validation_worlds": 12,
                  "discovery_failure_cases": 18, "discovery_nonfailure_cases": 3,
                  "split_namespace": "crafter_splits_v1", "training_history_manifest": None,
                  "chronological_dataset_manifest": None},
    "frameworks": {name: {} for name in FRAMEWORKS},
    "conditions": ["clean", "sham", "rssm_memory_scale", "rssm_posterior_permute"],
    "faults": {
        "clean": {"kind": "clean", "target": None, "magnitude": 0.0},
        "sham": {"kind": "sham", "target": "rssm", "magnitude": 0.0},
        "rssm_memory_scale": {"kind": "mbrl_component", "target": "rssm_transition",
                              "operator": "deterministic_state_scale", "magnitude": 0.5},
        "rssm_posterior_permute": {"kind": "mbrl_component", "target": "rssm_posterior",
                                   "operator": "categorical_rotation", "magnitude": 1},
        "encoder_token_scale": {"kind": "generic_representation", "target": "encoder",
                                "operator": "token_scale", "magnitude": 0.5},
    },
    "native_learning": {
        "origin_kind": "continuation", "training_blocks": 10, "blocks_this_invocation": [1],
        "steps": None, "max_updates": None, "allow_new_learning": False,
        "allowed_training_job_ids": [], "allowed_job_families": [], "max_new_jobs_this_invocation": 1,
        "source_training_manifest": None, "replay_manifest": None,
        "optimizer_state_required": True,
        "exposure_label": "declared_continuation_window_not_full_training_mutant",
        "population_size_note": "Ten prospective independent learning blocks; exact compatible assets reused",
        "saved_assets_manifest": None,
    },
    "execution": {"worker_id": "worker_0", "worker_index": 0, "worker_count": 1,
                  "preparation_worker_index": 0,
                  "native_blocks": None,
                  "account_label": "primary", "heartbeat_seconds": 30,
                  "durable_commit_seconds": 120, "max_uncommitted_episodes": 1,
                  "journal_snapshot_every_episodes": 25,
                  "session_stop_seconds": 22 * 3600, "reserve_seconds": 300,
                  "gpu_workers": 1, "cpu_workers": 1, "validate_device": True},
    "statistics": {"alpha": 0.05, "bootstrap_resamples": 2000,
                   "unit": "independent_tester_run_conditional_on_fixed_subject_assets",
                   "primary_metrics": ["failure_rate", "distinct_failing_cases", "failure_type_count"],
                   "pairing": "unpaired_unless_explicit_matched_block_ids",
                   "multiplicity": "Holm_within_condition_endpoint_family",
                   "allow_partial_inference": False},
    "coverage": {"version": "health_resources_position_achievement_bins_v1",
                 "resource_edges": [0.25, 0.5, 0.75], "position_edges": [0.25, 0.5, 0.75],
                 "achievement_count_edges": [1, 3, 6, 12],
                 "denominator": "observed_cells; no unsupported reachable_state_total"},
    "source": {"agents_root": None, "archive_path": None, "checkpoint_member": None,
               "source_commit": None, "source_provenance": None,
               "runtime_profile": "dreamer_cdf57090_jax0433", "trust_owned_pickle": True},
    "backend": {"source_root": "/content/dreamerv3-pinned", "platform": "cuda",
                "crafter_version": "1.2.2", "inference_cache_dir": None},
    "project_root": "/content/drive/MyDrive/mbrl-testing-revision",
    "local_work_root": "/content/mbrl_testing_revision/dreamerv3_crafter",
}


def merge(base, updates):
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merge(base[key], value)
        else:
            base[key] = deepcopy(value)
    return base


def settings(**overrides):
    result = deepcopy(DEFAULT)
    from .native import default_settings
    for name, values in default_settings().items():
        result["frameworks"][name].update(values)
    from .search import default_settings as search_settings
    for name, values in search_settings().items():
        result["frameworks"][name].update(values)
    for name, cap in {"AdaStop": 500, "FS": 40, "F-Oracle": 100,
                      "AlphaTest": 1000, "RLMutation": 12000, "μPRL": 12000}.items():
        result["frameworks"][name]["native_evaluation_cap"] = cap
    merge(result, overrides)
    if result["backend"].get("inference_cache_dir") is None:
        result["backend"]["inference_cache_dir"] = str(paths(result)["artifacts"] / "inference_cache")
    return validate(result)


def validate(config):
    if set(config["frameworks"]) != set(FRAMEWORKS):
        raise EvidenceError("The study registry must contain exactly the eighteen requested frameworks")
    if sorted(config["repetitions"]) != list(range(1, 11)):
        raise EvidenceError("Freeze ten planned repetitions; use execution selectors for partial runs")
    if config["first_rep"] not in config["repetitions"]:
        raise EvidenceError("first_rep is not in the declared repetition set")
    if config["episode"]["max_steps"] != 540:
        # A new predeclared scientific profile can use another horizon; it must be explicit.
        if not config["episode"].get("horizon_change_justification"):
            raise EvidenceError("Changing the task horizon needs an explicit scientific profile justification")
    if config["budgets"]["physical_evaluations"] != 500:
        if not config["budgets"].get("change_justification"):
            raise EvidenceError("The prospective cap is 500 physical executions")
    ex = config["execution"]
    if not 0 <= ex["worker_index"] < ex["worker_count"]:
        raise EvidenceError("worker_index must be in [0, worker_count)")
    if ex["heartbeat_seconds"] > 60 or ex["heartbeat_seconds"] <= 0:
        raise EvidenceError("Heartbeat must be positive and at most 60 seconds")
    if ex["gpu_workers"] != 1:
        raise EvidenceError("Additional GPU workers require separately verified batching semantics")
    if not set(config["conditions"]).issubset(config["faults"]):
        raise EvidenceError("Every condition needs a predeclared fault/control recipe")
    if 3 * (config["reference"]["discovery_failure_cases"] + config["reference"]["discovery_nonfailure_cases"]) > config["budgets"]["independent_validation_episodes"]:
        raise EvidenceError("Discovery validation triples exceed the declared independent budget")
    return config


def scientific_config(config):
    """Paths, worker ownership and execution selections are not scientific identities."""
    out = deepcopy(config)
    for key in ("execution", "project_root", "local_work_root", "first_rep", "runtime_hardware", "study_manifest_id"):
        out.pop(key, None)
    if "backend" in out:
        for key in ("source_root", "inference_cache_dir", "pip_cache_dir", "local_model_logdir", "reuse_inference_export"):
            out["backend"].pop(key, None)
    out["source"] = {k: v for k, v in out["source"].items()
                     if k not in ("agents_root", "archive_path", "trust_owned_pickle")}
    # A later supplied dependency or newly measured native exposure does not
    # invalidate already committed inference tests. Its content/exposure identity
    # is frozen separately in the affected framework job and native asset.
    for key in ("training_history_manifest", "chronological_dataset_manifest"):
        out["reference"].pop(key, None)
    for key in ("allow_new_learning", "allowed_training_job_ids", "allowed_job_families",
                "max_new_jobs_this_invocation", "blocks_this_invocation", "steps", "max_updates",
                "source_training_manifest", "replay_manifest", "saved_assets_manifest"):
        out["native_learning"].pop(key, None)
    return out


def paths(config):
    task = Path(config["project_root"]) / "dreamerv3_crafter" / config["study_id"]
    return {"task": task, "runs": task / "runs", "artifacts": task / "artifacts",
            "reviews": task / "reviews", "metadata": task / "metadata",
            "local": Path(config["local_work_root"]) / config["study_id"]}


def overnight_settings(**overrides):
    """New prospective study; legacy DEFAULT remains for old fixture APIs.

    The 250-policy-action cap is a declared short-horizon profile informed by
    historical capped clean calibration, not a native failure deadline.
    No old 540-step outcome is imported into this study.
    """
    profile = {
        "protocol": "crafter_applicability_v2_h250", "schema_version": 2,
        "study_id": "dreamerv3_crafter_revision_v2_h250", "master_seed": 20261124,
        "episode": {
            "max_steps": 250, "native_setup_max_steps": 250,
            "horizon_origin": "prospective_short_horizon_profile",
            "horizon_change_justification": (
                "250 policy actions chosen prospectively from the historical 40-episode "
                "clean capped mean 245.075 under H=540; a resource-bounded study profile, "
                "not the native Crafter 10000-step limit or a literature failure deadline. "
                "Setup actions are counted separately; new seeds and study identity."),
        },
        "failure_evidence": {"schema": "crafter_observed_outcomes_v2",
                             "policy_horizons": [100, 150, 200, 250],
                             "repeated_action_window": 20},
        "reference": {"split_namespace": "crafter_splits_v2_h250"},
        "budgets": {"profile_max_total_steps": 750},
        "frameworks": {"DLBT": {"setup_steps": 150, "fallback_policy": "stop",
                                "controller_version": "crafter_dlbt_finite_horizon_v2"}},
        "execution": {"online_analysis": True, "online_rollup_seconds": 120,
                      "full_review_at_end": False, "schedule": "repetition_then_framework_then_condition"},
    }
    merge(profile, overrides)
    return settings(**profile)
