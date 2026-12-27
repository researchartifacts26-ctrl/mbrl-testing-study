"""Prospective scientific settings; execution selectors do not change identity."""
from __future__ import annotations
import copy
from pathlib import Path
from .io import digest

FRAMEWORKS = ["AdaStop", "F-Oracle", "CUSUM-RL", "DLBT", "QD-Testing", "STARLA", "Indago", "AlphaTest", "NR-RL", "SBF", "MDPFuzz", "pi-Fuzz", "GMBT", "CureFuzz", "RLMutation", "FS", "MDPMorph", "μPRL"]
NATIVE = {"AdaStop", "F-Oracle", "CUSUM-RL", "AlphaTest", "RLMutation", "μPRL"}
LEARNING = {"F-Oracle", "AlphaTest", "RLMutation", "μPRL"}
COMPONENT_CONDITIONS = ["clean", "sham", "dynamics_latent_scale", "reward_sign", "value_sign", "planner_discount_zero"]


def default_config():
    return {
        "study_id": "muzero_lunarlander_revision_v1",
        "task": "muzero_lunarlander", "protocol": "neural_reuse_v3",
        "source_relative": "muzero/lunalander",
        "original_agents_root": None,
        "project_root": "/content/drive/MyDrive/mbrl-testing-revision",
        "local_work_root": "/content/mbrl_testing_revision/muzero_lunarlander",
        "mode": "preflight", "frameworks": FRAMEWORKS.copy(),
        "conditions": COMPONENT_CONDITIONS.copy(), "tester_repetitions": 10,
        "selected_repetitions": None, "first_repetition": 1,
        "stages": ["preparation", "testing", "validation", "review"],
        "worker_id": "worker_0", "worker_index": 0, "worker_count": 1,
        "base_seed": 20261112, "episode_budget": 500, "prefixes": [300, 500],
        "horizon": 1000, "heartbeat_seconds": 30,
        "device": "auto", "cpu_threads": 1,
        "profile_frozen": False, "allow_native_learning": False,
        "profile": {"max_episodes": 2, "max_policy_actions": 2000, "max_learning_updates": 2,
                    "max_learning_episodes": 1,
                    "seed": 981726, "disposable": True},
        "subject": {"checkpoint_path": None, "checkpoint_sha256": None,
                    "source_root": None, "source_commit": None, "provenance_path": None,
                    "effective_config": {}, "environment_manifest": {},
                    "subject_identity_mode": "historical_verified", "trust_checkpoint_pickle": False},
        "oracle": {"version": "lunar_terminal_v1", "legacy_threshold": 50.0,
                   "legacy_reward_unit": "Game.step reward; scale verified at preflight",
                   "common_failure": "crash_or_out_of_bounds", "horizon_is_failure": False,
                   "low_return_is_separate_diagnostic": True},
        "validation": {"matched_clean_for_all_fault_episodes": True,
                       "seed_namespace": "paired_counterfactual", "max_extra_executions_per_unit": 500},
        "native": {"training_blocks": 10, "first_block": 1,
                   "learning_scope": "continuation_window", "episodes_per_job": 10,
                   "updates_per_job": 100, "batch_size": 16, "unroll_steps": 5,
                   "td_steps": 10, "checkpoint_every_updates": 10,
                   "native_budget_requires_profile_review": True},
        "framework_settings": {},
        "analysis": {"bootstrap_resamples": 2000, "alpha": 0.05,
                     "paired_comparisons": False, "minimum_valid_runs": 2,
                     "require_ten_for_final": True},
    }


def validate_config(config):
    if len(FRAMEWORKS) != 18 or len(set(FRAMEWORKS)) != 18:
        raise AssertionError("Framework registry must have exactly eighteen entries")
    bad = set(config["frameworks"]) - set(FRAMEWORKS)
    if bad:
        raise ValueError(f"Unknown frameworks {bad}")
    if config["tester_repetitions"] != 10:
        raise ValueError("The declared revision requires ten tester repetitions")
    if config["episode_budget"] != 500 or config["horizon"] != 1000:
        raise ValueError("A budget/horizon change requires a separately declared protocol; do not silently change this profile")
    if config["oracle"]["common_failure"] not in {"crash_or_out_of_bounds", "historical_return50"}:
        raise ValueError("Choose the explicit physical-terminal or historical-return primary oracle")
    if config["mode"] not in {"preflight", "profile", "validate_first", "continue_campaign", "analyze_only"}:
        raise ValueError("Unknown execution mode")
    if not config["stages"] or set(config["stages"])-{"preparation","testing","validation","review"}:
        raise ValueError("Unknown or empty stage selector")
    if not 0 <= config["worker_index"] < config["worker_count"]:
        raise ValueError("Invalid disjoint worker partition")
    if config["worker_count"] > 1 and config["worker_id"] == "worker_0" and config["worker_index"] != 0:
        raise ValueError("Assign a unique worker_id for each worker")
    reps = config.get("selected_repetitions") or list(range(1, 11))
    if any(not 1 <= r <= 10 for r in reps) or len(set(reps)) != len(reps):
        raise ValueError("Repetition selectors must be distinct integers 1..10")
    return config


def scientific_config(config):
    value = copy.deepcopy(config)
    for name in ("mode", "original_agents_root", "project_root", "local_work_root", "selected_repetitions", "first_repetition", "stages", "worker_id", "worker_index", "worker_count", "heartbeat_seconds", "device", "profile_frozen", "allow_native_learning", "profile"):
        value.pop(name, None)
    # Selecting a subset schedules work; it does not redefine the planned study.
    value["frameworks"] = FRAMEWORKS.copy()
    value["conditions"] = COMPONENT_CONDITIONS.copy()
    for name in ("checkpoint_path", "source_root", "provenance_path", "trust_checkpoint_pickle"):
        value["subject"].pop(name, None)
    value["native"].pop("active_training_blocks", None)
    return value


def resolve_agents_root(config):
    explicit = config.get("original_agents_root")
    candidates = [Path(explicit)] if explicit else [
        Path("/content/drive/MyDrive/mbrl-testing-frameworks-empirical-study/agents"),
        Path("/content/drive/MyDrive/agents"),
    ]
    matches = [p for p in candidates if (p / config["source_relative"]).is_dir()]
    if not matches:
        raise FileNotFoundError("Shared subject not found. Check the MyDrive shortcut to mbrl-testing-frameworks-empirical-study, or set ORIGINAL_AGENTS_ROOT to the directory ending in agents. Expected muzero/lunalander beneath it.")
    if len(matches) > 1 and matches[0].resolve() != matches[1].resolve():
        raise ValueError("Both source roots exist. Set original_agents_root explicitly; no checkpoint is selected by filename digits.")
    return matches[0]


def eligible_conditions(framework):
    if framework in {"F-Oracle", "AlphaTest", "RLMutation", "μPRL"}:
        return ["native_learning"]
    if framework == "CUSUM-RL":
        return ["offline_stationarity"]
    return COMPONENT_CONDITIONS.copy()


def planned_units(config):
    units = []
    for framework in FRAMEWORKS:
        for condition in eligible_conditions(framework):
            for rep in range(1, 11):
                units.append({"framework": framework, "condition": condition, "tester_rep": rep,
                              "unit_id": digest({"framework": framework, "condition": condition, "tester_rep": rep})[:20]})
    return units

