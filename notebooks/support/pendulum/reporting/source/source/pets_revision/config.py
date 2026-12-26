from __future__ import annotations
from dataclasses import dataclass, field, asdict
from pathlib import Path
from .util import digest

FRAMEWORKS = ["AdaStop", "F-Oracle", "CUSUM-RL", "DLBT", "QD-Testing", "STARLA",
              "Indago", "AlphaTest", "NR-RL", "SBF", "MDPFuzz", "pi-Fuzz", "GMBT",
              "CureFuzz", "RLMutation", "FS", "MDPMorph", "μPRL"]
MODES = ["preflight", "profile", "validate_first", "continue_campaign", "analyze_only"]
LEARNING_METHODS = {"F-Oracle", "AlphaTest", "RLMutation", "μPRL"}
NATIVE_DATA_METHODS = {"CUSUM-RL"}
CONDITION_RESTRICTED = LEARNING_METHODS | NATIVE_DATA_METHODS | {"NR-RL"}

FAULTS = {
    "clean": {"kind": "clean", "classification": "control", "operator": "identity", "magnitude": 0},
    "sham": {"kind": "sham", "classification": "control", "operator": "identity_instrumentation", "magnitude": 0},
    "dyn_delta_0p9": {"kind": "delta_scale", "scale": 0.9, "classification": "MBRL_component",
                       "operator": "scale_active_learned_state_increment", "target": "predict_delta", "magnitude": 0.1},
    "member_lock_0": {"kind": "member_lock", "member": 0, "classification": "MBRL_component",
                       "operator": "lock_population_model_selection", "target": "CEM_evaluate", "magnitude": 0},
    "cem_low_elites": {"kind": "reverse_elites", "classification": "MBRL_planner",
                        "operator": "select_lowest_predicted_return_elites", "target": "CEM_elites", "magnitude": 1},
    "reward_current": {"kind": "reward_current", "classification": "corrected_controller",
                        "operator": "pretransition_planning_reward", "target": "CEM_reward_timing", "magnitude": 1},
    "action_sign": {"kind": "action_sign", "classification": "generic_action",
                     "operator": "invert_executed_torque", "target": "action_interface", "magnitude": -1},
}


@dataclass
class StudyConfig:
    study_id: str = "pets_pendulum_neural_reuse_v3_audit_v3_0_2"
    original_agents_root: str = "/content/drive/MyDrive/agents"
    project_root: str = "/content/drive/MyDrive/mbrl-testing-revision"
    local_work_root: str = "/content/mbrl_testing_revision/pets_pendulum"
    subject_relative_dir: str = "pets/pendulum/pets_pendulum_base"
    mode: str = "preflight"
    tester_repetitions: tuple = tuple(range(1, 11))
    first_rep: int = 1
    frameworks: tuple = tuple(FRAMEWORKS)
    conditions: tuple = ("clean", "sham", "dyn_delta_0p9", "member_lock_0", "cem_low_elites")
    stages: tuple = ("preparation", "validation", "testing", "native_population", "review")
    worker_id: int = 0
    worker_count: int = 1
    training_worker_id: int = 0
    seed: int = 20261110
    evaluation_cap: int = 500
    native_evaluation_cap: int = 12000
    native_population_evaluation_cap: int = 200000
    calibration_cap: int = 1200
    validation_starts: int = 12
    counterfactual_per_unit: int = 12
    thresholds: tuple = (-400.0, -350.0, -300.0, -250.0)
    primary_threshold: float = -300.0
    native_population_required: int = 10
    native_blocks: tuple = tuple(range(1, 11))
    first_training_block: int = 1
    training_origin: str = "reconstructed_from_start"
    # These values are missing from the saved inference bundle: all new learning
    # is an explicitly reconstructed learner, never historical reproduction.
    training_defaults: dict = field(default_factory=lambda: {
        "episodes": 20, "warmup_episodes": 5, "episode_len": 200,
        "train_batches_per_ep": 50, "batch_size": 256, "learning_rate": 0.001,
        "optimizer": "Adam", "loss": "mse", "activation": "relu",
        "data_stream": "online_pets_collection_v1", "training_start_episode": 5,
        "normalization": "identity", "bootstrap_members": True})
    learning_enabled: bool = True
    require_profile_for_learning: bool = True
    max_new_training_jobs_first: int = 64
    max_new_training_jobs_campaign: int = 800
    native_first_block_only: bool = True
    heartbeat_seconds: float = 30.0
    checkpoint_interval_seconds: float = 120.0
    max_uncommitted_episodes: int = 1
    device: str = "auto"
    torch_threads: int = 1
    controller_backend: str = "batched_semantic"
    compile_model: bool = False
    allow_changed_checkpoint: bool = False
    expected_checkpoint_sha256: str = "3006fb3cc289142dd30e07e4f309a4a29899e90a9d7b50bb53bb9eee93eb09f2"
    expected_repository_commit: str = "b4c355843a64639c0b56bf9f2f0f9bd0aa953e2f"
    method_settings: dict = field(default_factory=dict)
    development: bool = False

    def validate(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if self.compile_model:
            raise ValueError("Compiled execution is not verified in this release; use compile_model=False with the verified batched controller")
        if len(set(self.frameworks)) != len(self.frameworks) or set(self.frameworks) - set(FRAMEWORKS):
            raise ValueError("Only the eighteen canonical frameworks are allowed; duplicates are rejected")
        if set(self.conditions) - set(FAULTS):
            raise ValueError("Unrecognized fault condition")
        if not (0 <= self.worker_id < self.worker_count):
            raise ValueError("Worker index outside declared partition")
        if not self.development and self.evaluation_cap != 500:
            raise ValueError("Freeze a separately identified scientific profile before changing the 500 execution cap")
        if len(set(self.tester_repetitions)) != len(self.tester_repetitions) or not all(1 <= r <= 10 for r in self.tester_repetitions):
            raise ValueError("Tester repetition selectors must be a unique subset of 1..10")
        if self.primary_threshold != -300.0:
            raise ValueError("The historical primary oracle is return <= -300 including equality")
        if self.heartbeat_seconds > 60 or self.heartbeat_seconds <= 0:
            raise ValueError("Heartbeat must be in (0,60] seconds")
        if self.max_uncommitted_episodes != 1:
            raise ValueError("This release commits at every reproducible episode boundary")
        return self

    @property
    def source_dir(self):
        return Path(self.original_agents_root) / self.subject_relative_dir

    @property
    def result_root(self):
        return Path(self.project_root) / "results" / "pets" / "pendulum" / self.study_id

    @property
    def report_root(self):
        return Path(self.project_root) / "statistical_analysis" / "pets_pendulum" / self.study_id

    def scientific(self):
        d = asdict(self)
        # Selection and physical storage do not alter a compatible scientific run.
        for k in ("mode", "worker_id", "worker_count", "training_worker_id", "project_root",
                  "local_work_root", "original_agents_root", "tester_repetitions", "first_rep",
                  "native_blocks", "first_training_block", "stages", "frameworks", "conditions",
                  "learning_enabled", "require_profile_for_learning", "max_new_training_jobs_first",
                  "max_new_training_jobs_campaign", "native_first_block_only", "heartbeat_seconds",
                  "checkpoint_interval_seconds", "device", "torch_threads"):
            d.pop(k, None)
        return d

    @property
    def scientific_id(self):
        return digest(self.scientific())


def eligible_conditions(framework, selected):
    if framework in CONDITION_RESTRICTED:
        return ["clean"] if "clean" in selected else []
    return list(selected)
