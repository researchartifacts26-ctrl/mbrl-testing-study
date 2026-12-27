from __future__ import annotations
from dataclasses import dataclass,field,asdict
from pathlib import Path
from .util import digest,sha256

_EXTERNAL_ASSET_HASHES={}
def _external_asset_identity(path):
    value=Path(path)
    if not value.is_file():return {'path':str(value),'status':'missing'}
    stat=value.stat();key=(str(value.resolve()),stat.st_size,stat.st_mtime_ns)
    if key not in _EXTERNAL_ASSET_HASHES:_EXTERNAL_ASSET_HASHES[key]=sha256(value)
    return {'path':str(value),'bytes':stat.st_size,'sha256':_EXTERNAL_ASSET_HASHES[key]}

FRAMEWORKS=["AdaStop","F-Oracle","CUSUM-RL","DLBT","QD-Testing","STARLA","Indago","AlphaTest","NR-RL","SBF","MDPFuzz","pi-Fuzz","GMBT","CureFuzz","RLMutation","FS","MDPMorph","μPRL"]
SEARCH_METHODS=["QD-Testing","STARLA","Indago","NR-RL","MDPFuzz","pi-Fuzz"]
STRUCTURAL_METHODS=["DLBT","SBF","GMBT","CureFuzz","FS","MDPMorph"]
NATIVE_LEARNING=["F-Oracle","CUSUM-RL","AlphaTest","RLMutation","μPRL"]
KNOWN_CHECKPOINT_SHA256="809d2ecc76e1227c3047343105e642c7d4babf9d058e561cffcd9b7b701560cd"

@dataclass
class Config:
    mode: str="preflight"
    study_id: str="muzero_cartpole_neural_reuse_v3"
    original_agents_root: str|None=None
    checkpoint_path: str|None=None
    expected_checkpoint_sha256: str=KNOWN_CHECKPOINT_SHA256
    project_root: str="/content/drive/MyDrive/mbrl-testing-revision"
    local_work_root: str="/content/mbrl_testing_revision/muzero_cartpole"
    first_repetition: int=1
    first_native_block: int=1
    repetitions: tuple=tuple(range(1,11))
    frameworks: tuple=tuple(FRAMEWORKS)
    controllers: tuple=("historical_head","declared_mcts25")
    conditions: tuple=("clean","sham","dynamics_action_swap","reward_sign","value_sign","planner_discount_zero")
    stages: tuple=("validation","testing","native")
    # These settings come from the reconstructed original notebook. They define
    # a NEW explicit controller, not recovered historical MCTS metadata.
    planning_profile: dict=field(default_factory=lambda:{"num_simulations":25,"discount":0.99,"pb_c_base":19652,"pb_c_init":1.25,"root_dirichlet_alpha":0.3,"root_exploration_fraction":0.25,"temperature":0.0,"evaluation_noise":False})
    accept_declared_planning_profile: bool=False
    budget: int=500
    prefix: int=300
    horizon: int=500
    bounds: tuple=((-0.05,)*4,(0.05,)*4)
    base_seed: int=20261110
    device: str="cpu"
    torch_threads: int=1
    worker_index: int=0
    worker_count: int=1
    worker_id: str="worker_00"
    commit_every_episodes: int=10
    commit_every_seconds: float=120.0
    heartbeat_seconds: float=30.0
    max_session_hours: float=22.0
    validation_episodes: int=20
    profile_episodes: int=2
    profile_inferences: int=30
    profile_native_updates: int=2
    # Native workloads must be reviewed in saved workload_plan.json before enabling.
    allow_native_learning: bool=False
    native_settings: dict=field(default_factory=dict)
    framework_settings: dict=field(default_factory=dict)
    trusted_legacy_pickle: bool=False

    def validate(self):
        if self.mode not in {"preflight","profile","validate_first","continue_campaign","analyze_only"}: raise ValueError("Unknown mode")
        if set(self.frameworks)-set(FRAMEWORKS): raise ValueError("Exactly the specified eighteen-framework registry is supported")
        if not (0<=self.worker_index<self.worker_count): raise ValueError("Invalid worker ownership")
        if self.horizon!=500: raise ValueError("CartPole-v1 production horizon is 500; scientific profile changes need a new release")
        if self.budget<1 or self.prefix>self.budget: raise ValueError("Invalid evaluation budget/prefix")
        if self.first_repetition not in self.repetitions: raise ValueError("First repetition not selected")
        if self.first_native_block<1: raise ValueError("Native block IDs start at 1")
        if self.heartbeat_seconds>60: raise ValueError("Heartbeat must be at most 60 seconds")
        if self.commit_every_episodes<1: raise ValueError("Invalid checkpoint frequency")
        return self

    @property
    def root(self): return Path(self.project_root)/"muzero_cartpole"/self.study_id

    def scientific_definition(self):
        # Operational selection/mode and worker ownership cannot change results.
        keys=["study_id","expected_checkpoint_sha256","planning_profile","budget","prefix","horizon","bounds","base_seed","validation_episodes","native_settings","framework_settings"]
        history=self.framework_settings.get('Indago',{})
        assets={key:_external_asset_identity(history[key]) for key in ['training_history_path','history_metadata_path'] if history.get(key)}
        return {"protocol":"neural_reuse_v3","implementation":"cartpole_revision_1.0.0",**{k:asdict(self)[k] for k in keys},'external_history_artifacts':assets}

    @property
    def scientific_id(self): return digest(self.scientific_definition())

def coerce(config):
    return (config if isinstance(config,Config) else Config(**config)).validate()

