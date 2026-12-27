"""Integration checks with vendored MuZero development fixtures, not user weights.

The constructed network encodes a simple balance expression for deterministic
testability. Its checkpoint has the actual vendored tensor namespaces. No test
here certifies the historical checkpoint or a production result.
"""
import copy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from cartpole_revision import subject as subject_module
from cartpole_revision.config import Config
from cartpole_revision.environment import run_episode, make_env, snapshot, restore_snapshot
from cartpole_revision.frameworks.structural import make_engine
from cartpole_revision.storage import CommitStore, ConflictError
from cartpole_revision.subject import Subject, PrivateMCTS, infer_architecture, stage_checkpoint, restore_subject
from cartpole_revision.util import sha256, PrerequisiteBlocked
from cartpole_revision.vendor.muzero_general import models, search_reference

torch.set_num_threads(1)


def fixture_network():
    arch={"network":"fullyconnected","observation_shape":(4,1,1),"stacked_observations":0,
          "action_space":[0,1],"encoding_size":32,"support_size":10,
          "fc_representation_layers":[64,64],"fc_dynamics_layers":[64,64],
          "fc_reward_layers":[64],"fc_policy_layers":[64],"fc_value_layers":[64]}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7301)
        model=models.MuZeroNetwork(SimpleNamespace(**arch)).eval()
    with torch.no_grad():
        for p in model.parameters(): p.zero_()
        r=model.representation_network.module
        v=torch.tensor([.015,.03,1.,.18])
        r[0].weight[0]=v;r[0].weight[1]=-v
        r[2].weight[0,0]=1;r[2].weight[1,1]=1
        r[4].weight[0,0]=1;r[4].weight[1,1]=1
        policy=model.prediction_policy_network.module
        policy[0].weight[0,0]=1;policy[0].weight[1,1]=1
        policy[2].weight[1,0]=10;policy[2].weight[0,1]=10
    return model,arch


@pytest.fixture
def subject():
    model,arch=fixture_network()
    return Subject(model,arch,"development_fixture_only",Config().planning_profile,"cpu")


def serialize_tree(root):
    return {"visits":root.visit_count,"value":root.value(),"reward":root.reward,
            "prior":root.prior,"children":{a:serialize_tree(n) for a,n in root.children.items()}}


def test_private_mcts_matches_pinned_reference_arithmetic_and_draws(subject,monkeypatch):
    cfg=SimpleNamespace(**{**subject.planning_profile,"action_space":[0,1],"players":[0],"support_size":10})
    observation=np.array([.01,-.02,.025,.01],dtype=np.float32).reshape(4,1,1)
    for seed in [3,27,905]:
        reference_rng=np.random.default_rng(seed)
        with monkeypatch.context() as scoped:
            scoped.setattr(search_reference.numpy.random,"choice",reference_rng.choice)
            with torch.no_grad():
                reference,ref_extra=search_reference.MCTS(cfg).run(subject.model,observation,[0,1],0,False)
        private_rng=np.random.default_rng(seed)
        with torch.no_grad():
            actual,extra=PrivateMCTS(cfg,private_rng).run(subject.model,observation,[0,1],0,False)
        assert serialize_tree(actual)==serialize_tree(reference)
        assert extra==ref_extra
        assert private_rng.bit_generator.state==reference_rng.bit_generator.state


def test_full_horizon_survival_and_physical_start_are_preserved(subject):
    req={"start":[.01,-.01,.015,-.02],"seed":1,"role":"development_fixture"}
    row=run_episode(subject,req,"historical_head")
    assert row["trace"]["states"][0]==req["start"]
    assert row["steps"]==500 and row["success"] and row["truncated"]
    assert not row["physical_failure"] and not row["failure"]
    assert row["oracle_agrees_with_independent_truth"]
    assert row["activation"]["component_calls"]["recurrent"]==0


def test_planner_calls_recurrence_and_sham_is_exact(subject):
    req={"start":[.01,-.01,.015,-.02],"seed":9,"role":"development_fixture"}
    clean=run_episode(subject,req,"declared_mcts25","clean")
    sham=run_episode(subject,req,"declared_mcts25","sham")
    assert clean["trace"]["states"]==sham["trace"]["states"]
    assert clean["trace"]["actions"]==sham["trace"]["actions"]
    assert clean["activation"]["component_calls"]["recurrent"]==25*clean["steps"]
    assert all(not x["changed"] for x in sham["activation"]["internal_changes"].values())


def test_head_only_dynamic_fault_is_inactive_not_false_behavioral_positive(subject):
    req={"start":[.01,-.01,.015,-.02],"seed":9,"role":"development_fixture"}
    clean=run_episode(subject,req,"historical_head","clean")
    mutant=run_episode(subject,req,"historical_head","dynamics_action_swap")
    assert clean["trace"]["states"]==mutant["trace"]["states"]
    assert mutant["activation"]["component_calls"]["recurrent"]==0
    assert not mutant["activation"]["planner_exercised"]


def test_real_environment_snapshot_recovers_step_and_rng():
    env,obs=make_env(13,[.02,.01,-.01,.03])
    for a in [0,1,1,0,1]:env.step(a)
    snap=snapshot(env)
    recovered,obs2=restore_snapshot(snap)
    assert snap["elapsed_steps"]==5
    assert np.array_equal(env.unwrapped.state,recovered.unwrapped.state)
    for a in [1,0,0,1,1,0]:
        left=env.step(a);right=recovered.step(a)
        assert np.array_equal(left[0],right[0])
        assert left[1:]==right[1:]
    assert snapshot(env)==snapshot(recovered)
    env.close();recovered.close()


def test_fs_uses_actual_full_precision_trace_from_root_runner(subject):
    engine=make_engine("FS",{"budget":1},np.random.default_rng(16))
    req=engine.ask()[0]
    row=run_episode(subject,req,"historical_head")
    engine.tell([row])
    assert all(r["verdict"]=="pass" for r in engine.native_results if r["unit"]=="property_case")


def test_metamorphic_pair_commit_restore_exactly_matches_uninterrupted(subject,tmp_path):
    settings={"budget":4}
    engine=make_engine("MDPMorph",settings,np.random.default_rng(16))
    req=engine.ask()[0]
    first=run_episode(subject,req,"historical_head")
    engine.tell([first])
    store=CommitStore(tmp_path/"job",{"subject":"fixture","framework":"MDPMorph","settings":settings})
    store.commit([first],engine.state_dict())
    resumed=make_engine("MDPMorph",settings,np.random.default_rng(999))
    resumed.load_state_dict(CommitStore(tmp_path/"job",store.identity).restore())
    assert resumed.ask()==engine.ask()
    followup=run_episode(subject,resumed.ask()[0],"historical_head")
    resumed.tell([followup]);engine.tell([copy.deepcopy(followup)])
    assert engine.native_results==resumed.native_results
    assert engine.ask()==resumed.ask()
    assert all(r["verdict"]=="pass" for r in resumed.native_results)


def test_dlbt_setup_cannot_launch_suffix_without_target_support(subject):
    model={"initial":"q0","states":[{"id":"q0","output":"s:0,0,0,0","transitions":{"0":[{"target":"q0","probability":1.}]}}]}
    plan={"goal":"angle_left","values":[[0.],[0.]],"policies":[[-1],[-1]],"horizon":1,"reachable":False}
    req={"start":[0,0,0,0],"seed":3,"role":"conditional_safety", "suffix_steps":20,
         "setup_policy":{"kind":"dlbt","model":model,"plan":plan}}
    row=run_episode(subject,req,"historical_head")
    assert row["setup"]["reached"] is False
    assert row["policy_steps"]==0, "An unsupported setup must not execute a tested-policy suffix"
    assert row["steps"]==0


def test_sbf_root_evaluator_preserves_tester_roles_and_horizon(subject):
    engine=make_engine("SBF",{"budget":20,"population":2,"performance_prefix_step":250},np.random.default_rng(15))
    rows=[]
    for _ in range(40):
        pending=engine.ask()
        if not pending:break
        actual=[run_episode(subject,r,"historical_head") for r in pending]
        engine.tell(actual);rows.extend(actual)
    assert engine.reference is not None and len(engine.reference["actions"])==500
    assert any(x["request"]["role"]=="performance_policy" for x in rows)
    assert all(not x["common_endpoint_eligible"] for x in rows)
    assert all(x["policy_steps"]==0 for x in rows if x["request"]["role"] in {"dfs_reference_search","fuzz_reference","performance_reference"})


def fixture_checkpoint(tmp_path,nonfinite=False):
    model,_=fixture_network()
    if nonfinite:
        with torch.no_grad():next(model.parameters()).flatten()[0]=float("nan")
    directory=tmp_path/"agents/muzero/cartpole"
    directory.mkdir(parents=True)
    source=directory/"model.checkpoint.zip"
    torch.save({"weights":model.state_dict(),"training_step":123},source)
    cfg=Config(original_agents_root=str(tmp_path/"agents"),checkpoint_path=str(source),
        expected_checkpoint_sha256=sha256(source),local_work_root=str(tmp_path/"local"))
    return cfg,directory,source


def test_actual_torch_serialization_zip_strictly_restores_without_nested_filename(tmp_path):
    cfg,directory,source=fixture_checkpoint(tmp_path)
    subject,metadata=restore_subject(cfg)
    assert metadata["strict_load"]
    assert subject.architecture["encoding_size"]==32
    assert subject.architecture["fc_representation_layers"]==[64,64]
    assert metadata["import"]["format"]=="torch_serialization_zip"
    assert source.name=="model.checkpoint.zip"


def test_local_cache_same_size_tamper_is_revalidated(tmp_path):
    cfg,directory,source=fixture_checkpoint(tmp_path)
    local,metadata=stage_checkpoint(cfg,directory,[])
    raw=bytearray(local.read_bytes());raw[len(raw)//2]^=1;local.write_bytes(raw)
    assert sha256(local)!=cfg.expected_checkpoint_sha256
    restored,metadata=stage_checkpoint(cfg,directory,[])
    assert sha256(restored)==cfg.expected_checkpoint_sha256, "Never return changed local bytes under an old checkpoint identity"


def test_nonfinite_checkpoint_weights_are_rejected_before_production(tmp_path):
    cfg,_,_=fixture_checkpoint(tmp_path,nonfinite=True)
    with pytest.raises((PrerequisiteBlocked,ValueError,RuntimeError),match="(?i)(finite|nan|invalid)"):
        restore_subject(cfg)


def test_storage_conflicting_writer_and_hash_tamper_fail_closed(tmp_path):
    identity={"subject":"fixture","framework":"FS"}
    a=CommitStore(tmp_path/"job",identity)
    b=CommitStore(tmp_path/"job",identity)
    a.commit([{"id":"one"}],{"counter":1})
    with pytest.raises(ConflictError):b.commit([{"id":"two"}],{"counter":2})
    assert list(a.rows())==[{"id":"one"}]
    state=tmp_path/"job"/a.head["manifest"]["state_path"]
    state.write_bytes(state.read_bytes()+b"bad")
    with pytest.raises(ConflictError):CommitStore(tmp_path/"job",identity)
