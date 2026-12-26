"""Development verification only: no user checkpoint or production result.

Use real Gymnasium physics and small explicit tester-fitting budgets. These
tests check method mechanisms, accounting and resumption, not scientific power.
"""
import copy
import math
import numpy as np
import pytest
import torch
import gymnasium as gym

from cartpole_revision.frameworks.structural import (
    make_engine, setup_action, cartpole_physics, learn_dlbt_model,
    synthesize_reachability, abstract_cartpole,
)

torch.set_num_threads(1)


def fixture_policy(obs):
    """Independent development controller, never substituted for user's model."""
    return int(obs[2]+.18*obs[3]+.015*obs[0]+.03*obs[1] >= 0)


def execute(req):
    env=gym.make("CartPole-v1")
    env.reset(seed=req["seed"])
    env.unwrapped.state=np.array(req["start"],dtype=np.float64)
    env._elapsed_steps=0
    states=[env.unwrapped.state.copy()]
    observations=[states[-1].astype(np.float32)]
    actions=[]
    rewards=[]
    terminated=truncated=False
    setup_terminated=False
    setup_state={}
    policy_steps=0

    def step(action):
        nonlocal terminated,truncated
        obs,reward,terminated,truncated,_=env.step(action)
        states.append(np.array(env.unwrapped.state,dtype=np.float64))
        observations.append(obs.copy())
        actions.append(int(action));rewards.append(float(reward))

    if "action_sequence" in req:
        for action in req["action_sequence"]:
            if terminated or truncated:
                break
            step(int(action))
    else:
        for action in req.get("action_prefix",[]):
            if terminated or truncated:
                break
            step(int(action))
        setup_terminated=terminated or truncated
        if req.get("setup_policy") and not setup_terminated:
            while not (terminated or truncated):
                action,setup_state=setup_action(req,states[-1],setup_state)
                if action is None:
                    break
                step(action)
            setup_terminated=terminated or truncated
        if not (terminated or truncated) and not req.get("tester_controlled",False):
            if req.get("setup_policy",{}).get("kind")=="dlbt" and not setup_state.get("reached",False):
                length=0
            else:
                length=req.get("suffix_steps",500)
            for _ in range(length):
                if terminated or truncated:
                    break
                # DLBT's two arms must remain identified. The deliberately weak
                # subject arm creates known differential evidence in fixtures.
                action=0 if req.get("controller_override")=="subject" else fixture_policy(states[-1])
                step(action);policy_steps+=1
    env.close()
    return {"request":copy.deepcopy(req),"trace":{"states":np.asarray(states).tolist(),
              "observations":np.asarray(observations).tolist(),"actions":actions,"rewards":rewards},
            "return":sum(rewards),"failure":bool(terminated),"physical_failure":bool(terminated),
            "success":bool(truncated and not terminated),"setup":setup_state,
            "setup_terminated":setup_terminated,"policy_steps":policy_steps}


def run_engine(engine,max_rounds=1000):
    rows=[]
    for _ in range(max_rounds):
        asks=engine.ask()
        if not asks:
            break
        actual=[execute(q) for q in asks]
        engine.tell(actual)
        rows.extend(actual)
    else:
        raise AssertionError("engine failed to terminate")
    return rows


def test_physics_matches_gym_and_detects_mutated_observation():
    e=make_engine("FS",{"budget":2},np.random.default_rng(9))
    q=e.ask()[0]
    row=execute(q)
    e.tell([row])
    properties=[r for r in e.native_results if r["unit"]=="property_case"]
    assert properties and all(r["verdict"]=="pass" for r in properties)
    q=e.ask()[0]
    row=execute(q)
    row["trace"]["states"][1][0]+=.01
    e.tell([row])
    assert any(r["property"]=="FS_task_specific_physics" and r["native_alarm"]
               for r in e.native_results if r["unit"]=="property_case")
    assert e.native_results[0]["status"]=="scientifically_inapplicable"


def test_metamorphic_pair_resumes_between_members_and_counts_two():
    settings={"budget":4}
    a=make_engine("MDPMorph",settings,np.random.default_rng(10))
    first=a.ask()[0]
    assert a.ask()[0]==first
    a.tell([execute(first)])
    saved=copy.deepcopy(a.state_dict())
    b=make_engine("MDPMorph",settings,np.random.default_rng(77))
    b.load_state_dict(saved)
    assert a.ask()==b.ask()
    follow=b.ask()[0]
    assert follow["start"]==first["start"] and follow["seed"]==first["seed"]
    b.tell([execute(follow)])
    assert b.count==2
    assert all(r["verdict"]=="pass" for r in b.native_results)
    run_engine(b)
    assert b.count==4 and b.pairs==2


def test_metamorphic_sequence_change_is_native_alarm_not_invented_fault_count():
    e=make_engine("MDPMorph",{"budget":2},np.random.default_rng(11))
    q=e.ask()[0];e.tell([execute(q)])
    q=e.ask()[0];row=execute(q)
    row["trace"]["states"][10][0]+=.02
    e.tell([row])
    assert next(r for r in e.native_results if r["relation"]=="MR4")["native_alarm"]
    assert not next(r for r in e.native_results if r["relation"]=="MR5")["native_alarm"]


def test_curefuzz_trains_predictor_freezes_target_and_resumes_optimizer():
    settings={"budget":8,"initial_cases":2,"hidden_size":8,"output_size":8}
    a=make_engine("CureFuzz",settings,np.random.default_rng(12))
    before=copy.deepcopy(a.target.state_dict())
    pred=copy.deepcopy(a.predictor.state_dict())
    first=a.ask()[0];a.tell([execute(first)])
    assert a.predictor_updates>0
    assert all(torch.equal(before[k],v) for k,v in a.target.state_dict().items())
    assert any(not torch.equal(pred[k],v) for k,v in a.predictor.state_dict().items())
    saved=copy.deepcopy(a.state_dict())
    b=make_engine("CureFuzz",settings,np.random.default_rng(13));b.load_state_dict(saved)
    assert a.ask()==b.ask()
    qa=a.ask(); qb=b.ask()
    rows=[execute(q) for q in qa]
    a.tell(rows);b.tell(copy.deepcopy(rows))
    assert a.ask()==b.ask()
    run_engine(b)
    assert b.count==8 and len(b.native_results)==4
    assert all(r["unit"]=="seed_with_physical_robustness_probe" for r in b.native_results)


@pytest.mark.parametrize("profile,expected_active",[
    ("corrected_surrogate_guidance_v1",True),
    ("source_detached_guidance_v1",False),
])
def test_actual_diffusion_fit_guidance_and_resume(profile,expected_active):
    settings={"budget":8,"initial_cases":2,"normal_interval":1,"generated_batch":2,
              "diffusion_steps":5,"initial_fit_updates":3,"fit_updates":3,
              "surrogate_updates":3,"batch_size":2,"profile":profile}
    a=make_engine("GMBT",settings,np.random.default_rng(21))
    for _ in range(5):
        q=a.ask();a.tell([execute(q[0])])
    # Next ask refits and returns a sample. Save with an outstanding request.
    next_a=a.ask()
    saved=copy.deepcopy(a.state_dict())
    b=make_engine("GMBT",settings,np.random.default_rng(22));b.load_state_dict(saved)
    assert next_a==b.ask()
    assert a.last_fit["guidance_active"] is expected_active
    rows=[execute(q) for q in next_a]
    a.tell(rows);b.tell(copy.deepcopy(rows))
    assert a.ask()==b.ask()
    assert all(np.isfinite(next_a[0]["start"]))
    assert a.denoiser_updates==6


def test_real_ioalergia_and_online_stochastic_reachability():
    records=[]
    for seed in range(4):
        req={"start":[0,0,0,0],"seed":seed,"role":"automata_learning",
             "request_id":str(seed),"controller_override":"subject"}
        records.append(execute(req))
    model=learn_dlbt_model(records)
    assert model["aalpy_version"]=="2.0.0"
    plan=synthesize_reachability(model,"angle_right",100)
    assert plan["reachable"]
    req={"start":[0,0,0,0],"seed":8,"role":"conditional_safety","request_id":"test",
         "setup_policy":{"kind":"dlbt","model":model,"plan":plan},
         "suffix_steps":20,"controller_override":"subject"}
    row=execute(req)
    assert row["setup"]["reached"] and row["policy_steps"]>0
    assert row["failure"]


def test_dlbt_cap_and_resume_does_not_restart_automata_learning():
    settings={"budget":12,"learning_episodes":4,"setup_limit":50,
              "goals":["angle_right"],"suffix_steps":20}
    a=make_engine("DLBT",settings,np.random.default_rng(30))
    rows=run_engine(a)
    assert sum(r["request"]["role"]=="automata_learning" for r in rows)==4
    assert a.count<=12
    assert a.model is not None
    assert any(r["unit"]=="conditional_safety_trial" for r in a.native_results)
    saved=copy.deepcopy(a.state_dict())
    b=make_engine("DLBT",settings,np.random.default_rng(31));b.load_state_dict(saved)
    assert b.ask()==a.ask()


def test_sbf_runs_physical_reference_fuzz_and_policy_comparisons():
    e=make_engine("SBF",{"budget":20,"population":2,"performance_prefix_step":250},np.random.default_rng(41))
    rows=run_engine(e)
    assert e.reference is not None and len(e.reference["actions"])==500
    assert any(r["request"]["role"]=="fuzz_reference" for r in rows)
    assert any(r["unit"]=="reference_policy_performance_pair" for r in e.native_results)
    assert e.count<=20
    assert all(r["request"]["tester_controlled"] for r in rows if r["request"]["role"]=="dfs_reference_search")


def test_incompatible_settings_reject_resume():
    a=make_engine("MDPMorph",{"budget":4},np.random.default_rng(1))
    b=make_engine("MDPMorph",{"budget":6},np.random.default_rng(1))
    with pytest.raises(ValueError,match="Incompatible"):
        b.load_state_dict(a.state_dict())
