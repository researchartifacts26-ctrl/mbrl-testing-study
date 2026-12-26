"""Development tests; fixtures are not the user's restored MuZero checkpoint."""
import copy
import json
import math
import numpy as np
import pytest

from cartpole_revision.frameworks.search import (
    MapElites, MDPFuzz, PiFuzz, NaturalRobustness, STARLA, Indago,
    OnlineGMM, sequence_log_density, perturb_action, perturb_vector,
    fit_indago_asset, make_engine, mosa_select,
)


def fixture_row(request):
    """Tiny deterministic execution fixture with actual-valued feedback fields."""
    start=np.asarray(request["start"],float)
    n=int(request.get("walk_steps",8)) if request.get("kind")=="pool_walk" else 8
    states=[(start+np.asarray([.002,.003,.001,.001])*i).tolist() for i in range(n+1)]
    actions=[int((i+int(start[0]>0))%2) for i in range(n)]
    if request.get("kind")=="witness_replay":actions=request["action_sequence"]
    failure=bool(start[0]>0)
    q=[[100*float(s[0]),100*float(s[2])+1] for s in states[:-1]]
    return {"request":copy.deepcopy(request),"episode_id":request["request_id"],
            "return":float(8 if failure else 500),"failure":failure,"success":not failure,
            "terminated":False,"replay_consistent":True,
            "trace":{"states":states,"observations":states[:-1],"actions":actions,"rewards":[1.]*n,
                     "q_values":q,"logits":[[.2,.8]]*n,"policy_probabilities":[[.35,.65]]*n}}


def advance(engine,n):
    for _ in range(n):
        requests=engine.ask()
        if not requests:break
        engine.tell([fixture_row(requests[0])])


@pytest.mark.parametrize("name,cfg,n",[
    ("QD-Testing",{"budget":80,"initialization":10},20),
    ("MDPFuzz",{"budget":80,"initial_seeds":4,"components":3},20),
    ("pi-Fuzz",{"budget":80,"pool_walks":15,"walk_length":3},20),
    ("NR-RL",{"budget":80,"strengths":[.25],"cases_per_profile":2},20),
    ("STARLA",{"budget":80,"population":16,"generations":2,"forest_trees":5,"q_value_available":True},24),
])
def test_pending_ask_resume_equivalence(name,cfg,n):
    a=make_engine(name,cfg,np.random.default_rng(781));advance(a,n)
    pending=a.ask()
    state=json.loads(json.dumps(a.state_dict(),allow_nan=False))
    b=make_engine(name,cfg,np.random.default_rng(999));b.load_state_dict(state)
    assert a.ask()==b.ask()==pending
    for _ in range(8):
        aa,bb=a.ask(),b.ask();assert aa==bb
        if not aa:break
        row=fixture_row(aa[0]);a.tell([copy.deepcopy(row)]);b.tell([copy.deepcopy(row)])
        assert a.state_dict()==b.state_dict()


def test_qd_uses_actual_behavior_and_replaces_minimum_return():
    e=MapElites({"budget":20,"initialization":2},7)
    r=fixture_row(e.ask()[0]);r["return"]=400;r["trace"]["states"]=[[0,0,0,0]]*9;e.tell([r])
    r2=fixture_row(e.ask()[0]);r2["return"]=40;r2["trace"]["states"]=[[0,0,0,0]]*9;e.tell([r2])
    assert len(e.archive)==1
    assert next(iter(e.archive.values()))["return"]==40
    assert e.ask()[0]["role"]=="archive_mutation"


def test_mdpfuzz_charges_real_sensitivity_probe_and_uses_both_gmms():
    e=MDPFuzz({"budget":20,"initial_seeds":2,"components":2},123)
    r=fixture_row(e.ask()[0]);e.tell([r])
    assert e.completed==1 and e.ask()[0]["role"]=="sensitivity_probe"
    r2=fixture_row(e.ask()[0]);r2["return"]=r["return"]+5;e.tell([r2])
    assert e.completed==2 and e.corpus[0]["energy"]>0
    assert e.marginal.means.shape[1]==4 and e.joint.means.shape[1]==8
    lp,pairs=sequence_log_density(np.asarray(r["trace"]["states"]),e.marginal,e.joint)
    assert math.isfinite(lp) and pairs.shape==(8,8)


def test_online_gmm_state_restores_density_exactly():
    m=OnlineGMM([[0,0],[1,1]],.01,.001);m.update(np.asarray([[0.2,.1],[.4,.5]]))
    restored=OnlineGMM.restore(m.state_dict())
    np.testing.assert_array_equal(m.logpdf([[0,0],[1,1]]),restored.logpdf([[0,0],[1,1]]))


def test_indago_missing_history_is_blocked_not_random_fallback():
    e=Indago({"budget":20},5)
    assert e.status=="blocked_missing_artifact" and e.ask()==[] and e.completed==0


def test_indago_actual_fit_saliency_and_asset_reuse():
    history=[]
    for i in range(80):
        x=[-.049+i*.098/79,.01*math.sin(i),.01*math.cos(i),0]
        history.append({"start":x,"failure":bool(i>39),"training_episode":i,
                        "training_instance_id":"fixture_train","source_checkpoint":"fixture_only"})
    asset=fit_indago_asset(history,{"training_filter_fraction":0,"epochs":20},7)
    assert asset["diagnostics"]["test"]["n"]>=2
    assert len(set(asset["split_ids"].values()))==3
    e=Indago({"budget":20,"indago_asset":asset,"hill_steps":3},11)
    p,g=e._predict_gradient([0,0,0,0]);assert np.isfinite(g).all() and 0<p<1
    eps=1e-7
    finite=[]
    for j in range(4):
        x=np.zeros(4);x[j]=eps;y=np.zeros(4);y[j]=-eps
        finite.append((e._predict_gradient(x)[0]-e._predict_gradient(y)[0])/(2*eps))
    np.testing.assert_allclose(g,finite,rtol=1e-4,atol=1e-5)
    advance(e,2);state=e.state_dict();other=Indago(e.settings,3);other.load_state_dict(state)
    assert other.ask()==e.ask()


def test_starla_does_not_substitute_logits_for_q_values():
    e=STARLA({"budget":30,"population":12,"q_value_available":False},1)
    assert e.status=="ineligible" and e.ask()==[]


def test_starla_one_class_initialization_is_inconclusive():
    e=STARLA({"budget":30,"population":12,"forest_trees":5},1)
    for _ in range(12):
        r=fixture_row(e.ask()[0]);r["failure"]=False;e.tell([r])
    assert e.ask()==[]
    assert e.status=="inconclusive" and e.completed==12


def test_nr_grid_is_complete_under_budget_and_does_not_pad():
    e=NaturalRobustness({"budget":80,"strengths":[.25],"cases_per_profile":2},2)
    advance(e,80)
    assert e.completed==38 and e.status=="exhausted_native_pool"
    assert len(e.native_decisions)==18
    assert all(d["fpr_applicable"] is False for d in e.native_decisions)


def test_nr_native_value_formula_and_discrete_projection():
    rng=np.random.default_rng(4)
    attack={"magnitude":"value","direction":"flip","strength":2}
    np.testing.assert_equal(perturb_vector([-2,3],attack,rng),[2,-3])
    assert perturb_action(0,attack,rng)==1 and perturb_action(1,attack,rng)==0
    attack["strength"]=1
    assert perturb_action(0,attack,rng)==0 and perturb_action(1,attack,rng)==1


def test_cartpole_reflection_is_real_transition_symmetry():
    import gymnasium as gym
    a,b=gym.make("CartPole-v1"),gym.make("CartPole-v1")
    try:
        a.reset(seed=4);b.reset(seed=4)
        s=np.asarray([.03,-.02,.01,-.015]);a.unwrapped.state=s.copy();b.unwrapped.state=-s
        for action in [0,1,1,0]*10:
            oa,ra,ta,ua,_=a.step(action);ob,rb,tb,ub,_=b.step(1-action)
            np.testing.assert_allclose(a.unwrapped.state,-np.asarray(b.unwrapped.state),rtol=0,atol=1e-14)
            assert (ra,ta,ua)==(rb,tb,ub)
            if ta or ua:break
    finally:a.close();b.close()


def test_incompatible_checkpoint_is_rejected():
    a=MapElites({"budget":20,"initialization":2},1)
    b=MapElites({"budget":21,"initialization":2},1)
    with pytest.raises(ValueError,match="Incompatible"):
        b.load_state_dict(a.state_dict())
