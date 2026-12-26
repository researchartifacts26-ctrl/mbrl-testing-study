"""Independent source-audit tests; seeded synthetic weights, never user checkpoint."""
from dataclasses import replace
import hashlib
import numpy as np
import pytest
import torch
from pets_revision.subject import EnsembleDynamics,PETSSubject,PETSConfig,planning_reward
from pets_revision.task import (rollout,make_env,physical_observation,verify_environment_convention,oracle)


def _fixture_subject(full_config=False,normalization=None):
    cfg=PETSConfig() if full_config else PETSConfig(ensemble_size=3,hidden_dim=8,horizon=3,pop_size=12,num_iters=2,elite_frac=.25)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(271)
        model=EnsembleDynamics(4,3,cfg.ensemble_size,cfg.hidden_dim)
    torch.set_num_threads(1)
    return PETSSubject(model,cfg,checkpoint_hash='SYNTHETIC_DEVELOPMENT_FIXTURE_ONLY',
                       normalization=normalization,device='cpu')


def _historical_plan(subject,obs,rng):
    # Direct transcription of the user-supplied original notebook's controller.
    # Retain single member/population, FP32 reward sum, NumPy FP64 draws/elites.
    cfg=subject.cfg
    mean=np.zeros((cfg.horizon,1),np.float32)
    std=np.ones((cfg.horizon,1),np.float32)*cfg.init_std
    obs_t=torch.from_numpy(np.asarray(obs)).float()
    audit=[]
    with torch.no_grad():
        for _ in range(cfg.num_iters):
            actions=rng.normal(mean,std,size=(cfg.pop_size,cfg.horizon,1))
            actions=np.clip(actions,cfg.action_low,cfg.action_high)
            member=int(rng.randint(subject.model.ensemble_size))
            states=obs_t.unsqueeze(0).repeat(cfg.pop_size,1)
            returns=np.zeros(cfg.pop_size,np.float32)
            for t in range(cfg.horizon):
                act=torch.from_numpy(actions[:,t]).float()
                states=states+subject.model.predict_delta(torch.cat([states,act],-1),member)
                returns+=planning_reward(states,act).numpy()
            chosen=np.argsort(returns)[-int(cfg.pop_size*cfg.elite_frac):]
            elite=actions[chosen]
            mean=elite.mean(axis=0);std=elite.std(axis=0)+1e-6
            audit.append({'member':member,'candidates':hashlib.sha256(np.ascontiguousarray(actions).view(np.uint8)).hexdigest(),
                          'elites':hashlib.sha256(np.ascontiguousarray(chosen).view(np.uint8)).hexdigest()})
    return np.clip(mean[0],cfg.action_low,cfg.action_high).astype(np.float32),audit


def test_batched_controller_preserves_full_historical_configuration_and_draws():
    subject=_fixture_subject(full_config=True)
    obs=physical_observation([.4,-.2])
    r1,r2=np.random.RandomState(52),np.random.RandomState(52)
    expected,audit=_historical_plan(subject,obs,r1)
    actual,diags=subject.plan(obs,r2,diagnostics=True)
    np.testing.assert_array_equal(expected,actual)
    for ref,record in zip(audit,diags['iterations']):
        assert ref['member']==record['sampled_member']
        assert ref['candidates']==record['candidate_sha256']
        assert ref['elites']==record['elite_indices_sha256']
    s1,s2=r1.get_state(),r2.get_state()
    assert s1[0]==s2[0] and s1[2:]==s2[2:]
    np.testing.assert_array_equal(s1[1],s2[1])


def test_reference_backend_and_batched_backend_match_same_tape():
    subject=_fixture_subject()
    reference=subject.clone();reference.backend='reference';reference.refresh_identity()
    obs=physical_observation([-.7,.1])
    a,d=subject.plan(obs,np.random.RandomState(13),diagnostics=True)
    b,e=reference.plan(obs,np.random.RandomState(13),diagnostics=True)
    np.testing.assert_array_equal(a,b)
    assert d['iterations']==e['iterations']


def test_real_simulator_reward_timecounter_and_observation_contract():
    report=verify_environment_convention()
    assert report['matches_pretransition'] and report['next_state_differs']
    assert report['time_counter_advanced'] and report['valid_observation']
    env,obs=make_env({'theta':1.2,'omega':.7,'elapsed_steps':197,'env_seed':4,'planner_seed':8})
    np.testing.assert_allclose(obs,physical_observation([1.2,.7]),atol=0,rtol=0)
    truncated=False
    for i in range(3):
        _,_,terminated,truncated,_=env.step(np.array([0],np.float32))
        assert not terminated
        assert truncated==(i==2)
    env.close()


def test_full_vs_partial_oracle_and_equality_boundary():
    assert oracle(-300.,200)['failure'] is True
    assert oracle(-299.999,200)['failure'] is False
    assert oracle(-500.,199)['failure'] is None
    assert oracle(-500.,200,elapsed_steps=1)['failure'] is None
    assert oracle(-500.,200,process_error={'type':'InterruptedError'})['failure'] is None


def test_actual_reflected_action_witness_preserves_full_return():
    subject=_fixture_subject()
    rng=np.random.default_rng(41)
    actions=rng.uniform(-2,2,(200,1)).astype(np.float32)
    start={'theta':.45,'omega':-.3,'env_seed':12,'planner_seed':7}
    reflected=dict(start,theta=-start['theta'],omega=-start['omega'])
    first=rollout(subject,start,action_prefix=actions)
    other=rollout(subject,reflected,action_prefix=-actions)
    assert first['steps']==other['steps']==200
    assert first['process_error'] is None and other['process_error'] is None
    assert first['return']==pytest.approx(other['return'],abs=1e-7)
    np.testing.assert_allclose(first['physical_states'],-other['physical_states'],atol=1e-12)
    assert not first['primary_endpoint_eligible']


def test_source_artifact_unchanged_by_model_noise_clone():
    subject=_fixture_subject()
    original={k:v.clone() for k,v in subject.model.state_dict().items()}
    changed=subject.clone({'kind':'model_weight_noise','layer':'net.0.','magnitude':.05,'seed':9})
    for name,tensor in subject.model.state_dict().items():
        assert torch.equal(tensor,original[name])
        if 'net.0.' in name: assert not torch.equal(tensor,changed.model.state_dict()[name])
        else: assert torch.equal(tensor,changed.model.state_dict()[name])


def test_generator_metadata_excludes_primary_common_endpoint():
    subject=_fixture_subject()
    result=rollout(subject,{'theta':.01,'omega':.01,'env_seed':1,'planner_seed':2},
                   metadata={'primary_task_eligible':False,'generator':'pi_fuzz_pool'})
    assert result['oracle_eligible']
    assert result['primary_endpoint_eligible'] is False


def test_zero_magnitude_neural_fault_does_not_claim_internal_change():
    subject=_fixture_subject().clone({'kind':'model_weight_noise','layer':'net.0.','magnitude':0.,'seed':9})
    result=rollout(subject,{'theta':.01,'omega':.01,'env_seed':1,'planner_seed':2})
    assert result['activation']['component_read']
    assert result['activation']['changed_internal'] is False


def test_normalized_sham_compares_the_same_decoded_delta():
    normalization={'kind':'standard','input_mean':[.1,.2,.3,.4],
                   'input_std':[1.5,1.5,2.,.5],
                   'target_mean':[.01,-.01,.02],'target_std':[.8,.9,1.2]}
    subject=_fixture_subject(normalization=normalization).clone({'kind':'sham'})
    _,diagnostics=subject.plan(physical_observation([.1,.2]),np.random.RandomState(33),diagnostics=True)
    for item in diagnostics['iterations']:
        np.testing.assert_allclose(item['raw_delta'],item['active_delta'],atol=1e-7,rtol=1e-6)
    result=rollout(subject,{'theta':.1,'omega':.2,'env_seed':3,'planner_seed':33})
    assert result['activation']['changed_internal'] is False
