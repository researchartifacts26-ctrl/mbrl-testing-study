"""Development mechanism fixtures; never evidence about the user's checkpoint."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'package'))
from cartpole_revision.native_learning import (LearningSpec, MuZeroContinuation, NativeJobRunner,
    scalar_to_support, support_to_scalar, normalize_episode, td_target, apply_transition_mutations)
from cartpole_revision.frameworks.learning import (AdaStopEngine, FuzzyRewardPolicy,
    fuzzy_compliance, fuzzy_trend, muprl_pair, muprl_population, source_gaussian_glm,
    cusum_sieve, mutation_relations, native_workload_plan, default_settings)
from cartpole_revision.vendor.muzero_general.models import MuZeroNetwork


def model_fixture():
    torch.manual_seed(42)
    cfg=SimpleNamespace(network='fullyconnected', observation_shape=(4,1,1),stacked_observations=0,
        action_space=[0,1],encoding_size=8,fc_reward_layers=[8],fc_value_layers=[8],fc_policy_layers=[8],
        fc_representation_layers=[8],fc_dynamics_layers=[8],support_size=5)
    return MuZeroNetwork(cfg).eval()


def play_fixture(model, seed, env_parameters, reward_policy):
    """Synthetic three-transition rollout solely for optimizer/recovery tests."""
    rng=np.random.default_rng(seed)
    states=rng.normal(0,.03,(4,4))
    actions=np.array([0,1,0])
    policies=[];values=[]
    with torch.no_grad():
        for state in states[:-1]:
            v,_,p,_=model.initial_inference(torch.as_tensor(state,dtype=torch.float32).reshape(1,4,1,1))
            policies.append(p.softmax(-1)[0].numpy())
            values.append(float(support_to_scalar(v,5).item()))
    rewards=np.ones(3)
    if reward_policy:
        rewards=np.array([reward_policy(s,a) for s,a in zip(states[:-1],actions)])
    return dict(states=states,actions=actions,rewards=rewards,policies=policies,values=values,
                terminated=True,truncated=False,bootstrap_value=0.0)


def spec_fixture():
    return LearningSpec(checkpoint_sha256='fixture_sha',controller_id='fixture_mcts',source_hash='fixture_source',
        seed=129,episodes=4,updates_per_episode=2,batch_size=2,unroll_steps=2,td_steps=2,
        min_replay_episodes=1,support_size=5,replay_max_episodes=8,checkpoint_every_updates=1)


def test_genuine_recurrent_learning_and_interrupted_resume():
    torch.set_num_threads(1)
    original=model_fixture();spec=spec_fixture()
    full=MuZeroContinuation(spec,original,play_fixture)
    expected=full.run(lambda state:None)
    assert expected['completed_updates']==8
    assert any(not torch.equal(a,b) for a,b in zip(original.state_dict().values(),full.model.state_dict().values()))
    saved=[]
    class Disconnect(Exception):pass
    def checkpoint(state):
        saved.append(deepcopy(state))
        if state['completed_updates']==3:
            raise Disconnect()
    interrupted=MuZeroContinuation(spec,original,play_fixture)
    with pytest.raises(Disconnect):interrupted.run(checkpoint)
    resumed=MuZeroContinuation(spec,original,play_fixture,resume=saved[-1])
    actual=resumed.run(lambda state:None)
    assert actual['completed_updates']==8
    for name,value in full.model.state_dict().items():
        assert torch.equal(value,resumed.model.state_dict()[name]),name
    assert full.rng.bit_generator.state==resumed.rng.bit_generator.state
    assert full.episode_seeds==resumed.episode_seeds


def test_runner_reuses_exact_nei_prefix_and_weights_only_cache(tmp_path):
    torch.set_num_threads(1)
    adapter=SimpleNamespace(model=model_fixture(),self_play=play_fixture)
    runner=NativeJobRunner(adapter,tmp_path)
    spec=spec_fixture()
    original=runner.run(spec)
    mutant=runner.run(replace(spec,operators=({'name':'NEI','episodes':2},)))
    assert mutant['completed_episodes']==2
    assert mutant['prefix_reuse']['exact_prefix'] is True
    assert mutant['physical_training_cost_this_invocation']=={'self_play':0.0,'optimization':0.0}
    runner._load=lambda *args: (_ for _ in ()).throw(AssertionError('must not load replay on cache hit'))
    cached=runner.run(spec)
    assert cached['reuse_route']=='inference_weights_only_no_optimizer_or_replay_load'
    assert cached['reused'] is True
    for name,value in original['model'].state_dict().items():
        assert torch.equal(value,cached['model'].state_dict()[name])


def test_return_target_terminal_and_truncation_distinct():
    ep={'actions':[0,1],'rewards':[1.,1.],'values':[3.,4.],
        'terminated':np.array([False,True]),'bootstrap_value':0.0}
    assert td_target(ep,0,.5,3)==1.5
    ep['terminated'][-1]=False;ep['bootstrap_value']=8.
    assert td_target(ep,0,.5,3)==3.5
    assert td_target(ep,1,.5,3)==5.
    assert td_target(ep,2,.5,3)==8.


def test_source_mts_changes_actual_bootstrap_target():
    ep={'actions':np.array([0,1]),'states':np.zeros((3,4)), 'rewards':np.ones(2),
        'values':np.array([2.,2.]),'terminated':np.array([False,True]),
        'bootstrap_value':0.,'counterfactual_terminal_value':6.}
    mutant=apply_transition_mutations(ep,[{'name':'MTS'}],np.random.default_rng(4),[])
    assert mutant['bootstrap_value']==6.
    assert td_target(mutant,0,.5,2)>td_target(ep,0,.5,2)


def test_adastop_real_sequence_and_resume():
    cfg={'budget':80,'block_size':10,'permutations':512}
    engine=AdaStopEngine(cfg,np.random.default_rng(7))
    req=engine.ask()
    assert len(req)==20 and engine.ask()==req
    state=engine.state_dict()
    resumed=AdaStopEngine(cfg,np.random.default_rng(7));resumed.load_state_dict(state)
    assert resumed.ask()==req
    rows=[{'return':100. if r['adastop_arm']==0 else 0.,'episode_id':i} for i,r in enumerate(req)]
    engine.tell(rows);resumed.tell(rows)
    assert engine.verdict()==resumed.verdict()
    assert engine.verdict()['native_alarm'] is True


def test_fuzzy_state_filter_and_source_trend():
    policy=FuzzyRewardPolicy([[0,0,0,0],[1,0,0,0]],[0,1],scale=[1,1,1,1])
    ep={'states':[[0,0,0,0],[0,0,0,0],[0,0,0,0]],'actions':[0,1]}
    compliance=fuzzy_compliance(ep,policy)
    assert compliance['value']==.5 # wrong action remains in denominator
    assert compliance['included_steps']==2
    assert fuzzy_trend([.1,.2,.3,.4,.5,.6],window=2)['passes']
    assert not fuzzy_trend([.9,.9,.9,.1,.1,.1],window=2)['passes']


def test_muprl_source_fisher_filter_and_unknown_denominators():
    pair=muprl_pair([False]*50,[True]*30+[False]*20)
    assert pair['source_fisher_killed'] is True
    report=muprl_population([pair,pair],2)
    assert report['source_killing_rate']==1.0 and report['trivial'] is False
    weaker=muprl_pair([True]*50,[False]*50)
    report=muprl_population([weaker,weaker],2)
    assert report['native_alarm'] is None and report['source_killing_rate'] is None
    assert muprl_population([pair],2)['status']=='pending_population'
    assert source_gaussian_glm([500,500],[500,500])['native_killed'] is False
    assert source_gaussian_glm([500,500],[1,1])['native_killed'] is None
    assert not mutation_relations([[1],[1]],[])['strongly_subsuming']


def _cusum_fixture(change):
    rng=np.random.default_rng(33)
    episodes=[]
    for i in range(30):
        s=rng.uniform(-.4,.4,(21,4));a=rng.integers(2,size=20)
        r=.3*s[:-1,0]+a*.5+rng.normal(0,.08,20)+(1. if change and i>=15 else 0.)
        episodes.append(dict(states=s.tolist(),actions=a.tolist(),rewards=r.tolist(),terminated=False))
    return episodes


def test_cusum_fqi_multiplier_positive_and_support_gate():
    cfg={'degree':1,'gamma':0.,'bootstrap_samples':99,'bootstrap_batch':16,
         'state_scale':[1,1,1,1],'fqi_iterations':20,'split_fractions':[.3,.5,.7]}
    result=cusum_sieve(_cusum_fixture(True),cfg,seed=9)
    assert result['status']=='computed_episodic_adaptation'
    assert result['p_value']<=.02 and result['native_alarm'] is True
    missing=_cusum_fixture(False)
    for ep in missing:ep['actions']=[0]*20
    result=cusum_sieve(missing,cfg)
    assert result['status']=='inconclusive_support_or_fitting' and result['native_alarm'] is None


def test_training_id_independent_of_consumer_and_plan_ids_exact():
    adapter=SimpleNamespace(checkpoint_sha256='x',controller_id='y',source_hash='z',support_size=5)
    rl=native_workload_plan('RLMutation',adapter,mode='validate_first')
    mu=native_workload_plan('μPRL',adapter,mode='validate_first')
    assert rl['unique_learning_jobs'][0]['training_id']==mu['unique_learning_jobs'][0]['training_id']
    plan=native_workload_plan('F-Oracle',adapter,mode='validate_first',first_block=2)
    job=plan['unique_learning_jobs'][0]
    assert job['identity']['reward_policy']['kind']=='fuzzy_triangular_cartpole'
    assert job['training_id']==__import__('cartpole_revision.native_learning',fromlist=['digest']).digest(job['identity'])


def test_pac_mutates_vendor_elu_policy_head_and_retains_other_components():
    model=model_fixture()
    spec=replace(spec_fixture(),operators=({'name':'PAC'},))
    learner=MuZeroContinuation(spec,model,play_fixture)
    assert any(isinstance(x,torch.nn.Tanh) for x in learner.model.prediction_policy_network.modules())
    assert any(isinstance(x,torch.nn.ELU) for x in learner.model.representation_network.modules())
    obs=torch.tensor([.01,.02,.03,.04]).reshape(1,4,1,1)
    with torch.no_grad():
        assert not torch.equal(model.initial_inference(obs)[2],learner.model.initial_inference(obs)[2])


def test_native_corrupt_current_recovery_preserves_evidence_and_timing_gap(tmp_path):
    import json
    torch.set_num_threads(1)
    adapter=SimpleNamespace(model=model_fixture(),self_play=play_fixture)
    runner=NativeJobRunner(adapter,tmp_path);spec=spec_fixture()
    result=runner.run(spec)
    directory=Path(result['directory'])
    manifest=json.loads((directory/'commit.json').read_text())
    bad=directory/manifest['current']['file'];bad.write_bytes(b'corrupted-fixture')
    (directory/'completed.json').unlink();(directory/'final_weights.pt').unlink()
    recovered=runner.run(spec)
    assert recovered['timing_complete'] is False
    assert recovered['recovery_receipts']
    receipt=json.loads(Path(recovered['recovery_receipts'][0]).read_text())
    assert receipt['recovered_from_previous'] is True
    assert receipt['timing_gap'] is True
    assert bad.exists() and bad.read_bytes()==b'corrupted-fixture'


class NativeFixtureAdapter:
    """Synthetic scheduler fixture; no claimed CartPole production evidence."""
    checkpoint_sha256='fixture_checkpoint';controller_id='fixture_controller';source_hash='fixture_source';support_size=5
    def __init__(self):self.model=model_fixture();self.calls=0
    def self_play(self,model,seed,env_parameters,reward_policy):
        self.calls+=1
        return play_fixture(model,seed,env_parameters,reward_policy)
    def evaluate(self,model,seeds,env_parameters):
        score=500. if env_parameters.get('masscart',1.)<=2 and env_parameters.get('masspole',.1)<=.5 else 50.
        return [{'return':score,'failure':score<500,'episode_id':str(seed),'subject_id':'fixture',
                 'cost':{'execution_wall_seconds':0.0001}} for seed in seeds]


def test_native_scheduler_paths_and_population_pending(tmp_path):
    from cartpole_revision.frameworks.learning import execute_native
    torch.set_num_threads(1)
    adapter=NativeFixtureAdapter()
    settings={'allow_native_learning':True,'learning':{'episodes':6,'updates_per_episode':1,'batch_size':2,
        'unroll_steps':2,'td_steps':2,'min_replay_episodes':1,'replay_max_episodes':8}}
    f={**settings,'intended_policies':2,'window':2}
    first=execute_native('F-Oracle',adapter,tmp_path,f,'validate_first')
    assert first['status']=='pending_policy_trials' and first['completed_trials']==1
    final=execute_native('F-Oracle',adapter,tmp_path,f,'continue_campaign')
    assert final['status']=='complete' and final['completed_trials']==2
    r={**settings,'training_blocks':2,'operators':[{'name':'NDF'},{'name':'ILF'}],
       'max_HOM':0,'evaluation_episodes':4,'max_boundary_iterations':2,'boundary_depth':0}
    first=execute_native('RLMutation',adapter,tmp_path,r,'validate_first')
    assert first['status']=='pending_training_population'
    final=execute_native('RLMutation',adapter,tmp_path,r,'continue_campaign')
    assert final['status']=='complete_declared_continuation_population'
    m={**settings,'training_blocks':2,'operator_configurations':[{'name':'SDF','value':.5},{'name':'NEI','episode_fraction':.5}],
       'evaluation_episodes':4}
    final=execute_native('μPRL',adapter,tmp_path,m,'continue_campaign')
    assert final['status']=='complete_declared_continuation_population'
    assert len(final['configurations'])==2
    a={**settings,'training_blocks':2,'evaluation_episodes':3,'max_search_points':2}
    first=execute_native('AlphaTest',adapter,tmp_path,a,'validate_first')
    assert first['status']=='pending_independent_adaptation_blocks'
    first_calls=adapter.calls
    repeated=execute_native('AlphaTest',adapter,tmp_path,a,'validate_first')
    assert repeated['status']=='pending_independent_adaptation_blocks' and adapter.calls==first_calls
    final=execute_native('AlphaTest',adapter,tmp_path,a,'continue_campaign')
    assert final['status']=='complete_declared_search_budget'
    assert 'heatmap' in final
    count=adapter.calls
    saved=execute_native('AlphaTest',adapter,tmp_path,a,'analyze_only')
    assert saved['protocol_id']==final['protocol_id'] and adapter.calls==count


def test_timeout_endpoint_masks_and_original_rewards_retained():
    model=model_fixture();spec=spec_fixture()
    ep=normalize_episode({'states':np.zeros((2,4)),'actions':[0],'rewards':[.25],
        'environment_rewards':[1.],'policies':[[.5,.5]],'values':[2.],
        'terminated':False,'truncated':True,'bootstrap_value':7.},11)
    learner=MuZeroContinuation(spec,model,play_fixture)
    learner.replay=[ep];learner.priorities=[np.ones(1)]
    batch=learner._batch()
    assert batch['values'][0,1].item()==7.
    assert batch['value_masks'][0].tolist()==[1.,1.,0.]
    assert batch['policy_masks'][0].tolist()==[1.,0.,0.]
    assert batch['reward_masks'][0].tolist()==[0.,1.,0.]
    assert ep['environment_rewards'].tolist()==[1.] and ep['rewards'].tolist()==[.25]


def test_standalone_nei_is_exact_clean_prefix_including_replay_rng():
    torch.set_num_threads(1)
    model=model_fixture();spec=spec_fixture();prefix=[]
    clean=MuZeroContinuation(spec,model,play_fixture)
    def capture(state):
        if state['completed_episodes']==2 and state['pending_updates']==0:
            prefix.append(deepcopy(state))
    clean.run(capture)
    short=MuZeroContinuation(replace(spec,operators=({'name':'NEI','episodes':2},)),model,play_fixture)
    short.run(lambda state:None)
    assert prefix
    for name,value in prefix[-1]['model'].items():
        assert torch.equal(value,short.model.state_dict()[name]),name
    assert prefix[-1]['rng']==short.rng.bit_generator.state
    assert prefix[-1]['completed_updates']==short.completed_updates
    assert all(np.array_equal(a,b) for a,b in zip(prefix[-1]['priorities'],short.priorities))


def test_native_deadline_pause_commits_then_resumes(tmp_path):
    import json,time
    from cartpole_revision.native_learning import SessionBudgetReached
    torch.set_num_threads(1)
    adapter=SimpleNamespace(model=model_fixture(),self_play=play_fixture,deadline=time.monotonic()-1)
    runner=NativeJobRunner(adapter,tmp_path);spec=spec_fixture()
    with pytest.raises(SessionBudgetReached) as error:
        runner.run(spec)
    directory=tmp_path/spec.training_id
    assert (directory/'session_pause.json').exists()
    committed=json.loads((directory/'commit.json').read_text())
    assert committed['current']['episodes']==0
    assert error.value.details['boundary']=='committed_episode_or_optimizer_update'
    adapter.deadline=None
    result=runner.run(spec)
    assert result['completed_episodes']==4 and result['timing_complete'] is True


def test_native_evaluation_deadline_commits_each_episode_without_reexecution(tmp_path):
    import json,time
    from cartpole_revision.frameworks.learning import _cached_eval
    from cartpole_revision.native_learning import SessionBudgetReached
    class PauseAdapter(NativeFixtureAdapter):
        def __init__(self):super().__init__();self.eval_calls=0;self.deadline=None
        def evaluate(self,model,seeds,env_parameters):
            self.eval_calls+=len(seeds)
            rows=super().evaluate(model,seeds,env_parameters)
            if self.eval_calls==1:self.deadline=time.monotonic()-1
            return rows
    adapter=PauseAdapter()
    with pytest.raises(SessionBudgetReached):
        _cached_eval(adapter,tmp_path,adapter.model,'model_id',[1,2],{})
    assert adapter.eval_calls==1
    progress=list((tmp_path/'evaluations/in_progress').glob('*/progress.json'))
    assert len(progress)==1 and json.loads(progress[0].read_text())['completed_cases']==1
    adapter.deadline=None
    rows=_cached_eval(adapter,tmp_path,adapter.model,'model_id',[1,2],{})
    assert len(rows)==2 and adapter.eval_calls==2
    receipt=next((tmp_path/'evaluations').glob('*.cost.json'))
    assert json.loads(receipt.read_text())['cost']['timing_gap'] is False


def test_fqi_iteration_deadline_resumes_identical_coefficients(monkeypatch):
    from cartpole_revision.frameworks import learning
    from cartpole_revision.native_learning import SessionBudgetReached
    episodes=_cusum_fixture(False)
    s=np.concatenate([np.asarray(e['states'])[:-1] for e in episodes])
    sn=np.concatenate([np.asarray(e['states'])[1:] for e in episodes])
    a=np.concatenate([np.asarray(e['actions']) for e in episodes])
    r=np.concatenate([np.asarray(e['rewards']) for e in episodes])
    terminal=np.zeros(len(a),bool)
    cfg={'state_scale':[1,1,1,1],'degree':1,'gamma':.5,'max_condition':1e10,
         'fqi_iterations':100,'fqi_tolerance':1e-8,'tie_tolerance':1e-7}
    full=learning.fit_sieve_fqi(s,a,r,sn,terminal,cfg)
    saved=[];clock=[0]
    def now():clock[0]+=1;return float(clock[0])
    with monkeypatch.context() as patch:
        patch.setattr(learning.time,'monotonic',now)
        with pytest.raises(SessionBudgetReached):
            learning.fit_sieve_fqi(s,a,r,sn,terminal,cfg,deadline=4,save_state=lambda x:saved.append(deepcopy(x)))
    assert saved and saved[-1]['completed_iterations']>0
    resumed=learning.fit_sieve_fqi(s,a,r,sn,terminal,cfg,initial_state=saved[-1])
    assert full['identified'] and resumed['identified']
    assert np.array_equal(full['beta'],resumed['beta'])
    assert full['iterations']==resumed['iterations']


def test_unfinished_native_resume_checks_execution_fingerprint():
    model=model_fixture();spec=spec_fixture()
    learner=MuZeroContinuation(spec,model,play_fixture)
    state=deepcopy(learner.state_dict())
    state['execution_fingerprint']['torch_version']='different_fixture_runtime'
    with pytest.raises(ValueError,match='execution fingerprint'):
        MuZeroContinuation(spec,model,play_fixture,resume=state)
