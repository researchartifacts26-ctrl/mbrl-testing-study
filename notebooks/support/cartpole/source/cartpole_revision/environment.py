"""CartPole physical-state interventions, full traces, and native setup paths."""
from __future__ import annotations
import copy,time
import numpy as np
import gymnasium as gym
import torch
from .util import digest,plain,seed_for,synchronize,sha256
from .subject import models

ORACLE_ID='cartpole_physical_failure_v1'
TAXONOMY_ID='cartpole_multilabel_v1'
ENVIRONMENT_ID='gymnasium_0.29.1_CartPole-v1_500'

def make_env(seed,start=None,elapsed_steps=0,parameters=None):
    env=gym.make('CartPole-v1',max_episode_steps=500)
    obs,info=env.reset(seed=int(seed))
    if parameters:
        allowed={'gravity','masscart','masspole','length','force_mag','tau'}
        if set(parameters)-allowed:raise ValueError('Unsupported physical parameters '+str(set(parameters)-allowed))
        for k,v in parameters.items():
            if not np.isfinite(v) or v<=0:raise ValueError('Physical parameters must be finite and positive')
            setattr(env.unwrapped,k,float(v))
        env.unwrapped.total_mass=env.unwrapped.masspole+env.unwrapped.masscart
        env.unwrapped.polemass_length=env.unwrapped.masspole*env.unwrapped.length
    if start is not None:
        x=np.asarray(start,dtype=np.float64)
        if x.shape!=(4,) or not np.isfinite(x).all() or abs(x[0])>2.4 or abs(x[2])>12*np.pi/180:raise ValueError('Requested start must be a finite, nonterminal four-dimensional physical state')
        env.unwrapped.state=x.copy();env.unwrapped.steps_beyond_terminated=None
        obs=x.astype(np.float32)
    if not 0<=int(elapsed_steps)<500:raise ValueError('Invalid elapsed-step counter')
    env._elapsed_steps=int(elapsed_steps)
    if not np.array_equal(np.asarray(env.unwrapped.state,dtype=np.float32),obs):raise AssertionError('State intervention was erased by reset')
    return env,obs

def snapshot(env):
    return {'physical_state':np.asarray(env.unwrapped.state,dtype=np.float64).tolist(),'rng_state':copy.deepcopy(env.unwrapped.np_random.bit_generator.state),'elapsed_steps':int(env._elapsed_steps),'steps_beyond_terminated':env.unwrapped.steps_beyond_terminated}

def restore_snapshot(state,parameters=None):
    env,obs=make_env(0,state['physical_state'],state['elapsed_steps'],parameters)
    env.unwrapped.np_random.bit_generator.state=copy.deepcopy(state['rng_state']);env.unwrapped.steps_beyond_terminated=state.get('steps_beyond_terminated')
    return env,obs

def independent_oracle(trace,elapsed_start=0):
    """Reconstruct physical violations from stored states, not runtime done flags."""
    states=np.asarray(trace['states'],dtype=float);labels=[]
    if len(states)<2:return {'failure':None,'reason':'no_physical_transition','labels':[]}
    x=states[1:,0];theta=states[1:,2];limit=12*np.pi/180
    if np.any(x < -2.4):labels.append('cart_left_boundary')
    if np.any(x > 2.4):labels.append('cart_right_boundary')
    if np.any(theta < -limit):labels.append('pole_fall_left')
    if np.any(theta > limit):labels.append('pole_fall_right')
    if not np.isfinite(states).all():labels.append('nonfinite_physical_state')
    return {'failure':bool(labels),'labels':labels,'survival_horizon_reached':elapsed_start+len(trace['actions'])>=500 and not labels,'reference':'independent threshold reconstruction from float64 simulator states','truth_unit':'episode_physical_constraint_violation'}

def run_episode(subject,request,controller='historical_head',fault='clean',heartbeat=None,model=None,training=False,env_parameters=None,reward_policy=None):
    req=copy.deepcopy(request);req.setdefault('request_id',digest(req));req.setdefault('seed',0)
    origin=int(req.get('elapsed_steps',0));env,obs=make_env(req['seed'],req.get('start'),origin,env_parameters or req.get('env_parameters'))
    initial=snapshot(env);rng=np.random.default_rng(int(req.get('matched_agent_seed',req['seed'])));rng_before=copy.deepcopy(rng.bit_generator.state)
    attack_rng=np.random.default_rng(seed_for(req['seed'],'native_intervention'))
    if req.get('controller_override')=='clean' or req.get('arm')=='clean':fault='clean'
    traced_arrays={k:[] for k in ['states','observations','policy_observations','actions','rewards','environment_rewards','values','logits','latents','q_values','visits','terminated','truncated','action_source']}
    traced_arrays['states'].append(initial['physical_state']);traced_arrays['observations'].append(obs.tolist())
    prefix=list(req.get('action_prefix',[]));sequence=req.get('action_sequence');setup=req.get('setup_policy');setup_state={};setup_done=setup is None;setup_terminated=False;policy_steps=0;override_steps=[];replay_consistent=True
    max_steps=500-origin;kind=req.get('kind','episode')
    if kind=='pool_walk':max_steps=min(max_steps,int(req['walk_steps']))
    if req.get('max_steps') is not None:max_steps=min(max_steps,int(req['max_steps']))
    suffix=req.get('suffix_steps');terminated=False;truncated=False;stop_reason=None;invalid_action=False
    changed_observation_steps=0;changed_action_steps=0
    infer_seconds=0.;env_seconds=0.;generation_seconds=0.;synchronize(subject.device);begin=time.perf_counter()
    with subject.instrument(fault,model=model) as traced:
        for step in range(max_steps):
            state=np.asarray(env.unwrapped.state,dtype=float);policy_obs=np.asarray(obs,dtype=np.float32).copy();info=None;source='subject_policy';action=None
            if sequence is not None:
                if step>=len(sequence):stop_reason='native_action_sequence_complete';break
                action=int(sequence[step]);source='tester_action_sequence'
            elif step<len(prefix):action=int(prefix[step]);source='tester_action_prefix'
            elif setup is not None and not setup_done:
                from .frameworks.structural import setup_action
                t=time.perf_counter();action,setup_state=setup_action(req,state,setup_state);generation_seconds+=time.perf_counter()-t
                if action is None:
                    setup_done=True
                    if not setup_state.get('reached',False):stop_reason='native_setup_inconclusive';break
                else:source='tester_setup'
            if action is None:
                if suffix is not None and policy_steps>=int(suffix):stop_reason='native_suffix_complete';break
                if kind=='pool_walk' and not req.get('walk_use_policy',True):action=int(rng.integers(2));source='auxiliary_random_walk'
                else:
                    intervention=req.get('sensor_intervention')
                    if intervention and step==int(intervention['step']):policy_obs+=np.asarray(intervention['delta'],dtype=np.float32);override_steps.append(step)
                    if req.get('attack',{}).get('kind')=='nr_observation':
                        from .frameworks.search import perturb_observation
                        policy_obs=np.asarray(perturb_observation(policy_obs,req['attack'],attack_rng),dtype=np.float32);override_steps.append(step)
                    controller_rng_before=copy.deepcopy(rng.bit_generator.state)
                    synchronize(subject.device);t=time.perf_counter();action,info=subject.act(policy_obs,controller,rng,traced,training=training);synchronize(subject.device);infer_seconds+=time.perf_counter()-t
                    if kind in {'starla_replay','starla_mutation'} and 'candidate_trace' in req:
                        expected=req.get('expected_action_sequence',req.get('candidate_trace',{}).get('actions',[]))
                        if step<len(expected) and action!=int(expected[step]):
                            candidate=req['candidate_trace'];sensor=candidate.get('policy_observations',candidate.get('observations',candidate.get('states')))
                            if sensor is None or step>=len(sensor):replay_consistent=False;stop_reason='candidate_observation_missing';break
                            policy_obs=np.asarray(sensor[step],dtype=np.float32);override_steps.append(step);rng.bit_generator.state=controller_rng_before
                            t=time.perf_counter();action,info=subject.act(policy_obs,controller,rng,traced,training=False);synchronize(subject.device);infer_seconds+=time.perf_counter()-t
                            if action!=int(expected[step]):replay_consistent=False;stop_reason='candidate_action_replay_inconsistent';break
                    if req.get('attack',{}).get('kind')=='nr_action':
                        from .frameworks.search import perturb_action
                        old_action=action;action=int(perturb_action(action,req['attack'],attack_rng));changed_action_steps+=int(action!=old_action);source='action_intervention'
                    epsilon=float(req.get('behavior_epsilon',0))
                    if epsilon and rng.random()<epsilon:action=int(rng.integers(2));source='auxiliary_epsilon_action'
                    changed_observation_steps+=int(not np.array_equal(policy_obs,np.asarray(obs,dtype=np.float32)))
                    policy_steps+=1
            if action not in (0,1):invalid_action=True;stop_reason='invalid_action';break
            t=time.perf_counter();next_obs,reward,terminated,truncated,_=env.step(int(action));env_seconds+=time.perf_counter()-t
            true_reward=float(reward)
            if reward_policy is not None:reward=float(reward_policy(state,int(action)))
            traced_arrays['states'].append(np.asarray(env.unwrapped.state,dtype=float).tolist());traced_arrays['observations'].append(np.asarray(next_obs,dtype=np.float32).tolist());traced_arrays['policy_observations'].append(policy_obs.tolist());traced_arrays['actions'].append(int(action));traced_arrays['rewards'].append(float(reward));traced_arrays['environment_rewards'].append(true_reward);traced_arrays['action_source'].append(source);traced_arrays['terminated'].append(bool(terminated));traced_arrays['truncated'].append(bool(truncated))
            for field,key in [('values','value'),('logits','logits'),('latents','latent'),('q_values','q_values'),('visits','visits')]:traced_arrays[field].append(None if info is None else info[key])
            obs=next_obs
            if heartbeat:heartbeat.update(advance=True,completed_steps=int(heartbeat.data.get('completed_steps',0))+1)
            if terminated or truncated:
                setup_terminated=not setup_done or source.startswith('tester_');stop_reason='physical_termination' if terminated else 'environment_time_limit';break
        activation={'component_calls':copy.deepcopy(traced.calls),'internal_changes':copy.deepcopy(traced.changes),'condition':fault,'planner_exercised':controller!='historical_head' and traced.calls['recurrent']>0}
        bootstrap=0.0
        if training and truncated and not terminated:
            v,_,_,_=traced.initial_inference(torch.as_tensor(obs,device=subject.device).reshape(1,4,1,1));bootstrap=float(models.support_to_scalar(v,subject.support_size).item())
    final=snapshot(env);env.close();synchronize(subject.device);wall=time.perf_counter()-begin
    truth=independent_oracle(traced_arrays,origin);physical=bool(terminated);steps=len(traced_arrays['actions']);total=float(sum(traced_arrays['rewards']));labels=list(truth['labels'])
    if truncated:labels.append('time_limit_truncation')
    if total<350:labels.append('return_below_350_diagnostic')
    if invalid_action:labels.append('invalid_action')
    success=final['elapsed_steps']>=500 and not physical and not invalid_action
    if success:labels.append('survival_success')
    pure_policy=not prefix and sequence is None and setup is None and not req.get('attack') and not req.get('sensor_intervention') and kind not in {'pool_walk','starla_replay','witness_replay'} and suffix is None and not req.get('behavior_epsilon')
    input_id=digest({'physical_start':initial['physical_state'],'elapsed_steps':origin,'request_intervention':{k:v for k,v in req.items() if k not in {'request_id','role','seed','pair_id','parent_index','source_request_id'}},'environment_parameters':env_parameters or {}})
    row={'schema_version':1,'episode_id':digest({'request':req,'controller':subject.controller_id(controller),'fault':fault}),'request':req,'input_id':input_id,'subject_id':subject.subject_id,'controller_id':subject.controller_id(controller),'controller':controller,'condition':fault,'fault_instance_id':digest({'subject':subject.subject_id,'fault':fault}),'oracle_id':ORACLE_ID,'taxonomy_id':TAXONOMY_ID,'dataset_split_id':req.get('dataset_split_id','search'),'trace':traced_arrays,'initial_snapshot':initial,'final_snapshot':final,'agent_rng_before':rng_before,'agent_rng_after':copy.deepcopy(rng.bit_generator.state),'return':total,'episode_return':total,'steps':steps,'physical_failure':physical,'failure':physical,'failure_labels':labels,'success':success,'terminated':bool(terminated),'truncated':bool(truncated),'historical_return350_failure':bool((terminated or truncated) and steps<500 and total<350),'low_return350_diagnostic':total<350,'invalid_action':invalid_action,'process_error':None,'stop_reason':stop_reason,'independent_truth':truth,'oracle_agrees_with_independent_truth':truth['failure']==physical,'activation':activation,'setup':setup_state,'setup_terminated':setup_terminated,'policy_steps':policy_steps,'replay_consistent':replay_consistent,'sensor_override_steps':override_steps,'common_endpoint_eligible':pure_policy,'native_unit':'full_policy_episode' if pure_policy else 'method_specific_execution','charged_physical_executions':1,'bootstrap_value':bootstrap,'cost':{'execution_wall_seconds':wall,'agent_inference_seconds':infer_seconds,'environment_seconds':env_seconds,'setup_generation_seconds':generation_seconds,'other_execution_seconds':max(0.,wall-infer_seconds-env_seconds-generation_seconds),'exclusive_children_of':'execution_wall_seconds'},'elapsed_seconds':wall}
    row.update(changed_observation_steps=changed_observation_steps,changed_action_steps=changed_action_steps,randomness_matching={'physical_dynamics':'deterministic given exact state and actions','controller':'same private initial RNG stream; divergent tree paths can consume different draws','intervention':'separate RNG so sensor/action noise cannot shift controller RNG by itself'})
    return plain(row)

class NativeAdapter:
    def __init__(self,subject,config,heartbeat=None):
        from pathlib import Path
        self.subject=subject;self.model=subject.model;self.config=config;self.heartbeat=heartbeat;self.support_size=subject.support_size;self.checkpoint_sha256=subject.checkpoint_sha;self.controller_id=subject.controller_id('declared_mcts25');self.identity={'subject_id':subject.subject_id,'controller_id':self.controller_id}
        code=Path(__file__).parent
        paths=['native_learning.py','frameworks/learning.py','environment.py','subject.py','vendor/muzero_general/models.py','vendor/muzero_general/search_reference.py']
        self.source_hash=digest({p:sha256(code/p) for p in paths});self.progress=(lambda **kw:heartbeat.update(advance=True,**kw)) if heartbeat else (lambda **kw:None)
    def clone(self):return self.subject.clone()
    def self_play(self,model,seed,env_parameters=None,reward_policy=None):
        req={'seed':seed,'role':'native_learning','dataset_split_id':'native_learning','request_id':digest(['native_selfplay',seed,env_parameters])}
        row=run_episode(self.subject,req,'declared_mcts25','clean',self.heartbeat,model=model,training=True,env_parameters=env_parameters,reward_policy=reward_policy)
        trace=row['trace']
        return {'states':trace['states'],'actions':trace['actions'],'rewards':trace['rewards'],'environment_rewards':trace['environment_rewards'],'policies':trace['visits'],'values':trace['values'],'terminated':trace['terminated'],'truncated':trace['truncated'],'bootstrap_value':row['bootstrap_value'],'start':row['initial_snapshot']['physical_state'],'seed':seed,'cost':row['cost']}
    def evaluate(self,model,seeds,env_parameters=None):
        return [run_episode(self.subject,{'seed':int(seed),'role':'native_evaluation','dataset_split_id':'native_evaluation'},'declared_mcts25','clean',self.heartbeat,model=model,env_parameters=env_parameters) for seed in seeds]
    def evaluate_cases(self,model,requests,env_parameters=None):
        return [run_episode(self.subject,{**req,'role':'native_suite_evaluation','dataset_split_id':'native_test_suite'},'declared_mcts25','clean',self.heartbeat,model=model,env_parameters=env_parameters) for req in requests]
    def auxiliary_episode(self,seed,behavior_epsilon=0.2):
        row=run_episode(self.subject,{'seed':int(seed),'role':'offline_dataset','behavior_epsilon':behavior_epsilon,'dataset_split_id':'cusum_training'},'declared_mcts25','clean',self.heartbeat)
        return {**row['trace'],'return':row['return'],'cost':row['cost'],'episode_id':row['episode_id']}

