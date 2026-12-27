"""Bounded development fixtures, not validation of the user's saved checkpoint."""
import copy
import contextlib
import math
import numpy as np
import pytest
import torch
from pets_revision.fuzz_math import (OnlineGMM, SequenceDensity, RandomNetworkDistillation,
    DiffusionGenerator, reflect_start, physical_distance, cure_log_energy,
    fit_monotone_threshold)
from pets_revision.methods_fuzz import (DISPATCH, observation_membership,
    _mdpmorph_scores)


def test_sequence_density_and_dynamic_em_restore():
    theta=np.linspace(-.3,.3,24)
    observations=np.c_[np.cos(theta),np.sin(theta),np.linspace(-1,1,24)]
    model=SequenceDensity(observations,components=3)
    value,novel=model.evaluate(observations)
    assert math.isfinite(value)
    restored=SequenceDensity.from_state(model.state_dict())
    np.testing.assert_array_equal(model.state.s0,restored.state.s0)
    assert model.evaluate(observations)==restored.evaluate(observations)
    np.testing.assert_array_equal(model.pair.s2,restored.pair.s2)
    # Many state-pair factors remain finite in log space, no arbitrary zero clamp.
    long=np.tile(observations,(20,1))
    assert math.isfinite(model.evaluate(long,update=False)[0])


def test_rnd_target_fixed_predictor_updates_and_resume():
    rnd=RandomNetworkDistillation(seed=42,hidden=8,output=4)
    obs=np.c_[np.ones(4),np.zeros(4),np.linspace(0,.1,4)]
    target=copy.deepcopy(rnd.target.state_dict())
    before=copy.deepcopy(rnd.predictor.state_dict())
    novelty=rnd.observe(obs)
    assert novelty>0 and rnd.updates==4
    for k,v in target.items(): assert torch.equal(v,rnd.target.state_dict()[k])
    assert any(not torch.equal(v,rnd.predictor.state_dict()[k]) for k,v in before.items())
    restored=RandomNetworkDistillation.from_state(rnd.state_dict())
    assert rnd.observe(obs)==restored.observe(obs)
    for k,v in rnd.predictor.state_dict().items(): assert torch.equal(v,restored.predictor.state_dict()[k])


def test_cure_energy_keeps_all_three_terms_and_stays_finite():
    base=cure_log_energy([-100], [1], [1])
    assert cure_log_energy([-200],[1],[1])[0]>base[0]
    assert cure_log_energy([-100],[2],[1])[0]>base[0]
    assert cure_log_energy([-100],[1],[2])[0]>base[0]
    assert np.isfinite(cure_log_energy([-1e9],[1e8],[1e9]))[0]


def test_score_gradient_direction_for_discrete_novelty():
    # Novelty +1 sample has cost 0, -1 sample cost 1. Gradient descent must move
    # Gaussian mean toward +1; a detached novelty-only loss cannot do this.
    mean=torch.tensor(0.,requires_grad=True)
    path=torch.tensor([-1.,1.])
    cost=torch.tensor([1.,0.])
    logp=-.5*(path-mean).square()
    loss=(cost*logp).mean()
    grad=torch.autograd.grad(loss,mean)[0]
    assert float(grad)<0
    assert float(mean-.1*grad)>0


def test_gmbt_path_score_gradient_and_resumed_equivalence():
    model=DiffusionGenerator(seed=7,steps=5,widths=(8,8),learning_rate=1e-3)
    data=np.array([[-.5,-.5],[.5,.5],[-.1,.2]],dtype=float)
    model.pretrain_step(data)
    paths=[model.sample_path()[1] for _ in range(3)]
    assert torch.isfinite(model.path_log_probability(torch.stack(paths))).all()
    checkpoint=model.state_dict()
    restored=DiffusionGenerator.from_state(checkpoint)
    r1=model.joint_step(data,paths,[0.,.5,1.],.1,0.)
    r2=restored.joint_step(data,paths,[0.,.5,1.],.1,0.)
    assert r1==r2
    assert r1['novelty_gradient_norm']>0
    for k,v in model.network.state_dict().items(): assert torch.equal(v,restored.network.state_dict()[k])
    a,pa=model.sample_path();b,pb=restored.sample_path()
    np.testing.assert_array_equal(a,b);assert torch.equal(pa,pb)


def test_reflection_is_exact_pendulum_mechanical_symmetry():
    def step(s,u):
        theta,omega=s
        reward=-(float((theta+np.pi)%(2*np.pi)-np.pi)**2+.1*omega**2+.001*u**2)
        next_omega=np.clip(omega+(15*np.sin(theta)+3*u)*.05,-8,8)
        return np.array([theta+next_omega*.05,next_omega]),reward
    rng=np.random.default_rng(3)
    for _ in range(100):
        state=rng.uniform([-3,-1],[3,1]);a=float(rng.uniform(-2,2))
        plus,r1=step(state,a);minus,r2=step(-state,-a)
        np.testing.assert_allclose(minus,-plus,atol=1e-12)
        assert r1==pytest.approx(r2,abs=1e-12)
    s={'theta':.3,'omega':-.4,'elapsed_steps':0,'env_seed':2,'planner_seed':3}
    assert physical_distance(s,reflect_start(reflect_start(s)))<1e-12


def test_mdpmorph_threshold_signs_and_observation_domain():
    upper=fit_monotone_threshold([0,.2,.5],[.1,.7,1.],'upper')
    lower=fit_monotone_threshold([-10,-20,-5],[-21,-15],'lower')
    assert upper['calibration_reference_alarms']==0 and upper['calibration_mutant_alarms']==2
    assert lower['calibration_reference_alarms']==0 and lower['calibration_mutant_alarms']==1
    assert lower['threshold'] < -20
    assert observation_membership([[1,0,0],[0,1,8]])
    assert not observation_membership([[1,1,0]])
    assert not observation_membership([[1,0,np.nan]])


class DummySubject:
    model_id='synthetic-fixture-model'
    controller_id='synthetic-fixture-controller'
    subject_id='synthetic-fixture'
    def __init__(self,recipe=None): self.recipe=recipe
    def clone(self,recipe=None): return DummySubject(recipe)


class FixtureContext:
    def __init__(self,framework,cap=30,config=None,interrupt_after=None):
        self.framework=framework;self.config=config or {};self.condition='fixture';self.rep=1
        self.cap=cap;self.used=0;self.rng=np.random.default_rng(13)
        self.subject=DummySubject();self.clean_subject=self.subject
        self.identity={'development_fixture':True};self.state=None;self.cache={};self.events=[]
        self.executions={};self.decisions=[];self.fitcache={};self.interrupt_after=interrupt_after
        self.checkpoints=0
    @property
    def remaining(self): return self.cap-self.used
    def sample_start(self):
        return {'theta':float(self.rng.uniform(.01,.2)),'omega':float(self.rng.uniform(-.1,.1)),
                'env_seed':int(self.rng.integers(100000)),'planner_seed':int(self.rng.integers(100000)),
                'elapsed_steps':0}
    def execute(self,start,role='search',subject=None,key=None,action_prefix=None,
                budget_scope='evaluation',metadata=None,**kwargs):
        cachekey=(key,budget_scope,getattr(subject,'recipe',None).__repr__())
        if cachekey in self.executions:return copy.deepcopy(self.executions[cachekey])
        if budget_scope=='evaluation':
            assert self.remaining>0;self.used+=1
        theta=float(start['theta']);omega=float(start['omega'])
        timesteps=12
        states=np.c_[np.linspace(theta,theta*.9,timesteps+1),np.linspace(omega,0,timesteps+1)]
        obs=np.c_[np.cos(states[:,0]),np.sin(states[:,0]),states[:,1]]
        actions=np.full((timesteps,1),.2 if theta>=0 else -.1)
        if action_prefix is not None and len(action_prefix):
            n=min(len(action_prefix),timesteps);actions[:n]=np.asarray(action_prefix)[:n].reshape(n,1)
        ret=-100. if theta>=0 or action_prefix is not None else -500.
        if subject is not None and subject.recipe:
            magnitude=float(subject.recipe.get('magnitude',.01));ret-=magnitude*100
            obs[:,2]+=magnitude*np.arange(timesteps+1)
        # Reward differences vary genuinely with starts, not just an exact binary.
        ret-=abs(theta)*20+omega**2
        result={'return':ret,'failure':ret<=-300,'steps':timesteps,'terminated':False,'truncated':True,
                'observations':obs,'physical_states':states,'actions':actions,
                'rewards':np.full(timesteps,ret/timesteps),'start':start,'role':role,
                'input_id':str(start),'episode_id':str(cachekey),'trace_id':str(cachekey),
                'wall_seconds':.01,'activation':{}}
        self.executions[cachekey]=copy.deepcopy(result)
        return result
    def load_state(self):return copy.deepcopy(self.state)
    def checkpoint(self,state):
        self.state=copy.deepcopy(state);self.checkpoints+=1
        if self.interrupt_after is not None and self.checkpoints>=self.interrupt_after:
            self.interrupt_after=None;raise InterruptedError('development boundary interruption')
    def decision(self,row):self.decisions.append(copy.deepcopy(row))
    def note(self,row):self.events.append(copy.deepcopy(row))
    def heartbeat(self,**kwargs):pass
    def cost_scope(self,name):return contextlib.nullcontext()
    def cached_fit(self,kind,key,fn):
        identity=kind+repr(key)
        if identity not in self.fitcache:self.fitcache[identity]=fn()
        return copy.deepcopy(self.fitcache[identity])


SMALL_CONFIG={
    'MDPFuzz':{'initial_seeds':3,'gmm_components':3},
    'CureFuzz':{'initial_seeds':3,'rnd_hidden':8,'rnd_output':4},
    'pi-Fuzz':{'pool_walks':3,'walk_length':3},
    'GMBT':{'normal_pretrain_samples':16,'training_epochs':1,'training_batches_per_epoch':2,
            'diffusion_steps':5,'hidden_widths':[8,8],'normal_cases_per_cycle':3,'generated_cases_per_cycle':3},
    'MDPMorph':{'calibration_total_inputs':5,'calibration_fraction':.8,'tail_steps':3},
    'FS':{},
}


@pytest.mark.parametrize('framework',list(DISPATCH))
def test_six_method_executable_paths_and_budget(framework):
    ctx=FixtureContext(framework,cap=30,config=SMALL_CONFIG[framework])
    result=DISPATCH[framework](ctx)
    assert result['status']=='completed'
    assert 0<ctx.used<=ctx.cap
    assert ctx.state is not None
    if framework=='GMBT':
        assert result['joint_updates']>=1
        assert result['nonzero_novelty_updates']==sum(x>0 for x in result['novelty_gradient_norms'])
        # This fixture can put every endpoint in a fresh cell. Zero observed
        # novelty signal must not be relabelled as a guided execution.
        if not result['nonzero_novelty_updates']:
            assert result['guided_executions']==0
    if framework=='pi-Fuzz':assert result['confirmed_seed_bugs']>0
    if framework=='MDPMorph':assert len(result['relation_alarms'])==9
    if framework=='CureFuzz':assert result['native_crashes']==0


@pytest.mark.parametrize('framework',['MDPFuzz','CureFuzz','pi-Fuzz','GMBT','FS','MDPMorph'])
def test_method_boundary_resume_same_order_and_outputs(framework):
    fresh=FixtureContext(framework,cap=25,config=SMALL_CONFIG[framework])
    result1=DISPATCH[framework](fresh)
    resumed=FixtureContext(framework,cap=25,config=SMALL_CONFIG[framework],interrupt_after=3)
    with pytest.raises(InterruptedError): DISPATCH[framework](resumed)
    result2=DISPATCH[framework](resumed)
    assert result1==result2
    assert fresh.used==resumed.used
    assert list(fresh.executions)==list(resumed.executions)
    assert fresh.decisions==resumed.decisions

@pytest.mark.parametrize('framework',['MDPFuzz','CureFuzz','pi-Fuzz','GMBT','FS','MDPMorph'])
def test_execution_committed_before_feedback_resumes_even_at_budget_end(framework):
    # Crash after the final execution has committed but before caller feedback.
    # Pending unit descriptors must override the usual remaining-budget guard.
    fresh=FixtureContext(framework,cap=25,config=SMALL_CONFIG[framework])
    result1=DISPATCH[framework](fresh)
    resumed=FixtureContext(framework,cap=25,config=SMALL_CONFIG[framework])
    real_execute=resumed.execute
    stop_at=fresh.used
    injected=False
    def interrupted_execute(*args,**kwargs):
        nonlocal injected
        before=resumed.used
        result=real_execute(*args,**kwargs)
        if not injected and resumed.used==stop_at and resumed.used>before:
            injected=True
            raise InterruptedError('after durable execution, before method feedback')
        return result
    resumed.execute=interrupted_execute
    with pytest.raises(InterruptedError):DISPATCH[framework](resumed)
    result2=DISPATCH[framework](resumed)
    assert injected
    assert result1==result2
    assert list(fresh.executions)==list(resumed.executions)
    assert fresh.decisions==resumed.decisions
