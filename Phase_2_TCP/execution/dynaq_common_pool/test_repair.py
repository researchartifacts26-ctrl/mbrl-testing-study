"""Tests use labelled synthetic fixtures; they do not execute real Gym agents."""
from pathlib import Path
import importlib.util, sys, types, json, tempfile
import numpy as np
import pandas as pd
from scipy import stats
import tcp_mutation_repair as r

COUNTS={}
def check(cond,name):
    if not cond:raise AssertionError(name)
    COUNTS[name]=COUNTS.get(name,0)+1

def metric_checks():
    rng=np.random.default_rng(9124)
    for k in range(100):
        n=int(rng.integers(2,60)); f=rng.integers(0,2,n);f[0]=1;c=rng.uniform(.001,3,n)
        a=r.metrics(f,c);b=r.metrics(f,c*1000)
        check(np.isclose(a['APFDc_midpoint'],b['APFDc_midpoint']),'time_unit_invariance')
        check(np.isclose(a['completion_time_AUC'],b['completion_time_AUC']),'completion_unit_invariance')
        e=r.metrics(f,np.ones(n));check(np.isclose(e['APFD'],e['APFDc_midpoint']),'equal_cost_APFD_identity')
        # Independent area computation (completion-time staircase).
        area=np.dot(c,np.r_[0,np.cumsum(f)[:-1]]/f.sum())/c.sum()
        check(np.isclose(area,a['completion_time_AUC']),'independent_staircase_area')
        check(0<=a['APFDc_midpoint']<=1,'bounded_metric')
    check(r.metrics([0,0],[.1,.2])['APFD'] is None,'no_failures_undefined')

def stats_checks():
    rng=np.random.default_rng(87)
    for k in range(16):
        d=rng.normal(size=6); ours=r.paired_summary(d,seed=k)
        ref=stats.permutation_test((d,),np.mean,permutation_type='samples',n_resamples=np.inf,
                                   alternative='two-sided',vectorized=False).pvalue
        check(np.isclose(ours['p_raw'],ref),'paired_p_scipy_agreement')
    check(r.paired_summary(np.zeros(10))['p_raw']==1,'all_ties_p_one')
    check(r.paired_summary(np.ones(10))['p_raw']==2/1024,'ten_pair_resolution')
    check(np.allclose(r.holm([.01,.04,.03]),[.03,.06,.06]),'holm_hand_example')
    try:
        from statsmodels.stats.multitest import multipletests
        for _ in range(10):
            p=rng.uniform(0,.3,7); check(np.allclose(r.holm(p),multipletests(p,method='holm')[1]),'holm_statsmodels_agreement')
    except ImportError:pass

class FixtureAdapter:
    def __init__(self,fail_once=None):
        self.env='SYNTHETIC_FIXTURE';self.q=np.arange(24,dtype=float).reshape(6,4)/8;self.q_sha='fixture_only'
        self.manifest={'frozen_source_sha256':'synthetic_source'};self.base_env_spec={'gymnasium':'not_a_real_environment'}
        self.profile_calls=0;self.target_calls=0;self.fail_once=fail_once;self.interrupted=False
    def candidate_specs(self,run_id,budget):
        self.budget=budget
        return [{'episode_id':i,'seed':5000+run_id*10000+i,'initial_state':i%6,'mutant':['A','B','C','D'][i//(budget//4)]} for i in range(budget)]
    def profile(self,t,run_id):
        check(self.target_calls==0,'profiling_precedes_target')
        self.profile_calls+=1
        return {'clean_profile_return':float(t['initial_state']-2),'clean_profile_failure':int(t['initial_state']<2),
                'clean_profile_steps':1,'clean_profile_loop_seconds':.001,'clean_profile_wall_seconds':.002}
    def target(self,t,run_id):
        if self.fail_once is not None and self.target_calls==self.fail_once and not self.interrupted:
            self.interrupted=True;raise RuntimeError('intentional fixture interruption')
        self.target_calls+=1
        rng=np.random.default_rng(r.stream_seed(self.env,run_id,t,'mutation'))
        f=int(rng.random()<.6)
        return {'target_return':-float(f),'failure':f,'target_steps':2,'target_loop_seconds':.002,
                'target_wall_seconds':.003,'fixture':True}
    def oracle_description(self):return 'Synthetic fixture only; not an experimental oracle'

def cache_checks():
    with tempfile.TemporaryDirectory() as d:
        a=FixtureAdapter();df=r.run_setting(a,0,12,d,progress_every=100)
        check(a.target_calls==12,'one_target_per_candidate_not_per_method')
        check(a.profile_calls==12,'one_clean_profile_per_candidate')
        check(len(df)==8 and df.FR.nunique()==1,'all_eight_methods_common_FR')
        df2=r.run_setting(a,0,12,d,progress_every=100)
        check(a.target_calls==12 and a.profile_calls==12,'resume_does_not_reexecute_committed_targets')
        check(np.allclose(df.APFD,df2.APFD),'resume_preserves_APFD')
        checks=json.loads((Path(d)/a.env/'run_00'/'COMPLETE.json').read_text())
        check(checks['signal_before_target'],'signal_snapshot_predates_target')
    with tempfile.TemporaryDirectory() as d:
        a=FixtureAdapter(fail_once=5)
        try:r.run_setting(a,0,12,d,progress_every=100)
        except RuntimeError:pass
        check(len(r.load_journal(Path(d)/a.env/'run_00'/'target_outcomes.jsonl'))==5,'interruption_retains_committed_rows')
        df=r.run_setting(a,0,12,d,progress_every=100)
        check(a.target_calls==12 and a.profile_calls==12,'interrupted_resume_reuses_completed_work')
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'journal.jsonl';p.write_bytes(b'{"test_id":"a"}\n{"test_id":')
        rows=r.load_journal(p);check(list(rows)==['a'],'truncated_tail_not_synthesized')
        check(bool(list(Path(d).glob('*.interrupted_tail_*'))),'truncated_tail_preserved_for_audit')
        p.write_text('{"test_id":"a"}')
        r.load_journal(p);check(p.read_bytes().endswith(b'\n'),'complete_tail_newline_recovered')

def rng_checks():
    import random
    np.random.seed(123);random.seed(123);n0=np.random.get_state();p0=random.getstate()
    with r.seeded_legacy_rng(5):v1=(np.random.random(4),[random.random() for _ in range(4)])
    with r.seeded_legacy_rng(5):v2=(np.random.random(4),[random.random() for _ in range(4)])
    check(np.array_equal(v1[0],v2[0]) and v1[1]==v2[1],'isolated_rng_reproducible')
    check(np.array_equal(n0[1],np.random.get_state()[1]) and p0==random.getstate(),'ambient_rng_preserved')
    check(r.stream_seed('A',0,{'episode_id':1,'seed':3,'initial_state':4,'mutant':'x'},'m')!=
          r.stream_seed('A',0,{'episode_id':2,'seed':3,'initial_state':4,'mutant':'x'},'m'),'distinct_candidate_streams')


def source_scoring_checks(package_dir):
    """Imports the original numeric score functions under a type-only fake Gym module.
    No Gym environment episodes are simulated by this check."""
    fake=types.ModuleType('gymnasium');spaces=types.ModuleType('gymnasium.spaces')
    class E:
        def close(self):pass
    class W:pass
    class Discrete:
        def __init__(self,n):self.n=n
    fake.Env=E;fake.Wrapper=W;spaces.Discrete=Discrete;fake.spaces=spaces
    previous={k:sys.modules.get(k) for k in ['gymnasium','gymnasium.spaces']}
    sys.modules['gymnasium']=fake;sys.modules['gymnasium.spaces']=spaces
    try:
        for env in r.ENVS:
            path=Path(package_dir)/'frozen_sources'/f'{env}.py'
            spec=importlib.util.spec_from_file_location('test_source_'+env,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
            q=np.load(Path(package_dir)/'inputs'/f'{env}_Q.npy',allow_pickle=False);m.Q=q
            saved=json.loads((Path(package_dir)/'inputs'/f'{env}_recovered_run0_specs.json').read_text())['specifications']
            pool=[];profiles={};lookup={}
            for t in saved[:60]:
                t=dict(t);t['test_id']=r.candidate_key(env,0,t);pool.append(t)
                ret=float(t['seed']%17-8);profiles[t['test_id']]={'clean_profile_return':ret};lookup[(t['initial_state'],t['seed'])]=ret
            scores,_=r.score_pool(pool,q,profiles)
            def no_episode(initial_state,seed,epsilon=0.0):return {'return':lookup[(initial_state,seed)]}
            m.run_episode=no_episode
            inp=[{**t,'return':profiles[t['test_id']]['clean_profile_return']} for t in pool]
            if env=='Taxi':inp=m.attach_signals(inp)
            fn={'FIFO':'tcp_fifo','Random':'tcp_random','Entropy':'tcp_entropy','Margin':'tcp_margin','Confidence':'tcp_confidence',
                'ValueReturnGap':'tcp_value_return_gap','QVariance':'tcp_q_variance','StateNovelty':'tcp_state_novelty'}
            for name in r.METHODS:
                f=getattr(m,fn[name])
                if env=='Taxi':ordered=f(inp,5000) if name=='Random' else f(inp)
                else:ordered=f(inp,Q=q,seed=5000)
                expected=[t['test_id'] for t in ordered]
                actual=[pool[i]['test_id'] for i in r.order_indices(name,scores,5000)]
                check(expected==actual,'original_source_order_equivalence_'+env)
            if env!='Taxi':
                # Candidate generators for these three tasks do not need Gym execution.
                adapter=object.__new__(r.SourceAdapter);adapter.env=env;adapter.s=m
                generated=adapter.candidate_specs(0,1500)
                check(generated==saved,'recovered_run0_candidate_recipe_'+env)
    finally:
        for k,v in previous.items():
            if v is None:sys.modules.pop(k,None)
            else:sys.modules[k]=v

def target_driver_fixture(package_dir):
    """Execute the actual Taxi adapter driver against a labelled one-step test double."""
    fake=types.ModuleType('gymnasium');spaces=types.ModuleType('gymnasium.spaces')
    class D:
        def __init__(self,n=6):self.n=n
        def seed(self,s):self.last_seed=s
    class E:
        def __init__(self):self.s=0;self.action_space=D();self.observation_space=D(500)
        @property
        def unwrapped(self):return self
        def reset(self,seed=None,**kw):self.s=0;return 0,{}
        def step(self,a):return 0,(10. if a==0 else -1.),True,False,{}
        def close(self):pass
    class W:
        def __init__(self,e):self.env=e;self.action_space=e.action_space;self.observation_space=e.observation_space
        @property
        def unwrapped(self):return self.env.unwrapped
        def reset(self,**kw):return self.env.reset(**kw)
        def step(self,a):return self.env.step(a)
        def close(self):return self.env.close()
    fake.Env=E;fake.Wrapper=W;fake.make=lambda *a,**kw:E();spaces.Discrete=D;fake.spaces=spaces
    previous={k:sys.modules.get(k) for k in ['gymnasium','gymnasium.spaces']}
    sys.modules['gymnasium']=fake;sys.modules['gymnasium.spaces']=spaces
    try:
        path=Path(package_dir)/'frozen_sources'/'Taxi.py'
        spec=importlib.util.spec_from_file_location('_taxi_driver_fixture',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        adapter=object.__new__(r.SourceAdapter);adapter.env='Taxi';adapter.s=m
        adapter.q=np.zeros((500,6),dtype=np.float32);adapter.q[:,0]=10;adapter.q.setflags(write=False)
        adapter.q_content_hash=r.sha(adapter.q.tobytes());adapter.actual_target_calls=0;m.Q=adapter.q
        t={'episode_id':0,'seed':5,'initial_state':0,'mutant':'WA'}
        out=adapter.target(t,0)
        check(out['target_return']==-1 and out['failure']==1,'Taxi_WA_records_mutant_not_clean_result_fixture')
        check(m.Q is adapter.q and r.sha(adapter.q.tobytes())==adapter.q_content_hash,'Taxi_WA_restores_unchanged_Q_fixture')
        out2=adapter.target(t,0)
        check(out['trajectory_sha256']==out2['trajectory_sha256'],'adapter_target_repeatability_fixture')
    finally:
        for k,v in previous.items():
            if v is None:sys.modules.pop(k,None)
            else:sys.modules[k]=v


def run_tests(package_dir=None):
    COUNTS.clear();metric_checks();stats_checks();cache_checks();rng_checks()
    if package_dir is not None:
        source_scoring_checks(package_dir);target_driver_fixture(package_dir)
    return {'all_passed':True,'test_assertions':sum(COUNTS.values()),'checks':dict(COUNTS),
            'scope':'Synthetic fixtures + original numeric score functions; no real Gymnasium agent rollouts',
            'real_agent_evaluation_completed':False}

if __name__=='__main__':
    result=run_tests(Path(__file__).parent)
    (Path(__file__).parent/'test_results.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
