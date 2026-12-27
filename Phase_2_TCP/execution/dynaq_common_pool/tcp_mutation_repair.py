"""Dyna-Q common-pool mutation execution and recorded-oracle metrics."""
from __future__ import annotations
from pathlib import Path
from contextlib import contextmanager
from collections import Counter
import hashlib, importlib.util, itertools, json, os, platform, random, sys, time, zipfile
from datetime import datetime, timezone
import numpy as np
import pandas as pd

METHODS = ('FIFO','Random','Entropy','Margin','Confidence','ValueReturnGap','QVariance','StateNovelty')
ENVS = ('Taxi','FrozenLake','FourRooms','StochasticWindy')
TAGS = {
 'Taxi':('RN','M','R','WA'),
 'FrozenLake':('RewardNoise','RandomAction','ObservationRepeat','ObservationMangle'),
 'FourRooms':('SlipAction','DoorBlock','StepPenalty','GoalRewardNoise'),
 'StochasticWindy':('WindScale','WindNoise','SlipAction','StepPenalty'),
}
VERSION = 'dynaq_common_pool_v1.0'

def utc(): return datetime.now(timezone.utc).isoformat()
def sha(b): return hashlib.sha256(b).hexdigest()
def clean(x):
    if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    if isinstance(x,np.ndarray): return clean(x.tolist())
    if isinstance(x,np.generic): return clean(x.item())
    if isinstance(x,float) and not np.isfinite(x): return None
    if isinstance(x,Path): return str(x)
    return x

def canonical(x): return json.dumps(clean(x),sort_keys=True,separators=(',',':'),allow_nan=False)
def fingerprint(x): return sha(canonical(x).encode())
def save_json(path,x):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp'); tmp.write_text(json.dumps(clean(x),indent=2,sort_keys=True,allow_nan=False))
    os.replace(tmp,path)
def read_json(path): return json.loads(Path(path).read_text())
def atomic_csv(df,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp'); df.to_csv(tmp,index=False); os.replace(tmp,path)

@contextmanager
def seeded_legacy_rng(seed):
    """Isolate NumPy and Python RNG draws for one candidate; sequential only."""
    ns=np.random.get_state(); ps=random.getstate()
    try:
        np.random.seed(int(seed)); random.seed(int(seed)); yield
    finally:
        np.random.set_state(ns); random.setstate(ps)

def stream_seed(env,run_id,test,stream):
    key={k:test[k] for k in ('episode_id','seed','initial_state','mutant')}
    return int(fingerprint([VERSION,env,int(run_id),key,stream])[:8],16)

class SourceAdapter:
    """Load frozen source definitions and a verified Q-table."""
    def __init__(self, env, package_dir, project_root=None, use_packaged_q=False):
        if env not in ENVS: raise ValueError(f'Unsupported environment: {env}.')
        import gymnasium as gym
        if gym.__version__ != '1.3.0':
            raise RuntimeError(f'Gymnasium 1.3.0 is required; found {gym.__version__}.')
        self.env=env; self.package_dir=Path(package_dir)
        self.manifest=read_json(self.package_dir/'source_manifest.json')[env]
        source=self.package_dir/self.manifest['frozen_source_file']
        if sha(source.read_bytes()) != self.manifest['frozen_source_sha256']: raise ValueError('Frozen source changed.')
        qpath=self.package_dir/self.manifest['packaged_checkpoint'] if use_packaged_q else Path(project_root)/self.manifest['checkpoint_drive_path']
        if not qpath.is_file(): raise FileNotFoundError(f'Expected recovered checkpoint: {qpath}')
        self.q_sha=sha(qpath.read_bytes())
        if self.q_sha != self.manifest['checkpoint_sha256']:
            raise ValueError(f'{env}: checkpoint differs from recovered fingerprint. Do not silently use another agent: {qpath}')
        self.q=np.load(qpath,allow_pickle=False); self.q.setflags(write=False)
        expected={'Taxi':(500,6),'FrozenLake':(16,4),'FourRooms':(121,4),'StochasticWindy':(70,4)}[env]
        if self.q.shape != expected or not np.isfinite(self.q).all(): raise ValueError('Invalid Q-table')
        spec=importlib.util.spec_from_file_location(f'_tcp_frozen_{env}',source)
        self.s=importlib.util.module_from_spec(spec); spec.loader.exec_module(self.s); self.s.Q=self.q
        self.q_content_hash=sha(self.q.tobytes()); self.actual_target_calls=0; self.actual_profile_calls=0
        self.checkpoint_path=str(qpath)
        self.base_env_spec=self._env_spec()

    def _env_spec(self):
        import gymnasium as gym
        if self.env=='Taxi': e=gym.make('Taxi-v4')
        elif self.env=='FrozenLake': e=gym.make('FrozenLake-v1',map_name='4x4',is_slippery=True)
        elif self.env=='FourRooms': e=self.s.make_fourrooms()
        else: e=self.s.make_windy()
        try:
            return {'gymnasium':gym.__version__,'repr':str(e),'gym_spec':e.spec.to_json() if e.spec else None,
                    'explicit_loop_horizon':self.s.MAX_STEPS,'source_epsilon':self.s.EPSILON}
        finally:e.close()

    def candidate_specs(self,run_id,budget):
        if budget<=0 or budget%4: raise ValueError('Use a positive budget divisible by four; published target budget is 1500.')
        base=5000+int(run_id)*10000; share=budget//4; records=[]
        initial=[]
        if self.env=='Taxi':
            import gymnasium as gym
            e=gym.make('Taxi-v4')
            try:
                for i in range(budget): initial.append(int(e.reset(seed=base+i)[0]))
            finally:e.close()
        for k,tag in enumerate(TAGS[self.env]):
            for i in range(share):
                seed=base+k*share+i; rng=np.random.default_rng(seed)
                if self.env=='Taxi': state=initial[k*share+i]
                elif self.env=='FrozenLake': state=self.s.fl_random_state(rng)
                elif self.env=='FourRooms':
                    state=self.s.fr_random_valid_state(rng)
                    if tag=='DoorBlock' and self.s.fr_decode(state)==(1,5):
                        state=self.s.fr_random_valid_state(np.random.default_rng(seed+999))
                else: state=self.s.sw_random_state(rng)
                records.append({'episode_id':len(records),'seed':int(seed),'initial_state':int(state),'mutant':tag})
        if self.env!='FrozenLake': np.random.default_rng(base+12345).shuffle(records)
        for i,t in enumerate(records): t['episode_id']=i
        return records

    def check_recovered_specs(self):
        p=self.package_dir/self.manifest['recovered_run0_specs']
        if sha(p.read_bytes()) != self.manifest['specification_file_sha256']:raise ValueError('Recovered specs changed.')
        saved=read_json(p); made=self.candidate_specs(0,1500)
        exact=made==saved['specifications']
        out={'environment':self.env,'run_id':0,'candidate_count':1500,'exact_candidate_recipe_match':exact,
             'recovered_source':saved['source_native_path'],'source_sha256':saved['source_native_sha256']}
        if not exact:
            out['first_disagreements']=[{'generated':a,'recovered':b} for a,b in zip(made,saved['specifications']) if a!=b][:5]
        return out

    def profile(self,t,run_id):
        self.actual_profile_calls+=1
        epsilon=self.s.EPSILON if self.env=='Taxi' else 0.0
        with seeded_legacy_rng(stream_seed(self.env,run_id,t,'clean_profile')):
            t0=time.perf_counter(); r=self.s.run_episode(int(t['initial_state']),int(t['seed']),epsilon=epsilon)
            wall=time.perf_counter()-t0
        return {'clean_profile_return':float(r['return']), 'clean_profile_failure':int(r['failure']),
                'clean_profile_steps':int(r['steps']),'clean_profile_loop_seconds':float(r['time']),
                'clean_profile_wall_seconds':float(wall),'clean_profile_epsilon':epsilon,
                'profile_kind':'separate_unmutated_full_episode_not_target_outcome'}

    def target(self,t,run_id):
        import gymnasium as gym
        adapter=self
        class Observer(gym.Wrapper):
            def __init__(self,e):
                super().__init__(e); self.calls=0; self.last=None; self.digest=hashlib.sha256(); self.base_goal_entered=False
            def step(self,action):
                before=getattr(self.env.unwrapped,'s',None)
                out=self.env.step(action); self.calls+=1; self.last=out
                after=getattr(self.env.unwrapped,'s',None)
                if adapter.env=='FrozenLake' and before!=adapter.s.FL_GOAL and after==adapter.s.FL_GOAL:
                    self.base_goal_entered=True
                self.digest.update(canonical([int(action),out[0],float(out[1]),bool(out[2]),bool(out[3])]).encode())
                return out
        seed=stream_seed(self.env,run_id,t,'mutation'); self.actual_target_calls+=1
        with seeded_legacy_rng(seed):
            t0=time.perf_counter(); tag=t['mutant']
            if tag not in TAGS[self.env]:raise ValueError(f'Unknown mutation {tag}')
            if self.env=='Taxi':
                factory={'RN':self.s._RN_RewardNoise,'M':self.s._M_MangledObs,'R':self.s._R_RepeatObs}
                e=gym.make('Taxi-v4'); e=factory[tag](e) if tag in factory else e
            elif self.env=='FrozenLake':e=self.s._make_rlmutation_env_fl(tag)
            else:e=self.s._make_rlmutation_env(tag)
            e=Observer(e); e.action_space.seed(seed)
            try:
                if self.env=='Taxi':
                    if tag=='WA':
                        # Evaluate the worst-action mutant.
                        self.s.Q=-self.q
                    try:r=self.s._run_episode_on_wrapped(e,int(t['seed']),int(t['initial_state']))
                    finally:self.s.Q=self.q
                elif self.env=='FrozenLake':r=self.s._run_episode_mutant_fl(e,self.q,t['initial_state'],t['seed'],epsilon=0.0)
                elif self.env=='FourRooms':r=self.s._run_episode_mutant_fr(e,self.q,t['initial_state'],t['seed'],epsilon=0.0)
                else:r=self.s._run_episode_mutant(e,self.q,t['initial_state'],t['seed'],epsilon=0.0)
                base=e.unwrapped; base_state=getattr(base,'state',getattr(base,'s',None))
                last=e.last
                observed={'last_observation':int(last[0]) if last else None,'last_reward':float(last[1]) if last else None,
                          'terminated':bool(last[2]) if last else False,'truncated':bool(last[3]) if last else False,
                          'actual_base_state':clean(base_state),'observed_step_calls':e.calls,'trajectory_sha256':e.digest.hexdigest(),
                          'base_goal_entered_during_rollout':bool(e.base_goal_entered) if self.env=='FrozenLake' else None}
            finally:e.close()
            wall=time.perf_counter()-t0
        if sha(self.q.tobytes()) != self.q_content_hash:raise AssertionError('Q-table was altered')
        result={'target_return':float(r['return']),'failure':int(r['failure']), 'target_steps':int(r['steps']),
                'target_loop_seconds':float(r['time']),'target_wall_seconds':float(wall),
                'mutation_seed':seed,'failure_rule':self.oracle_description(),**observed}
        if self.env=='FrozenLake':
            # Diagnostic only: never silently replace the source's reward==1 oracle.
            result['base_state_is_goal']=int(observed['actual_base_state']==self.s.FL_GOAL)
            result['oracle_goal_disagreement']=bool(bool(result['failure']) == bool(result['base_state_is_goal']))
        return result

    def oracle_description(self):
        return {'Taxi':'target episode return < 0; WA uses actual worst-action return',
                'FrozenLake':'source rule: not(done and last observed reward == 1); goal-state diagnostic recorded separately',
                'FourRooms':'final observed state != FR_GOAL_STATE',
                'StochasticWindy':'not done at source MAX_STEPS'}[self.env]


def candidate_key(env,run_id,t):return fingerprint([env,int(run_id),t])

def load_journal(path):
    """Resume only complete, uniquely keyed records. Preserve any interrupted tail."""
    path=Path(path)
    if not path.exists():return {}
    raw=path.read_bytes(); lines=raw.splitlines(keepends=True); rows={}; offset=0
    for i,line in enumerate(lines):
        try:r=json.loads(line)
        except json.JSONDecodeError:
            if i!=len(lines)-1 or line.endswith(b'\n'):raise ValueError(f'Invalid committed JSON record in {path}')
            tail=path.with_name(path.name+'.interrupted_tail_'+str(time.time_ns()));tail.write_bytes(line)
            with path.open('r+b') as f:f.truncate(offset)
            break
        if r['test_id'] in rows:raise ValueError(f'Duplicate committed test ID in {path}')
        rows[r['test_id']]=r;offset+=len(line)
        if i==len(lines)-1 and not line.endswith(b'\n'):
            with path.open('ab') as f:f.write(b'\n')
    return rows

def append_journal(handle,row):
    handle.write(canonical(row)+'\n'); handle.flush()


def score_pool(specs,q,profiles):
    """Use only initial states and separately saved clean-profile returns, never target rows."""
    counts=Counter(t['initial_state'] for t in specs); scores={m:[] for m in METHODS}; costs={}
    for method in METHODS:
        start=time.perf_counter()
        for t in specs:
            v=q[int(t['initial_state'])]
            if method=='FIFO': val=t['episode_id']
            elif method=='Random': val=0.0
            elif method in ('Entropy','Confidence'):
                e=np.exp(v-np.max(v)); probs=e/np.sum(e)
                val=-np.sum(probs*np.log(probs+1e-12)) if method=='Entropy' else np.max(probs)
            elif method=='Margin': s=np.sort(v)[::-1];val=s[0]-s[1]
            elif method=='QVariance':val=np.var(v)
            elif method=='StateNovelty':val=1.0/counts[t['initial_state']]
            else:val=abs(float(np.max(v))-profiles[t['test_id']]['clean_profile_return'])
            scores[method].append(float(val))
        costs[method]=time.perf_counter()-start
    return scores,costs

def order_indices(method,scores,base_seed):
    n=len(scores[method]); idx=list(range(n))
    if method=='Random':np.random.default_rng(int(base_seed)).shuffle(idx);return idx
    reverse=method in ('Entropy','ValueReturnGap','QVariance','StateNovelty')
    return sorted(idx,key=lambda i:scores[method][i],reverse=reverse)


def metrics(failures,durations,wall_durations=None,acquisition_seconds=0.0):
    f=np.asarray(failures,dtype=int); c=np.asarray(durations,dtype=float)
    if len(f)==0 or len(f)!=len(c) or not np.isin(f,[0,1]).all():raise ValueError('Invalid outcome vector')
    if not np.isfinite(c).all() or (c<0).any() or c.sum()<=0:raise ValueError('Invalid duration vector')
    n=len(f);m=int(f.sum());T=float(c.sum());pos=np.flatnonzero(f)
    d={'n_tests':n,'n_failures':m,'FR':float(m/n),'APFD':None,'APFDc_midpoint':None,'completion_time_AUC':None,
       'TTF_tests':None,'TTF_execution_seconds':None,'TTF_wall_plus_acquisition_seconds':None,
       'total_execution_seconds':T,'acquisition_seconds':float(acquisition_seconds),'no_failure':m==0}
    if not m:return d
    cum=np.cumsum(c)
    d.update(APFD=float(1-(pos+1).sum()/(m*n)+1/(2*n)),
             APFDc_midpoint=float(1-np.sum(cum[pos]-c[pos]/2)/(m*T)),
             completion_time_AUC=float(1-cum[pos].sum()/(m*T)),TTF_tests=int(pos[0]+1),
             TTF_execution_seconds=float(cum[pos[0]]))
    wall=c if wall_durations is None else np.asarray(wall_durations,dtype=float)
    if len(wall)!=n or not np.isfinite(wall).all() or (wall<0).any():raise ValueError('Invalid wall durations')
    d['TTF_wall_plus_acquisition_seconds']=float(acquisition_seconds+wall[:pos[0]+1].sum())
    if not(-1e-12<=d['APFDc_midpoint']<=1+1e-12):raise AssertionError('Cost-aware metric bound')
    return d


def run_setting(adapter,run_id,budget,output_root,require_recovered_recipe_match=True,progress_every=100):
    env=adapter.env;root=Path(output_root)/env/f'run_{run_id:02d}';root.mkdir(parents=True,exist_ok=True)
    spec_start=time.perf_counter();specs=adapter.candidate_specs(run_id,budget);gen_sec=time.perf_counter()-spec_start
    for t in specs:t['test_id']=candidate_key(env,run_id,t)
    if len({t['test_id'] for t in specs})!=len(specs):raise ValueError('Candidate identity collision')
    import scipy
    gym_version=adapter.base_env_spec.get('gymnasium')
    contract={'version':VERSION,'environment':env,'run_id':int(run_id),'budget':int(budget),'base_seed':5000+int(run_id)*10000,
              'q_sha256':adapter.q_sha,'source_sha256':adapter.manifest['frozen_source_sha256'],
              'specifications_sha256':fingerprint(specs),'python':platform.python_version(),'numpy':np.__version__,
              'gymnasium':gym_version,'scipy':scipy.__version__,'code_sha256':sha(Path(__file__).read_bytes()),
              'methods':METHODS,'target_semantics':'one actual mutant outcome per test; cached for every ordering',
              'gap_source':'independent clean full-episode profile; acquisition cost charged only to ValueReturnGap',
              'source_oracle':adapter.oracle_description()}
    cp=root/'contract.json'
    if cp.exists() and read_json(cp)!=clean(contract):raise ValueError(f'Resume contract changed: {root}. Use a new output location.')
    if not cp.exists():save_json(cp,contract)
    if not(root/'specifications.json').exists():save_json(root/'specifications.json',specs)
    profiles=load_journal(root/'clean_profiles.jsonl');targets=load_journal(root/'target_outcomes.jsonl')
    valid={t['test_id'] for t in specs}
    if not set(profiles)<=valid or not set(targets)<=valid:raise ValueError('Journal contains unknown tests')
    if targets and len(profiles)!=budget:raise ValueError('Target outcomes exist before all profiling was complete')
    if (root/'COMPLETE.json').exists():
        if len(targets)!=budget or len(profiles)!=budget:raise ValueError('Complete flag has incomplete journals')
        existing=pd.read_csv(root/'results.csv')
        current=fingerprint(sorted((k,v['failure'],v['target_return'],v['target_steps']) for k,v in targets.items()))
        if not existing.shared_outcomes_sha256.eq(current).all():raise ValueError('Completed outcome journal differs from results')
        return existing
    with (root/'clean_profiles.jsonl').open('a') as f:
        for i,t in enumerate(specs):
            if t['test_id'] not in profiles:
                r={'test_id':t['test_id'],**adapter.profile(t,run_id),'completed_utc':utc()}
                append_journal(f,r);profiles[t['test_id']]=r
            if (i+1)%progress_every==0:
                save_json(root/'progress.json',{'stage':'clean_profiling','committed':len(profiles),'budget':budget,'utc':utc()})
        os.fsync(f.fileno())
    signal_path=root/'signals.json'
    if signal_path.exists():
        signal=read_json(signal_path);scores=signal['scores'];score_costs=signal['score_compute_seconds']
        recalculated,_=score_pool(specs,adapter.q,profiles)
        if scores!=recalculated:raise ValueError('Cached scores differ on resume')
    else:
        if targets:raise ValueError('No scoring snapshot exists before target outcomes')
        scores,score_costs=score_pool(specs,adapter.q,profiles)
        signal={'created_utc':utc(),'target_outcomes_present_at_creation':False,'test_ids':[t['test_id'] for t in specs],
                'scores':scores,'score_compute_seconds':score_costs,'generation_seconds':gen_sec,
                'source':'initial_state_Q_and_clean_profiles_only'}
        save_json(signal_path,signal)
    signal_hash=sha(signal_path.read_bytes())
    with (root/'target_outcomes.jsonl').open('a') as f:
        for i,t in enumerate(specs):
            if t['test_id'] not in targets:
                r={'test_id':t['test_id'],'target_started_utc':utc(),'signals_sha256':signal_hash,**adapter.target(t,run_id),
                   'target_completed_utc':utc()}
                append_journal(f,r);targets[t['test_id']]=r
            elif targets[t['test_id']]['signals_sha256']!=signal_hash:raise ValueError('Scoring snapshot changed')
            if (i+1)%progress_every==0:
                print(f'{env} run {run_id}: {len(targets)}/{budget} committed target episodes',flush=True)
                save_json(root/'progress.json',{'stage':'target_evaluation','committed':len(targets),'budget':budget,'utc':utc()})
        os.fsync(f.fileno())
    rows=[]; mapping_hash=fingerprint(sorted((k,v['failure'],v['target_return'],v['target_steps']) for k,v in targets.items()))
    for method in METHODS:
        start=time.perf_counter();indices=order_indices(method,scores,contract['base_seed']);sort_cost=time.perf_counter()-start
        ids=[specs[i]['test_id'] for i in indices]
        if len(ids)!=budget or set(ids)!=valid:raise AssertionError('Ranking lost or duplicated candidates')
        if fingerprint(sorted((k,targets[k]['failure'],targets[k]['target_return'],targets[k]['target_steps']) for k in ids))!=mapping_hash:
            raise AssertionError('Ranking altered shared outcomes')
        ordered=[targets[k] for k in ids]
        profile_cost=sum(r['clean_profile_wall_seconds'] for r in profiles.values()) if method=='ValueReturnGap' else 0.0
        acquisition=profile_cost+score_costs[method]+sort_cost
        met=metrics([r['failure'] for r in ordered],[r['target_loop_seconds'] for r in ordered],
                    [r['target_wall_seconds'] for r in ordered],acquisition)
        rows.append({'environment':env,'phase':'Phase2_CORRECTED_NEW_EVALUATION','framework':'RLMutation','run_id':run_id,
                     'TCP':method,'score_source':'full_clean_profile' if method=='ValueReturnGap' else 'initial_state_or_ordering',
                     'score_compute_seconds':score_costs[method],'sorting_seconds':sort_cost,'profile_cost_seconds':profile_cost,
                     'shared_outcomes_sha256':mapping_hash,'checkpoint_sha256':adapter.q_sha,**met})
        order_table=pd.DataFrame([{'rank':j+1,'test_id':k,'episode_id':specs[indices[j]]['episode_id'],
                    'failure':targets[k]['failure'],'return':targets[k]['target_return'],'steps':targets[k]['target_steps'],
                    'time':targets[k]['target_loop_seconds']} for j,k in enumerate(ids)])
        atomic_csv(order_table,root/'orders'/f'{method}.csv')
    df=pd.DataFrame(rows)
    if df.FR.nunique()!=1 or df.n_tests.nunique()!=1 or df.shared_outcomes_sha256.nunique()!=1:
        raise AssertionError('Common-pool invariant failed')
    atomic_csv(df,root/'results.csv')
    save_json(root/'COMPLETE.json',{'utc':utc(),'input_contract_sha256':fingerprint(contract),'target_record_count':len(targets),
              'profile_record_count':len(profiles),'all_methods_share_outcomes':True,'q_unchanged':True,
              'signal_before_target':all(signal['created_utc']<=r['target_started_utc'] for r in targets.values()),
              'frozenlake_goal_oracle_disagreements':sum(int(r.get('oracle_goal_disagreement',False)) for r in targets.values())})
    return df


def holm(pvalues):
    p=np.asarray(pvalues,float)
    if not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError('Invalid p-values')
    order=np.argsort(p,kind='stable');adj=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]));out=np.empty(len(p));out[order]=adj;return out

def paired_summary(d,seed=42):
    d=np.asarray(d,float)
    if not np.isfinite(d).all() or len(d)<2:raise ValueError('Need at least two complete paired repetitions')
    nz=d[np.abs(d)>1e-14];n=len(nz)
    if n>20:raise ValueError('This study runner supports exact sign flips for up to 20 nonzero pairs')
    obs=abs(d.sum());tol=max(1e-14,abs(obs)*1e-12)
    null=np.array([np.dot(s,nz) for s in itertools.product([-1.,1.],repeat=n)]) if n else np.array([0.])
    p=float(np.mean(np.abs(null)>=obs-tol))
    rng=np.random.default_rng(seed);bs=d[rng.integers(0,len(d),size=(10000,len(d)))].mean(axis=1)
    from scipy.stats import rankdata
    ranks=rankdata(abs(nz)) if n else np.array([])
    rb=float(np.dot(np.sign(nz),ranks)/ranks.sum()) if n else 0.
    return {'n_pairs':len(d),'delta_mean':float(d.mean()),'delta_median':float(np.median(d)),
            'delta_CI_low':float(np.quantile(bs,.025)),'delta_CI_high':float(np.quantile(bs,.975)),
            'p_raw':p,'rank_biserial':rb,'wins':int((d>1e-14).sum()),'ties':int((abs(d)<=1e-14).sum()),'losses':int((d< -1e-14).sum())}


def summarize_campaign(output_root,expected_runs=10,expected_envs=ENVS):
    root=Path(output_root); tables=[]; coverage=[]
    for env in expected_envs:
        pieces=[]
        for run in range(expected_runs):
            p=root/env/f'run_{run:02d}'
            good=(p/'COMPLETE.json').is_file() and (p/'results.csv').is_file()
            coverage.append({'environment':env,'run_id':run,'complete':good})
            if good:pieces.append(pd.read_csv(p/'results.csv'))
        if pieces:tables.append(pd.concat(pieces,ignore_index=True))
    atomic_csv(pd.DataFrame(coverage),root/'coverage.csv')
    if not tables:return pd.DataFrame()
    df=pd.concat(tables,ignore_index=True);atomic_csv(df,root/'corrected_per_run_metrics.csv')
    summary=df.groupby(['environment','TCP'],sort=False).agg(n_runs=('run_id','nunique'),APFD_mean=('APFD','mean'),
                    APFD_std=('APFD','std'),FR_mean=('FR','mean')).reset_index()
    atomic_csv(summary,root/'corrected_descriptive_summary.csv')
    tests=[]
    for env,g in df.groupby('environment',sort=False):
        if g.run_id.nunique()!=expected_runs or expected_runs<2:continue
        pivot=g.pivot(index='run_id',columns='TCP',values='APFD').reindex(columns=METHODS)
        # Never erase no-failure runs silently. No inferential table until all pairs are defined.
        if pivot.isna().any().any():continue
        local=[]
        for meth in METHODS:
            if meth=='FIFO':continue
            s=paired_summary((pivot[meth]-pivot.FIFO).values,int(fingerprint([env,meth])[:8],16))
            local.append({'environment':env,'framework':'RLMutation','TCP':meth,'reference':'FIFO',**s})
        adjusted=holm([r['p_raw'] for r in local])
        for r,p in zip(local,adjusted):r.update(p_holm=float(p),family='all seven recorded methods versus FIFO within environment',
                   interpretation='higher_APFD' if p<.05 and r['delta_mean']>0 else 'lower_APFD' if p<.05 and r['delta_mean']<0 else 'not_resolved')
        tests.extend(local)
    if tests:
        t=pd.DataFrame(tests);atomic_csv(t,root/'corrected_paired_APFD_vs_FIFO.csv')
        t['p_holm_observed_cross_environment']=holm(t.p_raw);atomic_csv(t,root/'cross_environment_sensitivity.csv')
    save_json(root/'CAMPAIGN_STATUS.json',{'utc':utc(),'version':VERSION,'all_requested_settings_complete':all(x['complete'] for x in coverage),
             'completed_settings':sum(x['complete'] for x in coverage),'requested_settings':len(coverage)})
    return summary


def make_output_zip(output_root):
    root=Path(output_root)
    checks=[]
    for p in sorted(root.rglob('*')):
        if p.is_file() and p.name!='output_checksums.csv' and not p.name.endswith('.tmp'):
            checks.append({'path':str(p.relative_to(root)),'bytes':p.stat().st_size,'sha256':sha(p.read_bytes())})
    atomic_csv(pd.DataFrame(checks),root/'output_checksums.csv')
    dest=root.parent/(root.name+'.zip');tmp=dest.with_suffix('.zip.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(root.rglob('*')):
            if p.is_file() and not p.name.endswith('.tmp'):z.write(p,p.relative_to(root))
    os.replace(tmp,dest);return dest


def verify_runtime(adapter):
    """Small real-agent determinism check; never counted as research repetitions."""
    candidates=adapter.candidate_specs(0,1500)
    selected=[next(t for t in candidates if t['mutant']==tag) for tag in TAGS[adapter.env]]
    first={}
    for t in selected:first[t['mutant']]=adapter.target(t,-99)
    records=[]
    for t in reversed(selected):
        second=adapter.target(t,-99)
        compare_keys=[k for k in second if k not in ('target_loop_seconds','target_wall_seconds')]
        equal=all(clean(first[t['mutant']][k])==clean(second[k]) for k in compare_keys)
        records.append({'environment':adapter.env,'mutant':t['mutant'],'test_specification':t,
                        'same_outcome_under_reversed_execution_order':equal,
                        'scope':'runtime_self_check_only_not_a_research_repetition',
                        'first_outcome':first[t['mutant']],'second_outcome':second})
        if not equal:raise RuntimeError(f"{adapter.env}/{t['mutant']}: per-test RNG isolation failed")
    return records


def run_campaign(package_dir,project_root,output_root,environments=ENVS,runs=10,budget=1500,use_packaged_q=False):
    """Execute serially with isolated NumPy and Python RNG state."""
    package_dir=Path(package_dir);root=Path(output_root);root.mkdir(parents=True,exist_ok=True)
    if any(e not in ENVS for e in environments):raise ValueError('Unestablished configuration requested')
    try:
        for source in [package_dir/'tcp_mutation_repair.py',package_dir/'source_manifest.json',*sorted((package_dir/'frozen_sources').glob('*.py'))]:
            rel=source.relative_to(package_dir);dest=root/'code'/rel;dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists() and dest.read_bytes()!=source.read_bytes():raise ValueError('Output folder contains a different code version')
            if not dest.exists():dest.write_bytes(source.read_bytes())
        preflight=[];adapters={}
        for env in environments:
            a=SourceAdapter(env,package_dir,project_root,use_packaged_q);adapters[env]=a
            preflight.append(a.check_recovered_specs())
        save_json(root/'candidate_recipe_checks.json',preflight)
        if not all(x['exact_candidate_recipe_match'] for x in preflight):
            raise RuntimeError('Candidate recipe differs from recovered run0 specification. No target experiment started. Inspect candidate_recipe_checks.json.')
        save_json(root/'source_manifest.json',read_json(package_dir/'source_manifest.json'))
        save_json(root/'environment_specs.json',{e:a.base_env_spec for e,a in adapters.items()})
        for env,a in adapters.items():
            smoke=root/'runtime_checks'/f'{env}.json'
            if not smoke.exists():save_json(smoke,verify_runtime(a))
            for run in range(runs):
                print(f'\n{env} | corrected common-outcome mutation evaluation | run {run+1}/{runs}',flush=True)
                run_setting(a,run,budget,root)
                summarize_campaign(root,runs,environments);make_output_zip(root)
    except BaseException as exc:
        save_json(root/'LAST_INTERRUPTION_OR_ERROR.json',{'utc':utc(),'type':type(exc).__name__,'message':str(exc),
                     'note':'Completed journal rows are retained; do not erase the output folder to resume.'})
        raise
    finally:
        summarize_campaign(root,runs,environments);path=make_output_zip(root)
        print(f'\nSaved outputs: {root}\nUpload ZIP: {path}',flush=True)
    return summarize_campaign(root,runs,environments)
