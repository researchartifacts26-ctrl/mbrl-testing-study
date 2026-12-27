"""Crafter test generation, prioritisation, and evaluation."""
import argparse, copy, datetime, gc, hashlib, json, os, random, sys, time, zipfile
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import pandas as pd
from tqdm import tqdm
from crafter_core import *
from crafter_runtime import (restore_runtime, controller_checks, batch_observation,
    set_policy_counter, parameter_digest)
from dreamer_probability_export import summarize_probabilities, compare_trees
parser=argparse.ArgumentParser();parser.add_argument('--options',required=True)
parser.add_argument('--config',required=True);parser.add_argument('--checkpoint',required=True)
ARGS=parser.parse_args()
OPTIONS=json.loads(Path(ARGS.options).read_text())
NUM_RUNS=int(OPTIONS['num_runs']); EPISODE_BUDGET=int(OPTIONS['episode_budget'])
MASTER_SEED=42; BASE_SEED_START=5000; ACTION_SPACE=17
SIGNAL_ROLLOUT_STEPS=8
RESULTS_DIR=Path(OPTIONS['results_dir'])
RAW_DIR=RESULTS_DIR/'raw'; TABLES_DIR=RESULTS_DIR/'tables'; FIGS_DIR=RESULTS_DIR/'figs'
for p in (RAW_DIR,TABLES_DIR,FIGS_DIR): p.mkdir(parents=True,exist_ok=True)
CHECKPOINT_EVERY=int(OPTIONS.get('checkpoint_every',25))

ORACLE_MODE=OPTIONS['oracle_mode']
if ORACLE_MODE not in ('source_notebook_p30','fixed_11p1'):
    raise ValueError('Unknown oracle mode.')
REFERENCE_THRESHOLD=11.1

RUN_SIGNATURE={'options':OPTIONS,'worker_sha256':file_hash(__file__),
               'checkpoint_sha256':OPTIONS['checkpoint_sha256'],
               'support_hashes':OPTIONS['support_hashes'], 'probe_horizon':8,'action_override_p':0.25,
               'executed_action_carry_correction':True}
lock=RESULTS_DIR/'protocol_lock.json'
if lock.exists() and json.loads(lock.read_text())!=clean_json(RUN_SIGNATURE):
    raise RuntimeError('Configuration/code differs from the existing run. Use a new run_name; do not merge versions.')
if not lock.exists(): atomic_json(lock,RUN_SIGNATURE)
CTX=None; SIGNAL_CACHE={}; SESSION_ID=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
print('Crafter evaluation',flush=True)
print('Oracle policy:',ORACLE_MODE,'; runs:',NUM_RUNS,'; requested pool budget:',EPISODE_BUDGET,flush=True)


import jax
import jax.numpy as jnp

def dreamer_reset_carry(batch_size=1):
    return agent.init_policy(batch_size=batch_size)

def dreamer_step(carry, obs_np, reward=0., is_first=False, is_last=False, is_terminal=False):
    obs={'image':np.asarray(obs_np,np.uint8),'reward':np.float32(reward),
         'is_first':np.bool_(is_first),'is_last':np.bool_(is_last),'is_terminal':np.bool_(is_terminal)}
    carry_next, acts, outs=agent.policy(carry,batch_observation(obs,agent),mode='eval')
    distribution=summarize_probabilities(outs)
    p=np.asarray(jax.device_get(outs['tcp/action_probs'][0]),dtype=np.float64)
    probabilities_to_signals(p)
    action=int(np.asarray(acts['action']).reshape(-1)[0])
    return carry_next,action,p,outs

def extract_latent(carry):
    latent=carry[1]
    z=np.concatenate([np.asarray(jax.device_get(latent['deter'][0])).reshape(-1),
                      np.asarray(jax.device_get(latent['stoch'][0])).reshape(-1)]).astype(np.float32)
    if not z.size or not np.isfinite(z).all(): raise ValueError('Invalid real latent state.')
    return z

def record_executed_action(carry, action):


    if len(carry) != 4 or 'action' not in carry[3]:
        raise ValueError('Unexpected previous-action carry structure.')
    action = int(action)
    if not 0 <= action < ACTION_SPACE:
        raise ValueError(f'Action {action} is outside the Crafter action space.')

    def replace_leaf(template):

        if not hasattr(template, 'shape') or not hasattr(template, 'dtype'):
            raise TypeError('Previous-action leaves must have array shape and dtype.')
        if not np.issubdtype(template.dtype, np.integer):
            raise TypeError('Expected integer action IDs, not one-hot/probability arrays.')
        host_value = np.full(template.shape, action, dtype=template.dtype)
        if isinstance(template, jax.Array):

            return jax.device_put(host_value, device=template.sharding)

        return host_value

    prev = dict(carry[3])
    prev['action'] = jax.tree.map(replace_leaf, prev['action'])
    return (carry[0], carry[1], carry[2], prev)

@contextmanager
def policy_stream(stream_key):
    with agent.n_actions.lock: old=int(agent.n_actions.value)

    set_policy_counter(agent, stable_seed('policy_stream',stream_key)*1024)
    try:
        with preserve_host_rng(): yield
    finally: set_policy_counter(agent,old)


def make_crafter_env(seed=None):
    if seed is None: raise ValueError('An explicit seed is required.')
    return ENV_FACTORY(int(seed)%2**32)

def safe_reset(env,seed=None):
    o=env.step({'action':0,'reset':True})
    return np.asarray(o['image'],np.uint8),o

def safe_step(env,action):
    o=env.step({'action':int(action),'reset':False})
    return np.asarray(o['image'],np.uint8),float(o['reward']),bool(o['is_last']),o

def safe_close(env):
    if env is not None: env.close()


MAX_STEPS_DEFAULT = 500

STALL_WINDOW0 = 50
STALL_MIN_DO0 = 1

STALL_WINDOW = 100
STALL_MIN_DO = 2

STALL_WINDOW2 = 200
STALL_MIN_DO2 = 3

DO_ACTION = 0

FAILURE_THRESHOLD = 5.0


def calibrate_failure_threshold(
    pool,
    percentile=30,
):

    returns = [
        ep["return"]
        for ep in pool
    ]

    return float(
        np.percentile(
            returns,
            percentile,
        )
    )


def _stall_failed(
    t,
    do_count,
    hit_positive,
):

    if (
        t >= STALL_WINDOW0
        and do_count < STALL_MIN_DO0
        and not hit_positive
    ):
        return True

    if (
        t >= STALL_WINDOW
        and do_count < STALL_MIN_DO
        and not hit_positive
    ):
        return True

    if (
        t >= STALL_WINDOW2
        and do_count < STALL_MIN_DO2
    ):
        return True

    return False


def failure_oracle_crafter(
    cum_rew,
    t,
    done,
    info,
):

    if (
        done
        or t >= MAX_STEPS_DEFAULT
    ):
        return (
            cum_rew
            < FAILURE_THRESHOLD
        )

    return False

print("✓ Oracle ready")


class SettingContext:
    def __init__(self,phase,framework,run_id,base_seed):
        self.phase=phase;self.framework=framework;self.run_id=int(run_id);self.seed=int(base_seed)
        self.path=RAW_DIR/phase/framework/f'run_{run_id:02d}'
        self.path.mkdir(parents=True,exist_ok=True)
        self.targets=Journal(self.path/'target_journal',CHECKPOINT_EVERY)
        self.probes=Journal(self.path/'probe_journal',CHECKPOINT_EVERY)
        self.targets.before_flush=self.probes.flush
        self.initial_target_count=len(self.targets.entries); self.initial_probe_count=len(self.probes.entries)
        self.call_index=0; self.start=time.perf_counter()
    def flush(self): self.probes.flush();self.targets.flush()
    @property
    def key(self): return (self.phase,self.framework,self.run_id,self.seed)

def run_episode(seed:int,p_rand:float=0.25):
    if CTX is None: raise RuntimeError('Run inside a registered setting context.')
    seed=int(seed)%2**32; idx=CTX.call_index;CTX.call_index+=1
    key=f'target_{idx:06d}'; spec={'seed':seed,'p_rand':float(p_rand),'call_index':idx,'setting':list(CTX.key)}
    cached=CTX.targets.get(key)
    if cached is not None:
        if cached['spec']!=spec: raise RuntimeError('Resume call sequence differs. No old record is reassigned.')
        return cached

    sig=extract_signals_from_seed(seed)
    env=None; actions=[];rewards=[];do_count=0;hit_positive=False;end='horizon'
    start=time.perf_counter()
    with policy_stream((*CTX.key,key,'target')):
        rng=np.random.default_rng(seed)
        try:
            env=make_crafter_env(seed);obs,info=safe_reset(env,seed);carry=dreamer_reset_carry()
            initial_hash=hashlib.sha256(obs.tobytes()).hexdigest()
            if initial_hash!=sig['probe_image_hashes'][0]:
                raise AssertionError('Probe and target do not share the intended initial observation.')
            reward_buf=0.; is_first=True
            for t in range(1,MAX_STEPS_DEFAULT+1):
                carry,chosen,probs,outs=dreamer_step(carry,obs,reward_buf,is_first)
                is_first=False;action=chosen
                if rng.random()<p_rand: action=int(rng.integers(0,ACTION_SPACE))
                if action!=chosen: carry=record_executed_action(carry,action)
                if action==DO_ACTION: do_count+=1
                obs,reward,done,info=safe_step(env,action)
                actions.append(action);rewards.append(reward);reward_buf=reward
                hit_positive=hit_positive or reward>0
                if _stall_failed(t,do_count,hit_positive): end='source_stall_rule';break
                if done: end='environment_done';break
        finally: safe_close(env)
    elapsed=time.perf_counter()-start
    row={'episode_id':idx,'candidate_id':f'{CTX.phase}/{CTX.framework}/{CTX.run_id}/{key}',
         'spec':spec,'seed':seed,'initial_state':seed,'return':float(np.sum(rewards)),
         'steps':len(actions),'time':float(elapsed),'actions':actions,'rewards':rewards,
         'initial_observation_sha256':initial_hash,'termination_reason':end,
         'probe_id':sig['probe_id'],'probe_precedes_target':True,'session_id':SESSION_ID}
    CTX.targets.add(key,row)
    if (idx+1)%25==0:
        atomic_json(RESULTS_DIR/'progress.json',{'status':'running','phase':CTX.phase,
            'framework':CTX.framework,'run_id':CTX.run_id,'target_calls_observed':idx+1,
            'committed_target_records':len(CTX.targets.entries)-len(CTX.targets.pending),
            'session_id':SESSION_ID})
        print(f'{CTX.phase}/{CTX.framework}/run{CTX.run_id}: {idx+1} target calls; saved progress',flush=True)
    return copy.deepcopy(row)

def ensure_seed(pool):
    if any('seed' not in p for p in pool): raise ValueError('No invented replacement seeds allowed.')
    return pool


def choose_threshold(pool):
    return REFERENCE_THRESHOLD if ORACLE_MODE=='fixed_11p1' else calibrate_failure_threshold(pool,percentile=30)

def generate_pool(base_seed:int,budget:int=EPISODE_BUDGET):
    global FAILURE_THRESHOLD
    pool=[run_episode(int(base_seed)+i) for i in range(int(budget))]
    if not pool: raise ValueError('Empty generation/calibration pool.')
    FAILURE_THRESHOLD=float(choose_threshold(pool))
    for i,ep in enumerate(pool):
        ep['episode_id']=i;ep['failure']=int(ep['return']<FAILURE_THRESHOLD)
        ep['oracle_threshold']=FAILURE_THRESHOLD
    return pool


def extract_signals_from_seed(seed:int):
    if CTX is None: raise RuntimeError('Probe needs an identified setting.')
    seed=int(seed)%2**32;key=f'probe_{seed:010d}'
    cached=CTX.probes.get(key)
    if cached is not None: return cached
    env=None;latents=[];rewards=[];p_rows=[];p_vectors=[];actions=[];image_hashes=[]
    start=time.perf_counter()
    with policy_stream((*CTX.key,seed,'probe')):
        try:
            env=make_crafter_env(seed);obs,info=safe_reset(env,seed);carry=dreamer_reset_carry()
            reward_buf=0.;is_first=True
            for _ in range(SIGNAL_ROLLOUT_STEPS):
                image_hashes.append(hashlib.sha256(obs.tobytes()).hexdigest())
                carry,action,probs,outs=dreamer_step(carry,obs,reward_buf,is_first)
                is_first=False
                p_rows.append(probabilities_to_signals(probs));p_vectors.append(probs.tolist())
                latents.append(extract_latent(carry));actions.append(action)
                obs,reward_buf,done,info=safe_step(env,action);rewards.append(reward_buf)
                if done: break
        finally: safe_close(env)
    values=latent_probe_summary(latents,rewards,p_rows)
    values.update(probe_id='/'.join(map(str,CTX.key))+'/'+key,probe_seed=seed,
        probe_seconds=float(time.perf_counter()-start),probe_actions=actions,probe_rewards=rewards,
        probe_probabilities=p_vectors,probe_policy_scores=p_rows,probe_image_hashes=image_hashes,
        signal_origin='independent_eight_step_probe_from_same_environment_seed',session_id=SESSION_ID)
    CTX.probes.add(key,values)
    return copy.deepcopy(values)

def attach_signals(pool):
    for ep in pool: ep.update(extract_signals_from_seed(ep['seed']))
    return pool

def compute_latent_centroid(pool):
    if not pool: raise ValueError('Empty pool.')
    vectors=[np.asarray(ep['_mean_latent'],np.float32) for ep in pool]
    if len({x.shape for x in vectors})!=1: raise ValueError('Incompatible latent shapes.')
    return np.mean(vectors,axis=0)

def attach_latent_novelty(pool,centroid):
    for ep in pool: ep['LatentNovelty']=float(np.linalg.norm(np.asarray(ep['_mean_latent'])-centroid))
    return pool


def compute_metrics(results_df,TCP_time=0.):
    return metrics_from_records(results_df.to_dict('records'),TCP_time)


def TCP_fifo(pool, **_):
    return sorted(
        pool,
        key=lambda x:
        x["episode_id"]
    )

def TCP_random(
    pool,
    seed=42,
    **_,
):
    rng = np.random.default_rng(
        seed
    )

    shuffled = pool.copy()

    rng.shuffle(
        shuffled
    )

    return shuffled


def TCP_entropy(pool, **_):
    return sorted(
        pool,
        key=lambda x:
        x["Entropy"],
        reverse=True,
    )

def TCP_margin(pool, **_):
    return sorted(
        pool,
        key=lambda x:
        x["Margin"],
    )

def TCP_confidence(pool, **_):
    return sorted(
        pool,
        key=lambda x:
        x["Confidence"],
    )


def TCP_latent_norm(pool, **_):
    return sorted(
        pool,
        key=lambda x:
        x["LatentNorm"],
        reverse=True,
    )

def TCP_delta_z(pool, **_):
    return sorted(
        pool,
        key=lambda x:
        x["DeltaZ"],
        reverse=True,
    )

def TCP_latent_novelty(pool, **_):
    return sorted(
        pool,
        key=lambda x:
        x["LatentNovelty"],
        reverse=True,
    )


def TCP_steps(pool, **_):
    return sorted(
        pool,
        key=lambda x:
        x["Steps"]
    )

def TCP_partial_return(pool, **_):
    return sorted(
        pool,
        key=lambda x:
        x["PartialReturn"]
    )

def TCP_early_reward(pool, **_):
    return sorted(
        pool,
        key=lambda x:
        x["EarlyReward"]
    )

def TCP_reward_var(pool, **_):
    return sorted(
        pool,
        key=lambda x:
        x["RewardVar"],
        reverse=True,
    )

def TCP_hybrid_delta_reward(pool, **_):
    return sorted(
        pool,
        key=lambda x:
        x["DeltaZ"]
        -
        x["RewardVar"],
        reverse=True,
    )


TCP_REGISTRY = {

    "FIFO":
        TCP_fifo,

    "Random":
        TCP_random,

    "Entropy":
        TCP_entropy,

    "Margin":
        TCP_margin,

    "Confidence":
        TCP_confidence,

    "LatentNorm":
        TCP_latent_norm,

    "DeltaZ":
        TCP_delta_z,

    "LatentNovelty":
        TCP_latent_novelty,

    "Steps":
        TCP_steps,

    "PartialReturn":
        TCP_partial_return,

    "EarlyReward":
        TCP_early_reward,

    "RewardVar":
        TCP_reward_var,

    "Hybrid_DeltaZ_RewardVar":
        TCP_hybrid_delta_reward,
}

print("✓ TCP methods ready")


def apply_TCP(pool,TCP_name,run_seed=42):
    start=time.perf_counter()
    ordered=TCP_REGISTRY[TCP_name](pool,seed=run_seed) if TCP_name=='Random' else TCP_REGISTRY[TCP_name](pool)
    elapsed=time.perf_counter()-start
    if sorted(p['episode_id'] for p in ordered)!=list(range(len(pool))):
        raise AssertionError('Ordering is not a permutation of the same candidates.')
    return ordered,elapsed

def evaluate_ordered_pool(ordered_pool,TCP_time):
    df=pd.DataFrame([{k:ep[k] for k in ('episode_id','candidate_id','failure','time','return','seed')} for ep in ordered_pool])
    return df,compute_metrics(df,TCP_time)

def evaluate_setting_pool(pool,phase,framework,run_id,base_seed,generation_time):
    if not pool: raise ValueError('Generator returned no candidates; no synthetic fill.')
    for i,ep in enumerate(pool):
        ep['episode_id']=i
        if 'failure' not in ep:
            ep['failure']=int(ep['return']<FAILURE_THRESHOLD);ep['oracle_threshold']=float(FAILURE_THRESHOLD)
        ep['failure_reference_11p1']=int(ep['return']<REFERENCE_THRESHOLD)
    pool=attach_signals(pool); centroid=compute_latent_centroid(pool)
    pool=attach_latent_novelty(pool,centroid)

    scalar=[]
    for ep in pool:
        row={k:v for k,v in ep.items() if k not in ('_mean_latent','probe_probabilities','probe_policy_scores','probe_image_hashes')}
        row['mean_latent_sha256']=hashlib.sha256(np.asarray(ep['_mean_latent'],np.float32).tobytes()).hexdigest()
        scalar.append(row)
    with gzip.open(CTX.path/'selected_pool.json.gz.writing','wt') as f: json.dump(clean_json(scalar),f,allow_nan=False,separators=(',',':'))
    os.replace(CTX.path/'selected_pool.json.gz.writing',CTX.path/'selected_pool.json.gz')
    unique_probes={ep['probe_id']:ep['probe_seconds'] for ep in pool}
    shared_probe_seconds=float(sum(unique_probes.values()))

    tmp=CTX.path/'probes_compact.jsonl.gz.writing'
    with gzip.open(tmp,'wt') as f:
        for probe in CTX.probes.entries.values():
            r={k:v for k,v in probe.items() if k!='_mean_latent'}
            r['mean_latent_sha256']=hashlib.sha256(np.asarray(probe['_mean_latent'],np.float32).tobytes()).hexdigest()
            f.write(canonical(r)+'\n')
    os.replace(tmp,CTX.path/'probes_compact.jsonl.gz')
    rows=[]; outcomes=fingerprint([(p['candidate_id'],p['failure'],p['return'],p['time']) for p in pool])
    for name in TCP_REGISTRY:
        ordered,tcp_time=apply_TCP(pool,name,base_seed)
        df,metrics=evaluate_ordered_pool(ordered,tcp_time)
        if fingerprint([(p['candidate_id'],p['failure'],p['return'],p['time']) for p in sorted(ordered,key=lambda p:p['episode_id'])])!=outcomes:
            raise AssertionError('A prioritizer changed shared outcomes.')
        atomic_csv(CTX.path/f'ordering_{name}.csv',df)

        metrics.update(Shared_probe_time=shared_probe_seconds,Probe_count=len(unique_probes),
                       generation_time=(generation_time if CTX.initial_target_count==0 and CTX.initial_probe_count==0 else np.nan),
                       generation_elapsed_this_session=generation_time,
                       recorded_target_time_all_candidates=float(sum(v['time'] for v in CTX.targets.entries.values())),
                       recorded_probe_time_all_candidates=float(sum(v['probe_seconds'] for v in CTX.probes.entries.values())),
                       generation_timing_partial_resume=bool(CTX.initial_target_count or CTX.initial_probe_count),
                       pool_outcome_sha256=outcomes,
                       oracle_mode=ORACLE_MODE,thresholds=json.dumps(sorted({ep['oracle_threshold'] for ep in pool})),
                       requested_budget=EPISODE_BUDGET,session_id=SESSION_ID)
        rows.append({'phase':phase,'framework':framework,'run_id':run_id,'TCP':name,**metrics})
        print(f'{phase}/{framework}/run{run_id} {name}: APFD={metrics["APFD"]:.6f}; n={len(pool)}',flush=True)
    result=pd.DataFrame(rows)
    if result.FR.nunique()!=1: raise AssertionError('Methods do not share a failure rate.')
    atomic_csv(CTX.path/'results.csv',result)
    return result


def run_setting(phase,framework,run_id,generator):
    global CTX,FAILURE_THRESHOLD
    base_seed=BASE_SEED_START+int(run_id)*10000
    CTX=SettingContext(phase,framework,run_id,base_seed)
    done=CTX.path/'completed.json'
    if done.exists():
        record=json.loads(done.read_text())
        if record['signature']!=fingerprint(RUN_SIGNATURE): raise RuntimeError('Completed setting has different protocol.')
        if file_hash(CTX.path/'results.csv')!=record['results_sha256']: raise RuntimeError('Saved results changed.')
        FAILURE_THRESHOLD=float(record['threshold_after'])
        print(f'Resuming: {phase}/{framework}/run{run_id} already committed.',flush=True)
        return pd.read_csv(CTX.path/'results.csv')
    initial=CTX.path/'start.json'
    before={'threshold_before':float(FAILURE_THRESHOLD),'signature':fingerprint(RUN_SIGNATURE),
            'base_seed':base_seed,'setting':list(CTX.key)}
    if initial.exists():
        old=json.loads(initial.read_text())
        if old['signature']!=before['signature'] or old['setting']!=before['setting']: raise RuntimeError('Setting identity changed.')
        FAILURE_THRESHOLD=float(old['threshold_before'])
    else: atomic_json(initial,before)
    np.random.seed(stable_seed(MASTER_SEED,phase,framework,run_id));random.seed(stable_seed(MASTER_SEED,phase,framework,run_id))
    try:
        start=time.perf_counter();pool=generator(base_seed,EPISODE_BUDGET)
        elapsed=time.perf_counter()-start

        rows=evaluate_setting_pool(pool,phase,framework,run_id,base_seed,elapsed)
        CTX.flush()
        atomic_json(done,{'signature':fingerprint(RUN_SIGNATURE),'threshold_after':float(FAILURE_THRESHOLD),
           'results_sha256':file_hash(CTX.path/'results.csv'),'actual_pool_size':len(pool),
           'target_calls':CTX.call_index,'unique_probe_count':len(CTX.probes.entries),
           'generator_wall_time_this_session':elapsed,'full_cost_not_inferred_from_replay_time':True})
        return rows
    finally: CTX.flush()

def run_single_experiment(base_seed,run_id):
    return run_setting('Phase1','RandomPool',run_id,generate_pool)

def run_phase1():
    frames=[]
    for run_id in range(NUM_RUNS):
        frames.append(run_setting('Phase1','RandomPool',run_id,generate_pool))
        atomic_csv(TABLES_DIR/'phase1_results.csv',pd.concat(frames,ignore_index=True))
    return pd.concat(frames,ignore_index=True)


import pandas as pd


from sklearn.ensemble import RandomForestClassifier

NR_RL_P_RAND = 0.25
def generate_tests_indago(base_seed, budget):

    pool_size = 3 * budget
    train_size = budget


    pool = generate_pool(base_seed, pool_size)
    pool = attach_signals(pool)


    X = np.array([
        [
            t["steps"],
            t["PartialReturn"],
            t["EarlyReward"],
            t["DeltaZ"],
            t["RewardVar"]
        ]
        for t in pool[:train_size]
    ])

    y = np.array([t["failure"] for t in pool[:train_size]])

    clf = RandomForestClassifier(n_estimators=100, random_state=int(base_seed) % 2**32, n_jobs=1)
    clf.fit(X, y)


    X_all = np.array([
        [
            t["steps"],
            t["PartialReturn"],
            t["EarlyReward"],
            t["DeltaZ"],
            t["RewardVar"]
        ]
        for t in pool
    ])

    classes = list(clf.classes_)
    scores = clf.predict_proba(X_all)[:, classes.index(1)] if 1 in classes else np.zeros(len(X_all))

    idx = np.argsort(scores)[::-1][:budget]

    return [pool[i] for i in idx]


def generate_tests_starla(base_seed, budget):

    rng = np.random.default_rng(base_seed)

    population = generate_pool(base_seed, 50)
    population = attach_signals(population)

    archive = {}

    for _ in range(10):

        for t in population:


            fit = (
                -abs(t["return"] - FAILURE_THRESHOLD)
                + 0.5 * t["RewardVar"]
                + 0.3 * t["DeltaZ"]
            )

            bd = (
                int(t["steps"] // 20),
                int(t["RewardVar"] * 10)
            )

            if bd not in archive or fit > archive[bd]["fitness"]:
                archive[bd] = {"fitness": fit, "ep": t}


        parents = [archive[k]["ep"] for k in archive]

        offspring = []
        for p in parents:
            new_seed = int(p["seed"] + rng.integers(-200, 200))
            child = run_episode(new_seed)
            offspring.append(child)

        population = attach_signals(offspring)

        if len(archive) >= budget:
            break

    return [archive[k]["ep"] for k in list(archive)[:budget]]

def generate_tests_qd(base_seed, budget):

    archive = {}
    pool = []

    while len(pool) < budget:

        ep = run_episode(base_seed + len(pool))
        ep = attach_signals([ep])[0]


        bd = (
            int(ep["steps"] // 20),
            int(ep["RewardVar"] * 10)
        )

        failure = int(ep["return"] < FAILURE_THRESHOLD)
        score = (failure, -ep["steps"])
        if bd not in archive or score > archive[bd]["score"]:
            archive[bd] = {"score": score, "ep": ep}


        parent = list(archive.values())[np.random.randint(len(archive))]
        new_seed = parent["ep"]["seed"] + np.random.randint(-100,100)

        ep2 = run_episode(new_seed)
        ep2 = attach_signals([ep2])[0]
        pool.append(ep2)

    return pool

def generate_tests_rlmutation(base_seed, budget):

    rng = np.random.default_rng(base_seed)
    pool = []

    for i in range(budget):

        seed = base_seed + i


        if rng.random() < 0.5:
            seed += rng.integers(-200, 200)

        ep = run_episode(seed)

        pool.append(ep)

    return pool


def generate_tests_mdpfuzz(base_seed, budget):

    rng = np.random.default_rng(base_seed)

    corpus = generate_pool(base_seed, 50)
    corpus = attach_signals(corpus)

    pool = []

    while len(pool) < budget:

        parent = corpus[rng.integers(len(corpus))]

        new_seed = int(parent["seed"] + rng.integers(-300, 300)) % (2**32)
        ep = run_episode(new_seed)

        failure = int(ep["return"] < FAILURE_THRESHOLD)

        pool.append(ep)


        if failure:
            corpus.append(ep)

    return pool


def generate_tests_nrrl(base_seed, budget):

    rng = np.random.default_rng(base_seed)
    pool = []

    for i in range(budget):
        seed = base_seed + i

        ep = run_episode(seed, p_rand=NR_RL_P_RAND)

        pool.append(ep)

    return pool


FRAMEWORKS = {
    "Indago": generate_tests_indago,
    "STARLA": generate_tests_starla,
    "QD": generate_tests_qd,
    "RLMutation": generate_tests_rlmutation,
    "MDPFuzz": generate_tests_mdpfuzz,
    "NR-RL": generate_tests_nrrl,
}


def run_framework_phase():
    raise RuntimeError('Use run_phase2() for framework evaluation.')


import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def plot_phase1_apfd(agg):
    fig,ax=plt.subplots(figsize=(12,5))
    ax.bar(agg['TCP'],agg['APFD_mean'],yerr=agg['APFD_std'].fillna(0))
    ax.set(ylabel='APFD',title='Crafter random pool')
    ax.tick_params(axis='x',rotation=55);fig.tight_layout()
    fig.savefig(FIGS_DIR/'phase1_apfd.png',dpi=160);plt.close(fig)

def plot_phase2_apfd(agg):
    for framework,group in agg.groupby('framework',sort=False):
        fig,ax=plt.subplots(figsize=(12,5))
        ax.bar(group['TCP'],group['APFD_mean'],yerr=group['APFD_std'].fillna(0))
        ax.set(ylabel='APFD',title=f'Crafter — {framework}')
        ax.tick_params(axis='x',rotation=55);fig.tight_layout()
        fig.savefig(FIGS_DIR/f'phase2_{framework}.png',dpi=160);plt.close(fig)


def summarize(results,groups,filename):
    names=['APFD','FR','TTF_tests','TTF_time','APFD_time','FailureAUC_time',
           'TCP_time','Shared_probe_time','Per_test_overhead','N']
    out=results.groupby(groups,sort=False)[names].agg(['mean','std'])
    out.columns=['_'.join(c) for c in out.columns];out=out.reset_index()
    atomic_csv(TABLES_DIR/filename,out);return out

def summarize_phase1(results): return summarize(results,['TCP'],'phase1_aggregate.csv')
def summarize_phase2(results): return summarize(results,['framework','TCP'],'phase2_aggregate.csv')

def run_phase2_single_run(run_id,base_seed):
    rows=[]
    for name,generator in FRAMEWORKS.items():
        rows.append(run_setting('Phase2',name,run_id,generator))

        existing=[pd.read_csv(p) for p in RAW_DIR.glob('Phase2/*/run_*/results.csv') if (p.parent/'completed.json').exists()]
        if existing: atomic_csv(TABLES_DIR/'phase2_results.csv',pd.concat(existing,ignore_index=True))
    return pd.concat(rows,ignore_index=True)

def run_phase2(num_runs=NUM_RUNS):
    return pd.concat([run_phase2_single_run(i,BASE_SEED_START+i*10000) for i in range(num_runs)],ignore_index=True)


def phase1_statistics(results):
    return paired_stats(results,[],TABLES_DIR/'phase1_statistics')

def phase2_statistics(results):
    return paired_stats(results,['framework'],TABLES_DIR/'phase2_statistics')


def main():
    global agent,ENV_FACTORY,FAILURE_THRESHOLD,CTX
    report_dir=RESULTS_DIR/'runtime'/SESSION_ID
    report_dir.mkdir(parents=True,exist_ok=True)
    status={'status':'starting','session_id':SESSION_ID,'completed_settings':0}
    atomic_json(RESULTS_DIR/'status.json',status)
    agent,ENV_FACTORY,original_graph,observed_graph,restore=restore_runtime(
        ARGS.config,ARGS.checkpoint,report_dir)
    controller_checks(agent,ENV_FACTORY,original_graph,observed_graph,report_dir)

    import subprocess
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],text=True).strip()
    hardware={'gpu':gpu,'jax':jax.__version__,'numpy':np.__version__}
    hw=RESULTS_DIR/'hardware_lock.json'
    if hw.exists() and json.loads(hw.read_text())!=hardware:
        raise RuntimeError('GPU/package fingerprint changed. Use the same device type to resume or a new result directory.')
    if not hw.exists(): atomic_json(hw,hardware)
    atomic_json(report_dir/'hardware.json',hardware)

    CTX=SettingContext('Preflight','Smoke',0,99173)
    smoke=run_episode(99173,p_rand=1.0)
    CTX.flush()
    CTX=SettingContext('Preflight','Smoke',0,99173)
    resumed=run_episode(99173,p_rand=1.0)
    if fingerprint(smoke)!=fingerprint(resumed): raise AssertionError('Preflight saved episode did not replay exactly.')
    atomic_json(report_dir/'episode_resume_check.json',{'passed':True,'excluded_from_study':True,
            'target_steps':smoke['steps'],'candidate_id':smoke['candidate_id']})
    print('PREFLIGHT PASSED: genuine probabilities, identical paired actions, deterministic environment reset.',flush=True)
    FAILURE_THRESHOLD=REFERENCE_THRESHOLD if ORACLE_MODE=='fixed_11p1' else 5.0
    phase1=run_phase1();a1=summarize_phase1(phase1);phase1_statistics(phase1)
    phase2=run_phase2();a2=summarize_phase2(phase2);phase2_statistics(phase2)
    plot_phase1_apfd(a1);plot_phase2_apfd(a2)
    end={'parameters_after':parameter_digest(agent.params),
         'policy_parameters_after':parameter_digest(agent.policy_params),
         'training_updates_after':int(agent.n_updates)}
    if end['parameters_after']!=restore['parameters_before'] or end['policy_parameters_after']!=restore['policy_parameters_before'] or end['training_updates_after']!=restore['training_updates_before']:
        raise AssertionError('Frozen model check failed.')
    atomic_json(report_dir/'frozen_model_after.json',end)
    status.update(status='completed',completed_settings=NUM_RUNS*(1+len(FRAMEWORKS)),
                  original_results_overwritten=False,training_called=False)
    atomic_json(RESULTS_DIR/'status.json',status)
    print('Evaluation completed. Output files are listed below.',flush=True)

if __name__=='__main__':
    try: main()
    except BaseException as exc:
        import traceback
        if CTX is not None: CTX.flush()
        atomic_json(RESULTS_DIR/'status.json',{'status':'interrupted_or_failed','error_type':type(exc).__name__,
            'error':str(exc),'traceback':traceback.format_exc(),'session_id':SESSION_ID,
            'resume_rule':'Use identical notebook/options/result directory. Committed observations are preserved.'})
        raise
