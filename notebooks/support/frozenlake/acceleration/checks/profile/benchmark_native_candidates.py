"""Bounded local native-computation benchmark; no campaign, Drive, or training artifact.

Uses the actual bundled complete learner, original Gymnasium adapter, original
mutation and persistent-fault functions, and the native inner-loop ordering.
The only substituted computation is plan(record=False), installed on disposable
clones. This deliberately does not call train_native/CommitStore or make claims
about persistence costs, production throughput, or historical fidelity.
"""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import argparse
import cProfile
import hashlib
import importlib.metadata
import importlib.util
import itertools
import json
import pstats
import statistics
import sys
import time
import numpy as np


def parse_paths():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package-root', required=True, type=Path,
                        help='Extracted DynaQ_FrozenLake_Source directory containing src/ and configs/.')
    parser.add_argument('--output-dir', required=True, type=Path,
                        help='New evidence directory; existing directories are rejected and never overwritten.')
    parser.add_argument('--bundled-state-dir', type=Path,
                        help='Directory with complete state.json and arrays.npz; defaults to PACKAGE_ROOT/agents/dynaq_frozenlake/new8x8_base.')
    parser.add_argument('--check-inputs-only', action='store_true',
                        help='Validate and identify the complete input state, then exit without running the benchmark or creating output.')
    args = parser.parse_args()
    args.package_root = args.package_root.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.bundled_state_dir = (args.package_root/'agents/dynaq_frozenlake/new8x8_base'
                              if args.bundled_state_dir is None else args.bundled_state_dir.expanduser().resolve())
    required = [args.package_root/'src/frozenlake_revision/learner.py',
                args.package_root/'configs/dynaq_frozenlake/new_training_v2.json',
                args.bundled_state_dir/'state.json', args.bundled_state_dir/'arrays.npz']
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        parser.error('Required complete-package inputs are missing: '+', '.join(missing))
    if args.output_dir.exists():
        parser.error('--output-dir must not exist; refusing to overwrite previous evidence: '+str(args.output_dir))
    return args


ARGS = parse_paths()
SOURCE = ARGS.package_root
OUT = ARGS.output_dir
sys.dont_write_bytecode = True
sys.path.insert(0, str(SOURCE / 'src'))
from frozenlake_revision.learner import DynaQ
from frozenlake_revision.env import EnvSpec, keyed_step_seed
from frozenlake_revision.native_execution import parameterized_env
from frozenlake_revision.native_training import (
    TransitionMutation, inject_persistent_model_fault, _reward)
from frozenlake_revision.campaign import stable_seed
from native_profile_candidate import CANDIDATES, install_for_benchmark, extreme4


def load_base():
    state_bytes = (ARGS.bundled_state_dir/'state.json').read_bytes()
    array_path = ARGS.bundled_state_dir/'arrays.npz'
    array_bytes = array_path.read_bytes()
    state = json.loads(state_bytes)
    with np.load(array_path, allow_pickle=False) as arrays:
        base = DynaQ.from_state(state, {k:arrays[k] for k in arrays.files})
    return base, {'arrays_sha256':hashlib.sha256(array_bytes).hexdigest(),
                  'state_json_sha256':hashlib.sha256(state_bytes).hexdigest()}


def assert_same(a, b):
    assert a.state_dict() == b.state_dict(), 'metadata / RNG mismatch'
    for key in a.arrays():
        left, right = getattr(a,key), getattr(b,key)
        assert left.dtype == right.dtype and left.shape == right.shape
        assert left.tobytes() == right.tobytes(), f'bitwise array mismatch: {key}'


def fingerprint(learner):
    h = hashlib.sha256(json.dumps(learner.state_dict(),sort_keys=True).encode())
    for key,value in learner.arrays().items():
        h.update(key.encode()); h.update(value.tobytes())
    return h.hexdigest()


def reduction_proof():
    rows = [np.array(row, dtype=np.float64) for row in itertools.product(
        [-0., 0., -1., 1., float('-inf'), float('inf'), float('nan')],repeat=4)]
    rng = np.random.default_rng(2219)
    rows.extend(rng.normal(size=(10000,4)))
    checks=0
    for row in rows:
        for minimum in (False,True):
            a=np.float64(extreme4(row,minimum))
            b=np.min(row) if minimum else np.max(row)
            assert a.tobytes()==b.tobytes(), (row,minimum,a,b)
            checks+=1
    return {'rows':len(rows),'bitwise_min_max_checks':checks,
            'cases':'random finite float64, all 4-tuples of signed zero, +/-1, infinities and canonical NaN'}


def rng_proof():
    checks=0
    for bounds in ((53,4),(2,1),(53,3),(1,1),(7,2)):
        for seed in range(30):
            a=np.random.default_rng(seed); b=np.random.default_rng(seed)
            expected=np.array([(a.integers(bounds[0]),a.integers(bounds[1])) for _ in range(200)])
            actual=b.integers([0,0],bounds,size=(200,2))
            assert np.array_equal(expected,actual)
            assert a.bit_generator.state==b.bit_generator.state
            checks+=1
    return {'seed_bound_cases':checks,'paired_draws_per_case':200,
            'all_samples_and_complete_rng_state_equal':True,
            'qualification':'specific installed NumPy/PCG64 behavior verified; rerun gate after version changes'}


SPEC = EnvSpec.from_dict(json.loads((SOURCE/'configs/dynaq_frozenlake/new_training_v2.json').read_text())['environment'])
SHAPED = {'kind':'state_action_table','values':(
    (np.arange(64*4).reshape(64,4)%13-6)/10.).tolist()}


def prepare(base, candidate, case):
    if case.get('fresh'):
        obj = DynaQ(base.n_states,base.config,seed=20261113,identity='engineering_native_compute')
    else:
        obj = base.clone(identity='engineering_native_compute')
        obj.rng=np.random.default_rng(20261113)
    overrides=dict(case.get('overrides',{}))
    mutation=case.get('mutation',{})
    if mutation.get('kind') in ('no_discount','NDF'):
        overrides['gamma']=1.
    obj.config=replace(obj.config,**overrides)
    if candidate:
        install_for_benchmark(obj,candidate)
    return obj


def native_compute(learner, case, episodes, *, proof=False):
    """Actual native primitives in the source inner-loop order, memory only."""
    seed=20261113
    config=learner.config
    mutation=case.get('mutation',{})
    panel=case.get('panel',{})
    transform=case.get('reward_transform')
    mutator=TransitionMutation(mutation,stable_seed(seed,'program_mutation'))
    env=parameterized_env(SPEC,backend='gymnasium',gymnasium_version='0.29.1',parameters=None)
    evidence=[]; reapplications=0; real_steps=0
    try:
        for number in range(episodes):
            environment_seed=stable_seed(seed,'native_environment',number)
            stream=f'native-training/{seed}/{number}'
            start=SPEC.map_starts[stable_seed(seed,'native_start',number)%len(SPEC.map_starts)]
            s,_=env.reset(seed=environment_seed,start_state=start)
            policy_s=s;epsilon=learner.epsilon;rows=[]
            environment_return=0.;train_return=0.;compliant=0;bootstrap_eligible=0
            read_before=int(learner.planning_read_counts.sum())
            for step in range(SPEC.wrapper_horizon):
                a=learner.action(policy_s,explore=True)
                nxt,reward,term,trunc,_=env.step(a,step_seed=keyed_step_seed(environment_seed,stream,step,s,a))
                native_reward=_reward(transform,policy_s,a,reward)
                observed=mutator.apply(policy_s,a,native_reward,nxt,term,trunc)
                update=learner.observe(policy_s,a,*observed)
                if not observed[2] and (not observed[3] or config.bootstrap_on_truncation):
                    bootstrap_eligible+=1
                if inject_persistent_model_fault(learner,panel,policy_s,a):
                    reapplications+=1
                learner.plan(config.planning_steps,record=False)
                environment_return+=reward;train_return+=native_reward
                if transform:
                    table=np.asarray(transform['values'])
                    compliant+=int(native_reward==float(table[policy_s].max()))
                row={'state':s,'policy_observation':policy_s,'action':a,'next_state':nxt,'reward':float(reward),
                     'training_reward':float(native_reward),'observed_reward':observed[0],
                     'observed_next_state':observed[1],'terminated':bool(term),'truncated':bool(trunc),
                     'observed_terminated':observed[2]}
                if proof:
                    row['direct_update']=update
                    row['complete_learner_sha256_after_planning']=fingerprint(learner)
                rows.append(row);real_steps+=1;s=nxt
                mutation_kind=mutation.get('kind',mutation.get('operator'))
                policy_s=(int(observed[1]) if mutation_kind in
                          {'M','Ra','R','mangled','random_transition','repeat_transition'} else nxt)
                if term or trunc:break
            learner.epsilon=max(config.epsilon_min,epsilon*config.epsilon_decay)
            learner.completed_episodes+=1
            evidence.append({'episode':number,'trajectory':rows,'final_state':s,
                             'return':environment_return,'training_return':train_return,
                             'epsilon_used':epsilon,'epsilon_next':learner.epsilon,
                             'planning_reads':int(learner.planning_read_counts.sum())-read_before,
                             'bootstrap_eligible':bootstrap_eligible,'compliant':compliant,
                             'panel_reapplications':reapplications,'mutation_activations':mutator.activations})
        environment={'state':env.state,'elapsed':env.elapsed,'done':env.done,
                     'reset_count':env.reset_count,'rng_state':env.env.unwrapped.np_random.bit_generator.state,
                     'last_action':env.env.unwrapped.lastaction,'unwrapped_state':env.env.unwrapped.s,
                     'timelimit_elapsed_steps':env.env._elapsed_steps}
    finally:
        env.close()
    return {'evidence':evidence,'environment':environment,
            'mutation':mutator.state_dict(),'mutation_buffer':mutator.buffer.copy(),
            'real_steps':real_steps,'panel_reapplications':reapplications}


def native_cases():
    cases=[{'name':'clean'},{'name':'fresh_incomplete_model','fresh':True},
           {'name':'uniform_pairs','overrides':{'planning_sample':'uniform_observed_pairs'}},
           {'name':'no_truncation_bootstrap','overrides':{'bootstrap_on_truncation':False}}]
    for kind in ('reward_noise','mangled','random_transition','repeat_transition','missing_terminal','missing_state_update','no_discount'):
        case={'name':'mutation_'+kind,'mutation':{'kind':kind,'probability':1.}}
        if kind in ('reward_noise','mangled','random_transition','repeat_transition'):
            case['reward_transform']=SHAPED
        cases.append(case)
    for operator,value in (('planner_max_to_min',None),('model_successor_replace',63),
                           ('model_reward_offset',.2),('model_termination_flip',None)):
        fault={'operator':operator,'state':0,'action':0,'persistence':'native_learning_persistent_after_observation'}
        if value is not None:fault['value']=value
        cases.append({'name':'panel_'+operator,'panel':fault})
    return cases


def main():
    if ARGS.check_inputs_only:
        base, artifact = load_base()
        print(json.dumps({'input_check_only':True,'learner_identity':base.identity,
                          'n_states':base.n_states,'complete_state_loaded':True,
                          'artifact':artifact,'output_created':False},indent=2))
        return
    OUT.mkdir(parents=True, exist_ok=False)
    started=time.perf_counter();cpu_started=time.process_time();base,artifact=load_base()
    frozen_paths=[SOURCE/'src/frozenlake_revision'/n for n in ('learner.py','native_training.py','env.py')]
    source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in frozen_paths}
    report={'scope':'local engineering compute benchmark; no production training, Drive I/O, campaign or saved learner',
            'actual_bundled_identity':base.identity,'artifact':artifact,'source_sha256':source_hashes,
            'benchmark_and_candidate_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                (Path(__file__),Path(__file__).with_name('native_profile_candidate.py'))},
            'python':sys.version.split()[0],'numpy':np.__version__,
            'gymnasium':importlib.metadata.version('gymnasium'),
            'installed_acceleration':{n:bool(importlib.util.find_spec(n)) for n in ('numpy','numba','scipy','Cython','torch','jax','line_profiler')},
            'observed_states':len(base.observed_states),'observed_pairs':len(base.observed_pairs),
            'action_support_cardinalities':sorted(set(len(v) for v in base.observed_actions.values())),
            'reduction_proof':reduction_proof(),'rng_proof':rng_proof()}
    print('Reducer and bounded-RNG checks passed',flush=True)

    planning=[]
    for candidate in CANDIDATES:
        trials=[]
        for trial in range(5):
            a=base.clone(identity='engineering_planning');b=base.clone(identity='engineering_planning')
            install_for_benchmark(b,candidate)
            times={}
            for label,obj in ((('original',a),('candidate',b)) if trial%2==0 else (('candidate',b),('original',a))):
                t=time.perf_counter()
                for _ in range(1000):obj.plan(50,record=False)
                times[label]=time.perf_counter()-t
            assert_same(a,b)
            trials.append({'original_seconds':times['original'],'candidate_seconds':times['candidate'],
                           'speedup':times['original']/times['candidate']})
        planning.append({'candidate':candidate,'planning_calls_per_trial':1000,'steps_per_call':50,
                         'trials':trials,'median_speedup':statistics.median(t['speedup'] for t in trials),
                         'all_arrays_bitwise_and_complete_state_equal':True})
        print(candidate,'planning median speedup',planning[-1]['median_speedup'],flush=True)
    report['planning_benchmarks']=planning

    proof=[]
    for case in native_cases():
        a=prepare(base,None,case); left=native_compute(a,case,8,proof=True)
        for candidate in CANDIDATES:
            b=prepare(base,candidate,case);right=native_compute(b,case,8,proof=True)
            assert_same(a,b)
            assert left['evidence']==right['evidence'],case['name']
            assert left['environment']==right['environment'],case['name']
            assert left['mutation']==right['mutation'],case['name']
            assert left['mutation_buffer'].tobytes()==right['mutation_buffer'].tobytes(),case['name']
        proof.append({'case':case['name'],'episodes':8,'real_steps':left['real_steps'],
                      'mutation_activations':left['mutation']['activations'],
                      'panel_reapplications':left['panel_reapplications'],
                      'all_candidates_exact_every_step_and_end_state':True})
        print('Native proof',proof[-1],flush=True)
    report['native_equivalence']=proof

    # Preserve public record behavior and scheduled planning through original dispatch.
    dispatch=[]
    for candidate in CANDIDATES:
        for record,schedule in ((True,None),(False,base.planning_schedule(100,seed=99)),(True,base.planning_schedule(100,seed=99))):
            a=base.clone(identity='dispatch');b=base.clone(identity='dispatch');install_for_benchmark(b,candidate)
            assert a.plan(100,record=record,schedule=schedule)==b.plan(100,record=record,schedule=schedule)
            assert_same(a,b)
            dispatch.append({'candidate':candidate,'record':record,'schedule_supplied':schedule is not None,'exact':True})
    report['unchanged_dispatch_checks']=dispatch

    chosen=max(planning,key=lambda x:x['median_speedup'])['candidate']
    native=[]
    timed_cases=[native_cases()[0],next(c for c in native_cases() if c['name']=='mutation_reward_noise'),
                 next(c for c in native_cases() if c['name']=='panel_planner_max_to_min'),native_cases()[1]]
    for case in timed_cases:
        trials=[]
        for trial in range(5):
            a=prepare(base,None,case);b=prepare(base,chosen,case);result={};times={}
            for label,obj in ((('original',a),('candidate',b)) if trial%2==0 else (('candidate',b),('original',a))):
                t=time.perf_counter();result[label]=native_compute(obj,case,40)
                times[label]=time.perf_counter()-t
            assert_same(a,b)
            assert result['original']['evidence']==result['candidate']['evidence']
            assert result['original']['environment']==result['candidate']['environment']
            assert result['original']['mutation']==result['candidate']['mutation']
            assert result['original']['mutation_buffer'].tobytes()==result['candidate']['mutation_buffer'].tobytes()
            trials.append({'original_seconds':times['original'],'candidate_seconds':times['candidate'],
                           'speedup':times['original']/times['candidate'],'real_steps':result['original']['real_steps']})
        native.append({'case':case['name'],'candidate':chosen,'episodes_per_trial':40,'trials':trials,
                       'median_speedup':statistics.median(t['speedup'] for t in trials),
                       'bitwise_learner_arrays_complete_learner_state_mutator_state_and_recorded_environment_endpoint_equal':True})
        print('Native timing',case['name'],native[-1]['median_speedup'],flush=True)
    report['native_compute_benchmarks']=native

    profiles=[]
    for candidate in (None,chosen):
        obj=prepare(base,candidate,{'name':'clean'})
        profiler=cProfile.Profile();profiler.enable()
        result=native_compute(obj,{'name':'clean'},40)
        profiler.disable()
        label='original' if candidate is None else candidate
        profiler.dump_stats(str(OUT/f'{label}.prof'))
        stats=pstats.Stats(profiler)
        rows=[]
        for (filename,line,name),(primitive,total,own,cumulative,callers) in stats.stats.items():
            rows.append({'file':filename,'line':line,'function':name,'primitive_calls':primitive,'calls':total,
                         'own_seconds':own,'cumulative_seconds':cumulative})
        profiles.append({'candidate':label,'real_steps':result['real_steps'],'total_profile_seconds':stats.total_tt,
                         'top_own':sorted(rows,key=lambda x:x['own_seconds'],reverse=True)[:25],
                         'top_cumulative':sorted(rows,key=lambda x:x['cumulative_seconds'],reverse=True)[:25]})
        with (OUT/f'{label}_profile.txt').open('w') as out:
            pstats.Stats(profiler,stream=out).sort_stats('cumulative').print_stats(35)
    report['profiles']=profiles
    assert source_hashes=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in frozen_paths}
    report.update({'frozen_source_unchanged':True,'candidate_installed_in_production':False,
                   'selected_candidate':chosen,'wall_seconds':time.perf_counter()-started,
                   'process_cpu_seconds':time.process_time()-cpu_started,
                   'limitations':['Local compute-only timings include memory trajectory recording and official Gym stepping; no Drive, persistence, campaign, Colab, or multiworker wall-clock claim.',
                                  'Equivalence is measured on the listed finite workloads and the installed Python/NumPy/Gym versions; it is not a universal formal proof.',
                                  'Bulk RNG assumes a valid unmodified observed support during each plan call and identical per-state action cardinality; uneven support uses original scalar RNG sampling.',
                                  'No historical-fidelity or scientific-performance claim; no trained output is exported.']})
    (OUT/'native_profile_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'report':str(OUT/'native_profile_report.json'),'selected_candidate':chosen,
                      'process_cpu_seconds':report['process_cpu_seconds'],'wall_seconds':report['wall_seconds']},indent=2),flush=True)


if __name__=='__main__':main()
