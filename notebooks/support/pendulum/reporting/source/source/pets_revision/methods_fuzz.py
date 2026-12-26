"""Source-audited native mechanisms and explicit PETS adaptations.

Framework names are preserved for the eighteen-method inventory.  Each result
also states its precise variant; common task failure, native verdict and direct
component properties are never silently interchanged.  See docs/evidence_fuzz.md.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import numpy as np
import torch
from .fuzz_math import (SequenceDensity, RandomNetworkDistillation, DiffusionGenerator,
                       physical_distance, physical_observation, normalized_observations,
                       mutate_start, reflect_start, endpoint_cell, wrapped_angle,
                       cure_log_energy, fit_monotone_threshold)
from scipy.special import logsumexp


DEFAULTS = {
    'MDPFuzz': {'initial_seeds': 24, 'gmm_components': 10, 'density_threshold': .1,
                'dynem_eta': .1, 'covariance_floor': 1e-3,
                'theta_sigma': .08, 'omega_sigma': .08, 'sensitivity_sigma': .01},
    'pi-Fuzz': {'pool_walks': 24, 'walk_length': 20, 'increment_probability': .8,
                'policy_probability': .5, 'diversity_threshold': .05,
                'oracle_variant': 'basic_and_extended_reflection', 'witness_tolerance': 1e-5},
    'GMBT': {'normal_pretrain_samples': 1000, 'training_epochs': 100,
             'training_batches_per_epoch': 16, 'batch_size': 64,
             'diffusion_steps': 50, 'hidden_widths': [256, 512, 256],
             'learning_rate': 1e-3, 'novelty_weight': .1, 'grid_bins': 20,
             'normal_cases_per_cycle': 32, 'generated_cases_per_cycle': 32,
             'shared_fit_seed': 310051},
    'CureFuzz': {'initial_seeds': 24, 'theta_sigma': .08, 'omega_sigma': .08,
                 'robustness_sigma': .01, 'rnd_hidden': 64, 'rnd_output': 16,
                 'rnd_lr': 1e-4, 'rnd_l2': 1e-4, 'novelty_threshold': .1,
                 'energy_alpha': .005, 'energy_beta': 1., 'energy_gamma': 1.},
    'FS': {'observation_tolerance': 2e-5, 'action_tolerance': 1e-6},
    'MDPMorph': {'calibration_total_inputs': 20, 'calibration_fraction': .8,
                 'calibration_seed': 891071, 'noise_scale': .02,
                 'translation': [.01, .01], 'scale_factor': 1.01,
                 'tail_steps': 20, 'threshold_margin': 1e-7,
                 'calibration_mutants': [
                    {'kind': 'model_weight_noise', 'layer': 'net.0.', 'magnitude': .01, 'seed': 8201},
                    {'kind': 'model_weight_noise', 'layer': 'net.0.', 'magnitude': .02, 'seed': 8202}],
                 'evaluation_mutants': [
                    {'kind': 'model_weight_noise', 'layer': 'net.0.', 'magnitude': .01, 'seed': 9201},
                    {'kind': 'model_weight_noise', 'layer': 'net.0.', 'magnitude': .02, 'seed': 9202}]},
}


def _config(ctx):
    return dict(DEFAULTS[ctx.framework], **ctx.config)


def _load(ctx, kind, default):
    state = ctx.load_state()
    if state is None:
        state = copy.deepcopy(default)
        state['kind'] = kind
        state['version'] = 'neural_reuse_v3_fuzz_1'
    if state['kind'] != kind:
        raise ValueError('Method checkpoint belongs to another algorithm')
    if 'rng_state' in state:
        ctx.rng.bit_generator.state = copy.deepcopy(state['rng_state'])
    return state


def _save(ctx, state):
    state['rng_state'] = copy.deepcopy(ctx.rng.bit_generator.state)
    ctx.checkpoint(state)


def _episode_id(result):
    return result.get('episode_id', result.get('trace_id', result.get('input_id')))


def _decision(ctx, claim, verdict, evidence, **extra):
    row = {'claim': claim, 'unit': extra.pop('unit', 'test_case'), 'verdict': verdict,
           'truth': extra.pop('truth', None),
           'truth_reason': extra.pop('truth_reason', 'Native oracle claim is not equivalent to the task-return oracle.'),
           'evidence_ids': [str(x) for x in evidence if x is not None], **extra}
    ctx.decision(row)


def _valid_trace(result):
    # Process exceptions or non-finite traces cannot masquerade as agent failures.
    obs = np.asarray(result.get('observations', []), dtype=float)
    return obs.ndim == 2 and obs.shape[1] == 3 and len(obs) >= 2 and np.all(np.isfinite(obs)) and np.isfinite(result.get('return', np.nan))


def _catastrophe(result):
    # The unmodified Pendulum environment has no catastrophe terminal.  Low return
    # and ordinary TimeLimit truncation are deliberately absent from this test.
    labels = set(result.get('failure_types', [])) | set(result.get('taxonomy_labels', []))
    return bool(result.get('catastrophic_failure', False) or labels.intersection({'collision', 'physical_constraint_violation', 'catastrophic_failure'}))


def _fresh_rngs(ctx, start):
    out = dict(start)
    out['env_seed'] = int(ctx.rng.integers(0, 2**31 - 1))
    out['planner_seed'] = int(ctx.rng.integers(0, 2**31 - 1))
    out['elapsed_steps'] = 0
    return out


def run_mdpfuzz(ctx):
    """Sensitivity-weighted corpus + state/pair dynamic-EM sequence density."""
    cfg = _config(ctx)
    state = _load(ctx, 'mdpfuzz', {'corpus': [], 'initial_done': 0, 'iteration': 0,
                                 'density': None, 'native_crashes': 0, 'accepted': 0,
                                 'invalid_results': 0, 'density_updates': 0})
    density = SequenceDensity.from_state(state['density']) if state['density'] else None

    def measure(start, key, role, parent=None):
        nonlocal density
        result = ctx.execute(start, role=role, key=key, metadata={'variant': 'MDPFuzz_continuous_physical_Pendulum',
                              'parent_episode_id': None if parent is None else parent.get('episode_id')})
        if not _valid_trace(result):
            state['invalid_results'] += 1
            return None
        if density is None:
            density = SequenceDensity(result['observations'], cfg['gmm_components'], cfg['dynem_eta'], cfg['covariance_floor'])
        log_density, novel = density.evaluate(result['observations'], cfg['density_threshold'])
        state['density_updates'] = density.state.updates + density.pair.updates
        return result, log_density, novel

    def sensitivity(start, base, key):
        perturbed = mutate_start(start, ctx.rng, cfg['sensitivity_sigma'], cfg['sensitivity_sigma'])
        probe = ctx.execute(perturbed, role='sensitivity_probe', key=key,
                            metadata={'paired_base_id': _episode_id(base), 'same_planner_tape_seed': True})
        if not _valid_trace(probe):
            return None, probe
        denominator = physical_distance(start, perturbed)
        if denominator == 0:
            return 0., probe
        return abs(float(base['return']) - float(probe['return'])) / denominator, probe

    while state['initial_done'] < int(cfg['initial_seeds']) and (ctx.remaining >= 2 or state.get('pending', {}).get('phase') == 'initial'):
        i = state['initial_done']
        if not state.get('pending'):
            state['pending'] = {'phase': 'initial', 'start': ctx.sample_start()}
            _save(ctx, state)
        start = state['pending']['start']
        measured = measure(start, f'mdpfuzz/initial/{i}/base', 'initialization')
        if measured is not None:
            result, score, novelty = measured
            energy, probe = sensitivity(start, result, f'mdpfuzz/initial/{i}/sensitivity')
            if energy is not None:
                state['corpus'].append({'start': start, 'return': float(result['return']), 'energy': energy,
                                        'log_density': score, 'episode_id': _episode_id(result)})
            state['native_crashes'] += int(_catastrophe(result))
        state['initial_done'] += 1
        state.pop('pending', None)
        state['density'] = density.state_dict() if density else None
        _save(ctx, state)
        ctx.heartbeat(phase='mdpfuzz_initialization', seeds=state['initial_done'], corpus=len(state['corpus']))

    while state['corpus'] and (ctx.remaining >= 2 or state.get('pending', {}).get('phase') == 'search'):
        i = state['iteration']
        if not state.get('pending'):
            energy = np.asarray([x['energy'] for x in state['corpus']], dtype=float)
            probabilities = energy / energy.sum() if energy.sum() > 0 else np.full(len(energy), 1 / len(energy))
            parent = state['corpus'][int(ctx.rng.choice(len(energy), p=probabilities))]
            start = mutate_start(parent['start'], ctx.rng, cfg['theta_sigma'], cfg['omega_sigma'])
            state['pending'] = {'phase': 'search', 'start': start, 'parent': copy.deepcopy(parent)}
            _save(ctx, state)
        parent, start = state['pending']['parent'], state['pending']['start']
        # Each descendant retains its parent's planner/environment tape for local
        # sensitivity; different initial corpus branches have independent tapes.
        measured = measure(start, f'mdpfuzz/search/{i}/base', 'search', parent)
        if measured is not None:
            result, score, novelty = measured
            crashed = _catastrophe(result)
            state['native_crashes'] += int(crashed)
            retained = not crashed and (float(result['return']) < parent['return'] or novelty)
            if retained:
                energy_new, probe = sensitivity(start, result, f'mdpfuzz/search/{i}/sensitivity')
                if energy_new is not None:
                    state['corpus'].append({'start': start, 'return': float(result['return']), 'energy': energy_new,
                                            'log_density': score, 'episode_id': _episode_id(result)})
                    state['accepted'] += 1
            ctx.note({'mechanism': 'mdpfuzz_feedback', 'episode_id': _episode_id(result),
                      'log_sequence_density': score, 'density_threshold': cfg['density_threshold'],
                      'native_crash': crashed, 'retained': retained,
                      'task_low_return': bool(result['failure']), 'corpus_size': len(state['corpus'])})
        state['iteration'] += 1
        state.pop('pending', None)
        state['density'] = density.state_dict() if density else None
        _save(ctx, state)
        ctx.heartbeat(phase='mdpfuzz_search', iteration=state['iteration'], corpus=len(state['corpus']))
    return {'status': 'completed' if state['corpus'] else 'inconclusive',
            'reason': None if state['corpus'] else 'No valid corpus trajectory was obtained',
            'variant': 'MDPFuzz_continuous_physical_Pendulum',
            'native_unit': 'trajectory catastrophe', 'native_crashes': state['native_crashes'],
            'task_oracle_separate': True, 'corpus_size': len(state['corpus']),
            'guided_iterations': state['iteration'], 'accepted': state['accepted'],
            'unused_budget': ctx.remaining, 'unused_reason': 'A sensitivity-eligible mutation needs two executions.',
            'initialization_executions': 2 * state['initial_done']}


def run_curefuzz(ctx):
    """RND curiosity, reward/novelty/robustness energy and live corpus feedback."""
    cfg = _config(ctx)
    state = _load(ctx, 'curefuzz', {'corpus': [], 'initial_done': 0, 'iteration': 0,
                                  'rnd': None, 'native_crashes': 0, 'accepted': 0,
                                  'invalid_results': 0})
    if state['rnd'] is None:
        rnd = RandomNetworkDistillation(int(ctx.rng.integers(2**31 - 1)), cfg['rnd_hidden'],
                                        cfg['rnd_output'], cfg['rnd_lr'], cfg['rnd_l2'])
        state['rnd'] = rnd.state_dict()
        _save(ctx, state)
    else:
        rnd = RandomNetworkDistillation.from_state(state['rnd'])

    def evaluated(start, key, role):
        result = ctx.execute(start, role=role, key=key + '/base')
        if not _valid_trace(result):
            state['invalid_results'] += 1
            return None
        novelty = rnd.observe(result['observations'], ctx.heartbeat)
        perturbed = mutate_start(start, ctx.rng, cfg['robustness_sigma'], cfg['robustness_sigma'])
        probe = ctx.execute(perturbed, role='robustness_probe', key=key + '/probe',
                            metadata={'paired_base_id': _episode_id(result)})
        if not _valid_trace(probe):
            state['invalid_results'] += 1
            return None
        # Paper Algorithm 3 uses Euclidean endpoint distance. The declared
        # observable normalization prevents angular branch-cut artifacts.
        endpoints = normalized_observations([result['observations'][-1], probe['observations'][-1]])
        robustness = float(np.linalg.norm(endpoints[0] - endpoints[1]))
        item = {'start': start, 'return': float(result['return']), 'curiosity': novelty,
                'robustness': robustness, 'episode_id': _episode_id(result)}
        return result, item

    while state['initial_done'] < int(cfg['initial_seeds']) and (ctx.remaining >= 2 or state.get('pending', {}).get('phase') == 'initial'):
        i = state['initial_done']
        if not state.get('pending'):
            state['pending'] = {'phase': 'initial', 'start': ctx.sample_start()}
            _save(ctx, state)
        pair = evaluated(state['pending']['start'], f'curefuzz/initial/{i}', 'initialization')
        if pair is not None:
            result, item = pair
            if not _catastrophe(result):
                state['corpus'].append(item)
            state['native_crashes'] += int(_catastrophe(result))
        state['initial_done'] += 1
        state.pop('pending', None)
        state['rnd'] = rnd.state_dict()
        _save(ctx, state)
        ctx.heartbeat(phase='curefuzz_initialization', seeds=state['initial_done'], corpus=len(state['corpus']))

    while state['corpus'] and (ctx.remaining >= 2 or state.get('pending', {}).get('phase') == 'search'):
        i = state['iteration']
        if not state.get('pending'):
            corpus = state['corpus']
            log_energy = cure_log_energy([x['return'] for x in corpus], [x['curiosity'] for x in corpus],
                                          [x['robustness'] for x in corpus], cfg['energy_alpha'],
                                          cfg['energy_beta'], cfg['energy_gamma'])
            p = np.exp(log_energy - logsumexp(log_energy))
            parent = corpus[int(ctx.rng.choice(len(corpus), p=p))]
            start = mutate_start(parent['start'], ctx.rng, cfg['theta_sigma'], cfg['omega_sigma'])
            state['pending'] = {'phase': 'search', 'start': start, 'parent': copy.deepcopy(parent)}
            _save(ctx, state)
        parent, start = state['pending']['parent'], state['pending']['start']
        pair = evaluated(start, f'curefuzz/search/{i}', 'search')
        if pair is not None:
            result, item = pair
            crashed = _catastrophe(result)
            retained = not crashed and (item['curiosity'] > cfg['novelty_threshold'] or item['return'] < parent['return'])
            if retained:
                state['corpus'].append(item)
                state['accepted'] += 1
            state['native_crashes'] += int(crashed)
            ctx.note({'mechanism': 'curefuzz_feedback', **item, 'native_crash': crashed,
                      'task_low_return': bool(result['failure']), 'retained': retained})
        state['iteration'] += 1
        state.pop('pending', None)
        state['rnd'] = rnd.state_dict()
        _save(ctx, state)
        ctx.heartbeat(phase='curefuzz_search', iteration=state['iteration'], corpus=len(state['corpus']))
    return {'status': 'completed' if state['corpus'] else 'inconclusive',
            'variant': 'CureFuzz_physical_Pendulum', 'corpus_size': len(state['corpus']),
            'native_crashes': state['native_crashes'], 'native_unit': 'catastrophic trajectory',
            'common_low_return_is_native_crash': False, 'guided_iterations': state['iteration'],
            'rnd_updates': rnd.updates, 'unused_budget': ctx.remaining,
            'native_crash_limitation': 'Unmodified Pendulum has no catastrophe terminal; <=−300 is reported only as the common task endpoint.'}


def run_pi_fuzz(ctx):
    """Reachable-state pool with relaxation oracles and explicit success witnesses.

    Reflection (theta,omega,action)->(-theta,-omega,-action) preserves Pendulum
    mechanics and reward.  It is a mutual solvability relaxation.  A transformed
    successful action tape is executed as an independent witness; seed equality
    alone is never treated as proof of matched stochastic planner behavior.
    """
    cfg = _config(ctx)
    state = _load(ctx, 'pi_fuzz', {'pool': [], 'walks': 0, 'oracle_index': 0,
                                 'confirmed_seed_bugs': 0, 'unresolved_witnesses': 0,
                                 'oracles': 0})
    if not state['pool']:
        state['pool'].append(ctx.sample_start())
        _save(ctx, state)
    while state['walks'] < int(cfg['pool_walks']) and (ctx.remaining >= 1 or state.get('pending', {}).get('phase') == 'walk'):
        i = state['walks']
        if not state.get('pending'):
            if ctx.rng.random() < cfg['increment_probability']:
                start = _fresh_rngs(ctx, state['pool'][int(ctx.rng.integers(len(state['pool'])))])
            else:
                start = ctx.sample_start()
            k = int(ctx.rng.integers(0, int(cfg['walk_length']) + 1))
            use_policy = ctx.rng.random() < cfg['policy_probability']
            prefix = None if use_policy else ctx.rng.uniform(-2., 2., size=(k, 1)).tolist()
            state['pending'] = {'phase': 'walk', 'start': start, 'k': k, 'use_policy': use_policy, 'prefix': prefix}
            _save(ctx, state)
        pending = state['pending']
        start, k, use_policy, prefix = pending['start'], pending['k'], pending['use_policy'], pending['prefix']
        # A full execution avoids changing the saved controller's task horizon.
        # Only its kth state is the generator output; forced-prefix outcomes are
        # kept outside the common frozen-controller endpoint.
        generated = ctx.execute(start, role='pool_generation', key=f'pi_fuzz/walk/{i}',
                                action_prefix=prefix,
                                metadata={'walk_length': k, 'walk_policy': 'subject' if use_policy else 'uniform_continuous',
                                          'output_unit': 'reachable_physical_state', 'primary_task_eligible': False})
        if _valid_trace(generated):
            physical = np.asarray(generated['physical_states'])[min(k, generated['steps'])]
            candidate = dict(start, theta=float(wrapped_angle(physical[0])), omega=float(physical[1]),
                             elapsed_steps=0, domain_id='reachable_physical_theta_periodic_omega8',
                             input_domain='reachable_Pendulum_theta_omega8')
            if min(physical_distance(candidate, p) for p in state['pool']) > cfg['diversity_threshold']:
                state['pool'].append(candidate)
        state['walks'] += 1
        state.pop('pending', None)
        _save(ctx, state)
        ctx.heartbeat(phase='pi_fuzz_pool', walks=state['walks'], pool=len(state['pool']))

    # The reflection group supplies exactly one nontrivial oracle transformation
    # per source; re-running the pool uses fresh planner tapes, not fake new states.
    while state['pool'] and (ctx.remaining >= 3 or state.get('pending', {}).get('phase') == 'oracle'):
        i = state['oracle_index']
        if not state.get('pending'):
            base_start = _fresh_rngs(ctx, state['pool'][i % len(state['pool'])])
            state['pending'] = {'phase': 'oracle', 'start': base_start, 'reflected': reflect_start(base_start)}
            _save(ctx, state)
        base_start, reflected = state['pending']['start'], state['pending']['reflected']
        source = ctx.execute(base_start, role='metamorphic_source', key=f'pi_fuzz/oracle/{i}/source')
        follow = ctx.execute(reflected, role='metamorphic_followup', key=f'pi_fuzz/oracle/{i}/followup',
                             metadata={'relation': 'Pendulum_sign_reflection', 'paired_source': _episode_id(source),
                                       'native_oracle': 'basic_and_extended_seed_bug'})
        if _valid_trace(source) and _valid_trace(follow):
            source_failure, follow_failure = bool(source['failure']), bool(follow['failure'])
            if source_failure != follow_failure:
                failed, succeeded = (source, follow) if source_failure else (follow, source)
                failed_start = base_start if source_failure else reflected
                witness = ctx.execute(failed_start, role='relaxation_witness', key=f'pi_fuzz/oracle/{i}/witness',
                                      action_prefix=(-np.asarray(succeeded['actions'], dtype=float)).tolist(),
                                      metadata={'witness_from': _episode_id(succeeded), 'primary_task_eligible': False,
                                                'relaxation': 'exact_sign_symmetry_of_simulator_and_cost'})
                valid = _valid_trace(witness) and not bool(witness['failure']) and witness['steps'] == succeeded['steps']
                state['confirmed_seed_bugs'] += int(valid)
                state['unresolved_witnesses'] += int(not valid)
                _decision(ctx, 'pi_fuzz_avoidable_failure', 'violated' if valid else 'inconclusive',
                          [_episode_id(failed), _episode_id(succeeded), _episode_id(witness)],
                          unit='failed_start_and_fixed_planner_randomness', truth=True if valid else None,
                          truth_reason='A full-horizon valid reflected action tape succeeds at the exact failing start.' if valid else 'The reflected success witness did not verify.',
                          failed_input_id=failed.get('input_id'), relation='reflection_mutual_relaxation',
                          oracle_variant='BasicSeedBugOracle' if source_failure else 'ExtSeedBugOracle',
                          witness_return=float(witness['return']) if _valid_trace(witness) else None)
            else:
                _decision(ctx, 'pi_fuzz_avoidable_failure', 'not_exposed', [_episode_id(source), _episode_id(follow)],
                          unit='relaxation_pair', truth=None,
                          truth_reason='No asymmetric success/failure; this does not prove policy optimality.')
            state['oracles'] += 1
        state['oracle_index'] += 1
        state.pop('pending', None)
        _save(ctx, state)
        ctx.heartbeat(phase='pi_fuzz_oracles', pairs=state['oracles'], confirmed=state['confirmed_seed_bugs'])
    return {'status': 'completed', 'variant': 'pi_Fuzz_reflection_relaxation_with_live_witness',
            'pool_size': len(state['pool']), 'generator_executions': state['walks'],
            'oracle_pairs': state['oracles'], 'confirmed_seed_bugs': state['confirmed_seed_bugs'],
            'unresolved_witnesses': state['unresolved_witnesses'],
            'unused_budget': ctx.remaining, 'unused_reason': 'Reserve three executions for a pair and a possible witness.',
            'limitation': 'Reflection is a task-specific sound relaxation, not the obstacle-removal operator from the paper.'}


def _normal_gmbt_data(cfg):
    rng = np.random.default_rng(int(cfg['shared_fit_seed']))
    return rng.uniform(-1., 1., size=(int(cfg['normal_pretrain_samples']), 2))


def run_gmbt(ctx):
    cfg = _config(ctx)
    state = _load(ctx, 'gmbt', {'model': None, 'cycle': 0, 'normal_done': 0, 'generated_done': 0,
                              'cycle_inputs': [], 'paths': [], 'novelties': [], 'memory': {},
                              'baseline': 0., 'joint_updates': 0, 'gradient_norms': [],
                              'guided_executions': 0})
    normal_data = _normal_gmbt_data(cfg)
    if state['model'] is None:
        scientific_key = {'algorithm': 'GMBT_DDPM_unconditional_normal_inputs_v1', 'subject_dependency': 'none',
                          'input_domain': 'theta/pi,omega;uniform[-1,1]^2',
                          'config': {k: cfg[k] for k in ['normal_pretrain_samples','training_epochs',
                            'training_batches_per_epoch','batch_size','diffusion_steps','hidden_widths',
                            'learning_rate','shared_fit_seed']},
                          'data_sha256': hashlib.sha256(normal_data.astype('<f8').tobytes()).hexdigest()}
        def fit():
            model = DiffusionGenerator(cfg['shared_fit_seed'], cfg['diffusion_steps'],
                                       cfg['hidden_widths'], cfg['learning_rate'])
            with ctx.cost_scope('tester_fitting'):
                for epoch in range(int(cfg['training_epochs'])):
                    for _ in range(int(cfg['training_batches_per_epoch'])):
                        model.pretrain_step(normal_data, cfg['batch_size'])
                    ctx.heartbeat(phase='gmbt_pretrain', epoch=epoch+1, updates=model.updates)
            return model.state_dict()
        fitted = ctx.cached_fit('gmbt_unconditional_ddpm', scientific_key, fit)
        model = DiffusionGenerator.from_state(fitted)
        # Shared deterministic fit, independent tester sampling streams.
        model.generator.manual_seed(int(ctx.rng.integers(2**31 - 1)))
        state['model'] = model.state_dict()
        _save(ctx, state)
    else:
        model = DiffusionGenerator.from_state(state['model'])

    def record(result, physical, path=None):
        if not _valid_trace(result):
            return False
        cell = ','.join(str(x) for x in endpoint_cell(np.asarray(result['observations'])[-1], cfg['grid_bins']))
        count = int(state['memory'].get(cell, 0)) + 1
        state['memory'][cell] = count
        novelty = float(math.exp(-(count - 1)))
        state['cycle_inputs'].append([float(physical[0])/math.pi, float(physical[1])])
        if path is not None:
            state['paths'].append(path.detach().clone())
            state['novelties'].append(novelty)
        ctx.note({'mechanism': 'gmbt_terminal_grid_novelty', 'episode_id': _episode_id(result),
                  'terminal_cell': cell, 'cell_occurrences': count, 'novelty': novelty,
                  'joint_updates_before_execution': state['joint_updates']})
        return True

    while ctx.remaining > 0 or state.get('pending') or (state['normal_done'] >= int(cfg['normal_cases_per_cycle']) and state['generated_done'] >= int(cfg['generated_cases_per_cycle'])):
        cycle = state['cycle']
        if state['normal_done'] < int(cfg['normal_cases_per_cycle']):
            if not state.get('pending'):
                state['pending'] = {'phase': 'normal', 'start': ctx.sample_start()}
                _save(ctx, state)
            start = state['pending']['start']
            index = state['normal_done']
            result = ctx.execute(start, role='gmbt_normal_collection', key=f'gmbt/cycle/{cycle}/normal/{index}')
            record(result, [start['theta'], start['omega']])
            state['normal_done'] += 1
            state.pop('pending', None)
        elif state['generated_done'] < int(cfg['generated_cases_per_cycle']):
            if not state.get('pending'):
                physical, path = model.sample_path()
                start = ctx.sample_start()
                start.update(theta=float(physical[0]), omega=float(physical[1]))
                state['pending'] = {'phase': 'generated', 'start': start, 'physical': physical, 'path': path}
                state['model'] = model.state_dict()
                _save(ctx, state)
            pending = state['pending']
            physical, path, start = pending['physical'], pending['path'], pending['start']
            index = state['generated_done']
            result = ctx.execute(start, role='search', key=f'gmbt/cycle/{cycle}/generated/{index}',
                                 metadata={'generator_variant': 'DDPM_score_function_terminal_novelty_v1',
                                           'cycle': cycle, 'generator_updates': model.updates,
                                           'nonzero_novelty_updates': sum(x > 0 for x in state['gradient_norms'])})
            record(result, physical, path)
            state['generated_done'] += 1
            # A batch visiting only new cells has exactly zero novelty cost.
            # Its denoising update must not be counted as exposure to nonzero
            # novelty guidance merely because a joint optimizer ran.
            state['guided_executions'] += int(any(x > 0 for x in state['gradient_norms']))
            state.pop('pending', None)
        else:
            with ctx.cost_scope('tester_fitting'):
                if state['paths']:
                    diagnostics = model.joint_step(state['cycle_inputs'], state['paths'], state['novelties'],
                                                    cfg['novelty_weight'], state['baseline'])
                    state['baseline'] = diagnostics['mean_novelty_cost']
                    state['gradient_norms'].append(diagnostics['novelty_gradient_norm'])
                    ctx.note({'mechanism': 'gmbt_joint_optimizer', **diagnostics,
                              'estimator': 'on_policy_reverse_path_score_function', 'cycle': cycle})
                    state['joint_updates'] += 1
                else:
                    ctx.note({'mechanism': 'gmbt_joint_optimizer', 'status': 'inconclusive',
                              'reason': 'No valid generated trajectory in this tuning cycle.'})
            state.update(cycle=cycle+1, normal_done=0, generated_done=0,
                         cycle_inputs=[], paths=[], novelties=[], memory={})
        state['model'] = model.state_dict()
        _save(ctx, state)
        ctx.heartbeat(phase='gmbt_generation', cycle=state['cycle'],
                      normal_cases=state['normal_done'], generated_cases=state['generated_done'],
                      joint_updates=state['joint_updates'])
    return {'status': 'completed', 'variant': 'GMBT_corrected_discrete_novelty_score_function',
            'joint_updates': state['joint_updates'], 'guided_executions': state['guided_executions'],
            'nonzero_novelty_updates': sum(x > 0 for x in state['gradient_norms']),
            'novelty_gradient_norms': state['gradient_norms'],
            'source_equivalence': 'Paper objective with explicit score-function optimization; differs from author detached-metric artifact.',
            'unfinished_cycle': {'normal': state['normal_done'], 'generated': state['generated_done']}}


def observation_membership(observations, tolerance=2e-5):
    obs = np.asarray(observations, dtype=float)
    if obs.ndim != 2 or obs.shape[1] != 3 or not np.all(np.isfinite(obs)):
        return False
    return bool(np.all(np.abs(obs[:, :2]) <= 1+tolerance) and
                np.all(np.abs(obs[:, 0]**2 + obs[:, 1]**2 - 1) <= tolerance) and
                np.all(np.abs(obs[:, 2]) <= 8+tolerance))


def run_fs(ctx):
    """FS generic problem contracts that apply without an invented TD learner."""
    cfg = _config(ctx)
    state = _load(ctx, 'fs', {'cases': 0, 'property_checks': 0, 'violations': 0,
                             'ineligibility_recorded': False})
    if not state['ineligibility_recorded']:
        for operator, reason in [
            ('BDL_TD_update_oracle', 'The verified subject has deterministic dynamics regression and CEM MPC; no SARSA/Q-learning/Expected-SARSA Q-table update exists.'),
            ('TD_action_selection_distribution', 'The CEM planner is not a policy derived from a TD Q-table.'),
            ('TD_Q_estimate_overflow_Eq21', 'There is no learned Q table in the saved subject.'),
            ('episodic_terminal_reachability', 'Pendulum is continuing; TimeLimit truncation is not an MDP terminal state.')]:
            ctx.note({'framework': 'FS', 'native_operator': operator, 'status': 'operator_ineligible',
                      'reason': reason, 'source': 'Varshosaz et al. 2023 §§4–5; Eqs17–21,27–35'})
        state['ineligibility_recorded'] = True
        _save(ctx, state)
    while ctx.remaining > 0 or state.get('pending'):
        i = state['cases']
        if not state.get('pending'):
            state['pending'] = {'start': ctx.sample_start()}
            _save(ctx, state)
        start = state['pending']['start']
        result = ctx.execute(start, role='property_case', key=f'fs/case/{i}',
                             metadata={'native_unit': 'property_case', 'specification': 'FS_generic_MDP_problem_contracts'})
        obs = np.asarray(result.get('observations', []), dtype=float)
        initial_ok = observation_membership(obs[:1], cfg['observation_tolerance']) if obs.ndim == 2 else False
        closure_ok = observation_membership(obs, cfg['observation_tolerance'])
        actions = np.asarray(result.get('actions', []), dtype=float)
        action_ok = bool(np.all(np.isfinite(actions)) and np.all(actions >= -2-cfg['action_tolerance']) and np.all(actions <= 2+cfg['action_tolerance']))
        checks = [
            ('FS_Eq17_observation_totality', initial_ok, 'native_generic_problem_property'),
            ('FS_Eq18_initial_observation_domain', initial_ok, 'native_generic_problem_property'),
            ('FS_Eq19_initial_not_terminal', int(start.get('elapsed_steps', 0)) == 0 and result.get('steps', 0) > 0, 'native_generic_problem_property'),
            ('FS_Eq20_observable_transition_closure', closure_ok, 'native_generic_problem_property'),
            ('FS_action_domain_contract', action_ok, 'source_derived_continuous_membership_adaptation')]
        for name, passed, scope in checks:
            state['property_checks'] += 1
            state['violations'] += int(not passed)
            _decision(ctx, name, 'pass' if passed else 'violated', [_episode_id(result)],
                      unit='property_and_execution', truth=None,
                      truth_reason='Direct property verdict; no independent behavioural truth label is asserted.',
                      property_scope=scope, property_satisfied=passed)
        state['cases'] += 1
        state.pop('pending', None)
        _save(ctx, state)
        ctx.heartbeat(phase='fs_problem_contracts', cases=state['cases'], properties=state['property_checks'])
    return {'status': 'completed', 'variant': 'FS_generic_MDP_problem_harness',
            'property_checks': state['property_checks'], 'property_violations': state['violations'],
            'native_TD_algorithm_operators': 'operator_ineligible',
            'task_low_return_is_property_violation': False,
            'scope': 'Continuous membership predicates, no invented PETS Bellman oracle.'}


MR_NAMES = ('MR1.1','MR1.2','MR1.3','MR2','MR3.1','MR3.2','MR3.3','MR4','MR5')


def _mdpmorph_scores(source, follows, tail_steps):
    obs = normalized_observations(source['observations'])
    rew = np.asarray(source['rewards'], dtype=float)
    act = np.asarray(source['actions'], dtype=float)
    if not len(act):
        raise ValueError('MDPMorph source needs a nonempty trajectory')
    scores = {}
    for j, group in enumerate(['noise','translation','scaling'], 1):
        follow = follows[group]
        obs2 = normalized_observations(follow['observations'])
        act2 = np.asarray(follow['actions'], dtype=float)
        k = min(int(tail_steps), len(obs), len(obs2))
        if k <= 0 or not len(act2):
            raise ValueError('MDPMorph follow-up has no trajectory')
        scores[f'MR1.{j}'] = float(np.linalg.norm(act[0]-act2[0]))
        scores[f'MR3.{j}'] = float(np.linalg.norm(obs[-k:]-obs2[-k:]))
    same = follows['identity']
    same_obs = normalized_observations(same['observations'])
    same_rew = np.asarray(same['rewards'], dtype=float)
    n = min(len(obs), len(same_obs))
    m = min(len(rew), len(same_rew))
    scores['MR4'] = float(np.linalg.norm(obs[:n]-same_obs[:n]))
    scores['MR5'] = float(np.linalg.norm(rew[:m]-same_rew[:m]))
    # Both executions retain the actual episode horizon. We compare recorded
    # prefix sums only; negative returns are not forced to increase with time.
    j = max(1, m//2)
    scores['MR2'] = float(np.sum(rew[:m])-np.sum(same_rew[:j]))
    return scores


def _morph_followups(start, rng, cfg):
    noise = mutate_start(start, rng, cfg['noise_scale'], cfg['noise_scale'])
    translated = dict(start, theta=float(wrapped_angle(start['theta']+cfg['translation'][0])),
                      omega=float(np.clip(start['omega']+cfg['translation'][1], -1, 1)))
    scaled = dict(start, theta=float(wrapped_angle(start['theta']*cfg['scale_factor'])),
                  omega=float(np.clip(start['omega']*cfg['scale_factor'], -1, 1)))
    # Same-start repeats deliberately use a different planner tape; historical
    # stochasticity is preserved and calibrated, not secretly made deterministic.
    identity = dict(start, planner_seed=int(rng.integers(2**31-1)))
    return {'noise': noise, 'translation': translated, 'scaling': scaled, 'identity': identity}


def _run_morph_case(ctx, start, follows, key, role, subject=None, budget_scope='evaluation'):
    source = ctx.execute(start, role=role+'_source', subject=subject, key=key+'/source', budget_scope=budget_scope)
    results = {group: ctx.execute(s, role=role+'_followup', subject=subject, key=key+'/'+group,
                                  budget_scope=budget_scope,
                                  metadata={'relation_group': group, 'source_episode_id': _episode_id(source),
                                            'stochastic_controller': 'historical_CEM_preserved'})
               for group, s in follows.items()}
    if not _valid_trace(source) or not all(_valid_trace(x) for x in results.values()):
        return None, source, results
    return _mdpmorph_scores(source, results, int(_config(ctx)['tail_steps'])), source, results


def _morph_asset(ctx, cfg):
    """One immutable, model-specific threshold fit; disjoint held-out mutants."""
    spec = {k: cfg[k] for k in ['calibration_total_inputs','calibration_fraction','calibration_seed',
                              'noise_scale','translation','scale_factor','tail_steps',
                              'threshold_margin','calibration_mutants','evaluation_mutants']}
    identity = {'algorithm': 'MDPMorph_empirical_stochastic_PETS_v1', 'subject_dependency': 'clean',
                'model_id': ctx.clean_subject.model_id, 'controller_id': ctx.clean_subject.controller_id,
                'config': spec, 'input_domain': 'physical_theta_pi_omega1'}
    def fit():
        rng = np.random.default_rng(int(cfg['calibration_seed']))
        total = int(cfg['calibration_total_inputs'])
        train_n = int(math.floor(total*float(cfg['calibration_fraction'])))
        if not (2 <= train_n < total):
            raise ValueError('MDPMorph needs nonempty disjoint calibration and validation input splits')
        starts, transforms = [], []
        for _ in range(total):
            start = {'theta':float(rng.uniform(-np.pi,np.pi)), 'omega':float(rng.uniform(-1,1)),
                     'env_seed':int(rng.integers(2**31-1)), 'planner_seed':int(rng.integers(2**31-1)),
                     'elapsed_steps':0}
            starts.append(start)
            transforms.append(_morph_followups(start,rng,cfg))
        clean = {mr:[] for mr in MR_NAMES}
        mutants = {mr:[] for mr in MR_NAMES}
        evidence = []
        recipes = [None]+list(cfg['calibration_mutants'])
        for version, recipe in enumerate(recipes):
            subject = ctx.clean_subject if recipe is None else ctx.clean_subject.clone(recipe)
            for i in range(train_n):
                scores, source, follows = _run_morph_case(ctx, starts[i], transforms[i],
                    f'mdpmorph/fit/{version}/{i}', 'calibration', subject, 'calibration')
                if scores is None:
                    raise ValueError('MDPMorph calibration trace invalid; no threshold was fabricated')
                for mr,value in scores.items():
                    (clean if version==0 else mutants)[mr].append(value)
                evidence += [_episode_id(source)]+[_episode_id(r) for r in follows.values()]
                ctx.heartbeat(phase='mdpmorph_threshold_fit', version=version, calibration_input=i+1,
                              calibration_executions=5*(version*train_n+i+1))
        thresholds={mr:fit_monotone_threshold(clean[mr],mutants[mr],
                       'lower' if mr=='MR2' else 'upper',cfg['threshold_margin']) for mr in MR_NAMES}
        validation=[]
        # Two disjoint mutants and reference all see the held-out input partition.
        # Keeping a reference test split allows honest observed, nonzero alarm rates.
        eval_recipes=[None]+list(cfg['evaluation_mutants'])
        for version,recipe in enumerate(eval_recipes):
            subject=ctx.clean_subject if recipe is None else ctx.clean_subject.clone(recipe)
            for i in range(train_n,total):
                scores,source,follows=_run_morph_case(ctx,starts[i],transforms[i],
                    f'mdpmorph/fit_validation/{version}/{i}','calibration_validation',subject,'validation')
                if scores is None:
                    validation.append({'version':version,'input_index':i,'status':'invalid_trace'})
                    continue
                alarms={mr:bool(v<=thresholds[mr]['threshold'] if mr=='MR2' else v>=thresholds[mr]['threshold'])
                        for mr,v in scores.items()}
                validation.append({'version':version,'input_index':i,'scores':scores,'alarms':alarms,
                                   'recipe':recipe,'evidence_ids':[_episode_id(source)]+[_episode_id(r) for r in follows.values()],
                                   'truth':None,'truth_reason':'A mutant recipe alone does not prove an erroneous phenotype.'})
        return {'scientific_identity':identity,'evidence_owner':str(getattr(ctx,'root','development_fixture')),'thresholds':thresholds,'reference_scores':clean,
                'mutant_scores':mutants,'calibration_evidence_ids':evidence,'held_out':validation,
                'train_input_count':train_n,'heldout_input_count':total-train_n,
                'calibration_executions':5*len(recipes)*train_n,
                'independent_fit_validation_executions':5*len(eval_recipes)*(total-train_n),
                'assumptions':{'deterministic_state_only_policy':False,
                    'only_environment_randomness':False,'Lipschitz_CEM_policy':None},
                'claim':'Empirical regression thresholds; no theorem-certified or universal zero FPR.'}
    return ctx.cached_fit('mdpmorph_thresholds',identity,fit)


def run_mdpmorph(ctx):
    cfg=_config(ctx)
    state=_load(ctx,'mdpmorph',{'case':0,'alarms':{mr:0 for mr in MR_NAMES},'scores':[],
                              'asset_noted':False})
    asset=_morph_asset(ctx,cfg)
    if not state['asset_noted']:
        ctx.note({'mechanism':'mdpmorph_threshold_asset','thresholds':asset['thresholds'],
                  'train_input_count':asset['train_input_count'],'heldout_input_count':asset['heldout_input_count'],
                  'calibration_executions':asset['calibration_executions'],
                  'independent_fit_validation_executions':asset['independent_fit_validation_executions'],
                  'held_out_results':asset['held_out'],'assumptions':asset['assumptions'],
                  'claim':asset['claim']})
        state['asset_noted']=True
        _save(ctx,state)
    while ctx.remaining>=5 or state.get('pending'):
        i=state['case']
        if not state.get('pending'):
            start=ctx.sample_start()
            follows=_morph_followups(start,ctx.rng,cfg)
            state['pending']={'start':start,'follows':follows}
            _save(ctx,state)
        start,follows=state['pending']['start'],state['pending']['follows']
        scores,source,results=_run_morph_case(ctx,start,follows,f'mdpmorph/test/{i}','metamorphic')
        if scores is not None:
            ids=[_episode_id(source)]+[_episode_id(r) for r in results.values()]
            for mr,score in scores.items():
                fit=asset['thresholds'][mr]
                alarm=bool(score<=fit['threshold'] if fit['direction']=='lower' else score>=fit['threshold'])
                state['alarms'][mr]+=int(alarm)
                _decision(ctx,'MDPMorph_'+mr,'violated' if alarm else 'pass',ids,
                          unit='metamorphic_relation_and_input_group',truth=None,
                          truth_reason='Regression consistency alarm; native deterministic-policy assumptions fail for stochastic CEM.',
                          metric=score,threshold=fit['threshold'],direction=fit['direction'],
                          variant='calibrated_stochastic_controller',
                          native_theorem_applicable=False)
            state['scores'].append(scores)
        state['case']+=1
        state.pop('pending',None)
        _save(ctx,state)
        ctx.heartbeat(phase='mdpmorph_testing',input_groups=state['case'],physical_executions=ctx.used)
    return {'status':'completed','variant':'MDPMorph_calibrated_stochastic_PETS',
            'metamorphic_input_groups':state['case'],'relation_alarms':state['alarms'],
            'native_deterministic_theorem_applicable':False,'unused_budget':ctx.remaining,
            'limitation':'Noise-sensitive learned thresholds are empirical regression contracts; no native deterministic-controller guarantee.'}


DISPATCH = {'MDPFuzz': run_mdpfuzz, 'pi-Fuzz': run_pi_fuzz, 'GMBT': run_gmbt,
            'CureFuzz': run_curefuzz, 'FS': run_fs, 'MDPMorph': run_mdpmorph}

# Preflight counts are work units, not measured seconds. Timing stays unknown
# until the real restored subject and the actual runtime are profiled.
WORKLOAD = {
    'MDPFuzz': {'unique_subject_training_jobs': 0, 'shared_fitting_jobs': 0,
                'initial_evaluation_executions_per_tester': 48,
                'charged_unit': 'full episode; source and sensitivity probe each charge one',
                'max_evaluation_executions_per_tester': 500,
                'native_test_unit': 'catastrophic trajectory; task-return endpoint separate'},
    'pi-Fuzz': {'unique_subject_training_jobs': 0, 'shared_fitting_jobs': 0,
                'initial_evaluation_executions_per_tester': 24,
                'charged_unit': 'pool-generator episode, oracle source/follow-up and optional witness each charge one',
                'max_evaluation_executions_per_tester': 500,
                'native_test_unit': 'relaxation pair plus positive executable witness'},
    'GMBT': {'unique_subject_training_jobs': 0, 'shared_fitting_jobs': 1,
             'unique_prerequisite_kind': 'unconditional_DDPM_on_valid_physical_inputs',
             'shared_fit_inputs': 1000, 'shared_fit_input_dimension': 2,
             'shared_fit_optimizer_updates': 1600, 'diffusion_steps': 50,
             'denoiser_widths': [256,512,256], 'shared_fit_physical_executions': 0,
             'fitting_reuse_identity': 'normal_input_distribution + seed + DDPM configuration + implementation',
             'cycle_normal_executions': 32, 'cycle_generated_executions': 32,
             'max_evaluation_executions_per_tester': 500,
             'native_test_unit': 'generated valid physical input and terminal novelty'},
    'CureFuzz': {'unique_subject_training_jobs': 0, 'shared_fitting_jobs': 0,
                 'initial_evaluation_executions_per_tester': 48,
                 'private_fitting': 'RND predictor, one update per observed state of each principal trajectory',
                 'max_evaluation_executions_per_tester': 500,
                 'native_test_unit': 'catastrophic trajectory; <=−300 is not a native catastrophe'},
    'FS': {'unique_subject_training_jobs': 0, 'shared_fitting_jobs': 0,
            'property_checks_per_episode': 5, 'max_evaluation_executions_per_tester': 500,
            'native_test_unit': 'property assertion', 'ineligible': 'TD/BDL/Q-table-specific operators'},
    'MDPMorph': {'unique_subject_training_jobs': 0, 'shared_fitting_jobs': 1,
                 'unique_prerequisite_kind': 'threshold_calibration_and_disjoint_mutant_validation',
                 'calibration_subject_versions': 3, 'calibration_input_groups': 16,
                 'physical_executions_per_input_group': 5, 'unique_calibration_executions': 240,
                 'validation_subject_versions': 3, 'validation_input_groups': 4,
                 'unique_fit_validation_executions': 60, 'total_unique_preparation_executions': 300,
                 'inference_only_mutant_recipes': 4,
                 'fitting_reuse_identity': 'clean model + clean controller + transforms + physical split + mutant IDs + threshold implementation',
                 'max_evaluation_executions_per_tester': 500, 'native_relations_per_input_group': 9,
                 'native_test_unit': 'MR and physical input group',
                 'claim': 'empirical regression adaptation; stochastic CEM violates native deterministic-policy premises'},
}


def workload_for_fuzz(configs=None):
    """Resolve exact unique preparation counts for a preflight-selected profile."""
    configs = configs or {}
    report = copy.deepcopy(WORKLOAD)
    for name in DEFAULTS:
        cfg = dict(DEFAULTS[name], **configs.get(name, {}))
        row = report[name]
        row['estimated_seconds'] = None
        row['time_estimate_kind'] = 'unknown_until_actual_subject_profile'
        if name in ('MDPFuzz','CureFuzz'):
            row['initial_evaluation_executions_per_tester'] = 2 * int(cfg['initial_seeds'])
        elif name == 'pi-Fuzz':
            row['initial_evaluation_executions_per_tester'] = int(cfg['pool_walks'])
        elif name == 'GMBT':
            row.update(shared_fit_inputs=int(cfg['normal_pretrain_samples']),
                       shared_fit_optimizer_updates=int(cfg['training_epochs'])*int(cfg['training_batches_per_epoch']),
                       diffusion_steps=int(cfg['diffusion_steps']), denoiser_widths=list(cfg['hidden_widths']),
                       cycle_normal_executions=int(cfg['normal_cases_per_cycle']),
                       cycle_generated_executions=int(cfg['generated_cases_per_cycle']))
        elif name == 'MDPMorph':
            total=int(cfg['calibration_total_inputs']);train=int(math.floor(total*float(cfg['calibration_fraction'])))
            calibration=5*(1+len(cfg['calibration_mutants']))*train
            validation=5*(1+len(cfg['evaluation_mutants']))*(total-train)
            row.update(calibration_input_groups=train, validation_input_groups=total-train,
                       calibration_subject_versions=1+len(cfg['calibration_mutants']),
                       validation_subject_versions=1+len(cfg['evaluation_mutants']),
                       unique_calibration_executions=calibration, unique_fit_validation_executions=validation,
                       total_unique_preparation_executions=calibration+validation,
                       inference_only_mutant_recipes=len(cfg['calibration_mutants'])+len(cfg['evaluation_mutants']))
    return report
