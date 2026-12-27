"""Calculate manuscript figure data from saved CSV observations.

Figures 3–7 use the supplied publication layouts and unchanged original
statistical functions. Published endpoints are comparison targets only.
"""
from __future__ import annotations

import argparse
import ast
from fractions import Fraction
import hashlib
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle, Patch
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FRAMEWORKS = ['QD-Testing', 'STARLA', 'Indago', 'MDPFuzz', 'GMBT',
              'CureFuzz', 'MDPMorph', 'NR-RL', 'FS']
COMMON = {
    'Taxi': ['QD-Testing', 'Indago', 'MDPFuzz', 'GMBT', 'CureFuzz'],
    'FrozenLake': ['QD-Testing', 'Indago', 'MDPFuzz', 'GMBT', 'CureFuzz'],
    'Connect-4': ['QD-Testing', 'STARLA', 'Indago', 'MDPFuzz', 'GMBT', 'CureFuzz'],
    'LunarLander': ['QD-Testing', 'MDPFuzz', 'GMBT', 'CureFuzz', 'MDPMorph'],
    'CartPole': ['QD-Testing', 'MDPFuzz', 'GMBT', 'CureFuzz'],
    'Crafter': ['QD-Testing', 'MDPFuzz', 'GMBT', 'CureFuzz', 'MDPMorph', 'NR-RL'],
    'Pendulum': ['QD-Testing', 'Indago', 'MDPFuzz', 'GMBT', 'CureFuzz', 'MDPMorph', 'FS'],
}
CHANGES = {
    'Taxi': {'model_transition_repeat': 'Repeated successor',
             'model_reward_sign': 'Reward sign',
             'model_premature_terminal': 'Premature terminal',
             'model_missed_terminal': 'Missed terminal',
             'planner_successor_min': 'Minimum successor value'},
    'FrozenLake': {'model_successor_01': 'Successor', 'model_reward_01': 'Reward',
                   'model_termination_01': 'Termination', 'planner_backup_01': 'Minimum'},
    'Connect-4': {'dynamics_action_shift': 'Latent action shift',
                  'reward_sign': 'Reward sign', 'backup_player_sign': 'Player sign in backup'},
    'LunarLander': {'dynamics_latent_scale': 'Latent dynamics scaling',
                    'reward_sign': 'Reward sign', 'planner_discount_zero': 'Zero planning discount',
                    'value_sign': 'Value sign'},
    'CartPole': {'dynamics_action_swap': 'Dynamics action swap',
                 'reward_sign': 'Reward sign', 'planner_discount_zero': 'Zero planning discount',
                 'value_sign': 'Value sign (general diagnostic)'},
    'Crafter': {'rssm_memory_scale': 'Recurrent memory scaling',
                'rssm_posterior_permute': 'Posterior category rotation'},
    'Pendulum': {'dyn_delta_0p9': 'Dynamics increment scaling',
                 'member_lock_0': 'Fixed ensemble member', 'cem_low_elites': 'Reversed elite ordering'},
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


class Sources:
    def __init__(self, repo, analysis):
        self.repo = Path(repo).resolve(strict=True)
        self.analysis = Path(analysis).resolve(strict=True) if analysis else None
        self.rows = []

    def read(self, relative, generated=None):
        if generated is not None and self.analysis is not None:
            path = self.analysis / generated
            origin = 'recomputed_configuration_output'
        else:
            path = self.repo / relative
            origin = 'saved_csv'
        require(path.is_file(), 'Required figure source is missing: ' + str(path))
        self.rows.append({'source': str(path.relative_to(self.analysis if origin == 'recomputed_configuration_output' else self.repo)),
                          'source_kind': origin, 'sha256': sha(path)})
        return pd.read_csv(path)

    def reference(self, name):
        return self.read('results/Combined/manuscript_sources/' + name)

    def report(self, config, relative):
        name = {'Connect4': 'connect4', 'Cartpole': 'cartpole', 'Crafter': 'crafter',
                'Pendulum': 'pendulum', 'LunarLander': 'lunarlander'}[config]
        return self.read('notebooks/support/' + name + '/reporting/reference/' + relative,
                         config + '/publication/' + relative)

    def original(self, relative, name):
        path = self.repo / 'notebooks/support' / relative
        self.rows.append({'source': str(path.relative_to(self.repo)),
                          'source_kind': 'unchanged_original_reporting_function', 'sha256': sha(path)})
        return module(path, name)


    def final_mean_interval(self, profile, values):
        relative = 'notebooks/support/replication/final_rq1_interval_protocol.json'
        path = self.repo / relative
        plan = json.loads(path.read_text())
        document = self.repo / plan['source']
        require(sha(document) == plan['source_sha256'], 'Final protocol document changed')
        item = plan['profiles'][profile]
        source = self.repo / 'notebooks/support' / item['source']
        require(sha(source) == item['sha256'], 'Original bootstrap source changed')
        tree = ast.parse(source.read_text())
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in item['functions']]
        require(len(nodes) == len(item['functions']), 'Missing original bootstrap function')
        namespace = {'np': np}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), namespace)
        for file, kind in ((path, 'published_interval_settings'), (document, 'final_protocol_document'),
                           (source, 'unchanged_original_statistical_function')):
            self.rows.append({'source': str(file.relative_to(self.repo)), 'source_kind': kind, 'sha256': sha(file)})
        return namespace['bootstrap_mean'](values, **item['arguments'])


def check_frame(actual, expected, keys, columns, tolerance=1e-8):
    require(not actual.duplicated(keys).any(), 'Repeated analysis key: ' + ', '.join(keys))
    require(not expected.duplicated(keys).any(), 'Repeated publication reference key')
    a, b = actual.set_index(keys).sort_index(), expected.set_index(keys).sort_index()
    require(a.index.equals(b.index), 'Publication coverage differs for ' + ', '.join(keys))
    differences = []
    for col in columns:
        x, y = a[col].to_numpy(float), b[col].to_numpy(float)
        require(np.array_equal(np.isnan(x), np.isnan(y)), 'Unavailable results differ: ' + col)
        valid = np.isfinite(x) & np.isfinite(y)
        delta = float(np.max(np.abs(x[valid] - y[valid]))) if valid.any() else 0.0
        require(delta <= tolerance, f'Publication reference mismatch for {col}: {delta}')
        differences.append(delta)
    return max(differences, default=0.0)


def common_runs(s):
    out = []

    def add(d, profile, rep, denominator, failures, rate=None):
        d = d.copy()
        require(not d.duplicated(['framework', rep]).any(), 'Repeated clean run in ' + profile)
        require(d[denominator].gt(0).all(), 'Missing clean denominator in ' + profile)
        fractions = d[failures] / d[denominator]
        require(fractions.between(0, 1).all(), 'Invalid clean outcomes in ' + profile)
        if rate:
            require(np.allclose(fractions, d[rate], rtol=0, atol=1e-12), 'Stored clean fractions disagree: ' + profile)
        for (_, row), fr in zip(d.iterrows(), fractions):
            out.append({'profile': profile, 'framework': row.framework, 'repetition': int(row[rep]),
                        'episodes': int(row[denominator]), 'failures': int(row[failures]),
                        'fr': float(fr), 'source_stratum': row.get('source', None)})

    d = s.read('results/Taxi/run_metrics.csv')
    add(d[d.condition.eq('published') & d.framework.isin(COMMON['Taxi']) & d.primary_eligible.eq(True)],
        'Taxi', 'run', 'common_subject_episodes', 'common_task_failures', 'failure_rate')
    d = s.read('results/FrozenLake/analysis/run_metrics.csv')
    add(d[d.condition.eq('clean') & d.framework.isin(COMMON['FrozenLake'])],
        'FrozenLake', 'run', 'eligible_complete_primary_episodes', 'task_failed_episodes', 'task_failure_rate')
    d = s.report('Connect4', 'tables/current_common_runs.csv')
    add(d[d.condition.eq('clean')], 'Connect-4', 'tester_rep', 'common_eligible_executions', 'verified_failures', 'failure_rate')
    d = s.report('Cartpole', 'machine_readable/common/job_metrics.csv')
    for controller, profile in [('declared_mcts25', 'CartPole (MCTS)'), ('historical_head', 'CartPole (Policy head)')]:
        add(d[d.condition.eq('clean') & d.controller.eq(controller) & d.framework.isin(COMMON['CartPole'])],
            profile, 'tester_rep', 'valid_common_episodes', 'common_failures', 'fr')
    d = s.read('results/LunarLander/run_metrics.csv')
    add(d[d.condition.eq('clean') & d.framework.isin(COMMON['LunarLander']) &
          d.common_endpoint_family.eq('complete_reset_episode_discovery') & d.common_eligible_episodes.gt(0)],
        'LunarLander', 'tester_rep', 'common_eligible_episodes', 'task_failures', 'failure_rate')
    d = s.report('Crafter', 'tables/tables/common_by_run.csv')
    add(d[d.condition.eq('clean') & d.framework.isin(COMMON['Crafter'])],
        'Crafter', 'tester_rep', 'eligible', 'failures')
    d = s.report('Pendulum', 'full_precision/run_metrics.csv')
    add(d[d.condition.eq('clean') & d.stage.eq('testing') & d.execution_variant.eq('original_AB') &
          d.comparison_candidate.eq(True) & d.framework.isin(COMMON['Pendulum'])],
        'Pendulum', 'tester_rep', 'primary_eligible_episodes', 'failures', 'common_failure_rate')
    out = pd.DataFrame(out).sort_values(['profile', 'framework', 'repetition']).reset_index(drop=True)
    require(out.groupby(['profile', 'framework']).size().eq(10).all(), 'Expected ten observed clean runs per group')
    return out


def failure_rates(s, runs):
    ref = s.reference('figure03_reference.csv')
    fr = ref[['agent', 'profile', 'framework', 'scope']].copy()
    summaries = []
    frozen = s.original('frozenlake/reporting/original_analysis.py', 'figure_fl_statistics')
    connect = s.original('connect4/reporting/source/saved_statistics.py', 'figure_c4_statistics')
    cart = s.original('cartpole/reporting/source/cartpole_adapter.py', 'figure_cp_statistics')
    pend = s.original('pendulum/reporting/source/code/close_statistics.py', 'figure_pets_statistics')
    for row in fr.itertuples(index=False):
        d = runs[runs.profile.eq(row.profile) & runs.framework.eq(row.framework)].sort_values('repetition')
        require(len(d) == 10, 'Missing clean repetitions for ' + row.profile + '/' + row.framework)
        mean = float(d.fr.mean()) * 100
        lower = upper = np.nan
        status, method = 'unavailable_constant_observed_sample', 'No interval displayed for Taxi'
        if row.profile == 'FrozenLake':
            seed = int(frozen.digest([frozen.VERSION, row.framework, 'clean', 'run_mean_FR'])[:8], 16)
            estimate = frozen._mean_ci(d.fr.tolist(), seed, 10000)
            lower, upper = estimate['ci_low'] * 100, estimate['ci_high'] * 100
            status, method = 'recomputed_original_procedure', 'FrozenLake original_analysis._mean_ci; ten runs; 10000 draws'
        elif row.profile == 'Connect-4':
            seed = connect._seed_for(connect.MASTER_SEED, 'clean', row.framework, 'failure_rate')
            estimate = connect._bootstrap_mean(d.fr.tolist(), seed)
            lower, upper = estimate['lower'] * 100, estimate['upper'] * 100
            status, method = 'recomputed_original_procedure', 'Connect4 saved_statistics._bootstrap_mean; ten runs; 10000 draws'
        elif row.profile.startswith('CartPole'):
            controller = 'declared_mcts25' if row.profile == 'CartPole (MCTS)' else 'historical_head'
            key = [{'framework': row.framework, 'controller': controller, 'condition': 'clean'}, 'fr']
            estimate = cart.bootstrap(d.fr.tolist(), key)
            lower, upper = estimate['ci_low'] * 100, estimate['ci_high'] * 100
            status, method = 'recomputed_original_procedure', 'CartPole cartpole_adapter.bootstrap; ten runs; 10000 draws'
        elif row.profile == 'Pendulum':
            values = {source: [Fraction(int(x.failures), int(x.episodes)) for x in
                       d[d.source_stratum.eq(source)].itertuples(index=False)] for source in ('A', 'B')}
            estimate = pend.bootstrap_group(values, ['group', 'clean', row.framework])
            lower, upper = estimate['mean_FR_percent_ci95_low'], estimate['mean_FR_percent_ci95_high']
            status, method = 'recomputed_original_sensitivity_procedure', 'Pendulum close_statistics.bootstrap_group; five runs per source; hardware-outcome invariance sensitivity'
        elif row.profile in {'LunarLander', 'Crafter'}:
            estimate = s.final_mean_interval(row.profile, d.fr.tolist())
            lower, upper = estimate['ci_low'] * 100, estimate['ci_high'] * 100
            status = 'recomputed_original_helper_documented_final_protocol'
            method = 'Unchanged bootstrap_mean; final Online Resource 1 seed 20261219 and2000/10000 draws; original historical caller not retrieved'
        summaries.append({'profile': row.profile, 'framework': row.framework, 'mean_fr': mean,
                          'lower': lower, 'upper': upper, 'runs': len(d),
                          'mean_status': 'recomputed_from_saved_run_counts',
                          'interval_status': status, 'interval_method': method})
    fr = fr.merge(pd.DataFrame(summaries), on=['profile', 'framework'], validate='one_to_one')
    check_frame(fr, ref, ['profile', 'framework'], ['mean_fr'], tolerance=0.00500001)
    available = ~fr.interval_status.eq('unavailable_original_interval_procedure_not_retrieved')
    checked_keys = fr.loc[available, ['profile', 'framework']]
    checked_reference = ref.merge(checked_keys, on=['profile', 'framework'], validate='one_to_one')
    check_frame(fr.loc[available], checked_reference, ['profile', 'framework'],
                ['lower', 'upper'], tolerance=0.00500001)
    return fr


def budget_results(s):
    runs = s.reference('budget_per_run.csv')
    require(not runs.duplicated(['profile', 'framework', 'repetition', 'budget']).any(), 'Repeated budget prefix')
    require(runs.episodes.gt(0).all(), 'No denominator for a selected budget')
    require(np.allclose(runs.fr, 100 * runs.failures / runs.episodes, atol=1e-8, rtol=0), 'Budget-prefix fractions differ')
    d = s.read('results/Taxi/budget_prefixes.csv')
    d = d[d.condition.eq('published') & d.framework.isin(COMMON['Taxi']) &
          d.charged_execution_budget.isin([300, 1500]) & d.status.eq('available')]
    taxi = d.rename(columns={'run': 'repetition', 'charged_execution_budget': 'budget',
                             'common_subject_episodes': 'episodes', 'common_task_failures': 'failures'})
    taxi = taxi.assign(profile='Taxi', source='Taxi: budget_prefixes.csv', fr=lambda x: 100*x.failures/x.episodes)
    runs = pd.concat([runs, taxi[runs.columns]], ignore_index=True)
    require(not runs.duplicated(['profile', 'framework', 'repetition', 'budget']).any(), 'Repeated selected prefix')
    results = runs.groupby(['profile', 'framework', 'budget'], as_index=False).agg(
        runs=('repetition', 'size'), mean_failures=('failures', 'mean'), mean_fr=('fr', 'mean'),
        total_episodes=('episodes', 'sum'), total_failures=('failures', 'sum'))
    check_frame(results, s.reference('figure04_reference.csv'), ['profile','framework','budget'],
                ['runs','mean_failures','mean_fr','total_episodes','total_failures'], 1e-7)
    positions = results[results.budget.eq(300)][['profile','framework','runs','mean_fr']].copy()
    require(positions.runs.eq(10).all(), 'The 300-test position figure requires ten repetitions')
    positions['status'] = 'ranked'
    positions.loc[positions.profile.eq('Taxi'), 'status'] = 'tie'
    positions.loc[positions.profile.eq('FrozenLake') & positions.framework.eq('GMBT'), 'status'] = 'FR only'
    positions['rank'] = np.nan
    positions['ranked_frameworks'] = np.nan
    for profile in positions.profile.unique():
        mask = positions.profile.eq(profile) & positions.status.eq('ranked')
        positions.loc[mask, 'rank'] = positions.loc[mask, 'mean_fr'].rank(method='min', ascending=False)
        positions.loc[mask, 'ranked_frameworks'] = mask.sum()
    check_frame(positions, s.reference('figure05_reference.csv'), ['profile','framework'],
                ['runs','mean_fr','rank','ranked_frameworks'], 1e-7)
    return runs, results, positions


def cost_inputs(s):
    d = s.report('Cartpole', 'machine_readable/common/job_metrics.csv')
    d = d[d.condition.eq('clean') & d.framework.isin(COMMON['CartPole']) & d.valid_common_episodes.eq(500)].copy()
    require(d.execution_timing_complete.eq(True).all(), 'Incomplete CartPole execution timers')
    fields = ['framework','controller','tester_rep','valid_common_episodes','common_failures',
              'recorded_execution_seconds','recorded_active_seconds_lower_bound','active_timing_gap']
    cart = d[fields].copy()
    cart['controller'] = cart.controller.replace({'declared_mcts25':'MCTS'})
    require(len(cart) == 80, 'The CartPole timing figure requires eighty runs')
    require(d.execution_profile.map(lambda x: json.loads(x).get('device_type') == 'cpu' and
                                     json.loads(x).get('torch_threads') == 1).all(), 'Different CartPole timing execution profile')
    original = s.reference('figure06_cartpole_per_run_reference.csv')
    check_frame(cart, original, ['framework','controller','tester_rep'], fields[3:-1], 1e-8)
    require(cart.set_index(fields[:3]).active_timing_gap.sort_index().equals(
            original.set_index(fields[:3]).active_timing_gap.sort_index()), 'CartPole timing gaps differ')
    d = s.report('Crafter', 'tables/tables/S14_cost_by_run.csv')
    d = d[d.stage.eq('production') & d.condition.eq('clean') & d.framework.isin(COMMON['Crafter'])]
    rows = []
    for row in d.itertuples(index=False):
        scopes = json.loads(row.exclusive_scope_seconds)
        require('physical_agent_execution' in scopes and 'persistence' in scopes, 'Missing Crafter timing activity')
        require(set(scopes) <= {'physical_agent_execution', 'persistence', 'tester_overhead', 'online_analysis',
                                'tester_fitting', 'tester_fitting_and_preparation'},
                'Unmapped Crafter timing activity: '+str(set(scopes)))
        rows.append({'framework':row.framework, 'tester_rep':int(row.tester_rep),
                     'execution':scopes['physical_agent_execution'], 'saving':scopes['persistence'],
                     'tester_work':sum(value for name,value in scopes.items()
                                       if name not in {'physical_agent_execution','persistence'})})
    crafter = pd.DataFrame(rows)
    require(len(crafter) == 60, 'The Crafter timing figure requires sixty runs')
    check_frame(crafter, s.reference('figure06_crafter_per_run_reference.csv'), ['framework','tester_rep'],
                ['execution','tester_work','saving'], 1e-8)
    return cart, crafter


def matched_runs(s):
    rows = []

    def add(task, d, rep, den, new, inherited, unresolved=None, available=None):
        d = d[d.framework.isin(COMMON[task]) & d.condition.isin(CHANGES[task])].copy()
        require(not d.duplicated(['framework','condition',rep]).any(), 'Repeated matched run: ' + task)
        for _, r in d.iterrows():
            usable = bool(available(r)) if available else bool(pd.notna(r[den]) and r[den] > 0 and pd.notna(r[new]))
            nd = float(r[den]) if pd.notna(r[den]) else np.nan
            count = float(r[new]) if pd.notna(r[new]) else np.nan
            old = float(r[inherited]) if pd.notna(r[inherited]) else np.nan
            left = float(r[unresolved]) if unresolved and pd.notna(r[unresolved]) else (0.0 if usable else np.nan)
            if usable:
                require(nd > 0 and 0 <= count <= nd and 0 <= old <= nd, 'Invalid matched outcome: ' + task)
            rows.append({'task': task, 'framework': r.framework, 'condition': r.condition,
                         'change': CHANGES[task][r.condition], 'repetition': int(r[rep]),
                         'denominator': nd, 'new_failures': count, 'existing_failures':old,
                         'unresolved':left, 'available':usable,
                         'new_fr': float(Fraction(int(count)*100,int(nd))) if usable else np.nan})

    d = s.read('results/Taxi/drive_matched_run_summary.csv')
    add('Taxi',d,'run','validated_pairs','new_failure_count','inherited_failure_count',
        available=lambda r:r.evaluable == True and r.validated_pairs > 0)
    d = s.read('results/FrozenLake/analysis/matched_validation_summary.csv')
    add('FrozenLake',d,'run','valid_counterfactuals','induced_task_failures','inherited_task_failures',
        available=lambda r:r.availability == 'matched_existing_evidence' and r.valid_counterfactuals > 0)
    d = s.read('results/Connect4/reporting/audit/matched_run_audit.csv')
    add('Connect-4',d[d.framework.ne('STARLA')],'tester_rep','valid_pairs','induced_failures','inherited_failures','unresolved_cases')
    d = s.report('Connect4','tables/STARLA_v2_matched_repetitions.csv').assign(framework='STARLA')
    add('Connect-4',d,'tester_rep','pairs','induced_task_failures','inherited_task_failures')
    d = s.read('results/LunarLander/matched_run_effects.csv')
    add('LunarLander',d,'tester_rep','known_matched_pairs','newly_failing_pairs','inherited_failing_pairs','unresolved_or_unverified_pairs')
    d = s.read('results/Combined/manuscript_sources/figure07_cartpole_per_run.csv','Cartpole/matched_audit/per_run.csv')
    d = d[d.controller.eq('declared_mcts25')]
    add('CartPole',d,'tester_rep','eligible_injected_tests','verified_new_failures','verified_inherited_failures',
        'unresolved_or_unavailable_matches', available=lambda r:r.all_failure_candidates_resolved == True and r.eligible_injected_tests > 0)
    d = s.report('Crafter','tables/tables/S4_discovery_selected_pairs.csv')
    d = d[d.framework.isin(COMMON['Crafter']) & d.condition.isin(CHANGES['Crafter'])]
    valid = d[d.replay_verified.eq(True) & d.induced_failure.notna() & d.inherited_failure.notna()]
    grouped = valid.groupby(['framework','condition','tester_rep'],as_index=False).agg(
        denominator=('pair_id','size'),new=('induced_failure',lambda x: sum(v == True for v in x)),
        old=('inherited_failure',lambda x: sum(v == True for v in x)))
    add('Crafter',grouped,'tester_rep','denominator','new','old')
    d = s.report('Pendulum','full_precision/counterfactual_cases.csv')
    d = d[d.framework.isin(COMMON['Pendulum']) & d.condition.isin(CHANGES['Pendulum']) &
          d.stage.eq('testing') & d.status.eq('matched') & d.saved_verdict_consistency_passed.eq(True) &
          d.episode_scalar_crosslinks_passed.eq(True)]
    require(d.induced_failure.notna().all() and d.inherited_failure.notna().all(), 'Unresolved Pendulum matched outcome')
    grouped = d.groupby(['framework','condition','tester_rep'],as_index=False).agg(
        denominator=('input_id','size'),new=('induced_failure','sum'),old=('inherited_failure','sum'))
    add('Pendulum',grouped,'tester_rep','denominator','new','old')
    return pd.DataFrame(rows)


def fault_rates(s, runs):
    reference = s.reference('figure07_reference.csv')
    data = reference[['architecture','task','change','framework','denominator_type','intervention']].copy()
    numeric = ['runs','denominator','new_failures','existing_failures','unresolved','pooled_new_pct','mean_new_fr']
    for name in numeric:
        data[name] = np.nan
    data['status'] = 'not in common evaluation'
    for index, row in data.iterrows():
        if row.framework not in COMMON[row.task]:
            continue
        d = runs[runs.task.eq(row.task)&runs.framework.eq(row.framework)&runs.change.eq(row.change)]
        valid = d[d.available.eq(True)]
        whole_group = row.task == 'CartPole'
        if valid.empty or (whole_group and (len(valid) != len(d) or d.unresolved.gt(0).any())):
            data.loc[index,'status'] = 'unavailable'
            if not d.empty:
                for col in ['denominator','new_failures','existing_failures','unresolved']:
                    data.loc[index,col] = d[col].sum(min_count=1)
            continue
        data.loc[index,'status'] = 'available'
        data.loc[index,'runs'] = len(valid)
        for col in ['denominator','new_failures','existing_failures','unresolved']:
            data.loc[index,col] = valid[col].sum(min_count=1)
        data.loc[index,'pooled_new_pct'] = 100 * valid.new_failures.sum() / valid.denominator.sum()
        rate = sum((Fraction(int(r.new_failures)*100,int(r.denominator)) for r in valid.itertuples(index=False)), Fraction()) / len(valid)
        data.loc[index,'mean_new_fr'] = float(rate)
    keys = ['task','change','framework']
    a,b=data.set_index(keys).sort_index(),reference.set_index(keys).sort_index()
    require(a.status.equals(b.status),'Matched availability differs from the final figure')
    check_frame(data[data.status.eq('available')], reference[reference.status.eq('available')], keys,
                ['runs','denominator','new_failures','existing_failures','unresolved'], 1e-8)
    check_frame(data[data.status.eq('available')], reference[reference.status.eq('available')], keys,
                ['pooled_new_pct','mean_new_fr'], 0.00500001)
    return data


def reproduce(repo, output_dir, analysis_dir=None):
    s = Sources(repo, analysis_dir)
    output = Path(output_dir).resolve()
    require(not output.exists() or not any(output.iterdir()), 'Use a new or empty figure output directory')
    require(not output.is_relative_to(s.repo/'results') and not output.is_relative_to(s.repo/'notebooks'),
            'Figure output must be separate from saved data and code')
    output.mkdir(parents=True, exist_ok=True)
    runs = common_runs(s)
    fr = failure_rates(s,runs)
    prefix_runs, budgets, positions = budget_results(s)
    cartpole,crafter = cost_inputs(s)
    matched = matched_runs(s)
    faults = fault_rates(s,matched)
    for name,table in [('figure03_run_inputs.csv',runs),('figure03_plot_data.csv',fr),
                       ('figure04_run_inputs.csv',prefix_runs),('figure04_plot_data.csv',budgets),
                       ('figure05_plot_data.csv',positions),('figure06_cartpole_run_inputs.csv',cartpole),
                       ('figure06_crafter_run_inputs.csv',crafter),('figure07_run_inputs.csv',matched),
                       ('figure07_plot_data.csv',faults)]:
        table.to_csv(output/name,index=False)
    limits = fr[fr.interval_status.eq('unavailable_original_interval_procedure_not_retrieved')]
    figure3 = {
        'status': 'withheld_missing_original_interval_procedure' if len(limits) else 'recomputed',
        'mean_groups_recomputed': len(fr),
        'original_interval_pairs_recomputed': int(fr.interval_status.str.startswith('recomputed').sum()),
        'interval_pairs_unavailable': len(limits),
        'unavailable_groups': limits[['profile', 'framework', 'interval_status']].to_dict('records'),
        'publication_interval_values_used_as_calculated_outputs': False,
        'final_figure_generated': len(limits) == 0,
    }
    (output/'figure03_status.json').write_text(json.dumps(figure3, indent=2)+'\n')
    if not len(limits):
        plot_failure_rates(fr,output)
    plot_budgets(budgets,output)
    plot_positions(positions,output)
    plot_costs(cartpole.copy(),crafter.copy(),output)
    plot_faults(faults,output)
    pd.DataFrame(s.rows).drop_duplicates().to_csv(output/'sources.csv',index=False)
    receipt = {
        'status': 'manuscript_figures_recomputed_with_final_table_limits',
        'process_status': 'complete',
        'scientific_reproduction_status': 'complete_figure_calculations' if not len(limits) else 'incomplete_figure_calculations',
        'figures': [4, 5, 6, 7] if len(limits) else [3, 4, 5, 6, 7],
        'withheld_figures': [3] if len(limits) else [],
        'clean_group_means_recomputed': len(fr),
        'original_confidence_intervals_recomputed': int(fr.interval_status.str.startswith('recomputed').sum()),
        'interval_pairs_from_documented_final_protocol': int(fr.interval_status.eq('recomputed_original_helper_documented_final_protocol').sum()),
        'historical_final_interval_caller_retrieved': False,
        'unavailable_interval_pairs': len(limits),
        'unavailable_interval_configurations': sorted(limits.profile.unique()),
        'recorded_interval_pairs_used_as_calculated_outputs': 0,
        'budget_groups_recomputed': len(budgets), 'positions_recomputed': len(positions),
        'timing_runs_recomputed': len(cartpole)+len(crafter),
        'matched_rate_groups_recomputed': int(faults.status.eq('available').sum()),
        'recomputed_publication_values_match_within_display_precision': True,
        'full_final_publication_reproduction': False, 'experiments_executed': False,
        'interpretation': 'Figures 3–7 are calculated from saved observations using original functions and plotting layouts. The eleven LunarLander/Crafter interval pairs use the final protocol settings. Their exact historical final caller was not retrieved. Supplementary bootstrap differences and caller provenance are documented in notebooks/support/replication/bootstrap_variation.md. This receipt verifies the figure scope only. No fresh trace replay is performed.',
    }
    (output/'validation.json').write_text(json.dumps(receipt,indent=2)+'\n')
    (output/'LIMITATIONS.md').write_text(
        '# Figure calculations\n\nFigures 3–7 are generated from saved CSV observations with the original plotting layouts. '
        'Figure 3 recalculates 42 means and 37 interval pairs. The eleven LunarLander/Crafter pairs use unchanged original functions '
        'and the final protocol settings. The historical final caller was not retrieved. Published reference endpoints are '
        'comparison targets and are never inserted into calculated results. Taxi has no displayed interval.\n\n'
        'CartPole matched rates preserve eligible injected-test denominators and unresolved outcomes. FrozenLake matched '
        'outcomes retain their one-repetition scope. Other matched rates describe their verified saved panels. Remaining '
        'supplementary bootstrap differences are documented in notebooks/support/replication/bootstrap_variation.md. No statistical procedure or saved observation is changed.\n')
    return receipt



def plot_failure_rates(fr, output):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "DejaVu Serif"],
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 9,
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
        "svg.fonttype": "none",
    })
    profiles = ["FrozenLake", "Connect-4", "LunarLander", "CartPole", "Crafter", "Pendulum"]

    order = [
        "QD-Testing", "STARLA", "Indago", "MDPFuzz", "GMBT",
        "CureFuzz", "MDPMorph", "NR-RL", "FS"
    ]

    family = {
        "QD-Testing": "Fuzzing and search-based", "STARLA": "Fuzzing and search-based",
        "Indago": "Fuzzing and search-based", "MDPFuzz": "Policy fuzzing",
        "GMBT": "Policy fuzzing", "CureFuzz": "Policy fuzzing",
        "MDPMorph": "Mutation testing",
        "NR-RL": "Robustness / specification", "FS": "Robustness / specification"
    }

    colors = {
        "Fuzzing and search-based": "#426b9a",
        "Policy fuzzing": "#3b9972",
        "Mutation testing": "#8957a1",
        "Robustness / specification": "#bb6a26",
    }


    titles = {
        "FrozenLake": "Dyna-Q / FrozenLake",
        "Connect-4": "MuZero / Connect-4",
        "LunarLander": "MuZero / LunarLander",
        "CartPole": "MuZero / CartPole",
        "Crafter": "DreamerV3 / Crafter",
        "Pendulum": "PETS / Pendulum"
    }

    def draw_result(ax, row, y, marker="o"):
        c = colors[family[row.framework]]
        descriptive = row.scope in ("descriptive", "sensitivity")
        if pd.notna(row.lower):
            ax.hlines(y, row.lower, row.upper, color=c, linewidth=1.25,
                      linestyle="--" if row.scope == "sensitivity" else "-")
            ax.vlines([row.lower, row.upper], y-0.16, y+0.16, color=c, linewidth=0.8)
        ax.plot(row.mean_fr, y, marker=marker, markersize=3.5, color=c,
                markerfacecolor="white" if descriptive else c, markeredgewidth=1,
                linestyle="none", clip_on=False)
        ax.text(1.035, y, f"{row.mean_fr:.2f}", transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=9, color="#202020", clip_on=False)

    def panel(ax, profile):
        ax.set_title(titles[profile], fontsize=10, fontweight="bold", pad=12)
        ax.set_xlim(-4, 100)
        ax.set_ylim(7.6, -0.6)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.tick_params(axis="y", length=0, pad=4)
        ax.tick_params(axis="x", length=2.5, pad=2)
        ax.grid(axis="x", color="#c9c9c9", linestyle=":", linewidth=0.55)
        ax.set_axisbelow(True)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)

        if profile == "CartPole":
            d = fr[fr.profile.isin(["CartPole (MCTS)", "CartPole (Policy head)"])]
            names = [f for f in order if f in d.framework.values]
            ax.set_yticks([2*y+0.5 for y in range(len(names))], names)
            for y, fw in enumerate(names):
                for j, (controller, marker) in enumerate([
                    ("CartPole (MCTS)", "o"), ("CartPole (Policy head)", "^")
                ]):
                    row = next(d[(d.profile == controller) & (d.framework == fw)].itertuples(index=False))
                    draw_result(ax, row, 2*y+j, marker=marker)
                if y < len(names)-1:
                    ax.axhline(2*y+1.5, color="#dedede", linewidth=0.45)
        else:
            d = fr[fr.profile.eq(profile)].copy()
            if profile == "FrozenLake":
                d = d[d.framework.ne("GMBT")]
            d = d.set_index("framework").reindex([f for f in order if f in d.framework.values]).reset_index()
            ax.set_yticks(range(len(d)), d.framework)
            for y, row in enumerate(d.itertuples(index=False)):
                draw_result(ax, row, y)

        ax.text(1.035, 1.005, "FR (%)", transform=ax.transAxes, ha="left",
                va="bottom", fontsize=7.5, color="#404040", clip_on=False)
        if profile == "LunarLander":
            ax.text(0.5, 0.06, "Descriptive", transform=ax.transAxes, fontsize=8,
                    ha="center", color="#404040")

    def legend_items():
        items = [Line2D([0], [0], marker="o", color=c, linestyle="none",
                        markersize=5, label=name) for name, c in colors.items()]
        items += [
            Line2D([0], [0], marker="o", color="#333333", markerfacecolor="white",
                   linestyle="none", markersize=5, label="Descriptive or sensitivity estimate"),
            Line2D([0], [0], color="#333333", lw=1.2, linestyle="--",
                   label="Sensitivity interval (Pendulum)"),
            Line2D([0], [0], marker="o", color="#333333", linestyle="none",
                   markersize=5, label="CartPole: MCTS"),
            Line2D([0], [0], marker="^", color="#333333", linestyle="none",
                   markersize=5, label="CartPole: policy head"),
        ]
        return items

    fig, axes = plt.subplots(3, 2, figsize=(7.2, 6.8))
    fig.subplots_adjust(left=0.145, right=0.895, top=0.944, bottom=0.16,
                        hspace=0.46, wspace=0.90)
    for ax, profile in zip(axes.flat, profiles):
        panel(ax, profile)

    fig.supxlabel("Mean task failure rate (%)", y=0.118, fontsize=9)
    fig.legend(handles=legend_items(), loc="lower center", bbox_to_anchor=(0.5, 0.008),
               ncol=2, frameon=False, fontsize=8, handletextpad=0.5,
               columnspacing=1.2, labelspacing=0.4)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(output / f"Figure03_Failure_Rates.{ext}", dpi=600, facecolor="white")

    plt.close(fig)


def plot_budgets(results, output):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42, 'ps.fonttype': 42})

    order = ["QD-Testing", "STARLA", "Indago", "MDPFuzz", "GMBT", "CureFuzz", "MDPMorph", "NR-RL", "FS"]
    family = {
        "QD-Testing": "Fuzzing and search-based", "STARLA": "Fuzzing and search-based",
        "Indago": "Fuzzing and search-based", "MDPFuzz": "Policy fuzzing", "GMBT": "Policy fuzzing",
        "CureFuzz": "Policy fuzzing", "MDPMorph": "Mutation testing",
        "NR-RL": "Robustness / specification", "FS": "Robustness / specification"
    }
    colors = {"Fuzzing and search-based": "#426b9a", "Policy fuzzing": "#3b9972",
              "Mutation testing": "#8957a1", "Robustness / specification": "#bb6a26"}
    profiles = ["FrozenLake", "Connect-4", "LunarLander", "CartPole", "Crafter", "Pendulum"]
    titles = ["Dyna-Q / FrozenLake", "MuZero / Connect-4", "MuZero / LunarLander",
              "MuZero / CartPole", "DreamerV3 / Crafter", "PETS / Pendulum"]

    def panel(ax, profile, title):
        if profile == "CartPole":
            entries = [(p, f, f + " (" + short + ")")
                       for p, short in [("CartPole (MCTS)", "M"), ("CartPole (policy head)", "P")]
                       for f in order if f in results[results.profile.eq(p)].framework.values]
        else:
            entries = [(profile, f, f) for f in order if f in results[results.profile.eq(profile)].framework.values
                       and not (profile == "FrozenLake" and f == "GMBT")]
        ax.set_title(title, fontsize=10, fontweight='bold', pad=8)
        ax.set_yticks(range(len(entries)), [e[2] for e in entries], fontsize=8.2)
        ax.set_ylim(len(entries)-0.35, -0.65)
        ax.set_xlim(0, 500)
        ax.set_xticks([0, 100, 200, 300, 400, 500])
        ax.tick_params(axis='x', labelsize=7.8, length=2.5, pad=2)
        ax.tick_params(axis='y', length=0, pad=3)
        ax.grid(axis='x', linestyle=':', linewidth=.55, color='#c5c5c5')
        ax.set_axisbelow(True)
        for s in ('top', 'right', 'left'):
            ax.spines[s].set_visible(False)
        for y, (p, fw, _) in enumerate(entries):
            c = colors[family[fw]]
            d = results[(results.profile == p) & (results.framework == fw)]
            for budget, offset, marker, fill in [(300, -.15, 'o', 'white'), (500, .15, 's', c)]:
                v = d[d.budget.eq(budget)]
                xpos = 1.22 if budget == 300 else 1.64
                if v.empty:
                    ax.text(xpos, y, '–', transform=ax.get_yaxis_transform(), ha='center', va='center', fontsize=7.4)
                    continue
                r = v.iloc[0]
                ax.hlines(y+offset, 0, r.mean_failures, color=c, linewidth=.9, alpha=.55 if budget==300 else .9)
                ax.plot(r.mean_failures, y+offset, marker=marker, color=c, markerfacecolor=fill if r.runs==10 else 'white',
                        markersize=3.8, linestyle='none', clip_on=False)
                label = f'{r.mean_failures:.1f} / {r.mean_fr:.1f}' + (f' ({int(r.runs)})' if r.runs!=10 else '')
                ax.text(xpos, y, label, transform=ax.get_yaxis_transform(), ha='center', va='center', fontsize=7.4, clip_on=False)
        ax.text(1.43, 1.10, 'Failures / FR (%)', transform=ax.transAxes, ha='center', va='bottom', fontsize=7.6)
        for xpos, label in [(1.22, '300'), (1.64, '500')]:
            ax.text(xpos, 1.015, label, transform=ax.transAxes, ha='center', va='bottom', fontsize=7.5)
        if profile=='CartPole':
            ax.axhline(3.5, color='#aaa', linewidth=.5)

    fig, axes = plt.subplots(3, 2, figsize=(9.2, 7.5))
    fig.subplots_adjust(left=.13, right=.775, top=.94, bottom=.135, hspace=.52, wspace=1.38)
    for ax, profile, title in zip(axes.flat, profiles, titles):
        panel(ax, profile, title)
    fig.supxlabel('Mean cumulative task failures', y=.092, fontsize=9)
    items = [Line2D([0],[0], marker='o', color='#333', markerfacecolor='white', linestyle='none', markersize=5, label='300 tests'),
             Line2D([0],[0], marker='s', color='#333', markerfacecolor='#333', linestyle='none', markersize=5, label='500 tests')]
    fig.legend(handles=items, loc='lower center', bbox_to_anchor=(.5,.045), ncol=2, frameon=False, fontsize=8)
    fig.text(.5, .021, 'M: MCTS; P: policy head. Parentheses show fewer than ten repetitions.', ha='center', fontsize=7.7)
    for ext in ('pdf','png','svg'):
        fig.savefig(output / f'Figure04_Discovery_Budgets.{ext}', dpi=600, facecolor='white')

    plt.close(fig)


def plot_positions(df, output):
    profiles = ["Taxi", "FrozenLake", "Connect-4", "LunarLander",
                "CartPole (MCTS)", "CartPole (policy head)", "Crafter", "Pendulum"]
    frameworks = ["QD-Testing", "STARLA", "Indago", "MDPFuzz", "GMBT",
                  "CureFuzz", "MDPMorph", "NR-RL", "FS"]


    from matplotlib.patches import Rectangle

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "DejaVu Serif"],
        "font.size": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600
    })

    fig, ax = plt.subplots(figsize=(9.55, 4.45))
    fig.subplots_adjust(left=.139, right=.990, top=.805, bottom=.165)
    fig.patch.set_facecolor("white")

    cmap = LinearSegmentedColormap.from_list(
        "relative_position", ["#F1ECEF", "#D8CED6", "#B6BFC5", "#8C9FA8", "#637B86"]
    )
    missing = "#F8F8F6"
    unranked = "#E1D6C3"
    values = df.set_index(["framework", "profile"])

    x = np.arange(len(profiles))
    y = np.arange(len(frameworks))

    for i, framework in enumerate(frameworks):
        for j, profile in enumerate(profiles):
            xx, yy = x[j], y[i]
            key = (framework, profile)
            if key not in values.index:
                face = missing
                line1, line2 = "", ""
                ink, subink = "#92999E", "#92999E"
            else:
                row = values.loc[key]
                line1 = f"{row.mean_fr:.2f}%"
                if row.status == "ranked":
                    score = 1 - (row["rank"] - 1) / (row["ranked_frameworks"] - 1)
                    face = cmap(score)
                    line2 = f'{int(row["rank"])}/{int(row["ranked_frameworks"])}'
                    rgb = np.asarray(face[:3])
                    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
                    light = np.dot(linear, [.2126, .7152, .0722])
                    ink = "white" if light < .205 else "#18252D"
                    subink = ink
                else:
                    face = unranked
                    line2 = "Tie" if row.status == "tie" else "FR only"
                    ink, subink = "#594A39", "#6B5B47"

            ax.add_patch(Rectangle((xx, yy), 1, 1, linewidth=.55,
                                   edgecolor="#D9D9D7", facecolor=face))
            if line1:
                ax.text(xx + .5, yy + .32, line1, ha="center", va="center",
                        color=ink, fontsize=11.1, fontweight="semibold")
                ax.text(xx + .5, yy + .73, line2, ha="center", va="center",
                        color=subink, fontsize=9.9)

    ax.set_xlim(0, x[-1] + 1)
    ax.set_ylim(y[-1] + 1, 0)
    ax.set_xticks([])
    ax.set_yticks(y + .5)
    ax.set_yticklabels(frameworks, fontsize=11.5, color="#252D32")
    ax.tick_params(axis="y", length=0, pad=7)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(.55)
        spine.set_color("#BFC4C6")
    for j in [2, 6, 7]:
        ax.axvline(j, color="#A6AFB4", linewidth=.9)

    task_labels = ["Taxi", "FrozenLake", "Connect-4", "LunarLander",
                   "CartPole\n(MCTS)", "CartPole\n(policy head)", "Crafter", "Pendulum"]
    for xx, label in zip(x, task_labels):
        ax.text(xx + .5, -.47, label, ha="center", va="center",
                fontsize=11.2, color="#252D32", clip_on=False, linespacing=1.1)
    for start, end, name in [(0, 2, "Dyna-Q"), (2, 6, "MuZero"),
                             (6, 7, "DreamerV3"), (7, 8, "PETS")]:
        left, right = x[start] + .035, x[end - 1] + .965
        ax.text((left + right) / 2, -1.47, name, ha="center", va="center",
                fontweight="semibold", fontsize=12.4, color="#293A45", clip_on=False)
        ax.plot([left, right], [-.96, -.96], color="#B9C3C9", lw=.75, clip_on=False)

    # Compact legend; the fill encodes relative position, not absolute FR.
    cax = fig.add_axes([.139, .078, .405, .025])
    gradient = cax.imshow(np.linspace(0, 1, 512)[None, :], aspect="auto",
                           cmap=cmap, extent=(0, 1, 0, 1))
    cax.set_axis_off()
    fig.text(.139, .122, "Relative position within configuration", ha="left",
             fontsize=11, color="#252D32")
    fig.text(.139, .046, "Lowest FR", ha="left", fontsize=10.1, color="#465058")
    fig.text(.544, .046, "Highest FR", ha="right", fontsize=10.1, color="#465058")

    for top, color, label in [(.112, unranked, "FR shown, no rank"),
                               (.065, missing, "No common FR")]:
        fig.patches.append(Rectangle((.655, top - .016), .028, .028,
                           transform=fig.transFigure,
                           facecolor=color, edgecolor="#DDDCD8" if color == missing else "none", linewidth=.45))
        fig.text(.694, top - .002, label, ha="left", va="center",
                 fontsize=11, color="#3B4145")

    fig.savefig(output / "Figure05_Framework_Positions.pdf", bbox_inches="tight", pad_inches=.08)
    fig.savefig(output / "Figure05_Framework_Positions.png", dpi=600, bbox_inches="tight", pad_inches=.08)


    plt.close(fig)


def plot_costs(cartpole, crafter, output):
    mpl.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Liberation Serif', 'DejaVu Serif'],
        'font.size': 11,
        'axes.labelsize': 11.5,
        'axes.titlesize': 12.5,
        'xtick.labelsize': 10,
        'ytick.labelsize': 11,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'axes.edgecolor': '#a6a6a6',
        'axes.labelcolor': '#303030',
        'text.color': '#303030',
        'xtick.color': '#4a4a4a',
        'ytick.color': '#303030'
    })

    cartpole['controller'] = cartpole['controller'].replace({'historical_head': 'Policy head'})
    cartpole['seconds_per_episode'] = cartpole.recorded_execution_seconds / cartpole.valid_common_episodes
    frameworks = ['QD-Testing', 'MDPFuzz', 'GMBT', 'CureFuzz']
    cost = cartpole.groupby(['framework', 'controller']).seconds_per_episode.agg(
        median='median', Q1=lambda x: x.quantile(.25), Q3=lambda x: x.quantile(.75))
    cost['n'] = cartpole.groupby(['framework', 'controller']).size()
    ratio = cost['median'].unstack()['MCTS'] / cost['median'].unstack()['Policy head']

    crafter_order = ['QD-Testing', 'NR-RL', 'MDPFuzz', 'GMBT', 'CureFuzz', 'MDPMorph']
    parts = ['execution', 'tester_work', 'saving']
    crafter_cost = crafter.groupby('framework')[parts].mean().loc[crafter_order]
    crafter_cost['total'] = crafter_cost.sum(axis=1)
    crafter_cost['saving_pct'] = 100 * crafter_cost.saving / crafter_cost.total

    eligible = cartpole.loc[~cartpole.active_timing_gap].copy()
    eligible['failures_per_minute'] = 60 * eligible.common_failures / eligible.recorded_active_seconds_lower_bound
    efficiency = eligible.groupby(['framework', 'controller']).failures_per_minute.agg(
        n='size', median='median', Q1=lambda x: x.quantile(.25), Q3=lambda x: x.quantile(.75))

    slate = '#637b86'
    sand = '#c5b69a'
    mauve = '#aa98a6'
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(7.6, 7.15), gridspec_kw={'height_ratios':[1, 1.15]})
    fig.subplots_adjust(left=.19, right=.97, top=.84, bottom=.10, hspace=.67)

    for a in (ax, bx):
        a.spines[['top', 'right', 'left']].set_visible(False)
        a.tick_params(axis='y', length=0, pad=6)
        a.xaxis.grid(True, color='#e3e3e3', linewidth=.65)
        a.set_axisbelow(True)

    ys = np.arange(len(frameworks))
    for offset, controller, color in [(-.19,'MCTS',slate),(.19,'Policy head',sand)]:
        for y, f in zip(ys, frameworks):
            m, q1, q3 = cost.loc[(f,controller),['median','Q1','Q3']]
            ax.barh(y+offset, m, height=.28, color=color, edgecolor='none', zorder=3)
            ax.errorbar(m, y+offset, xerr=[[m-q1],[q3-m]], color='#444444', fmt='none',
                        lw=.8, capsize=2.2, zorder=4)
            ax.text(q3+.22, y+offset, f'{m:.2f}', ha='left', va='center', fontsize=10.5)
    ax.set_yticks(ys, frameworks)
    ax.set_ylim(len(ys)-.45,-.55)
    ax.set_xlim(0, 18.4)
    ax.set_xticks([0,4,8,12,16])
    ax.set_xlabel('Execution time per episode (s)', labelpad=7)
    ax.set_title('(a) MuZero / CartPole', loc='left', y=1.14, pad=1, fontweight='bold')
    ax.legend(handles=[Patch(facecolor=slate,label='MCTS'), Patch(facecolor=sand,label='Policy head')],
              loc='lower left', bbox_to_anchor=(0,1.02), ncol=2, frameon=False,
              handlelength=1.1, columnspacing=1.5, borderaxespad=0, fontsize=10.5)

    ys = np.arange(len(crafter_order))
    left = np.zeros(len(ys))
    for col, color in zip(parts,[slate,sand,mauve]):
        vals = crafter_cost[col].to_numpy()
        bx.barh(ys, vals, left=left, height=.58, color=color, edgecolor='white', linewidth=.35, zorder=3)
        for y, x, v in zip(ys,left,vals):
            if v >= 320:
                bx.text(x+v/2, y, f'{v:,.0f}', ha='center', va='center', fontsize=10,
                        color='white' if col=='execution' else '#292929')
        left += vals
    for y,total in zip(ys,crafter_cost.total):
        bx.text(total+75,y,f'{total:,.0f}',va='center',ha='left',fontsize=10.5)
    bx.set_yticks(ys,crafter_order)
    bx.set_ylim(len(ys)-.45,-.55)
    bx.set_xlim(0, 5400)
    bx.set_xticks([0,1000,2000,3000,4000,5000])
    bx.xaxis.set_major_formatter(mpl.ticker.StrMethodFormatter('{x:,.0f}'))
    bx.set_xlabel('Recorded time per tester run (s)', labelpad=7)
    bx.set_title('(b) DreamerV3 / Crafter', loc='left', y=1.14, pad=1, fontweight='bold')
    bx.legend(handles=[Patch(facecolor=slate,label='Agent execution'),Patch(facecolor=sand,label='Tester work'),
                       Patch(facecolor=mauve,label='Saving results')],
              loc='lower left', bbox_to_anchor=(0,1.02), ncol=3, frameon=False,
              handlelength=.9, columnspacing=.8, borderaxespad=0, fontsize=10)

    fig.savefig(output / 'Figure06_Computational_Cost.pdf', bbox_inches='tight', pad_inches=.12)
    fig.savefig(output / 'Figure06_Computational_Cost.png', dpi=600, bbox_inches='tight', pad_inches=.12)
    plt.close(fig)

    cost.assign(ratio=cost.index.get_level_values('framework').map(ratio)).to_csv(output / 'figure06_cartpole_summary.csv')
    crafter_cost.to_csv(output / 'figure06_crafter_summary.csv')
    efficiency.to_csv(output / 'table06_cartpole_failures_per_minute.csv')


def plot_faults(data, output):
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Rectangle
    import numpy as np

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "DejaVu Serif"],
        "font.size": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42
    })

    cmap = LinearSegmentedColormap.from_list("slate", [
        "#f7f4ec", "#d9e2e3", "#9aafb6", "#587985", "#294c5c"
    ])
    norm = Normalize(0, 100)
    fault_labels = {
        "Repeated successor": "Repeated\nsuccessor",
        "Reward sign": "Reward\nsign",
        "Premature terminal": "Premature\nterminal",
        "Minimum successor value": "Minimum\nsuccessor value",
        "Successor": "Successor\nstate",
        "Reward": "Stored\nreward",
        "Termination": "Terminal\nflag",
        "Minimum": "Minimum\nsuccessor value",
        "Latent action shift": "Latent\naction shift",
        "Player sign in backup": "Player sign\nin backup",
        "Latent dynamics scaling": "Latent dynamics\nscaling",
        "Zero planning discount": "Zero planning\ndiscount",
        "Value sign": "Value sign\n(general)",
        "Value sign (general diagnostic)": "Value sign\n(general)",
        "Dynamics action swap": "Dynamics\naction swap",
        "Recurrent memory scaling": "Recurrent\nmemory scaling",
        "Posterior category rotation": "Posterior\ncategory rotation",
        "Dynamics increment scaling": "Dynamics increment\nscaling",
        "Fixed ensemble member": "Fixed ensemble\nmember",
        "Reversed elite ordering": "Reversed elite\nordering"
    }
    frameworks = data.framework.drop_duplicates().tolist()
    tasks = data.task.drop_duplicates().tolist()
    panels = []
    for task in tasks:
        group = data[data.task == task]
        valid = group[group.status == "available"]
        methods = [f for f in frameworks if f in valid.framework.values]
        changes = group[group.change.isin(valid.change)][
            ["change", "intervention"]
        ].drop_duplicates()
        panels.append((group, methods, changes))

    W = 8.5
    cell_h = .195
    row_counts = [max(len(p[1]) for p in panels[i:i+2])
                  for i in range(0, len(panels), 2)]
    row_heights = [.66 + n*cell_h for n in row_counts]
    H = sum(row_heights) + .13
    fig = plt.figure(figsize=(W, H), facecolor="white")

    count = missing = 0
    for k, (group, methods, changes) in enumerate(panels):
        r, c = divmod(k, 2)
        left = .15 + c*4.23
        top = H - .08 - sum(row_heights[:r])
        task = group.task.iloc[0]
        architecture = group.architecture.iloc[0]
        title = f"({chr(97+k)}) {architecture} / {task}"
        if task == "CartPole":
            title += " (MCTS)"
        fig.text((left+1.92)/W, top/H, title, ha="center",
                 va="top", fontsize=10.3)
        grid_left = left + .82
        grid_width = 3.05
        grid_top = top - .50
        grid_height = len(methods)*cell_h
        ax = fig.add_axes([grid_left/W, (grid_top-grid_height)/H,
                           grid_width/W, grid_height/H])
        labels = []
        for j, (change, intervention) in enumerate(changes.itertuples(index=False, name=None)):
            label = fault_labels[change]
            if intervention == "broad planning change":
                label += "*"
            labels.append(label)
            for i, framework in enumerate(methods):
                rec = group[(group.change == change) & (group.framework == framework)].iloc[0]
                if rec.status == "available":
                    v = float(rec.mean_new_fr)
                    color = cmap(norm(v))
                    value = f"{v:.2f}".rstrip("0").rstrip(".")
                    ink = "#172c38" if v < 58 else "white"
                    count += 1
                else:
                    assert rec.status == "unavailable"
                    color, value, ink = "#d3d4d6", "NA", "#555b63"
                    missing += 1
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor=color,
                                       edgecolor="white", linewidth=.5))
                ax.text(j+.5, i+.5, value, ha="center", va="center",
                        fontsize=8.8, color=ink)
        ax.set_xlim(0, len(changes))
        ax.set_ylim(len(methods), 0)
        ax.set_xticks(np.arange(len(changes))+.5, labels)
        ax.set_yticks(np.arange(len(methods))+.5, methods)
        ax.xaxis.tick_top()
        ax.tick_params(axis="x", length=0, pad=3, labelsize=8.6)
        ax.tick_params(axis="y", length=0, pad=4, labelsize=9)
        for spine in ax.spines.values():
            spine.set_visible(False)

    assert count == int((data.status == "available").sum())
    assert missing == int(((data.task == "CartPole") & (data.status == "unavailable")).sum())

    legend_top = H - .08 - sum(row_heights[:3])
    cax = fig.add_axes([5.10/W, (legend_top-.70)/H, 2.8/W, .115/H])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
                     cax=cax, orientation="horizontal", ticks=[0,25,50,75,100])
    cb.ax.tick_params(labelsize=8.8, length=2)
    cb.outline.set_linewidth(.4)
    cax.set_title("Mean new task failure rate (%)", fontsize=9.4, pad=5)
    fig.patches.append(Rectangle((5.10/W, (legend_top-1.22)/H), .15/W, .13/H,
                                 transform=fig.transFigure, facecolor="#d3d4d6",
                                 edgecolor="none"))
    fig.text(5.33/W, (legend_top-1.155)/H, "NA: no matched rate", fontsize=8.8, va="center")
    fig.text(5.10/W, (legend_top-1.43)/H, "* Broad planning change", fontsize=8.8, va="center")
    fig.savefig(output / "Figure07_Fault_Exposure.pdf", dpi=600, bbox_inches="tight", pad_inches=.06)
    fig.savefig(output / "Figure07_Fault_Exposure.png", dpi=600, bbox_inches="tight", pad_inches=.06)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--analysis-dir',type=Path)
    args = parser.parse_args()
    print(json.dumps(reproduce(**vars(args)),indent=2))
