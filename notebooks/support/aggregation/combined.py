"""Reproduce Online Resource 2 Table R55 from configuration analyses."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


FILES = {
    'FrozenLake': 'tables/framework_by_task.csv',
    'Connect4': 'tables/current_descriptive_statistics.csv',
    'Cartpole': 'machine_readable/common/common_failure_rates.csv',
    'LunarLander': 'numerical/run_metrics.csv',
    'Crafter': 'tables/tables/S3_common_outcomes.csv',
    'Pendulum': 'full_precision/framework_condition_summary.csv',
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def means(configuration, frame):
    selected = frame[frame.condition.eq('clean')].copy()
    if configuration == 'FrozenLake':
        selected = selected[selected.framework.isin(['QD-Testing', 'Indago', 'MDPFuzz', 'GMBT', 'CureFuzz'])]
        result = selected[['framework', 'runs_with_common_endpoint', 'task_failure_rate_mean']].rename(
            columns={'runs_with_common_endpoint': 'runs', 'task_failure_rate_mean': 'mean_fr'})
        scope = 'Clean common task outcomes; GMBT is descriptive and is not treated as an eligible inferential comparator.'
    elif configuration == 'Connect4':
        selected = selected[selected.endpoint.eq('failure_rate') & selected['n'].gt(0)]
        result = selected[['framework', 'n', 'mean']].rename(columns={'n': 'runs', 'mean': 'mean_fr'})
        scope = 'Current corrected cohorts; all observed clean tester runs.'
    elif configuration == 'Cartpole':
        selected = selected[selected.controller.eq('declared_mcts25') & selected.metric.eq('fr') & selected['n'].gt(0)]
        result = selected[['framework', 'n', 'mean']].rename(columns={'n': 'runs', 'mean': 'mean_fr'})
        scope = 'Declared MCTS25 controller; policy-head results remain separate.'
    elif configuration == 'LunarLander':
        selected = selected[selected.common_endpoint_family.eq('complete_reset_episode_discovery')
                            & selected.common_eligible_episodes.gt(0) & selected.failure_rate.notna()]
        if selected.duplicated(['framework', 'tester_rep']).any():
            raise ValueError('Repeated LunarLander analysis unit')
        fractions = selected.task_failures / selected.common_eligible_episodes
        if not np.allclose(fractions, selected.failure_rate, rtol=0, atol=1e-12):
            raise ValueError('LunarLander run fractions differ from their actual denominators')
        result = selected.groupby('framework', as_index=False).agg(
            runs=('tester_rep', 'size'), mean_fr=('failure_rate', 'mean'))
        scope = 'All observed clean run fractions; complete-run and head-complete sensitivities remain separate.'
    elif configuration == 'Crafter':
        selected = selected[selected.balanced_common_cohort.eq(True)]
        result = selected[['framework', 'runs_with_common_endpoint', 'common_failure_rate_mean_percent']].rename(
            columns={'runs_with_common_endpoint': 'runs', 'common_failure_rate_mean_percent': 'mean_fr'})
        result['mean_fr'] = result.mean_fr / 100
        scope = 'Balanced full-horizon H250 common endpoint; native roles remain separate.'
    elif configuration == 'Pendulum':
        selected = selected[selected.stage.eq('testing') & selected.execution_variant.eq('original_AB')
                            & selected.comparison_candidate_runs.gt(0)]
        result = selected[['framework', 'comparison_candidate_runs', 'mean_run_failure_rate']].rename(
            columns={'comparison_candidate_runs': 'runs', 'mean_run_failure_rate': 'mean_fr'})
        scope = 'All observed A/B common runs; source/hardware inference remains separate.'
    else:
        raise ValueError(configuration)
    if result.empty or result.framework.duplicated().any():
        raise ValueError('Missing or repeated configuration/framework mean: ' + configuration)
    if not result['mean_fr'].between(0, 1).all() or not result.runs.gt(0).all():
        raise ValueError('Undefined or invalid common result: ' + configuration)
    result.insert(0, 'configuration', configuration)
    result['mean_fr_pct'] = result['mean_fr'] * 100
    result['scope'] = scope
    return result


def reproduce(analysis_dir, output_dir):
    analysis, output = Path(analysis_dir).resolve(), Path(output_dir).resolve()
    support = Path(__file__).resolve().parent
    if output == analysis or output == support or support.is_relative_to(output) or output.is_relative_to(support):
        raise ValueError('Use a separate new output directory')
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Use a new or empty output directory')
    provenance = json.loads((support / 'combined_provenance.json').read_text())
    reference = support / 'reference/variation.csv'
    if sha(reference) != provenance['reference_sha256']:
        raise ValueError('The saved comparison target changed')
    frames, receipts = [], []
    for configuration, relative in FILES.items():
        folder = analysis / configuration / 'publication'
        if output == folder or output.is_relative_to(folder) or folder.is_relative_to(output):
            raise ValueError('Output overlaps a configuration result directory')
        validation = json.loads((folder / 'validation.json').read_text())
        if validation['status'] not in {'matched_saved_outputs', 'matched_saved_reporting_outputs',
                                        'matched_numeric_outputs_image_bytes_differ',
                                        'matched_saved_csv_recalculations',
                                        'matched_saved_csv_recalculations_with_final_alignment_limit'}:
            raise ValueError('Configuration calculation was not verified: ' + configuration)
        path = folder / relative
        frames.append(means(configuration, pd.read_csv(path)))
        receipts.append({'configuration': configuration, 'source': str(path.relative_to(analysis)),
                         'sha256': sha(path), 'calculation_status': validation['status']})
    clean = pd.concat(frames, ignore_index=True)
    rows, precision = [], []
    for framework, group in clean.groupby('framework', sort=True):
        if len(group) < 2:
            continue
        low, high = group.mean_fr_pct.min(), group.mean_fr_pct.max()
        labels = lambda value: ', '.join(sorted(group.loc[group.mean_fr_pct.eq(value), 'configuration'].replace(
            {'Connect4': 'Connect-4', 'Cartpole': 'CartPole'})))
        rows.append({'framework': framework, 'configurations': str(len(group)),
                     'lowest_mean_fr_pct': f'{low:.2f} ({labels(low)})',
                     'highest_mean_fr_pct': f'{high:.2f} ({labels(high)})'})
        precision.append({'framework': framework, 'configurations': len(group),
                          'lowest_mean_fr_pct': low, 'lowest_configurations': labels(low),
                          'highest_mean_fr_pct': high, 'highest_configurations': labels(high)})
    actual = pd.DataFrame(rows).sort_values('framework').reset_index(drop=True)
    target = pd.read_csv(reference, dtype=str, keep_default_na=False).sort_values('framework').reset_index(drop=True)
    if not actual.equals(target):
        raise ValueError('Recalculated variation table differs from final Online Resource 2 Table R55')
    output.mkdir(parents=True, exist_ok=True)
    clean.to_csv(output / 'clean_common_means.csv', index=False)
    actual.to_csv(output / 'variation.csv', index=False)
    pd.DataFrame(precision).to_csv(output / 'variation_full_precision.csv', index=False)
    pd.DataFrame(receipts).to_csv(output / 'variation_sources.csv', index=False)
    result = {'status': 'final_supplement_variation_table_reproduced',
              'available_configurations': len(frames), 'configuration_framework_means': len(clean),
              'publication_rows': len(actual), 'saved_display_values_equal': True,
              'scope': provenance['analysis_scope'], 'lunarlander_scope': provenance['lunarlander_scope'],
              'inference': provenance['inference'], 'reference_status': provenance['reference_status'],
              'new_experiments': False}
    (output / 'validation.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--analysis-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    print(json.dumps(reproduce(**vars(parser.parse_args())), indent=2))
