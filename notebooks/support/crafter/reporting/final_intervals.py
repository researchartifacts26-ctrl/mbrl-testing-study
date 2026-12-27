"""Crafter failure-label, symptom and matched intervals from saved CSVs."""

import argparse
import ast
from collections import defaultdict
import csv
from fractions import Fraction
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

sys.dont_write_bytecode = True


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def read(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def write(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(repo, publication, output):
    repo, publication, output = repo.resolve(), publication.resolve(), output.resolve()
    if publication == repo or publication.is_relative_to(repo / 'notebooks/support'):
        raise ValueError('Use freshly regenerated publication outputs, not saved reference tables.')
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Use a new or empty output directory.')
    if output == publication or publication.is_relative_to(output) or output.is_relative_to(publication):
        raise ValueError('Keep interval outputs separate from original publication tables.')
    support = repo / 'notebooks/support/crafter'
    paths = {'helper': support / 'source/crafter_revision/analysis.py',
             'reducer': support / 'reporting/source/build_crafter_tables.py',
             'reader': support / 'reporting/csv_io.py',
             'schema': repo / 'results/Crafter/schema.json',
             'provenance': repo / 'results/Crafter/provenance.json',
             'protocol': repo / 'supplementary/Online_Resource_1_Experimental_Settings.pdf'}
    pins = {'helper': 'c10bdf81695ea32428bc126a2c6f6ab69dffbe5586fee8190e7f6ce85174337d',
            'protocol': '7fb607c60bc8988c315ff87dce921d9729a0185142138c561996c27785d171cc'}
    hashes = {name: sha(path) for name, path in paths.items()}
    for name, expected in pins.items():
        if hashes[name] != expected:
            raise ValueError('Original source changed: ' + name)
    provenance = json.loads(paths['provenance'].read_text())
    assert hashes['schema'] == provenance['schema_sha256']
    original = module('crafter_original_table_reducer', paths['reducer'])
    reader = module('crafter_original_csv_reader', paths['reader']).Reader(repo / 'results/Crafter')
    cfg = reader.json('metadata/effective_config.json')
    assert cfg['episode']['max_steps'] == 250 and cfg['native_learning']['allow_new_learning'] is False
    repetitions = cfg['repetitions']
    tree = ast.parse(paths['helper'].read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'bootstrap_mean']
    assert len(functions) == 1
    namespace = {'np': np}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(paths['helper']), 'exec'), namespace)
    bootstrap = namespace['bootstrap_mean']
    names = ['S17_observed_types_by_run.csv', 'S4_discovery_selected_pairs.csv',
             'common_by_run.csv', 'S3_common_outcomes.csv']
    tables = {name: publication / 'tables/tables' / name for name in names}
    records = {name: read(path) for name, path in tables.items()}
    table_hashes = {name: sha(path) for name, path in tables.items()}
    clean = [r for r in records['common_by_run.csv'] if r['condition'] == 'clean'
             and r['framework'] in original.COMMON]
    clean.sort(key=lambda r: (r['framework'], int(r['tester_rep']), r['run_id']))
    labels = [r for r in records['S17_observed_types_by_run.csv'] if r['condition'] == 'clean'
              and r['framework'] in original.COMMON and r['family'] in ('primary_failure', 'symptom_episodes')]
    index = {(r['run_id'], r['family'], r['label']): r for r in labels}
    assert len(index) == len(labels)
    families = {family: sorted({r['label'] for r in labels if r['family'] == family})
                for family in ('primary_failure', 'symptom_episodes')}
    groups, run_inputs, unavailable, excluded = defaultdict(list), [], [], []
    evidence = []
    for row in clean:
        summary = reader.json(row['source_ref'])
        denominator = int(row['eligible'])
        assert original.truth(row['complete_protocol_cohort']) is True
        assert summary['policy_horizon'] == 250 and denominator == summary['common_eligible_episodes'] > 0
        assert summary['common_failure_evidence_missing_records'] == 0
        assert summary['common_failure_evidence_available_records'] == denominator
        assert summary['run_id'] == row['run_id'] and summary['tester_rep'] == int(row['tester_rep'])
        evidence.append({'source': row['source_ref'], 'sha256': reader.files[row['source_ref']]['source_sha256'],
                         'eligible': denominator, 'complete_common_evidence': True})
        for family, table, field in [('primary_failure', 'R87', 'primary_failure_type_counts'),
                                      ('symptom_episodes', 'R88', 'symptom_episode_counts')]:
            for label in families[family]:
                saved = index.get((row['run_id'], family, label))
                if saved is None:
                    assert family == 'primary_failure' and label not in summary[field]
                    count, basis = 0, 'sparse_primary_counter_with_complete_common_evidence'
                else:
                    count, basis = int(saved['count']), saved['count_basis']
                    assert int(saved['common_eligible_episodes']) == denominator
                    if label in summary[field]:
                        assert count == summary[field][label]
                    else:
                        assert family == 'symptom_episodes' and count == 0
                        assert basis == 'complete_common_evidence_and_explicit_zero_precursor_events'
                        assert summary['precursor_event_counts'][label] == 0
                assert 0 <= count <= denominator
                item = {'table': table, 'framework': row['framework'], 'condition': 'clean', 'label': label,
                        'tester_rep': int(row['tester_rep']), 'run_id': row['run_id'], 'count': count,
                        'denominator': denominator, 'inherited': None, 'count_basis': basis,
                        'source_ref': row['source_ref'], 'scope': 'all eligible H250 policy episodes'}
                groups[table, row['framework'], 'clean', label].append(item)
    pairs = records['S4_discovery_selected_pairs.csv']
    matched = defaultdict(list)
    for row in pairs:
        valid = (original.truth(row['replay_verified']) is True
                 and original.truth(row['induced_failure']) is not None
                 and original.truth(row['inherited_failure']) is not None)
        if valid:
            assert row['classification'] not in ('unresolved', 'unresolved_composite_intervention')
            matched[row['framework'], row['condition'], int(row['tester_rep'])].append(row)
        else:
            excluded.append({key: row[key] for key in ['pair_id', 'framework', 'condition', 'tester_rep',
                            'classification', 'replay_verified', 'induced_failure', 'inherited_failure',
                            'reason', 'causal_scope', 'source_ref']})
    for (fw, condition, rep), rows in sorted(matched.items()):
        source_runs = {row['source_run_id'] for row in rows}
        assert len(source_runs) == 1 and len({r['pair_id'] for r in rows}) == len(rows)
        count = sum(original.truth(r['induced_failure']) is True for r in rows)
        old = sum(original.truth(r['inherited_failure']) is True for r in rows)
        groups['R111', fw, condition, 'new_failure'].append({
            'table': 'R111', 'framework': fw, 'condition': condition, 'label': 'new_failure',
            'tester_rep': rep, 'run_id': next(iter(source_runs)), 'count': count, 'denominator': len(rows),
            'inherited': old, 'count_basis': 'verified_discovery_selected_pairs_with_known_outcomes',
            'source_ref': ';'.join(sorted({r['source_ref'] for r in rows})),
            'scope': 'conditional DLBT safety suffix' if fw == 'DLBT' else 'discovery-selected matched subset'})
    summaries = defaultdict(list)
    calls = []
    for (table, fw, condition, label), rows in sorted(groups.items()):
        rows.sort(key=lambda r: (r['tester_rep'], r['run_id']))
        reps = [r['tester_rep'] for r in rows]
        assert len(set(reps)) == len(reps)
        values = [Fraction(r['count'], r['denominator']) for r in rows]
        complete = reps == repetitions
        constant = len(set(values)) == 1
        mean = float(sum(values) / len(values)) * 100
        low = high = None
        status = 'descriptive_partial_runs' if not complete else 'descriptive_constant' if constant else 'run_level_interval'
        if complete and not constant:
            call_values = [float(value) for value in values]
            result = bootstrap(call_values, seed=20261222, resamples=10000)
            low, high = result['ci_low'] * 100, result['ci_high'] * 100
            assert abs(result['mean'] * 100 - mean) <= 1e-10
            calls.append({'table': table, 'framework': fw, 'condition': condition, 'label': label,
                          'tester_repetitions': reps, 'values': call_values, 'seed': 20261222, 'resamples': 10000})
        count = sum(r['count'] for r in rows)
        denominator = sum(r['denominator'] for r in rows)
        summary = {'table': table, 'framework': fw, 'condition': condition, 'label': label,
                   'runs': len(rows), 'count': count, 'eligible_denominator': denominator,
                   'existing_failures': sum(r['inherited'] for r in rows) if table == 'R111' else None,
                   'pooled_rate_percent': float(Fraction(count, denominator)) * 100,
                   'mean_rate_percent': mean, 'min_rate_percent': float(min(values)) * 100,
                   'max_rate_percent': float(max(values)) * 100, 'ci_low_percent': low, 'ci_high_percent': high,
                   'interval_status': status, 'scope': rows[0]['scope']}
        summaries[table].append(summary)
        for row, value in zip(rows, values):
            run_inputs.append({**row, 'fraction': str(value), 'rate_percent': float(value) * 100})
    for row in records['S3_common_outcomes.csv']:
        if row['condition'] == 'clean' and row['framework'] not in original.COMMON:
            unavailable.append({'table': 'R87/R88', 'framework': row['framework'], 'condition': 'clean',
                                'status': 'outside_balanced_common_scope', 'recorded_statuses': row['status_counts'],
                                'scope': row['scope'], 'reason': row['na_reason'], 'rate': None, 'ci': None})
    for fw in original.FRAMEWORKS:
        for condition in ['rssm_memory_scale', 'rssm_posterior_permute']:
            if ('R111', fw, condition, 'new_failure') not in groups:
                rejected = [r for r in excluded if r['framework'] == fw and r['condition'] == condition]
                unavailable.append({'table': 'R111', 'framework': fw, 'condition': condition,
                    'status': 'no_eligible_verified_matched_group',
                    'recorded_statuses': ';'.join(sorted({r['classification'] for r in rejected})),
                    'scope': 'saved discovery-selected panels',
                    'reason': 'No verified pairs with both outcomes known; absent or excluded panel remains unavailable',
                    'rate': None, 'ci': None})
    output.mkdir(parents=True, exist_ok=True)
    for table, rows in summaries.items():
        write(output / (table + '.csv'), rows)
    write(output / 'run_inputs.csv', run_inputs)
    write(output / 'unavailable_records.csv', unavailable)
    write(output / 'excluded_pairs.csv', excluded, ['pair_id', 'framework', 'condition', 'tester_rep',
          'classification', 'replay_verified', 'induced_failure', 'inherited_failure', 'reason', 'causal_scope', 'source_ref'])
    receipt = {'status': 'calculated_from_saved_CSVs_and_original_reducers',
               'groups': {table: len(rows) for table, rows in summaries.items()}, 'run_input_rows': len(run_inputs),
               'interval_pairs': len(calls), 'constant_descriptive_groups': sum(r['interval_status'] == 'descriptive_constant' for rows in summaries.values() for r in rows),
               'partial_descriptive_groups': sum(r['interval_status'] == 'descriptive_partial_runs' for rows in summaries.values() for r in rows),
               'excluded_pairs': len(excluded), 'unavailable_scope_records': len(unavailable),
               'seed': 20261222, 'resamples': 10000, 'percentiles': [0.025, 0.975], 'quantile_method': 'linear',
               'run_order': 'numeric tester_rep, then run_id', 'historical_caller_retrieved': False,
               'historical_prior_plan_available': 'hash only; current invocation follows final protocol p.21 and unchanged helper',
               'publication_values_used_as_inputs': False, 'rl_experiments_run': False,
               'fixed_H250': True, 'native_learning_allowed': False,
               'input_tables': {name: {'path': str(path), 'sha256': table_hashes[name]} for name, path in tables.items()},
               'original_sources': {name: {'path': str(path.relative_to(repo)), 'sha256': hashes[name]} for name, path in paths.items()},
               'verified_CSV_shards': {name: reader.schema['shards'][name] for name in sorted(reader.verified)},
               'complete_clean_evidence': evidence,
               'output_hashes': {path.name: sha(path) for path in sorted(output.glob('*.csv'))}}
    assert all(sha(path) == hashes[name] for name, path in paths.items())
    assert all(sha(path) == table_hashes[name] for name, path in tables.items())
    (output / 'bootstrap_calls.json').write_text(json.dumps(calls, indent=2) + '\n')
    (output / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--publication-output', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    receipt = run(args.repo, args.publication_output, args.output)
    print(json.dumps({key: receipt[key] for key in ['status', 'groups', 'interval_pairs', 'constant_descriptive_groups',
                                                  'partial_descriptive_groups', 'excluded_pairs']}))


if __name__ == '__main__':
    main()
