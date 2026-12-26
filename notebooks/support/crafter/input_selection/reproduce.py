"""Recalculate the saved Crafter input-ID overlap table from CSV."""

import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path

import pandas as pd

from checks import check_counts


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reproduce(data_dir, output_dir):
    data, output = Path(data_dir).resolve(), Path(output_dir).resolve()
    support = Path(__file__).resolve().parent
    if any(output == p or output.is_relative_to(p) or p.is_relative_to(output) for p in (data, support)):
        raise ValueError('Output must be separate from saved inputs and source')
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Use a new or empty output directory')
    provenance = json.loads((support / 'provenance.json').read_text())
    for name, expected in provenance['source_hashes'].items():
        if sha(support / name) != expected:
            raise ValueError('Original identity source differs: ' + name)
    text = (support / 'checks.py').read_text()
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == 'check_counts')
    if hashlib.sha256(ast.get_source_segment(text, node).encode()).hexdigest() != provenance['original_count_function_sha256']:
        raise ValueError('Original count checks differ')
    for name, expected in provenance['data_hashes'].items():
        if sha(data / name) != expected:
            raise ValueError('Saved input differs: ' + name)
    schema = json.loads((data / 'schema.json').read_text())
    frames, whole, header = [], hashlib.sha256(), None
    for part in schema['files']:
        path = data / part['path']
        if sha(path) != part['sha256']:
            raise ValueError('CSV shard differs: ' + part['path'])
        with path.open('rb') as stream:
            current = stream.readline()
            if header is None:
                header = current
                whole.update(current)
            elif current != header:
                raise ValueError('CSV shard headers differ')
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                whole.update(block)
        frame = pd.read_csv(path, keep_default_na=False)
        if len(frame) != part['rows']:
            raise ValueError('CSV shard row count differs')
        frames.append(frame)
    if whole.hexdigest() != schema['original_csv_sha256']:
        raise ValueError('CSV shards do not reconstruct the original exported CSV')
    records = pd.concat(frames, ignore_index=True)
    if len(records) != schema['rows'] or not records.episode_id.is_unique:
        raise ValueError('Repeated episode identity or missing exported row')
    if not records.input_id.str.fullmatch('[0-9a-f]{64}').all():
        raise ValueError('Malformed recorded input identity')
    seeds = pd.read_csv(data / 'input_seed_records.csv', keep_default_na=False)
    if not seeds.episode_id.is_unique or set(seeds.episode_id) != set(records.episode_id):
        raise ValueError('Seed records do not cover the exported episode identities')
    for name in ('world_seed', 'agent_seed', 'prefix_steps'):
        if not pd.api.types.is_integer_dtype(seeds[name]) or not seeds[name].ge(0).all():
            raise ValueError('Invalid saved input field: ' + name)
    if not seeds.world_seed.lt(2**31).all():
        raise ValueError('World seed outside the original input domain')
    records = records.merge(seeds, on='episode_id', validate='one_to_one')
    if records.groupby('input_id').world_seed.nunique().max() != 1:
        raise ValueError('The same canonical input ID has inconsistent world seeds')
    source_files = pd.read_csv(data / 'source_episode_files.csv', keep_default_na=False)
    if not source_files.run_id.is_unique or set(source_files.run_id) != set(records.run_id):
        raise ValueError('Source episode-file inventory differs from exported runs')
    if not source_files.sha256.str.fullmatch('[0-9a-f]{64}').all():
        raise ValueError('Invalid original episode-file digest')
    expected = pd.read_csv(data / 'expected_runs.csv', keep_default_na=False)
    coverage = pd.read_csv(data / 'coverage.csv', keep_default_na=False)
    if not expected.run_id.is_unique or not coverage.run_id.is_unique:
        raise ValueError('Duplicate expected or coverage unit')
    if set(records.run_id) != set(expected.run_id) or set(coverage.run_id) != set(expected.run_id):
        raise ValueError('Expected, exported and coverage units differ')
    if not coverage.status.eq('verified').all() or not coverage.retrieval.eq('exported').all():
        raise ValueError('The saved export does not cover all retained units')
    groups, per_run = {}, []
    coverage = coverage.set_index('run_id')
    for row in expected.itertuples(index=False):
        selected = records[records.run_id == row.run_id].copy()
        check_counts(selected, row)
        for name in ('configuration', 'framework', 'condition', 'tester_rep'):
            if not selected[name].eq(getattr(row, name)).all() or coverage.loc[row.run_id, name] != getattr(row, name):
                raise ValueError('Run labels differ: ' + row.run_id)
        selected = selected.sort_values('index', kind='stable')
        key = (row.framework, row.condition, int(row.tester_rep))
        if key in groups:
            raise ValueError('Duplicate framework/condition/repetition')
        counted = source_files.loc[source_files.run_id.eq(row.run_id), 'eligible_rows'].item()
        if int(counted) != len(selected):
            raise ValueError('Original episode-file row count differs')
        sequence = selected.input_id.tolist()
        groups[key] = {'run_id': row.run_id, 'sequence': sequence,
                       'frequencies': Counter(sequence), 'ids': set(sequence),
                       'failed': int(selected.failure.sum()),
                       'world_seeds': set(selected.world_seed), 'rows': selected}
        per_run.append({'framework': row.framework, 'condition': row.condition,
                        'tester_rep': int(row.tester_rep), 'run_id': row.run_id,
                        'eligible_executions': len(selected), 'observed_failures': int(selected.failure.sum()),
                        'distinct_input_ids': len(set(sequence)),
                        'distinct_failing_input_ids': selected.loc[selected.failure, 'input_id'].nunique(),
                        'input_identity_scope': 'canonical_case_id; world_seed_verified; full_prefix_payload_not_retained'})
    pairs, excluded, seed_overlap_rows = [], [], []
    for (framework, condition, rep), right in sorted(groups.items()):
        if condition == 'clean':
            continue
        left = groups.get((framework, 'clean', rep))
        reason = 'clean_run_not_in_verified_export' if left is None else (
                 'unequal_eligible_execution_counts' if len(left['sequence']) != len(right['sequence']) else None)
        if reason:
            excluded.append({'framework': framework, 'condition': condition, 'tester_rep': rep,
                             'compared_run_id': right['run_id'], 'reason': reason})
            continue
        shared = left['ids'] & right['ids']
        union = left['ids'] | right['ids']
        if not union:
            raise ValueError('Empty input union is not a defined overlap percentage')
        shared_seeds = left['world_seeds'] & right['world_seeds']
        for arm, group in (('clean', left), ('compared', right)):
            for saved in group['rows'].loc[group['rows'].world_seed.isin(shared_seeds)].itertuples(index=False):
                seed_overlap_rows.append({'framework': framework, 'compared_condition': condition,
                    'tester_rep': rep, 'arm': arm, 'run_id': saved.run_id,
                    'episode_id': saved.episode_id, 'input_id': saved.input_id,
                    'world_seed': saved.world_seed, 'agent_seed': saved.agent_seed,
                    'prefix_steps': saved.prefix_steps})
        pairs.append({'framework': framework, 'condition': condition, 'tester_rep': rep,
                      'clean_run_id': left['run_id'], 'compared_run_id': right['run_id'],
                      'eligible_executions_per_arm': len(left['sequence']),
                      'distinct_clean': len(left['ids']), 'distinct_compared': len(right['ids']),
                      'shared': len(shared), 'only_clean': len(left['ids'] - right['ids']),
                      'only_compared': len(right['ids'] - left['ids']),
                      'jaccard_pct': 100 * len(shared) / len(union),
                      'identical_sets': left['ids'] == right['ids'],
                      'identical_frequencies': left['frequencies'] == right['frequencies'],
                      'identical_sequences': left['sequence'] == right['sequence'],
                      'shared_world_seeds': len(shared_seeds),
                      'world_seeds_disjoint': not shared_seeds,
                      'clean_observed_failures': left['failed'], 'compared_observed_failures': right['failed'],
                      'matched_outcome_status': 'not_established_by_selected_input_overlap'})
    pair_frame = pd.DataFrame(pairs)
    summaries, publication = [], []
    for (framework, condition), selected in pair_frame.groupby(['framework', 'condition'], sort=True):
        row = {'framework': framework, 'condition': condition, 'runs': len(selected),
               'mean_overlap_pct': float(selected.jaccard_pct.mean()),
               'min_overlap_pct': float(selected.jaccard_pct.min()),
               'max_overlap_pct': float(selected.jaccard_pct.max()),
               'identical_sets': int(selected.identical_sets.sum()),
               'identical_frequencies': int(selected.identical_frequencies.sum()),
               'identical_sequences': int(selected.identical_sequences.sum())}
        for name in ('distinct_clean', 'distinct_compared', 'shared', 'only_clean', 'only_compared'):
            for reduction in ('mean', 'min', 'max'):
                row[reduction + '_' + name] = float(getattr(selected[name], reduction)())
        summaries.append(row)
        overlap = f"{row['mean_overlap_pct']:.2f}"
        if row['min_overlap_pct'] != row['max_overlap_pct']:
            overlap += f" [{row['min_overlap_pct']:.2f}, {row['max_overlap_pct']:.2f}]"
        publication.append({'condition': condition, 'framework': framework, 'runs': str(row['runs']),
                            'mean_overlap_pct': overlap, 'identical_sets': f"{row['identical_sets']}/{row['runs']}",
                            'only_clean': f"{row['mean_only_clean']:.1f}",
                            'only_compared': f"{row['mean_only_compared']:.1f}"})
    target = pd.read_csv(support / 'reference/selection_crafter.csv', dtype=str, keep_default_na=False)
    actual = pd.DataFrame(publication)
    order = ['condition', 'framework']
    target = target.sort_values(order).reset_index(drop=True)
    actual = actual[target.columns].sort_values(order).reset_index(drop=True)
    if not target.equals(actual):
        raise ValueError('Recalculated display values differ from the saved S8.5 table')
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(per_run).to_csv(output / 'per_run.csv', index=False)
    pair_frame.to_csv(output / 'comparisons.csv', index=False)
    pd.DataFrame(summaries).to_csv(output / 'summary.csv', index=False)
    pd.DataFrame(seed_overlap_rows, columns=['framework', 'compared_condition', 'tester_rep', 'arm',
        'run_id', 'episode_id', 'input_id', 'world_seed', 'agent_seed', 'prefix_steps']).to_csv(
        output / 'shared_world_seed_records.csv', index=False)
    pd.DataFrame(excluded, columns=['framework', 'condition', 'tester_rep', 'compared_run_id', 'reason']).to_csv(output / 'excluded_comparisons.csv', index=False)
    actual.to_csv(output / 'selection_crafter.csv', index=False)
    validation = {'status': 'recorded_input_id_overlap_reproduced', 'retained_rows': len(records),
                  'retained_runs': len(expected), 'eligible_comparisons': len(pair_frame),
                  'excluded_available_comparisons': len(excluded), 'publication_rows': len(actual),
                  'saved_publication_values_equal': True, 'source_count_checks_passed': True,
                  'original_export_csv_bytes_reconstructed': True,
                  'world_seed_records_checked_against_original_episode_csvs_at_export': True,
                  'world_seed_disjoint_eligible_comparisons': int(pair_frame.world_seeds_disjoint.sum()),
                  'eligible_comparisons_with_shared_world_seeds': int((~pair_frame.world_seeds_disjoint).sum()),
                  'canonical_input_ids_with_multiple_agent_seeds': int((records.groupby('input_id').agent_seed.nunique() > 1).sum()),
                  'raw_reset_payloads_revalidated': False, 'raw_event_chains_revalidated': False,
                  'identity_definition': 'The original runtime overwrites case_id with the hash of canonical_case. It includes environment identity, world seed, setup/action-prefix and observation settings. It excludes condition, framework, repetition, execution identity and agent seed. Full per-test prefix payloads are absent from the episode CSVs.',
                  'uncertainty': 'Equal-weight means and observed ranges across eligible repetitions, as specified for S8.5; no added significance tests or confidence intervals.',
                  'matched_failure_estimation': 'not_performed; selected-set overlap is not a matched-outcome experiment',
                  'new_training_or_policy_execution': False, 'data_scope': provenance['calculation_scope']}
    (output / 'validation.json').write_text(json.dumps(validation, indent=2) + '\n')
    return validation


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    print(json.dumps(reproduce(**vars(parser.parse_args())), indent=2))
