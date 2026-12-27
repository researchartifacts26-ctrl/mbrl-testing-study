"""Verify the later saved STARLA input export without executing a policy."""
import argparse
from collections import defaultdict, Counter
import csv
import hashlib
import json
from pathlib import Path

from csv_transport import read
from reproduce import load


def write_current_tables(reference, output, comparisons):
    current = output / 'tables'
    current.mkdir()
    verified_comparisons = {(r['compared_condition'], r['tester_rep']): r for r in comparisons}
    for name in ['per_repetition.csv', 'summary_mean_range.csv', 'job_input_and_outcome_counts.csv']:
        with (reference / name).open(newline='') as stream:
            reader = csv.DictReader(stream)
            fields, rows = reader.fieldnames, list(reader)
        for row in rows:
            if row['framework'] != 'STARLA':
                continue
            if 'input_payload_status' in row:
                row['input_payload_status'] = 'verified_from_later_saved_payload'
            if name == 'per_repetition.csv':
                proof = verified_comparisons[row['compared_condition'], int(row['tester_rep'])]
                row['positional_input_matches'] = proof['positional_input_matches']
                row['sequence_order_evidence'] = proof['sequence_order_evidence']
            if name == 'job_input_and_outcome_counts.csv':
                row['input_payload_verified'] = True
                row['order_evidence'] = 'verified_saved_charged_order'
        with (current / name).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)


def verify(data, support, reference, output):
    data, support, reference, output = map(Path, (data, support, reference, output))
    if output.exists():
        raise FileExistsError('Use a new verification output folder')
    original = load(support / 'extractor_core.py', 'connect4_original_extractor')
    contract = json.loads((support / 'starla_export/extraction_contract.json').read_text())
    original.validate_contract(contract)
    manifest = json.loads((support / 'starla_export/export_manifest.json').read_text())
    for name in ['extraction_contract.json', 'extraction_audit.json']:
        if hashlib.sha256((support / 'starla_export' / name).read_bytes()).hexdigest() != manifest['files'][name]['sha256']:
            raise ValueError('Saved extraction metadata changed')
    for folder, name in [('starla_saved_inputs', 'selected_inputs.jsonl.gz'),
                         ('starla_saved_counterfactuals', 'counterfactual_references.jsonl.gz')]:
        schema = json.loads((data / folder / 'schema.json').read_text())
        if schema['source_sha256'] != manifest['files'][name]['sha256']:
            raise ValueError('CSV provenance does not match saved export')
    jobs = {j['job_id']: j for j in contract['jobs']}
    previous = {r['event_id']: r for r in read(data / 'selected_inputs') if r['framework'] == 'STARLA'}
    actual, by_job = {}, defaultdict(list)
    for r in read(data / 'starla_saved_inputs'):
        job = jobs[r['job_id']]
        assert r['event_id'] not in actual
        assert r['event_id'] == original.fingerprint([r['job_id'], r['event_index']])
        assert all(r[k] == job[k] for k in ['condition', 'tester_rep', 'seed'])
        assert all(r[k] == contract[k] for k in ['subject_id', 'controller_id', 'source_id', 'config_id', 'opponent'])
        _, board, side, case = original.setup_from_prefix(r['setup_prefix'])
        assert (board, side, case) == (r['initial_board'], r['side_to_play'], r['case_id'])
        assert r['tested_player'] == side
        assert r['history_id'] == 'history_' + original.fingerprint(r['setup_prefix'])
        specification = {'case': case, 'controller': contract['controller_id'], 'condition': job['condition'],
                         'seed': r['seed'], 'opponent': contract['opponent'], 'endpoint': 'full_game',
                         'attack': None, 'environment': {}, 'opponent_seed': r['seed'],
                         'opponent_turn_offset': 0, 'tested_player': side, 'opponent_rng_key': None,
                         'action_script': [], 'opponent_action_script': [], 'behavior_epsilon': 0.0}
        assert r['execution_identity'] == 'execution_' + original.fingerprint(specification)
        old = previous[r['event_id']]
        assert all(r[k] == old[k] for k in ['case_id', 'job_id', 'condition', 'tester_rep'])
        if old.get('execution_identity') is not None:
            assert old['execution_identity'] == r['execution_identity']
        verdict = r['independent_validation']
        assert verdict['trace_valid'] and verdict['complete_game']
        assert verdict['verified_failure'] == old['failure'] == (verdict['task_loss'] or verdict['illegal_action'])
        assert verdict['task_loss'] == old['task_loss'] and verdict['illegal_action'] == old['illegal_action']
        actual[r['event_id']] = r
        by_job[r['job_id']].append(r)
    assert set(actual) == set(previous) and len(actual) == contract['expected_total_primary_executions']
    job_rows, sequences = [], {}
    for job_id, rows in by_job.items():
        rows.sort(key=lambda r: r['charged_index'])
        assert [r['charged_index'] for r in rows] == list(range(1, jobs[job_id]['expected_primary_executions'] + 1))
        assert all(a['event_index'] < b['event_index'] for a, b in zip(rows, rows[1:]))
        key = (rows[0]['condition'], rows[0]['tester_rep'])
        sequences[key] = [r['case_id'] for r in rows]
        job_rows.append({'job_id': job_id, 'condition': key[0], 'tester_rep': key[1],
                         'verified_occurrences': len(rows), 'verified_distinct_inputs': len(set(sequences[key])),
                         'input_payload_verified': True, 'actual_execution_seed_verified': True,
                         'saved_order_verified': True})
    pairs = {r['record']['fault_event_id']: r['record'] for r in read(data / 'recorded_counterfactuals')
             if r['record']['framework'] == 'STARLA'}
    linked = set()
    for r in read(data / 'starla_saved_counterfactuals'):
        ev = r['fault_event_id']
        assert ev not in linked
        linked.add(ev)
        primary, old = actual[ev], pairs[ev]
        assert all(r[k] == primary[k] for k in ['case_id', 'job_id', 'condition', 'tester_rep'])
        assert original.fingerprint(r['clean_asset_definition']) == r['clean_asset_id'] == old['clean_asset_id']
        assert r['clean_asset_definition']['seed'] == primary['seed']
        assert r['fault_verified'] == primary['independent_validation']
        assert r['raw_clean_asset_read'] is False
        for name in ['clean_verified', 'fault_verified']:
            prior = json.loads(old[name]) if isinstance(old[name], str) else old[name]
            for key, value in r[name].items():
                assert (sorted(set(prior[key])) if key == 'labels' else prior[key]) == value
        assert r['induced_failure'] is (r['fault_verified']['verified_failure'] and not r['clean_verified']['verified_failure'])
        assert r['inherited_failure'] is (r['fault_verified']['verified_failure'] and r['clean_verified']['verified_failure'])
    expected_pairs = sum(j['expected_primary_executions'] for j in jobs.values()
                         if j['condition'] not in ('clean', 'sham'))
    assert linked == set(pairs) and len(linked) == expected_pairs
    with (reference / 'per_repetition.csv').open(newline='') as stream:
        ref = {(r['compared_condition'], int(r['tester_rep'])): r for r in csv.DictReader(stream) if r['framework'] == 'STARLA'}
    comparisons = []
    for (condition, rep), target in ref.items():
        a, b = sequences['clean', rep], sequences[condition, rep]
        left, right = set(a), set(b)
        values = {'clean_distinct': len(left), 'compared_distinct': len(right),
                  'shared': len(left & right), 'clean_only': len(left - right),
                  'compared_only': len(right - left), 'union': len(left | right),
                  'jaccard_pct': 100 * len(left & right) / len(left | right)}
        assert all(value == float(target[key]) for key, value in values.items())
        comparisons.append({'framework': 'STARLA', 'compared_condition': condition, 'tester_rep': rep,
                            **values, 'identical_sequences': a == b, 'identical_frequencies': Counter(a) == Counter(b),
                            'positional_input_matches': sum(x == y for x, y in zip(a, b)),
                            'input_payload_status': 'verified_from_later_saved_payload',
                            'sequence_order_evidence': 'verified_saved_charged_order'})
    output.mkdir(parents=True)
    for name, rows in [('jobs.csv', job_rows), ('comparison_verification.csv', comparisons)]:
        with (output / name).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    write_current_tables(reference, output, comparisons)
    result = {'status': 'verified', 'primary_occurrences': len(actual), 'jobs': len(by_job),
              'matched_saved_references': len(linked), 'overlap_comparisons_unchanged': len(comparisons),
              'payload_seed_and_order_gap_closed': True, 'original_clean_trajectory_bytes_rechecked': False,
              'policy_executions': 0, 'current_table_updates': 'Evidence-status labels and verified STARLA positional matches only; original overlap and outcome statistics unchanged.',
              'scope': 'Later exported saved payloads resolve the earlier STARLA input/seed/order qualification. Original clean trajectories remain outside this audit.'}
    (output / 'validation.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['data', 'support', 'reference', 'output']:
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.data, args.support, args.reference, args.output), indent=2))
