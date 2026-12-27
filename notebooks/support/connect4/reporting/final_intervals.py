"""Calculate Connect4 R83/R107 from saved CSV observations."""

import argparse
import ast
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


FRAMEWORKS = ('QD-Testing', 'STARLA', 'Indago', 'MDPFuzz', 'GMBT', 'CureFuzz')
LABELS = ('loss', 'illegal_action', 'immediate_blunder', 'missed_immediate_block', 'missed_immediate_win')
CONDITIONS = ('dynamics_action_shift', 'reward_sign', 'backup_player_sign')
HELPER_SHA256 = '750a4f079cdb0a2606b5265e5279f1ac1343c0fc38fb25ada0902ff3d78cd9bc'
PROTOCOL_SHA256 = '7fb607c60bc8988c315ff87dce921d9729a0185142138c561996c27785d171cc'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value):
    value = Fraction(str(value))
    require(value.denominator == 1, 'Noninteger count or repetition')
    return int(value)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_helper_source(source, distribution_path):
    supplied = json.loads(Path(distribution_path).read_text())["source/saved_statistics.py"]
    require(supplied["recorded_sha256"] == HELPER_SHA256,
            "Recorded bootstrap source identity differs")
    actual_sha256 = sha(Path(source))
    require(actual_sha256 == supplied["sha256"], "Bootstrap source checksum differs")
    return {"recorded_sha256": HELPER_SHA256, "distribution_sha256": actual_sha256}


def write_csv(path, rows):
    require(bool(rows), 'Empty output: ' + str(path))
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build(repo, output):
    repo, output = Path(repo).resolve(), Path(output).resolve()
    for path in (repo / 'results', repo / 'notebooks/support', repo / 'supplementary'):
        require(output != path and path not in output.parents and output not in path.parents,
                'Output overlaps input files')
    require(not output.exists() or not any(output.iterdir()), 'Use an absent or empty output directory')
    sources = {}

    def read(relative, typed=False):
        path = repo / relative
        sources[relative] = sha(path)
        with path.open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream))
        if typed:
            rows = [{key: json.loads(value) if value else None for key, value in row.items()} for row in rows]
        return rows

    protocol = repo / 'supplementary/Online_Resource_1_Experimental_Settings.pdf'
    require(sha(protocol) == PROTOCOL_SHA256, 'Final protocol document changed')
    sources[str(protocol.relative_to(repo))] = sha(protocol)
    source = repo / 'notebooks/support/connect4/reporting/source/saved_statistics.py'
    distribution_path = source.parents[1] / 'distribution_sources.json'
    source_authentication = verify_helper_source(source, distribution_path)
    sources[str(distribution_path.relative_to(repo))] = sha(distribution_path)
    sources[str(source.relative_to(repo))] = sha(source)
    tree = ast.parse(source.read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in {'_require', '_seed_for', '_bootstrap_mean'}]
    require(len(functions) == 3, 'Missing original statistical function')
    namespace = {'np': np, 'hashlib': hashlib, 'json': json, 'BOOTSTRAP_RESAMPLES': 10000}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), 'exec'), namespace)

    metrics = read('results/Connect4/reporting/audit/audit_run_metrics.csv')
    diversity = read('results/Connect4/original_export/failure_diversity_all_repetitions.csv')
    base = read('results/Connect4/reporting/base/symptoms.csv', typed=True)
    primary = read('results/Connect4/reporting/observations/payload/primary_clean_sham_rows.csv', typed=True)
    audits = read('results/Connect4/reporting/observations/payload/job_audits.csv', typed=True)
    matched = read('results/Connect4/reporting/audit/matched_run_audit.csv')
    runs = []

    def add(table, framework, condition, endpoint, repetition, count, denominator, job_id, existing=None):
        count, denominator, repetition = integer(count), integer(denominator), integer(repetition)
        require(denominator > 0 and 0 <= count <= denominator, 'Invalid saved count or denominator')
        runs.append({'table': table, 'framework': framework, 'condition': condition, 'endpoint': endpoint,
                     'repetition': repetition, 'count': count, 'denominator': denominator,
                     'existing_failures': existing, 'rate': count / denominator,
                     'rate_exact': str(Fraction(count, denominator)), 'job_id': job_id})

    for framework in FRAMEWORKS:
        if framework == 'STARLA':
            continue
        group = [r for r in metrics if r['framework'] == framework and r['condition'] == 'clean'
                 and r['unit'] == 'tester_run']
        require(sorted(integer(r['tester_rep']) for r in group) == list(range(1, 11)), 'Incomplete clean repetitions')
        for run in group:
            rep = integer(run['tester_rep'])
            require(run['complete'] == run['failure_matches_loss_or_illegal'] == 'True', 'Unresolved clean outcomes')
            label_counts = json.loads(run['failure_types'])
            for label in LABELS:
                records = [r for r in diversity if r['framework'] == framework and r['condition'] == 'clean'
                           and integer(r['tester_rep']) == rep and r['label'] == label]
                if records:
                    require(len(records) == 1, 'Repeated failure label')
                    record = records[0]
                    require(record['job_id'] == run['job_id'] and
                            integer(record['eligible_denominator']) == integer(run['common_eligible_executions']),
                            'Inconsistent label identity or denominator')
                    count = integer(record['count'])
                    require(label_counts.get(label) == count, 'Label audit differs')
                else:
                    aggregate = [r for r in base if r['framework'] == framework and r['condition'] == 'clean'
                                 and r['symptom'] == label]
                    require(len(aggregate) == 1 and aggregate[0]['status'] == 'available'
                            and aggregate[0]['count'] == 0 and label_counts.get(label, 0) == 0,
                            'Absent label is not a verified measured zero')
                    count = aggregate[0]['count']
                add('R83', framework, 'clean', label, rep, count, run['common_eligible_executions'], run['job_id'])

    for rep in range(1, 11):
        records = [r for r in primary if r['condition'] == 'clean' and r['tester_rep'] == rep]
        audit = [r for r in audits if r['condition'] == 'clean' and r['tester_rep'] == rep]
        require(len(records) == 500 and len(audit) == 1, 'Incomplete corrected STARLA clean records')
        audit = audit[0]
        require(audit['scope'] == 'all_500_primary_executions' and audit['recorded_execution_rows_read'] == 500,
                'Incomplete corrected STARLA label coverage')
        require(len({r['event_id'] for r in records}) == 500
                and sorted(r['execution_index'] for r in records) == list(range(1, 501)), 'Repeated or missing primary occurrence')
        counts = Counter()
        for row in records:
            require(row['job_id'] == audit['job_id'], 'Corrected STARLA job identity differs')
            require(row['verified_failure'] == (row['task_loss'] or row['illegal_action']), 'Failure rule differs')
            require(set(row['labels']) <= set(LABELS + ('draw',)), 'Unknown symptom label')
            if row['verified_failure']:
                counts.update(label for label in row['labels'] if label != 'draw')
        require(dict(counts) == audit['symptoms_on_failing_games'], 'Corrected STARLA saved label audit differs')
        require(counts['loss'] == sum(r['task_loss'] for r in records) and
                counts['illegal_action'] == sum(r['illegal_action'] for r in records), 'Task/label counts differ')
        for label in LABELS:
            add('R83', 'STARLA', 'clean', label, rep, counts[label], len(records), audit['job_id'])

    for row in matched:
        if row['framework'] not in FRAMEWORKS or row['framework'] == 'STARLA' or row['condition'] not in CONDITIONS:
            continue
        require(row['complete_run'] == row['full_budget_eligible'] == 'True' and row['run_status'] == 'complete'
                and integer(row['unresolved_cases']) == 0, 'Unresolved matched run')
        add('R107', row['framework'], row['condition'], 'new_failure', row['tester_rep'], row['induced_failures'],
            row['valid_pairs'], row['job_id'], integer(row['inherited_failures']))

    folder = 'results/Connect4/s85/starla_saved_counterfactuals/'
    schema_path = repo / folder / 'schema.json'
    schema = json.loads(schema_path.read_text())
    sources[folder + 'schema.json'] = sha(schema_path)
    constants = {row['group_id']: {json.loads(k)[0]: json.loads(v) for k, v in json.loads(row['constants']).items()}
                 for row in read(folder + 'groups.csv')}
    counters, jobs, seen = defaultdict(Counter), {}, set()
    for shard in schema['shards']:
        for raw in read(folder + shard):
            row = {**constants[raw['group_id']], **{json.loads(k)[0]: json.loads(v)
                   for k, v in raw.items() if k != 'group_id' and v}}
            require(row['framework'] == 'STARLA' and row['condition'] in CONDITIONS, 'Wrong corrected matched cohort')
            key = (row['condition'], integer(row['tester_rep']))
            require(jobs.setdefault(key, row['job_id']) == row['job_id'], 'Multiple jobs in one repetition')
            identity = (row['job_id'], row['event_id'])
            require(identity not in seen, 'Repeated matched occurrence')
            seen.add(identity)
            clean, fault = row['clean_verified'], row['fault_verified']
            require(clean['trace_valid'] and clean['complete_game'] and fault['trace_valid'] and fault['complete_game'],
                    'Unresolved matched verdict')
            require(row['induced_failure'] == (fault['verified_failure'] and not clean['verified_failure']) and
                    row['inherited_failure'] == (fault['verified_failure'] and clean['verified_failure']),
                    'Matched classification differs from saved verdicts')
            counters[key].update({'denominator': 1, 'new': int(row['induced_failure']), 'existing': int(row['inherited_failure'])})
    require(len(seen) == schema['rows'] == 15000 and len(counters) == 30, 'Incomplete corrected matched cohort')
    for (condition, rep), count in counters.items():
        add('R107', 'STARLA', condition, 'new_failure', rep, count['new'], count['denominator'],
            jobs[(condition, rep)], count['existing'])

    groups = defaultdict(list)
    for row in runs:
        groups[(row['table'], row['framework'], row['condition'], row['endpoint'])].append(row)
    expected = {('R83', f, 'clean', label) for f in FRAMEWORKS for label in LABELS}
    expected.update(('R107', f, c, 'new_failure') for f in FRAMEWORKS for c in CONDITIONS)
    require(set(groups) == expected, 'Final group coverage differs')
    labels, matches = [], []
    for (table, framework, condition, endpoint), group in sorted(groups.items()):
        group.sort(key=lambda r: r['repetition'])
        require([r['repetition'] for r in group] == list(range(1, 11)), 'Missing or repeated reporting unit')
        rates = [float(Fraction(r['count'], r['denominator'])) for r in group]
        seed = (namespace['_seed_for'](20261110, 'clean', framework, 'failure_rate')
                if table == 'R83' and endpoint == 'loss' else
                20261221 if table == 'R107' and framework != 'STARLA' else 20261222)
        estimate = namespace['_bootstrap_mean'](rates, seed)
        low = None if estimate['lower'] is None else 100 * estimate['lower']
        high = None if estimate['upper'] is None else 100 * estimate['upper']
        count, denominator = sum(r['count'] for r in group), sum(r['denominator'] for r in group)
        mean = float(sum(Fraction(r['count'], r['denominator']) for r in group) / len(group)) * 100
        status = ('constant_observed_sample_no_interval' if len(set(rates)) == 1
                  else 'recomputed_original_helper_documented_final_settings')
        if table == 'R83':
            row = {'framework': framework, 'condition': condition, 'symptom': endpoint, 'runs': len(group),
                   'count': count, 'eligible_games': denominator, 'mean_rate_percent': mean}
            labels.append(row)
        else:
            row = {'framework': framework, 'condition': condition, 'runs': len(group),
                   'matched_pairs': denominator, 'new_failures': count,
                   'existing_failures': sum(r['existing_failures'] for r in group),
                   'new_failure_percent': count * 100 / denominator, 'mean_new_fr_percent': mean}
            matches.append(row)
        row.update({'ci_low_percent': low, 'ci_high_percent': high, 'ci_status': status,
                    'ci_seed': seed, 'ci_resamples': 10000, 'historical_final_caller_retrieved': False})

    require(all(sha(repo / relative) == value for relative, value in sources.items()), 'An input changed')
    output.mkdir(parents=True, exist_ok=True)
    runs.sort(key=lambda r: (r['table'], r['framework'], r['condition'], r['endpoint'], r['repetition']))
    write_csv(output / 'run_inputs.csv', runs)
    write_csv(output / 'R83.csv', labels)
    write_csv(output / 'R107.csv', matches)
    receipt = {
        'status': 'recomputed_from_saved_csv_observations', 'tables': {'R83': len(labels), 'R107': len(matches)},
        'run_input_rows': len(runs), 'interval_pairs': sum(row['ci_low_percent'] is not None for row in labels + matches),
        'constant_descriptive_rows': sum(row['ci_low_percent'] is None for row in labels + matches),
        'original_helper_sha256': HELPER_SHA256, 'original_function_bodies_changed': False,
        'source_authentication': source_authentication,
        'historical_final_caller_retrieved': False, 'publication_targets_read': False,
        'bootstrap_resamples': 10000, 'additional_interval_seed': 20261222, 'five_framework_matched_seed': 20261221,
        'loss_interval_rule': 'Existing RQ1 _seed_for(20261110,clean,framework,failure_rate)',
        'analysis_unit': 'Tester repetitions conditional on fixed agent and shared assets.',
        'R83_scope': 'Failure labels on failing games, denominator all eligible games; overlapping symptoms.',
        'R107_scope': 'Fault-selected matched inputs; saved links/verdicts, no independent clean-trajectory replay.',
        'STARLA_scope': 'Corrected selector-v2 only; original cohort remains archived and is not pooled.',
        'interpretation': 'Current fixed invocation; compatibility with finite bootstrap variation is documented in the separate validation review.',
        'source_hashes': sources, 'runtime': {'python': sys.version.split()[0], 'numpy': np.__version__},
        'output_hashes': {name: sha(output / name) for name in ('run_inputs.csv', 'R83.csv', 'R107.csv')},
    }
    (output / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    result = build(args.repo, args.out)
    print(json.dumps({key: result[key] for key in ('status', 'tables', 'run_input_rows', 'interval_pairs', 'constant_descriptive_rows')}, indent=2))
