"""Calculate LunarLander R84/R108 from saved CSV records."""

import argparse
import ast
from collections import defaultdict
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


FRAMEWORKS = ('QD-Testing', 'MDPFuzz', 'GMBT', 'CureFuzz', 'MDPMorph')
CONDITIONS = ('dynamics_latent_scale', 'reward_sign', 'value_sign', 'planner_discount_zero')
ORDINARY = 'ordinary_task'
INTERVENTION = 'observation_or_action_intervention'
HELPER = 'notebooks/support/lunarlander/source/src/lunar_revision/analysis.py'
HELPER_SHA256 = 'b976e2507cbad26abc984f4ea20e1e990183b1990758ede34ae2500cbec59013'
PROTOCOL = 'supplementary/Online_Resource_1_Experimental_Settings.pdf'
PROTOCOL_SHA256 = '7fb607c60bc8988c315ff87dce921d9729a0185142138c561996c27785d171cc'
SEED, DRAWS = 20261222, 10000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value):
    value = Fraction(str(value))
    require(value.denominator == 1, 'Noninteger count')
    return int(value)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    require(bool(rows), 'Empty output')
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def original_helper(repo):
    path = repo / HELPER
    require(sha(path) == HELPER_SHA256 and sha(repo / PROTOCOL) == PROTOCOL_SHA256,
            'Original helper or final protocol changed')
    tree = ast.parse(path.read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in {'_finite', 'bootstrap_mean'}]
    require(len(functions) == 2, 'Missing original bootstrap function')
    namespace = {'np': np}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['bootstrap_mean']


def collect(repo):
    repo = Path(repo).resolve()
    sources = {HELPER: sha(repo / HELPER), PROTOCOL: sha(repo / PROTOCOL)}

    def read(relative):
        path = repo / relative
        sources[relative] = sha(path)
        with path.open(encoding='utf-8', newline='') as stream:
            return list(csv.DictReader(stream))

    types = read('results/LunarLander/failure_types.csv')
    metrics = read('results/LunarLander/run_metrics.csv')
    matched = read('results/LunarLander/matched_run_effects.csv')
    metric_index = {}
    for row in metrics:
        if row['condition'] == 'clean' and row['framework'] in FRAMEWORKS:
            key = (row['framework'], integer(row['tester_rep']))
            require(key not in metric_index, 'Repeated clean run metric')
            metric_index[key] = row
    selected = defaultdict(list)
    for row in types:
        if (row['condition'] == 'clean' and row['framework'] in FRAMEWORKS
                and row['cohort'] == 'common_full_reset' and row['outcome_type'] in {'crash', 'out_of_bounds'}):
            require(row['status'] == 'computed' and integer(row['unknown_type_evidence']) == 0,
                    'Unresolved type evidence in common cohort')
            require(row['comparison_stratum'] == ORDINARY and row['policy_origin'] == 'primary_subject',
                    'Unexpected common-cohort type scope')
            denominator, count = integer(row['denominator']), integer(row['numerator'])
            require(denominator > 0 and 0 <= count <= denominator
                    and abs(float(row['fraction']) - count / denominator) < 1e-14,
                    'Invalid saved type fraction')
            selected[(row['framework'], integer(row['tester_rep']), row['outcome_type'])].append(row)
    runs = []
    for (framework, rep, label), records in sorted(selected.items()):
        require(len({(r['role'], r['policy_origin'], r['comparison_stratum']) for r in records}) == len(records),
                'Repeated role/type contribution')
        require(len({r['unit_id'] for r in records}) == 1, 'Role contributions belong to different runs')
        count = sum(integer(r['numerator']) for r in records)
        denominator = sum(integer(r['denominator']) for r in records)
        metric = metric_index[(framework, rep)]
        require(metric['unit_id'] == records[0]['unit_id'] and metric['complete'] == 'True',
                'Incomplete common run or mismatched identity')
        require(denominator == integer(metric['common_eligible_episodes']) and count <= integer(metric['task_failures']),
                'Type denominator/count differs from common-run evidence')
        runs.append({'table': 'R84', 'framework': framework, 'condition': 'clean', 'comparison_stratum': ORDINARY,
                     'endpoint': label, 'repetition': rep, 'count': count, 'denominator': denominator,
                     'existing_failures': None, 'rate_exact': str(Fraction(count, denominator)),
                     'unit_id': metric['unit_id'], 'roles': '|'.join(sorted(r['role'] for r in records)),
                     'unresolved_or_unverified_pairs': None, 'eligible_primary_without_verified_match': None,
                     'validation_head_complete': None, 'common_run_comparable': metric['comparable_run'] == 'True',
                     'unresolved_physical_attempts': integer(metric['unresolved_physical_attempts'])})

    coverage = []
    for row in matched:
        if row['condition'] not in CONDITIONS:
            continue
        known = None if row['known_matched_pairs'] == '' else integer(row['known_matched_pairs'])
        include = row['status'] == 'computed' and known is not None and known > 0
        fields = ['framework', 'condition', 'tester_rep', 'unit_id', 'comparison_stratum', 'status',
                  'known_matched_pairs', 'newly_failing_pairs', 'inherited_failing_pairs',
                  'unresolved_or_unverified_pairs', 'eligible_primary_without_verified_match',
                  'primary_counterfactual_candidates', 'saved_pair_records', 'validation_head_complete',
                  'validation_summary_status', 'reason']
        coverage.append({**{field: row[field] for field in fields}, 'included_in_conditional_summary': include})
        if not include:
            require(known in {None, 0}, 'Positive matched count was not included')
            continue
        require(row['comparison_stratum'] in {ORDINARY, INTERVENTION}, 'Unrecognized matched stratum')
        count, existing = integer(row['newly_failing_pairs']), integer(row['inherited_failing_pairs'])
        outcomes = [integer(row[key]) for key in ['fault_fail_clean_fail', 'fault_fail_clean_pass',
                                                 'fault_pass_clean_fail', 'fault_pass_clean_pass']]
        require(sum(outcomes) == known and outcomes[0] == existing and outcomes[1] == count,
                'Matched outcome classification differs')
        require(0 <= count <= known and 0 <= existing <= known
                and abs(float(row['induced_failure_rate']) - count / known) < 1e-14,
                'Invalid matched fraction')
        unresolved = integer(row['unresolved_or_unverified_pairs'])
        absent = integer(row['eligible_primary_without_verified_match'])
        require(known + unresolved == integer(row['saved_pair_records']) and
                known + absent == integer(row['primary_counterfactual_candidates']), 'Matched coverage identity differs')
        runs.append({'table': 'R108', 'framework': row['framework'], 'condition': row['condition'],
                     'comparison_stratum': row['comparison_stratum'], 'endpoint': 'new_failure',
                     'repetition': integer(row['tester_rep']), 'count': count, 'denominator': known,
                     'existing_failures': existing, 'rate_exact': str(Fraction(count, known)),
                     'unit_id': row['unit_id'], 'roles': None, 'unresolved_or_unverified_pairs': unresolved,
                     'eligible_primary_without_verified_match': absent,
                     'validation_head_complete': row['validation_head_complete'] == 'True',
                     'common_run_comparable': None, 'unresolved_physical_attempts': None})
    runs.sort(key=lambda r: (r['table'], r['framework'], r['condition'], r['comparison_stratum'], r['endpoint'], r['repetition']))
    return runs, coverage, sources


def calculate(repo, runs):
    helper = original_helper(Path(repo))
    groups = defaultdict(list)
    for row in runs:
        groups[tuple(row[k] for k in ['table', 'framework', 'condition', 'comparison_stratum', 'endpoint'])].append(row)
    expected = {('R84', f, 'clean', ORDINARY, label) for f in FRAMEWORKS for label in ['crash', 'out_of_bounds']}
    expected.update(('R108', f, condition, ORDINARY, 'new_failure')
                    for f in FRAMEWORKS + ('STARLA', 'NR-RL', 'SBF') for condition in CONDITIONS)
    expected.update(('R108', 'NR-RL', condition, INTERVENTION, 'new_failure') for condition in CONDITIONS)
    expected.update(('R108', 'STARLA', condition, INTERVENTION, 'new_failure') for condition in CONDITIONS[:2])
    require(set(groups) == expected, 'Final reporting group coverage differs')
    tables = {'R84': [], 'R108': []}
    for key, group in sorted(groups.items()):
        table, framework, condition, stratum, endpoint = key
        group.sort(key=lambda r: r['repetition'])
        ids = [r['repetition'] for r in group]
        require(len(ids) == len(set(ids)) and set(ids) <= set(range(1, 11)), 'Repeated or invalid reporting unit')
        if framework != 'SBF':
            require(ids == list(range(1, 11)), 'Missing expected repetition')
        fractions = [Fraction(r['rate_exact']) for r in group]
        rates = [float(v) for v in fractions]
        mean = float(sum(fractions) / len(fractions)) * 100
        count, denominator = sum(r['count'] for r in group), sum(r['denominator'] for r in group)
        low = high = None
        if len(group) < 10:
            status = 'descriptive_fewer_than_ten_matched_repetitions'
        elif len(set(fractions)) == 1:
            status = 'constant_observed_sample_no_interval'
        else:
            estimate = helper(rates, seed=SEED, samples=DRAWS)
            require(estimate['n'] == len(group), 'Original helper dropped a reporting unit')
            low, high = estimate['ci_low'] * 100, estimate['ci_high'] * 100
            status = 'recomputed_original_helper_documented_final_settings'
        row = {'framework': framework, 'condition': condition, 'comparison_stratum': stratum,
               'runs': len(group), 'contributing_repetitions': json.dumps(ids)}
        if table == 'R84':
            row.update({'failure_type': endpoint, 'count': count, 'eligible_episodes': denominator, 'mean_rate_percent': mean,
                        'runs_with_comparability_limitation': sum(not r['common_run_comparable'] for r in group),
                        'unresolved_physical_attempts': sum(r['unresolved_physical_attempts'] for r in group)})
        else:
            row.update({'matched_pairs': denominator, 'new_failures': count,
                        'existing_failures': sum(r['existing_failures'] for r in group),
                        'new_failure_percent': count * 100 / denominator, 'mean_new_fr_percent': mean,
                        'unresolved_or_unverified_pairs': sum(r['unresolved_or_unverified_pairs'] for r in group),
                        'eligible_primary_without_verified_match': sum(r['eligible_primary_without_verified_match'] for r in group),
                        'runs_with_incomplete_validation_head': sum(not r['validation_head_complete'] for r in group)})
        row.update({'ci_low_percent': low, 'ci_high_percent': high, 'ci_status': status,
                    'constant_observed_sample': len(set(fractions)) == 1,
                    'ci_seed': SEED, 'ci_resamples': DRAWS, 'historical_final_caller_retrieved': False})
        tables[table].append(row)
    return tables


def build(repo, output):
    repo, output = Path(repo).resolve(), Path(output).resolve()
    for path in (repo / 'results', repo / 'notebooks/support', repo / 'supplementary'):
        require(output != path and path not in output.parents and output not in path.parents, 'Output overlaps inputs')
    require(not output.exists() or not any(output.iterdir()), 'Use an absent or empty output directory')
    runs, coverage, sources = collect(repo)
    tables = calculate(repo, runs)
    require(all(sha(repo / relative) == value for relative, value in sources.items()), 'An input changed')
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'run_inputs.csv', runs)
    write_csv(output / 'matched_coverage.csv', coverage)
    for table, rows in tables.items():
        write_csv(output / f'{table}.csv', rows)
    receipt = {'status': 'recomputed_from_saved_csv_observations', 'tables': {k: len(v) for k, v in tables.items()},
               'run_input_rows': len(runs), 'matched_coverage_rows': len(coverage),
               'interval_pairs': sum(r['ci_low_percent'] is not None for rows in tables.values() for r in rows),
               'descriptive_without_interval_rows': sum(r['ci_low_percent'] is None for rows in tables.values() for r in rows),
               'seed': SEED, 'bootstrap_resamples': DRAWS, 'original_helper_sha256': HELPER_SHA256,
               'original_function_bodies_changed': False, 'historical_final_caller_retrieved': False,
               'publication_targets_read': False, 'observations_changed': False, 'experiments_rerun': False,
               'R84_scope': 'Common full-reset roles pooled within each run; all eligible episodes as denominator; timeout alone is not a task failure.',
               'R108_scope': 'Known verified matched pairs only; ordinary task and observation/action intervention remain separate. Partial candidate coverage retained explicitly.',
               'SBF_scope': 'Available1/2/3matched repetitions remain descriptive; missing run results are not zero.',
               'source_hashes': sources, 'runtime': {'python': sys.version.split()[0], 'numpy': np.__version__},
               'output_hashes': {name: sha(output / name) for name in ['run_inputs.csv','matched_coverage.csv','R84.csv','R108.csv']}}
    (output / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    receipt = build(args.repo, args.out)
    print(json.dumps({k: receipt[k] for k in ['status','tables','run_input_rows','interval_pairs','descriptive_without_interval_rows']}, indent=2))
