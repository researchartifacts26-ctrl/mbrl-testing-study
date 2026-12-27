"""Calculate Pendulum R112 from saved matched-case CSV records."""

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


FRAMEWORKS = ('AdaStop', 'DLBT', 'QD-Testing', 'STARLA', 'Indago', 'SBF',
              'MDPFuzz', 'pi-Fuzz', 'GMBT', 'CureFuzz', 'FS', 'MDPMorph')
CONDITIONS = ('cem_low_elites', 'dyn_delta_0p9', 'member_lock_0')
HELPER = 'notebooks/support/pendulum/reporting/source/code/close_statistics.py'
HELPER_SHA256 = '866c795ca7d8506f95aebc34b46ff91030f9ca343b706833e055462e55c545b3'
PROTOCOL = 'supplementary/Online_Resource_1_Experimental_Settings.pdf'
PROTOCOL_SHA256 = '7fb607c60bc8988c315ff87dce921d9729a0185142138c561996c27785d171cc'
DRAWS = 10000
LABEL_SCOPE = 'matched_new_failure_rate'
SEED_QUALIFICATION = (
    'OR1 pp19-20 specifies within-batch sensitivity intervals; p21 gives general seed20261222. '
    'The retained helper derives its RNG seed from SHA256([VERSION,label]). '
    'The matched label is a declared current binding, not a recovered historical caller. '
    'Exact compliance with the printed general seed is not established.'
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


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
    names = {'require', 'canonical', 'sha', 'rng_for', 'interval', 'bootstrap_group'}
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    require({node.name for node in functions} == names, 'Missing original reporting function')
    constants = [node for node in tree.body if isinstance(node, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id in {'VERSION', 'SOURCES', 'BOOTSTRAPS'}
                         for t in node.targets)]
    namespace = {'np': np, 'json': json, 'hashlib': hashlib}
    exec(compile(ast.Module(body=constants + functions, type_ignores=[]), str(path), 'exec'), namespace)
    require(namespace['SOURCES'] == ('A', 'B') and namespace['BOOTSTRAPS'] == DRAWS,
            'Unexpected original source-stratified design')
    return namespace['bootstrap_group'], namespace['VERSION']


def collect(repo):
    repo = Path(repo).resolve()
    sources = {HELPER: sha(repo / HELPER), PROTOCOL: sha(repo / PROTOCOL)}
    root = repo / 'results/Pendulum/normalized'
    schema_path = root / 'schema.json'
    sources[str(schema_path.relative_to(repo))] = sha(schema_path)
    schema = json.loads(schema_path.read_text())
    require(schema['format'] == 'pendulum_typed_csv_objects_v1', 'Unexpected typed CSV format')
    entry = schema['objects']['EVIDENCE_CLOSURE/counterfactual_cases']
    require(entry['kind'] == 'records', 'Unexpected matched-case object')
    cases = []
    for part in entry['files']:
        path = root / part['path']
        require(root in path.resolve().parents and sha(path) == part['sha256'], 'Matched CSV identity differs')
        sources[str(path.relative_to(repo))] = sha(path)
        with path.open(encoding='utf-8', newline='') as stream:
            rows = [{k: json.loads(v) for k, v in row.items() if v != ''} for row in csv.DictReader(stream)]
        require(len(rows) == part['rows'], 'Matched CSV row count differs')
        cases.extend(rows)
    require(len(cases) == entry['rows'] and hashlib.sha256(canonical(cases).encode()).hexdigest()
            == entry['canonical_sha256'], 'Matched observations differ from saved identity')
    groups, all_groups = defaultdict(list), defaultdict(list)
    seen = set()
    for row in cases:
        if row['framework'] not in FRAMEWORKS or row['condition'] not in CONDITIONS:
            continue
        rep = row['tester_rep']
        require(type(rep) is int and 1 <= rep <= 10, 'Invalid tester repetition')
        require(row['source'] == ('A' if rep <= 5 else 'B'), 'Recorded source/repetition mapping differs')
        key = (row['framework'], row['condition'], rep)
        all_groups[key].append(row)
        eligible = (row['stage'] == 'testing' and row['status'] == 'matched'
                    and row['saved_verdict_consistency_passed'] is True
                    and row['episode_scalar_crosslinks_passed'] is True)
        if not eligible:
            continue
        identity = key + (row['selected_case_index'],)
        require(identity not in seen, 'Repeated selected-case record')
        seen.add(identity)
        require(all(type(row[k]) is bool for k in ['induced_failure', 'inherited_failure', 'fault_failure', 'clean_failure']),
                'Unresolved matched verdict')
        require(row['induced_failure'] == (row['fault_failure'] and not row['clean_failure'])
                and row['inherited_failure'] == (row['fault_failure'] and row['clean_failure']),
                'Matched outcome classification differs')
        groups[key].append(row)
    runs, coverage = [], []
    for framework in FRAMEWORKS:
        for condition in CONDITIONS:
            for rep in range(1, 11):
                key = (framework, condition, rep)
                rows, recorded = groups[key], all_groups[key]
                source = 'A' if rep <= 5 else 'B'
                coverage.append({'framework': framework, 'condition': condition, 'repetition': rep,
                                 'source': source, 'recorded_cases': len(recorded), 'eligible_matched_cases': len(rows),
                                 'excluded_recorded_cases': len(recorded) - len(rows),
                                 'availability': 'available' if rows else 'no_eligible_saved_case',
                                 'saved_statuses': '|'.join(sorted({r['status'] for r in recorded}))})
                if not rows:
                    continue
                count = sum(r['induced_failure'] for r in rows)
                existing = sum(r['inherited_failure'] for r in rows)
                runs.append({'framework': framework, 'condition': condition, 'repetition': rep, 'source': source,
                             'count': count, 'denominator': len(rows), 'existing_failures': existing,
                             'rate_exact': str(Fraction(count, len(rows))),
                             'distinct_input_ids': len({r['input_id'] for r in rows}),
                             'selected_case_indices': json.dumps(sorted(r['selected_case_index'] for r in rows)),
                             'store_ids': '|'.join(sorted({r['store_id'] for r in rows})),
                             'parent_store_ids': '|'.join(sorted({r['parent_store_id'] for r in rows}))})
    return runs, coverage, sources


def calculate(repo, runs):
    helper, version = original_helper(Path(repo))
    groups = defaultdict(list)
    for row in runs:
        groups[(row['framework'], row['condition'])].append(row)
    require(set(groups) == {(f, c) for f in FRAMEWORKS for c in CONDITIONS}, 'Missing reporting group')
    rows = []
    for framework in FRAMEWORKS:
        for condition in CONDITIONS:
            group = sorted(groups[(framework, condition)], key=lambda r: r['repetition'])
            fractions = [Fraction(r['rate_exact']) for r in group]
            values = {s: [Fraction(r['rate_exact']) for r in group if r['source'] == s] for s in ('A', 'B')}
            complete = all(len(values[s]) == 5 for s in values)
            label = [LABEL_SCOPE, condition, framework]
            mean = float(sum(fractions) * 100 / len(fractions))
            lower = upper = seed = None
            if complete:
                estimate = helper(values, label, resamples=DRAWS)
                require(abs(estimate['mean_FR_percent'] - mean) <= 1e-12, 'Original helper mean differs')
                lower, upper = estimate['mean_FR_percent_ci95_low'], estimate['mean_FR_percent_ci95_high']
                seed = estimate['bootstrap_seed_hex']
                status = ('constant_within_batches_no_interval' if lower is None
                          else 'source_stratified_sensitivity_current_label_historical_binding_unverified')
            else:
                status = 'descriptive_incomplete_five_plus_five_sources_no_interval'
            count = sum(r['count'] for r in group)
            denominator = sum(r['denominator'] for r in group)
            ids = [r['repetition'] for r in group]
            rows.append({'framework': framework, 'condition': condition, 'runs': len(group),
                         'source_A_runs': len(values['A']), 'source_B_runs': len(values['B']),
                         'contributing_repetitions': json.dumps(ids),
                         'missing_repetitions': json.dumps(sorted(set(range(1, 11)) - set(ids))),
                         'matched_pairs': denominator, 'new_failures': count,
                         'existing_failures': sum(r['existing_failures'] for r in group),
                         'new_failure_percent': 100 * count / denominator, 'mean_new_fr_percent': mean,
                         'ci_low_percent': lower, 'ci_high_percent': upper, 'ci_status': status,
                         'constant_observed_sample': len(set(fractions)) == 1,
                         'source_weights_for_interval': 'A=0.5;B=0.5' if complete else None,
                         'point_mean_weighting': 'equal_weight_per_available_tester_repetition',
                         'ci_label': json.dumps(label) if complete else None,
                         'ci_seed_hex': seed, 'ci_resamples': DRAWS if complete else None,
                         'helper_version': version, 'historical_final_caller_retrieved': False,
                         'general_protocol_seed_binding_verified': False})
    return rows


def build(repo, output):
    repo, output = Path(repo).resolve(), Path(output).resolve()
    for path in (repo / 'results', repo / 'notebooks/support', repo / 'supplementary'):
        require(output != path and path not in output.parents and output not in path.parents, 'Output overlaps inputs')
    require(not output.exists() or not any(output.iterdir()), 'Use an absent or empty output directory')
    runs, coverage, sources = collect(repo)
    rows = calculate(repo, runs)
    require(all(sha(repo / relative) == value for relative, value in sources.items()), 'An input changed')
    output.mkdir(parents=True, exist_ok=True)
    for name, data in [('run_inputs.csv', runs), ('matched_coverage.csv', coverage), ('R112.csv', rows)]:
        write_csv(output / name, data)
    receipt = {'status': 'recomputed_from_saved_csv_observations', 'tables': {'R112': len(rows)},
               'run_input_rows': len(runs), 'matched_cases': sum(r['denominator'] for r in runs),
               'coverage_rows': len(coverage), 'interval_pairs': sum(r['ci_low_percent'] is not None for r in rows),
               'descriptive_without_interval_rows': sum(r['ci_low_percent'] is None for r in rows),
               'bootstrap_resamples': DRAWS, 'label_recipe': [LABEL_SCOPE, '<condition>', '<framework>'],
               'original_helper_sha256': HELPER_SHA256, 'original_function_bodies_changed': False,
               'historical_final_caller_retrieved': False, 'general_protocol_seed_binding_verified': False,
               'seed_qualification': SEED_QUALIFICATION,
               'interval_scope': 'Five independent tester runs resampled within each of A and B, weighted equally. Sensitivity intervals assume execution conditions do not affect outcomes.',
               'partial_scope': 'Incomplete 5+5 groups remain descriptive; actual available repetition mean and pair denominator retained. Missing results are not zero.',
               'denominator_scope': 'Eligible selected matched cases, including common-task and framework-specific procedures. Repeated input IDs are retained as distinct selected cases.',
               'publication_targets_read': False, 'observations_changed': False, 'experiments_rerun': False,
               'source_hashes': sources, 'runtime': {'python': sys.version.split()[0], 'numpy': np.__version__},
               'output_hashes': {name: sha(output / name) for name in ['run_inputs.csv', 'matched_coverage.csv', 'R112.csv']}}
    (output / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.repo, args.output), indent=2))


if __name__ == '__main__':
    main()
