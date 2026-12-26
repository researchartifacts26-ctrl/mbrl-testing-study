"""Refit the additionally recovered native comparisons from saved CSV records."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import platform

import numpy as np
import scipy

BASE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_module(path, name, expected):
    if sha(path) != expected:
        raise ValueError('Source identity differs: ' + str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_csv(path, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, sort_keys=True, allow_nan=False)
                             if isinstance(v, (dict, list)) else v for k, v in row.items()})


def reproduce(data, main_data, reporting_support, output):
    data, main_data, reporting_support, output = (Path(p).resolve() for p in (data, main_data, reporting_support, output))
    for root in (data, main_data, reporting_support, BASE.resolve()):
        if output == root or output.is_relative_to(root) or root.is_relative_to(output):
            raise ValueError('Output must be separate from saved inputs and source')
    provenance = json.loads((BASE / 'provenance.json').read_text())
    code = load_module(BASE / 'source/refit_native_scores.py', 'pendulum_native_refit_original',
                       provenance['source_refit_sha256'])
    io = load_module(reporting_support / 'csv_io.py', 'pendulum_native_csv_io',
                     provenance['main_csv_reader_sha256'])
    require = code.require
    require(not output.exists(), 'Output directory already exists')
    for path, key in ((data / 'normalized/schema.json', 'addendum_schema_sha256'),
                      (main_data / 'normalized/schema.json', 'main_normalized_schema_sha256'),
                      (main_data / 'ordered_records/schema.json', 'main_ordered_schema_sha256')):
        require(sha(path) == provenance[key], 'Saved CSV schema identity differs')
    store, main = io.Store(data / 'normalized'), io.Store(main_data / 'normalized')
    blocks = store.get('blocks')
    suites = store.get('suites')
    starts = store.get('starts')
    episodes = store.get('episodes')
    lineages = {r['training_block']: r['lineage'] for r in store.get('lineages')}
    require([r['training_block'] for r in blocks] == list(range(1, 10)), 'Foreign block coverage differs')
    require(len(suites) == 99 and len(starts) == 180 and len(episodes) == 1980, 'Foreign observation coverage differs')
    origin, subjects, episode_ids = defaultdict(dict), {}, set()
    source_checks = []
    for block in blocks:
        number = block['training_block']
        ss = sorted([r for r in starts if r['training_block'] == number], key=lambda r: r['episode_index'])
        require([r['episode_index'] for r in ss] == list(range(20)), 'Foreign starts incomplete')
        declarations = sorted([r for r in suites if r['training_block'] == number], key=lambda r: r['source_order'])
        require([r['source_order'] for r in declarations] == list(range(11)), 'Foreign suite order differs')
        require(declarations[0]['configuration'] == 'original', 'Foreign original suite missing')
        original = None
        mutants = []
        lineage = lineages[number]
        pin = provenance['source_members'][f'foreign_blocks/block_{number:02d}.json']
        require(io.digest(lineage) == pin['lineage_sha256'], 'Foreign lineage changed')
        require(pin['lineage_sha256'] == provenance['population_identity']['foreign_lineage_sha256_by_block'][str(number)],
                'Foreign lineage population binding differs')
        for declaration in declarations:
            config = declaration['configuration']
            rr = sorted([r for r in episodes if r['training_block'] == number and r['configuration'] == config],
                        key=lambda r: r['episode_index'])
            require([r['episode_index'] for r in rr] == list(range(20)), 'Foreign score suite incomplete')
            values = [r['episode_return'] for r in rr]
            require(np.isfinite(values).all(), 'Nonfinite foreign score')
            require(math.isclose(float(np.mean(values)), declaration['mean_return'], rel_tol=1e-12, abs_tol=1e-12),
                    'Foreign saved mean differs from its episode scores')
            for row in rr:
                require(row['episode_id'] not in episode_ids, 'Duplicate foreign episode')
                episode_ids.add(row['episode_id'])
            binding = lineage['asset_bindings'][config]
            require(binding['training_instance_id'] == declaration['training_instance_id'], 'Foreign subject binding differs')
            subjects[config, number] = (binding['subject_id'], binding['model_id'])
            origin[config][number] = float(np.mean(values))
            restored = {k: v for k, v in declaration.items() if k not in ('training_block', 'source_order')}
            restored.update(episode_ids=[r['episode_id'] for r in rr], returns=values)
            if config == 'original':
                original = restored
            else:
                mutants.append(restored)
        reconstructed = dict(block, starts=[r['start'] for r in ss], mutants=mutants,
                             original_episode_ids=original['episode_ids'], original_returns=original['returns'])
        require(io.digest(reconstructed) == pin['block_evidence_sha256'], 'Foreign block record changed during CSV conversion')
        source_checks.append({'training_block': number, 'source_member_sha256': pin['sha256'],
                              'block_evidence_sha256': pin['block_evidence_sha256'],
                              'lineage_sha256': pin['lineage_sha256'], 'episode_rows': sum(len(v) for v in [original['returns']] + [m['returns'] for m in mutants])})

    reader = io.EventReader(main_data / 'ordered_records')
    sid = provenance['block10_store_id']
    entry = reader.stores[sid]
    require(entry['store']['identity']['population_identity'] == provenance['population_identity'],
            'Final block population identity differs from imported blocks')
    require(entry['store']['execution_variant'] == 'C_explicit_msu_handoff', 'Wrong final native execution')
    block10, note = defaultdict(list), None
    base_controllers = set()
    for wrapper in reader.events(sid):
        row = wrapper['record']
        if row['record_type'] == 'note' and row.get('kind') == 'rlmutation_block':
            require(note is None, 'Duplicate final block evidence')
            note = row
        if row['record_type'] != 'episode':
            continue
        key = row['request']['key'].split('/')
        require(len(key) == 4 and key[:2] == ['rlmutation', 'block_10'], 'Unexpected final block episode request')
        require(row['training_block'] == 10 and row['budget_scope'] == 'native_evaluation', 'Wrong final block scope')
        require(row['process_error'] is None and row['oracle_eligible'] is True, 'Invalid final block score')
        require(row['request']['env_options'] == {}, 'Origin evaluation environment differs')
        require(row['start'] == row['request']['start'] and row['subject_id'] == row['request']['subject_id'],
                'Final block request linkage differs')
        require(row['episode_id'] not in episode_ids, 'Duplicate origin episode identity')
        episode_ids.add(row['episode_id'])
        base_controllers.add(row['numerical_evaluation']['original_controller_id'])
        block10[key[2]].append((int(key[3]), row))
    require(set(block10) == set(origin) and note is not None, 'Final block configurations differ')
    common_starts = None
    for config, records in block10.items():
        records.sort(key=lambda pair: pair[0])
        require([i for i, _ in records] == list(range(20)), 'Final block score suite incomplete')
        values = [r['return'] for _, r in records]
        require(np.isfinite(values).all(), 'Nonfinite final block score')
        ss = [r['start'] for _, r in records]
        require(common_starts is None or common_starts == ss, 'Final block starts differ across subjects')
        common_starts = ss
        identities = {(r['subject_id'], r['model_id']) for _, r in records}
        require(len(identities) == 1, 'Final block subject changed within suite')
        subjects[config, 10] = identities.pop()
        origin[config][10] = float(np.mean(values))
        if config == 'original':
            require(values == note['original_returns'] and [r['episode_id'] for _, r in records] == note['original_episode_ids'],
                    'Final original scores differ from block evidence')
            require(math.isclose(origin[config][10], note['original_mean_return'], rel_tol=1e-12, abs_tol=1e-12),
                    'Final original mean differs')
    require(len(episode_ids) == 2200, 'Origin episode count differs')
    source_start_keys = ('elapsed_steps', 'env_seed', 'omega', 'planner_seed', 'theta')
    recorded_starts = [{k: row[k] for k in source_start_keys} for row in common_starts]
    require(io.digest(recorded_starts) == note['starts']['sha256'], 'Final block retained start projection differs')
    origin = {key: [values[b] for b in range(1, 11)] for key, values in origin.items()}
    require(len(base_controllers) == 1, 'Native original controller definitions differ')
    execution = provenance['execution_identity']
    previous = execution['predecessor_execution_identity']
    require(execution['evaluation_policy'] == previous['evaluation_policy'], 'Imported evaluation policy differs')
    policy_id = io.digest(execution['evaluation_policy'])
    # These are the exact identity constructions in FastGuardedSubject and
    # _asset_bindings. Execution provenance changes the wrapper ID, not the model.
    controller_ids = [io.digest({'original_controller_id': next(iter(base_controllers)),
                      'evaluation_policy_id': policy_id, 'execution_identity': identity})
                      for identity in (previous, execution)]
    require(entry['store']['identity']['controller_id'] == controller_ids[1], 'Final controller identity differs')
    for number, lineage in lineages.items():
        for config, binding in lineage['asset_bindings'].items():
            require(binding['controller_id'] == controller_ids[0], 'Imported controller identity differs')
            require(binding['subject_id'] == io.digest({'model': binding['model_id'], 'controller': controller_ids[0]}),
                    'Imported subject identity construction differs')

    frozen = {key: main.get('FROZEN_NATIVE_SCORE_VECTORS/' + key) for key in
              ('score_suites', 'saved_first_order_tests', 'saved_boundary_search_tests', 'parameters')}
    vectors = code.score_vectors(frozen)
    for suite in frozen['score_suites']:
        require(subjects[suite['configuration'], suite['training_block']][1] == suite['model_id'],
                'Origin and non-origin evaluations do not share the same retained trained model')
        require(suite['subject_id'] == io.digest({'model': suite['model_id'], 'controller': controller_ids[1]}),
                'Non-origin subject does not match the final evaluation wrapper identity')
    params = frozen['parameters']
    require(params['evaluation_episodes'] == 20 and params['training_blocks'] == 10, 'Native score unit changed')
    rows, mismatches = [], []

    def refit(kind, config, index, env, left, right, saved):
        actual = code.native_refit(left, right, params['alpha'], params['effect_threshold'], params['minimum_source_power'])
        errors = code.comparison(actual, saved)
        mismatches.extend({'kind': kind, 'configuration': config, 'comparison_index': index, **error} for error in errors)
        rows.append({'kind': kind, 'configuration': config, 'comparison_index': index, 'environment': env,
                     'original_block_scores': left, 'comparison_block_scores': right,
                     'refit_status': 'MATCHES_SAVED_SOURCE_TEST' if not errors else 'REFIT_DISAGREEMENT_NOT_REPLACED',
                     **actual})

    origin_env = {'m': 1.0, 'l': 1.0}
    for config, tests in sorted(frozen['saved_first_order_tests'].items()):
        chosen = [test for test in tests if test['environment'] == origin_env]
        require(len(chosen) == 1, 'Origin source test missing or duplicated')
        refit('first_order_origin', config, chosen[0]['environment_index'], origin_env,
              origin['original'], origin[config], chosen[0])
    for i, saved in enumerate(frozen['saved_boundary_search_tests']):
        env = dict(zip(('m', 'l'), saved['values'], strict=True))
        key = code.cache_key('original', env)
        require(key in vectors, 'Boundary comparison score vector missing')
        refit('boundary_search', 'original', i, env, origin['original'], vectors[key], saved['source_test'])
    require(len(rows) == 38, 'Addendum comparison coverage differs')
    result = {
        'format': 'pendulum_native_origin_refit_validation_v1',
        'scope': 'Separate score-source refit addendum; the original v2 80-refit/38-held presentation remains historical bundle scope.',
        'experiments_started': False, 'raw_trajectories_replayed': False,
        'original_native_decisions_replaced': False, 'common_FR_family_expanded': False,
        'score_unit': 'Mean of 20 saved episode returns per retained trained block; ten blocks per group.',
        'original_refit_source_sha256': provenance['source_refit_sha256'],
        'summary': {'recovered_foreign_blocks': len(blocks), 'foreign_episode_scores': len(episodes),
                    'final_block_episode_scores': sum(len(rr) for rr in block10.values()),
                    'first_order_origin_refits': sum(r['kind'] == 'first_order_origin' for r in rows),
                    'boundary_search_refits': sum(r['kind'] == 'boundary_search' for r in rows),
                    'tests_matching_saved': sum(r['refit_status'] == 'MATCHES_SAVED_SOURCE_TEST' for r in rows),
                    'tests_with_mismatch': sum(r['refit_status'] != 'MATCHES_SAVED_SOURCE_TEST' for r in rows),
                    'field_mismatches': len(mismatches), 'native_kill_matches': len(rows) - sum(any(e['field'] == 'native_killed'
                        for e in mismatches if e['kind'] == row['kind'] and e['configuration'] == row['configuration']
                        and e['comparison_index'] == row['comparison_index']) for row in rows)},
        'foreign_source_checks': source_checks,
        'final_block_store_digest': entry['source_store_digest'],
        'final_block_canonical_records_sha256': entry['canonical_records_sha256'],
        'identity_checks': {'all_origin_and_nonorigin_model_ids_match': True,
                            'predecessor_and_final_evaluation_policies_equal': True,
                            'predecessor_controller_id': controller_ids[0],
                            'final_controller_id': controller_ids[1],
                            'distinct_wrapper_ids_reproduced_from_original_identity_formulas': True},
        'mismatches': mismatches,
        'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__},
        'limitations': [
            'Imported block returns are retained source-recorded scalar vectors, bound to the final population lineage. Their raw trajectories and native binaries are not reloaded here.',
            'The original Gaussian GLM independent-group convention is retained despite matched training seeds; the paired exact sign-flip value remains a separate diagnostic.',
            'A computed normal-tail p-value of zero is numerical underflow, not an exact zero probability.',
            'The addendum does not validate GLM assumptions, select new outcomes, create independent trained agents, or change the 342 common-FR comparison family.'
        ]
    }
    output.mkdir(parents=True)
    write_csv(output / 'native_38_additional_refits.csv', rows)
    write_csv(output / 'origin_block_scores.csv', [{'configuration': config, 'training_block': i,
              'episode_count': 20, 'mean_return': value} for config, values in sorted(origin.items()) for i, value in enumerate(values, 1)])
    (output / 'validation.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    require(not mismatches, 'Native refit differs from saved decisions; see validation.json')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--main-data', type=Path, required=True)
    parser.add_argument('--reporting-support', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = reproduce(args.data, args.main_data, args.reporting_support, args.output)
    print(json.dumps(result['summary'], indent=2))
