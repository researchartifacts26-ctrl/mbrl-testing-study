"""Recalculate LunarLander tables and figures from saved CSV measurements."""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import copy
import csv
import importlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import types

from csv_io import Store, digest, sha


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def clone(function, **bindings):
    copied = types.FunctionType(function.__code__, {**function.__globals__, **bindings},
                                function.__name__, function.__defaults__, function.__closure__)
    copied.__kwdefaults__ = function.__kwdefaults__
    return copied


def equal(left, right):
    if type(left) is bool or type(right) is bool:
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(left, right, abs_tol=1e-10, rel_tol=1e-10)
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(equal(x, y) for x, y in zip(left, right))
    return left == right


def require_equal(left, right, label):
    if not equal(left, right):
        raise ValueError("Saved measurement mismatch: " + label)


def count_word(value):
    small = ('zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine',
             'ten', 'eleven', 'twelve', 'thirteen', 'fourteen', 'fifteen', 'sixteen',
             'seventeen', 'eighteen', 'nineteen')
    return small[value] if 0 <= value < len(small) else str(value)


def asset_costs(store, module):
    documents = {row['path']: row for row in store.get('native_asset_metadata')}
    with tempfile.TemporaryDirectory(prefix='lunarlander_metadata_') as directory:
        root = Path(directory)
        for name in documents:
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

        def read(path, base):
            row = documents[path.relative_to(base).as_posix()]
            return copy.deepcopy(row['value']), copy.deepcopy(row['source'])

        return clone(module.collect_native_asset_metadata, _read=read)(root)


def native_pairs(data, store):
    bindings = data['native_summary_direct_bindings']
    selected = defaultdict(list)
    for row in bindings:
        if row['framework'] in ('RLMutation', 'μPRL'):
            selected[row['framework'], row['tester_rep']].append(row)
    candidates = store.get('native_training_pair_files') + store.get('muprl_final_pair_files')
    records, origins = [], []
    for (framework, repetition), group in sorted(selected.items()):
        expected = sorted(group, key=lambda row: row['record_index'])
        matches = []
        for candidate in candidates:
            value = candidate['value']
            if value.get('framework') != framework or value.get('tester_rep') != repetition:
                continue
            rows = value['records']
            if len(rows) == len(expected) and all(digest(row) == ref['summary_sha256'] for row, ref in zip(rows, expected)):
                matches.append(candidate)
        if not matches or len({digest(row['value']) for row in matches}) != 1:
            raise ValueError(f"Missing or conflicting saved pair inventory: {framework}/{repetition}")
        chosen = matches[0]
        origins.append({'framework': framework, 'tester_rep': repetition, 'path': chosen['path'],
                        'source_sha256': chosen['sha256'], 'records': len(expected)})
        for row, binding in zip(chosen['value']['records'], expected):
            records.append({**{k: binding[k] for k in ('framework', 'condition', 'tester_rep', 'unit_id',
                                                     'record_category', 'record_index', 'claim')},
                            'decision_unit': row.get('unit'), 'record': row})
    return records, origins


def population_record(row, native=None):
    result = {key: row[key] for key in ('population_verdict_id', 'operator', 'point', 'native_alarm',
             'killable', 'killability_rate', 'killing_rates', 'sensitivity', 'triviality_diagnostic',
             'triviality_established', 'likely_equivalent_within_declared_exposure')}
    result.update(status=row['procedure_status'], independent_pairs=row['declared_independent_pairs'],
                  required_pairs=row['required_pairs'], training_pairs=row['declared_training_pairs'],
                  paired_signflip_p_value=row['raw_paired_signflip_p_value'],
                  multiplicity=row['saved_multiplicity_note'], reason=row['saved_reason'])
    if native is not None:
        result['native'] = native
    return result


def native_calculations(data, store, statistics_module, review_module, continuation):
    pairs, origins = native_pairs(data, store)
    populations = copy.deepcopy(data['native_population_outcomes'])
    originals = copy.deepcopy(populations)
    rules = {row['population_verdict_id']: row for row in store.get('native_statistical_verification')}
    wrappers = list(pairs)
    for row in populations:
        native = rules[row['population_verdict_id']]['saved_native'] if row['framework'] == 'RLMutation' else None
        wrappers.append({**{key: row[key] for key in ('framework', 'condition', 'tester_rep', 'unit_id',
                         'record_category', 'record_index', 'claim', 'decision_unit')},
                         'record': population_record(row, native)})
    statistics = statistics_module.review_native_statistics(wrappers, data['execution_coverage'])
    if statistics['issues'] or any(not row['arithmetic_verified'] for row in statistics['verification_rows']):
        raise ValueError('Recorded RLMutation statistics do not reproduce')
    by_id = {row['population_verdict_id']: row for row in statistics['verification_rows']}
    mapping = {'raw_p_value': 'p_value', 'native_killed': 'native_killed', 'native_status': 'status',
               'cohen_d': 'cohen_d', 'mean_difference': 'mean_difference', 'source_artifact_power': 'source_artifact_power',
               'corrected_two_group_power': 'corrected_two_group_power', 'source_ratio_kill_fraction': 'source_ratio_kill_fraction',
               'source_ratio_killed': 'source_ratio_killed', 'ratio_undefined_reason': 'ratio_undefined_reason'}
    muprl_populations, comparisons = [], []
    for repetition in sorted({row['tester_rep'] for row in populations if row['framework'] == 'μPRL'}):
        raw_pairs = [row['record'] for row in pairs if row['framework'] == 'μPRL' and row['tester_rep'] == repetition]
        saved = [row['record'] for row in wrappers if row['framework'] == 'μPRL' and
                 row['tester_rep'] == repetition and row['record_category'] == 'population_decisions']
        new_populations, new_comparisons = continuation.population_audit(raw_pairs, saved, repetition)
        muprl_populations.extend(new_populations)
        comparisons.extend(new_comparisons)
    muprl_by_id = {row['population_verdict_id']: row for row in muprl_populations}
    for row in populations:
        if row['framework'] == 'RLMutation':
            result = by_id[row['population_verdict_id']]
            for output_key, source_key in mapping.items():
                row[output_key] = result['recomputed_native'].get(source_key)
            row['raw_paired_signflip_p_value'] = result['recomputed_paired_signflip_p_value']
            row['native_alarm'] = result['recomputed_native'].get('native_killed')
            row['linked_pair_record_count'] = result['input_pair_record_count']
            row['exact_pair_summary_membership_verified'] = result['exact_membership_verified']
        else:
            result = muprl_by_id[row['population_verdict_id']]
            row.update(killability_rate=result['replay']['rate'], killable=result['killable'],
                       killing_rates={key: result[key]['rate'] for key in ('weak', 'strong')},
                       sensitivity=result['sensitivity'], native_alarm=result['native_alarm'],
                       triviality_diagnostic=result['triviality_diagnostic'],
                       triviality_established=result['triviality_established'],
                       likely_equivalent_within_declared_exposure=not result['killable'])
    require_equal(populations, originals, 'native population values')
    data['native_population_outcomes'] = populations
    data['native_statistics_verification'] = statistics['verification_rows']
    data['native_population_multiplicity'] = statistics['multiplicity']
    binary = copy.deepcopy(data['muprl_continuation_binary_comparisons'])
    for row in binary:
        row.update(continuation.binary_vectors(row['original_failure_vector'], row['mutant_failure_vector']))
    require_equal(binary, data['muprl_continuation_binary_comparisons'], 'continuation binary comparisons')
    data['muprl_continuation_binary_comparisons'] = binary
    denominators = [copy.deepcopy(muprl_by_id[row['population_verdict_id']])
                    for row in data['muprl_continuation_population_denominators']]
    require_equal(denominators, data['muprl_continuation_population_denominators'], 'continuation population denominators')
    data['muprl_continuation_population_denominators'] = denominators
    return statistics, muprl_populations, comparisons, origins


def statement_body(module, name):
    return next(node.body for node in ast.parse(Path(module.__file__).read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name == name)


def assigned(node, name):
    return isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == name
                                               for target in node.targets)


class NativeCountInput(ast.NodeTransformer):
    def visit_Call(self, node):
        if (isinstance(node.func, ast.Name) and node.func.id == 'sum' and len(node.args) == 1
                and isinstance(node.args[0], ast.GeneratorExp)
                and any(isinstance(x.iter, ast.Name) and x.iter.id == 'decisions' for x in node.args[0].generators)):
            return ast.copy_location(ast.Subscript(value=ast.Name(id='native_counts', ctx=ast.Load()),
                                                  slice=ast.Name(id='fw', ctx=ast.Load()), ctx=ast.Load()), node)
        return self.generic_visit(node)


def tables_from_measurements(data, store, metadata, report, statistics, assets):
    manifest = metadata['frozen_manifest']
    native_review = store.get('native_summary_review')
    native_review['native_populations'] = data['native_population_outcomes']
    assessment = {'framework_summary': data['native_assessment_framework_summary'],
                  'reference_crosstabs': data['native_assessment_reference_crosstabs'],
                  'reference_rules': data['native_assessment_reference_rules']}
    metrics, coverage = data['run_metrics'], data['execution_coverage']
    units = [{key: row[key] for key in ('unit_id', 'framework', 'condition', 'tester_rep')} for row in coverage]
    by_id = {row['unit_id']: row for row in metrics}
    products = [{'unit': unit, 'metrics': by_id[unit['unit_id']]} for unit in units]
    native_counts = {row['framework']: row['compact_decision_records'] for row in assessment['framework_summary']}
    namespace = {**vars(report), 'manifest': manifest, 'metrics': metrics, 'coverage': coverage,
                 'products': products, 'native_assets': assets, 'native_assessment': assessment,
                 'native_review': native_review, 'statistics': statistics, 'data_tables': data,
                 'matched': data['matched_run_effects'], 'types': data['failure_types'],
                 'stage_summary': report._pool(data['fault_stages'], ('condition', 'stage')),
                 'fidelity': metadata['fidelity'], 'native_counts': native_counts,
                 'plan': {'saved_report_bindings': store.get('saved_report_freshness')},
                 'combined': lambda key: data['budget_prefixes'] if key == 'prefixes' else data[key]}
    statements = statement_body(report, 'build_report_from_products')
    start = next(i for i, node in enumerate(statements) if assigned(node, 'fw_scope'))
    end = next(i for i, node in enumerate(statements) if assigned(node, 'specs'))
    block = NativeCountInput().visit(ast.Module(body=copy.deepcopy(statements[start:end]), type_ignores=[]))
    ast.fix_missing_locations(block)
    exec(compile(block, report.__file__, 'exec'), namespace)
    return namespace['tables']


def publication_metadata(tables, data, store, metadata):
    template = copy.deepcopy(metadata['table_text'])
    manifest, provenance = metadata['frozen_manifest'], metadata['amendment_provenance']
    coverage = data['execution_coverage']
    run = store.get('muprl_continuation_run_result')
    runtime = store.get('muprl_runtime_receipt')
    amendment = store.get('muprl_amendment')
    targets = run['units']
    new_decisions = sum(row['new_committed_decision_events'] for row in targets)
    new_episodes = sum(row['new_committed_episode_events'] for row in targets)
    target_word = count_word(len(targets))
    target_ids = {row['unit_id'] for row in targets}
    unresolved = sum(row['unresolved_physical_attempts'] for row in coverage if row['unit_id'] in target_ids)
    values = {'Reporting identity': provenance['reporting_id'], 'Campaign': manifest['study_id'],
              'Subject': manifest['subject_id'], 'Captured primary units': len(coverage),
              'Head-complete units': sum(row['head_complete'] is True for row in coverage),
              'Primary-endpoint-complete units': sum(row['primary_endpoint_complete'] is True for row in coverage),
              'Amendment': f"{len(targets)} units;{new_episodes} new episodes;{new_decisions} new native decisions"}
    for row in template['T1']:
        row['value'] = values[row['item']]
        if row['item'] == 'Campaign':
            row['scope'] = f'Frozen source identity retained; {target_word}-unit cap amendment separately recorded'
        elif row['item'] == 'Captured primary units':
            row['scope'] = f'Prior checked export plus {target_word} exact returned extensions; no new{len(coverage)}-unit live audit'
        elif row['item'] == 'Amendment':
            row['scope'] = (f"Original cap{amendment['old_physical_cap']}; authorized cap{amendment['fixed_amended_physical_cap']} "
                            f'only for {target_word} listed μPRL units; {count_word(unresolved)} prior unknown attempts remain charged')
    tables['T1'] = template['T1']
    for row in tables['T3']:
        row['source'] = f'captured verified unit products; {target_word} explicitly audited returned extensions'
    for row in tables['T5']:
        if row['endpoint'] == 'Execution completion':
            row['denominator'] = f'{len(coverage)} planned primary units'
    tables['S19'] = template['S19']
    for row in tables['S19']:
        if row['item'] == 'Export-based amendment scope':
            row['effect'] = (f'{target_word.capitalize()} final μPRL units and native cache binding resolution are integrated; '
                             f'omitted large native datasets and{len(coverage)-len(targets)} live heads were not reread')
    direct, derived = len(data['native_summary_direct_bindings']), len(data['native_summary_derived_bindings'])
    audit_values = {'prior830-unit verification': len(coverage), 'targeted continuation verification': len(targets),
                    'native cache binding resolution': f'{direct}direct +{derived}derived',
                    'source_snapshot': provenance['amended_analysis_id'], 'binary_model_replication': None,
                    'root_adapter': None}
    for row in template['S20']:
        row['value'] = audit_values[row['item']]
        if row['item'] == 'targeted continuation verification':
            row['scope'] = f'Exact old prefixes,{new_episodes} new episodes,{new_decisions}new decisions and final states checked'
        elif row['item'] == 'native cache binding resolution':
            row['scope'] = f'{direct-new_decisions}prior direct records plus{new_decisions}raw additions; derived populations use exact member multisets'
        elif row['item'] == 'source_snapshot':
            row['scope'] = f'No global filesystem snapshot or fresh{len(coverage)}-head equality claimed'
    tables['S20'] = template['S20']
    for row in tables['S14']:
        if row['view'] == 'tester_invocation_lower_bound' and row['group'] == 'μPRL':
            row['scope'] += f'; {target_word} CPU amended-continuation invocations are separately identified and not a hardware-comparable speed benchmark'
    tables['S21'].extend([
        {'setting': 'amended_continuation.execution_device', 'value': runtime['execution_device'], 'source': 'returned RUNTIME_RECEIPT; separate from earlier mixed-device workload'},
        {'setting': 'amended_continuation.physical_cap', 'value': amendment['fixed_amended_physical_cap'], 'source': f'authorized {target_word}-unit amendment; original scientific config retained'},
        {'setting': 'amended_continuation.controller_native_mutant_training_updates', 'value': runtime['new_controller_optimizer_updates'], 'source': 'frozen reused assets; small failure-predictor calibration remains part of executed method'},
    ])
    for row in tables['S22']:
        row['rows'] = len(tables[row['id']])
        row['status'] = 'export_based_amendment_with_explicit_snapshot_scope'
    return tables


def compare_rows(expected, observed, label, allow_runtime=False):
    differences = []
    if len(expected) != len(observed):
        differences.append({'field': 'row_count', 'saved': len(expected), 'calculated': len(observed)})
    metadata = []
    for index, (left, right) in enumerate(zip(expected, observed)):
        for key in left.keys() | right.keys():
            if not equal(left.get(key), right.get(key)):
                item = {'row': index, 'field': key, 'saved': left.get(key), 'calculated': right.get(key)}
                if allow_runtime and key == 'value' and str(left.get('setting', '')).startswith('reporting.'):
                    metadata.append(item)
                else:
                    differences.append(item)
    return {'file': label, 'rows': len(observed), 'mismatches': differences, 'runtime_metadata_differences': metadata}


def compare_figures(expected, observed):
    keys = ('id', 'title', 'status', 'reason', 'row_key', 'rows', 'columns', 'framework_order',
            'cells', 'numeric_cells', 'missing_cells', 'value_kind', 'scale', 'font', 'palette',
            'missing_color', 'png_dpi', 'width_inches', 'panels', 'panel_selection')
    return compare_rows([{key: row[key] for key in keys} for row in expected],
                        [{key: row[key] for key in keys} for row in observed], 'figure_manifest.json')


def build(data_dir, output_dir, reference_dir=None, support_dir=None):
    data_root, output = Path(data_dir).resolve(), Path(output_dir).resolve()
    support = Path(support_dir).resolve() if support_dir else Path(__file__).resolve().parent
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Use a new or empty output directory')
    if any(output == p or output in p.parents or p in output.parents for p in (data_root, support)):
        raise ValueError('Output overlaps inputs or support')
    for name, expected in json.loads((support / 'identity.json').read_text()).items():
        if sha(support / name) != expected:
            raise ValueError('Original support source changed: ' + name)
    receipt = json.loads((data_root / 'provenance.json').read_text())
    for name, pin in receipt['files'].items():
        if sha(data_root / name) != pin['sha256']:
            raise ValueError('Saved CSV changed: ' + name)
    sys.path.insert(0, str(support / 'source'))
    try:
        saved = importlib.import_module('build_lunar_amended_publication')
        report = importlib.import_module('lunar_reporting.report')
        stats = importlib.import_module('lunar_reporting.statistics')
        asset_module = importlib.import_module('lunar_reporting.native_assets')
        native_stats = importlib.import_module('lunar_reporting.native_statistics_review')
        native_review = importlib.import_module('lunar_reporting.native_review')
        continuation = importlib.import_module('continuation_audit')
        renderer = load_module('lunarlander_saved_renderer', support / 'source/published_render.py')
        data = {Path(name).stem: saved.read_csv(data_root / name) for name in receipt['files']}
        store = Store(data_root / 'structured')
        metadata = {p.stem: json.loads(p.read_text()) for p in (support / 'metadata').glob('*.json')}
        output.mkdir(parents=True, exist_ok=True)
        numerical = output / 'numerical'
        numerical.mkdir(exist_ok=True)
        statistics = stats.analyze_metrics(data['run_metrics'], metadata['frozen_manifest']['scientific_config']['analysis'])
        for key in ('aggregates', 'pairwise', 'omnibus', 'efficiency', 'correlations', 'gaps'):
            data['statistics_' + key] = statistics[key]
        saved.write_json(numerical / 'statistical_analysis.json', statistics)
        assets = asset_costs(store, asset_module)
        data.update(native_unique_training_costs=assets['assets'], native_recovery_receipts=assets['receipts'],
                    shared_calibration_costs=assets['shared_calibrations'])
        saved.write_json(numerical / 'native_asset_cost_review.json', assets)
        native, populations, counts, pair_origins = native_calculations(data, store, native_stats, native_review, continuation)
        saved.write_json(numerical / 'native_statistical_verification.json', native)
        saved.write_csv(numerical / 'muprl_recalculated_populations.csv', populations)
        saved.write_csv(numerical / 'muprl_recalculated_pair_counts.csv', counts)
        data['fault_stage_summary'] = report._pool(data['fault_stages'], ('condition', 'stage'))
        tables = tables_from_measurements(data, store, metadata, report, statistics, assets)
        tables = publication_metadata(tables, data, store, metadata)
        for name, rows in data.items():
            saved.write_csv(numerical / (name + '.csv'), rows)
        for name, rows in tables.items():
            saved.write_csv(output / 'tables' / (name + '.csv'), rows)
        specifications = report._figure_specs(data['run_metrics'], data['matched_run_effects'],
                                             data['fault_stages'], data['failure_types'])
        for specification in specifications.values():
            specification.pop('column_labels', None)
        figures = [renderer.render_heatmap(output / 'figures', name, specifications[name]) for name in renderer.FIGURE_TITLES]
        saved.write_json(output / 'figure_manifest.json', figures)
        comparisons, figure_checks, figure_definitions = [], [], None
        complete_statistics_equal = None
        if reference_dir:
            reference = Path(reference_dir)
            complete_statistics_equal = equal(json.loads((reference / 'numerical' / 'statistical_analysis.json').read_text()), statistics)
            figure_definitions = compare_figures(json.loads((reference / 'figures' / 'figure_manifest.json').read_text()), figures)
            for name, rows in tables.items():
                comparisons.append(compare_rows(saved.read_csv(reference / 'tables' / (name + '.csv')), rows,
                                                'tables/' + name + '.csv', allow_runtime=name == 'S21'))
            for name, rows in data.items():
                target = reference / 'numerical' / (name + '.csv')
                if target.is_file():
                    comparisons.append(compare_rows(saved.read_csv(target), rows, 'numerical/' + name + '.csv'))
            for item in figures:
                name = item['id']
                target = reference / 'figures' / (name + '_MuZero_Lunar_Lander.csv')
                actual = output / 'figures' / target.name
                comparisons.append(compare_rows(saved.read_csv(target), saved.read_csv(actual), 'figures/' + target.name))
                for panel in item['panels']:
                    filename = panel['files']['png']
                    figure_checks.append({'figure': name, 'panel': panel['panel'],
                                          'png_byte_equal': sha(reference / 'figures' / filename) == sha(output / 'figures' / filename)})
        mismatches = sum(len(row['mismatches']) for row in comparisons)
        definitions_differ = bool(figure_definitions and figure_definitions['mismatches'])
        failed = bool(mismatches or definitions_differ or complete_statistics_equal is False)
        images_differ = any(not row['png_byte_equal'] for row in figure_checks)
        status = ('mismatch' if failed else 'matched_numeric_outputs_image_bytes_differ' if images_differ
                  else 'matched_saved_outputs' if reference_dir else 'generated_not_target_compared')
        validation = {'status': status,
                      'scientific_field_mismatches': mismatches, 'comparisons': comparisons, 'figure_checks': figure_checks,
                      'complete_statistics_equal': complete_statistics_equal, 'figure_definition_comparison': figure_definitions,
                      'input_run_measurements': len(data['run_metrics']), 'native_pair_origins': pair_origins,
                      'rlmutation_populations_recomputed': native['arithmetic_verified_populations'],
                      'muprl_populations_recomputed': len(populations), 'muprl_suite_comparisons_recomputed': len(counts),
                      'native_asset_documents_reduced': len(store.get('native_asset_metadata')),
                      'native_decision_scope': 'Full omitted native decision/assessment datasets are not reconstructed. Native grouped-count inputs retain their saved claim/unit scope; population arithmetic uses hash-bound original training-pair records.',
                      'common_scope': 'Original aggregation and tests from saved per-run measurements; no omitted event/trajectory or model replay.',
                      'figure_scope': 'Every numeric figure cell is recalculated using the original baseline figure reductions. Captions describe this calculation rather than the old carried-forward amendment procedure.',
                      'new_experiments': False, 'original_scientific_sources_modified': False,
                      'final_supplement_and_manuscript_selection': 'pending'}
        saved.write_json(output / 'validation.json', validation)
        if failed:
            raise ValueError('Saved output mismatch; see validation.json')
        return validation
    finally:
        sys.path.remove(str(support / 'source'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--reference-dir')
    parser.add_argument('--support-dir')
    result = build(**vars(parser.parse_args()))
    print(json.dumps({key: value for key, value in result.items() if key not in ('comparisons', 'native_pair_origins')}, indent=2))
