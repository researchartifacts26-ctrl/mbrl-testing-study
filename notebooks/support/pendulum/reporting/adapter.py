"""Reproduce the saved Pendulum analysis from CSV observations."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import csv
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import platform
import tempfile
import time

import csv_io
import source_io
import presentation


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n')


def guard(data, output, support, reference):
    for root in [data, support] + ([reference] if reference is not None else []):
        if root == output or root in output.parents or output in root.parents:
            raise ValueError('Output must be outside the data, support and reference directories')
    if output.exists():
        raise ValueError('Output must be a new directory')
    if len(output.parts) < 3:
        raise ValueError('Unsafe output directory')


def verify_sources(support):
    identity = json.loads((support / 'identity.json').read_text())
    for name, expected in identity['source_files'].items():
        if csv_io.sha(support / 'source' / name) != expected:
            raise ValueError('Original source changed: ' + name)
    return identity


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.reader(stream))


def comparable(value):
    if value.startswith("'"):
        value = value[1:]
    try:
        return json.loads(value)
    except ValueError:
        return value


def compare(output, reference, native_module):
    result = {'csv_files': [], 'csv_mismatches': [], 'figure_definitions': [], 'png_files': []}
    for actual in sorted(output.rglob('*.csv')):
        name = actual.relative_to(output).as_posix()
        expected = reference / name
        if not expected.exists():
            continue
        left, right = csv_rows(actual), csv_rows(expected)
        mismatch, roundoff = [], []
        if len(left) != len(right) or (left and right and left[0] != right[0]):
            mismatch.append({'reason': 'header_or_row_count', 'actual_rows': len(left), 'saved_rows': len(right)})
        else:
            for i, (a, b) in enumerate(zip(left[1:], right[1:], strict=True), 1):
                if len(a) != len(b):
                    mismatch.append({'row': i, 'reason': 'column_count'})
                    continue
                for j, (x, y) in enumerate(zip(a, b, strict=True)):
                    if x == y:
                        continue
                    try:
                        native_module.equivalent(comparable(x), comparable(y), name)
                    except (ValueError, TypeError):
                        mismatch.append({'row': i, 'column': left[0][j], 'actual': x, 'saved': y})
                    else:
                        roundoff.append({'row': i, 'column': left[0][j], 'actual': x, 'saved': y})
        item = {'path': name, 'rows': max(0, len(left) - 1),
                'byte_identical': actual.read_bytes() == expected.read_bytes(),
                'scientific_differences': len(mismatch), 'format_or_original_tolerance_differences': len(roundoff)}
        result['csv_files'].append(item)
        if mismatch:
            result['csv_mismatches'].append({'path': name, 'differences': mismatch[:30], 'total': len(mismatch)})
        if roundoff:
            item['format_or_original_tolerance_examples'] = roundoff[:5]
    expected_csv = {p.relative_to(reference).as_posix() for p in reference.rglob('*.csv')}
    generated_csv = {r['path'] for r in result['csv_files']}
    result['missing_csv_targets'] = sorted(expected_csv - generated_csv)
    for name in ('figures/figure_manifest.json', 'additional_pets/additional_figure_manifest.json'):
        expected, actual = reference / name, output / name
        a, b = json.loads(actual.read_text()), json.loads(expected.read_text())
        stripped = lambda rows: [{k: v for k, v in r.items() if k not in ('outputs', 'png_path')} for r in rows]
        result['figure_definitions'].append({'path': name, 'definitions': len(a), 'equal': stripped(a) == stripped(b)})
        for row in a:
            image = actual.parent / row['outputs']['png']['path']
            saved_image = expected.parent / row['outputs']['png']['path']
            result['png_files'].append({'path': image.relative_to(output).as_posix(),
                                        'byte_identical': image.read_bytes() == saved_image.read_bytes()})
    result['scientific_targets_match'] = (not result['csv_mismatches'] and not result['missing_csv_targets']
                                        and all(r['equal'] for r in result['figure_definitions']))
    result['all_png_bytes_match'] = all(r['byte_identical'] for r in result['png_files'])
    return result


def write_tables(output, product, analysis, prefix, evidence, native, guidance, panel, mod):
    save_rows, save = mod['harmonized_reports'].save_rows, mod['harmonized_reports'].save_dict_rows
    for folder in ('tables', 'full_precision', 'evidence'):
        (output / folder).mkdir(exist_ok=True)
    for table in product['tables']:
        save_rows(output / 'tables' / (table['id'] + '.csv'), table['columns'], table['rows'])
    dump(output / 'tables/publication_tables.json', product['tables'])
    for name, rows in analysis['tables'].items():
        label = ('historical_' if name in mod['closure_tables'].HISTORICAL_TABLES else '') + name
        save(output / 'full_precision' / (label + '.csv'), rows)
    for collection in (native['tables'], guidance['tables']):
        for name, rows in collection.items():
            rows = [dict(r) for r in rows]
            for row in rows:
                if 'source_gaussian_glm_statistic' in row:
                    row['p_value_numeric_state'] = 'STORED_NUMERICAL_UNDERFLOW_ZERO' if row.get('p_value') == 0 else 'FINITE_POSITIVE_STORED_P'
            save(output / 'full_precision' / (name + '.csv'), rows)
    for name in ('run_prefix_rows', 'prefix_summary_rows', 'first_failure_physical_rows', 'run_distinctness_rows'):
        save(output / 'full_precision' / (name + '.csv'), prefix[name])
    for name, rows in (('counterfactual_cases', evidence['counterfactual_cases']),
                       ('counterfactual_groups', evidence['counterfactual_groups']),
                       ('recorded_session_receipts', evidence['session_rows']),
                       ('recorded_store_costs', evidence['timing_rows']),
                       ('independent_fixed_panel', panel),
                       ('independent_fixed_panel_cases', product['_panel_cases'])):
        save(output / 'full_precision' / (name + '.csv'), rows)


def build(data_dir, output_dir, reference_dir=None, support_dir=None):
    started = time.perf_counter()
    elapsed = {}
    support = Path(support_dir or Path(__file__).parent).resolve()
    data, output = Path(data_dir).resolve(), Path(output_dir).resolve()
    reference = Path(reference_dir).resolve() if reference_dir else None
    guard(data, output, support, reference)
    identity = verify_sources(support)
    saved, store, provenance = source_io.inputs(data)
    mod = source_io.modules(support)
    output.mkdir(parents=True, exist_ok=False)
    print('Recalculating run, native, return and physical-prefix records from CSV', flush=True)
    phase = time.perf_counter()
    analysis, prefix, source_check = source_io.analysis_from_csv(data, mod, saved['FROZEN_NATIVE_SCORE_VECTORS.json'],
        emit=lambda message: print(message, flush=True))
    elapsed['ordered_record_reductions_seconds'] = time.perf_counter() - phase
    checkpoint = output / '_calculated'
    dump(checkpoint / 'analysis.json', analysis)
    dump(checkpoint / 'prefix.json', prefix)
    dump(checkpoint / 'source_check.json', source_check)
    dump(checkpoint / 'elapsed.json', elapsed)
    phase = time.perf_counter()
    evidence, native, guidance, native_result, fixed_panel, statistics, comparison = source_io.current_inputs(saved, store, analysis, prefix, mod)
    elapsed['native_normalized_reductions_seconds'] = time.perf_counter() - phase
    # Deterministic JSON is a temporary I/O adapter for unchanged source routines.
    # The scientific counts have just been reconstructed from the CSV records.
    with tempfile.TemporaryDirectory(prefix='pendulum_reporting_') as folder:
        temporary = Path(folder)
        stat_path = temporary / 'FROZEN_STATISTICAL_INPUTS.json'
        stat_path.write_text(csv_io.canonical(statistics) + '\n')
        expected_stat = provenance['documents']['FROZEN_STATISTICAL_INPUTS.json']['source_sha256']
        if csv_io.sha(stat_path) != expected_stat:
            raise ValueError('Fresh counts and saved provenance do not reconstruct the original statistical input')
        print('Calculating original source/runtime overlap and source-only sensitivity', flush=True)
        phase = time.perf_counter()
        with redirect_stdout(io.StringIO()):
            mod['close_runtime_overlap'].run(stat_path, output / 'statistics')
        elapsed['common_inference_seconds'] = time.perf_counter() - phase
        stats = json.loads((output / 'statistics/HARDWARE_OVERLAP_STATISTICS.json').read_text())
        score_path = temporary / 'FROZEN_NATIVE_SCORE_VECTORS.json'
        score_path.write_text(csv_io.canonical(saved['FROZEN_NATIVE_SCORE_VECTORS.json']) + '\n')
        expected_scores = provenance['documents']['FROZEN_NATIVE_SCORE_VECTORS.json']['source_sha256']
        if csv_io.sha(score_path) != expected_scores:
            raise ValueError('Native-score CSV does not reconstruct the source observations')
        print('Refitting the original supported native score tests', flush=True)
        phase = time.perf_counter()
        with redirect_stdout(io.StringIO()):
            refits = mod['refit_native_scores'].run(score_path, output / 'native_score_refits')
        mod['replicate'].validate_native_refits(refits)
        elapsed['native_score_refits_seconds'] = time.perf_counter() - phase
    phase = time.perf_counter()
    mod['recompute_native_tables']._write_result(output / 'native_recomputation', native_result)
    product, derived, ev, panel = mod['closure_tables'].build(analysis, comparison, prefix,
        saved['SOURCE_DEFINITION_SETTINGS.json'], evidence, native, guidance, stats, fixed_panel)
    presentation.apply(product, analysis, prefix, evidence, native, guidance, stats, fixed_panel)
    product['_panel_cases'] = fixed_panel['case_rows']
    write_tables(output, product, analysis, prefix, evidence, native, guidance, panel, mod)
    dump(output / 'evidence/NORMALIZED_EVIDENCE_RECOMPUTATION.json', ev)
    dump(output / 'evidence/PREFIX_EVIDENCE.json', prefix)
    print('Rendering the original publication figures', flush=True)
    mod['harmonized_figures'].build_figures(product, output / 'figures')
    source_io.additional_figures(mod['closure_reporting'], analysis, native, output / 'additional_pets', presentation.additional_caption)
    elapsed['publication_tables_and_figures_seconds'] = time.perf_counter() - phase
    validation = {'status': 'calculated_from_saved_csv', 'source_record_checks': source_check,
        'source_archive': identity['source_archive'], 'original_scientific_source_hashes_verified': True,
        'cached_publication_tables_used_as_calculation_inputs': False,
        'runtime': {'python': platform.python_version(), 'platform': platform.platform(),
                    'packages': {p: importlib.metadata.version(p) for p in ('numpy', 'scipy', 'matplotlib', 'reportlab', 'Pillow')}},
        'native_score_refits': refits['summary'],
        'recalculated_run_rows': len(analysis['tables']['run_metrics']),
        'common_candidate_runs': sum(r['comparison_candidate'] for r in analysis['tables']['run_metrics']),
        'publication_tables': len(product['tables']),
        'native_scope': {'pair_tests': native_result['native_fisher_and_mcnemar_pair_tests_recomputed'],
            'saved_GLM_arithmetic_checks': native_result['native_glm_arithmetic_checks_from_saved_z'],
            'boundary_arithmetic_checks': native_result['native_boundary_search_arithmetic_checks'],
            'full_native_training_reexecuted': False},
        'saved_projection_scope': 'All retained projected events are recalculated; the original omission markers remain. Full trajectories and omitted training assets are not reconstructed.',
        'figure_scope': 'Current saved Pendulum v2 outputs; final manuscript selection is pending.'}
    if reference:
        phase = time.perf_counter()
        validation['comparison'] = compare(output, reference, mod['recompute_native_tables'])
        elapsed['target_comparison_seconds'] = time.perf_counter() - phase
        c = validation['comparison']
        validation['status'] = ('matched_saved_outputs' if c['scientific_targets_match'] and c['all_png_bytes_match']
            else 'matched_saved_scientific_outputs_png_bytes_differ' if c['scientific_targets_match'] else 'review_required')
    elapsed['total_seconds'] = time.perf_counter() - started
    validation['elapsed'] = elapsed
    dump(output / 'validation.json', validation)
    print(json.dumps({'status': validation['status'], 'output': str(output),
        'csv_targets': len(validation.get('comparison', {}).get('csv_files', [])),
        'publication_tables': len(product['tables'])}), flush=True)
    return validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--reference-dir', type=Path)
    args = parser.parse_args()
    result = build(args.data_dir, args.output_dir, args.reference_dir)
    if result['status'] == 'review_required':
        raise SystemExit('Saved-output differences require review; see validation.json')


if __name__ == '__main__':
    main()
