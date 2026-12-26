"""CSV inputs and bounded calls to the unchanged saved Pendulum analysis."""

from __future__ import annotations

import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from csv_io import EventReader, Store, canonical, sha


def modules(support):
    root = Path(support) / 'source'
    sys.path[:0] = [str(root / 'code'), str(root / 'audit_tools')]
    import publication_reports
    import distribution_core
    import scientific_core
    import derive_prefixes
    import close_evidence
    import closure_tables
    import fixed_panel
    import harmonized_reports
    import harmonized_figures
    import closure_reporting
    import close_runtime_overlap
    import recompute_native_tables
    import refit_native_scores
    import replicate
    return locals()


def original_statements(module, start, end, local):
    """Execute an original statement range without its file-writing wrapper."""
    tree = ast.parse(Path(module.__file__).read_text())
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    selected = {node for node in ast.walk(tree) if isinstance(node, ast.stmt)
                and node.lineno >= start and node.end_lineno <= end}
    body = [node for node in selected if parents.get(node) not in selected]
    body.sort(key=lambda node: node.lineno)
    if not body or body[0].lineno != start or body[-1].end_lineno != end:
        raise ValueError('Original analysis range changed')
    namespace = dict(module.__dict__)
    namespace.update(local)
    exec(compile(ast.Module(body=body, type_ignores=[]), module.__file__, 'exec'), namespace)
    return namespace


def inputs(data_dir):
    root = Path(data_dir)
    provenance = json.loads((root / 'provenance.json').read_text())
    store = Store(root / 'normalized')
    result = {name: {key: store.get(name[:-5] + '/' + key) for key in entry['keys']}
              for name, entry in provenance['documents'].items()}
    return result, store, provenance


def analysis_from_csv(data_dir, mod, score_input=None, emit=print):
    reader = EventReader(Path(data_dir) / 'ordered_records')
    summaries, prefix_by_store = [], {}
    counts = Counter()
    score_checks = 0
    expected_scores = ({r['episode_id']: r for suite in score_input['score_suites'] for r in suite['episodes']}
                       if score_input else {})
    for i, (sid, entry) in enumerate(reader.stores.items()):
        wrappers = list(reader.events(sid))
        counts.update(w['record']['record_type'] for w in wrappers)
        if score_input and sid == score_input['source_store_id']:
            for wrapper in wrappers:
                record = wrapper['record']
                if record.get('episode_id') not in expected_scores:
                    continue
                expected = expected_scores[record['episode_id']]
                actual = {key: record[key] for key in ('episode_id', 'request_id', 'model_id', 'subject_id')}
                actual.update(episode_return=record['return'],
                    event_index=wrapper['provenance']['event_index'],
                    raw_chunk_sha256=wrapper['provenance']['raw_chunk_sha256'],
                    start_sha256=hashlib.sha256(canonical(record['start']).encode()).hexdigest())
                if any(canonical(value) != canonical(expected[key]) for key, value in actual.items()):
                    raise ValueError('Native score observation differs from original CSV event')
                score_checks += 1
        summary = mod['distribution_core'].summarize_store(entry['store'], iter(wrappers))
        summaries.append(summary)
        reference = mod['scientific_core']._run_row(summary)
        if reference['comparison_candidate']:
            prefix_by_store[sid] = mod['derive_prefixes'].summarize_candidate(entry['store'], iter(wrappers), reference)
        if (i + 1) % 100 == 0:
            emit('Calculated ordered-record summaries: %d/%d stores' % (i + 1, len(reader.stores)))
    # Original generate_reports numerical construction, before rendering/export.
    namespace = original_statements(mod['publication_reports'], 495, 518, {'summaries': summaries})
    analysis = namespace['analysis']
    analysis['summary']['episode_scalar_rows_exported'] = counts['episode']
    figure_defs = []
    for name, title, unit, plot, rows in (
        ('task_failure_rates', 'Mean run-level task-failure rate', 'percent of generated eligible tests',
         mod['publication_reports'].fr_figure, analysis['tables']['run_failure_rate_intervals']),
        ('cem_return_distributions', 'CEM reverse-elite return distributions', '200-step base task return',
         mod['publication_reports'].cem_figure, analysis['tables']['return_distribution_groups']),
        ('threshold_sensitivity', 'Fixed-saved-case oracle sensitivity', 'mean run-level failure percent',
         mod['publication_reports'].threshold_figure, analysis['tables']['threshold_sensitivity_groups'])):
        svg, _ = plot(rows)
        if svg is not None:
            figure_defs.append({'file': 'figures/' + name + '.svg', 'data': 'figures/' + name + '_data.csv',
                                'title': title, 'unit': unit})
    analysis['figures'] = figure_defs
    candidates = [r for r in analysis['tables']['run_metrics'] if r['comparison_candidate']]
    if set(prefix_by_store) != {r['store_id'] for r in candidates}:
        raise ValueError('Whole-run candidate set differs after cross-store checks')
    pp, ff, dd = [], [], []
    for run in candidates:
        part, first, distinct = prefix_by_store[run['store_id']]
        pp.extend(part)
        ff.append(first)
        dd.append(distinct)
    order = lambda r: (r['framework'], r['condition'], r['tester_rep'], r.get('prefix_budget', 0))
    prefix = {'version': mod['derive_prefixes'].VERSION,
              'run_prefix_rows': sorted(pp, key=order),
              'first_failure_physical_rows': sorted(ff, key=order),
              'run_distinctness_rows': sorted(dd, key=order),
              'prefix_summary_rows': mod['derive_prefixes'].aggregated_prefixes(pp)}
    prefix['summary'] = {
        'candidate_runs': len(candidates), 'prefix_rows': len(pp),
        'charged_evaluation_count_distribution': {str(k): v for k, v in sorted(Counter(r['charged_evaluation_executions'] for r in dd).items())},
        'prefix_attained_runs': {str(n): sum(r['prefix_budget'] == n and r['prefix_attained'] for r in pp) for n in mod['derive_prefixes'].PREFIXES},
        'first_failure_observed_runs': sum(r['event_observed'] for r in ff),
        'no_failure_observed_runs': sum(not r['event_observed'] for r in ff),
        'physical_first_count_differs_from_eligible_ordinal_runs': sum(r['first_failure_charged_evaluation_count'] != r['first_failure_eligible_ordinal'] for r in ff),
        'eligible_episodes': sum(r['eligible_episodes'] for r in dd),
        'failures': sum(r['failures'] for r in dd),
        'process_error_evaluation_records': sum(r['process_error_evaluation_records'] for r in dd),
        'scientific_validity_finalized': False}
    if score_input and score_checks != len(expected_scores):
        raise ValueError('Incomplete original native-score episode crosslinks')
    return analysis, prefix, {'stores': len(reader.stores), 'records': sum(counts.values()),
        'record_type_counts': dict(counts), 'all_retained_fields_checked': True,
        'native_score_episode_crosslinks': score_checks,
        'original_projection_omissions_preserved': True, 'raw_physical_trajectories_replayed': False}


def current_inputs(saved, store, analysis, prefix, mod):
    evidence = saved['EVIDENCE_CLOSURE.json']
    namespace = original_statements(mod['close_evidence'], 390, 404,
                                    {'cf_cases': evidence['counterfactual_cases']})
    evidence['counterfactual_groups'] = namespace['cf_groups']
    # The original full native details and normalized events are observations;
    # their publication aggregates are rebuilt by the original native functions.
    native, guidance = saved['NATIVE_CLOSURE.json'], saved['GUIDANCE_MORPH_CLOSURE.json']
    native_result = mod['recompute_native_tables'].recompute(native, guidance, verify_source_tables=False, check_power=False)
    native_names = ('rlmutation_first_order_tests', 'rlmutation_first_order_summary',
                    'rlmutation_boundary_environments', 'rlmutation_boundary_search',
                    'muprl_training_pair_tests', 'muprl_configuration_calibration', 'operator_eligibility')
    native['tables'] = {k: native_result['tables'][k] for k in native_names}
    native['tables']['training_asset_consumer_ledger'] = native.pop('training_asset_consumer_ledger')
    guidance['tables'] = {k: v for k, v in native_result['tables'].items() if k not in native_names}
    panel = mod['fixed_panel'].validate_catalogue(store.get('fixed_panel/catalogue'), store.get('fixed_panel/manifest'))
    prefix.update(saved['PREFIX_EVIDENCE.json'])
    statistics = saved['FROZEN_STATISTICAL_INPUTS.json']
    runs = {r['store_id']: r for r in analysis['tables']['run_metrics'] if r['comparison_candidate']}
    if set(runs) != {r['store_id'] for r in statistics['candidate_runs']}:
        raise ValueError('Statistical input cohort differs from fresh CSV reduction')
    for row in statistics['candidate_runs']:
        current = runs[row['store_id']]
        for key in row:
            if key == 'hardware':
                continue
            if canonical(row[key]) != canonical(current[key]):
                raise ValueError('Statistical observation differs from fresh CSV reduction: ' + key)
            row[key] = current[key]
    comparison_declaration = {'tables': {'paired_FR_comparisons': statistics['original_342_slot_family']}}
    return evidence, native, guidance, native_result, panel, statistics, comparison_declaration


def additional_figures(module, analysis, native, output, caption_function):
    """Keep original figure calculations; derive measured caption text separately."""
    tree = ast.parse(Path(module.__file__).read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'additional_figures')

    class Captions(ast.NodeTransformer):
        def __init__(self):
            self.count = 0

        def visit_Call(self, call):
            self.generic_visit(call)
            if isinstance(call.func, ast.Name) and call.func.id == 'save' and len(call.args) == 6:
                call.args[4] = ast.Call(func=ast.Name(id='_caption_from_data', ctx=ast.Load()),
                    args=[call.args[1], call.args[4], ast.Name(id='analysis', ctx=ast.Load()), ast.Name(id='native', ctx=ast.Load())], keywords=[])
                self.count += 1
            return call

    transform = Captions()
    node = transform.visit(node)
    if transform.count != 3:
        raise ValueError('Original additional-figure caption sites changed')
    namespace = dict(module.__dict__)
    namespace['_caption_from_data'] = caption_function
    compiled = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    exec(compile(compiled, module.__file__, 'exec'), namespace)
    return namespace['additional_figures'](analysis, native, output)
