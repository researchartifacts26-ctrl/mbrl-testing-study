"""Verify saved selection rows against the original projected episode records."""

import ast
from collections import defaultdict
import copy
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def original_identity(support):
    source = Path(support) / 'source'
    util = load_module('pendulum_saved_input_util', source / 'util.py')
    tree = ast.parse((source / 'task.py').read_text())
    horizon = next(ast.literal_eval(node.value) for node in tree.body
                   if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == 'HORIZON' for target in node.targets))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in ('validate_start', 'input_identity')]
    if len(functions) != 2:
        raise ValueError('Original input-identity functions are unavailable')
    namespace = {'copy': copy, 'np': np, 'digest': util.digest,
                 'seed_from': util.seed_from, 'HORIZON': horizon}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source / 'task.py'), 'exec'), namespace)
    return namespace['input_identity']


def verify(records, expected, support, evidence_dir, reporting_support):
    support, reporting_support = Path(support), Path(reporting_support)
    reader_code = reporting_support / 'csv_io.py'
    transport = load_module('pendulum_selection_csv_reader', reader_code)
    reader = transport.EventReader(evidence_dir)
    identify = original_identity(support)
    sequences, identity_variants = {}, defaultdict(set)
    histories, domains, verified_rows = 0, set(), 0
    receipts = []
    by_run = {key: part for key, part in records.groupby('run_id', sort=False)}
    for row in expected.itertuples(index=False):
        if row.run_id not in reader.stores:
            raise ValueError('An exported run is absent from the original projected records')
        store = reader.stores[row.run_id]['store']
        identity = store['identity']
        if store['source'] != row.source:
            raise ValueError('Original source role differs')
        for key in ('framework', 'condition', 'tester_rep'):
            if identity[key] != getattr(row, key):
                raise ValueError('Original run label differs: ' + key)
        selected = by_run[row.run_id].set_index('episode_id', verify_integrity=True)
        found, physical = set(), []
        for wrapper in reader.events(row.run_id):
            record = wrapper['record']
            if not (record.get('record_type') == 'episode'
                    and record.get('budget_scope') == 'evaluation'
                    and record.get('primary_endpoint_eligible') is True
                    and record.get('oracle_eligible') is True
                    and type(record.get('failure')) is bool
                    and record.get('process_error') is None):
                continue
            episode = record['episode_id']
            if episode in found or episode not in selected.index:
                raise ValueError('Duplicate or unmatched original eligible episode')
            saved = selected.loc[episode]
            if record['scope_index'] + 1 != saved['index'] or record['failure'] != saved['failure']:
                raise ValueError('Saved selection order or outcome differs from original episode')
            for key in ('framework', 'condition', 'tester_rep', 'controller_id', 'model_id',
                        'subject_id', 'oracle_id', 'taxonomy_id'):
                if record[key] != identity[key]:
                    raise ValueError('Original episode identity differs: ' + key)
            start = record['start']
            calculated = identify(start)
            if calculated != record['input_id'] or calculated != saved['input_id']:
                raise ValueError('Canonical input ID differs from the actual saved start')
            state = (float(start['theta']).hex(), float(start['omega']).hex(), int(start['elapsed_steps']))
            physical.append((int(saved['index']), state))
            identity_variants[state].add((calculated, start['domain_id'],
                                         json.dumps(start.get('history_id'), sort_keys=True)))
            histories += start.get('history_id') is not None
            domains.add(start['domain_id'])
            found.add(episode)
        if found != set(selected.index):
            raise ValueError('Not all exported episodes have a verified original record')
        sequences[(row.framework, row.condition, int(row.tester_rep))] = [state for _, state in sorted(physical)]
        verified_rows += len(found)
        receipts.append({'run_id': row.run_id, 'source': row.source, 'episodes': len(found),
                         'source_store_digest': reader.stores[row.run_id]['source_store_digest'],
                         'canonical_records_sha256': reader.stores[row.run_id]['canonical_records_sha256']})
    status = {'status': 'all_selected_start_identities_verified', 'runs': len(receipts),
              'eligible_episodes': verified_rows, 'nonempty_history_ids': int(histories),
              'input_domains': sorted(domains),
              'physical_states_with_multiple_canonical_ids': sum(len(values) > 1 for values in identity_variants.values()),
              'physical_key': 'Exact float.hex(theta), float.hex(omega) and elapsed_steps; domain/history bookkeeping excluded.',
              'source_scope': 'Authenticated original ordered projection; original raw trajectory arrays are not reverified.',
              'experiment_execution': False}
    return sequences, receipts, status
