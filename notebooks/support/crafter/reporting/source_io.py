"""I/O bindings for the unchanged Crafter saved-data reporting modules."""

from __future__ import annotations

import ast
from contextlib import contextmanager
import csv
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace


@contextmanager
def bindings(module, **values):
    previous = {name: getattr(module, name) for name in values}
    try:
        for name, value in values.items():
            setattr(module, name, value)
        yield
    finally:
        for name, value in previous.items():
            setattr(module, name, value)


@contextmanager
def arguments(values):
    old = sys.argv
    sys.argv = values
    try:
        yield
    finally:
        sys.argv = old


class Inputs:
    def __init__(self, reader, root):
        self.reader, self.root = reader, Path(root).resolve()
        self.original = {row['path']: row for row in reader.schema['original_snapshot']}
        self.root.mkdir(parents=True, exist_ok=True)
        for name in self.original:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if name.startswith('metadata/') and name in reader.files:
                path.write_bytes(reader.raw(name))
            else:
                path.touch()

    def member(self, path):
        path = Path(path).resolve()
        return path.relative_to(self.root).as_posix() if path.is_relative_to(self.root) else None

    @lru_cache(maxsize=12)
    def raw(self, name):
        if name not in self.reader.files:
            raise FileNotFoundError('This original input is not retained in the CSV analysis subset: ' + name)
        return self.reader.raw(name)

    def read(self, path):
        name = self.member(path)
        return self.raw(name) if name is not None else Path(path).read_bytes()

    def sha(self, path):
        return hashlib.sha256(self.read(path)).hexdigest()

    def json(self, path):
        return json.loads(self.read(path))

    def rows(self, path):
        return list(csv.DictReader(io.StringIO(self.read(path).decode('utf-8-sig'), newline='')))

    def resource_json(self, source, relative, input_hashes):
        raw = self.read(source / relative)
        input_hashes.append({'source_ref': relative, 'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)})
        return json.loads(raw)

    def evidence(self):
        inputs = self

        class Evidence:
            def __init__(self, paths):
                if len(paths) != 1 or Path(paths[0]).resolve() != inputs.root:
                    raise ValueError('Unexpected source mapping')
                self.entries = {name: 0 for name in inputs.original}
                self.inputs = [{'input_index': 0, 'name': 'study_snapshot', 'kind': 'directory',
                                'sha256': None, 'member_count': len(self.entries)}]
                self.duplicates, self.read_hashes = [], {}

            def read(self, name):
                data = inputs.raw(name)
                self.read_hashes[name] = {'member': name, 'input_index': 0,
                                          'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}
                return data

            def json(self, name, default=None):
                return json.loads(self.read(name)) if name in self.entries else default

            def csv(self, name):
                return list(csv.DictReader(io.StringIO(self.read(name).decode('utf-8-sig'), newline=''))) if name in self.entries else None

            def matching(self, suffix, prefix=''):
                return sorted(name for name in self.entries if name.startswith(prefix) and name.endswith(suffix))

        return Evidence


def assigned(node, name):
    return isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == name for target in node.targets)


def replay_tables(module, reader, output):
    cases = [{key: json.loads(value) for key, value in row.items()}
             for row in reader.rows('derived/replay_case_measurements.csv')]
    traces, missing = [], []
    for case in cases:
        for role in module.ROLES:
            row = case['roles'][role]
            traces.append({'framework': case['framework'], 'tester_rep': case['tester_rep'],
                           'source_episode_id': case['source_episode_id'], 'role': role,
                           'episode_id': row['episode_id'], 'trace_path': row['trace_path'],
                           'trace_present': row['trace_present'], 'sidecar_present': row['sidecar_present'],
                           'trace_hash_matches_csv': row.get('trace_hash_matches_csv'),
                           'action_hash_matches_csv': row.get('action_hash_matches_csv'),
                           'initial_fingerprint_matches_csv': row.get('initial_fingerprint_matches_csv'),
                           'policy_length': row['csv_policy_length'], 'prefix_steps': row['csv_prefix_steps']})
            if not row['trace_present']:
                missing.append({'framework': case['framework'], 'source_episode_id': case['source_episode_id'],
                                'role': role, 'trace_path': row['trace_path'], 'sidecar_path': row['sidecar_path']})
    body = next(node.body for node in ast.parse(Path(module.__file__).read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name == 'main')
    start = next(i for i, node in enumerate(body) if assigned(node, 'summaries'))
    stop = next(i for i, node in enumerate(body) if assigned(node, 'final'))
    write_loop = next(node for node in body if isinstance(node, ast.For) and isinstance(node.target, ast.Tuple)
                      and [item.id for item in node.target.elts if isinstance(item, ast.Name)] == ['name', 'records'])
    flat = next(i for i, node in enumerate(body) if assigned(node, 'flattened'))
    block = ast.Module(body=body[start:stop] + [write_loop] + body[flat:flat + 3], type_ignores=[])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    namespace = {**vars(module), 'all_cases': cases, 'trace_rows': traces, 'missing': missing,
                 'args': SimpleNamespace(out=output)}
    exec(compile(ast.fix_missing_locations(block), module.__file__, 'exec'), namespace)
    return {'cases': len(cases), 'trace_measurements': len(traces), 'panels': namespace['summaries'],
            'scope': 'Original summary reductions over saved per-case numeric-array comparisons. Raw arrays and sidecars were verified at CSV export; this step does not reread omitted image tensors.'}
