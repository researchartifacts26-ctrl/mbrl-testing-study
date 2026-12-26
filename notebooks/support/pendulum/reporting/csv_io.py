"""Typed CSV transport for saved Pendulum records and normalized observations."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
import sys

csv.field_size_limit(sys.maxsize)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _line(values):
    stream = io.StringIO(newline='')
    csv.writer(stream, lineterminator='\n').writerow(values)
    return stream.getvalue().encode('utf-8')


def _flatten(value):
    out = {}
    for key, item in value.items():
        if key in ('record', 'provenance') and isinstance(item, dict):
            out.update({canonical([key, inner]): val for inner, val in item.items()})
        else:
            out[canonical([key])] = item
    return out


def _restore(flat):
    out = {}
    for path, value in flat.items():
        keys = json.loads(path)
        if len(keys) == 1:
            out[keys[0]] = value
        else:
            out.setdefault(keys[0], {})[keys[1]] = value
    return out


class EventWriter:
    def __init__(self, root, limit=24_000_000):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=False)
        self.limit, self.handle = limit, None
        self.groups, self.stores, self.shards = {}, [], []
        self.shapes, self.shape_ids = [], {}
        self.count, self.hash = 0, hashlib.sha256()

    def _shape(self, value, leaves):
        if isinstance(value, dict):
            return ['d', [[k, self._shape(v, leaves)] for k, v in value.items()]]
        if isinstance(value, list):
            return ['l', [self._shape(v, leaves) for v in value]]
        leaves.append(value)
        return None

    def _pack(self, value):
        if not isinstance(value, (dict, list)):
            return [0, value]
        leaves = []
        shape = self._shape(value, leaves)
        key = canonical(shape)
        if key not in self.shape_ids:
            self.shape_ids[key] = len(self.shapes)
            self.shapes.append(shape)
        return [1, self.shape_ids[key], leaves]

    def append_store(self, store, wrappers, source_store_digest):
        sid = store['store_id']
        flats = [_flatten(row) for row in wrappers]
        common, all_keys = {}, {}
        for wrapper, flat in zip(wrappers, flats, strict=True):
            rt = wrapper['record']['record_type']
            if rt not in common:
                common[rt] = flat.copy()
                all_keys[rt] = set(flat)
            else:
                common[rt] = {k: v for k, v in common[rt].items()
                              if k in flat and canonical(flat[k]) == canonical(v)}
                all_keys[rt].update(flat)
        ids = {}
        for rt in common:
            gid = str(len(self.groups))
            ids[rt] = gid
            self.groups[gid] = {'store_id': sid, 'record_type': rt,
                                'columns': sorted(all_keys[rt] - common[rt].keys()),
                                'constants': common[rt]}
        entry = {'store': store, 'source_store_digest': source_store_digest,
                 'rows': len(wrappers), 'parts': []}
        h = hashlib.sha256()
        for wrapper, flat in zip(wrappers, flats, strict=True):
            gid = ids[wrapper['record']['record_type']]
            group = self.groups[gid]
            values = [self._pack(flat[k]) if k in flat else [] for k in group['columns']]
            raw = _line([gid, canonical(values)])
            if self.handle is None or self.handle.tell() + len(raw) > self.limit:
                if self.handle:
                    self.handle.close()
                name = 'events_%03d.csv' % (len(self.shards) + 1)
                self.shards.append(name)
                self.handle = (self.root / name).open('wb')
                self.handle.write(_line(['group_id', 'values']))
            name = self.shards[-1]
            if not entry['parts'] or entry['parts'][-1]['path'] != name:
                entry['parts'].append({'path': name, 'offset': self.handle.tell(), 'rows': 0})
            self.handle.write(raw)
            entry['parts'][-1]['rows'] += 1
            canonical_row = (canonical(wrapper) + '\n').encode()
            h.update(canonical_row)
            self.hash.update(canonical_row)
            self.count += 1
        entry['canonical_records_sha256'] = h.hexdigest()
        self.stores.append(entry)

    def finish(self, provenance):
        if self.handle:
            self.handle.close()
        with (self.root / 'groups.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream, lineterminator='\n')
            writer.writerow(['group_id', 'store_id', 'record_type', 'columns', 'constants'])
            for gid, row in self.groups.items():
                writer.writerow([gid, row['store_id'], row['record_type'], canonical(row['columns']), canonical(row['constants'])])
        with (self.root / 'stores.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream, lineterminator='\n')
            writer.writerow(['store_id', 'store', 'source_store_digest', 'rows', 'parts', 'canonical_records_sha256'])
            for row in self.stores:
                writer.writerow([row['store']['store_id'], canonical(row['store']), row['source_store_digest'], row['rows'], canonical(row['parts']), row['canonical_records_sha256']])
        schema = {'format': 'pendulum_ordered_events_csv_v1', 'shapes': self.shapes,
                  'rows': self.count, 'stores': len(self.stores),
                  'canonical_records_sha256': self.hash.hexdigest(),
                  'sha256': {p.name: sha(p) for p in self.root.glob('*.csv')},
                  'provenance': provenance}
        (self.root / 'schema.json').write_text(json.dumps(schema, ensure_ascii=False, indent=2) + '\n')
        return schema


class EventReader:
    def __init__(self, root):
        self.root = Path(root)
        self.schema = json.loads((self.root / 'schema.json').read_text())
        if self.schema['format'] != 'pendulum_ordered_events_csv_v1':
            raise ValueError('Unsupported Pendulum event CSV format')
        self.checked = set()
        self._check('groups.csv')
        self._check('stores.csv')
        with (self.root / 'groups.csv').open(encoding='utf-8', newline='') as stream:
            self.groups = {r['group_id']: {'store_id': r['store_id'], 'record_type': r['record_type'],
                                          'columns': json.loads(r['columns']), 'constants': json.loads(r['constants'])}
                           for r in csv.DictReader(stream)}
        with (self.root / 'stores.csv').open(encoding='utf-8', newline='') as stream:
            self.stores = {r['store_id']: {'store': json.loads(r['store']),
                                          'source_store_digest': r['source_store_digest'],
                                          'rows': int(r['rows']), 'parts': json.loads(r['parts']),
                                          'canonical_records_sha256': r['canonical_records_sha256']}
                           for r in csv.DictReader(stream)}

    def _check(self, name):
        if name not in self.checked:
            if sha(self.root / name) != self.schema['sha256'][name]:
                raise ValueError('CSV integrity mismatch: ' + name)
            self.checked.add(name)

    def _unshape(self, shape, leaves):
        if shape is None:
            return next(leaves)
        kind, children = shape
        if kind == 'd':
            return {key: self._unshape(child, leaves) for key, child in children}
        return [self._unshape(child, leaves) for child in children]

    def _unpack(self, item):
        if item[0] == 0:
            return item[1]
        return self._unshape(self.schema['shapes'][item[1]], iter(item[2]))

    def events(self, store_id):
        entry = self.stores[store_id]
        h, count = hashlib.sha256(), 0
        for part in entry['parts']:
            self._check(part['path'])
            with (self.root / part['path']).open('rb') as raw:
                raw.seek(part['offset'])
                stream = io.TextIOWrapper(raw, encoding='utf-8', newline='')
                reader = csv.reader(stream)
                for _ in range(part['rows']):
                    gid, values = next(reader)
                    group = self.groups[gid]
                    if group['store_id'] != store_id:
                        raise ValueError('CSV store boundary differs')
                    flat = group['constants'].copy()
                    for key, value in zip(group['columns'], json.loads(values), strict=True):
                        if value:
                            flat[key] = self._unpack(value)
                    wrapper = _restore(flat)
                    h.update((canonical(wrapper) + '\n').encode())
                    count += 1
                    yield wrapper
        if count != entry['rows'] or h.hexdigest() != entry['canonical_records_sha256']:
            raise ValueError('Restored event stream differs: ' + store_id)


class Store:
    def __init__(self, root, writing=False):
        self.root, self.writing = Path(root), writing
        if writing:
            self.root.mkdir(parents=True, exist_ok=False)
            self.entries = {}
        else:
            self.entries = json.loads((self.root / 'schema.json').read_text())['objects']

    def put(self, name, value):
        if not self.writing or name in self.entries:
            raise ValueError('Duplicate or read-only CSV object')
        if isinstance(value, dict):
            kind, rows = 'dict', [value]
        elif isinstance(value, list) and all(isinstance(row, dict) for row in value):
            kind, rows = 'records', value
        elif isinstance(value, list):
            kind, rows = 'list', [{'value': item} for item in value]
        else:
            kind, rows = 'scalar', [{'value': value}]
        fields = list(dict.fromkeys(key for row in rows for key in row)) or ['__empty__']
        parts, handle = [], None
        try:
            for row in rows or [None]:
                raw = None if row is None else _line([canonical(row[k]) if k in row else '' for k in fields])
                if handle is None or (raw is not None and handle.tell() + len(raw) > 24_000_000):
                    if handle:
                        handle.close()
                    relative = name + ('_%03d' % (len(parts)+1)) + '.csv'
                    path = self.root / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    handle = path.open('wb')
                    handle.write(_line(fields))
                    parts.append({'path': relative, 'rows': 0})
                if raw is not None:
                    handle.write(raw)
                    parts[-1]['rows'] += 1
        finally:
            if handle:
                handle.close()
        for part in parts:
            part['sha256'] = sha(self.root / part['path'])
        self.entries[name] = {'kind': kind, 'rows': len(rows), 'files': parts,
                              'canonical_sha256': digest(value)}
        if canonical(self.get(name)) != canonical(value):
            raise ValueError('CSV object changed: ' + name)

    def get(self, name):
        entry, rows = self.entries[name], []
        for part in entry['files']:
            path = self.root / part['path']
            if sha(path) != part['sha256']:
                raise ValueError('CSV integrity mismatch: ' + str(path))
            with path.open(encoding='utf-8', newline='') as stream:
                batch = [{k: json.loads(v) for k, v in row.items() if v != ''} for row in csv.DictReader(stream)]
            if len(batch) != part['rows']:
                raise ValueError('CSV object row count differs')
            rows.extend(batch)
        kind = entry['kind']
        result = rows[0] if kind == 'dict' else rows[0]['value'] if kind == 'scalar' else [r['value'] for r in rows] if kind == 'list' else rows
        if len(rows) != entry['rows'] or digest(result) != entry['canonical_sha256']:
            raise ValueError('CSV object identity differs: ' + name)
        return result

    def finish(self):
        schema = {'format': 'pendulum_typed_csv_objects_v1', 'objects': self.entries,
                  'encoding': 'Nonempty cells contain JSON values; empty cells mean an absent key. Null, false and zero are distinct.'}
        (self.root / 'schema.json').write_text(json.dumps(schema, indent=2) + '\n')
        return schema
