"""Lossless CSV records with shared schemas for repeated nested JSON fields."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
import sys

csv.field_size_limit(sys.maxsize)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def split(value, leaves):
    if isinstance(value, dict):
        return ['object', [[key, split(item, leaves)] for key, item in value.items()]]
    if isinstance(value, list):
        return ['array', [split(item, leaves) for item in value]]
    leaves.append(value)
    return None


def join(shape, leaves):
    if shape is None:
        return next(leaves)
    kind, children = shape
    if kind == 'object':
        return {key: join(child, leaves) for key, child in children}
    return [join(child, leaves) for child in children]


class Writer:
    def __init__(self, root, limit=24_000_000):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.limit = limit
        self.shapes, self.shape_ids, self.files, self.groups = [], {}, {}, {}

    def cell(self, value):
        if value.startswith(('{', '[')):
            try:
                parsed = json.loads(value)
            except ValueError:
                parsed = None
            if isinstance(parsed, (dict, list)):
                restored = json.dumps(parsed, ensure_ascii=False, sort_keys=True, allow_nan=False)
                if restored == value:
                    leaves = []
                    shape = split(parsed, leaves)
                    key = compact(shape)
                    if key not in self.shape_ids:
                        self.shape_ids[key] = len(self.shapes)
                        self.shapes.append(shape)
                    return '~S' + str(self.shape_ids[key]) + ':' + compact(leaves)
        return '~R' + value if value.startswith(('~R', '~S')) else value

    def append(self, name, kind, header, rows, original):
        group_key = kind + ':' + compact(header)
        if group_key not in self.groups:
            self.groups[group_key] = {'id': len(self.groups), 'part': 0, 'handle': None, 'paths': []}
        group = self.groups[group_key]
        file_id = len(self.files)
        stream = io.StringIO(newline='')
        writer = csv.writer(stream)
        for row in rows:
            writer.writerow([file_id] + row)
        data = stream.getvalue().encode('utf-8')
        if len(data) > self.limit:
            raise ValueError('One source file exceeds the shard limit after normalization: ' + name)
        handle = group['handle']
        if handle is None or handle.tell() + len(data) > self.limit:
            if handle:
                handle.close()
            group['part'] += 1
            path = f'{kind}/group_{group["id"]:02d}_{group["part"]:03d}.csv'
            target = self.root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            handle = target.open('wb')
            heading = io.StringIO(newline='')
            csv.writer(heading).writerow(['source_file'] + header)
            handle.write(heading.getvalue().encode('utf-8'))
            group['handle'], group['path'] = handle, path
            group['paths'].append(path)
        offset = handle.tell()
        handle.write(data)
        self.files[name] = {'id': file_id, 'kind': kind, 'header': header, 'path': group['path'],
                            'offset': offset, 'rows': len(rows), 'source_sha256': digest(original),
                            'source_bytes': len(original)}
        return self.files[name]

    def csv(self, name, raw):
        bom = raw.startswith(b'\xef\xbb\xbf')
        text = raw.decode('utf-8-sig')
        reader = csv.reader(io.StringIO(text, newline=''))
        header = next(reader)
        rows = list(reader)
        newline = '\r\n' if '\r\n' in text else '\n'
        source = io.StringIO(newline='')
        writer = csv.writer(source, lineterminator=newline)
        writer.writerow(header)
        writer.writerows(rows)
        rebuilt = ('\ufeff' if bom else '').encode('utf-8') + source.getvalue().encode('utf-8')
        if rebuilt != raw:
            return self.text(name, raw)
        encoded = [[self.cell(value) for value in row] for row in rows]
        entry = self.append(name, 'records', header, encoded, raw)
        entry.update(bom=bom, newline=newline)

    def text(self, name, raw):
        self.append(name, 'text', ['text'], [[raw.decode('utf-8')]], raw)

    def finish(self, metadata):
        shards = {}
        for group in self.groups.values():
            group['handle'].close()
            for path in group['paths']:
                raw = (self.root / path).read_bytes()
                shards[path] = {'sha256': digest(raw), 'bytes': len(raw)}
        schema = {'format': 'crafter_csv_nested_shapes_v1', 'files': self.files,
                  'shapes': self.shapes, 'shards': shards, **metadata}
        (self.root / 'schema.json').write_text(json.dumps(schema, ensure_ascii=False, indent=2) + '\n')
        return schema


class Reader:
    def __init__(self, root):
        self.root = Path(root)
        self.schema = json.loads((self.root / 'schema.json').read_text())
        if self.schema['format'] != 'crafter_csv_nested_shapes_v1':
            raise ValueError('Unsupported Crafter CSV format')
        self.files = self.schema['files']
        self.verified = set()

    def cell(self, value):
        if value.startswith('~R'):
            return value[2:]
        if value.startswith('~S'):
            shape_id, values = value[2:].split(':', 1)
            leaves = iter(json.loads(values))
            result = join(self.schema['shapes'][int(shape_id)], leaves)
            sentinel = object()
            if next(leaves, sentinel) is not sentinel:
                raise ValueError('Excess nested field values')
            return json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False)
        return value

    def stored_rows(self, name):
        entry = self.files[name]
        if entry['path'] not in self.verified:
            data = (self.root / entry['path']).read_bytes()
            pin = self.schema['shards'][entry['path']]
            if digest(data) != pin['sha256'] or len(data) != pin['bytes']:
                raise ValueError('Saved CSV shard changed: ' + entry['path'])
            self.verified.add(entry['path'])
        with (self.root / entry['path']).open('rb') as binary:
            binary.seek(entry['offset'])
            reader = csv.reader(io.TextIOWrapper(binary, encoding='utf-8', newline=''))
            for _ in range(entry['rows']):
                row = next(reader)
                if row[0] != str(entry['id']) or len(row) != len(entry['header']) + 1:
                    raise ValueError('Source record boundary changed: ' + name)
                yield row[1:]

    def rows(self, name):
        entry = self.files[name]
        if entry['kind'] == 'text':
            return list(csv.DictReader(io.StringIO(self.raw(name).decode('utf-8-sig'), newline='')))
        return [dict(zip(entry['header'], [self.cell(value) for value in row])) for row in self.stored_rows(name)]

    def raw(self, name):
        entry = self.files[name]
        if entry['kind'] == 'text':
            raw = next(self.stored_rows(name))[0].encode('utf-8')
        else:
            output = io.StringIO(newline='')
            writer = csv.writer(output, lineterminator=entry['newline'])
            writer.writerow(entry['header'])
            for row in self.stored_rows(name):
                writer.writerow([self.cell(value) for value in row])
            raw = ('\ufeff' if entry['bom'] else '').encode('utf-8') + output.getvalue().encode('utf-8')
        if len(raw) != entry['source_bytes'] or digest(raw) != entry['source_sha256']:
            raise ValueError('Original source bytes do not reconstruct: ' + name)
        return raw

    def json(self, name):
        return json.loads(self.raw(name))
