"""Lossless JSON-record transport in typed CSV shards."""
import csv
import gzip
import hashlib
import json
from pathlib import Path


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def source_rows(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def flatten(row, nested):
    result = {}
    for key, value in row.items():
        if key == nested:
            if not isinstance(value, dict):
                raise ValueError('Expected a record object')
            result.update({canonical([key, k]): canonical(v) for k, v in value.items()})
        else:
            result[canonical([key])] = canonical(value)
    return result


def restore(flat):
    row = {}
    for path, value in flat.items():
        keys = json.loads(path)
        if len(keys) == 1:
            row[keys[0]] = json.loads(value)
        else:
            row.setdefault(keys[0], {})[keys[1]] = json.loads(value)
    return row


def group_id(row):
    return row.get('job_id') or row.get('record', {}).get('job_id') or 'all'


def export(source, destination, nested=None, shard_bytes=24000000):
    source, destination = Path(source), Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    common, fields = {}, set()
    count = 0
    digest = hashlib.sha256()
    for row in source_rows(source):
        flat = flatten(row, nested)
        group = group_id(row)
        if group not in common:
            common[group] = flat.copy()
        else:
            common[group] = {k: v for k, v in common[group].items() if flat.get(k) == v}
        fields.update(flat)
        digest.update((canonical(row) + '\n').encode())
        count += 1
    constant_everywhere = set.intersection(*(set(v) for v in common.values()))
    columns = sorted(fields - constant_everywhere)
    with (destination / 'groups.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['group_id', 'constants'])
        writer.writeheader()
        writer.writerows({'group_id': g, 'constants': canonical(c)} for g, c in common.items())
    files, stream, writer = [], None, None
    try:
        for row in source_rows(source):
            if stream is None or stream.tell() >= shard_bytes:
                if stream is not None:
                    stream.close()
                name = 'records_%03d.csv' % (len(files) + 1)
                files.append(name)
                stream = (destination / name).open('w', encoding='utf-8', newline='')
                writer = csv.DictWriter(stream, fieldnames=['group_id'] + columns)
                writer.writeheader()
            group = group_id(row)
            flat = flatten(row, nested)
            writer.writerow({'group_id': group, **{k: v for k, v in flat.items() if k not in common[group]}})
    finally:
        if stream:
            stream.close()
    schema = {'format': 'typed_csv_grouped_records_v1', 'rows': count, 'groups': len(common),
              'source_name': source.name, 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'canonical_records_sha256': digest.hexdigest(), 'shards': files,
              'encoding': 'CSV column labels are JSON key paths. Nonempty data cells contain JSON values. Empty cells mean absent or stored in group constants.',
              'sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in destination.glob('*.csv')}}
    (destination / 'schema.json').write_text(json.dumps(schema, indent=2) + '\n')
    check = hashlib.sha256()
    restored_count = 0
    for original, actual in zip(source_rows(source), read(destination), strict=True):
        if canonical(original) != canonical(actual):
            raise ValueError('Record changed during CSV export')
        check.update((canonical(actual) + '\n').encode())
        restored_count += 1
    if restored_count != count or check.hexdigest() != digest.hexdigest():
        raise ValueError('CSV stream differs from original')
    return schema


def read(directory):
    directory = Path(directory)
    schema = json.loads((directory / 'schema.json').read_text())
    for name, expected in schema['sha256'].items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
            raise ValueError('CSV integrity mismatch: ' + name)
    with (directory / 'groups.csv').open(encoding='utf-8', newline='') as stream:
        common = {r['group_id']: json.loads(r['constants']) for r in csv.DictReader(stream)}
    digest, count = hashlib.sha256(), 0
    for name in schema['shards']:
        with (directory / name).open(encoding='utf-8', newline='') as stream:
            for values in csv.DictReader(stream):
                flat = common[values.pop('group_id')].copy()
                flat.update({k: v for k, v in values.items() if v != ''})
                row = restore(flat)
                digest.update((canonical(row) + '\n').encode())
                count += 1
                yield row
    if count != schema['rows'] or digest.hexdigest() != schema['canonical_records_sha256']:
        raise ValueError('CSV record stream differs from its canonical source identity')


def materialize(directory, destination):
    with gzip.open(destination, 'wt', encoding='utf-8') as stream:
        for row in read(directory):
            stream.write(canonical(row) + '\n')
