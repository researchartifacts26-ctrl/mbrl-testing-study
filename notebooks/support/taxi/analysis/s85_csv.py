from pathlib import Path
import csv
import hashlib
import importlib.util
import json
import shutil
import sys


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def records(folder, schema):
    kinds = schema['field_types']
    keys = schema['key_fields']

    def decode(row):
        return {key: value if kinds[key] == 'str' else json.loads(value)
                for key, value in row.items()}

    units = {}
    with (folder / schema['units']).open(encoding='utf-8', newline='') as stream:
        for raw in csv.DictReader(stream):
            row = decode(raw)
            key = tuple(row[field] for field in keys)
            if key in units:
                raise ValueError('Duplicate unit: ' + str(key))
            units[key] = row
    count = 0
    digest = hashlib.sha256()
    for name in schema['records']:
        with (folder / name).open(encoding='utf-8', newline='') as stream:
            for raw in csv.DictReader(stream):
                row = decode(raw)
                key = tuple(row[field] for field in keys)
                full = {**units[key], **row}
                digest.update(json.dumps(full, sort_keys=True, separators=(',', ':'),
                                         ensure_ascii=False).encode() + b'\n')
                count += 1
                yield full
    if count != schema['rows'] or digest.hexdigest() != schema['canonical_sha256']:
        raise ValueError('CSV records differ from the retained source rows')


def run(data, source, output):
    data, source, output = map(lambda p: Path(p).resolve(), (data, source, output))
    if output.exists():
        raise FileExistsError(output)
    schemas = json.loads((data / 'csv_schema.json').read_text())
    spec = importlib.util.spec_from_file_location('taxi_s85_original', source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    def csv_reader(path, receipts, expected, file_pin):
        stem = Path(path).name.removesuffix('.jsonl.gz')
        schema = schemas[stem]
        if file_pin['sha256'] != schema['original_sha256']:
            raise ValueError('CSV source identity differs from the extraction receipt')
        for row in records(data, schema):
            yield row
        receipts.append({'path': str(data), 'files': [schema['units'], *schema['records']],
                         'selected_rows': schema['rows'],
                         'canonical_sha256': schema['canonical_sha256'],
                         'verification': 'all_retained_csv_fields_match_original_export',
                         'original_compressed_file_reverified': False})

    module._jsonl = csv_reader
    output.mkdir(parents=True)
    (output / 'inputs').mkdir()
    for name in ['metadata.json']:
        shutil.copyfile(data / name, output / 'inputs' / name)
    shutil.copyfile(data / 'extraction_receipt.json', output / 'extraction_receipt.json')
    result = module.analyze(output)
    expected_path = data / 'expected_outputs.csv'
    if expected_path.exists():
        with expected_path.open(encoding='utf-8', newline='') as stream:
            for row in csv.DictReader(stream):
                if sha256(output / 'results' / row['file']) != row['sha256']:
                    raise ValueError('Recalculated table differs from the saved result: ' + row['file'])
    result['storage_adapter'] = 'retained_field_csv_join; original_calculations_unchanged'
    (output / 'csv_reproduction.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    run(args.data, args.source, args.output)
