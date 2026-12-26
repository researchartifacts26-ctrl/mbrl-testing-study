"""Reproduce the saved Connect4 input audit from lossless CSV records."""
import argparse
import contextlib
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import types

from csv_transport import canonical, read


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def content_hash(path):
    digest = hashlib.sha256()
    with (gzip.open if path.suffix == '.gz' else open)(path, 'rb') as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def reproduce(data, support, output):
    data, support, output = Path(data), Path(support), Path(output)
    if output.exists():
        raise FileExistsError('Use a new output folder')
    manifest = json.loads((support / 'source_manifest.json').read_text())
    for name, expected in manifest['source_sha256'].items():
        if hashlib.sha256((support / name).read_bytes()).hexdigest() != expected:
            raise ValueError('Original source or metadata changed: ' + name)
    audit = load(support / 'Connect4_S85_Audit.py', 'Connect4_S85_Audit')
    matched = load(support / 'Connect4_S85_Matched.py', 'Connect4_S85_Matched')
    evidence = support / 'evidence'
    files = {str(evidence / (name + '.jsonl.gz')): data / name
             for name in ['selected_inputs', 'recorded_counterfactuals']}

    @contextlib.contextmanager
    def csv_lines(directory):
        yield (canonical(row) + '\n' for row in read(directory))

    def open_records(path, *args, **kwargs):
        if str(path) in files:
            return csv_lines(files[str(path)])
        return gzip.open(path, *args, **kwargs)

    audit.gzip = matched.gzip = types.SimpleNamespace(open=open_records)
    audit.analyze(evidence, output)
    matched.analyze(evidence, output)
    checks = []
    for name, expected in manifest['reference_content_sha256'].items():
        actual = content_hash(output / name)
        if actual != expected:
            raise ValueError('Saved numerical output differs: ' + name)
        checks.append({'file': name, 'content_sha256': actual, 'equal': True})
    receipt = {'status': 'match', 'original_analysis_unchanged': True,
               'csv_transport_lossless': True, 'checked_outputs': len(checks),
               'checks': checks, 'experiments_run': 0,
               'scope': 'Exact original saved S8.5 outputs; the newer STARLA payload verification is reported separately.'}
    (output / 'csv_reproduction_validation.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--support', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(reproduce(args.data, args.support, args.output), indent=2))
