"""Verify the delivered files and notebook layout without running experiments."""

import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path


NOTEBOOKS = [
    'N01_DynaQ_Taxi.ipynb', 'N02_DynaQ_FrozenLake.ipynb',
    'N03_MuZero_Connect4.ipynb', 'N04_MuZero_Cartpole.ipynb',
    'N05_MuZero_LunarLander.ipynb', 'N06_DreamerV3_Crafter.ipynb',
    'N07_PETS_Pendulum.ipynb', 'N08_Aggregation.ipynb',
]
CONFIGURATIONS = ['Taxi', 'FrozenLake', 'Connect4', 'Cartpole', 'LunarLander', 'Crafter', 'Pendulum']


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify(repo):
    root = Path(repo).resolve()
    manifest = root / 'notebooks/support/replication/file_manifest.csv'
    with manifest.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    if len({row['path'] for row in rows}) != len(rows):
        raise ValueError('Repeated file-manifest path')
    failures = []
    for row in rows:
        path = root / row['path']
        if not path.resolve().is_relative_to(root) or not path.is_file():
            failures.append({'path': row['path'], 'reason': 'missing_or_outside_repository'})
        elif path.stat().st_size != int(row['bytes']) or sha(path) != row['sha256']:
            failures.append({'path': row['path'], 'reason': 'size_or_hash_mismatch'})
    if failures:
        raise ValueError(json.dumps({'file_mismatches': failures}, indent=2))
    notebooks = []
    for name in NOTEBOOKS:
        item = json.loads((root / 'notebooks' / name).read_text())
        code_cells = 0
        for cell in item['cells']:
            if cell.get('attachments'):
                raise ValueError('Embedded notebook attachment: ' + name)
            if cell['cell_type'] == 'code':
                code_cells += 1
                ast.parse(''.join(cell['source']))
                if cell.get('outputs') or cell.get('execution_count') is not None:
                    raise ValueError('Saved notebook execution output: ' + name)
        notebooks.append({'file': name, 'cells': len(item['cells']), 'code_cells': code_cells,
                          'syntax_valid': True, 'saved_outputs_absent': True})
    results = {}
    for configuration in CONFIGURATIONS:
        folder = root / 'results' / configuration
        if not folder.is_dir():
            raise ValueError('Missing result directory: ' + configuration)
        files = [row for row in rows if row['path'].startswith('results/' + configuration + '/')]
        results[configuration] = {'files': len(files), 'csv_files': sum(row['path'].endswith('.csv') for row in files),
                                  'bytes': sum(int(row['bytes']) for row in files)}
    return {'status': 'delivered_files_and_layout_verified', 'files_checked': len(rows),
            'bytes_checked': sum(int(row['bytes']) for row in rows), 'file_mismatches': [],
            'notebooks': notebooks, 'results': results, 'experiments_executed': False,
            'scope': 'Listed review files only. External trained assets and newly generated analysis outputs are checked by their own routes.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', default='.')
    parser.add_argument('--output')
    args = parser.parse_args()
    result = verify(args.repo)
    if args.output:
        path = Path(args.output).resolve()
        root = Path(args.repo).resolve()
        if any(path == folder or path.is_relative_to(folder)
               for folder in (root / 'results', root / 'notebooks')):
            raise ValueError('Store the verification receipt outside saved inputs and source')
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x', encoding='utf-8') as stream:
            stream.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
