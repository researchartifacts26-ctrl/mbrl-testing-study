"""Verify or stage the bundled historical native inputs without running experiments."""

import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import zipfile


DRIVE_ROOT = PurePosixPath('/content/drive/MyDrive')


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def open_source(path, member):
    if member:
        with zipfile.ZipFile(path) as archive, archive.open(member) as stream:
            yield stream
    else:
        with path.open('rb') as stream:
            yield stream


def source_identity(path, member):
    digest = hashlib.sha256()
    size = 0
    with open_source(path, member) as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            size += len(block)
            digest.update(block)
    return size, digest.hexdigest()


def prepare(repo, configuration, destination=None, apply=False):
    root = Path(repo).resolve()
    manifest = root / 'replication_inputs' / configuration / 'files.csv'
    with manifest.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError('No input files in ' + str(manifest))
    output = Path(destination).resolve() if destination else None
    if apply and output is None:
        raise ValueError('--apply requires --destination')
    if output and (output == root or output.is_relative_to(root)):
        raise ValueError('Choose a destination outside the replication repository')
    paths = set()
    checked = {}
    pending = []
    existing = 0
    for row in rows:
        source = (root / row['bundle_path']).resolve()
        if not source.is_relative_to(root) or not source.is_file():
            raise ValueError('Missing or external source: ' + row['bundle_path'])
        member = row.get('bundle_member', '')
        key = (source, member)
        if key not in checked:
            checked[key] = source_identity(source, member)
        if checked[key] != (int(row['bytes']), row['sha256']):
            raise ValueError('Input differs: ' + row['bundle_path'])
        original = PurePosixPath(row['original_path'])
        if '..' in original.parts or not original.is_relative_to(DRIVE_ROOT):
            raise ValueError('Unexpected original path: ' + str(original))
        relative = original.relative_to(DRIVE_ROOT)
        if relative in paths:
            raise ValueError('Repeated original path: ' + str(original))
        paths.add(relative)
        if output:
            target = output.joinpath(*relative.parts)
            if not target.resolve().is_relative_to(output):
                raise ValueError('Destination escapes selected directory: ' + str(target))
            if target.exists():
                if not target.is_file() or target.stat().st_size != int(row['bytes']) or sha(target) != row['sha256']:
                    raise ValueError('Existing file differs; nothing written: ' + str(target))
                existing += 1
            else:
                pending.append((source, member, target, row['sha256']))
    if apply:
        for source, member, target, expected in pending:
            target.parent.mkdir(parents=True, exist_ok=True)
            with open_source(source, member) as incoming, target.open('xb') as outgoing:
                shutil.copyfileobj(incoming, outgoing)
            if sha(target) != expected:
                raise ValueError('Copy verification failed: ' + str(target))
    return {
        'configuration': configuration,
        'manifest_paths': len(rows),
        'unique_bundled_files_verified': len(checked),
        'destination': str(output) if output else None,
        'existing_matching_files': existing,
        'files_to_copy': len(pending),
        'files_copied': len(pending) if apply else 0,
        'experiments_executed': False,
        'scope': 'Bundled inputs only. Full external historical event journals are not verified by this check.'
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', default='.')
    parser.add_argument('--configuration', required=True, choices=['Pendulum', 'LunarLander'])
    parser.add_argument('--destination')
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    print(json.dumps(prepare(args.repo, args.configuration, args.destination, args.apply), indent=2))
