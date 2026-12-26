"""Check immutable inputs and bind the original recorded input paths."""
from pathlib import Path
import argparse
import csv
import errno
import hashlib
import json
import shutil

HERE = Path(__file__).resolve().parent


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    provenance = json.loads((HERE / 'input_provenance.json').read_text())
    manifest = HERE / 'input_files.csv'
    if file_hash(manifest) != provenance['file_manifest_sha256']:
        raise ValueError('The input file manifest has changed.')
    with manifest.open(newline='') as stream:
        files = list(csv.DictReader(stream))
    for row in files:
        path = (HERE / row['path']).resolve()
        if not path.is_relative_to(HERE) or not path.is_file():
            raise FileNotFoundError('Required input is absent: ' + row['path'])
        if path.stat().st_size != int(row['bytes']) or file_hash(path) != row['sha256']:
            raise ValueError('Recorded input differs: ' + row['path'])
    if not args.check_only:
        for binding in provenance['aliases']:
            source = HERE / binding['local_path']
            target = Path(binding['recorded_path'])
            if target.is_symlink() and not target.exists():
                raise RuntimeError('An existing recorded-path link is broken: ' + str(target))
            if target.exists():
                if target.resolve() == source.resolve():
                    continue
                prefix = binding['local_path'] + '/'
                for row in files:
                    if row['path'].startswith(prefix):
                        existing = target / row['path'][len(prefix):]
                        if not existing.is_file() or file_hash(existing) != row['sha256']:
                            raise RuntimeError('Existing recorded inputs differ or are incomplete: ' + str(existing))
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                target.symlink_to(source, target_is_directory=True)
            except OSError as exc:
                if exc.errno not in {errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS}:
                    raise
                shutil.copytree(source, target)
    print(json.dumps({'files_verified': len(files), 'recorded_paths_bound': not args.check_only,
                      'weights_loaded': False, 'experiments_executed': False}, indent=2))


if __name__ == '__main__':
    main()
