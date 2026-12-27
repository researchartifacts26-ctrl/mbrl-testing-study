"""Checkpoint extraction and file verification."""
from __future__ import annotations
import hashlib
import json
import os
import shutil
import stat
import zipfile
import zlib
from pathlib import Path

CKPT_ID = '20260214T194058F926616'
CONFIG_MEMBER = 'crafter_full/config.yaml'
AGENT_MEMBER = f'crafter_full/ckpt/{CKPT_ID}/agent.pkl'
CONFIG_SHA256 = '2bc5b2422bda98a783c57a67873fe936fc189bb6ac8533dc8056841bbafaa040'
AGENT_BYTES = 2043002432
AGENT_CRC32 = 2528036506
AGENT_SHA256 = '1ac4920b838584f4827a4b622a19e21afeb03c0886ed41a986f8b0e809d40d2b'
SOURCE_COMMIT = 'b65cf81a6fb13625af8722127459283f899a35d9'


def digest_file(path: Path) -> dict:
    sha = hashlib.sha256(); crc = 0; count = 0
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            sha.update(block); crc = zlib.crc32(block, crc); count += len(block)
    return {'bytes': count, 'sha256': sha.hexdigest(), 'crc32': crc & 0xffffffff}


def dump_json(path: Path, data: object) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.writing')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def require_equal_asset(actual: dict, expected: dict, label: str) -> None:
    for k, v in expected.items():
        if actual.get(k) != v:
            raise ValueError(f'{label}: {k} does not match the inventoried artifact. '
                             'No alternative checkpoint is selected.')


def read_declared_member(archive_path: Path, member: str, dest: Path,
                         expected: dict) -> dict:

    dest = Path(dest)
    with zipfile.ZipFile(archive_path) as archive:
        matches = [x for x in archive.infolist() if x.filename == member]
        if len(matches) != 1:
            raise ValueError(f'Expected exactly one declared archive member {member!r}; found {len(matches)}.')
        info = matches[0]
        if info.is_dir() or stat.S_ISLNK(info.external_attr >> 16):
            raise ValueError('Expected a regular archive member, not a directory or link.')
        for k, actual in [('bytes', info.file_size), ('crc32', info.CRC)]:
            if k in expected and actual != expected[k]:
                raise ValueError(f'Archive metadata mismatch for {member}: {k}.')
        if dest.exists():
            actual = digest_file(dest)
            try:
                require_equal_asset(actual, expected, str(dest))
            except ValueError:
                raise ValueError(f'Existing local cache differs: {dest}. It was not overwritten.')
            return dict(actual, source='verified_existing_local_cache', member=member)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(dest.parent).free < info.file_size + 256 * 1024**2:
            raise OSError('Insufficient local disk space for the one checkpoint member.')
        temp = dest.with_name(dest.name + '.partial')
        try:
            with archive.open(info) as inp, temp.open('wb') as out:
                shutil.copyfileobj(inp, out, length=8 * 1024**2)
            actual = digest_file(temp)
            require_equal_asset(actual, expected, member)
            temp.replace(dest)
        except BaseException:
            if temp.exists(): temp.unlink()
            raise
        return dict(actual, source='declared_zip_member', member=member)


def prepare_assets(project_root: Path, work: Path, report_dir: Path) -> dict:
    project_root, work, report_dir = map(Path, (project_root, work, report_dir))
    archive_path = project_root / 'agents/dreamerv3/crafter/crafter_full_complete.zip'
    if not archive_path.is_file():
        raise FileNotFoundError(f'Expected existing bundle: {archive_path}. No checkpoint substitution attempted.')
    config = work / 'assets' / CONFIG_MEMBER
    checkpoint = work / 'assets' / AGENT_MEMBER
    print('Checking the exact TCP checkpoint and extracting only config.yaml + agent.pkl.', flush=True)
    config_info = read_declared_member(archive_path, CONFIG_MEMBER, config,
                                      {'bytes': 4385, 'sha256': CONFIG_SHA256})
    dump_json(report_dir / 'asset_preparation.json', {'config': config_info, 'checkpoint_status': 'not_yet_read'})
    checkpoint_info = read_declared_member(archive_path, AGENT_MEMBER, checkpoint,
                                          {'bytes': AGENT_BYTES, 'crc32': AGENT_CRC32, 'sha256': AGENT_SHA256})
    report = {'bundle': str(archive_path), 'bundle_bytes': archive_path.stat().st_size,
              'bundle_full_sha256_checked': False, 'selected_checkpoint': CKPT_ID,
              'selection_rule': 'Specified checkpoint identifier.',
              'config': config_info, 'checkpoint': checkpoint_info,
              'checkpoint_prior_sha256_available': True,
              'checkpoint_prior_verification': 'SHA-256, member size, and CRC32 are checked.',
              'config_path': str(config), 'checkpoint_path': str(checkpoint)}
    dump_json(report_dir / 'asset_preparation.json', report)
    return report


def package_reports(report_dir: Path) -> Path:

    report_dir = Path(report_dir); archive_path = report_dir.with_suffix('.zip')
    allowed = {'.json', '.jsonl', '.txt', '.log', '.csv', '.md', '.py', '.yaml', '.yml'}
    paths = []
    for path in sorted(report_dir.rglob('*')):
        if not path.is_file() or path.is_symlink(): continue
        if path.suffix.lower() not in allowed or path.name == 'manifest.json': continue
        if path.stat().st_size > 16 * 1024**2: continue
        paths.append(path)
    manifest = [{'name': p.relative_to(report_dir).as_posix(), **digest_file(p)} for p in paths]
    dump_json(report_dir / 'manifest.json', manifest)
    temp = archive_path.with_name(archive_path.name + '.partial')
    with zipfile.ZipFile(temp, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in paths + [report_dir / 'manifest.json']:
            archive.write(path, arcname=report_dir.name + '/' + path.relative_to(report_dir).as_posix())
    temp.replace(archive_path)
    return archive_path
