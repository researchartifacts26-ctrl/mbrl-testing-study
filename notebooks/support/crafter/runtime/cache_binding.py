"""Authenticate the recorded acting cache and bind its local file paths."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path


def bind_cache(root, requirements):
    root = Path(root).resolve()
    entries = requirements['minimal_recorded_acting_cache']
    missing = [str(root / item['path']) for item in entries if not (root / item['path']).is_file()]
    if missing:
        raise FileNotFoundError('Missing recorded Crafter subject files:\n' + '\n'.join(missing))
    files = {}
    for item in entries:
        path = root / item['path']
        stat = path.stat()
        if 'size_bytes' in item and stat.st_size != item['size_bytes']:
            raise RuntimeError('Recorded subject file size differs: ' + str(path))
        if path.name != 'acting.npz':
            if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
                raise RuntimeError('Recorded subject metadata differs: ' + str(path))
        files[path.name] = {'path': str(path), 'sha256': item['sha256'],
                            'size_bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
    metadata = json.loads(Path(files['manifest.json']['path']).read_text())
    locator = json.loads(Path(files['inference_export.json']['path']).read_text())
    original = json.loads(Path(files['staged_manifest.json']['path']).read_text())
    artifact_id = requirements['artifact_id']
    if any(value.get('artifact_id') != artifact_id for value in [metadata, locator, original]):
        raise RuntimeError('The recorded cache artifact identities differ.')
    if metadata.get('format') != 'dreamer_cdf57090_acting_npz_v1':
        raise RuntimeError('The recorded cache format differs.')
    if metadata.get('tensor_identity') != requirements['subject_tensor_identity']:
        raise RuntimeError('The recorded cache tensor identity differs.')
    if metadata.get('cache_sha256') != files['acting.npz']['sha256']:
        raise RuntimeError('The cache weight hash declaration differs.')
    if metadata.get('cache_size_bytes') != files['acting.npz']['size_bytes']:
        raise RuntimeError('The cache weight size declaration differs.')
    for key, name in [('manifest_sha256', 'manifest.json'), ('weights_sha256', 'acting.npz'),
                      ('config_sha256', 'source_config.yaml')]:
        if locator.get(key) != files[name]['sha256']:
            raise RuntimeError('The recorded locator binding differs: ' + key)
    if original.get('inference_only') is not True or original.get('development_fixture'):
        raise RuntimeError('The recorded staged subject is not the real inference-only cache.')
    if original.get('source_inventory_id') != locator.get('source_index_id'):
        raise RuntimeError('The original cache metadata identify different source inventories.')
    if original.get('selection') != locator.get('selection'):
        raise RuntimeError('The original cache selections differ.')
    staged = deepcopy(original)
    staged.update(inference_cache_manifest=files['manifest.json']['path'],
                  inference_weights_path=files['acting.npz']['path'],
                  config_path=files['source_config.yaml']['path'])
    staged['files'] = [files[name] for name in ['source_config.yaml', 'acting.npz', 'manifest.json']]
    receipt = {
        'route': 'recorded_acting_cache', 'artifact_id': artifact_id,
        'original_staged_manifest_sha256': files['staged_manifest.json']['sha256'],
        'original_locator_sha256': files['inference_export.json']['sha256'],
        'metadata_files_hash_verified': 4, 'weight_file_size_verified': True,
        'weight_bytes_and_tensor_descriptors_verified_by': 'unchanged DreamerSubject.load',
        'relocated_fields': ['inference_cache_manifest', 'inference_weights_path', 'config_path', 'files'],
        'original_metadata_modified': False, 'original_source_inventory_recreated': False,
        'native_learner_replay_or_optimizer_available': False,
        'paths': {name: item['path'] for name, item in files.items()},
    }
    return staged, receipt
