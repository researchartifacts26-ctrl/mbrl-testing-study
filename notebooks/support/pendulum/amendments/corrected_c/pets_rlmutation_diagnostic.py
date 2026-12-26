"""Bounded, diagnostic-only inspection/replay of the frozen RLMutation error.

No campaign runner, native learner, production CommitStore or repair is called.
The original owner must not run RLMutation while its stopped error is inspected.
Other owners may read immutable assets; one owner must eventually prepare the
shared RLMutation/muPRL original populations. A replay never replaces evidence.
"""
from __future__ import annotations

import copy
import io
import json
from pathlib import Path
from types import SimpleNamespace
import uuid

import numpy as np
import pets_parallel as p

PROTOCOL = 'pets_rlmutation_failed_request_diagnostic_v1'
FAILED_EPISODE_ID = 'b6b70c15815299418d91df72155bdbde8a2ece8400ebd6e2c3abad1e4f44a459'
FAILED_ASSET_ID = '9bd379e99906c00f350c3a3358814699d0c007aec1100688dd1934485d6ec0e2'
FAILED_TRACE_SHA256 = '9a48d33b0f9d0f7d19a88747fba748ff0f483617f9e42892b5aa81132df6d463'
FAILED_REQUEST_KEY = 'rlmutation/block_1/MSU/00001'
FAILED_STEPS = 14
FAILED_SCOPE_INDEX = 141
FAILED_ERROR = {'type': 'EvidenceError', 'message': 'Nonfinite predicted rollout return; no silent action fallback'}
JOB = {'framework': 'RLMutation', 'condition': 'clean', 'tester_rep': None,
       'training_block': 1, 'stage': 'native_block'}


def _fail(message):
    raise p.ParallelContinuationError(message)


def _write_completed_report(path, report):
    p._atomic_json(path, report)
    p._atomic_json(path.with_suffix('.sha256.json'), {'file': path.name, 'sha256': p._sha(path)})


def _read_completed_report(directory, filename):
    path = _safe_file(directory, filename)
    receipt = p._read(_safe_file(directory, path.with_suffix('.sha256.json').name))
    if receipt != {'file': filename, 'sha256': p._sha(path)}:
        _fail('An existing diagnostic report changed; refusing silent repair.')
    return p._read(path)


def _safe_file(root, relative):
    root = p._absolute(root)
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts or not relative.parts:
        _fail('A diagnostic evidence pointer escapes its source root.')
    path = p._absolute(root / relative)
    if root not in path.parents or not path.is_file():
        _fail(f'Referenced diagnostic evidence file is missing: {relative}')
    return path


def _roots(original_project_root, diagnostic_root):
    original, destination = p._separate(original_project_root, diagnostic_root)
    manifest = p.load_frozen_manifest(original)
    p.verify_frozen_source(manifest)
    p._separate(destination, manifest['historical_subject']['source_dir'])
    # A diagnostic output must not masquerade as a campaign project.
    if (destination / p._RESULT_REL / 'manifest.json').exists():
        _fail('The diagnostic directory already contains a production study tree.')
    return original, destination, manifest


def _configuration(original, destination, manifest, device='cpu'):
    from pets_revision.config import StudyConfig
    values = copy.deepcopy(manifest['scientific_config'])
    values.update(original_agents_root=p._agents_root(manifest), project_root=str(original),
                  local_work_root=str(destination / 'local_staging'), mode='analyze_only',
                  frameworks=('RLMutation',), conditions=('clean',), stages=(),
                  worker_count=1, worker_id=0, training_worker_id=0, learning_enabled=False,
                  device=device, torch_threads=1, tester_repetitions=(), native_blocks=(1,))
    config = StudyConfig(**values).validate()
    if config.scientific_id != manifest['scientific_config_id']:
        _fail('Diagnostic configuration changed the frozen scientific settings.')
    return config


def _light_subject(manifest, *, checkpoint=None, normalization=None, origin='historical_checkpoint', condition=None):
    from pets_revision.subject import PETSConfig, PETSSubject
    subject = SimpleNamespace(cfg=PETSConfig(**manifest['historical_subject']['effective_planner']),
        checkpoint_hash=checkpoint or manifest['scientific_config']['expected_checkpoint_sha256'],
        normalization=copy.deepcopy(normalization or manifest['historical_subject']['normalization']),
        backend=manifest['scientific_config']['controller_backend'], origin=origin,
        condition=copy.deepcopy(condition or {'kind': 'clean'}))
    PETSSubject.refresh_identity(subject)
    return subject


def _asset_closure(original, tid, manifest):
    from pets_revision.persistence import _verify_installed_merge_assets
    root = original / p._NATIVE_REL
    index = p._read(root / 'training_index.json')
    if index.get('schema') != 'native_asset_index_v3':
        _fail('Unrecognized native asset index.')
    entries, visiting = {}, set()
    def visit(current):
        if not isinstance(current, str) or len(current) != 64 or any(c not in '0123456789abcdef' for c in current):
            _fail('Invalid native dependency identity.')
        if current in visiting:
            _fail('Cyclic native diagnostic dependency.')
        if current in entries:
            return
        entry = index.get('assets', {}).get(current)
        if not entry or entry.get('status') != 'complete' or entry.get('source_id') != manifest['source_id']:
            _fail('The exact diagnostic native asset/dependency is not complete: ' + current)
        visiting.add(current)
        lineage = entry.get('prefix_reuse') or {}
        dependencies = {lineage.get('source_training_instance_id'), lineage.get('resolved_checkpoint_owner'),
                        (entry.get('trace_source') or {}).get('training_instance_id')}
        for pointer in [entry.get('final_checkpoint', {}), *entry.get('checkpoints', {}).values()]:
            dependencies.add(pointer.get('storage_training_instance_id'))
            dependencies.add((pointer.get('inference_weights') or {}).get('storage_training_instance_id'))
        for dependency in dependencies - {None, current}:
            visit(dependency)
        entries[current] = entry
        visiting.remove(current)
    visit(tid)
    notes = [{'record_type_detail': 'training_asset_consumer', 'training_instance_id': tid}]
    # This verifies checkpoint/NPZ hashes, safe metadata, finite arrays, complete
    # training history and prefix ownership without unpickling learner snapshots.
    _verify_installed_merge_assets([{'records': notes}], original, manifest)
    return entries, {key: p._tree_hashes(root / key) for key in entries}


def _shared_originals(config, manifest, original):
    from pets_revision._learning_common import base_training_request
    from pets_revision.training import canonical_request
    baseline = _light_subject(manifest)
    assets = p._read(original / p._NATIVE_REL / 'training_index.json').get('assets', {})
    rows = []
    for block in range(1, 11):
        ids = {}
        for name in ('RLMutation', 'μPRL'):
            ctx = SimpleNamespace(config=config.method_settings.get(name, {}), clean_subject=baseline,
                                  study_config=config, training_block=block)
            request = base_training_request(ctx, block=block)
            ids[name] = p._digest(canonical_request(request, config, manifest['source_id'], baseline))
        rows.append({'training_block': block, 'training_instance_ids': ids,
                     'same_original_identity': ids['RLMutation'] == ids['μPRL'],
                     'original_asset_status': assets.get(ids['RLMutation'], {}).get('status', 'not_present'),
                     'required_producer_count_per_shared_id': 1})
    return rows


def _trace_arrays(path, pointer, steps):
    from pets_revision.persistence import TRACE_ARRAYS
    if p._sha(path) != pointer.get('sha256') or path.stat().st_size != pointer.get('bytes'):
        _fail('The saved failed trace has a hash or byte-count mismatch.')
    with np.load(path, allow_pickle=False) as loaded:
        if set(loaded.files) != set(TRACE_ARRAYS) or set(pointer.get('keys', [])) != set(loaded.files):
            _fail('The failed diagnostic trace does not contain the complete declared array set.')
        arrays = {key: loaded[key].copy() for key in loaded.files}
    shapes = {'observations': (steps + 1, 3), 'physical_states': (steps + 1, 2),
              'actions': (steps, 1), 'proposed_actions': (steps, 1),
              'rewards': (steps,), 'base_rewards': (steps,)}
    for key, value in arrays.items():
        if value.dtype.hasobject or not np.issubdtype(value.dtype, np.number) or not np.isfinite(value).all():
            _fail('The saved physical failed trace contains unsupported or nonfinite arrays: ' + key)
        if key in shapes and value.shape != shapes[key]:
            _fail('The saved failed trace shape is inconsistent: ' + key)
    if arrays['observed_observations'].shape not in {(steps, 3), (steps + 1, 3)}:
        _fail('The saved perceived-observation trace has inconsistent length.')
    return arrays


def _collect(original, destination, manifest):
    from pets_revision.persistence import CommitStore
    from pets_revision.config import FAULTS
    from pets_revision.campaign import _job_identity
    from pets_revision.task import validate_start, oracle
    unit = original / p._RESULT_REL / 'units' / p._digest(JOB)
    index_path = _safe_file(unit, 'commit_manifest.json')
    index_hash = p._sha(index_path)
    index = p._read(index_path)
    config = _configuration(original, destination, manifest)
    if (_light_subject(manifest).subject_id != manifest['subject_id']
            or manifest['historical_subject']['hashes'].get('checkpoint/ensemble.pt') != config.expected_checkpoint_sha256):
        _fail('Historical manifest checkpoint/subject identity is internally inconsistent.')
    expected_identity = _job_identity(config, JOB, _light_subject(manifest, condition=FAULTS['clean']), manifest['source_id'])
    if index.get('identity') != expected_identity or index.get('identity_hash') != p._digest(expected_identity):
        _fail('RLMutation native block 1 has an incompatible canonical identity.')
    for chunk in index.get('chunks', []):
        _safe_file(unit, chunk['path'])
    records = CommitStore(unit, expected_identity, read_only=True).records()
    matches = [r for r in records if r.get('record_type') == 'episode' and r.get('episode_id') == FAILED_EPISODE_ID]
    if len(matches) != 1:
        _fail('The one known failed RLMutation episode is missing or duplicated.')
    record = matches[0]
    request = record.get('request', {})
    request_keys = {'key', 'subject_id', 'start', 'role', 'action_prefix', 'env_options',
                    'state_overrides', 'planner_options', 'hook_spec', 'metadata', 'budget_scope', 'scope_index'}
    if set(request) != request_keys or p._digest(request) != record.get('request_id'):
        _fail('The failed request payload is incomplete or its identity changed.')
    if p._digest({'unit': index['identity_hash'], 'request': record['request_id']}) != FAILED_EPISODE_ID:
        _fail('The failed episode is not bound to this exact unit/request.')
    if (request['key'] != FAILED_REQUEST_KEY or request['budget_scope'] != 'native_evaluation'
            or request['scope_index'] != FAILED_SCOPE_INDEX or record.get('steps') != FAILED_STEPS
            or record.get('process_error') != FAILED_ERROR or record.get('failure') is not None
            or record.get('oracle_eligible') is not False or record.get('primary_endpoint_eligible') is not False):
        _fail('The observed failed request differs from the reported MSU numerical error.')
    if (record.get('framework') != 'RLMutation' or record.get('condition') != 'clean'
            or record.get('training_block') != 1 or record.get('tester_rep') is not None
            or record.get('budget_scope') != request['budget_scope']
            or record.get('scope_index') != request['scope_index'] or record.get('role') != request['role']):
        _fail('Failed episode metadata disagrees with its native request/unit scope.')
    if (request['role'] != 'native_evaluation' or request['action_prefix'] is not None
            or request['state_overrides'] is not None or request['planner_options'] is not None
            or request['hook_spec'] is not None or request['env_options'] != {} or request['metadata'] != {}):
        _fail('Unexpected intervention in the known native diagnostic request.')
    if validate_start(request['start']) != record.get('start') or request['start']['elapsed_steps'] != 0:
        _fail('Saved start configuration is not the exact original full-episode start.')
    pointer = record['trace']
    if pointer.get('sha256') != FAILED_TRACE_SHA256:
        _fail('The supplied failed trace differs from the originally reported trace hash.')
    trace_path = _safe_file(unit, pointer['path'])
    arrays = _trace_arrays(trace_path, pointer, FAILED_STEPS)
    if not np.isclose(arrays['base_rewards'].sum(), record.get('task_return'), rtol=0, atol=1e-10):
        _fail('The failed partial return disagrees with its physical reward trace.')
    verdict = oracle(float(record['task_return']), FAILED_STEPS, process_error=record['process_error'])
    if verdict['eligible'] or verdict['failure'] is not None:
        _fail('The frozen oracle unexpectedly treats the failed partial episode as eligible.')
    entries, trees = _asset_closure(original, FAILED_ASSET_ID, manifest)
    entry = entries[FAILED_ASSET_ID]
    operators = entry['effective_request'].get('operators', [])
    if operators != [{'operator': 'MSU', 'site': 'state_input', 'probability': 1.0}]:
        _fail('The exact training asset does not contain the declared MSU configuration.')
    asset_subject = _light_subject(manifest, checkpoint=entry['final_checkpoint']['sha256'],
        normalization=entry['effective_request']['normalization'], origin='native_learning_asset')
    for key in ('subject_id', 'controller_id', 'model_id'):
        if record.get(key) != getattr(asset_subject, key):
            _fail('Failed episode/loaded-native-asset identity mismatch: ' + key)
    if request['subject_id'] != asset_subject.subject_id:
        _fail('Failed request targets a different trained subject.')
    consumed = {r.get('training_instance_id') for r in records if r.get('record_type_detail') == 'training_asset_consumer'}
    if FAILED_ASSET_ID not in consumed:
        _fail('The failed native asset lacks its committed consumer provenance.')
    source_files = {original / p._RESULT_REL / 'manifest.json': p._sha(original / p._RESULT_REL / 'manifest.json'),
                    index_path: index_hash, trace_path: pointer['sha256']}
    for item in index['chunks']:
        source_files[_safe_file(unit, item['path'])] = item['sha256']
    historical = Path(manifest['historical_subject']['source_dir'])
    for name, expected in manifest['historical_subject']['hashes'].items():
        path = _safe_file(historical, name)
        if p._sha(path) != expected:
            _fail('Historical subject artifact changed: ' + name)
        source_files[path] = expected
    supporting = {}
    session_name = record.get('session_id')
    if session_name:
        if not isinstance(session_name, str) or Path(session_name).name != session_name:
            _fail('Invalid saved episode session ID.')
        session_path = unit / 'sessions' / (session_name + '.json')
        if session_path.is_file():
            p._absolute(session_path)
            session = p._read(session_path)
            if session.get('identity') != expected_identity or session.get('session_id') != session_name:
                _fail('Saved episode runtime session is foreign.')
            supporting['original_episode_session.json'] = session
            source_files[session_path] = p._sha(session_path)
    for filename, path in (
        ('latest_profile.json', original / 'artifacts/pets_pendulum' / p.KNOWN_STUDY_ID / 'profiles/latest_profile.json'),
        ('retained_reference_profile.json', p.reference_profile_path(original))):
        if path.is_file():
            p._absolute(path)
            value = p._read(path)
            if any(value.get(k) != manifest[k] for k in ('source_id', 'subject_id', 'scientific_config_id')):
                _fail('Supporting profile identifies a different study.')
            supporting[filename] = value
            source_files[path] = p._sha(path)
    value = {'original': original, 'destination': destination, 'manifest': manifest, 'unit': unit,
             'unit_index': index, 'record': record, 'arrays': arrays, 'trace_path': trace_path,
             'asset_entries': entries, 'asset_trees': trees, 'source_files': source_files,
             'supporting': supporting, 'config': config,
             'shared_originals': _shared_originals(config, manifest, original)}
    _verify_still_current(value)
    return value


def _verify_still_current(value):
    for path, expected in value['source_files'].items():
        if p._sha(path) != expected:
            _fail('Source evidence changed during diagnostic inspection: ' + str(path))
    latest = p._read(value['original'] / p._NATIVE_REL / 'training_index.json').get('assets', {})
    for tid, entry in value['asset_entries'].items():
        if latest.get(tid) != entry or p._tree_hashes(value['original'] / p._NATIVE_REL / tid) != value['asset_trees'][tid]:
            _fail('A selected native diagnostic asset changed during inspection.')
    p.verify_frozen_source(value['manifest'])


def inspect_rlmutation(original_project_root, diagnostic_root):
    """Verify the known failure; write an independent diagnostic snapshot only."""
    original, destination, manifest = _roots(original_project_root, diagnostic_root)
    print('Checking the saved RLMutation error and its completed MSU asset...', flush=True)
    value = _collect(original, destination, manifest)
    identity = {'protocol': PROTOCOL, 'source_id': manifest['source_id'], 'scientific_config_id': manifest['scientific_config_id'],
                'episode_id': FAILED_EPISODE_ID, 'request_id': value['record']['request_id'],
                'unit_last_hash': value['unit_index']['last_hash'], 'asset_id': FAILED_ASSET_ID,
                'asset_trees': value['asset_trees'], 'source_files': {str(k): v for k, v in value['source_files'].items()}}
    inspection_id = p._digest(identity)
    target = destination / 'inspections' / inspection_id
    destination.mkdir(parents=True, exist_ok=True)
    if target.exists():
        report = _read_completed_report(target, 'inspection.json')
        if (report.get('inspection_id') != inspection_id or report.get('source_identity') != identity
                or report.get('snapshot_directory') != str(target)
                or report.get('original_project_root') != str(original)
                or report.get('diagnostic_root') != str(destination)):
            _fail('An existing inspection snapshot conflicts with the source evidence.')
        for relative, sha in report['snapshot_files'].items():
            if p._sha(_safe_file(target, relative)) != sha:
                _fail('An existing diagnostic snapshot changed; refusing silent repair.')
        return report
    staging = destination / ('.inspection_staging_' + uuid.uuid4().hex)
    staging.mkdir()
    p._atomic_json(staging / 'failed_record.json', value['record'])
    p._copy_exact(value['trace_path'], staging / 'failed_trace.npz', FAILED_TRACE_SHA256)
    p._atomic_json(staging / 'original_study_manifest.json', manifest)
    p._atomic_json(staging / 'original_unit_commit_manifest.json', value['unit_index'])
    p._atomic_json(staging / 'selected_native_index_excerpt.json', {'schema': 'native_asset_index_v3', 'assets': value['asset_entries']})
    for filename, data in value['supporting'].items():
        p._atomic_json(staging / 'supporting' / filename, data)
    report = {'schema': PROTOCOL, 'inspection_id': inspection_id, 'created_at': p._now(),
        'original_project_root': str(original), 'diagnostic_root': str(destination), 'snapshot_directory': str(target),
        'source_identity': identity, 'status': 'known_error_verified', 'failed_request': value['record']['request'],
        'failed_episode_id': FAILED_EPISODE_ID, 'failed_native_asset_id': FAILED_ASSET_ID,
        'failed_error': FAILED_ERROR, 'saved_physical_steps': FAILED_STEPS,
        'original_oracle_eligible': False, 'original_failure': None,
        'original_unit_path': str(value['unit']), 'shared_original_populations': value['shared_originals'],
        'original_session_metadata_available': 'original_episode_session.json' in value['supporting'],
        'source_modified': False, 'production_execution_launched': False, 'native_learning_launched': False,
        'new_diagnostic_episodes': 0, 'replay_enabled_by_inspection': False,
        'diagnosis': 'The recorded numerical error is verified; its cause has not been established by inspection.',
        'continuation_status': 'blocked_until_numerical_outcome_and_shared_original_ownership_are_resolved',
        'cost_scope': 'external_diagnostic_inspection; not production efficiency',
        'snapshot_files': p._tree_hashes(staging)}
    _write_completed_report(staging / 'inspection.json', report)
    _verify_still_current(value)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging.rename(target)
    print('Verified the original error. No production episode or training job was executed.', flush=True)
    return report


def _runtime_snapshot(record, snapshot_directory):
    import torch
    from pets_revision.util import hardware
    current = hardware()
    session_path = Path(snapshot_directory) / 'supporting/original_episode_session.json'
    original = p._read(session_path).get('hardware') if session_path.is_file() else None
    return {'hardware': current, 'precision': p._precision_now(torch),
        'original_episode_hardware': original,
        'original_episode_hardware_id_matches': (current.get('hardware_id') == original.get('hardware_id')) if original else None,
        'original_episode_precision_flags': 'not_recorded_by_frozen_session_schema',
        'runtime_differences': p._runtime_differences(current, original) if original else None,
        'timing_scope': 'diagnostic_only; never substitute for production episode or framework costs'}


def _compare_prefix(saved, current):
    details = {}
    for key, before in saved.items():
        after = np.asarray(current.get(key, []))
        compatible = after.ndim == before.ndim and after.shape[1:] == before.shape[1:] and after.shape[0] >= before.shape[0]
        prefix = after[:len(before)] if compatible else np.empty(0)
        exact = bool(compatible and np.array_equal(prefix, before))
        finite = bool(compatible and np.isfinite(prefix).all())
        details[key] = {'saved_shape': list(before.shape), 'diagnostic_shape': list(after.shape), 'exact_prefix_equal': exact,
                        'max_absolute_difference': float(np.max(np.abs(prefix - before))) if finite and before.size else None}
    physical = [value['exact_prefix_equal'] for key, value in details.items() if key != 'observed_observations']
    return {'all_saved_physical_prefix_arrays_exact': all(v['exact_prefix_equal'] for v in details.values()),
        'completed_physical_action_reward_prefix_exact': all(physical),
        'perceived_observation_prefix_exact': details.get('observed_observations', {}).get('exact_prefix_equal'),
        'saved_attempted_observation_suffix_count': max(0, len(saved.get('observed_observations', [])) - len(saved.get('actions', []))),
        'arrays': details}


def replay_failed_request(original_project_root, diagnostic_root, device='cuda', max_new_episodes=1):
    """Replay exactly one failed request as diagnostic evidence; never resume production.

    A completed replay with the same inspection/runtime key is reused. An
    interrupted replay reservation is blocked rather than silently rerun. CPU
    runs remain explicit different-device diagnostics. No hooks or numerical
    stabilization alter the original planner, model, requests or oracle.
    """
    if type(max_new_episodes) is not int or max_new_episodes != 1:
        _fail('Diagnostic replay accepts exactly one requested episode; use inspect_rlmutation for zero execution.')
    if device not in {'cpu', 'cuda', 'cuda:0'}:
        _fail('Select explicitly cpu, cuda, or cuda:0; automatic fallback is prohibited.')
    inspection = inspect_rlmutation(original_project_root, diagnostic_root)
    original, destination, manifest = _roots(original_project_root, diagnostic_root)
    value = _collect(original, destination, manifest)
    snapshot = Path(inspection['snapshot_directory'])
    config = _configuration(original, destination, manifest, device)
    import torch
    from pets_revision.util import hardware, plain, atomic_bytes
    if device.startswith('cuda') and not torch.cuda.is_available():
        _fail('CUDA is unavailable; choose a GPU runtime or explicitly request a CPU diagnostic.')
    torch.set_num_threads(config.torch_threads)
    if hardware()['packages'].get('gymnasium') != manifest['environment_implementation']['gymnasium_version']:
        _fail('Gymnasium differs from the frozen environment. Restore the pinned dependency before reproducing its trajectory.')
    runtime = _runtime_snapshot(value['record'], snapshot)
    runtime['execution_device'] = device
    runtime['execution_context'] = ('explicit_cpu_diagnostic; separate from production GPU/efficiency results'
                                    if device == 'cpu' else 'explicit_gpu_diagnostic; not production efficiency')
    replay_identity = {'protocol': PROTOCOL, 'inspection_id': inspection['inspection_id'], 'requested_device': device,
                       'hardware_id': runtime['hardware']['hardware_id'], 'precision': runtime['precision']}
    replay_id = p._digest(replay_identity)
    output = destination / 'replays' / replay_id
    if (output / 'replay.json').is_file():
        result = _read_completed_report(output, 'replay.json')
        if (result.get('replay_identity') != replay_identity or result.get('replay_id') != replay_id
                or result.get('output_directory') != str(output)
                or result.get('original_episode_id') != FAILED_EPISODE_ID):
            _fail('Existing diagnostic replay identity is incompatible.')
        trace_path = _safe_file(output, result['trace']['path'])
        if p._sha(trace_path) != result['trace']['sha256'] or trace_path.stat().st_size != result['trace']['bytes']:
            _fail('Existing diagnostic replay trace is corrupt; refusing silent repair.')
        return {**result, 'reused_completed_diagnostic': True, 'new_episodes_this_call': 0}
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        _fail('A previous diagnostic replay was started but did not finish. Preserve it; do not automatically repeat an uncertain-cost episode.')
    output.mkdir()
    p._atomic_json(output / 'replay_reservation.json', {'replay_identity': replay_identity, 'created_at': p._now(),
        'maximum_new_physical_episodes': 1, 'status': 'reserved', 'diagnostic_only': True})
    from pets_revision.persistence import Heartbeat, TRACE_ARRAYS
    from pets_revision.subject import load_subject
    from pets_revision.training import TrainingManager
    from pets_revision.task import rollout
    with Heartbeat(output / 'status.json', {'task': 'rlmutation_diagnostic', 'replay_id': replay_id}, interval=30.) as heartbeat:
        baseline, observed_manifest = load_subject(config, heartbeat=heartbeat)
        if ({k: v for k, v in observed_manifest.items() if k != 'import_reused'} != manifest['historical_subject']
                or baseline.subject_id != manifest['subject_id']):
            _fail('Loaded historical subject does not reproduce the frozen identity.')
        manager = TrainingManager(config, baseline, manifest['source_id'], heartbeat, profile=None)
        asset = manager._load(FAILED_ASSET_ID, value['asset_entries'][FAILED_ASSET_ID])
        subject = asset['subject']
        record = value['record']
        if any(getattr(subject, key) != record[key] for key in ('subject_id', 'controller_id', 'model_id')):
            _fail('Loaded MSU model/controller differs from the failed request identity.')
        if manager.new_jobs != 0 or config.learning_enabled:
            _fail('A diagnostic attempted to enable native learning.')
        request = copy.deepcopy(record['request'])
        p._atomic_json(output / 'replay_reservation.json', {'replay_identity': replay_identity, 'created_at': p._now(),
            'maximum_new_physical_episodes': 1, 'status': 'episode_started', 'diagnostic_only': True})
        current = rollout(subject, request['start'], action_prefix=request['action_prefix'],
            env_options=request['env_options'], state_overrides=request['state_overrides'],
            planner_options=request['planner_options'], hook=None, heartbeat=heartbeat, metadata=request['metadata'])
        if manager.new_jobs != 0:
            _fail('Unexpected training activity in diagnostic replay.')
    arrays = {key: np.asarray(current[key]) for key in TRACE_ARRAYS}
    stream = io.BytesIO(); np.savez_compressed(stream, **arrays)
    atomic_bytes(output / 'diagnostic_trace.npz', stream.getvalue())
    comparison = _compare_prefix(value['arrays'], arrays)
    same_error = current.get('process_error') == FAILED_ERROR
    if same_error and current.get('steps') == FAILED_STEPS and comparison['all_saved_physical_prefix_arrays_exact']:
        label = 'same_numerical_error_and_saved_prefix_reproduced'
    elif same_error:
        label = 'numerical_error_observed_with_different_step_or_prefix'
    elif current.get('process_error'):
        label = 'different_diagnostic_process_error'
    else:
        label = 'original_error_not_reproduced_in_this_diagnostic'
    try:
        _verify_still_current(value)
        stable, stability_error = True, None
    except Exception as exc:
        stable, stability_error = False, {'type': type(exc).__name__, 'message': str(exc)}
    report = {'schema': PROTOCOL, 'replay_id': replay_id, 'replay_identity': replay_identity, 'created_at': p._now(),
        'output_directory': str(output), 'diagnostic_episode_id': p._digest({'diagnostic_replay': replay_identity}),
        'original_episode_id': FAILED_EPISODE_ID, 'original_error_preserved': True,
        'runtime': runtime, 'status': 'complete' if stable else 'source_changed_probe_retained',
        'interpretation': label if stable else 'source_changed_diagnostic_interpretation_withheld',
        'observed_replay_pattern': label, 'prefix_comparison': comparison,
        'source_stable_after_replay': stable, 'source_stability_error': stability_error,
        'diagnostic_result': plain({k: v for k, v in current.items() if k not in TRACE_ARRAYS}),
        'trace': {'path': 'diagnostic_trace.npz', 'sha256': p._sha(output / 'diagnostic_trace.npz'),
                  'bytes': (output / 'diagnostic_trace.npz').stat().st_size, 'keys': list(TRACE_ARRAYS)},
        'new_episodes_this_call': 1, 'maximum_new_physical_episodes': 1, 'production_observations_added': 0,
        'native_training_jobs_added': 0, 'production_records_modified': False,
        'root_cause_established': False, 'production_continuation_enabled': False,
        'scope': 'Diagnostic reproduction only; do not replace original errors, task outcomes, mutation kills or efficiency measurements.'}
    _write_completed_report(output / 'replay.json', report)
    print('Diagnostic result:', label, '| Production evidence remains unchanged.', flush=True)
    return report
