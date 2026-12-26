"""One isolated GPU check of a proposed reward-overflow correction.

This module never invokes a campaign, native trainer, or production writer.
The saved error is retained. A completed diagnostic is not production approval.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
from pathlib import Path
import uuid
import zipfile

import numpy as np
import torch
import pets_parallel as p
import pets_rlmutation_diagnostic as d
from pets_revision.subject import PETSSubject, PETSConfig, EnsembleDynamics, planning_reward

PROTOCOL = 'pets_msu_guarded_reward_gpu_diagnostic_v1'
FAILED_RECORD_SHA = 'de1b032270996ebcbd8d08fdab203601fd909695878e9996dbf896c724a9c90b'
FAILED_REQUEST_ID = 'af8921a1a3f0c56da94009a5a9703edc6409bb6a63590b0d2c68f59b5e3c7159'
WEIGHTS_SHA = 'c0c45f630a6bfeee1f5d0aeaa1bde7931b1d862f9d06f4028186954aef4f6079'
CANDIDATE_SHA = 'b0bbc9999130c160604233f1f73f84fc59837cd145231adb07d2d31966687204'
HELPER_HASHES = {
    'parallel': '41e1fed01cf30cddc9e2746124b67d7a361d0854563dd13b2a52d20743e2d77f',
    'diagnostic': '10ca2c997c954885961cc812fa485e1c3bf0cf72f620326668e3e7f527dd459d',
}
SPECIFICATION = {
    'neural_computation': 'unchanged_float32', 'state_projection': 'none',
    'reward': 'preserve_finite_float32_entries; replace_only_nonfinite_entries_with_finite_float64_formula_cast_to_float32',
    'unrepresentable_or_nonfinite_state': 'retain_original_nonfinite_reward_and_frozen_error',
    'accumulation': 'unchanged_float32_order', 'action_fallback': 'none',
    'maximum_new_physical_episodes': 1, 'episode_steps': 200,
    'planning_probes': 'one_known_candidate_batch; frozen_manual_and_guarded_evaluations',
}


def _require(condition, message):
    if not condition:
        raise p.ParallelContinuationError(message)


def _array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def _range(tensor):
    finite = tensor[torch.isfinite(tensor)]
    return [float(finite.min()), float(finite.max())] if finite.numel() else None


def guard_reward(states, actions, original_reward=None):
    """Pure tensor calculation; usable in CPU tests, with no environment execution."""
    reward = planning_reward(states, actions) if original_reward is None else original_reward
    _require(states.dtype == actions.dtype == reward.dtype == torch.float32,
             'The numerical candidate requires the original float32 computation.')
    bad = ~torch.isfinite(reward)
    stats = {'nonfinite_original_entries': int(bad.sum()), 'recovered_entries': 0,
             'unresolved_entries': int(bad.sum())}
    if not bool(bad.any()):
        return reward, stats
    if not bool(torch.isfinite(states).all() and torch.isfinite(actions).all()):
        return reward, {**stats, 'reason': 'nonfinite_model_state_or_action_not_repaired'}
    wide = -(torch.atan2(states[:, 1].double(), states[:, 0].double()).square()
             + .1 * states[:, 2].double().square() + .001 * actions[:, 0].double().square())
    cast = wide.float()
    recover = bad & torch.isfinite(wide) & torch.isfinite(cast)
    stats.update(recovered_entries=int(recover.sum()), unresolved_entries=int((bad & ~recover).sum()),
                 wide_reward_finite_range=_range(wide), maximum_absolute_predicted_velocity=float(states[:, 2].abs().max()))
    return torch.where(recover, cast, reward), stats


class GuardedDiagnosticSubject(PETSSubject):
    """An isolated candidate controller; the frozen class and globals stay intact."""
    def __init__(self, original, code_sha):
        super().__init__(original.model, original.cfg, checkpoint_hash=original.checkpoint_hash,
                         device=original.device, normalization=copy.deepcopy(original.normalization),
                         backend=original.backend, condition=copy.deepcopy(original.condition),
                         origin=original.origin, manifest=copy.deepcopy(original.manifest))
        self.original_controller_id = original.controller_id
        self.original_subject_id = original.subject_id
        self.controller_id = p._digest({'original_controller_id': original.controller_id,
                                       'protocol': PROTOCOL, 'specification': SPECIFICATION, 'code_sha256': code_sha})
        self.subject_id = p._digest({'model': self.model_id, 'controller': self.controller_id})
        self.guard_events = []
        self.plan_calls = 0
        self.current_iteration = 0

    def plan(self, obs, rng, *, options=None, diagnostics=False):
        self.plan_calls += 1
        self.current_iteration = 0
        return super().plan(obs, rng, options=options, diagnostics=diagnostics)

    def _evaluate(self, obs, actions, idx, *, reward_policy=None, reference=False, audit=False):
        _require(not reference and reward_policy is None and self.condition == {'kind': 'clean'},
                 'The isolated candidate supports only this exact clean native MSU request.')
        n, horizon, _ = actions.shape
        states = obs.unsqueeze(0).repeat(n, 1)
        acts = torch.as_tensor(actions, dtype=self.dtype, device=self.device)
        total = torch.zeros(n, dtype=torch.float32, device=self.device)
        iteration = self.current_iteration
        self.current_iteration += 1
        first_read = None
        for t in range(horizon):
            act = acts[:, t]
            x = torch.cat([states, act], -1)
            if t == 0 and audit:
                delta, reference_delta = self._delta(x, idx, audit=True)
            else:
                delta = self._delta(x, idx)
            if t == 0:
                values = (x[0], delta[0], reference_delta[0]) if audit else (x[0], delta[0])
                first_read = tuple(value.detach() for value in values)
            states = states + delta
            reward, event = guard_reward(states, act)
            if event['nonfinite_original_entries']:
                self.guard_events.append({'physical_action_attempt': self.plan_calls, 'cem_iteration': iteration,
                                          'member': int(idx), 'imagined_step': t + 1, **event})
            total += reward.float()
        return total.cpu().numpy(), tuple(v.cpu().tolist() for v in first_read)


def reconstruct_failing_batch(record):
    """Reconstruct random draws only: no model inference or environment step."""
    state = record['planner_rng_before']
    rng = np.random.RandomState()
    rng.set_state((state[0], np.asarray(state[1], np.uint32), int(state[2]), int(state[3]), float(state[4])))
    mean, std = np.zeros((20, 1), np.float32), np.ones((20, 1), np.float32)
    _require(len(record['planner_diagnostics']) == 14, 'Unexpected completed planning prefix.')
    members = 0
    first_hashes = 0
    for diagnostic in record['planner_diagnostics']:
        _require(len(diagnostic['iterations']) == 4, 'The saved CEM iteration count changed.')
        for iteration, saved in enumerate(diagnostic['iterations']):
            actions = np.clip(rng.normal(mean, std, (400, 20, 1)), -2., 2.)
            member = int(rng.randint(5))
            _require(member == saved['sampled_member'] == saved['used_member'], 'CEM member draw differs from saved evidence.')
            members += 1
            if iteration == 0:
                _require(_array_sha(actions) == saved['candidate_sha256'], 'Initial CEM candidate batch differs from saved evidence.')
                first_hashes += 1
    actions = np.clip(rng.normal(mean, std, (400, 20, 1)), -2., 2.)
    member = int(rng.randint(5))
    after, saved_after = rng.get_state(), record['planner_rng_after']
    _require(after[0] == saved_after[0] and np.array_equal(after[1], saved_after[1])
             and after[2:] == tuple(saved_after[2:]), 'The failed planning RNG boundary differs.')
    _require(member == 0 and _array_sha(actions) == CANDIDATE_SHA, 'The known failing population differs.')
    return actions, member, {'completed_member_draws_verified': members, 'initial_candidate_hashes_verified': first_hashes,
                             'failed_population_sha256': CANDIDATE_SHA, 'post_error_rng_exact': True,
                             'physical_action_attempt': 15, 'cem_iteration': 0, 'member': member}


def audit_planning_batch(subject, observation, actions, member):
    """Instrument the one known 400-by-20 population; never execute an episode."""
    _require(subject.normalization == {'kind': 'identity'}, 'Unexpected native normalization.')
    rows, first = [], None
    with torch.no_grad():
        obs = torch.as_tensor(observation, dtype=subject.dtype, device=subject.device)
        frozen, _ = PETSSubject._evaluate(subject, obs, actions, member, audit=True)
        states = obs.unsqueeze(0).repeat(len(actions), 1)
        acts = torch.as_tensor(actions, dtype=subject.dtype, device=subject.device)
        total = torch.zeros(len(actions), dtype=torch.float32, device=subject.device)
        guarded = torch.zeros_like(total)
        finite_rewards_preserved = True
        for t in range(actions.shape[1]):
            act = acts[:, t]
            value = torch.cat([states, act], -1)
            stages = {'model_input': value}
            for index, layer in enumerate(subject.model.models[member].net):
                value = layer(value)
                stages['network_layer_' + str(index)] = value
            states = states + value
            stages['state_addition'] = states
            stages['velocity_square'] = states[:, 2].square()
            reward = planning_reward(states, act)
            repaired, repair = guard_reward(states, act, reward)
            mask = torch.isfinite(reward)
            finite_rewards_preserved &= bool(torch.equal(reward[mask].view(torch.int32), repaired[mask].view(torch.int32)))
            total += reward.float()
            guarded += repaired.float()
            stages.update(planning_reward=reward, return_accumulation=total)
            bad = {key: int((~torch.isfinite(value)).sum()) for key, value in stages.items() if not torch.isfinite(value).all()}
            if bad and first is None:
                first = {'imagined_step': t + 1, 'operation': next(iter(bad)), 'counts': bad}
            rows.append({'imagined_step': t + 1, 'state_all_finite': bool(torch.isfinite(states).all()),
                         'predicted_velocity_finite_range': _range(states[:, 2]), 'nonfinite_counts': bad, 'guard': repair})
        manual, fixed = total.cpu().numpy(), guarded.cpu().numpy()
    _require(manual.tobytes() == frozen.tobytes(), 'Manual operation audit does not match the frozen evaluator.')
    finite = np.isfinite(frozen)
    unchanged = fixed[finite].tobytes() == frozen[finite].tobytes()
    return {'candidate_count': len(actions), 'horizon': actions.shape[1], 'first_nonfinite': first,
            'frozen_nonfinite_candidate_count': int((~finite).sum()),
            'guarded_all_returns_finite': bool(np.isfinite(fixed).all()),
            'originally_finite_candidate_returns_bitwise_unchanged': unchanged,
            'originally_finite_rewards_bitwise_unchanged': finite_rewards_preserved,
            'manual_frozen_evaluator_bitwise_match': True, 'guarded_return_range': _range(guarded), 'steps': rows}


def _runtime_gate(device):
    from pets_revision.util import hardware
    _require(device in {'cuda', 'cuda:0'}, 'This check requires an explicit CUDA GPU; CPU fallback is disabled.')
    _require(torch.cuda.is_available(), 'CUDA is unavailable; no diagnostic episode was started.')
    torch.set_num_threads(1)
    current = hardware()
    required = {'gymnasium': '1.2.2', 'numpy': '2.3.5', 'torch': '2.14.1+cu130'}
    _require(all(current['packages'].get(key) == expected for key, expected in required.items()),
             'Restore the diagnostic notebook pinned Gymnasium, NumPy and original PyTorch runtime before this GPU check.')
    _require(current['cuda_version'] == '13.0' and torch.get_default_dtype() == torch.float32,
             'CUDA build or default precision differs from the known diagnostic context.')
    return {'hardware': current, 'precision': p._precision_now(torch), 'execution_device': device,
            'cost_scope': 'external_diagnostic_only; never production efficiency'}


def _inputs(original_project_root, diagnostic_root, supplied):
    _require(p._sha(Path(p.__file__)) == HELPER_HASHES['parallel']
             and p._sha(Path(d.__file__)) == HELPER_HASHES['diagnostic'], 'External diagnostic helpers changed.')
    original, destination, manifest = d._roots(original_project_root, diagnostic_root)
    p._separate(destination, original.parent / (original.name + '-pets-reps6-10'))
    _require(not any((ancestor / p._RESULT_REL / 'manifest.json').is_file()
                     for ancestor in (destination, *destination.parents)),
             'The diagnostic output is inside a production project; choose a separate diagnostic root.')
    inspection_id = supplied.get('inspection_id', '')
    _require(len(inspection_id) == 64 and all(c in '0123456789abcdef' for c in inspection_id), 'Invalid inspection identity.')
    snapshot = destination / 'inspections' / inspection_id
    inspection = d._read_completed_report(snapshot, 'inspection.json')
    inspection_sha = p._sha(snapshot / 'inspection.json')
    _require(inspection == supplied and p._digest(inspection['source_identity']) == inspection_id,
             'Use the exact verified inspection supplied with this diagnostic request.')
    _require(inspection['inspection_id'] == inspection_id and inspection['snapshot_directory'] == str(snapshot)
             and inspection['original_project_root'] == str(original) and inspection['diagnostic_root'] == str(destination),
             'Inspection roots or identities differ.')
    source_identity = inspection['source_identity']
    _require(source_identity['source_id'] == manifest['source_id']
             and source_identity['scientific_config_id'] == manifest['scientific_config_id']
             and source_identity['episode_id'] == d.FAILED_EPISODE_ID and source_identity['asset_id'] == d.FAILED_ASSET_ID
             and inspection['status'] == 'known_error_verified', 'Inspection identifies a different source, episode or asset.')
    _require(set(inspection['snapshot_files']) == {'failed_record.json', 'failed_trace.npz',
        'original_study_manifest.json', 'original_unit_commit_manifest.json', 'selected_native_index_excerpt.json',
        'supporting/latest_profile.json', 'supporting/original_episode_session.json',
        'supporting/retained_reference_profile.json'}, 'The known eight-file snapshot changed.')
    pins = {snapshot / 'inspection.json': inspection_sha,
            snapshot / 'inspection.sha256.json': p._sha(snapshot / 'inspection.sha256.json'),
            Path(p.__file__): HELPER_HASHES['parallel'], Path(d.__file__): HELPER_HASHES['diagnostic']}
    for relative, sha in inspection['snapshot_files'].items():
        path = d._safe_file(snapshot, relative)
        _require(p._sha(path) == sha, 'Snapshot checksum mismatch: ' + relative)
        pins[path] = sha
    record = p._read(snapshot / 'failed_record.json')
    _require(p._sha(snapshot / 'failed_record.json') == FAILED_RECORD_SHA,
             'The exact recorded failed request changed; do not substitute another episode.')
    _require(p._digest(record['request']) == record['request_id'] == source_identity['request_id'] == FAILED_REQUEST_ID,
             'The recorded request and inspection identity disagree.')
    _require(p._read(snapshot / 'original_study_manifest.json') == manifest,
             'The snapshot and original frozen study manifest disagree.')
    entry = p._read(snapshot / 'selected_native_index_excerpt.json')['assets'][d.FAILED_ASSET_ID]
    _require(record['episode_id'] == d.FAILED_EPISODE_ID and record['process_error'] == d.FAILED_ERROR
             and record['failure'] is None and record['oracle_eligible'] is False
             and record['request'] == inspection['failed_request'] and record['steps'] == 14,
             'The selected failure record changed.')
    _require(entry['status'] == 'complete' and entry['source_id'] == manifest['source_id']
             and entry['training_instance_id'] == d.FAILED_ASSET_ID
             and p._digest(entry['effective_request']) == d.FAILED_ASSET_ID
             and entry['effective_request']['operators'] == [{'operator': 'MSU', 'site': 'state_input', 'probability': 1.0}],
             'The selected native MSU asset changed.')
    pointer = entry['final_checkpoint']['inference_weights']
    _require(pointer['sha256'] == WEIGHTS_SHA and pointer['bytes'] == 333901
             and pointer['storage_training_instance_id'] == d.FAILED_ASSET_ID, 'The selected inference weights changed.')
    weight_path = d._safe_file(original / p._NATIVE_REL / d.FAILED_ASSET_ID, pointer['path'])
    _require(p._sha(weight_path) == WEIGHTS_SHA and weight_path.stat().st_size == 333901, 'Inference weights are corrupt.')
    pins[weight_path] = WEIGHTS_SHA
    unit = original / p._RESULT_REL / 'units' / p._digest(d.JOB)
    for path in (original / p._RESULT_REL / 'manifest.json', unit / 'commit_manifest.json', unit / record['trace']['path']):
        expected = inspection['source_identity']['source_files'].get(str(path))
        _require(expected and p._sha(path) == expected, 'Selected original evidence changed: ' + str(path))
        pins[path] = expected
    arrays = d._trace_arrays(snapshot / 'failed_trace.npz', record['trace'], 14)
    return {'original': original, 'destination': destination, 'manifest': manifest, 'inspection': inspection,
            'inspection_sha': inspection_sha,
            'record': record, 'entry': entry, 'weights': weight_path, 'arrays': arrays, 'pins': pins}


def _verify_inputs(value):
    for path, sha in value['pins'].items():
        _require(p._sha(p._absolute(path)) == sha, 'Selected input changed during the diagnostic: ' + str(path))
    assets = p._read(value['original'] / p._NATIVE_REL / 'training_index.json')['assets']
    _require(assets.get(d.FAILED_ASSET_ID) == value['entry'], 'Selected native index entry changed.')
    p.verify_frozen_source(value['manifest'])


def _load_subject(value, device):
    entry = value['entry']
    model = EnsembleDynamics(4, 3, 5, 128, entry['effective_request']['activation'])
    expected = model.state_dict()
    with np.load(value['weights'], allow_pickle=False) as archive:
        _require(set(archive.files) == set(expected) | {'__metadata__'}, 'Inference parameter names changed.')
        metadata = json.loads(str(archive['__metadata__'].item()))
        _require(metadata == {'format': 'native_inference_arrays_v1', 'created_by': 'pets_revision_3.0.0',
            'training_instance_id': d.FAILED_ASSET_ID, 'source_id': value['manifest']['source_id'],
            'source_checkpoint_sha256': entry['final_checkpoint']['sha256']}, 'Inference metadata changed.')
        state = {}
        for name, tensor in expected.items():
            array = archive[name]
            _require(array.shape == tuple(tensor.shape) and array.dtype == tensor.numpy().dtype
                     and np.isfinite(array).all(), 'Invalid inference parameter: ' + name)
            state[name] = torch.from_numpy(array.copy())
    model.load_state_dict(state)
    subject = PETSSubject(model, PETSConfig(**entry['effective_request']['planner_config']),
        checkpoint_hash=entry['final_checkpoint']['sha256'], device=device,
        normalization=entry['effective_request']['normalization'], backend='batched_semantic',
        origin='native_learning_asset', manifest=entry)
    _require(all(getattr(subject, key) == value['record'][key] for key in ('subject_id', 'controller_id', 'model_id')),
             'Loaded native subject identity differs from the failed request.')
    return subject


def _export(output, report):
    _require(d._read_completed_report(output, 'report.json') == report, 'Completed report changed before export.')
    selected = ['report.json', 'report.sha256.json', *report['files']]
    hashes = {name: p._sha(d._safe_file(output, name)) for name in selected}
    _require(all(hashes[name] == sha for name, sha in report['files'].items()), 'Completed diagnostic evidence changed.')
    target = output / ('RLMutation_numerical_check_' + report['check_id'][:12] + '.zip')
    temporary = target.with_name(target.name + '.partial_' + uuid.uuid4().hex)
    with zipfile.ZipFile(temporary, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for relative in selected:
            path = d._safe_file(output, relative)
            data = path.read_bytes()
            _require(hashlib.sha256(data).hexdigest() == hashes[relative], 'Completed diagnostic evidence changed.')
            archive.writestr(relative, data)
    _require(all(p._sha(d._safe_file(output, name)) == sha for name, sha in hashes.items()),
             'Completed evidence changed during export.')
    temporary.replace(target)
    return str(target)


def _finish_without_episode(output, value, identity, check_id, runtime, audit):
    try:
        _verify_inputs(value)
        stable, source_error = True, None
    except Exception as exc:
        stable, source_error = False, {'type': type(exc).__name__, 'message': str(exc)}
    report = {'schema': PROTOCOL, 'identity': identity, 'check_id': check_id, 'output_directory': str(output),
        'created_at': p._now(), 'status': 'planning_check_not_passed' if stable else 'source_changed_probe_retained',
        'interpretation': 'planning_check_not_passed_no_episode_executed' if stable else 'source_changed_interpretation_withheld',
        'runtime': runtime, 'specification': SPECIFICATION, 'planning_audit': audit,
        'original_episode_id': d.FAILED_EPISODE_ID, 'original_error_preserved': stable,
        'original_failure': None, 'original_oracle_eligible': False, 'original_process_error': d.FAILED_ERROR,
        'diagnostic_result': None, 'trace': None, 'prefix_comparison': None, 'guard_events': [],
        'source_stable_after_check': stable, 'source_stability_error': source_error,
        'files': {'planning_audit.json': p._sha(output / 'planning_audit.json')},
        'maximum_new_physical_episodes': 1, 'new_episodes_this_call': 0, 'production_observations_added': 0,
        'native_training_jobs_added': 0, 'production_records_modified': False, 'production_continuation_enabled': False,
        'production_endpoint_eligible': False, 'production_fix_validated': False,
        'scope': 'Bounded planning diagnostic; no physical episode executed.'}
    d._write_completed_report(output / 'report.json', report)
    attachment = _export(output, report)
    print('Planning check requires review. Attach this ZIP:', attachment, flush=True)
    return {**report, 'zip_path': attachment}


def run_numerical_check(original_project_root, diagnostic_root, inspection, device='cuda', max_new_episodes=1):
    """Verify one planning batch and at most one new, isolated, repaired episode."""
    _require(type(max_new_episodes) is int and max_new_episodes == 1, 'The diagnostic accepts exactly a one-episode maximum.')
    runtime = _runtime_gate(device)
    value = _inputs(original_project_root, diagnostic_root, inspection)
    code_path = p._absolute(Path(__file__))
    code_sha = p._sha(code_path)
    value['pins'][code_path] = code_sha
    _verify_inputs(value)
    original_hw = p._read(Path(inspection['snapshot_directory']) / 'supporting/original_episode_session.json')['hardware']
    runtime['original_hardware'] = original_hw
    runtime['differences_from_original'] = p._runtime_differences(runtime['hardware'], original_hw)
    identity = {'protocol': PROTOCOL, 'specification_sha256': p._digest(SPECIFICATION), 'helper_sha256': code_sha,
                'dependency_hashes': HELPER_HASHES, 'inspection_id': inspection['inspection_id'],
                'inspection_sha256': value['inspection_sha'],
                'weights_sha256': WEIGHTS_SHA, 'runtime': runtime, 'requested_device': device}
    check_id = p._digest(identity)
    output = value['destination'] / 'numerical_checks' / check_id
    if (output / 'report.json').exists():
        report = d._read_completed_report(output, 'report.json')
        _require(report['identity'] == identity and report['check_id'] == check_id
                 and report['output_directory'] == str(output), 'Completed numerical-check identity changed.')
        for relative, sha in report['files'].items():
            _require(p._sha(d._safe_file(output, relative)) == sha, 'Completed numerical-check evidence changed.')
        return {**report, 'new_episodes_this_call': 0, 'reused_completed_diagnostic': True, 'zip_path': _export(output, report)}
    output.parent.mkdir(parents=True, exist_ok=True)
    _require(not output.exists(), 'An earlier numerical check was reserved but unfinished. Preserve it; automatic retry is blocked.')
    output.mkdir(exist_ok=False)
    p._atomic_json(output / 'reservation.json', {'identity': identity, 'status': 'reserved', 'created_at': p._now(),
                                               'maximum_new_physical_episodes': 1})
    print('Numerical check: verifying the exact failing planning population...', flush=True)
    try:
        original = _load_subject(value, device)
        actions, member, reconstruction = reconstruct_failing_batch(value['record'])
        audit = audit_planning_batch(original, value['arrays']['observed_observations'][-1], actions, member)
        audit['reconstruction'] = reconstruction
    except Exception as exc:
        audit = {'status': 'planning_probe_error', 'error': {'type': type(exc).__name__, 'message': str(exc)}}
    p._atomic_json(output / 'planning_audit.json', audit)
    expected = (audit.get('first_nonfinite') is not None and audit['first_nonfinite']['operation'] == 'velocity_square'
                and audit['guarded_all_returns_finite'] and audit['originally_finite_candidate_returns_bitwise_unchanged']
                and audit['originally_finite_rewards_bitwise_unchanged'])
    if not expected:
        return _finish_without_episode(output, value, identity, check_id, runtime, audit)
    try:
        _verify_inputs(value)
    except Exception as exc:
        audit['pre_episode_source_error'] = {'type': type(exc).__name__, 'message': str(exc)}
        p._atomic_json(output / 'planning_audit.json', audit)
        return _finish_without_episode(output, value, identity, check_id, runtime, audit)
    candidate = GuardedDiagnosticSubject(original, code_sha)
    from pets_revision.persistence import Heartbeat, TRACE_ARRAYS
    from pets_revision.task import rollout
    from pets_revision.util import plain, atomic_bytes
    p._atomic_json(output / 'reservation.json', {'identity': identity, 'status': 'episode_started',
                                               'created_at': p._now(), 'maximum_new_physical_episodes': 1})
    print('Planning audit passed. Running one isolated 200-step diagnostic episode...', flush=True)
    with Heartbeat(output / 'status.json', {'task': 'rlmutation_numerical_check', 'check_id': check_id}, interval=15.) as heartbeat:
        result = rollout(candidate, copy.deepcopy(value['record']['request']['start']), heartbeat=heartbeat,
                         metadata={'diagnostic_only': True, 'common_endpoint_eligible': False})
    arrays = {key: np.asarray(result[key]) for key in TRACE_ARRAYS}
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    atomic_bytes(output / 'diagnostic_trace.npz', stream.getvalue())
    comparison = d._compare_prefix(value['arrays'], arrays)
    try:
        _verify_inputs(value)
        stable, source_error = True, None
    except Exception as exc:
        stable, source_error = False, {'type': type(exc).__name__, 'message': str(exc)}
    completed = result['steps'] == 200 and result['process_error'] is None
    label = ('one_diagnostic_episode_completed_with_saved_prefix_exact'
             if completed and comparison['all_saved_physical_prefix_arrays_exact'] else 'diagnostic_requires_review')
    report = {'schema': PROTOCOL, 'identity': identity, 'check_id': check_id, 'output_directory': str(output),
        'created_at': p._now(), 'status': 'complete' if stable else 'source_changed_probe_retained',
        'interpretation': label if stable else 'source_changed_interpretation_withheld',
        'runtime': runtime, 'specification': SPECIFICATION, 'prefix_comparison': comparison,
        'original_episode_id': d.FAILED_EPISODE_ID, 'original_error_preserved': stable,
        'original_failure': None, 'original_oracle_eligible': False, 'original_process_error': d.FAILED_ERROR,
        'production_endpoint_eligible': False,
        'original_controller_id': original.controller_id, 'candidate_controller_id': candidate.controller_id,
        'original_subject_id': original.subject_id, 'candidate_subject_id': candidate.subject_id,
        'diagnostic_result': plain({key: val for key, val in result.items() if key not in TRACE_ARRAYS}),
        'guard_events': candidate.guard_events, 'source_stable_after_check': stable, 'source_stability_error': source_error,
        'files': {name: p._sha(output / name) for name in ('planning_audit.json', 'diagnostic_trace.npz')},
        'trace': {'path': 'diagnostic_trace.npz', 'sha256': p._sha(output / 'diagnostic_trace.npz'),
                  'bytes': (output / 'diagnostic_trace.npz').stat().st_size, 'keys': list(TRACE_ARRAYS)},
        'maximum_new_physical_episodes': 1, 'new_episodes_this_call': 1, 'production_observations_added': 0,
        'native_training_jobs_added': 0, 'production_records_modified': False, 'production_continuation_enabled': False,
        'production_fix_validated': False, 'scope': 'One isolated numerical diagnostic; no production outcome or efficiency replacement.'}
    d._write_completed_report(output / 'report.json', report)
    attachment = _export(output, report)
    print('Numerical diagnostic:', report['interpretation'], flush=True)
    print('Attach this ZIP:', attachment, flush=True)
    return {**report, 'zip_path': attachment}
