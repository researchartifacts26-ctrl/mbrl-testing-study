"""Separately identified RLMutation continuation using a frozen native learner.

Worker A owns the ten shared originals. Worker C owns new RLMutation mutants
and corrected native evaluation ledgers. No original campaign file is written.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager
from dataclasses import replace
import fcntl
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import time
import types
import uuid
import zipfile

import numpy as np
import torch
import pets_parallel as p
import pets_rlmutation_diagnostic as d
import PETS_RLMutation_Numerical_Check as numerical
import pets_rl_c_controller as controller
import pets_rl_c_assets as assets_module
from pets_rl_c_assets import RLAssetBroker
from pets_revision.config import StudyConfig
from pets_revision.context import MethodContext
from pets_revision.persistence import Heartbeat, TRACE_ARRAYS
from pets_revision.util import (atomic_bytes, plain, hardware, PrerequisiteBlocked,
                                BudgetExhausted, EvidenceError)

PROTOCOL = 'pets_rlmutation_separate_corrected_native_execution_v1'
EXTENSION_DIRECTORY = 'rlmutation_guarded_v1'
DEFAULT_C_PROJECT = '/content/drive/MyDrive/mbrl-testing-revision-pets-rlmutation-guarded-v1'
REFERENCE_CHECK_ID = '5ef47e3c7a2281d9c9b9f91ba2a8a43177a2485b86c3b1ff08ef838f7f3c729f'
REFERENCE_REPORT_SHA = '377be4cce2b6951618855d792e76733964addb4faaaf34837d954591aa97f442'
REFERENCE_TRACE_SHA = '3670cd1064b0fef7c17c56176d44e41d54fbb8dae431095ad90b2f0a01795c73'
NUMERICAL_HELPER_SHA = 'e099003115dd5e64a99f17799313532a6b72db76d53ad97141270736c5255fdf'
TERMINAL = {'complete', 'scientific_precondition_ineligible', 'methodologically_ineligible',
            'operator_ineligible', 'ineligible', 'no_eligible_nontrivial_killable_mutants'}
_LOADED_CODE_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _require(condition, message):
    if not condition:
        raise p.ParallelContinuationError(message)


def _job(block):
    return {'framework': 'RLMutation', 'condition': 'clean', 'tester_rep': None,
            'training_block': block, 'stage': 'native_population' if block is None else 'native_block'}


def _terminal(status, block):
    return status in TERMINAL or str(status).startswith('inconclusive') or (block is not None and status == 'pending_population')


def _reference(diagnostic_root):
    root = p._absolute(diagnostic_root)
    directory = root / 'numerical_checks' / REFERENCE_CHECK_ID
    report = d._read_completed_report(directory, 'report.json')
    _require(p._sha(directory / 'report.json') == REFERENCE_REPORT_SHA,
             'The known successful GPU diagnostic report is missing or changed.')
    _require(report['check_id'] == REFERENCE_CHECK_ID and report['status'] == 'complete'
             and report['interpretation'] == 'one_diagnostic_episode_completed_with_saved_prefix_exact'
             and report['diagnostic_result']['steps'] == 200 and report['diagnostic_result']['process_error'] is None,
             'The reference diagnostic did not complete the required verified episode.')
    for relative, sha in report['files'].items():
        _require(p._sha(d._safe_file(directory, relative)) == sha, 'Reference GPU diagnostic evidence changed.')
    _require(report['trace']['sha256'] == REFERENCE_TRACE_SHA, 'Reference corrected trace identity changed.')
    inspection_directory = root / 'inspections' / report['identity']['inspection_id']
    inspection = d._read_completed_report(inspection_directory, 'inspection.json')
    _require(p._sha(inspection_directory / 'inspection.json') == report['identity']['inspection_sha256'],
             'Reference inspection identity changed.')
    with np.load(d._safe_file(directory, report['trace']['path']), allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    _require(set(arrays) == set(TRACE_ARRAYS) and all(np.isfinite(x).all() for x in arrays.values()),
             'Reference corrected trace arrays are invalid.')
    return {'directory': directory, 'report': report, 'inspection': inspection, 'arrays': arrays}


def _configuration(original, project, manifest):
    values = copy.deepcopy(manifest['scientific_config'])
    values.update(project_root=str(project), original_agents_root=p._agents_root(manifest),
        local_work_root='/content/pets_rlmutation_c_guarded_work', mode='continue_campaign',
        frameworks=('RLMutation',), conditions=('clean',), stages=('preparation', 'native_population'),
        tester_repetitions=(), native_blocks=tuple(range(1, 11)), first_training_block=1,
        worker_count=1, worker_id=0, training_worker_id=0, learning_enabled=True,
        require_profile_for_learning=True, device='cuda', torch_threads=1, native_first_block_only=False)
    config = StudyConfig(**values).validate()
    _require(config.scientific_id == manifest['scientific_config_id'], 'Frozen scientific settings changed.')
    return config


def _execution_identity(manifest):
    modules = {'coordinator': Path(__file__), 'controller': Path(controller.__file__),
               'asset_broker': Path(assets_module.__file__), 'numerical_diagnostic': Path(numerical.__file__),
               'parallel_helper': Path(p.__file__), 'diagnostic_helper': Path(d.__file__)}
    hashes = {name: p._sha(path) for name, path in modules.items()}
    _require(hashes['coordinator'] == _LOADED_CODE_SHA, 'Coordinator file changed after import; reload the notebook setup.')
    _require(hashes['numerical_diagnostic'] == NUMERICAL_HELPER_SHA, 'The verified numerical helper changed.')
    _require(hashes['parallel_helper'] == numerical.HELPER_HASHES['parallel']
             and hashes['diagnostic_helper'] == numerical.HELPER_HASHES['diagnostic'], 'Frozen external helpers changed.')
    base = {'protocol': PROTOCOL, 'core_source_id': manifest['source_id'],
            'scientific_config_id': manifest['scientific_config_id'], 'module_hashes': hashes,
            'evaluation_policy': controller.policy_identity(),
            'training_policy': 'unchanged_frozen_learner; A_owns_shared_originals; C_owns_new_RLMutation_mutants',
            'native_sampling': 'unchanged_frozen_RLMutation_population_and_start_generation'}
    return {**base, 'execution_id': p._digest(base)}, {path: hashes[name] for name, path in modules.items()}


def _setup(original_project_root, c_project_root, diagnostic_root, *, create=True):
    original, project = p._separate(original_project_root, c_project_root)
    diagnostic = p._absolute(diagnostic_root)
    p._separate(project, diagnostic)
    p._separate(project, original.parent / (original.name + '-pets-reps6-10'))
    manifest = p.load_frozen_manifest(original)
    p.verify_frozen_source(manifest)
    p._separate(project, manifest['historical_subject']['source_dir'])
    _require(not any((ancestor / p._RESULT_REL / 'manifest.json').exists()
                     for ancestor in (project, *project.parents)), 'Worker C must use a separate project without an existing core campaign.')
    reference = _reference(diagnostic)
    value = numerical._inputs(original, diagnostic, reference['inspection'])
    numerical._verify_inputs(value)
    identity, code_pins = _execution_identity(manifest)
    config = _configuration(original, project, manifest)
    extension = project / EXTENSION_DIRECTORY
    frozen = {'schema': PROTOCOL, 'study_id': config.study_id, 'execution_identity': identity,
        'original_project_root': str(original), 'c_project_root': str(project), 'diagnostic_root': str(diagnostic),
        'core_scientific_config': config.scientific(), 'core_historical_subject_id': manifest['subject_id'],
        'shared_original_producer': 'A', 'new_RLMutation_mutant_producer': 'C',
        'predecessor_episode_id': d.FAILED_EPISODE_ID, 'predecessor_retained': True,
        'original_partial_evaluations_imported_as_corrected_observations': False,
        'reference_gpu_report_sha256': REFERENCE_REPORT_SHA, 'analysis_execution_enabled': False,
        'scope': 'Separately identified native RLMutation execution; not a core terminal-export merge.'}
    path = extension / 'manifest.json'
    if path.exists():
        _require(p._read(path) == frozen, 'Worker C manifest differs from this execution protocol; existing evidence is retained.')
    elif create:
        _require(not (project / p._NATIVE_REL / 'training_index.json').exists(), 'Unowned native assets already exist in the selected C project.')
        extension.mkdir(parents=True, exist_ok=True)
        p._atomic_json(path, frozen)
    if create:
        predecessor = extension / 'predecessor_evidence'
        predecessor.mkdir(exist_ok=True)
        snapshot = Path(reference['inspection']['snapshot_directory'])
        for name in ('failed_record.json', 'failed_trace.npz', 'original_unit_commit_manifest.json', 'supporting/original_episode_session.json'):
            source = d._safe_file(snapshot, name)
            p._copy_exact(source, predecessor / Path(name).name, p._sha(source))
        receipt = {'source_inspection_id': reference['inspection']['inspection_id'],
            'files': {name: p._sha(predecessor / name) for name in ('failed_record.json', 'failed_trace.npz',
                     'original_unit_commit_manifest.json', 'original_episode_session.json')},
            'cost_scope': 'retained_predecessor_attempt; not corrected production observations'}
        if (predecessor / 'receipt.json').exists():
            _require(p._read(predecessor / 'receipt.json') == receipt, 'Retained predecessor evidence changed.')
        else:
            p._atomic_json(predecessor / 'receipt.json', receipt)
        expected_jobs = [_job(b) for b in range(1, 11)] + [_job(None)]
        if (extension / 'expected_jobs.json').exists():
            _require(p._read(extension / 'expected_jobs.json') == expected_jobs, 'C expected native job inventory changed.')
        else:
            p._atomic_json(extension / 'expected_jobs.json', expected_jobs)
    context = {'original': original, 'project': project, 'diagnostic': diagnostic, 'manifest': manifest,
        'extension': extension, 'config': config, 'execution_identity': identity, 'code_pins': code_pins,
        'reference': reference, 'known_source': value, 'frozen_extension_manifest': frozen}
    return context


def _verify(context):
    _assert_owner(context)
    numerical._verify_inputs(context['known_source'])
    for path, sha in context['code_pins'].items():
        _require(p._sha(path) == sha, 'Continuation code changed during execution.')
    _require(p._read(context['extension'] / 'manifest.json') == context['frozen_extension_manifest'],
             'Worker C execution manifest changed.')


def _local_host():
    boot = Path('/proc/sys/kernel/random/boot_id')
    return {'hostname': socket.gethostname(), 'boot_id': boot.read_text().strip() if boot.exists() else None}


def _assert_owner(context):
    own = context.get('_owner_claim')
    if own is not None:
        path = context['extension'] / 'active_writer' / 'claim.json'
        _require(path.is_file() and p._read(path).get('token') == own['token'],
                 'C writer ownership changed; this invocation must stop.')


class _OwnedHeartbeat:
    def __init__(self, context, heartbeat):
        self.context, self.heartbeat = context, heartbeat

    def update(self, *args, **kwargs):
        _assert_owner(self.context)
        return self.heartbeat.update(*args, **kwargs)

    def __getattr__(self, key):
        return getattr(self.heartbeat, key)


@contextmanager
def _ownership(context, purpose, confirm_previous_c_stopped=False):
    _require(type(confirm_previous_c_stopped) is bool, 'confirm_previous_c_stopped must be True or False.')
    lock_path = Path('/tmp') / ('pets_rl_c_' + p._digest(str(context['project'])) + '.lock')
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    acquired = False
    active = context['extension'] / 'active_writer'
    history = context['extension'] / 'writer_history'
    claim = None
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise p.ParallelContinuationError('Another C invocation is still active in this runtime. Reconnect to it; do not start a second C writer.') from exc
        acquired = True
        history.mkdir(exist_ok=True)
        if active.exists():
            prior_path = active / 'claim.json'
            previous = p._read(d._safe_file(active, 'claim.json')) if prior_path.is_file() else None
            same_host = previous is not None and previous.get('local_host') == _local_host()
            _require(same_host or confirm_previous_c_stopped,
                'An unfinished C writer claim belongs to another or unknown runtime. No timeout proves that it stopped. '
                'After actually stopping the old C runtime, set CONFIRM_PREVIOUS_C_STOPPED=True in this notebook and rerun this cell.')
            archive = history / ('handoff_' + uuid.uuid4().hex)
            active.rename(archive)
            p._atomic_json(history / (archive.name + '.json'), {'created_at': p._now(), 'previous_claim': previous,
                'basis': 'same_host_local_process_lock_available' if same_host else 'user_confirmed_previous_C_stopped',
                'automatic_remote_liveness_inference': False})
        active.mkdir(exist_ok=False)
        claim = {'protocol': 'pets_rl_C_single_writer_claim_v1', 'token': uuid.uuid4().hex,
            'execution_id': context['execution_identity']['execution_id'], 'local_host': _local_host(),
            'pid': os.getpid(), 'purpose': purpose, 'started_at': p._now(), 'status': 'active',
            'coordination_limit': 'local flock plus durable claim; Drive is not a proven distributed mutex; one declared C notebook only'}
        p._atomic_json(active / 'claim.json', claim)
        _require(p._read(active / 'claim.json') == claim, 'C writer claim could not be verified.')
        context['_owner_claim'] = claim
        yield claim
    finally:
        try:
            if claim is not None and (active / 'claim.json').is_file() and p._read(active / 'claim.json').get('token') == claim['token']:
                p._atomic_json(active / 'claim.json', {**claim, 'status': 'released', 'ended_at': p._now()})
                active.rename(history / ('released_' + claim['token']))
        finally:
            context.pop('_owner_claim', None)
            if acquired:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)


def _runtime(context):
    _require(torch.cuda.is_available(), 'Worker C requires CUDA; automatic CPU fallback is disabled.')
    torch.set_num_threads(1)
    current = {'hardware': hardware(), 'precision': p._precision_now(torch)}
    reference = context['reference']['report']['runtime']
    differences = p._runtime_differences(current['hardware'], reference['hardware'])
    _require(not differences['strict'] and current['precision'] == reference['precision'],
             'Worker C requires the validated A100 80GB GPU, package versions and precision settings; runtime differences: '
             + json.dumps(differences, sort_keys=True))
    current['differences_from_reference'] = differences
    return current


def _broker(context, baseline, heartbeat, profile):
    identity = context['execution_identity']
    return RLAssetBroker(context['config'], baseline, context['manifest']['source_id'], heartbeat, profile,
        context['original'], context['extension'], lambda raw: controller.FastGuardedSubject(raw, identity), identity)


def preflight_c(original_project_root, c_project_root, diagnostic_root):
    """Read source evidence and write C setup metadata; no physical execution."""
    context = _setup(original_project_root, c_project_root, diagnostic_root)
    baseline = d._light_subject(context['manifest'])
    broker = _broker(context, baseline, None, None)
    inventory = broker.inventory()
    from pets_revision.methods_learning import prerequisite_plan
    result = {'status': 'preflight_complete', 'execution_id': context['execution_identity']['execution_id'],
        'c_extension_root': str(context['extension']), 'asset_inventory': inventory,
        'native_workload': [x for x in prerequisite_plan(context['config'].scientific())['plans'] if x.get('prerequisite') in
                            {'shared_original_populations', 'RLMutation_first_order', 'RLMutation_higher_order'}],
        'new_physical_episodes': 0, 'new_training_jobs': 0, 'analysis_executed': False,
        'production_ready': False, 'next_step': 'profile_c: bounded frozen profile and one exact fast-controller verification episode'}
    p._atomic_json(context['extension'] / 'preflight.json', result)
    print('C preflight complete. Shared originals belong to A; completed learned assets will be reused.', flush=True)
    return result


def _profile_path(context):
    return context['project'] / 'artifacts/pets_pendulum' / context['config'].study_id / 'profiles/latest_profile.json'


def _valid_profile(context, runtime, require_receipt=True):
    latest = _profile_path(context)
    if not latest.is_file():
        return None
    report = p._read(latest)
    expected = {'source_id': context['manifest']['source_id'], 'subject_id': context['manifest']['subject_id'],
                'scientific_config_id': context['config'].scientific_id, 'status': 'complete',
                'production_observations': 0, 'baseline_unchanged': True}
    if any(report.get(key) != val for key, val in expected.items()) or report.get('hardware') != runtime['hardware']:
        return None
    unique = latest.parent / report['profile_id'] / 'profile_report.json'
    _require(unique.is_file() and p._read(unique) == report, 'C profile pointer differs from its immutable report.')
    if require_receipt:
        key = p._digest({'execution': context['execution_identity']['execution_id'], 'runtime': runtime})
        receipt_path = context['extension'] / 'profile_attempts' / key / 'profile_receipt.json'
        if not receipt_path.is_file():
            return None
        receipt = d._read_completed_report(receipt_path.parent, receipt_path.name)
        _require(receipt.get('status') == 'complete' and receipt.get('profile_id') == report['profile_id']
                 and receipt.get('runtime') == runtime and receipt.get('report_sha256') == p._sha(latest),
                 'C profile runtime/precision receipt is inconsistent.')
    return report


def _learner_profile(context, runtime):
    existing = _valid_profile(context, runtime)
    if existing is not None:
        return existing, True
    key = p._digest({'execution': context['execution_identity']['execution_id'], 'runtime': runtime})
    directory = context['extension'] / 'profile_attempts' / key
    _require(not directory.exists(), 'A prior C profile attempt is unfinished. Preserve its evidence; no automatic profile repetition.')
    directory.mkdir(parents=True, exist_ok=False)
    p._atomic_json(directory / 'reservation.json', {'status': 'started', 'runtime': runtime, 'created_at': p._now(),
        'budget': {'full_disposable_episodes': 2, 'dynamics_updates_per_member': 2, 'DDPM_updates': 8},
        'cost_scope': 'bounded_profile; zero production observations'})
    from pets_revision.campaign import profile
    result = profile(replace(context['config'], mode='profile'))
    _require(_valid_profile(context, runtime, require_receipt=False) == result, 'The frozen C learner profile did not complete consistently.')
    d._write_completed_report(directory / 'profile_receipt.json', {'status': 'complete', 'profile_id': result['profile_id'],
        'report_sha256': p._sha(_profile_path(context)), 'runtime': runtime, 'production_observations': 0})
    return result, False


def _gate_identity(context, runtime):
    return {'protocol': 'pets_rl_c_fast_controller_full_trace_gate_v1',
            'execution_id': context['execution_identity']['execution_id'], 'runtime': runtime,
            'reference_gpu_report_sha256': REFERENCE_REPORT_SHA, 'reference_trace_sha256': REFERENCE_TRACE_SHA,
            'original_episode_id': d.FAILED_EPISODE_ID, 'maximum_new_physical_episodes': 1}


def _load_gate(context, runtime):
    identity = _gate_identity(context, runtime)
    directory = context['extension'] / 'gates' / p._digest(identity)
    if not (directory / 'report.json').exists():
        return None, directory, identity
    report = d._read_completed_report(directory, 'report.json')
    _require(report['identity'] == identity, 'Existing fast-controller gate identity changed.')
    for relative, sha in report['files'].items():
        _require(p._sha(d._safe_file(directory, relative)) == sha, 'Completed fast-controller evidence changed.')
    return report, directory, identity


def _full_trace_comparison(reference, current):
    rows = {}
    for name, expected in reference.items():
        actual = np.asarray(current[name])
        shape = actual.shape == expected.shape and actual.dtype == expected.dtype
        rows[name] = {'shape_and_dtype_equal': shape, 'exact': bool(shape and actual.tobytes() == expected.tobytes()),
                      'maximum_absolute_difference': float(np.max(np.abs(actual.astype(float) - expected.astype(float))))
                      if shape and expected.size and np.isfinite(actual).all() else None}
    return {'all_arrays_exact': all(row['exact'] for row in rows.values()), 'arrays': rows}


def _fast_gate(context, runtime):
    cached, directory, identity = _load_gate(context, runtime)
    if cached is not None:
        return {**cached, 'new_episodes_this_call': 0, 'reused': True, 'report_path': str(directory / 'report.json')}
    _require(not directory.exists(), 'A fast-controller gate was started but unfinished. Preserve it; automatic episode retry is blocked.')
    directory.mkdir(parents=True, exist_ok=False)
    p._atomic_json(directory / 'reservation.json', {'status': 'started', 'identity': identity, 'created_at': p._now()})
    raw = numerical._load_subject(context['known_source'], 'cuda')
    subject = controller.FastGuardedSubject(raw, context['execution_identity'])
    print('C gate: checking one corrected episode against the entire verified GPU trace...', flush=True)
    with Heartbeat(directory / 'status.json', {'task': 'rlmutation_C_fast_gate'}, interval=15.) as hb:
        result = controller.rollout_with_numerical_telemetry(subject,
            copy.deepcopy(context['known_source']['record']['request']['start']), heartbeat=hb,
            metadata={'common_endpoint_eligible': False, 'diagnostic_only': True})
    arrays = {key: np.asarray(result[key]) for key in TRACE_ARRAYS}
    buffer = io.BytesIO(); np.savez_compressed(buffer, **arrays)
    atomic_bytes(directory / 'trace.npz', buffer.getvalue())
    full = _full_trace_comparison(context['reference']['arrays'], arrays)
    prefix = d._compare_prefix(context['known_source']['arrays'], arrays)
    try:
        _verify(context)
        stable, source_error = True, None
    except Exception as exc:
        stable, source_error = False, {'type': type(exc).__name__, 'message': str(exc)}
    passed = (stable and result['steps'] == 200 and result['process_error'] is None
              and full['all_arrays_exact'] and prefix['all_saved_physical_prefix_arrays_exact'])
    report = {'identity': identity, 'status': 'passed' if passed else 'requires_review',
        'created_at': p._now(), 'full_reference_trace_comparison': full, 'original_prefix_comparison': prefix,
        'source_stable': stable, 'source_error': source_error,
        'diagnostic_result': plain({key: val for key, val in result.items() if key not in TRACE_ARRAYS}),
        'files': {'trace.npz': p._sha(directory / 'trace.npz')}, 'new_episodes_this_call': 1,
        'production_observations_added': 0, 'cost_scope': 'one-off controller verification; never production efficiency'}
    d._write_completed_report(directory / 'report.json', report)
    return {**report, 'report_path': str(directory / 'report.json')}


def profile_c(original_project_root, c_project_root, diagnostic_root, confirm_previous_c_stopped=False):
    context = _setup(original_project_root, c_project_root, diagnostic_root)
    runtime = _runtime(context)
    with _ownership(context, 'profile_and_controller_gate', confirm_previous_c_stopped):
        return _profile_owned(context, runtime)


def _profile_owned(context, runtime):
    profile, reused = _learner_profile(context, runtime)
    gate = _fast_gate(context, runtime)
    gate_summary = {key: gate.get(key) for key in ('status', 'report_path', 'new_episodes_this_call', 'reused')}
    gate_summary.update(full_reference_trace_exact=gate['full_reference_trace_comparison']['all_arrays_exact'],
                        original_prefix_exact=gate['original_prefix_comparison']['all_saved_physical_prefix_arrays_exact'])
    result = {'status': 'ready' if gate['status'] == 'passed' else 'requires_review',
        'profile_id': profile['profile_id'], 'profile_reused': reused, 'gate': gate_summary,
        'new_disposable_profile_episodes': 0 if reused else 2, 'new_gate_episodes': gate['new_episodes_this_call'],
        'production_observations_added': 0, 'production_started': False, 'runtime': runtime}
    p._atomic_json(context['extension'] / 'readiness.json', result)
    print('C readiness:', result['status'], '| Production has not started.', flush=True)
    return result


def _ready(context, runtime):
    profile = _valid_profile(context, runtime)
    _require(profile is not None, 'Run profile_c on this runtime before C production.')
    gate, _, _ = _load_gate(context, runtime)
    _require(gate is not None and gate['status'] == 'passed', 'The exact fast-controller GPU gate has not passed; run profile_c and review its result.')
    return profile, gate


def _context_class(context=None):
    """Keep frozen execute semantics; replace one private global in a copied function."""
    original = MethodContext.execute
    namespace = dict(original.__globals__)
    if context is None:
        namespace['rollout'] = controller.rollout_with_numerical_telemetry
    else:
        def protected_rollout(subject, start, **kwargs):
            _assert_owner(context)
            result = controller.rollout_with_numerical_telemetry(subject, start, **kwargs)
            try:
                _assert_owner(context)
            except Exception:
                folder = context['extension'] / 'ownership_failures' / uuid.uuid4().hex
                buffer = io.BytesIO()
                np.savez_compressed(buffer, **{key: result[key] for key in TRACE_ARRAYS})
                atomic_bytes(folder / 'uncommitted_trace.npz', buffer.getvalue())
                d._write_completed_report(folder / 'episode.json', {
                    'execution_id': context['execution_identity']['execution_id'],
                    'result': plain({key: val for key, val in result.items() if key not in TRACE_ARRAYS}),
                    'trace_sha256': p._sha(folder / 'uncommitted_trace.npz'),
                    'cost_scope': 'executed_but_not_committed_due_to_changed_writer_claim'})
                raise
            return result
        namespace['rollout'] = protected_rollout
    execute = types.FunctionType(original.__code__, namespace, original.__name__, original.__defaults__, original.__closure__)
    execute.__kwdefaults__ = copy.deepcopy(original.__kwdefaults__)
    return type('CorrectedRLMethodContext', (MethodContext,), {'execute': execute})


def _progress(context):
    path = context['extension'] / 'progress.json'
    if path.exists():
        result = p._read(path)
        _require(result['execution_id'] == context['execution_identity']['execution_id'], 'C progress belongs to another execution protocol.')
        return result
    return {'schema': PROTOCOL, 'execution_id': context['execution_identity']['execution_id'],
            'jobs': {}, 'preparation': {}, 'status': 'not_started'}


def _save_progress(context, progress):
    _assert_owner(context)
    progress['updated_at'] = p._now()
    p._atomic_json(context['extension'] / 'progress.json', progress)


def _prerequisite_context(context, baseline, block):
    return types.SimpleNamespace(config=copy.deepcopy(context['config'].method_settings.get('RLMutation', {})),
        study_config=context['config'], clean_subject=baseline, training_block=block, framework='RLMutation', rep=block)


def _prepare_while_waiting(context, baseline, broker, block, heartbeat):
    from pets_revision.methods_learning import planned_training_requests
    requests = planned_training_requests(_prerequisite_context(context, baseline, block), 'RLMutation', block)
    completed = []
    for request in requests:
        if not request.get('operators'):
            continue
        heartbeat.update(phase='C_mutant_preparation', training_block=block)
        prepared = broker.prepare(request, consumer='RLMutation')
        completed.append(prepared['training_instance_id'])
    return {'status': 'mutants_prepared_awaiting_A_original', 'training_block': block,
            'completed_mutant_assets': completed, 'shared_original_prepared_by_C': False}


def _unit_identity(context, baseline, job):
    from pets_revision.campaign import _job_identity
    corrected = controller.FastGuardedSubject(baseline, context['execution_identity'])
    identity = _job_identity(context['config'], job, corrected, context['execution_identity']['execution_id'])
    identity.update(execution_protocol=PROTOCOL, learner_source_id=context['manifest']['source_id'],
                    evaluation_policy_id=p._digest(controller.policy_identity()))
    return corrected, identity


def _verify_progress_entry(context, baseline, row):
    from pets_revision.persistence import CommitStore
    job = row['job']
    _require(job == _job(job.get('training_block')), 'C progress contains a foreign native job.')
    directory = context['extension'] / 'units' / p._digest(job)
    _require(row.get('path') == str(directory), 'C progress points outside its exact native unit.')
    index_path = d._safe_file(directory, 'commit_manifest.json')
    key = p._digest(row)
    current_index_sha = p._sha(index_path)
    cache = context.setdefault('_verified_terminal_progress', {})
    if cache.get(key) == current_index_sha:
        return
    _, identity = _unit_identity(context, baseline, job)
    index = p._read(index_path)
    _require(index.get('identity') == identity and index.get('last_hash') == row.get('last_commit'),
             'C progress identity/last commit differs from its durable unit.')
    records = CommitStore(directory, identity, read_only=True).records()
    _require(records and records[-1].get('record_type') == 'method_summary'
             and records[-1].get('status') == row['status'] and records[-1].get('summary') == row['result'],
             'Terminal C progress is not backed by the exact durable method summary.')
    final = records[-1]
    session = p._read(d._safe_file(directory, 'sessions/' + final['session_id'] + '.json'))
    _require(session.get('status') == row['status'] and session.get('identity') == identity
             and session.get('unobserved_tail_possible') is False,
             'Terminal C session is incomplete or foreign.')
    if row['status'] == 'complete':
        _require(index.get('complete') is True, 'Completed C unit lacks its durable completion flag.')
    cache[key] = current_index_sha


def _run_native_job(context, baseline, broker, heartbeat, progress, block):
    from pets_revision.methods_learning import run_rlmutation
    _assert_owner(context)
    job = _job(block); jid = p._digest(job)
    corrected, identity = _unit_identity(context, baseline, job)
    cls = _context_class(context)
    ctx = cls(context['config'], 'RLMutation', 'clean', block or 1, corrected, baseline,
        context['extension'] / 'units' / jid, identity=identity, heartbeat=heartbeat, training_manager=broker,
        training_block=block, population_phase=block is None)
    if block is None:
        for row in progress['jobs'].values():
            if row['job']['stage'] == 'native_block' and _terminal(row['status'], row['job']['training_block']):
                _verify_progress_entry(context, baseline, row)
        ctx.population_records = [x['result'] for x in progress['jobs'].values()
            if x['job']['stage'] == 'native_block' and _terminal(x['status'], x['job']['training_block'])]
        ctx.prior_native_results = ctx.population_records
    try:
        with ctx.cost_scope('tester_execution'):
            result = run_rlmutation(ctx)
        raw = str(result.get('status', 'complete'))
        status = 'complete' if raw in {'complete', 'completed', 'finished'} else raw
        if 'pending' in raw and 'population' in raw:
            status = 'pending_population'
        _assert_owner(context)
        ctx.finish(result, status)
    except (PrerequisiteBlocked, BudgetExhausted) as exc:
        status = 'blocked' if isinstance(exc, PrerequisiteBlocked) else 'resource_limited'
        result = {'status': status, 'reason': str(exc), 'category': getattr(exc, 'category', 'resource_budget'),
                  'details': getattr(exc, 'details', {})}
        _assert_owner(context)
        ctx.finish(result, status)
    except Exception as exc:
        status = 'process_error'
        result = {'status': status, 'exception': type(exc).__name__, 'reason': str(exc)}
        _assert_owner(context)
        ctx.finish(result, status)
    progress['jobs'][jid] = {'job': job, 'status': status, 'result': result, 'path': str(ctx.root),
                             'last_commit': ctx.store.index['last_hash']}
    _save_progress(context, progress)
    broker.verify_consumed()
    print('C committed RLMutation block', block if block is not None else 'population', ':', status, flush=True)
    return status


def run_c(original_project_root, c_project_root, diagnostic_root, mode='continue_campaign', prepare_waiting_mutants=True,
          confirm_previous_c_stopped=False):
    _require(mode == 'continue_campaign', 'Use preflight_c/profile_c for bounded setup; C production mode is continue_campaign.')
    _require(type(prepare_waiting_mutants) is bool, 'prepare_waiting_mutants must be True or False.')
    context = _setup(original_project_root, c_project_root, diagnostic_root)
    runtime = _runtime(context)
    profile, gate = _ready(context, runtime)
    _verify(context)
    with _ownership(context, 'native_production', confirm_previous_c_stopped):
        return _run_c_owned(context, runtime, profile, gate, prepare_waiting_mutants)


def _run_c_owned(context, runtime, profile, gate, prepare_waiting_mutants):
    progress = _progress(context)
    if any(row['status'] == 'process_error' for row in progress['jobs'].values()):
        return {'status': 'process_error_requires_review', 'progress': str(context['extension'] / 'progress.json'),
                'reason': 'A committed C process error remains visible; rerunning does not replace it.'}
    invocation_id = uuid.uuid4().hex
    invocation_path = context['extension'] / 'invocations' / (invocation_id + '.json')
    started = time.perf_counter()
    invocation = {'invocation_id': invocation_id, 'execution_id': context['execution_identity']['execution_id'],
        'status': 'started', 'started_at': p._now(), 'runtime': runtime, 'profile_id': profile['profile_id'],
        'gate_identity': gate['identity'], 'unobserved_tail_possible': True, 'new_training_jobs': 0,
        'prepare_waiting_mutants': prepare_waiting_mutants,
        'cost_scope': 'actual_C_preparation_and_native_execution; diagnostics_and_predecessor_separate'}
    p._atomic_json(invocation_path, invocation)
    broker = None
    try:
        with Heartbeat(context['extension'] / 'status.json', {'task': 'pets_RLMutation_C', 'invocation_id': invocation_id}, interval=30.) as hb:
            hb = _OwnedHeartbeat(context, hb)
            from pets_revision.subject import load_subject
            baseline, loaded = load_subject(context['config'], heartbeat=hb)
            _require(baseline.subject_id == context['manifest']['subject_id']
                     and {k:v for k,v in loaded.items() if k != 'import_reused'} == context['manifest']['historical_subject'],
                     'Loaded historical baseline differs from the frozen learner.')
            broker = _broker(context, baseline, hb, profile)
            waiting = []
            for block in range(1, 11):
                job_id = p._digest(_job(block)); old = progress['jobs'].get(job_id, {})
                if _terminal(old.get('status'), block):
                    _verify_progress_entry(context, baseline, old)
                    continue
                broker.refresh()
                from pets_revision._learning_common import base_training_request
                request = base_training_request(_prerequisite_context(context, baseline, block))
                try:
                    broker.prepare(request, consumer='RLMutation')
                except PrerequisiteBlocked as exc:
                    if getattr(exc, 'category', None) != 'awaiting_A_original':
                        raise
                    if prepare_waiting_mutants:
                        print('C block', block, 'awaits its A-owned original; preparing independent mutants.', flush=True)
                        progress['preparation'][str(block)] = _prepare_while_waiting(context, baseline, broker, block, hb)
                        _save_progress(context, progress)
                    broker.refresh()
                    try:
                        broker.prepare(request, consumer='RLMutation')
                    except PrerequisiteBlocked as again:
                        if getattr(again, 'category', None) != 'awaiting_A_original':
                            raise
                        waiting.append({'training_block': block, 'details': getattr(again, 'details', {})})
                        continue
                status = _run_native_job(context, baseline, broker, hb, progress, block)
                if status in {'process_error', 'resource_limited', 'blocked'}:
                    progress['status'] = status
                    break
            else:
                finished = [row for row in progress['jobs'].values() if row['job']['stage'] == 'native_block'
                            and row['status'] == 'pending_population' and row['result'].get('block_evidence')]
                if len(finished) == 10:
                    old = progress['jobs'].get(p._digest(_job(None)), {})
                    if _terminal(old.get('status'), None):
                        _verify_progress_entry(context, baseline, old)
                        progress['status'] = old['status']
                    else:
                        progress['status'] = _run_native_job(context, baseline, broker, hb, progress, None)
                else:
                    progress['status'] = 'awaiting_A_originals' if waiting else 'native_blocks_incomplete'
            progress['awaiting_A_originals'] = waiting
            progress['asset_inventory'] = broker.inventory()
            broker.verify_consumed()
            _verify(context)
            _save_progress(context, progress)
        invocation.update(status=progress['status'], unobserved_tail_possible=False)
    except (PrerequisiteBlocked, BudgetExhausted) as exc:
        invocation.update(status='blocked' if isinstance(exc, PrerequisiteBlocked) else 'resource_limited',
            error={'type': type(exc).__name__, 'message': str(exc), 'category': getattr(exc, 'category', None),
                   'details': getattr(exc, 'details', {})}, unobserved_tail_possible=False)
        progress['status'] = invocation['status']; progress['last_error'] = invocation['error']
        _save_progress(context, progress)
    except Exception as exc:
        invocation.update(status='process_error', error={'type': type(exc).__name__, 'message': str(exc)}, unobserved_tail_possible=False)
        progress['status'] = 'process_error'; progress['last_error'] = invocation['error']
        _save_progress(context, progress)
    finally:
        invocation['observed_wall_lower_bound_seconds'] = time.perf_counter() - started
        invocation['new_training_jobs'] = broker.new_jobs if broker is not None else 0
        invocation['last_observed_at'] = p._now()
        p._atomic_json(invocation_path, invocation)
    return {'status': invocation['status'], 'progress': str(context['extension'] / 'progress.json'),
            'invocation': str(invocation_path), 'new_training_jobs': invocation['new_training_jobs'],
            'awaiting_A_originals': progress.get('awaiting_A_originals', []), 'analysis_executed': False}


def progress_c(original_project_root, c_project_root, diagnostic_root):
    context = _setup(original_project_root, c_project_root, diagnostic_root, create=False)
    if not (context['extension'] / 'manifest.json').exists():
        return {'status': 'not_initialized', 'new_physical_episodes': 0}
    progress = _progress(context)
    blocks = {str(row['job']['training_block']): row['status'] for row in progress['jobs'].values()
              if row['job']['stage'] == 'native_block'}
    population = progress['jobs'].get(p._digest(_job(None)), {}).get('status', 'not_started')
    return {'status': progress['status'], 'corrected_native_blocks': blocks, 'native_population': population,
            'awaiting_A_originals': progress.get('awaiting_A_originals', []),
            'prepared_waiting_blocks': sorted(progress.get('preparation', {})),
            'last_error': progress.get('last_error'), 'updated_at': progress.get('updated_at'),
            'progress_path': str(context['extension'] / 'progress.json'), 'analysis_executed': False}


def _diagnostic_unit_tail(directory, index, limit=4):
    """Verify only a bounded recent tail against its pinned, declared index."""
    chunks = index['chunks']
    _require(index['identity_hash'] == p._digest(index['identity'])
             and index['event_count'] == sum(row['event_count'] for row in chunks)
             and index['last_hash'] == (chunks[-1]['sha256'] if chunks else None),
             'C diagnostic unit index is internally inconsistent.')
    start = max(0, len(chunks) - limit)
    offset = sum(row['event_count'] for row in chunks[:start])
    records, pins = [], {}
    for position in range(start, len(chunks)):
        chunk = chunks[position]
        path = d._safe_file(directory, chunk['path'])
        _require(path.stat().st_size <= 8 * 1024 * 1024, 'Recent C diagnostic chunk exceeds the bounded read size.')
        data = path.read_bytes()
        _require(hashlib.sha256(data).hexdigest() == chunk['sha256'], 'C diagnostic tail chunk is corrupt.')
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
            decoded = stream.read(16 * 1024 * 1024 + 1)
        _require(len(decoded) <= 16 * 1024 * 1024, 'Expanded C diagnostic chunk exceeds the bounded read size.')
        payload = json.loads(decoded)
        _require(payload['identity_hash'] == index['identity_hash']
                 and payload['previous_hash'] == (chunks[position - 1]['sha256'] if position else None)
                 and payload['start_index'] == offset and len(payload['events']) == chunk['event_count'],
                 'C diagnostic tail does not match its declared commit index.')
        records.extend(payload['events']); pins[path] = chunk['sha256']
        offset += chunk['event_count']
    return records, pins


def export_c_diagnostics(original_project_root, c_project_root, diagnostic_root):
    """Export a bounded diagnostic subset; never present it as a resumable archive."""
    original, project = p._separate(original_project_root, c_project_root)
    p._separate(project, diagnostic_root)
    extension = project / EXTENSION_DIRECTORY
    _require((extension / 'manifest.json').is_file(), 'Worker C has no manifest to export.')
    frozen = p._read(d._safe_file(extension, 'manifest.json'))
    names = ['manifest.json', 'expected_jobs.json', 'preflight.json', 'readiness.json', 'progress.json', 'status.json']
    selected = [extension / name for name in names if (extension / name).is_file()]
    for pattern, limit in [('gates/*/report.json', 3), ('gates/*/report.sha256.json', 3), ('gates/*/trace.npz', 3),
                           ('invocations/*.json', 5), ('profile_attempts/*/*.json', 6),
                           ('training_failures/**/*.json', 8), ('training_failures/**/*.npz', 4),
                           ('training_invocations/*/*/invocation.json', 5),
                           ('training_invocations/*/*/invocation.sha256.json', 5),
                           ('training_invocations/*/*/error_evidence/*.json', 8),
                           ('training_invocations/*/*/error_evidence/*.npz', 4),
                           ('ownership_failures/*/*.json', 4), ('ownership_failures/*/*.npz', 2),
                           ('active_writer/claim.json', 1), ('writer_history/*/claim.json', 3),
                           ('writer_history/handoff_*.json', 2)]:
        selected.extend(sorted(extension.glob(pattern), key=lambda x:x.stat().st_mtime, reverse=True)[:limit])
    units = sorted((extension / 'units').glob('*/commit_manifest.json'), key=lambda x:x.stat().st_mtime, reverse=True)[:3]
    pins, embedded, error_selections, tail_audits = {}, {}, [], []
    for manifest_path in units:
        manifest_path = d._safe_file(extension, str(manifest_path.relative_to(extension)))
        pins[manifest_path] = p._sha(manifest_path)
        selected.append(manifest_path)
        unit = p._read(manifest_path)
        _require(unit['identity'].get('source_id') == frozen['execution_identity']['execution_id'],
                 'Diagnostic unit belongs to another C execution identity.')
        records, tail_pins = _diagnostic_unit_tail(manifest_path.parent, unit)
        pins.update(tail_pins); selected.extend(tail_pins)
        tail_audits.append({'unit': str(manifest_path.parent.relative_to(extension)),
            'verified_tail_chunks': len(tail_pins), 'declared_total_chunks': len(unit['chunks']),
            'historical_chain_fully_rescanned': False})
        if not error_selections:
            failed = next((row for row in reversed(records)
                           if row.get('record_type') == 'episode' and row.get('process_error')), None)
            if failed is not None:
                pointer = failed['trace']
                trace = d._safe_file(manifest_path.parent, pointer['path'])
                _require(trace.stat().st_size == pointer['bytes'] and p._sha(trace) == pointer['sha256'],
                         'The committed native error trace is missing or corrupt.')
                pins[trace] = pointer['sha256']; selected.insert(0, trace)
                relative = 'selected_errors/' + manifest_path.parent.name + '/failed_episode.json'
                embedded[relative] = json.dumps(failed, sort_keys=True, indent=2).encode()
                error_selections.append({'record': relative, 'unit': str(manifest_path.parent.relative_to(extension)),
                    'episode_id': failed.get('episode_id'), 'trace': str(trace.relative_to(extension)),
                    'commit_manifest_sha256': pins[manifest_path]})
                if failed.get('session_id'):
                    selected.append(d._safe_file(manifest_path.parent, 'sessions/' + failed['session_id'] + '.json'))
    selected = [d._safe_file(extension, str(path.relative_to(extension))) for path in dict.fromkeys(selected)]
    for path in selected:
        actual = p._sha(path)
        _require(path not in pins or pins[path] == actual, 'C export evidence changed while it was being selected.')
        pins[path] = actual
    export_root = extension / 'diagnostic_exports'; export_root.mkdir(exist_ok=True)
    output = export_root / ('RLMutation_C_diagnostics_' + uuid.uuid4().hex[:12] + '.zip')
    temporary = output.with_suffix('.zip.partial')
    inventory = {'schema': 'pets_rl_C_bounded_diagnostic_subset_v1', 'created_at': p._now(),
                 'resume_archive': False, 'included': {}, 'omitted': {}, 'byte_limit': 32 * 1024 * 1024,
                 'native_error_selections': error_selections, 'unit_tail_audits': tail_audits,
                 'selected_sources_unchanged_during_export': True}
    total = 0
    with zipfile.ZipFile(temporary, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for relative, data in embedded.items():
            _require(len(data) <= 8 * 1024 * 1024, 'Selected native error record exceeds the bounded diagnostic size.')
            archive.writestr(relative, data)
            inventory['included'][relative] = {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}
            total += len(data)
        for path in selected:
            relative = str(path.relative_to(extension))
            path = d._safe_file(extension, relative)
            size = path.stat().st_size
            if size > 8 * 1024 * 1024 or total + size > inventory['byte_limit']:
                inventory['omitted'][relative] = {'bytes': size, 'reason': 'bounded_diagnostic_export'}
                continue
            data = path.read_bytes()
            _require(hashlib.sha256(data).hexdigest() == pins[path], 'C export source changed during copying; no completed ZIP was published.')
            archive.writestr(relative, data)
            inventory['included'][relative] = {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}
            total += len(data)
        _require(all(p._sha(path) == sha for path, sha in pins.items()),
                 'C export source changed during copying; retry after execution has stopped. The partial ZIP is retained.')
        archive.writestr('diagnostic_inventory.json', json.dumps(inventory, sort_keys=True, indent=2))
    temporary.rename(output)
    print('C diagnostic attachment:', output, flush=True)
    return {'zip_path': str(output), 'included_files': len(inventory['included']), 'uncompressed_bytes': total,
            'resume_archive': False, 'production_observations_added': 0}
