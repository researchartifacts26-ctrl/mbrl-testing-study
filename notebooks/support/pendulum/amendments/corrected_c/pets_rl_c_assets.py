"""Frozen-learner assets for the separately identified RLMutation C evaluator.

A owns all ten shared originals. This module never publishes in A. Completed
assets are loaded through the frozen safe inference loader; C owns only missing
declared RLMutation mutants. Evaluation wrappers never enter learner caches.
"""
from __future__ import annotations

import copy
import io
import math
from pathlib import Path
from types import SimpleNamespace
from itertools import combinations
import time
import uuid

import numpy as np
import torch
import pets_parallel as p
import pets_rlmutation_diagnostic as d
from pets_revision import training as frozen_training
from pets_revision.training import TrainingManager, canonical_request
from pets_revision.persistence import TRACE_ARRAYS
from pets_revision.util import EvidenceError, PrerequisiteBlocked, plain, atomic_bytes, hardware

BROKER_PROTOCOL = 'pets_rlmutation_C_frozen_asset_broker_v1'
_LOADED_SHA256 = p._sha(Path(__file__))


def _require(condition, message):
    if not condition:
        raise EvidenceError(message)


def _read_index(path):
    path = p._absolute(path)
    value = p._read(path) if path.is_file() else {'schema': 'native_asset_index_v3', 'assets': {}}
    _require(value.get('schema') == 'native_asset_index_v3' and isinstance(value.get('assets'), dict),
             'Unrecognized native training index; no producer action was taken.')
    return value


def _error_plain(value):
    """Preserve nonfinite diagnostic metadata explicitly, never as fake zeros."""
    if isinstance(value, np.generic):
        return _error_plain(value.item())
    if isinstance(value, np.ndarray):
        return _error_plain(value.tolist())
    if isinstance(value, dict):
        return {str(k): _error_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_error_plain(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return {'nonfinite_diagnostic_value': str(value)}
    return plain(value)


class _ReadOnlyManager(TrainingManager):
    def prepare(self, *args, **kwargs):
        raise EvidenceError('The A asset loader cannot prepare or train an asset.')

    def _publish(self, *args, **kwargs):
        raise EvidenceError('The A asset loader cannot publish an asset.')

    def _train(self, *args, **kwargs):
        raise EvidenceError('The A asset loader cannot train an asset.')


class _ObservedCManager(TrainingManager):
    def _train(self, tid, requested, spec):
        return self.broker._run_frozen_train(self, tid, requested, spec)


class RLAssetBroker:
    def __init__(self, config, baseline, core_source_id, heartbeat, profile,
                 original_project_root, extension_root, wrap_subject, execution_identity):
        self.config, self.baseline, self.core_source_id = config, baseline, core_source_id
        self.hb, self.profile, self.wrap_subject = heartbeat, profile, wrap_subject
        self.original, self.project = p._separate(original_project_root, config.project_root)
        self.extension_root = p._absolute(extension_root)
        _require(self.project in self.extension_root.parents,
                 'C asset receipts must be inside the isolated C project.')
        self.manifest = p.load_frozen_manifest(self.original)
        p.verify_frozen_source(self.manifest)
        _require(self.manifest['source_id'] == core_source_id == p.KNOWN_SOURCE_ID,
                 'The broker only consumes and prepares the frozen learner source.')
        _require(config.scientific_id == self.manifest['scientific_config_id'],
                 'C changed the frozen learner/scientific configuration.')
        _require(baseline.subject_id == self.manifest['subject_id']
                 and plain(baseline.cfg) == self.manifest['historical_subject']['effective_planner']
                 and baseline.checkpoint_hash == self.manifest['scientific_config']['expected_checkpoint_sha256']
                 and plain(baseline.normalization) == self.manifest['historical_subject']['normalization'],
                 'C must derive frozen native identities from the unchanged historical baseline.')
        _require(config.worker_count == 1 and config.worker_id == config.training_worker_id == 0,
                 'C native assets require one declared writer.')
        p._separate(self.project, self.manifest['historical_subject']['source_dir'])
        p._separate(self.extension_root, self.project / p._NATIVE_REL)
        self.execution_identity = copy.deepcopy(execution_identity)
        payload = {key: value for key, value in execution_identity.items() if key != 'execution_id'}
        self.execution_id = execution_identity.get('execution_id', p._digest(payload))
        _require(self.execution_id == p._digest(payload), 'C evaluation execution identity is not canonical.')
        _require(p._sha(Path(__file__)) == _LOADED_SHA256,
                 'The loaded C asset broker changed on disk; restart before continuing.')
        self.code_sha = _LOADED_SHA256
        self.reader_config = copy.deepcopy(config)
        self.reader_config.project_root = str(self.original)
        self.reader_config.learning_enabled = False
        self.reader = _ReadOnlyManager(self.reader_config, baseline, core_source_id, heartbeat, profile)
        self.manager = _ObservedCManager(config, baseline, core_source_id, heartbeat, profile)
        self.manager.broker = self
        self._allowed, self.shared_original_ids = self._declared_requests()
        self._verified, self._wrapped, self._consumed = {}, {}, {}
        self.refresh()

    @property
    def new_jobs(self):
        return self.manager.new_jobs

    def _declared_requests(self):
        from pets_revision._learning_common import base_training_request
        from pets_revision._learning_population import rlmutation_configurations, request_for_configuration
        from pets_revision.methods_learning import settings_for
        overrides = self.config.method_settings.get('RLMutation', {})
        settings = settings_for('RLMutation', overrides)
        _require(int(settings['training_blocks']) == 10, 'The C protocol requires the frozen ten native blocks.')
        configurations = rlmutation_configurations(settings['probabilities'])
        higher_order = []
        for left, right in combinations(configurations, 2):
            if left['operator'] != right['operator']:
                higher_order.append({'operators': left['operators'] + right['operators'],
                                     'updates': {**left['updates'], **right['updates']}})
        allowed, originals = {}, {}
        for block in range(1, 11):
            ctx = SimpleNamespace(config=overrides, clean_subject=self.baseline,
                                  study_config=self.config, training_block=block)
            original = base_training_request(ctx, block=block)
            effective = canonical_request(original, self.config, self.core_source_id, self.baseline)
            tid = p._digest(effective)
            originals[block] = tid
            allowed[tid] = effective
            for configuration in configurations + higher_order:
                request = request_for_configuration(ctx, configuration, block)
                effective = canonical_request(request, self.config, self.core_source_id, self.baseline)
                allowed[p._digest(effective)] = effective
        return allowed, originals

    def refresh(self):
        self.reader.index = _read_index(self.reader.index_path)
        self.manager.index = _read_index(self.manager.index_path)
        return self.inventory(refresh=False)

    def inventory(self, refresh=True):
        if refresh:
            self.reader.index = _read_index(self.reader.index_path)
            self.manager.index = _read_index(self.manager.index_path)
        a, c = self.reader.index['assets'], self.manager.index['assets']
        return {'schema': BROKER_PROTOCOL, 'shared_original_producer': str(self.original),
                'mutant_producer': str(self.project),
                'shared_originals': [{'training_block': block, 'training_instance_id': tid,
                    'A_status': a.get(tid, {}).get('status', 'not_present'),
                    'C_status': c.get(tid, {}).get('status', 'not_present')}
                    for block, tid in sorted(self.shared_original_ids.items())],
                'A_complete_declared_assets': sum(tid in self._allowed and e.get('status') == 'complete'
                                                 for tid, e in a.items()),
                'C_complete_declared_assets': sum(tid in self._allowed and e.get('status') == 'complete'
                                                 for tid, e in c.items()),
                'new_training_invocations_this_session': self.new_jobs,
                'consumed_asset_receipts': [str(v) for _, v in sorted(self._consumed.items())]}

    def _check_entry(self, tid, entry):
        _require(entry.get('training_instance_id') == tid and entry.get('source_id') == self.core_source_id,
                 'A native entry has a foreign identity or learner source.')
        _require(entry.get('effective_request') == self._allowed[tid]
                 and p._digest(entry['effective_request']) == tid,
                 'A native entry differs from the declared frozen RLMutation request.')

    def _selected(self, tid):
        a = self.reader.index['assets'].get(tid)
        c = self.manager.index['assets'].get(tid)
        for entry in (a, c):
            if entry is not None:
                self._check_entry(tid, entry)
        if a is not None and a.get('status') != 'complete':
            category = 'awaiting_A_original' if tid in self.shared_original_ids.values() else 'awaiting_explicit_asset_handoff'
            raise PrerequisiteBlocked('A retains an incomplete asset under this identity; C will not duplicate its training.',
                                      category=category, details={'training_instance_id': tid, 'A_status': a.get('status')})
        if a is not None:
            if c is not None:
                _require(c.get('status') == 'complete' and c == a,
                         'A and C contain conflicting executions of the same native identity.')
                left = self._verify_asset('A', tid, a)
                right = self._verify_asset('C', tid, c)
                _require(left['asset_trees'] == right['asset_trees'],
                         'The duplicated native identity does not contain identical immutable evidence.')
            return 'A', a
        if tid in self.shared_original_ids.values():
            if c is not None:
                raise PrerequisiteBlocked('A owns this original; a C entry cannot substitute for its missing A publication.',
                    category='awaiting_A_original', details={'training_instance_id': tid, 'C_status': c.get('status')})
            raise PrerequisiteBlocked('The shared original is not yet published by notebook A.',
                category='awaiting_A_original', details={'training_instance_id': tid,
                    'training_block': self._allowed[tid]['training_block'], 'producer_project_root': str(self.original)})
        return ('C', c) if c is not None else (None, None)

    def _verify_asset(self, owner, tid, entry):
        key = (owner, tid)
        root = self.original if owner == 'A' else self.project
        cached = self._verified.get(key)
        if cached is not None:
            self._verify_receipt(cached)
            return cached
        receipt_path = p._absolute(self.extension_root / 'asset_references' / (owner + '_' + tid + '.json'))
        if receipt_path.exists():
            receipt = d._read_completed_report(receipt_path.parent, receipt_path.name)
            _require(receipt.get('training_instance_id') == tid and receipt.get('owner') == owner
                     and receipt.get('owner_project_root') == str(root) and receipt.get('entry') == entry,
                     'An immutable asset reference changed; no silent replacement is allowed.')
            receipt['_receipt_path'] = str(receipt_path)
            self._verify_receipt(receipt)
            self._verified[key] = receipt
            return receipt
        self.hb.update(phase='verifying_native_asset', training_instance_id=tid, asset_owner=owner)
        entries, trees = d._asset_closure(root, tid, self.manifest)
        _require(entries[tid] == entry, 'Native entry changed during dependency verification.')
        creation_receipts = []
        if owner == 'C':
            directory = p._absolute(self.extension_root / 'training_invocations' / tid)
            for path in sorted(directory.glob('*/invocation.json')):
                path = p._absolute(path)
                invocation = p._read(path)
                _require(invocation.get('training_instance_id') == tid
                         and invocation.get('core_learner_source_id') == self.core_source_id,
                         'A C learning cost receipt has a foreign native identity.')
                creation_receipts.append({'path': str(path), 'sha256': p._sha(path),
                    'status': invocation.get('status'),
                    'runtime': invocation.get('runtime'),
                    'unobserved_tail_possible': invocation.get('unobserved_tail_possible', True)})
        stable = {'schema': BROKER_PROTOCOL, 'execution_identity': self.execution_identity,
                  'core_learner_source_id': self.core_source_id, 'owner': owner,
                  'owner_project_root': str(root), 'training_instance_id': tid,
                  'entry': copy.deepcopy(entry), 'dependency_entries': entries, 'asset_trees': trees,
                  'cost_ownership': {'creation_owner_project_root': str(root),
                    'creation_wall_seconds': entry.get('wall_seconds'),
                    'creation_timing_missing_tail': entry.get('timing_missing_tail'),
                    'creation_hardware': None,
                    'creation_hardware_reason': 'Frozen native asset entries do not record hardware; C-owned creation receipts are linked separately.',
                    'C_creation_invocation_receipts': creation_receipts,
                    'consumer_load_is_new_training': False}}
        receipt = {**stable, 'verified_at': p._now(),
            'verification': 'full_frozen_native_dependency_and_safe_weights_audit',
            'resume_verification': {'full_unused_tree_rehashed': False,
                'checks': ['receipt_checksum_and_identity', 'exact_dependency_index_entries',
                           'selected_inference_export_hashes', 'pinned_C_creation_invocation_hashes'],
                'limitation': 'Unused training traces and optimizer/replay checkpoints are pinned by the initial full tree audit; their bytes are reverified when consumed by frozen readers or during a later full export audit.'}}
        d._write_completed_report(receipt_path, receipt)
        receipt['_receipt_path'] = str(receipt_path)
        self._verified[key] = receipt
        self._verify_receipt(receipt)
        return receipt

    def _verify_receipt(self, receipt):
        tid = receipt.get('training_instance_id')
        owner = receipt.get('owner')
        _require(receipt.get('schema') == BROKER_PROTOCOL
                 and receipt.get('execution_identity') == self.execution_identity
                 and receipt.get('core_learner_source_id') == self.core_source_id
                 and tid in self._allowed and owner in {'A', 'C'},
                 'A consumed asset receipt has a foreign protocol, execution or learner identity.')
        root = p._absolute(receipt['owner_project_root'])
        _require(root == (self.original if owner == 'A' else self.project),
                 'A consumed asset receipt changed its immutable owner path.')
        index = _read_index(root / p._NATIVE_REL / 'training_index.json')['assets']
        path = p._absolute(receipt['_receipt_path'])
        _require(path == self.extension_root / 'asset_references' / (owner + '_' + tid + '.json'),
                 'An asset reference is outside its canonical C receipt path.')
        saved = d._read_completed_report(path.parent, path.name)
        _require(saved == {k: v for k, v in receipt.items() if k != '_receipt_path'},
                 'Consumed asset receipt changed.')
        _require(receipt['dependency_entries'].get(tid) == receipt['entry']
                 and set(receipt['dependency_entries']) == set(receipt['asset_trees']),
                 'An asset receipt lacks its closed native dependency inventory.')
        self._check_entry(tid, receipt['entry'])
        for dependency_id, entry in receipt['dependency_entries'].items():
            _require(index.get(dependency_id) == entry and entry.get('status') == 'complete'
                     and entry.get('training_instance_id') == dependency_id
                     and entry.get('source_id') == self.core_source_id
                     and p._digest(entry.get('effective_request')) == dependency_id,
                     'A consumed completed native entry changed.')
            pointer = entry['final_checkpoint']
            weights = pointer['inference_weights']
            storage_owner = pointer.get('storage_training_instance_id', dependency_id)
            base = p._absolute(root / p._NATIVE_REL / storage_owner)
            candidate = p._absolute(root / p._NATIVE_REL / dependency_id / weights['path'])
            _require(base in candidate.parents and candidate.is_file()
                     and p._sha(candidate) == weights['sha256']
                     and candidate.stat().st_size == weights['bytes'],
                     'A consumed inference export changed or escaped its verified owner.')
        for pointer in receipt['cost_ownership'].get('C_creation_invocation_receipts', []):
            cost_path = p._absolute(pointer['path'])
            expected_root = self.extension_root / 'training_invocations' / tid
            _require(owner == 'C' and expected_root in cost_path.parents and cost_path.is_file()
                     and p._sha(cost_path) == pointer['sha256'],
                     'A pinned C native learning cost receipt changed or escaped its owner.')
            invocation = p._read(cost_path)
            _require(invocation.get('training_instance_id') == tid
                     and invocation.get('core_learner_source_id') == self.core_source_id
                     and invocation.get('execution_identity') == self.execution_identity,
                     'A pinned C native learning cost receipt has a foreign identity.')

    def verify_consumed(self):
        _require(p._sha(Path(__file__)) == self.code_sha, 'The loaded C asset broker changed on disk.')
        for key in self._consumed:
            self._verify_receipt(self._verified[key])
        p.verify_frozen_source(self.manifest)
        return {'verified_consumed_assets': len(self._consumed), 'core_learner_source_id': self.core_source_id}

    def assets(self):
        self.refresh()
        combined = []
        for tid in sorted(set(self.reader.index['assets']) | set(self.manager.index['assets'])):
            if tid not in self._allowed:
                continue
            a, c = self.reader.index['assets'].get(tid), self.manager.index['assets'].get(tid)
            for entry in (a, c):
                if entry is not None:
                    self._check_entry(tid, entry)
            # Incomplete owners remain absent from the native population inventory.
            # prepare() supplies the explicit blocking reason if selected.
            if a is not None and a.get('status') != 'complete':
                continue
            owner, entry = ('A', a) if a is not None else ('C', c)
            if entry is None or entry.get('status') != 'complete':
                continue
            if owner == 'C' and tid in self.shared_original_ids.values():
                continue
            if a is not None and c is not None:
                _require(c.get('status') == 'complete' and c == a,
                         'Conflicting A/C native entries cannot enter a population.')
            manager = self.reader if owner == 'A' else self.manager
            combined.append({'training_instance_id': tid, 'request': copy.deepcopy(entry['requested']),
                'manifest': copy.deepcopy(entry), 'subject': None,
                'training_trace': frozen_training._LazyTrainingTraces(manager.root, self.core_source_id, tid, entry),
                'training_starts': copy.deepcopy(entry.get('training_starts')), 'checkpoints': entry.get('checkpoints', {}),
                'reused': True, 'asset_owner_project_root': str(self.original if owner == 'A' else self.project)})
        return combined

    def prepare(self, request, consumer=None):
        effective = canonical_request(request, self.config, self.core_source_id, self.baseline)
        tid = p._digest(effective)
        _require(tid in self._allowed and effective == self._allowed[tid],
                 'C will prepare only the declared original/FOM/HOM RLMutation requests.')
        self.refresh()
        owner, entry = self._selected(tid)
        trained_this_call = False
        if owner == 'A':
            receipt = self._verify_asset(owner, tid, entry)
            raw = self.reader._load(tid, entry) if tid not in self.reader.loaded else self.reader.loaded[tid]
        else:
            marker = p._absolute(self.extension_root / 'training_failures' / tid / 'terminal.json')
            if marker.exists():
                failure = d._read_completed_report(marker.parent, marker.name)
                _require(failure['training_instance_id'] == tid
                         and failure.get('core_learner_source_id') == self.core_source_id
                         and failure.get('execution_identity') == self.execution_identity,
                         'Training failure marker has a foreign identity.')
                invocation_path = p._absolute(failure['invocation_receipt'])
                _require(self.extension_root / 'training_invocations' / tid in invocation_path.parents
                         and invocation_path.is_file()
                         and p._sha(invocation_path) == failure['invocation_receipt_sha256'],
                         'The retained terminal error lost its immutable invocation/cost evidence.')
                d._read_completed_report(invocation_path.parent, invocation_path.name)
                raise PrerequisiteBlocked('This native learner has a retained terminal error; automatic retry is disabled.',
                    category='recorded_native_training_error', details={'training_instance_id': tid,
                        'failure_receipt': str(marker), 'error': failure['error']})
            if entry is not None and entry.get('status') == 'complete':
                receipt = self._verify_asset('C', tid, entry)
                raw = self.manager._load(tid, entry) if tid not in self.manager.loaded else self.manager.loaded[tid]
            else:
                _require(tid not in self.shared_original_ids.values(), 'C cannot become a shared-original producer.')
                jobs_before = self.manager.new_jobs
                raw = self.manager.prepare(request, consumer=consumer)
                trained_this_call = self.manager.new_jobs > jobs_before
                self.refresh()
                entry = self.manager.index['assets'].get(tid)
                _require(entry and entry.get('status') == 'complete', 'A partial learner was returned as a prepared asset.')
                self._check_entry(tid, entry)
                receipt = self._verify_asset('C', tid, entry)
            owner = 'C'
        key = (owner, tid)
        if key not in self._wrapped:
            self._wrapped[key] = self.wrap_subject(raw['subject'])
        result = {**raw, 'subject': self._wrapped[key], 'reused': not trained_this_call,
                  'training_executed_this_call': trained_this_call,
                  'asset_reference_receipt': receipt['_receipt_path'],
                  'asset_owner_project_root': receipt['owner_project_root'],
                  'learner_source_id': self.core_source_id, 'evaluation_execution_id': self.execution_id}
        self._consumed[key] = Path(receipt['_receipt_path'])
        return result

    def _save_error_evidence(self, exc, tid, invocation_path):
        frame = None
        failure_lineno = None
        cursor = exc.__traceback__
        while cursor is not None:
            if cursor.tb_frame.f_code is TrainingManager._train.__code__ and cursor.tb_frame.f_locals.get('tid') == tid:
                frame = cursor.tb_frame
                failure_lineno = cursor.tb_lineno
                break
            cursor = cursor.tb_next
        if frame is None:
            return {'captured': False, 'reason': 'No exact frozen training frame with this native identity.'}
        local = frame.f_locals
        result, subject = local.get('result'), local.get('subject')
        destination = p._absolute(invocation_path.parent / 'error_evidence')
        files = {}
        capture = {'captured': False, 'frame_episode_index': local.get('ep'), 'trace_role': None,
                   'training_instance_id': tid, 'core_learner_source_id': self.core_source_id,
                   'training_frame': {'code_file': frame.f_code.co_filename,
                       'function': frame.f_code.co_name, 'exception_line': failure_lineno,
                       'exact_frozen_train_code_object': True},
                   'current_start': _error_plain(local.get('start')),
                   'completed_updates_before_exception': local.get('updates')}
        if isinstance(result, dict):
            arrays = {k: np.asarray(result[k]) for k in TRACE_ARRAYS if k in result}
            if arrays:
                _require(not any(array.dtype.hasobject for array in arrays.values()),
                         'Diagnostic trace arrays must not require pickle loading.')
                stream = io.BytesIO(); np.savez_compressed(stream, **arrays)
                atomic_bytes(destination / 'observed_trace.npz', stream.getvalue())
                files['observed_trace.npz'] = p._sha(destination / 'observed_trace.npz')
                capture['trace_keys'] = list(arrays)
            current_start = local.get('start', {})
            same_start = all(current_start.get(k) is not None
                             and result.get('start', {}).get(k) == current_start.get(k)
                             for k in ('theta', 'omega', 'env_seed', 'planner_seed'))
            failed_rollout = (bool(result.get('process_error')) and same_start
                              and isinstance(exc, EvidenceError)
                              and str(exc) == f"Native learner process error: {result['process_error']}")
            capture['trace_role'] = 'failed_training_rollout' if failed_rollout else 'auxiliary_last_observed_training_rollout'
            capture['actual_episode_index'] = (local.get('ep') if same_start else result.get('episode_index'))
            public = _error_plain({k: v for k, v in result.items() if k not in TRACE_ARRAYS})
            p._atomic_json(destination / 'observed_result.json', public)
            files['observed_result.json'] = p._sha(destination / 'observed_result.json')
        if subject is not None and hasattr(subject, 'model'):
            arrays = {k: v.detach().cpu().numpy().copy() for k, v in subject.model.state_dict().items()}
            arrays['__metadata__'] = np.asarray(__import__('json').dumps({
                'format': 'incomplete_native_training_model_diagnostic_v1', 'training_instance_id': tid,
                'source_id': self.core_source_id, 'model_id_at_last_refresh': subject.model_id,
                'checkpoint_hash_at_last_refresh': subject.checkpoint_hash,
                'parameter_stage': 'at_exception; may_include_partial_optimizer_updates',
                'valid_inference_asset': False}, sort_keys=True))
            stream = io.BytesIO(); np.savez_compressed(stream, **arrays)
            atomic_bytes(destination / 'incomplete_model_parameters.npz', stream.getvalue())
            files['incomplete_model_parameters.npz'] = p._sha(destination / 'incomplete_model_parameters.npz')
        if files:
            capture.update(captured=True, files=files, output_directory=str(destination),
                           production_observation_added=False, native_asset_completed=False)
            d._write_completed_report(destination / 'capture.json', capture)
        return capture

    @staticmethod
    def _session_snapshot(directory):
        directory = p._absolute(directory)
        rows = []
        for path in sorted(directory.glob('*.json')):
            path = p._absolute(path)
            rows.append({'path': str(path), 'sha256': p._sha(path), 'session': p._read(path)})
        return rows

    def _run_frozen_train(self, manager, tid, requested, effective):
        _require(tid not in self.shared_original_ids.values() and tid in self._allowed,
                 'Only C-owned declared mutants may enter the frozen native learner.')
        _require(effective == self._allowed[tid] and p._digest(effective) == tid,
                 'A native learner invocation changed its declared configuration or seed.')
        self.refresh()
        p.verify_frozen_source(self.manifest)
        _require(p._sha(Path(__file__)) == self.code_sha, 'The loaded C asset broker changed on disk.')
        p._absolute(manager.root / tid)
        p._absolute(manager.index_path)
        _require(tid not in self.reader.index['assets'],
                 'A owns an entry under this identity; C cannot begin another physical learner.')
        marker = p._absolute(self.extension_root / 'training_failures' / tid / 'terminal.json')
        _require(not marker.exists(), 'A retained native training error prohibits an automatic retry.')
        invocation_id = uuid.uuid4().hex
        output = p._absolute(self.extension_root / 'training_invocations' / tid / invocation_id)
        receipt_path = output / 'invocation.json'
        session_dir = manager.root / tid / 'sessions'
        before = sorted(x.name for x in session_dir.glob('*.json')) if session_dir.exists() else []
        receipt = {'schema': BROKER_PROTOCOL, 'execution_identity': self.execution_identity,
            'broker_sha256': self.code_sha, 'training_instance_id': tid, 'owner_project_root': str(self.project),
            'core_learner_source_id': self.core_source_id, 'requested': plain(requested), 'effective_request': effective,
            'invocation_id': invocation_id, 'started_at': p._now(), 'status': 'started',
            'runtime': {'hardware': hardware(), 'precision': p._precision_now(torch)},
            'native_session_files_before': before, 'unobserved_tail_possible': True,
            'native_sessions_before': self._session_snapshot(session_dir),
            'existing_entry_before': copy.deepcopy(manager.index['assets'].get(tid)),
            'cost_scope': 'C native learner invocation; do not add to its nested core training session costs'}
        p._atomic_json(receipt_path, receipt)
        begin = time.perf_counter()
        try:
            # Call exactly the frozen function: no globals or reward functions are replaced.
            raw = TrainingManager._train(manager, tid, requested, effective)
        except BaseException as exc:
            interrupted = isinstance(exc, (KeyboardInterrupt, SystemExit))
            receipt.update(status='interrupted' if interrupted else 'error', ended_at=p._now(),
                observed_wall_lower_bound_seconds=time.perf_counter() - begin,
                unobserved_tail_possible=interrupted,
                error={'type': type(exc).__name__, 'message': str(exc)})
            terminal = None
            if not interrupted:
                try:
                    receipt['error_capture'] = self._save_error_evidence(exc, tid, receipt_path)
                except Exception as capture_error:
                    receipt['error_capture'] = {'captured': False, 'error': {
                        'type': type(capture_error).__name__, 'message': str(capture_error)}}
                terminal = {'schema': BROKER_PROTOCOL, 'training_instance_id': tid,
                    'core_learner_source_id': self.core_source_id,
                    'execution_identity': self.execution_identity, 'error': receipt['error'],
                    'created_at': p._now(), 'invocation_receipt': str(receipt_path),
                    'error_capture': receipt['error_capture'], 'automatic_retry_allowed': False,
                    'native_asset_complete': False}
            receipt['native_session_files_after'] = sorted(x.name for x in session_dir.glob('*.json')) if session_dir.exists() else []
            receipt['native_sessions_after'] = self._session_snapshot(session_dir)
            receipt['runtime_after'] = {'hardware': hardware(), 'precision': p._precision_now(torch)}
            d._write_completed_report(receipt_path, receipt)
            if terminal is not None:
                terminal['invocation_receipt_sha256'] = p._sha(receipt_path)
                d._write_completed_report(marker, terminal)
            raise
        receipt.update(status='complete', ended_at=p._now(), observed_wall_lower_bound_seconds=time.perf_counter() - begin,
                       unobserved_tail_possible=False,
                       native_session_files_after=sorted(x.name for x in session_dir.glob('*.json')),
                       native_sessions_after=self._session_snapshot(session_dir),
                       runtime_after={'hardware': hardware(), 'precision': p._precision_now(torch)},
                       final_entry_sha256=p._digest(manager.index['assets'][tid]))
        d._write_completed_report(receipt_path, receipt)
        return raw
