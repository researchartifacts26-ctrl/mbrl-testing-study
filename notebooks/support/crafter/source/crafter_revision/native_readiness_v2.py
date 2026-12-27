"""Read-only method-contract and native-input audit for the prospective study.

No imports of JAX, environments or checkpoint payloads. Missing links, disabled
learning, and this adapter's unsupported contracts are distinct findings. A
metadata-ready receipt never authenticates tensors or declares native success.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .config import FRAMEWORKS
from .native_assets import native_learning_settings

SCHEMA_VERSION = 'crafter_native_readiness_v2'
LEARNING_METHODS = {'F-Oracle', 'AlphaTest', 'RLMutation', 'μPRL'}


def _metadata(reference):
    if reference is None:
        return {'status': 'not_linked', 'contents': None, 'payload_read': False}
    if isinstance(reference, dict):
        value, path = reference, None
    else:
        path = Path(reference)
        if not path.is_file():
            return {'status': 'linked_path_unavailable', 'path': str(path), 'contents': None, 'payload_read': False}
        if path.stat().st_size > 20_000_000:
            return {'status': 'metadata_size_unexpected', 'path': str(path), 'contents': None, 'payload_read': False}
        try:
            value = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            return {'status': 'unreadable_metadata', 'path': str(path), 'reason': str(exc), 'contents': None, 'payload_read': False}
    if not isinstance(value, dict):
        return {'status': 'invalid_metadata_type', 'contents': None, 'payload_read': False}
    canonical = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()
    return {'status': 'metadata_readable', 'path': str(path) if path else None, 'contents': value,
            'manifest_sha256': hashlib.sha256(canonical).hexdigest(), 'payload_read': False}


def _input_metadata(reference, kind):
    result = _metadata(reference)
    manifest = result.pop('contents')
    result.update(payload_content_authenticated=False, optimizer_and_rng_compatibility_verified=False)
    if manifest is None:
        return result
    directory_key = 'checkpoint_dir' if kind == 'learner' else 'directory'
    directory = manifest.get(directory_key)
    if not directory:
        result['status'] = 'missing_directory_field'
        result['required_field'] = directory_key
        return result
    directory = Path(directory)
    result['directory'] = str(directory)
    if not directory.is_dir():
        result['status'] = 'linked_directory_unavailable'
        return result
    if kind == 'learner':
        payloads = [directory / 'agent.pkl'] if (directory / 'agent.pkl').is_file() else sorted(directory.glob('agent-*.pkl'))
        required = [*payloads, directory / 'done']
    else:
        payloads = sorted(directory.glob('*.npz'))
        required = payloads
    result['payload_file_count'] = len(payloads)
    result['required_file_count'] = len(required)
    result['payload_size_bytes_observed'] = sum(p.stat().st_size for p in payloads if p.is_file())
    if not payloads:
        result['status'] = 'no_expected_payload_files'
        return result
    records = manifest.get('files', [])
    if not isinstance(records, list):
        result['status'] = 'malformed_file_manifest'
        return result
    indexed = {str(Path(entry['path']).resolve()): entry for entry in records if isinstance(entry, dict) and entry.get('path')}
    missing, size_mismatch, absent_hash = [], [], []
    for path in sorted(set(required) | {Path(p) for p in indexed}, key=str):
        record = indexed.get(str(path.resolve()))
        if not path.is_file():
            missing.append(str(path))
            continue
        if not record or not isinstance(record.get('sha256'), str) or len(record['sha256']) != 64:
            absent_hash.append(str(path))
            continue
        size = record.get('size_bytes', record.get('bytes'))
        try:
            matches = size is not None and path.stat().st_size == int(size)
        except (TypeError, ValueError):
            matches = False
        if not matches:
            size_mismatch.append(str(path))
    result.update(missing_files=missing, missing_hash_records=absent_hash, size_mismatch_files=size_mismatch)
    result['status'] = ('metadata_structurally_ready_runtime_verification_required'
                        if not missing and not absent_hash and not size_mismatch else 'input_manifest_incomplete_or_mismatched')
    return result


def native_readiness_report(config, subject_description=None, archive_inventory=None):
    """Return all 18 scoped method statuses; never start training or repair inputs.

    ``archive_inventory`` is optional observed metadata supplied by a caller.
    A full learner filename/replay count demonstrates possible recoverability,
    not verified exact-continuation compatibility or a complete training history.
    """
    native = native_learning_settings(config)
    capabilities = (subject_description or {}).get('capabilities', {})
    references = config.get('reference', {})
    inputs = {
        'source_training_manifest': _input_metadata(native.get('source_training_manifest'), 'learner'),
        'replay_manifest': _input_metadata(native.get('replay_manifest'), 'replay'),
    }
    for key, reference in [('saved_assets_manifest', native.get('saved_assets_manifest')),
                           ('training_history_manifest', references.get('training_history_manifest')),
                           ('chronological_dataset_manifest', references.get('chronological_dataset_manifest'))]:
        record = _metadata(reference)
        value = record.pop('contents')
        if key == 'saved_assets_manifest' and value is not None:
            record['declared_asset_entries'] = len(value.get('assets', [])) if isinstance(value.get('assets'), list) else None
        record['record_provenance_and_payload_verified'] = False
        inputs[key] = record
    positive_cap = lambda value: isinstance(value, int) and not isinstance(value, bool) and value > 0
    declared_bounded = all(positive_cap(native.get(key)) for key in ('steps', 'max_updates', 'max_new_jobs_this_invocation'))
    selection = bool(native.get('allowed_training_job_ids') or native.get('allowed_job_families'))
    manifests_ready = all(inputs[key]['status'] == 'metadata_structurally_ready_runtime_verification_required'
                          for key in ('source_training_manifest', 'replay_manifest'))
    continuation = native['origin_kind'] == 'continuation'
    gate = {'allow_new_learning': bool(native['allow_new_learning']), 'positive_caps_declared': declared_bounded,
            'explicit_job_selection_declared': selection, 'origin_kind': native['origin_kind'],
            'continuation_metadata_structurally_ready': manifests_ready,
            'new_learning_attempt_enabled': bool(native['allow_new_learning'] and declared_bounded and selection
                                                 and (manifests_ready or not continuation)),
            'payload_authentication_still_required': continuation,
            'tensors_loaded_or_hashed_by_this_audit': False,
            'no_native_incompatibility_inferred_from_missing_manifests': True}
    rows = []
    scopes = {
        'AdaStop': 'Fixed-checkpoint score-distribution comparison; does not compare independent agent-training populations.',
        'DLBT': 'Finite-horizon bounded setup variant; 150 actions maximum, raw health/clock gate, no nearest-state action projection.',
        'QD-Testing': 'Quality-diversity search in the declared discrete Crafter input/behaviour representation.',
        'NR-RL': 'Declared observation-robustness subset; exclusions are part of the evaluated profile.',
        'SBF': 'State/history identity and action replay checks are required by this recurrent-agent profile.',
        'MDPFuzz': 'Paper-lifecycle v2 seed-sensitive/density search with discrete Crafter input mutations.',
        'GMBT': 'Declared corrected score-function objective variant; not a claim of unchanged author code.',
        'CureFuzz': 'Paper-lifecycle v2 curiosity-guided procedure with the declared action-prefix representation.',
        'FS': 'Declared Crafter formal safety properties with explicit initial-state/terminal evidence.',
        'MDPMorph': 'Declared MR4 subset; no claim that every published relation is instantiated.',
        'F-Oracle': 'Real reward-policy learning and complete ordered learning-epoch traces are required.',
        'AlphaTest': 'Real bounded adaptation continuations with valid baseline and regression populations are required.',
        'RLMutation': 'Selected genuine learning-program operators and matched independently seeded original/mutant blocks.',
        'μPRL': 'Selected genuine learning mutants plus authentic original training initial-configuration sequences.',
        'Indago': 'Predictor must use authentic identified learning histories; frozen calibration is not a replacement.',
        'STARLA': 'Source action-value abstraction is unavailable from the current sampled Dreamer actor interface.',
        'pi-Fuzz': 'No justified nontrivial Crafter relaxation contract has been instantiated in this adapter.',
        'CUSUM-RL': 'Current adapter segments by episode index; within-trajectory native time-axis equivalence is unverified.',
    }
    for name in FRAMEWORKS:
        status, attribution = 'requires_runtime_preflight', 'runtime_validation_pending'
        reasons = ['No execution or native alarm is established by this metadata audit.']
        can_attempt = True
        if name in LEARNING_METHODS:
            status, attribution = 'requires_exact_native_asset_or_bounded_learning', 'artifact_and_execution_scope'
            reasons = [scopes[name], 'The selected continuation origin needs authenticated learner/replay inputs; this is an origin-specific requirement, not a universal framework limitation.',
                       'Exact completed native receipts can be reused before any new-learning gate.']
            can_attempt = gate['new_learning_attempt_enabled'] or inputs['saved_assets_manifest']['status'] == 'metadata_readable'
            if not gate['allow_new_learning']:
                reasons.append('New learning is disabled by this invocation setting; that is not evidence of intrinsic native incompatibility.')
            if continuation and not manifests_ready:
                reasons.append('Original learner/replay manifests are unlinked, unavailable, or incomplete. Archive contents may still be recoverable; no full-archive absence is claimed.')
        elif name == 'Indago':
            status, attribution = 'requires_verified_training_history', 'missing_or_unverified_native_artifact'
            can_attempt = inputs['training_history_manifest']['status'] == 'metadata_readable'
            reasons = [scopes[name], 'A readable manifest remains subject to chronology, true-label, configuration identity, and split checks.']
        elif name == 'STARLA':
            status, attribution, can_attempt = 'unsupported_contract_in_evaluated_profile', 'current_subject_interface_contract', False
            reasons = [scopes[name], 'Actor probabilities and scalar state values cannot be relabeled as all-action Q values.',
                       'This does not establish that STARLA is intrinsically incompatible with every MBRL agent or every possible validated adapter.']
        elif name == 'pi-Fuzz':
            status, attribution = 'requires_validated_task_relaxation_contract', 'uninstantiated_task_adapter_contract'
            can_attempt = bool(config.get('frameworks', {}).get(name, {}).get('relaxation_contract'))
            reasons = [scopes[name], 'This is a missing justified task instantiation, not proof of an intrinsic framework limitation.']
        elif name == 'CUSUM-RL':
            status, attribution, can_attempt = 'held_native_contract_review', 'adapter_time_axis_and_state_support', False
            reasons = [scopes[name], 'Chronological episode availability alone does not justify substituting episode index for native within-trajectory time.',
                       'Pixel/PCA representation Markov sufficiency and action/state support remain distinct prerequisites.',
                       'CUSUM itself does not require training new Dreamer agents; no unvalidated adaptation is enabled.']
        elif name == 'DLBT':
            status, attribution = 'bounded_corrected_variant_requires_live_preflight', 'declared_correction_and_abstraction_limitations'
            reasons = [scopes[name], 'Compile/checksum/every Bellman row and live gates are mechanically checked before execution.',
                       'Coarse target labels and clock abstraction remain limitations; abstract reachability values are not safe physical probabilities.',
                       'Target-unmet setup runs produce zero subject tests and no native pass/fail denominator entry.']
        rows.append({'framework': name, 'status': status, 'blocker_attribution': attribution,
                     'may_attempt_declared_profile_after_runtime_gates': bool(can_attempt),
                     'implementation_scope': scopes[name], 'reasons': reasons,
                     'capabilities_observed': capabilities if name == 'STARLA' else {},
                     'native_result_established': False, 'all_published_contracts_validated': False})
    return {'schema_version': SCHEMA_VERSION, 'frameworks': rows, 'inputs': inputs, 'new_learning_gate': gate,
            'observed_archive_inventory': archive_inventory,
            'inventory_interpretation': 'Names/counts/sizes are recovery leads; no tensor, optimizer, replay-order, history, or native-result claim follows.',
            'repetition_accounting': 'Same scientific training_instance_id is reused across consumers; tester repetitions never multiply learning preparation or create independent native populations.',
            'native_population_scope': 'Default fixed selected-operator plan has 130 unique jobs: 10 matched originals + 60 RLMutation + 60 μPRL; adaptive F-Oracle/AlphaTest are separately bounded.',
            'no_resets_or_training_launched': True, 'weights_loaded_or_hashed': False,
            'common_failure_native_alarm_and_correct_fault_detection_are_separate': True}
