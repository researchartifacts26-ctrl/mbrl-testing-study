"""Versioned runtime validation for the unchanged, separately identified C runner.

Only GPU allocation and host reporting may change.  The frozen scientific
configuration, learner, evaluation correction, unit identities and old evidence
are not rewritten.  A new GPU requires its own disposable cost profile and an
exact slow-versus-fast corrected-controller check on that GPU.  Cross-GPU
trajectories and wall times are deliberately not claimed to be interchangeable.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
from pathlib import Path
import re
import types
import uuid
import zipfile

import numpy as np
import pets_rl_c as legacy

p = legacy.p
d = legacy.d
torch = legacy.torch
numerical = legacy.numerical
controller = legacy.controller
SCHEMA = 'pets_rl_c_multigpu_runtime_v2'
_LOADED_CODE_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
FROZEN_HASHES = {
    'pets_rl_c': '9e6636f8ec68dfe8cc2a9c3546ea4709420cc533c6c7bfe0ced99162d23faadf',
    'pets_rl_c_controller': '6d1c6770c4c89e6cc342c7b8bea994eb635f5d164e755172f7770fe0db674051',
    'pets_rl_c_assets': '61499f47b9a1d8b99ffcae4537ff7885687ff6f20f0602798a3af7eddf5a6a13',
    'PETS_RLMutation_Numerical_Check': 'e099003115dd5e64a99f17799313532a6b72db76d53ad97141270736c5255fdf',
    'pets_parallel': '41e1fed01cf30cddc9e2746124b67d7a361d0854563dd13b2a52d20743e2d77f',
    'pets_rlmutation_diagnostic': '10ca2c997c954885961cc812fa485e1c3bf0cf72f620326668e3e7f527dd459d',
}
POLICY = {
    'schema': SCHEMA,
    'supported_gpu_families': ['A100_80GB', 'A100_40GB', 'L4', 'T4'],
    'allowed_strict_runtime_changes': ['device', 'gpu_memory_bytes'],
    'host_fields': 'recorded; CPU count and platform may differ',
    'software_and_precision': 'must match the verified original diagnostic',
    'learner_and_science': 'unchanged; no dtype, batch, seed, planner or budget reduction',
    'gate': 'two complete same-GPU 200-step corrected traces, exact in every saved array',
    'old_A100_trace': 'mandatory if original strict runtime matches; informational otherwise',
    'training_resume': 'frozen saved checkpoints; a GPU transition may change subsequent numerical trajectories',
    'timing': 'actual runtime retained per invocation; no automatic cross-GPU pooling',
    'incomplete_attempts': 'retained and blocked; no automatic retry',
}
_require = legacy._require


def _verify_frozen_modules():
    for module in (legacy, controller, legacy.assets_module, numerical, p, d):
        _require(p._sha(Path(module.__file__)) == FROZEN_HASHES[module.__name__],
                 'Frozen C helper changed: ' + module.__name__ + '. Reload the supplied notebook setup.')
    _require(p._sha(Path(__file__)) == _LOADED_CODE_SHA,
             'The multi-GPU helper changed after import. Reload the supplied helper.')


def _policy_identity():
    return {**POLICY, 'helper_sha256': _LOADED_CODE_SHA,
            'frozen_helper_hashes': FROZEN_HASHES}


def _setup(original_project_root, c_project_root, diagnostic_root, *, create=True):
    _verify_frozen_modules()
    context = legacy._setup(original_project_root, c_project_root, diagnostic_root, create=create)
    context['code_pins'][Path(__file__)] = _LOADED_CODE_SHA
    context['runtime_policy'] = _policy_identity()
    return context


def _classify_gpu(name, memory_bytes, capability):
    """Accept full-device families, not an arbitrary name containing 'A100'."""
    _require(isinstance(name, str) and isinstance(memory_bytes, int) and memory_bytes > 0,
             'GPU name and total memory must be reported by CUDA.')
    cap = tuple(capability)
    gib = memory_bytes / (1024 ** 3)
    a100 = (re.fullmatch(r'(?:NVIDIA )?A100-(?:SXM4|PCIE)-(40|80)GB', name, re.IGNORECASE)
            or re.fullmatch(r'(?:NVIDIA )?A100 (40|80)GB PCIe', name, re.IGNORECASE))
    if a100:
        capacity = int(a100.group(1))
        family = 'A100_' + str(capacity) + 'GB'
        lower, upper = (37., 42.) if capacity == 40 else (74., 83.)
        expected = (8, 0)
    elif name in ('NVIDIA L4', 'L4'):
        family, lower, upper, expected = 'L4', 20., 25., (8, 9)
    elif name in ('Tesla T4', 'NVIDIA T4', 'T4'):
        family, lower, upper, expected = 'T4', 14., 17., (7, 5)
    else:
        raise p.ParallelContinuationError('Unsupported GPU allocation: ' + name
            + '. C supports full A100 80GB, A100 40GB, L4 or T4 allocations; CPU/MIG/other GPUs are not enabled.')
    _require(lower <= gib <= upper and cap == expected,
             'GPU name, memory class or compute capability is inconsistent: '
             + json.dumps({'name': name, 'bytes': memory_bytes, 'capability': list(cap)}, sort_keys=True))
    return {'family': family, 'name': name, 'gpu_memory_bytes': memory_bytes,
            'compute_capability': list(cap)}


def _runtime(context):
    _require(torch.cuda.is_available(), 'C requires CUDA; automatic CPU fallback is disabled.')
    _require(torch.cuda.current_device() == 0,
             'C and its frozen hardware recorder must both use CUDA device 0.')
    torch.set_num_threads(1)
    current = {'hardware': legacy.hardware(), 'precision': p._precision_now(torch)}
    reference = context['reference']['report']['runtime']
    differences = p._runtime_differences(current['hardware'], reference['hardware'])
    unsupported = {key: value for key, value in differences['strict'].items()
                   if key not in ('device', 'gpu_memory_bytes')}
    _require(not unsupported and current['precision'] == reference['precision'],
             'The GPU may change, but C package versions, CUDA build, Python and precision must remain validated. '
             + json.dumps({'software_differences': unsupported,
                           'precision_equal': current['precision'] == reference['precision']}, sort_keys=True))
    properties = torch.cuda.get_device_properties(0)
    classification = _classify_gpu(current['hardware'].get('device'),
        current['hardware'].get('gpu_memory_bytes'), (properties.major, properties.minor))
    _require(properties.name == current['hardware']['device']
             and int(properties.total_memory) == current['hardware']['gpu_memory_bytes'],
             'CUDA device reporting changed during runtime verification.')
    current.update(differences_from_reference=differences, gpu=classification,
                   runtime_policy_id=p._digest(context['runtime_policy']),
                   runtime_policy_helper_sha256=_LOADED_CODE_SHA,
                   original_strict_runtime_matches=not bool(differences['strict']),
                   cross_GPU_bitwise_reproducibility_claim=False,
                   cross_GPU_time_pooling_enabled=False)
    return current


def _legacy_runtime(runtime):
    return {key: runtime[key] for key in ('hardware', 'precision', 'differences_from_reference')}


def _verify(context):
    legacy._verify(context)
    _verify_frozen_modules()
    if '_expected_runtime' in context:
        _require(_runtime(context) == context['_expected_runtime'],
                 'Runtime or precision changed during C validation/execution. Evidence is retained; do not continue.')


def _group_identity(context, runtime):
    return {'schema': SCHEMA, 'execution_id': context['execution_identity']['execution_id'],
            'runtime_policy': context['runtime_policy'], 'runtime': runtime,
            'scientific_config_id': context['config'].scientific_id,
            'reference_gpu_report_sha256': legacy.REFERENCE_REPORT_SHA,
            'reference_trace_sha256': legacy.REFERENCE_TRACE_SHA}


def _group_dir(context, runtime):
    return context['extension'] / 'runtime_groups_v2' / p._digest(_group_identity(context, runtime))


def _ensure_group(context, runtime):
    legacy._assert_owner(context)
    _verify(context)
    directory = _group_dir(context, runtime)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'runtime_group.json'
    identity = _group_identity(context, runtime)
    if path.exists():
        _require(d._read_completed_report(directory, path.name) == identity,
                 'The saved C runtime group changed. Preserve its evidence.')
    else:
        _require(not path.with_suffix('.sha256.json').exists(), 'Incomplete runtime-group receipt; review required.')
        d._write_completed_report(path, identity)
    return directory


def _profile_root(context):
    return legacy._profile_path(context).parent


def _profile_report(context, runtime, profile_id, expected_sha):
    _require(isinstance(profile_id, str) and re.fullmatch(r'[0-9a-f]{64}', profile_id) is not None,
             'Invalid immutable profile identifier.')
    path = d._safe_file(_profile_root(context), profile_id + '/profile_report.json')
    _require(p._sha(path) == expected_sha, 'Saved C profile report changed.')
    report = p._read(path)
    expected = {'profile_id': profile_id, 'source_id': context['manifest']['source_id'],
        'subject_id': context['manifest']['subject_id'], 'scientific_config_id': context['config'].scientific_id,
        'status': 'complete', 'production_observations': 0, 'baseline_unchanged': True,
        'hardware': runtime['hardware']}
    _require(all(report.get(key) == value for key, value in expected.items()),
             'Saved C profile does not belong to this exact runtime and frozen study.')
    return report


def _valid_profile(context, runtime, require_receipt=True):
    directory = _group_dir(context, runtime)
    path = directory / 'profile_receipt.json'
    if not path.exists():
        _require(not path.with_suffix('.sha256.json').exists(), 'Incomplete C profile receipt; review required.')
        return None
    receipt = d._read_completed_report(directory, path.name)
    _require(receipt.get('status') == 'complete' and receipt.get('identity') == _group_identity(context, runtime)
             and receipt.get('production_observations_added') == 0,
             'C profile runtime-group receipt is inconsistent.')
    return _profile_report(context, runtime, receipt['profile_id'], receipt['report_sha256'])


def _legacy_profile(context, runtime):
    """Read only the exact legacy runtime receipt, never scan all Drive profiles."""
    old_runtime = _legacy_runtime(runtime)
    key = p._digest({'execution': context['execution_identity']['execution_id'], 'runtime': old_runtime})
    directory = context['extension'] / 'profile_attempts' / key
    if not directory.exists():
        return None
    _require((directory / 'profile_receipt.json').is_file(),
             'An earlier matching C profile attempt is unfinished. Preserve it; no automatic repetition.')
    receipt = d._read_completed_report(directory, 'profile_receipt.json')
    _require(receipt.get('status') == 'complete' and receipt.get('runtime') == old_runtime,
             'Earlier C profile receipt has changed.')
    return _profile_report(context, runtime, receipt['profile_id'], receipt['report_sha256'])


def _save_profile_receipt(context, runtime, report, *, reused_legacy):
    directory = _group_dir(context, runtime)
    path = _profile_root(context) / report['profile_id'] / 'profile_report.json'
    checked = _profile_report(context, runtime, report['profile_id'], p._sha(path))
    _require(checked == report, 'Profile result differs from its immutable saved report.')
    receipt = {'status': 'complete', 'identity': _group_identity(context, runtime),
               'profile_id': report['profile_id'], 'report_sha256': p._sha(path),
               'legacy_profile_reused': reused_legacy, 'production_observations_added': 0}
    legacy._assert_owner(context)
    d._write_completed_report(directory / 'profile_receipt.json', receipt)


def _learner_profile(context, runtime):
    directory = _ensure_group(context, runtime)
    existing = _valid_profile(context, runtime)
    if existing is not None:
        return existing, True
    attempt = directory / 'profile_attempt'
    _require(not attempt.exists(), 'A profile for this C runtime was started but is unfinished. '
             'Its evidence is retained; automatic profile retry is blocked.')
    earlier = _legacy_profile(context, runtime)
    if earlier is not None:
        _save_profile_receipt(context, runtime, earlier, reused_legacy=True)
        return earlier, True
    attempt.mkdir(exist_ok=False)
    p._atomic_json(attempt / 'reservation.json', {'status': 'started', 'created_at': p._now(),
        'identity': _group_identity(context, runtime), 'maximum_full_disposable_episodes': 2,
        'dynamics_updates_per_member': 2, 'DDPM_updates': 8, 'production_observations_added': 0})
    # The frozen profile writes two convenience pointers. Preserve their exact
    # previous bytes before it runs; immutable individual reports are untouched.
    for old in (legacy._profile_path(context), _profile_root(context).parent / 'profiled_workload_plan.json'):
        if old.exists():
            p._copy_exact(old, attempt / ('previous_' + old.name), p._sha(old))
    _verify(context)
    from pets_revision import campaign
    profile_globals = dict(campaign.profile.__globals__)
    def owned_heartbeat(*args, **kwargs):
        # contextmanager preserves the original heartbeat cleanup exactly.
        from contextlib import contextmanager
        @contextmanager
        def use():
            with campaign.Heartbeat(*args, **kwargs) as heartbeat:
                yield legacy._OwnedHeartbeat(context, heartbeat)
        return use()
    profile_globals['Heartbeat'] = owned_heartbeat
    profile_function = types.FunctionType(campaign.profile.__code__, profile_globals,
        campaign.profile.__name__, campaign.profile.__defaults__, campaign.profile.__closure__)
    profile_function.__kwdefaults__ = copy.deepcopy(campaign.profile.__kwdefaults__)
    report = profile_function(legacy.replace(context['config'], mode='profile'))
    _verify(context)
    latest = legacy._profile_path(context)
    _require(latest.is_file() and p._read(latest) == report,
             'The frozen learner profile did not finish consistently.')
    _save_profile_receipt(context, runtime, report, reused_legacy=False)
    return report, False


def _gate_identity(context, runtime):
    return {'protocol': 'pets_rl_C_same_GPU_corrected_trace_gate_v2',
            'group_identity': _group_identity(context, runtime),
            'execution_id': context['execution_identity']['execution_id'],
            'runtime': runtime, 'original_episode_id': d.FAILED_EPISODE_ID,
            'maximum_new_physical_episodes': 2, 'steps_per_episode': 200,
            'historical_A100_exactness_required': runtime['original_strict_runtime_matches']}


def _gate_passes(report):
    identity = report.get('identity', {})
    diagnostics = report.get('diagnostic_results', {})
    passed = (report.get('source_stable') is True and report.get('guard_probe', {}).get('passed') is True
              and report.get('same_gpu_trace_comparison', {}).get('all_arrays_exact') is True
              and report.get('all_trace_arrays_finite') is True
              and report.get('production_observations_added') == 0
              and all(diagnostics.get(label, {}).get('steps') == 200
                      and diagnostics.get(label, {}).get('process_error') is None
                      for label in ('slow_reference', 'fast_production')))
    if identity.get('historical_A100_exactness_required'):
        passed = (passed and report.get('full_reference_trace_comparison', {}).get('all_arrays_exact') is True
                  and report.get('original_prefix_comparison', {}).get('all_saved_physical_prefix_arrays_exact') is True)
    return bool(passed)


def _load_gate(context, runtime):
    identity = _gate_identity(context, runtime)
    directory = _group_dir(context, runtime) / 'controller_gate'
    if not (directory / 'report.json').exists():
        return None, directory, identity
    report = d._read_completed_report(directory, 'report.json')
    _require(report.get('identity') == identity, 'Saved C controller-gate identity changed.')
    for relative, sha in report.get('files', {}).items():
        _require(p._sha(d._safe_file(directory, relative)) == sha,
                 'Saved current-GPU controller verification evidence changed.')
    if report.get('status') == 'passed':
        _require(set(report.get('files', {})) == {'slow_reference_trace.npz', 'fast_production_trace.npz', 'guard_probe.json'}
                 and _gate_passes(report), 'Saved passed gate is internally inconsistent.')
    return report, directory, identity


def _guard_probe():
    """Bounded on-device arithmetic only; no environment or learner is invoked."""
    states = torch.tensor([[1., 0., 2.], [1., 0., 4.e19], [1., 0., 1.e30]],
                          dtype=torch.float32, device='cuda')
    actions = torch.zeros((3, 1), dtype=torch.float32, device='cuda')
    original = numerical.planning_reward(states, actions)
    corrected, stats = numerical.guard_reward(states, actions, original)
    finite_unchanged = (original[:1].cpu().numpy().tobytes() == corrected[:1].cpu().numpy().tobytes())
    finite_recovered = bool((~torch.isfinite(original[1:2])).all() and torch.isfinite(corrected[1:2]).all())
    unrepresentable_retained = bool((~torch.isfinite(corrected[2:3])).all())
    nonfinite_states = torch.tensor([[1., 0., float('inf')]], dtype=torch.float32, device='cuda')
    nonfinite_actions = torch.zeros((1, 1), dtype=torch.float32, device='cuda')
    nonfinite_original = numerical.planning_reward(nonfinite_states, nonfinite_actions)
    nonfinite_result, nonfinite_stats = numerical.guard_reward(nonfinite_states, nonfinite_actions, nonfinite_original)
    nonfinite_unchanged = bool(torch.equal(nonfinite_original, nonfinite_result)
                              and (~torch.isfinite(nonfinite_result)).all())
    rows = {'finite_entries_bitwise_unchanged': finite_unchanged,
            'representable_reward_overflow_recovered': finite_recovered,
            'unrepresentable_reward_not_repaired': unrepresentable_retained,
            'nonfinite_model_state_not_repaired': nonfinite_unchanged}
    return {'passed': all(rows.values()), 'checks': rows, 'guard_stats': stats,
            'nonfinite_state_stats': nonfinite_stats, 'physical_episodes': 0,
            'neural_dtype': 'torch.float32', 'reward_policy': numerical.SPECIFICATION}


def _save_trace(directory, name, result):
    arrays = {key: np.asarray(result[key]) for key in legacy.TRACE_ARRAYS}
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    legacy.atomic_bytes(directory / name, buffer.getvalue())
    return arrays


def _fast_gate(context, runtime):
    _ensure_group(context, runtime)
    cached, directory, identity = _load_gate(context, runtime)
    if cached is not None:
        return {**cached, 'new_episodes_this_call': 0, 'reused': True,
                'report_path': str(directory / 'report.json')}
    _require(not directory.exists(), 'A current-GPU C gate was started but is unfinished. '
             'Its evidence is retained; automatic episode retry is blocked.')
    directory.mkdir(exist_ok=False)
    p._atomic_json(directory / 'reservation.json', {'status': 'started', 'identity': identity,
                                                 'created_at': p._now()})
    _verify(context)
    probe = _guard_probe()
    p._atomic_json(directory / 'guard_probe.json', probe)
    _require(probe['passed'], 'The guarded-reward arithmetic probe failed. Preserve the gate directory for review.')
    from pets_revision.task import rollout
    results, traces = {}, {}
    print('C current-GPU gate: one slow corrected reference + one fast corrected episode (200 steps each).', flush=True)
    for label in ('slow_reference', 'fast_production'):
        _verify(context)
        raw = numerical._load_subject(context['known_source'], 'cuda')
        subject = (numerical.GuardedDiagnosticSubject(raw, legacy.NUMERICAL_HELPER_SHA)
                   if label == 'slow_reference' else controller.FastGuardedSubject(raw, context['execution_identity']))
        start = copy.deepcopy(context['known_source']['record']['request']['start'])
        print('C gate:', label, '| diagnostics only; no production observations.', flush=True)
        with legacy.Heartbeat(directory / 'status.json', {'task': 'rlmutation_C_current_GPU_gate',
                              'phase': label}, interval=15.) as heartbeat:
            hb = legacy._OwnedHeartbeat(context, heartbeat)
            execute = rollout if label == 'slow_reference' else controller.rollout_with_numerical_telemetry
            result = execute(subject, start, heartbeat=hb,
                metadata={'common_endpoint_eligible': False, 'diagnostic_only': True,
                          'runtime_group_id': p._digest(_group_identity(context, runtime))})
        legacy._assert_owner(context)
        traces[label] = _save_trace(directory, label + '_trace.npz', result)
        results[label] = legacy.plain({key: value for key, value in result.items() if key not in legacy.TRACE_ARRAYS})
        p._atomic_json(directory / (label + '_result.json'), results[label])
        del raw, subject, result
        _verify(context)
        if results[label].get('process_error') is not None or results[label].get('steps') != 200:
            # Preserve the first failed attempt without consuming another episode.
            break
    stable, source_error = True, None
    try:
        _verify(context)
    except Exception as exc:
        stable, source_error = False, {'type': type(exc).__name__, 'message': str(exc)}
    both = set(traces) == {'slow_reference', 'fast_production'}
    local = legacy._full_trace_comparison(traces['slow_reference'], traces['fast_production']) if both else {'all_arrays_exact': False}
    fast = traces.get('fast_production', traces.get('slow_reference', {}))
    historical = legacy._full_trace_comparison(context['reference']['arrays'], fast) if fast else {'all_arrays_exact': False}
    prefix = d._compare_prefix(context['known_source']['arrays'], fast) if fast else {'all_saved_physical_prefix_arrays_exact': False}
    files = {label + '_trace.npz': p._sha(directory / (label + '_trace.npz')) for label in traces}
    files['guard_probe.json'] = p._sha(directory / 'guard_probe.json')
    report = {'identity': identity, 'created_at': p._now(), 'source_stable': stable, 'source_error': source_error,
        'guard_probe': probe, 'diagnostic_results': results, 'same_gpu_trace_comparison': local,
        'full_reference_trace_comparison': historical, 'original_prefix_comparison': prefix,
        'historical_comparison_scope': 'mandatory' if runtime['original_strict_runtime_matches'] else 'informational_cross_GPU_only',
        'all_trace_arrays_finite': bool(both and all(np.isfinite(array).all()
                                       for trace in traces.values() for array in trace.values())),
        'cross_GPU_bitwise_reproducibility_claim': False, 'new_episodes_this_call': len(results),
        'reused': False, 'files': files, 'production_observations_added': 0,
        'native_training_jobs_added': 0, 'cost_scope': 'one-off current-GPU verification; never production efficiency'}
    report['status'] = 'passed' if _gate_passes(report) else 'requires_review'
    # Never publish an ownership-lost gate as an eligible result.
    legacy._assert_owner(context)
    d._write_completed_report(directory / 'report.json', report)
    return {**report, 'report_path': str(directory / 'report.json')}


def _profile_owned(context, runtime):
    context['_expected_runtime'] = runtime
    profile, reused = _learner_profile(context, runtime)
    gate = _fast_gate(context, runtime)
    _verify(context)
    result = {'status': 'ready' if gate['status'] == 'passed' else 'requires_review',
        'schema': SCHEMA, 'profile_id': profile['profile_id'], 'profile_reused': reused,
        'runtime_group_id': p._digest(_group_identity(context, runtime)),
        'runtime_group_directory': str(_group_dir(context, runtime)),
        'gate': {key: gate.get(key) for key in ('status', 'report_path', 'new_episodes_this_call', 'reused',
                    'same_gpu_trace_comparison', 'historical_comparison_scope', 'full_reference_trace_comparison',
                    'original_prefix_comparison')},
        'new_disposable_profile_episodes': 0 if reused else 2,
        'new_gate_episodes': gate['new_episodes_this_call'], 'production_observations_added': 0,
        'production_started': False, 'runtime': runtime}
    p._atomic_json(_group_dir(context, runtime) / 'readiness.json', result)
    print('C readiness:', result['status'], '|', runtime['gpu']['family'], '| Production has not started.', flush=True)
    return result


def _ready(context, runtime):
    directory = _group_dir(context, runtime)
    _require((directory / 'runtime_group.json').is_file()
             and d._read_completed_report(directory, 'runtime_group.json') == _group_identity(context, runtime),
             'Run profile_c on this allocated GPU before production.')
    profile = _valid_profile(context, runtime)
    _require(profile is not None, 'No completed cost profile matches this C runtime. Run profile_c first.')
    gate, _, _ = _load_gate(context, runtime)
    _require(gate is not None and gate.get('status') == 'passed' and _gate_passes(gate),
             'The current-GPU numerical gate has not passed. Run profile_c and review its output; production is blocked.')
    return profile, gate


# Bind copied coordinator functions into a private namespace. Shared modules,
# frozen source files and legacy public function bindings are never monkeypatched.
_namespace = dict(vars(legacy))
for _name, _value in vars(legacy).items():
    if isinstance(_value, types.FunctionType) and _value.__globals__ is vars(legacy):
        _copy = types.FunctionType(_value.__code__, _namespace, _value.__name__, _value.__defaults__, _value.__closure__)
        _copy.__kwdefaults__ = copy.deepcopy(_value.__kwdefaults__)
        _namespace[_name] = _copy
_namespace.update(_setup=_setup, _runtime=_runtime, _verify=_verify,
                  _valid_profile=_valid_profile, _learner_profile=_learner_profile,
                  _gate_identity=_gate_identity, _load_gate=_load_gate, _fast_gate=_fast_gate,
                  _profile_owned=_profile_owned, _ready=_ready)


def preflight_c(original_project_root, c_project_root, diagnostic_root, confirm_previous_c_stopped=False):
    """Set up C metadata; no profile, rollout, native learning or production."""
    context = _setup(original_project_root, c_project_root, diagnostic_root)
    with legacy._ownership(context, 'multi_GPU_preflight', confirm_previous_c_stopped):
        baseline = d._light_subject(context['manifest'])
        broker = legacy._broker(context, baseline, None, None)
        from pets_revision.methods_learning import prerequisite_plan
        result = {'status': 'preflight_complete', 'schema': SCHEMA,
            'execution_id': context['execution_identity']['execution_id'],
            'c_extension_root': str(context['extension']), 'asset_inventory': broker.inventory(),
            'native_workload': [row for row in prerequisite_plan(context['config'].scientific())['plans']
                if row.get('prerequisite') in {'shared_original_populations', 'RLMutation_first_order', 'RLMutation_higher_order'}],
            'supported_gpu_families': POLICY['supported_gpu_families'],
            'maximum_new_validation_episodes_on_new_runtime': 4,
            'new_physical_episodes': 0, 'new_training_jobs': 0, 'analysis_executed': False,
            'production_ready': False, 'next_step': 'profile_c: bounded profile and same-GPU corrected-controller comparison'}
        _verify(context)
        p._atomic_json(context['extension'] / 'preflight_multigpu_v2.json', result)
    print('C preflight complete. Original models belong to A; C owns only its mutants and native results.', flush=True)
    return result


def profile_c(original_project_root, c_project_root, diagnostic_root, confirm_previous_c_stopped=False):
    context = _setup(original_project_root, c_project_root, diagnostic_root)
    runtime = _runtime(context)
    with legacy._ownership(context, 'multi_GPU_profile_and_controller_gate', confirm_previous_c_stopped):
        return _profile_owned(context, runtime)


def run_c(original_project_root, c_project_root, diagnostic_root, mode='continue_campaign',
          prepare_waiting_mutants=True, confirm_previous_c_stopped=False):
    _require(mode == 'continue_campaign', 'C production supports continue_campaign only; run profile_c separately.')
    _require(type(prepare_waiting_mutants) is bool, 'prepare_waiting_mutants must be True or False.')
    context = _setup(original_project_root, c_project_root, diagnostic_root)
    runtime = _runtime(context)
    context['_expected_runtime'] = runtime
    with legacy._ownership(context, 'multi_GPU_native_production', confirm_previous_c_stopped):
        _verify(context)
        profile, gate = _ready(context, runtime)
        print('C runtime:', runtime['gpu']['family'], '| unchanged learner/budgets; actual GPU recorded per invocation.', flush=True)
        print('Completed C results are reused. A GPU change does not imply bitwise-equivalent future training or comparable wall times.', flush=True)
        return _namespace['_run_c_owned'](context, runtime, profile, gate, prepare_waiting_mutants)


def progress_c(original_project_root, c_project_root, diagnostic_root):
    return _namespace['progress_c'](original_project_root, c_project_root, diagnostic_root)


def export_c_diagnostics(original_project_root, c_project_root, diagnostic_root, confirm_previous_c_stopped=False):
    """Retain the old bounded export and add bounded new runtime-gate evidence."""
    context = _setup(original_project_root, c_project_root, diagnostic_root, create=False)
    with legacy._ownership(context, 'multi_GPU_diagnostic_export', confirm_previous_c_stopped):
        old = legacy.export_c_diagnostics(original_project_root, c_project_root, diagnostic_root)
        extension = context['extension']
        runtime_root = extension / 'runtime_groups_v2'
        groups = sorted(runtime_root.glob('*/runtime_group.json'), key=lambda path: path.stat().st_mtime, reverse=True)[:4]
        selected = []
        for group in groups:
            root = group.parent
            for name in ('runtime_group.json', 'runtime_group.sha256.json', 'profile_receipt.json',
                         'profile_receipt.sha256.json', 'readiness.json', 'profile_attempt/reservation.json',
                         'controller_gate/reservation.json', 'controller_gate/report.json',
                         'controller_gate/report.sha256.json', 'controller_gate/guard_probe.json',
                         'controller_gate/slow_reference_trace.npz', 'controller_gate/fast_production_trace.npz'):
                if (root / name).is_file():
                    selected.append(d._safe_file(root, name))
        selected.insert(0, Path(old['zip_path']))
        output = extension / 'diagnostic_exports' / ('RLMutation_C_multigpu_' + uuid.uuid4().hex[:12] + '.zip')
        temporary = output.with_suffix('.zip.partial')
        inventory = {'schema': SCHEMA + '_bounded_export', 'resume_archive': False,
                     'byte_limit': 64 * 1024 * 1024, 'included': {}, 'omitted': {}}
        total = 0
        with zipfile.ZipFile(temporary, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
            for path in selected:
                legacy._assert_owner(context)
                size = path.stat().st_size
                relative = str(path.relative_to(extension))
                if size > 40 * 1024 * 1024 or total + size > inventory['byte_limit']:
                    inventory['omitted'][relative] = {'bytes': size, 'reason': 'bounded_diagnostic_export'}
                    continue
                sha = p._sha(path)
                data = path.read_bytes()
                _require(hashlib.sha256(data).hexdigest() == sha, 'Diagnostic source changed during export.')
                archive.writestr(relative, data)
                inventory['included'][relative] = {'sha256': sha, 'bytes': len(data)}
                total += len(data)
            archive.writestr('multigpu_inventory.json', json.dumps(inventory, sort_keys=True, indent=2))
        _verify(context)
        temporary.rename(output)
        return {'zip_path': str(output), 'included_files': len(inventory['included']),
                'uncompressed_bytes': total, 'resume_archive': False, 'production_observations_added': 0}
