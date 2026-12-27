"""Run the saved PETS source and its recorded continuation entry points."""
from pathlib import Path
import argparse
import copy
import hashlib
import importlib.metadata
import json
import sys

HERE = Path(__file__).resolve().parent


def verify_files():
    pins = json.loads((HERE / 'source_manifest.json').read_text())
    for name, pin in pins['files'].items():
        path = HERE / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != pin['sha256']:
            raise RuntimeError('Source verification failed: ' + name)
    return pins


def activate():
    for path in [HERE / 'source', HERE / 'execution']:
        sys.path.insert(0, str(path))


def runtime_check():
    expected = json.loads((HERE / 'provenance/recorded_runtime.json').read_text())['original_hardware']
    actual = {name: importlib.metadata.version(name) for name in expected['packages']}
    if sys.version.split()[0] != expected['python'] or actual != expected['packages']:
        raise RuntimeError('Use the recorded Python/package profile. Expected: ' + json.dumps({
            'python': expected['python'], 'packages': expected['packages']}) + '; actual: ' + json.dumps({
            'python': sys.version.split()[0], 'packages': actual}))
    import torch
    if not torch.cuda.is_available() or torch.version.cuda != expected['cuda_version']:
        raise RuntimeError('The recorded experiment requires CUDA-enabled Torch and a GPU.')
    torch.set_num_threads(1)
    return {'python': sys.version.split()[0], 'packages': actual, 'device': torch.cuda.get_device_name(0)}


def load_options(path):
    options = json.loads(path.read_text())
    for name in ['original_project', 'worker_b_project', 'local_work', 'agents_root']:
        options[name] = str(Path(options[name]).expanduser().resolve())
    protected = [HERE.resolve(), Path(options['saved_results']).resolve(), Path(options['agents_root']).resolve()]
    for name in ['original_project', 'worker_b_project', 'local_work']:
        target = Path(options[name])
        if any(target == p or target.is_relative_to(p) or p.is_relative_to(target) for p in protected):
            raise RuntimeError('New execution must use a separate output directory: ' + name)
    return options


def fresh_config(options):
    from pets_revision.config import StudyConfig, FRAMEWORKS
    values = json.loads((HERE / 'scientific_config.json').read_text())
    values.update(original_agents_root=options['agents_root'], project_root=options['original_project'],
        local_work_root=options['local_work'], mode=options['mode'], device='cuda', torch_threads=1,
        worker_count=1, worker_id=0, training_worker_id=0, first_rep=1,
        tester_repetitions=tuple(range(1, 11)), native_blocks=tuple(range(1, 11)),
        frameworks=tuple(name for name in FRAMEWORKS if name != 'RLMutation'),
        conditions=('clean', 'sham', 'dyn_delta_0p9', 'member_lock_0', 'cem_low_elites'),
        stages=('preparation', 'validation', 'testing', 'native_population', 'review'),
        learning_enabled=True, native_first_block_only=True)
    config = StudyConfig(**values).validate()
    expected = json.loads((HERE / 'provenance/executed_manifest.json').read_text())
    if config.scientific_id != expected['scientific_config_id']:
        raise RuntimeError('Scientific settings do not match the experiment configuration.')
    return config


def inspect(options):
    from pets_revision.planning import source_identity, build_workload_plan
    config = fresh_config(options)
    expected = json.loads((HERE / 'provenance/executed_manifest.json').read_text())
    if source_identity()[0] != expected['source_id']:
        raise RuntimeError('Executed scientific source identity differs.')
    for name, pin in expected['historical_subject']['hashes'].items():
        path = config.source_dir / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != pin:
            raise RuntimeError('The subject file is missing or differs: ' + str(path))
    plan = build_workload_plan(config)
    return {'source_id': expected['source_id'], 'scientific_config_id': config.scientific_id,
        'retained_subject_bytes_verified': True, 'model_loaded': False, 'environment_executed': False,
        'selected_base_frameworks': len(config.frameworks), 'corrected_RLMutation_separate': True,
        'plan': plan['summary']}


def selected_config(options):
    if options['stage'] == 'first':
        if options['mode'] not in ['preflight', 'profile', 'validate_first']:
            raise RuntimeError('Use the first-stage preflight/profile/validate_first sequence before A/B continuation.')
        return fresh_config(options)
    import pets_parallel as parallel
    stage = options['stage']
    if stage not in ['A', 'B', 'native']:
        raise RuntimeError('Select first, A, B, or native.')
    if options['mode'] not in ['profile', 'continue_campaign']:
        raise RuntimeError('A/B continuation uses profile followed by continue_campaign.')
    if stage == 'A':
        parallel.bootstrap_worker_b(options['original_project'], options['worker_b_project'])
    elif stage == 'B':
        parallel.verify_worker_b_ready(options['original_project'], options['worker_b_project'])
    return parallel.make_config(options['original_project'], role='B' if stage == 'B' else 'A',
        worker_project_root=options['worker_b_project'] if stage == 'B' else options['original_project'],
        local_work_root=options['local_work'], mode=options['mode'],
        phase='native' if stage == 'native' else 'common')


def run(options):
    runtime_check()
    inspect(options)
    config = selected_config(options)
    from pets_revision.campaign import run as original_run
    if options['stage'] != 'first':
        import pets_parallel as parallel
        role = 'B' if options['stage'] == 'B' else 'A'
        parallel.record_runtime(config, role, options['original_project'],
            require_profile=options['mode'] != 'profile')
    result = original_run(config)
    if options['stage'] != 'first' and options['mode'] == 'profile':
        if not isinstance(result, dict) or result.get('status') != 'complete':
            raise RuntimeError('The original bounded profile did not finish.')
        parallel.verify_frozen_runtime(config, options['original_project'], require_profile=True)
    return result


def corrected(phase, confirm_stopped):
    runtime = HERE / 'amendments/pinned_runtime'
    sys.path.insert(0, str(runtime))
    import runtime_launcher
    _, contract = runtime_launcher.verify_bundle()
    missing = [str(Path(value)) for value in contract['paths'].values() if not Path(value).is_dir()]
    if missing:
        raise FileNotFoundError('The recorded corrected-population resume requires the original saved roots: '
                                + '; '.join(missing) + '. See provenance/required_resume_assets.json.')
    if not confirm_stopped:
        raise RuntimeError('The original continuation requires confirmation that previous writers have stopped.')
    runtime_root = Path('/content/pets_c_pinned_runtime_v1')
    if phase == 'setup':
        report = runtime_launcher.setup(runtime_root)
        runtime_launcher.save_runtime_provenance(report)
        return report
    return runtime_launcher.run_phase(phase, paths=contract['paths'], runtime_root=runtime_root,
        confirm_previous_c_stopped=confirm_stopped, run_first_order=phase == 'first_order',
        run_population=phase == 'population')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['check', 'environment', 'run', 'status', 'corrected'])
    parser.add_argument('--config', type=Path)
    parser.add_argument('--phase', default='preflight', choices=['setup', 'preflight', 'prepare', 'profile', 'first_order', 'population', 'status'])
    parser.add_argument('--confirm-stopped', action='store_true')
    args = parser.parse_args()
    verify_files()
    if args.action == 'corrected':
        result = corrected(args.phase, args.confirm_stopped)
    else:
        activate()
        if args.action == 'environment':
            result = runtime_check()
        else:
            if args.config is None:
                parser.error('--config is required')
            options = load_options(args.config)
            if args.action == 'check':
                result = inspect(options)
            elif args.action == 'run':
                result = run(options)
            else:
                from pets_revision.campaign import progress_snapshot
                result = progress_snapshot(fresh_config(options))
                if options['stage'] == 'B':
                    cfg = fresh_config(options)
                    cfg.project_root = options['worker_b_project']
                    result = progress_snapshot(cfg)
                result = {name: {'jobs': len(value.get('jobs', {})), 'updated_at': value.get('updated_at'),
                    'last_job': value.get('last_job')} for name, value in result.items()}
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))


if __name__ == '__main__':
    main()
