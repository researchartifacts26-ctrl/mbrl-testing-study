"""Run the frozen H250 class API with its authenticated acting-only cache."""
from copy import deepcopy
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(HERE / 'source'), str(HERE / 'runtime')]
import run_overnight_v2 as original_launcher
from cache_binding import bind_cache


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--options', type=Path, required=True)
    parser.add_argument('--phase', choices=['setup', 'execute'], default='setup')
    args = parser.parse_args()
    options = json.loads(args.options.read_text())
    overrides = options['overrides']
    mode = options['mode']
    if mode == 'analyze_only':
        raise RuntimeError('Use the original analysis-only launcher.')
    if overrides['native_learning']['allow_new_learning']:
        raise RuntimeError('The acting-cache route does not enable native learning.')
    if sys.version_info[:2] not in ((3, 11), (3, 12)):
        raise RuntimeError('Use Python 3.11/3.12 with the original runtime lock.')
    original_launcher.verify_package()
    requirements = json.loads((HERE / 'provenance/required_subject_assets.json').read_text())
    frozen = json.loads((HERE / 'provenance/study_manifest.json').read_text())
    if overrides['backend']['source_root'] != requirements['recorded_source_root']:
        raise RuntimeError('The original model identity requires the recorded source-root path.')
    staged, binding = bind_cache(options['acting_cache_root'], requirements)
    project = Path(overrides['project_root'])
    study = project / 'dreamerv3_crafter' / overrides['study_id']
    metadata = study / 'metadata'
    metadata.mkdir(parents=True, exist_ok=True)
    worker = overrides['execution']['worker_id']
    receipt_path = metadata / ('cache_launch_' + worker + '.json')
    start = time.monotonic()
    receipt = {'schema': 'crafter_public_cache_launch_v1', 'status': 'starting',
               'source_route': 'recorded_acting_cache', 'original_scientific_source_changed': False,
               'live_checkpoint_verified_here': False, 'native_learning_enabled': False,
               'elapsed_time_scope': 'current_cache_adapter_process_phase; dependency setup is separate'}
    original_launcher.atom_json(receipt_path, receipt)
    try:
        os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
        os.environ.setdefault('TF_CUDNN_DETERMINISTIC', '1')
        for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
            os.environ[key] = str(options.get('cpu_threads', 2))
        gpu = shutil.which('nvidia-smi')
        if not gpu:
            raise RuntimeError('No NVIDIA runtime is visible; no experiment started.')
        checked = subprocess.run([gpu, '-L'], capture_output=True, text=True, check=True)
        if 'GPU' not in checked.stdout:
            raise RuntimeError('nvidia-smi did not list a GPU.')
        print(checked.stdout.strip(), flush=True)
        if args.phase == 'setup':
            original_launcher.dependency_setup(overrides, metadata)
            os.execv(sys.executable, [sys.executable, '-u', str(Path(__file__).resolve()),
                                     '--options', str(args.options.resolve()), '--phase', 'execute'])

        import torch
        torch.set_num_threads(int(options.get('cpu_threads', 2)))
        torch.set_num_interop_threads(1)
        from crafter_revision.bootstrap import verify_runtime
        from crafter_revision.config import overnight_settings, scientific_config
        from crafter_revision.campaign import Campaign, package_source_id, _subject_identity
        from crafter_revision.cost_analysis import CostInvocationRecorder
        from crafter_revision.dreamer import DreamerSubject
        from crafter_revision.native_readiness_v2 import native_readiness_report
        from crafter_revision.persistence import Heartbeat
        from crafter_revision.util import digest, hardware, now, write_json, read_json
        config = overnight_settings(**overrides)
        config['backend']['inference_cache_dir'] = str(Path(staged['inference_cache_manifest']).parent.parent)
        verify_runtime(config)
        if scientific_config(config) != frozen['definition']['scientific_configuration']:
            raise RuntimeError('The scientific configuration differs from H250.')
        if package_source_id() != frozen['definition']['source_id'] or digest(frozen['definition']) != frozen['identity']:
            raise RuntimeError('The scientific source or frozen study identity differs.')
        write_json(metadata / ('launch_options_' + worker + '.json'), options)
        write_json(metadata / ('native_readiness_' + worker + '.json'), native_readiness_report(config))
        write_json(metadata / 'public_cache_binding.json', binding)
        write_json(metadata / 'staged_manifest.json', staged)
        subject = None
        with Heartbeat(metadata / ('progress_' + worker + '.json'),
                       interval=config['execution']['heartbeat_seconds'],
                       initial={'task': config['subject_id'], 'phase': mode, 'worker_id': worker}) as heartbeat:
            try:
                with CostInvocationRecorder(metadata, 'setup_restore', latest_name='restore_receipt.json') as timing:
                    with timing.stage('checkpoint_load_and_sync') as load_stage:
                        subject = DreamerSubject.load(staged, config, heartbeat=heartbeat)
                        subject.synchronize()
                    if subject.model_id != requirements['subject_model_id']:
                        raise RuntimeError('The restored model identity differs from the recorded H250 subject.')
                    if subject.tensor_identity != requirements['subject_tensor_identity']:
                        raise RuntimeError('The restored device tensor identity differs.')
                    timing.details.update(model_id=subject.model_id, identity=_subject_identity(subject),
                        load_seconds=load_stage['duration_seconds'], load_seconds_scope='checkpoint_load_and_sync_only',
                        source_route='authenticated_acting_cache; original archive not imported',
                        session_hardware=hardware(), observed_at=now(),
                        source_import_manifest=str(metadata / 'staged_manifest.json'))
                campaign = Campaign(config, subject=subject, heartbeat=heartbeat)
                campaign.staged_manifest = staged
                campaign.baseline_subject_identity = _subject_identity(subject)

                def execute(selected_mode):
                    campaign.config = deepcopy(config)
                    campaign.heartbeat = heartbeat
                    campaign.started = time.monotonic()
                    campaign.session_budget = {'new_learning_jobs': 0, 'session_started': campaign.started}
                    subject.heartbeat = heartbeat
                    return campaign.execute(mode=selected_mode, reps=options.get('repetitions'),
                        frameworks=options.get('frameworks'), conditions=options.get('conditions'),
                        stages=options.get('stages'))

                preflight = execute('preflight')
                if not preflight['verification']['production_gate']:
                    raise RuntimeError('The original live verification gate did not pass.')
                if read_json(metadata / 'study_manifest.json') != frozen:
                    raise RuntimeError('The original preflight produced a different H250 study identity.')
                receipt.update(status='preflight_verified', live_checkpoint_verified_here=True)
                original_launcher.atom_json(receipt_path, receipt)
                write_json(metadata / ('native_readiness_' + worker + '.json'),
                           native_readiness_report(config, preflight['description']))
                if mode not in ('preflight', 'profile') and options.get('profile_before_first', True) and not (metadata / 'profile.json').exists():
                    execute('profile')
                if options.get('read_only_native_asset_audit', True):
                    write_json(metadata / 'native_asset_audit_unavailable.json', {
                        'source_route': 'acting_cache', 'native_prerequisites_not_established': True,
                        'reason': 'The acting cache does not contain the original full archive, learner, optimizer or replay payloads.',
                        'archive_inventory_fabricated': False, 'native_learning_enabled': False})
                result = execute(mode)
            finally:
                if subject is not None:
                    subject.close()
        receipt.update(status='invocation_finished', elapsed_seconds_observed=time.monotonic()-start,
                       result=result, study_complete_not_implied=True,
                       live_results_directory=str(study / 'reviews/live_v2'))
        original_launcher.atom_json(receipt_path, receipt)
        print('Invocation finished. Durable results:', study, flush=True)
        return 0
    except BaseException as exc:
        receipt.update(status='stopped', error_type=type(exc).__name__, error=str(exc),
                       elapsed_seconds_observed=time.monotonic()-start, completed_evidence_preserved=True)
        original_launcher.atom_json(receipt_path, receipt)
        raise


if __name__ == '__main__':
    raise SystemExit(main())
