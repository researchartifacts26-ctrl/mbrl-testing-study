"""Paths and commands for the unchanged CartPole implementation."""
from pathlib import Path
import argparse
import dataclasses
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import sys

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['environment', 'preflight', 'check', 'run', 'status', 'analyze'])
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    pins = json.loads((HERE / 'source_manifest.json').read_text())
    for name, info in pins['files'].items():
        path = HERE / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != info['sha256']:
            raise RuntimeError('Source verification failed: ' + name)
    if args.action == 'environment':
        runtime = json.loads((HERE / 'provenance/runtime.json').read_text())
        if sys.version_info[:2] != (3, 13):
            raise RuntimeError('Use Python 3.13 for the recorded numerical environment.')
        versions = {name: importlib.metadata.version(name) for name in runtime['numerical_versions']}
        if versions != runtime['numerical_versions']:
            raise RuntimeError('Numerical versions differ: ' + json.dumps(versions))
        print(json.dumps({'python': sys.version.split()[0], 'versions': versions}, indent=2))
        return
    sys.path.insert(0, str(HERE / 'source'))
    from cartpole_revision.config import Config
    from cartpole_revision.campaign import _code_identity, run, progress
    data = json.loads(args.config.read_text())
    config = Config(**data).validate()
    if config.scientific_id != pins['scientific_id'] or _code_identity() != pins['source_code_id']:
        raise RuntimeError('Scientific configuration or source identity differs.')
    if config.worker_count != 8 or config.device != 'cpu' or config.torch_threads != 1:
        raise RuntimeError('Keep eight logical CPU workers and one thread per worker.')
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spec = importlib.util.spec_from_file_location('cartpole_parallel_run', HERE / 'parallel_run.py')
    runner = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = runner
    spec.loader.exec_module(runner)
    if args.action == 'check':
        result = runner.check_configuration(config, script_path=HERE / 'parallel_run.py')
        print(json.dumps(result, indent=2))
    elif args.action == 'preflight':
        result = run(dataclasses.replace(config, mode='preflight'))
        if result['plan']['subject_id'] != pins['subject_id']:
            raise RuntimeError('Restored subject identity differs.')
        print(json.dumps({'status': result['status'], 'source_code_id': _code_identity(),
                          'scientific_id': config.scientific_id, 'subject_id': result['plan']['subject_id'],
                          'component_checks': len(result['report']['component_checks']),
                          'tester_jobs': len(result['plan']['jobs'])}, indent=2))
    elif args.action == 'run':
        result = runner.run(config, script_path=HERE / 'parallel_run.py')
        print(json.dumps({key: result.get(key) for key in
                          ['status', 'recommended_next_mode', 'invocation_directory', 'production_complete']}, indent=2))
    elif args.action == 'status':
        rows = progress(config)
        print(rows)
    else:
        result = run(dataclasses.replace(config, mode='analyze_only'))
        print(json.dumps(result, indent=2, default=str))


if __name__ == '__main__':
    main()
