"""Public commands for the unchanged LunarLander source."""
from pathlib import Path
import argparse
import copy
import hashlib
import importlib.metadata
import json
import sys

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['environment', 'check', 'preflight', 'run', 'analyze', 'amendments'])
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    pins = json.loads((HERE / 'source_manifest.json').read_text())
    for name, pin in pins['files'].items():
        path = HERE / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != pin['sha256']:
            raise RuntimeError('Source verification failed: ' + name)
    if args.action == 'environment':
        recorded = json.loads((HERE / 'provenance/runtime.json').read_text())
        actual = {name: importlib.metadata.version(name) for name in recorded['versions']}
        if sys.version_info[:2] != (3, 13) or actual != recorded['versions']:
            raise RuntimeError('The recorded base execution environment differs: ' + json.dumps(actual))
        print(json.dumps({'python': sys.version.split()[0], 'versions': actual}, indent=2))
        return
    if args.action == 'amendments':
        scope = json.loads((HERE / 'provenance/amendment_scope.json').read_text())
        print(json.dumps({'historical_replay': scope['historical_replay_prerequisites'],
                          'required_binary_files': scope['muprl_missing_binary_files']}, indent=2))
        return
    sys.path[:0] = [str(HERE / 'source/src'), str(HERE / 'runtime')]
    import lunar_parallel_continuation_v1 as parallel
    campaign = parallel._load_backend(HERE / 'source')
    from lunar_revision.config import scientific_config
    config = json.loads(args.config.read_text())
    campaign.validate_config(config)
    frozen = json.loads((HERE / 'provenance/study_manifest.json').read_text())
    if scientific_config(config) != frozen['scientific_config']:
        raise RuntimeError('The scientific configuration differs.')
    if campaign.source_manifest() != frozen['source']:
        raise RuntimeError('The frozen scientific source differs.')
    import torch
    torch.set_num_threads(config['cpu_threads'])
    options = json.loads((HERE / 'parallel_options.json').read_text())
    if args.action == 'check':
        plan = parallel.build_plan(config, options)
        print(json.dumps({'units': len(plan['jobs']), 'processes': plan['process_count'],
                          'runnable': plan['runnable'], 'repetitions': plan['repetitions'],
                          'native_blocks': plan['active_training_blocks'], 'reason': plan['reason']}, indent=2))
    elif args.action == 'preflight':
        report, subject = campaign.preflight(config)
        if subject is None or report['status'] != 'restored':
            raise RuntimeError('Original preflight blocked: ' + json.dumps(report.get('error')))
        if report['subject']['subject_id'] != frozen['subject_id']:
            raise RuntimeError('The reconstructed subject identity differs.')
        print(json.dumps({'status': report['status'], 'subject_id': report['subject']['subject_id'],
                          'components': report['component_verification']['status'],
                          'production_executed': report['production_executed']}, indent=2))
    elif args.action == 'run':
        if not torch.cuda.is_available():
            raise RuntimeError('The recorded continuation uses a native GPU owner. Use a GPU runtime.')
        result = parallel.run_parallel(config, HERE / 'source', options)
        print(json.dumps({key: result.get(key) for key in ['status', 'session', 'error', 'review_error']}, indent=2))
        if result.get('status') not in {'execution_pass_finished', 'interrupted'} or result.get('review_error'):
            raise RuntimeError('The original coordinator did not finish successfully; retain its saved records.')
    else:
        analysis_config = copy.deepcopy(config)
        analysis_config['mode'] = 'analyze_only'
        result = campaign.run(analysis_config)
        print(json.dumps(result, indent=2, default=str))


if __name__ == '__main__':
    main()
