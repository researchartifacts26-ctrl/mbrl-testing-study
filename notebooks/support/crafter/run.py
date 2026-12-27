"""Public commands for the frozen H250 source."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import runpy
import sys

HERE = Path(__file__).resolve().parent


def verify_files():
    pins = json.loads((HERE / 'source_manifest.json').read_text())
    for name, pin in pins['files'].items():
        path = HERE / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != pin['sha256']:
            raise RuntimeError('Source differs: ' + name)
    return pins


def verify_subject(study, frozen):
    path = study / 'metadata/study_manifest.json'
    if not path.is_file():
        raise RuntimeError('Run the original preflight before production.')
    actual = json.loads(path.read_text())
    if actual != frozen:
        raise RuntimeError('The verified source, configuration or subject differs from the saved H250 study.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['check', 'preflight', 'run', 'analyze'])
    parser.add_argument('--options', type=Path, required=True)
    args = parser.parse_args()
    pins = verify_files()
    sys.path.insert(0, str(HERE / 'source'))
    import run_overnight_v2
    run_overnight_v2.verify_package()
    from crafter_revision.config import overnight_settings, scientific_config, paths
    from crafter_revision.campaign import package_source_id
    from crafter_revision.planning import jobs
    from crafter_revision.util import digest
    frozen = json.loads((HERE / 'provenance/study_manifest.json').read_text())
    options = json.loads(args.options.read_text())
    route = options.get('subject_route', 'acting_cache')
    if route not in {'acting_cache', 'archive'}:
        raise RuntimeError('Choose the acting_cache or archive subject route.')
    config = overnight_settings(**options['overrides'])
    if scientific_config(config) != frozen['definition']['scientific_configuration']:
        raise RuntimeError('The scientific configuration differs from H250.')
    if package_source_id() != frozen['definition']['source_id']:
        raise RuntimeError('The scientific source identity differs.')
    if digest(frozen['definition']) != frozen['identity']:
        raise RuntimeError('The frozen study manifest identity differs.')
    if config['native_learning']['allow_new_learning']:
        raise RuntimeError('New native learning is disabled in the executed H250 profile.')
    study = paths(config)['task']
    if args.action == 'check':
        plan = jobs(config, frozen['definition']['subject'])
        print(json.dumps({'source_id': pins['source_id'], 'planned_jobs': len(plan),
                          'scientific_config_id': digest(scientific_config(config)),
                          'policy_horizon': config['episode']['max_steps'],
                          'subject_loaded': False, 'production_executed': False}, indent=2))
        return
    if args.action == 'run':
        verify_subject(study, frozen)
    options['mode'] = {'preflight': 'preflight', 'run': 'continue_campaign',
                       'analyze': 'analyze_only'}[args.action]
    option_path = args.options.with_name('launch_' + args.action + '.json')
    option_path.write_text(json.dumps(options, indent=2) + '\n')
    package_root = HERE / 'source'
    if route == 'acting_cache' and args.action != 'analyze':
        package_root = HERE / 'runtime/cache_route'
    runpy.run_path(str(HERE / 'runtime/continuation_launcher.py'), init_globals={
        'sys': sys, 'os': os, 'json': json, 'package_root': package_root,
        'options_path': option_path, 'MODE': options['mode'], 'OUTPUT_DIR': study,
        'ENABLE_RESOURCE_TELEMETRY': True, 'RESOURCE_SAMPLE_SECONDS': 60,
        'WORKER_INDEX': config['execution']['worker_index'],
    })
    if args.action == 'preflight':
        verify_subject(study, frozen)
        print('The original preflight restored the recorded H250 subject and study identity.')


if __name__ == '__main__':
    main()
