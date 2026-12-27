"""Common-pool RLMutation execution and APFD reporting."""

from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from . import tcp_mutation_repair as experiment


PACKAGE = Path(__file__).resolve().parent
_adapters = {}


def run_mutation(environment, run_id, base_seed, budget, project_root, output_root):
    """Evaluate each mutant test once and reuse its outcome for every ordering."""
    if base_seed != 5000 + int(run_id) * 10000:
        raise ValueError("RLMutation uses base seed 5000 + run_id * 10000.")
    if budget != 1500:
        raise ValueError("The recorded RLMutation protocol uses 1500 tests per run.")
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    key = (environment, str(Path(project_root).resolve()), str(output_root.resolve()))
    if key not in _adapters:
        adapter = experiment.SourceAdapter(environment, PACKAGE, project_root)
        recipe = adapter.check_recovered_specs()
        if not recipe['exact_candidate_recipe_match']:
            raise ValueError("The generated test specifications differ from the saved specifications.")
        experiment.save_json(output_root / 'candidate_recipe_checks.json', [recipe])
        experiment.save_json(output_root / 'source_manifest.json', experiment.read_json(PACKAGE / 'source_manifest.json'))
        experiment.save_json(output_root / 'environment_specs.json', {environment: adapter.base_env_spec})
        for path in [PACKAGE / 'tcp_mutation_repair.py', PACKAGE / 'source_manifest.json', *sorted((PACKAGE / 'frozen_sources').glob('*.py'))]:
            destination = output_root / 'code' / path.relative_to(PACKAGE)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists() and destination.read_bytes() != path.read_bytes():
                raise ValueError("The output directory contains a different execution source.")
            if not destination.exists():
                shutil.copyfile(path, destination)
        check = output_root / 'runtime_checks' / f'{environment}.json'
        if not check.exists():
            experiment.save_json(check, experiment.verify_runtime(adapter))
        _adapters[key] = adapter
    frame = experiment.run_setting(_adapters[key], int(run_id), int(budget), output_root)
    return frame.rename(columns={'TCP': 'tcp'}).to_dict('records')


def finish_phase2(results, environment, campaign_directory, output_directory):
    """Apply the FrozenLake goal oracle to saved end states after execution."""
    frame = results.copy()
    frame['phase'] = 'Phase2'
    frame['environment'] = 'Windy' if environment == 'StochasticWindy' else environment
    frame['oracle'] = 'recorded'
    if environment != 'FrozenLake':
        return frame
    from analysis.frameworks import normalize, apply_goal_oracle

    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / 'phase2_recorded_oracle.csv', index=False)
    normalized = normalize(frame, 'FrozenLake')
    normalized['oracle'] = 'recorded'
    corrected, _ = apply_goal_oracle(normalized, campaign_directory, None, output)
    lookup = corrected.loc[corrected.framework.eq('RLMutation')].set_index(['run', 'tcp'])
    selected = frame.framework.eq('RLMutation')
    for index, row in frame.loc[selected].iterrows():
        target = lookup.loc[(int(row.run_id), row.tcp)]
        frame.loc[index, ['APFD', 'FR', 'n_tests', 'n_failures']] = [target.apfd, target.fr, target.n, target.n_failures]
    frame.loc[selected, 'oracle'] = 'actual_final_goal'
    for column in [
        'TTF_tests', 'TTF_time', 'APFD_time', 'FailureAUC_time', 'APFDc_midpoint',
        'completion_time_AUC', 'TTF_execution_seconds', 'TTF_wall_plus_acquisition_seconds',
    ]:
        if column in frame:
            frame.loc[selected, column] = np.nan
    return frame
