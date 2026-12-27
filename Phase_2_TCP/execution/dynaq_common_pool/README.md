# Dyna-Q RLMutation

This directory contains the RLMutation execution code used by notebooks 01–04 for Taxi, FrozenLake, FourRooms and Stochastic Windy. Each repetition evaluates 1,500 mutant tests. The eight prioritisation methods use the same test outcomes.

## Files

- `tcp_mutation_repair.py`: candidate generation, profiling, mutant execution, ordering and metrics.
- `notebook_api.py`: notebook entry points and FrozenLake goal reporting.
- `frozen_sources/`: environment, mutation and prioritisation functions.
- `inputs/`: Q-tables and run-0 candidate specifications.
- `source_manifest.json`: source, checkpoint and specification checksums.
- `test_repair.py`: metric, pairing, ordering and resume checks using synthetic fixtures.

## Execution

From the repository root, install the requirements in the notebook environment:

```sh
python -m pip install -r Phase_2_TCP/execution/dynaq_common_pool/requirements.txt
```

Open the corresponding notebook and set `RUN_EXPERIMENTS = True` to execute its experiments. Outputs are written below that notebook's results directory. RLMutation records are stored in `common_pool/<environment>/run_<number>/`.

The runner checks the source files, checkpoint and candidate specifications before execution. To resume an interrupted run, use the same output directory and configuration, then execute the notebook again. Completed target records are reused. The Q-table remains fixed, and each candidate uses an isolated mutation RNG stream.

## Measurements

Each ordering has a saved CSV. `target_outcomes.jsonl` contains the outcome and duration of each mutant test. `clean_profiles.jsonl` contains the profiling observations. ValueReturnGap uses a separate, unmutated episode return; its profiling cost is recorded. Margin ranks the gap between the two largest Q-values.

FrozenLake APFD and failure rate use the saved final goal state. The recorded reward-based oracle and its timing measurements are saved separately. The actual-goal reporting table leaves oracle-dependent timing values undefined.

The candidate count is fixed at 1,500, with ten repetitions per configuration. The statistical unit is the repetition. The outcome unit is a failing episode.
