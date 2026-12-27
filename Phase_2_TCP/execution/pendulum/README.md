# Pendulum execution

`phase1.py` contains the random-pool experiment. `phase2.py` contains the six
framework adapters. Run them through `09_TCP_PETS_PENDULUM.ipynb`.

## Inputs

The model bundle is in `agents/pets/pendulum/pets_pendulum_base`. The execution
loads `config.json` and `checkpoint/ensemble.pt`. The configuration specifies
five dynamics models, hidden dimension 128, a 20-step CEM horizon, population
400, elite fraction 0.2, four iterations, and initial standard deviation 1.0.
Pendulum episodes have a 200-step horizon.

Full execution requires PyTorch, Gymnasium, NumPy, pandas, SciPy, scikit-learn,
and tqdm. The controller uses CUDA when available and otherwise uses the CPU.
The stored execution sources do not specify a complete package-version lock.

## Settings

| Setting | Phase 1 | Phase 2 |
|---|---|---|
| Pool | Random seeds | Framework-generated |
| Pool size | 500 | 1,500 per framework |
| Planned runs | 10 | 10 |
| Saved complete runs | 0–9 | 0–6 |
| Base seed | `5000 + 10000 * run_id` | `5000 + 10000 * run_id` |
| Failure oracle | Total reward ≤ −350 | Total reward ≤ −350 |
| Prioritisation methods | 7 | 4 |

Phase 1 evaluates FIFO, Random, EnsembleVariance, CEMEntropy, ModelError,
RewardAnomaly, and StateNovelty. Phase 2 evaluates FIFO, Random,
EnsembleVariance, and CEMEntropy. Its framework adapters are Indago, STARLA,
QD-Testing, RLMutation, MDPFuzz, and NR-RL.

The two phases use separate scoring procedures. In Phase 1, EnsembleVariance
measures disagreement over the predicted trajectory, and CEMEntropy averages
over the planner horizon. ModelError and RewardAnomaly use one real environment
transition. StateNovelty is the norm of the initial observation. In Phase 2,
EnsembleVariance measures one-step ensemble disagreement for the selected
action, and CEMEntropy uses the distribution of the first action.

Each run generates a pool, attaches its scores, executes each test once, and
applies all prioritisation methods to the same stored outcomes. The framework
names refer to the adapters in `phase2.py`.

## Run and analyse

With `RUN_EXPERIMENTS = False`, the notebook reads the saved CSVs and calculates
the statistical results. The statistical unit is a run. Phase 2 comparisons use
seven paired observations per framework, including every recorded method in
the corresponding comparison family.

To execute the experiments, set `RUN_EXPERIMENTS = True` and choose empty
directories under `OUTPUT`. Each execution saves episode-level CSVs and
`raw/results_all_runs.csv`. A new execution runs ten repetitions. Statistical
tables are written under `ANALYSIS_OUTPUT`.

Ordering-time zeros in the saved Phase 2 table can come from the cached-result
branch, which calls `compute_metrics` with `tcp_time=0.0`. They are not evidence
of measured zero cost. Generation times are also unavailable for cached pools.
The APFD analysis uses the recorded outcomes and does not depend on these costs.

## Source

The execution code comes from `copy_of_n08_tcp_pets_pendulum.py` for Phase 1
and `n08_tcp_pets_pendulum (2)(1).py` for Phase 2. Their model, planner, scoring,
framework, oracle, seed, and metric procedures are separate. The notebook uses
`analysis/statistics.py` for the paired statistical analysis.
