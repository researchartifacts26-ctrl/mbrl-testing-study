# TCP methods and data

## Data

`analysis/input_manifest.json` specifies the input files, checksums, run identifiers, methods and analysis settings. `data/observations/provenance.csv` identifies the saved records. Each per-run CSV contains one observation per configuration, phase, framework, run and prioritisation method.

Phase 1 includes nine configurations. Phase 2 includes Taxi, FrozenLake, FourRooms, Stochastic Windy, Connect4, CartPole, Crafter and Pendulum. LunarLander has Phase 1 only. Pendulum Phase 2 uses run IDs 0–6; the other settings use 0–9.

The available ordered-outcome files and LunarLander pools are included under `data/observations/`. The per-run measurements are the statistical inputs. Ordered outcomes support independent checks where those records are available.

## Metrics

Failure rate is the number of failing tests divided by the actual pool size. For a pool of n tests and m failures, APFD is `1 − sum(failure positions)/(n*m) + 1/(2*n)`, using one-based positions. APFD is undefined when no failures occur. Time to first failure is also undefined for a failure-free pool.

Each configuration uses its specified oracle. Within a run, all orderings use the same outcomes. The independent statistical unit is the run and its test pool. Episodes within a pool are not treated as independent repetitions.

## Paired comparisons

APFD is the inferential outcome. Tables S1–S7 contain method means, sample standard deviations, mean differences from FIFO, pointwise 95% paired bootstrap intervals, Holm-adjusted p-values and matched-pairs rank-biserial effect sizes.

The primary test is a two-sided paired sign-flip test of the mean APFD difference. The analysis enumerates all sign assignments for the observed seven- and ten-run settings. Bootstrap intervals use 10,000 paired resamples. Zero differences and tied ranks follow the numerical settings specified for each input in the manifest. Connect4 uses the saved bootstrap seed 2026; Crafter uses its own deterministic comparison keys.

Holm adjustment includes all evaluated non-FIFO methods within a configuration, phase and framework, including methods omitted from a displayed table. Comparisons with Random form a separate sensitivity family. Table S10 uses all unordered method pairs, with a separate Holm family within each configuration and framework.

Run identifiers are matched before testing. Duplicate observations, inconsistent seeds, incomplete method sets and inconsistent within-pool failure rates cause a validation error. Unusable comparisons have an explicit status and missing statistics. A nonsignificant comparison does not establish equivalence.

## Framework analysis

For each framework and configuration, the calculation selects the largest mean APFD gain over FIFO among the evaluated orderings. It then averages those gains with equal weight across the eight Phase 2 configurations. This is the calculation for Table S8 and the framework figures.

The framework test uses joint sign flips at the run-ID block level. For each sign assignment, it recalculates the method means and selects the best ordering again. It averages the eight configuration gains and uses a one-sided upper-tail test. Holm adjustment covers the six frameworks. The standard-deviation bars in the framework figure describe variation across configurations.

Table S9 groups the named signals from the supplement. Its numeric output reports the observed APFD range, best method, FIFO mean and corresponding paired comparison for each group. The groups do not introduce an additional statistical test.

## Dyna-Q mutation outcomes

The four Dyna-Q RLMutation configurations use the common-pool records in `data/common_pool/`. Each configuration contains 1,500 tests per run, ten runs and eight orderings. The Q-table, pool and target outcomes are shared across orderings within each run.

FrozenLake success is determined by whether the saved final base state is the goal, including a test that starts at the goal. The analysis checks that every ordering contains the same 1,500 target identifiers before calculating APFD and failure rate. The recorded reward-based outcomes are kept in the input records. Timing values tied to that oracle are not assigned to the goal-state results.

## Timing

Runtime, time to first failure, time-based APFD and signal-acquisition costs are descriptive. `TCP_time` covers the operations timed by the corresponding execution code. For the Phase 1 FrozenLake, FourRooms and Windy ValueReturnGap methods, this includes the separate greedy scoring rollout, gap calculation and sorting; these components were not timed individually. Taxi ValueReturnGap uses the stored target-episode return.

Crafter reports common probe cost separately from ranking cost. Its requested pool size is 1,500, but the actual selected pool controls the denominator. The target oracle and threshold are stored with the records.

The archived Pendulum Phase 2 cached-order calculation writes zero to `TCP_time` and `Per_test_overhead` without measuring those operations. The analysis marks these two fields unavailable for those records. Missing or inconclusive measurements are not imputed as zero.

## Execution inputs

The notebooks specify their environments, model paths and execution settings. Dyna-Q uses the Q-tables supplied under `../agents/dynaq/`. MuZero Connect4 uses the 96-channel component files. The CartPole checkpoint is the PyTorch file named `model.checkpoint.zip`; it is loaded directly. LunarLander loads `../agents/muzero/lunalander/model.checkpoint.zip` directly as a PyTorch checkpoint; its notebook also requires the MuZero-General source directory. Crafter uses [crafter_full_complete.zip on Zenodo](https://zenodo.org/records/18596385). Its archive layout and runtime are specified in [execution/crafter/README.md](execution/crafter/README.md). PETS uses `../agents/pets/pendulum/pets_pendulum_base/`.

Analysis of the saved CSV files uses `analysis/requirements.txt`. Full experiment execution uses the configuration-specific dependencies and trained assets listed in the notebooks.
