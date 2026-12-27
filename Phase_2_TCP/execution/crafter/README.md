# Crafter execution

`08_TCP_Dreamer_Crafter.ipynb` runs the Crafter experiment with a frozen DreamerV3
agent. `worker.py` contains pool generation, prioritisation, evaluation, and
run-level statistics. The other Python files load the model, export its action
probabilities, check execution, and save results.

## Requirements

Use Linux with an NVIDIA A100-SXM4 40GB GPU and Git. The notebook creates an
isolated Python environment. Python 3.10–3.12 is supported by the setup; a local
Python 3.12 installation is prepared when the host version is outside that range.
Package versions are listed in `run_probability_diagnostic.py`. The DreamerV3
source is pinned to commit
`b65cf81a6fb13625af8722127459283f899a35d9` from
[danijar/dreamerv3](https://github.com/danijar/dreamerv3).

## Checkpoint download

Download [crafter_full_complete.zip](https://zenodo.org/records/18596385/files/crafter_full_complete.zip?download=1) from [Zenodo](https://zenodo.org/records/18596385).

| File | Bytes | Zenodo MD5 |
| --- | ---: | --- |
| `crafter_full_complete.zip` | 35,775,519,463 | `8069b96af15bd877cc052c7a15854581` |

Set `project_root` to the directory containing this bundle:

```text
agents/dreamerv3/crafter/crafter_full_complete.zip
```

The bundle must contain these two members:

| Member | Size | SHA-256 |
|---|---:|---|
| `crafter_full/config.yaml` | 4,385 bytes | `2bc5b2422bda98a783c57a67873fe936fc189bb6ac8533dc8056841bbafaa040` |
| `crafter_full/ckpt/20260214T194058F926616/agent.pkl` | 2,043,002,432 bytes | `1ac4920b838584f4827a4b622a19e21afeb03c0886ed41a986f8b0e809d40d2b` |

The loader extracts the two selected members from the downloaded bundle and
checks their sizes and SHA-256 hashes. It also checks parameter names, shapes,
dtypes and values.

## Execution

Open `08_TCP_Dreamer_Crafter.ipynb` from the repository checkout. Set
`project_root`, `work_dir`, and `results_dir`, then set `run_full = True` and run
the cells in order. In Colab, mount Drive before setting paths and use a persistent
output directory.

The notebook first installs the runtime and checks recurrent action updates.
The worker then checks the restored policy and seeded environment before running
both phases. Resume with the same output directory, settings, code, and GPU type.
The worker verifies the stored files and completes the remaining observations.

## Settings

| Setting | Value |
|---|---|
| Repetitions | 10, with run IDs 0–9 |
| Base seed | `5000 + 10000 * run_id` |
| Requested pool size | 1,500 |
| Signal probe | At most 8 steps from the same environment seed |
| Target horizon | At most 500 steps |
| Random-action probability | 0.25 |
| Save interval | 25 records |
| Oracle mode | `source_notebook_p30` |

`generate_pool` calibrates the failure threshold to the 30th percentile of the
returns in that generated pool. A return strictly below the threshold is a
failure. Framework generators that do not call `generate_pool` use the current
threshold. Execution order is therefore part of the procedure: Phase 1 runs
first; each Phase 2 run processes Indago, STARLA, QD, RLMutation, MDPFuzz, and NR-RL
in that order. Thresholds are saved with the selected pools and result rows.
The 50-, 100-, and 200-step stalling rules are in `worker.py`.

Prioritisation methods are FIFO, Random, Entropy, Margin, Confidence, LatentNorm,
DeltaZ, LatentNovelty, Steps, PartialReturn, EarlyReward, RewardVar, and
Hybrid_DeltaZ_RewardVar. Policy and trajectory scores are calculated from the
short probe. The target outcomes are shared by all orderings within a run.

The framework names identify the study adapters in `worker.py`. They operate
on seeds and episode records. RLMutation perturbs input seeds. NR-RL uses the
0.25 random-action probability. STARLA uses its actual archive size, which can
be smaller than 1,500. Indago fits a random forest on a labelled candidate pool;
its feature list is specified in `generate_tests_indago`.

## Output

Run-level measurements are saved in `tables/phase1_results.csv` and
`tables/phase2_results.csv`. The `raw` directory contains selected episode records,
probability traces, prioritisation orders, and resumable journals for each
phase, framework, and run. A compact ZIP contains the selected records, traces,
tables, and logs; the journals remain in the output directory.

APFD is calculated over the actual selected pool. A pool without failures has
an undefined APFD. `TCP_time` measures ordering time, and `Shared_probe_time`
records the common signal-extraction cost. Target execution times and partial
resume timings are recorded separately.

The statistics CSVs use paired run-level APFD differences, two-sided exact
sign-flip tests, 10,000 paired bootstrap resamples, and pointwise percentile
intervals. Holm adjustment is applied within each phase and framework for each
reference method. FIFO comparisons, Random sensitivity comparisons, and broader
adjustment families have separate columns. `10_TCP_Aggregation.ipynb` analyses
the saved study records.
