# Research Artifacts for Testing Model-Based Reinforcement Learning Systems

This repository contains code, notebooks, saved results and supplementary material for two studies:

1. **Are Current RL Testing Frameworks Suitable for Model-Based RL? An Empirical Applicability Study.** This study examines RL testing frameworks across seven MBRL agent–environment configurations.
2. **Architecture-Aware Test Case Prioritization for Testing Model-Based Reinforcement Learning Systems.** This study evaluates prioritization signals for Dyna-Q, MuZero, DreamerV3 and PETS.

## Contents

| Path | Contents |
| --- | --- |
| [notebooks/](notebooks/) | Applicability study: seven experiment notebooks and an aggregation notebook |
| `notebooks/support/` | Experiment implementations, analysis code and dependency files for the applicability study |
| [results/](results/) | Applicability study: saved observations and CSV analysis inputs |
| `replication_inputs/` | Test inputs and execution records used by the applicability notebooks |
| [supplementary/](supplementary/README.md) | Applicability study: Online Resources 1 and 2 |
| [Phase_2_TCP/](Phase_2_TCP/README.md) | TCP study: experiment notebooks, aggregation, data and supplementary material |
| [agents/](agents/) | Trained agents and model configurations |

## Applicability study

| Notebook | Configuration |
| --- | --- |
| [N01_DynaQ_Taxi.ipynb](notebooks/N01_DynaQ_Taxi.ipynb) | Dyna-Q–Taxi |
| [N02_DynaQ_FrozenLake.ipynb](notebooks/N02_DynaQ_FrozenLake.ipynb) | Dyna-Q–FrozenLake, slippery 8×8 |
| [N03_MuZero_Connect4.ipynb](notebooks/N03_MuZero_Connect4.ipynb) | MuZero–Connect4, 64-channel checkpoint |
| [N04_MuZero_Cartpole.ipynb](notebooks/N04_MuZero_Cartpole.ipynb) | MuZero–CartPole |
| [N05_MuZero_LunarLander.ipynb](notebooks/N05_MuZero_LunarLander.ipynb) | MuZero–LunarLander |
| [N06_DreamerV3_Crafter.ipynb](notebooks/N06_DreamerV3_Crafter.ipynb) | DreamerV3–Crafter, 250-action horizon |
| [N07_PETS_Pendulum.ipynb](notebooks/N07_PETS_Pendulum.ipynb) | PETS–Pendulum |
| [N08_Aggregation.ipynb](notebooks/N08_Aggregation.ipynb) | Tables, figures and statistical analysis |

Each experiment notebook uses the source and input files in the repository. Model paths and runtime requirements are listed in [execution_inputs.md](notebooks/support/replication/execution_inputs.md).

N08 reads the saved CSV files. Its analysis environment uses Python 3.12.16. From the repository root, in Linux or Colab:

```bash
python -m venv .analysis_env
.analysis_env/bin/python -m pip install -r notebooks/support/aggregation/requirements.txt
.analysis_env/bin/python notebooks/support/aggregation/run.py check --repo .
.analysis_env/bin/python notebooks/support/aggregation/run.py run --repo . --output analysis/emse
```

The [table source map](notebooks/support/replication/final_table_sources.csv) lists the data and calculation route for each table. The [analysis notes](notebooks/support/replication/final_analysis_limits.md) describe analysis units, denominators and statistical comparisons.

## TCP study

[Phase_2_TCP/README.md](Phase_2_TCP/README.md) lists the TCP notebooks, saved data, analysis commands and requirements. Phase 1 evaluates prioritization on random test pools. Phase 2 evaluates prioritization within six test-generation frameworks.

The applicability study and TCP study have separate data and analysis directories. Agent files are under `agents/`; each notebook specifies its model and environment configuration.

## Trained models

| Model input | Location |
| --- | --- |
| Dyna-Q agents | [agents/dynaq/](agents/dynaq/) |
| MuZero agents | [agents/muzero/](agents/muzero/) |
| MuZero–LunarLander checkpoint | [model.checkpoint.zip](agents/muzero/lunalander/model.checkpoint.zip) |
| DreamerV3–Crafter checkpoint bundle | [crafter_full_complete.zip on Zenodo](https://zenodo.org/records/18596385) |
| DreamerV3–Crafter acting cache for the applicability study | [acting.npz on Drive](https://drive.google.com/file/d/1AIi_5DL8i9Ul652xbJh9lY9hc0CK4EEB/view?usp=sharing) |
| PETS–Pendulum agent | [agents/pets/pendulum/pets_pendulum_base/](agents/pets/pendulum/pets_pendulum_base/) |

For TCP Crafter execution, download `crafter_full_complete.zip` and place it at `agents/dreamerv3/crafter/crafter_full_complete.zip`. The bundle is approximately 35.8 GB. [Crafter execution](Phase_2_TCP/execution/crafter/README.md) lists its configuration, checkpoint and runtime requirements. The applicability study's acting-cache path is listed in [execution_inputs.md](notebooks/support/replication/execution_inputs.md).

The LunarLander `model.checkpoint.zip` is a native PyTorch checkpoint. Pass the file directly to the loader. The directory name is `lunalander`, as shown in the linked path.

## References

- [Citation](CITATION.md)
- [Framework references](notebooks/support/replication/framework_references.md)
- [Framework implementations and adaptations](notebooks/support/replication/fidelity_index.md)
- [File and analysis checks](VERIFICATION.md)
