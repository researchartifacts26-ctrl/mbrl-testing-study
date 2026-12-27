# Research Artifacts for Testing Model-Based Reinforcement Learning Systems

This repository contains code, notebooks, saved results and supplementary material for two studies:

1. **Are Current RL Testing Frameworks Suitable for Model-Based RL? An Empirical Applicability Study.** This study examines RL testing frameworks across seven MBRL agent–environment configurations.
2. **Architecture-Aware Test Case Prioritization for Testing Model-Based Reinforcement Learning Systems.** This study evaluates prioritization signals for Dyna-Q, MuZero, DreamerV3 and PETS.

## Study files

| Resource | Applicability study | TCP study |
| --- | --- | --- |
| Notebooks | [Experiment notebooks](notebooks/) · [Aggregation](notebooks/N08_Aggregation.ipynb) | [Notebook list](Phase_2_TCP/README.md#notebooks) · [Aggregation](Phase_2_TCP/10_TCP_Aggregation.ipynb) |
| Experiment code | [Source and support files](notebooks/support/) | [Execution code](Phase_2_TCP/execution/) and the [experiment notebooks](Phase_2_TCP/README.md#notebooks) |
| Analysis code | [Analysis](notebooks/support/aggregation/) | [Analysis](Phase_2_TCP/analysis/) |
| Saved data | [CSV records](results/) · [Execution inputs](replication_inputs/) | [Observations](Phase_2_TCP/data/observations/) · [Common-pool records](Phase_2_TCP/data/common_pool/) |
| Tables and figures | [N08](notebooks/N08_Aggregation.ipynb) writes the analysis outputs | [Tables and figures](Phase_2_TCP/results/analysis/) |
| Supplementary material | [Online Resource 1](supplementary/Online_Resource_1_Experimental_Settings.pdf) · [Online Resource 2](supplementary/Online_Resource_2_Detailed_Results.pdf) | [TCP supplementary material](Phase_2_TCP/supplementary/TCP_SupplementaryMaterial.pdf) |

Trained models and their download links are listed [below](#trained-models).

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

The notebooks use the accompanying source and input files. [Execution inputs](notebooks/support/replication/execution_inputs.md) lists model paths, external inputs and runtime requirements.

N08 calculates tables and figures from the saved CSV files. Use Python 3.12.16 and the packages in `notebooks/support/aggregation/requirements.txt`. From the repository root, in Linux or Colab:

```bash
python -m venv .analysis_env
.analysis_env/bin/python -m pip install -r notebooks/support/aggregation/requirements.txt
.analysis_env/bin/python notebooks/support/aggregation/run.py check --repo .
.analysis_env/bin/python notebooks/support/aggregation/run.py run --repo . --output analysis/emse
```

Use a new output folder for each analysis run. The [table source map](notebooks/support/replication/final_table_sources.csv) lists the data and calculation for each table. The [analysis notes](notebooks/support/replication/final_analysis_limits.md) explain units, denominators and statistical comparisons.

## TCP study

[TCP instructions](Phase_2_TCP/README.md) list the notebooks, analysis commands and experiment requirements. Phase 1 evaluates prioritization on random test pools. Phase 2 evaluates prioritization within six test-generation frameworks. [METHODS.md](Phase_2_TCP/METHODS.md) describes metrics, pairing and statistical comparisons.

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
