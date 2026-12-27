# Configuration fidelity index

Each configuration has a scope table covering the 18 testing frameworks. The [framework references](framework_references.md) identify the studies and implementation sources. Scope tables describe the procedures for each configuration; their units and denominators differ.

| Configuration | Framework scope | Notebook |
| --- | --- | --- |
| Taxi | [Taxi_framework_scope.csv](fidelity/Taxi_framework_scope.csv) | [N01](../../N01_DynaQ_Taxi.ipynb) |
| FrozenLake | [FrozenLake_framework_scope.csv](fidelity/FrozenLake_framework_scope.csv) | [N02](../../N02_DynaQ_FrozenLake.ipynb) |
| Connect4 | [Connect4_framework_scope.csv](fidelity/Connect4_framework_scope.csv) | [N03](../../N03_MuZero_Connect4.ipynb) |
| CartPole | [Cartpole_framework_scope.csv](fidelity/Cartpole_framework_scope.csv) | [N04](../../N04_MuZero_Cartpole.ipynb) |
| LunarLander | [LunarLander_framework_scope.csv](fidelity/LunarLander_framework_scope.csv) | [N05](../../N05_MuZero_LunarLander.ipynb) |
| Crafter | [Crafter_framework_scope.csv](fidelity/Crafter_framework_scope.csv) | [N06](../../N06_DreamerV3_Crafter.ipynb) |
| Pendulum | [Pendulum_framework_scope.csv](fidelity/Pendulum_framework_scope.csv) | [N07](../../N07_PETS_Pendulum.ipynb) |

## Paths

[configuration_fidelity.csv](configuration_fidelity.csv) identifies each notebook, execution support directory, source manifest, saved results and analysis entry point. Its `fidelity_scope` paths are relative to this directory. Other paths are relative to the repository root. Source manifests identify the implementation files. The scope tables use the source contracts' column names and classifications; FrozenLake's table contains the selected fields from its v2 source contract.

## Configuration scope

- **Taxi:** Paired native study tests and detached-guidance GMBT have their own procedure descriptions.
- **FrozenLake:** Slippery 8×8 environment, horizon 200 and physical cap 500. Input overlap can be calculated only where the saved counts identify it.
- **Connect4:** The 64-channel checkpoint, STARLA calibration corpora and native reference inputs are in `replication_inputs/Connect4`. STARLA's selected cohort and the CUSUM/MDPMorph qualifications are specified separately.
- **CartPole:** MCTS25 and policy-head sensitivity are separate controller profiles. The notebook uses the serial native evaluator. Resuming parallel native evaluation requires its execution records. Matched-case evidence is partial.
- **LunarLander:** The checkpoint is verified within a reconstructed evaluation subject. Its training provenance is unverified. The separate six-unit μPRL allowance has its own cap and input requirements.
- **Crafter:** H250 fixed-subject profile with native learning disabled. Four cache metadata/configuration files are under `agents/dreamerv3/crafter`; `acting.npz` is an external download. Execution requires the specified runtime and live preflight checks.
- **Pendulum:** Deterministic PETS-style subject. The RLMutation continuation requires native assets, sealed records and the declared MSU variant. The base wrapper excludes RLMutation.

## Procedure labels

An original procedure follows the mechanism described by its study or author implementation. A task adaptation changes its subject interface, representation, population or operational choices. A restricted variant implements a stated subset. An unsupported procedure lacks a required mechanism or subject interface. A completed but inconclusive test is a separate outcome; it is not a negative alarm or a measured zero.

The [execution-input instructions](execution_inputs.md) distinguish inputs for experiment execution, exact continuation and saved-CSV analysis. Dated dependency inventories describe availability at their recorded dates.

Framework-generated failures, native decisions, model-fault exposure, learned search scores, formal property cases and independent training blocks are separate observations. Matching framework names or repetition numbers alone do not establish common units or statistical pairing across configurations.
