# Configuration fidelity index

Every configuration retains an 18-framework scope ledger. The original-study references are in [framework_references.md](framework_references.md). These ledgers are the source-specific procedure descriptions; they should not be collapsed into one universal supported/unsupported matrix or treated as a common statistical denominator.

| Configuration | Framework ledger | Execution notebook |
|---|---|---|
| Taxi | [Taxi_framework_scope.csv](fidelity/Taxi_framework_scope.csv) | `notebooks/N01_DynaQ_Taxi.ipynb` |
| FrozenLake | [FrozenLake_framework_scope.csv](fidelity/FrozenLake_framework_scope.csv) | `notebooks/N02_DynaQ_FrozenLake.ipynb` |
| Connect4 | [Connect4_framework_scope.csv](fidelity/Connect4_framework_scope.csv) | `notebooks/N03_MuZero_Connect4.ipynb` |
| Cartpole | [Cartpole_framework_scope.csv](fidelity/Cartpole_framework_scope.csv) | `notebooks/N04_MuZero_Cartpole.ipynb` |
| LunarLander | [LunarLander_framework_scope.csv](fidelity/LunarLander_framework_scope.csv) | `notebooks/N05_MuZero_LunarLander.ipynb` |
| Crafter | [Crafter_framework_scope.csv](fidelity/Crafter_framework_scope.csv) | `notebooks/N06_DreamerV3_Crafter.ipynb` |
| Pendulum | [Pendulum_framework_scope.csv](fidelity/Pendulum_framework_scope.csv) | `notebooks/N07_PETS_Pendulum.ipynb` |

## Paths

In [configuration_fidelity.csv](configuration_fidelity.csv), `fidelity_scope` paths are relative to this index folder. The notebook, execution-support, source-manifest, saved-results and reporting-entry-point paths are relative to the repository root. Each row identifies the notebook, execution support, recorded source manifest, saved results and CSV reporting entry point. The source manifests identify the exact archived implementation. The ledger copies retain their original column names and classifications. FrozenLake's scope CSV is an exact field projection of its reviewed v2 source contract. Final saved publication CSVs are supplied separately.

## Configuration boundaries

- **Taxi:** Executed Taxi scope; paired native study tests and detached-guidance GMBT remain explicitly distinguished from original source procedures.
- **FrozenLake:** Revised slippery 8×8 subject, horizon 200 and physical cap 500. Final saved publication results are supplied; overlap remains limited by the final observed evidence.
- **Connect4:** The exact revised 64-channel checkpoint and required calibration/native-reference inputs are included under replication_inputs/Connect4. Final STARLA amendments and later CUSUM/MDPMorph qualifications remain separate.
- **Cartpole:** MCTS25 and policy-head sensitivity remain separate. Fresh native execution uses the original serial evaluator; historical parallel continuation has separate input requirements. Final matched evidence is partial.
- **LunarLander:** The exact checkpoint is verified under a reconstructed evaluation subject; original historical training provenance remains unverified. Later six-unit μPRL cap amendments stay separately identified.
- **Crafter:** The executed H250 fixed-subject profile and native-learning-disabled restrictions remain. Four exact cache metadata/configuration files are bundled under agents/dreamerv3/crafter; the verified acting.npz model is an external download. Original runtime and live preflight checks remain required.
- **Pendulum:** The deterministic PETS-style subject and fresh base route are retained. The selected corrected RLMutation continuation requires its original native assets and sealed records, including the declared MSU variant.

## Interpretation

An original procedure is the mechanism described by its study or author implementation. A task adaptation changes its subject interface, representation, population or declared operational choices. A restricted variant executes a stated subset. An unsupported procedure lacks a required implemented mechanism or subject interface in that configuration. A completed but inconclusive test is not an unsupported implementation, a negative alarm or a zero result. The configuration ledgers preserve these distinctions and their native units.

Saved analysis can be reproduced without loading every native trained asset. Fresh execution and exact historical continuation have different input requirements. The current [execution-input scope](execution_inputs.md) and missing-resource inventory carry those requirements. Older hash-pinned source inventories retain their original dates and are not current upload checklists.

Framework-generated failures, native decisions, model-fault exposure, learned search scores, formal property cases and independent training blocks remain separate observations. Identical framework names or repetition numbers do not create common units or pairing across configurations.
