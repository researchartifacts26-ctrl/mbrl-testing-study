# Are Current RL Testing Frameworks Suitable for Model-Based RL? An Empirical Applicability Study

Replication package for the revised Empirical Software Engineering manuscript by Amal Sunba, Jameleddine Hassine and Moataz Ahmed.

**Review version: 26 December 2026.** This directory consolidates the seven revised experiment implementations, saved CSV records, eight notebooks, existing trained-agent files and final author-provided Online Resources 1 and 2. The manuscript PDF was used to identify the required outputs and is not included. The exact Crafter acting cache is available through the verified download linked below.

Complete numerical alignment with the final statistical outputs remains unresolved for the intervals listed in [VERIFICATION.md](VERIFICATION.md). N08 calculates the supported outputs and reports remaining differences and unavailable outputs explicitly. Selected historical experiment routes have additional execution-input requirements; these do not block the saved-CSV analysis. This review copy has not been published to the [existing repository](https://github.com/researchartifacts26-ctrl/mbrl-testing-study).

## Files

| Path | Contents |
|---|---|
| `notebooks/N01_DynaQ_Taxi.ipynb` | Revised Dyna-Q–Taxi experiment |
| `notebooks/N02_DynaQ_FrozenLake.ipynb` | Revised slippery 8×8 FrozenLake experiment |
| `notebooks/N03_MuZero_Connect4.ipynb` | Revised 64-channel MuZero–Connect4 experiment and corrected STARLA procedure |
| `notebooks/N04_MuZero_Cartpole.ipynb` | CartPole policy-head and MCTS-25 profiles |
| `notebooks/N05_MuZero_LunarLander.ipynb` | Recorded LunarLander implementation and retained native procedures |
| `notebooks/N06_DreamerV3_Crafter.ipynb` | Crafter experiment with 250 policy actions after handover |
| `notebooks/N07_PETS_Pendulum.ipynb` | Pendulum experiment and separately guarded native continuation |
| `notebooks/N08_Aggregation.ipynb` | Saved-data analysis, statistical tests, tables and manuscript figures |
| `notebooks/support/` | Scientific source, dependencies, CSV readers, reporting code, references and provenance |
| `results/<configuration>/` | Saved observations and schemas for the seven configurations |
| `results/Combined/` | Compact final-publication repetition vectors and figure input/reference CSVs |
| `replication_inputs/` | Exact Connect4 inputs and selected verified Pendulum/LunarLander historical native inputs, with original-path manifests |
| `supplementary/` | Final Online Resources 1 and 2; the existing separate TCP supplement is retained |
| `agents/` | Existing trained-agent files, preserved from the repository, and verified Crafter metadata |
| `Phase_2_TCP/`, `data/`, `envs/` | Existing separate-study files, retained unchanged |

The eight notebooks under `notebooks/` are the revised EMSE entry points. The old `Phase_1_MBRL_Testing/` notebooks and their sample result files are superseded by these notebooks and saved CSVs. The separate TCP study is retained unchanged and is outside this EMSE verification.

Keep the complete directory tree. The notebooks use companion source files and do not embed the experimental datasets. In Colab, mount or upload the complete tree and set the working directory to `mbrl-testing-study` before running a notebook.

## Reproduce the saved analysis

Start with **N08_Aggregation.ipynb**. It reads the supplied CSVs and does not require trained agents, environment simulation, native learning, a GPU or the original Drive folders. It writes to a new output directory and leaves the saved observations unchanged.

Use Python 3.12.16. The analysis dependencies are pinned in `notebooks/support/aggregation/requirements.txt`; the notebook installs them in a private `.analysis_env` environment. The same workflow can be run from a Linux terminal at the repository root:

```bash
python -m venv .analysis_env
.analysis_env/bin/python -m pip install -r notebooks/support/aggregation/requirements.txt
.analysis_env/bin/python notebooks/support/aggregation/run.py check --repo .
.analysis_env/bin/python notebooks/support/aggregation/run.py run --repo . --output analysis/reproduction
```

Use a new output folder for each calculation. Outputs include per-configuration tables, statistical results, figures, native outcomes and input-overlap calculations. `outputs.csv` lists generated files; `RQ_OUTPUTS.md` maps them to the seven research questions. `run_manifest.json` and the route receipts record the calculation scope and comparison results.

The manuscript's empirical figures are **Figures 3–7**. Figures 1–2 are study-design diagrams. The current route generates Figures 3–7 from saved observations. Figure 3 recalculates all 42 means and 37 applicable confidence-interval pairs. The original LunarLander and Crafter interval functions are called with the settings documented in final Online Resource 1. FrozenLake Table R82 and the five added Connect4 frameworks in R107 also reproduce their final intervals with the documented settings. Other supplementary interval differences remain explicit in the final table audit.

Stored publication reference tables and hashes are comparison targets. Their interval endpoints are not copied into calculated Figure 3 fields. Missing procedures are not replaced by a newly chosen estimator, seed or zero. `run_manifest.json` distinguishes completed program execution from incomplete scientific reproduction.

## Research questions

| RQ | Analysis |
|---|---|
| RQ1 | Common task failure exposure, separate native outcomes and applicable comparisons |
| RQ2 | First failure, physical-test budgets, censoring and eligible timing |
| RQ3 | Variation across configurations and descriptive positions at 300 tests |
| RQ4 | Recorded testing, setup, fitting, training and timing coverage |
| RQ5 | Repetition-level common and native variation |
| RQ6 | Observable task-failure types and separately reported symptoms |
| RQ7 | MBRL-specific fault effects, matched task outcomes, native references and input selection |

The calculations retain the original analysis units, denominators, test families, interval rules and multiplicity corrections. Tester repetitions, native learning blocks, formal-property units and matched cases have separate meanings. A shared repetition number does not establish pairing. No pooled cross-configuration statistical test is added.

FrozenLake input overlap uses the saved distinct-state counts and the 53-state domain. Exact intersections are reported only where that evidence establishes them. Its available matched outcomes have one repetition per framework/condition. CartPole retains the unresolved QD-Testing dynamics-action-swap group, whose mean rate and interval remain unavailable. These are reported evidence limits, not values to fill with zero.

## Run the experiments

N01–N07 run the original revised implementations. They include substantial computation and, where required by the recorded procedure, native learning. They are separate from the CSV-only analysis.

This consolidated directory includes the existing tracked agent files from repository commit `2dd72d9f841dec46299aaf9c41742ce9e2aa35b4`. The large Crafter acting cache is an external download. Run each notebook's source, environment and input checks before its execution cells. New records are saved to separate output directories.

| Configuration | Input and execution scope |
|---|---|
| Taxi | The recorded public Q table is used. Native training and tester repetitions retain separate units. |
| FrozenLake | The revised 8×8 complete learner states are included in the original source archive. The old public 4×4 model is not the revised subject. |
| Connect4 | The revised 64-channel checkpoint, five STARLA corpora and required native preparation inputs are included. A helper verifies hashes and binds the original paths. |
| Cartpole | The recorded public checkpoint is used. Policy-head and MCTS-25 profiles remain separate. Historical continuation files are not required by N08 or the fresh main route. |
| LunarLander | The recorded public checkpoint, deterministic environment and reward division by three are retained. Its five pinned amendment binaries and all eighteen original baseline files are included. The six historical event stores remain external; complete payload verification is required only for exact historical replay. |
| Crafter | Four original cache metadata/configuration files are included under `agents/dreamerv3/crafter`. The exact 527,524,906-byte [acting.npz](https://drive.google.com/file/d/1AIi_5DL8i9Ul652xbJh9lY9hc0CK4EEB/view?usp=sharing) is supplied as an external download; its file hash and all 69 saved tensor identities were verified. Place it at the path specified in N06 before the original preflight. N08 needs only the saved CSVs. Native learning remains disabled in this profile. |
| Pendulum | The recorded public deterministic ensemble and configuration are used. The fresh base route excludes RLMutation. The corrected route has its selected native files and compact seals bundled; its eleven committed record stores are externally linked. The original historical runtime and full-chain gates remain active. N08 reproduces recorded native outcomes separately. |

Current recovered inputs and remaining historical requirements are listed in [execution_inputs.md](notebooks/support/replication/execution_inputs.md), [the availability receipt](notebooks/support/replication/input_availability_20261226.json) and `missing_resources.csv` in the same directory. These are not N08 requirements. Exact historical continuation must not be replaced with a different learner state or a newly generated history.

Each experiment has its own dependency requirements. The analysis environment is not a replacement for those environments. Software and file checks do not establish CPU/GPU equivalence or reproduce historical wall time.

## Saved CSVs

The records include run measurements, eligible task outcomes, native decisions and score vectors, physical prefixes, fault observations, matching evidence and cost measurements. Larger collections are split into CSV shards. Companion schemas preserve typed nested fields and distinguish an absent value, JSON `null`, Boolean `false` and numeric zero.

Use the configuration's supplied reader when a CSV contains grouped or typed records. Its schema describes ordering, factored constants and integrity checks. Format notes identify retained projections and omitted raw arrays. An unavailable or inconclusive procedure retains its status and reason. Empty eligible mutant populations, missing timing intervals and unresolved counterfactuals do not acquire numeric results.

## Sources and verification

The [framework references](notebooks/support/replication/framework_references.md) identify the original studies and implementations. The [fidelity index](notebooks/support/replication/fidelity_index.md) distinguishes original procedures, adaptations, restricted variants and unsupported operations. Scientific source files retain their original identities and licenses.

No new study-wide license has been assigned. Upstream licenses remain in their supplied source archives. Citation information is in [CITATION.md](CITATION.md); a publication DOI can be added after it is assigned.

The document identities, source checks, file manifest and calculation receipts are under `notebooks/support/replication/`. All 120 final Online Resource 2 table IDs were reviewed. The [dated table audit](notebooks/support/replication/validation/final_or2/verification.json) and [26 December calculation receipt](notebooks/support/replication/validation/reporting_update_20261226.json) distinguish matching values, subsequently recalculated intervals and the remaining differences. The preserved configuration analysis routes were previously validated from saved records. The corrected manuscript-figure route was checked again on the saved CSVs in the pinned analysis environment; this was not a full pipeline or RL rerun. Verify delivered files without executing experiments:

```bash
python notebooks/support/replication/verify_files.py --repo .
```

See [VERIFICATION.md](VERIFICATION.md) for the checked scope and remaining release items.
