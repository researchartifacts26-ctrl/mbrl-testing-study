# Execution inputs

The notebooks use the accompanying `support` directories, configurations and dependency files. Copy these directories with each notebook. Trained-agent files are in `agents/`.

N08 reads saved CSV files. It does not load trained agents or execution journals. N01–N07 use the following inputs.

| Configuration | Experiment inputs | Additional replay inputs |
| --- | --- | --- |
| Taxi | `agents/dynaq/taxi/dynaq_q.npy`; the notebook trains ten matched subjects. | Episode and cost indexes support audits of the recorded execution. They are not required for training. |
| FrozenLake | The source archive contains the 8×8 learner states, condition states and auxiliary history. The 4×4 agent files identify a separate configuration. | Single-worker execution does not require an acceleration profile. Acceleration requires its speed profile and equality check. |
| Connect4 | The 64-channel checkpoint, five STARLA calibration corpora and native reference inputs are in `replication_inputs/Connect4`. N03 verifies their hashes and binds the recorded paths. | Midpoint checkpoint23 and native corpus episodes are included. The preparation verifier does not require final optimizer/replay checkpoint47. |
| CartPole | `agents/muzero/cartpole/model.checkpoint.zip`; the source supports native learning. | Resuming the recorded parallel execution requires its final weights, active state and journals. Indago requires matched training history. |
| LunarLander | `agents/muzero/lunalander/model.checkpoint.zip`, source and declared runtime. | Five native binaries and eighteen baseline files are included. Exact replay of the separate six-unit μPRL allowance also requires six external event stores. Complete event-payload verification is unavailable. These replay inputs are optional for the main route. |
| Crafter | Four metadata/configuration files are under `agents/dreamerv3/crafter`. Download [acting.npz](https://drive.google.com/file/d/1AIi_5DL8i9Ul652xbJh9lY9hc0CK4EEB/view?usp=sharing) and place it beside the cache manifest and `source_config.yaml`, using the path in `notebooks/support/crafter/provenance/required_subject_assets.json`. | The 527,524,906-byte payload has a verified whole-file hash and 69 verified saved tensor identities. Execution also requires the specified runtime and live preflight checks. The fixed-subject input set is about 528 MB; it does not require the full training archive. |
| Pendulum | `agents/pets/pendulum/pets_pendulum_base/checkpoint/ensemble.pt`, `config.json` and `env_spec.json`. | Native binaries, 99 imported manifests, native indexes, MSU evidence and sealed receipts are listed in `replication_inputs/Pendulum/files.csv`. Eleven journal stores are external inputs. The base wrapper excludes RLMutation. |

## Verify and stage replay inputs

The input manifests list file paths, sizes and hashes. Verify the supplied bytes from the repository root:

```bash
python notebooks/support/replication/prepare_native_inputs.py --configuration Pendulum
python notebooks/support/replication/prepare_native_inputs.py --configuration LunarLander
```

The [Pendulum input instructions](../../../replication_inputs/Pendulum/README.md) and [LunarLander input instructions](../../../replication_inputs/LunarLander/README.md) describe staging. The helper checks for conflicts before copying and does not execute experiments. Exact continuation requires the recorded absolute paths; staging under a temporary root does not change those requirements.

Pendulum includes all 99 imported manifests. The eleven journal stores are linked external inputs; their full contents have not been byte-verified or replayed. The evidence commit records `complete: false`.

LunarLander includes eighteen baseline snapshot files for the six-unit allowance. Their sizes, hashes and commit references have been checked. The six event stores contain 6,954 referenced payloads whose complete contents have not been verified. Their paths and verification scope are in `replication_inputs/LunarLander/remaining_paths.csv`.

`input_availability_20261226.json` records the supplied inputs and external requirements. The dated source inventories describe the files available at the time of those inventories.
