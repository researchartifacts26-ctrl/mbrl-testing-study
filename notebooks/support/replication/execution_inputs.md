# Execution inputs

The notebooks use the accompanying `support` directories, saved configurations and dependency files. Preserve these files when copying a notebook. The package is applied to the existing repository so that its `agents/` tree remains available.

N08 reads saved CSV files and does not require the trained agents or old execution journals. N01–N07 have the following input scopes.

| Configuration | Inputs for the preserved execution route | Historical continuation scope |
| --- | --- | --- |
| Taxi | Existing `agents/dynaq/taxi/dynaq_q.npy`; the notebook trains its own matched subjects | Old episode and cost indexes support additional original-record audits. They are not prerequisites for fresh training. |
| FrozenLake | The source archive includes the revised 8×8 learner states, condition states and auxiliary history. Existing 4×4 agent files are checked for provenance only. | The default single-worker execution does not require the optional acceleration profile. Acceleration retains its original evidence gate. |
| Connect4 | The recorded 64-channel checkpoint, five STARLA calibration corpora and native reference preparation are included in `replication_inputs/Connect4`. N03 verifies their original hashes and binds recorded paths. | Final optimizer/replay checkpoint47 is not needed by the lean preparation verifier. Required midpoint checkpoint23 and native corpus episodes are included. |
| CartPole | Existing `agents/muzero/cartpole/model.checkpoint.zip`; fresh native learning is enabled through the original source | Old native final weights and parallel-resume state are needed only to reuse or audit those historical execution states. Missing Indago history remains a declared procedure limit. |
| LunarLander | Existing `agents/muzero/lunalander/model.checkpoint.zip`, vendored source and recorded runtime | Five pinned binaries and all eighteen original baseline files are bundled. The six external event stores support exact replay of the separate six-unit μPRL allowance; complete payload verification remains pending. These historical inputs are optional for the fresh main route and are not needed by N08. |
| Crafter | Four original metadata/configuration files are included under `agents/dreamerv3/crafter`. Download the verified [acting.npz](https://drive.google.com/file/d/1AIi_5DL8i9Ul652xbJh9lY9hc0CK4EEB/view?usp=sharing) and place it beside the cache manifest and `source_config.yaml`, preserving the path in `notebooks/support/crafter/provenance/required_subject_assets.json`. | The exact 527,524,906-byte model payload is an external download. Its whole-file hash and all 69 saved tensor identities were verified. Original runtime and live preflight gates still apply. The complete fixed-subject input set needs about 528 MB; the full historical training archive is not required. |
| Pendulum | Existing `agents/pets/pendulum/pets_pendulum_base/checkpoint/ensemble.pt`, `config.json` and `env_spec.json` support the original first/A/B/native routes | The selected original binaries, all 99 original imported manifests, native indexes, recovered MSU evidence and compact sealed receipts are bundled or referenced in `replication_inputs/Pendulum/files.csv`. The eleven committed journals remain external inputs with supplied links. The fresh base wrapper excludes RLMutation. |

## Prepare the historical inputs

The two native-input manifests preserve original paths and hashes. Use the standard-library helper to verify the delivered bytes:

```bash
python notebooks/support/replication/prepare_native_inputs.py --configuration Pendulum
python notebooks/support/replication/prepare_native_inputs.py --configuration LunarLander
```

Each input folder's README explains preview and staging. The helper refuses conflicting existing files and does not execute experiments. Original absolute paths remain required by the historical continuation; staging under a different temporary root does not change those scientific guards.

Pendulum's original imported manifests are now available as raw bytes. The older serializer and its dated check remain provenance for the earlier metadata-only preparation, but are not needed for the current bundle. Large journals are supplied as external resources; they have not been fully byte-verified or replayed. Their recorded statuses remain unchanged.

LunarLander's eighteen original six-unit pre-amendment snapshot files are included and match their pinned sizes and hashes. Their original commit references are verified; full verification of the 6,954 referenced event payloads remains pending. The six external event stores and their verification scope are listed in `replication_inputs/LunarLander/remaining_paths.csv`. Full payload verification is required only for exact historical replay.

The current availability receipt is `input_availability_20261226.json`. Historical dependency inventories and dated receipts retain their original scope; their older missing-file labels do not override this receipt.
