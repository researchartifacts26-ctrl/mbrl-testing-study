# LunarLander replay inputs

These files support exact replay of the separately recorded six-unit μPRL allowance. The main N05 experiment and N08 saved-CSV analysis do not require these replay inputs.

`files.csv` maps 33 resources to their recorded paths: ten study/native metadata files, five native binaries and eighteen baseline snapshots for repetitions 2, 4, 6, 7, 9 and 10. The snapshots comprise six `commit.json.gz` files, six `physical_attempts.json.gz` files and six `states/001159_*.json.gz` files. Their compressed sizes and hashes match `notebooks/support/lunarlander/amendments/muprl/baseline_inputs.json`.

The `files/` directory uses content hashes as filenames. Identical files elsewhere in the repository are referenced by their existing paths.

## Verify and stage

Verify the inputs from the repository root:

```bash
python notebooks/support/replication/prepare_native_inputs.py --configuration LunarLander
```

Preview staging beneath a new directory:

```bash
python notebooks/support/replication/prepare_native_inputs.py --configuration LunarLander --destination /tmp/LunarLander_inputs
```

Add `--apply` to copy the verified files. The helper accepts identical existing files and stops on conflicts before writing. It stages inputs without running experiments.

Paths beneath `/content/drive/MyDrive/` are created beneath the selected destination. Exact continuation requires the recorded absolute paths, runtime and complete event stores. A temporary staging directory alone does not provide an executable project.

## Event stores

`remaining_paths.csv` lists the six event stores required for exact replay of the six-unit allowance. `required_event_references.csv` contains 1,159 references per unit, 6,954 in total. Every reference matches its baseline commit. `source_original_commit_sha256` identifies the baseline commit's compressed bytes; `source_current_commit_sha256` identifies the later head used in the dependency inventory.

The bounded public-folder checks list 50 entries per event folder and include two checked rep7 payload hashes. They do not verify all 6,954 payloads. Exact replay requires complete payload verification.

The source files are in the [study folder](https://drive.google.com/drive/folders/1QPIJYNtmKA7rTNAtorVAdivtjxe9bZf7) and [baseline folder](https://drive.google.com/drive/folders/1j8RXObaRDAA7RkzzljtChUfCxsLeujMA).

R84 and R108 interval calculations have endpoints that differ from the printed values. Their scope is described in the [bootstrap notes](../../notebooks/support/replication/bootstrap_variation.md).
