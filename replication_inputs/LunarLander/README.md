# LunarLander historical inputs

These inputs support exact historical replay of the separately recorded six-unit muPRL allowance. The fresh main N05 route and N08 saved-CSV analysis do not require these historical inputs.

`files.csv` maps 33 resources to their original paths: ten study/native metadata files, five pinned native binaries, and all 18 original baseline snapshots for repetitions 2, 4, 6, 7, 9 and 10. The snapshots comprise six `commit.json.gz` files, six `physical_attempts.json.gz` files and six `states/001159_*.json.gz` files. Their gzip byte sizes and hashes match the original `notebooks/support/lunarlander/amendments/muprl/baseline_inputs.json` pins. The existing rep7 state is reused.

The `files/` directory uses content hashes to keep filenames short. Existing identical package files are referenced directly. Original file bytes are preserved.

## Verify and stage

Verify the bundle from the repository root:

```bash
python notebooks/support/replication/prepare_native_inputs.py --configuration LunarLander
```

Preview staging beneath a new directory:

```bash
python notebooks/support/replication/prepare_native_inputs.py --configuration LunarLander --destination /tmp/LunarLander_inputs
```

Add `--apply` to copy the verified files. Existing identical files are preserved; any conflict stops the operation before writing. This stages files without running experiments.

Paths beneath `/content/drive/MyDrive/` are reproduced beneath the selected destination. The unchanged historical continuation expects its original absolute paths and journals. A staging directory alone is not an executable historical project. Preserve the original runtime checks and allowance scope.

## Optional historical event stores

`remaining_paths.csv` now lists only the six optional event-store scopes. The 17 previously unavailable baseline files have been recovered and included. The remaining event payloads are needed only for exact historical replay, not for the fresh N05 route or N08 saved-CSV analysis.

`required_event_references.csv` contains 1,159 references per unit, 6,954 in total. Every reference matches the recovered original commit. `source_original_commit_sha256` records that commit's exact gzip hash; `source_current_commit_sha256` retains the later-head hash used by the earlier inventory. Reference paths, event hashes and previous hashes are unchanged.

The latest bounded public views list 50 entries in each event folder. Two previously verified rep7 sample payload hashes remain recorded. These checks do not verify all 6,954 event payloads, and staging this bundle does not certify a complete historical replay.

The supplied [study root](https://drive.google.com/drive/folders/1QPIJYNtmKA7rTNAtorVAdivtjxe9bZf7) and [baseline folder](https://drive.google.com/drive/folders/1j8RXObaRDAA7RkzzljtChUfCxsLeujMA) are the recovery sources.

Saved measurements and statistical procedures are unchanged. The current R84/R108 interval calculations retain differing endpoints and their documented [bootstrap-variation qualification](../../notebooks/support/replication/bootstrap_variation.md).
