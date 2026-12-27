# Pendulum native inputs

All 199 previously requested checkpoint/inference files are included and match their recorded hashes. The one already-bundled inference file is reused. The 99 original imported manifests, selected lineage and creation-cost receipts, nine foreign-block receipt/seal pairs, protected metadata and recovered MSU evidence are also available.

`files.csv` maps every bundled file to its exact original path, byte size, hash and source. The `files/` directory uses content hashes to keep filenames short. Existing identical package files and archived native indexes are referenced directly instead of duplicated. The original bytes are preserved.

Verify the bundle from the repository root:

```bash
python notebooks/support/replication/prepare_native_inputs.py --configuration Pendulum
```

Preview staging beneath a new directory:

```bash
python notebooks/support/replication/prepare_native_inputs.py --configuration Pendulum --destination /tmp/Pendulum_inputs
```

Add `--apply` to copy the verified files. Existing identical files are preserved; any conflict stops the operation before writing. This only stages files. It does not load models, run experiments, restore missing journals or bypass the original runtime checks.

Paths beneath `/content/drive/MyDrive/` are reproduced beneath the selected destination. An exact historical continuation requires the original absolute paths, so use the original Drive mount as the destination only after confirming that the previous writers are stopped and the preview finds no conflicts. A staging directory alone is not an executable historical project.

## External journals

`external_journals.csv` links the nine older and two final committed record stores. The manifests reference 24,066 chunks in total. Exact manifests and bounded samples were checked; the entire chains were not downloaded or byte-verified. Retain the complete stores and their original final metadata at the listed paths before the original continuation checks. The existing final extension is available at [the supplied handoff folder](https://drive.google.com/drive/folders/1NtP8prrnNtv184FWuZofub-KStQ6W9fD).

These external locations have already been supplied. They are not a request to upload the journals again. N08 uses saved CSVs and does not read these native files or journals.

The original dependency inventories under `notebooks/support/pendulum/provenance/` retain their original labels. Current availability is recorded in `notebooks/support/replication/input_availability_20261226.json`. In particular, the old count of 199 missing binaries is now resolved. The recovered evidence commit's original `complete: false` is retained; no new completion decision is inferred from file verification.
