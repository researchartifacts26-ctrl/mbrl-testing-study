# Pendulum native inputs

The checkpoint and inference inputs are listed in `files.csv`, with their byte sizes and hashes. The directory also includes 99 imported manifests, lineage and creation-cost receipts, nine foreign-block receipt/seal pairs, protected metadata and MSU evidence.

`files.csv` maps each file to its recorded path and source. The `files/` directory uses content hashes as filenames. Files located elsewhere in the repository, including archived native indexes, are referenced by their existing paths.

## Verify and stage

Verify the inputs from the repository root:

```bash
python notebooks/support/replication/prepare_native_inputs.py --configuration Pendulum
```

Preview staging beneath a new directory:

```bash
python notebooks/support/replication/prepare_native_inputs.py --configuration Pendulum --destination /tmp/Pendulum_inputs
```

Add `--apply` to copy the verified files. The helper accepts identical existing files and stops on conflicts before writing. It stages inputs without loading models or running experiments. It does not supply external journals.

Paths beneath `/content/drive/MyDrive/` are created beneath the selected destination. Exact continuation requires the recorded absolute paths and runtime. To stage into the Drive mount, first stop the execution writers and check the preview for conflicts.

## External journals

`external_journals.csv` links eleven committed record stores: nine imported stores and two final stores. Their manifests reference 24,066 chunks. The manifests and bounded samples have been checked; the complete chains have not been downloaded or byte-verified. Exact continuation requires the complete stores and final metadata at the listed paths. The [final extension folder](https://drive.google.com/drive/folders/1NtP8prrnNtv184FWuZofub-KStQ6W9fD) provides the final extension.

N08 uses saved CSVs and does not read these native files or journals. `notebooks/support/replication/input_availability_20261226.json` lists the supplied inputs and external resources. The evidence commit records `complete: false`; file verification does not establish completion of that execution.
