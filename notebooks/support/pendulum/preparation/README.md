# Pendulum manifest preparation

The 99 input manifests are listed in [`replication_inputs/Pendulum/files.csv`](../../../../replication_inputs/Pendulum/files.csv). Use `notebooks/support/replication/prepare_native_inputs.py` to verify and stage those files.

## Index serialization utility

This directory also contains a utility that writes metadata from native indexes. `retained_native_indexes.zip` contains two indexes whose hashes are specified in `../provenance/handoff_manifest.json`.

`prepare_imported_manifests.py` serializes the 99 entries selected by `../provenance/final_c_minimum_native_inputs.csv`: 16 from A and 83 from OLD_C. It copies the two complete indexes and writes the selected entries as `manifest.json` files. The complete indexes are needed because the continuation checks their file hashes.

Choose an output directory outside the repository and execution directories:

```bash
python notebooks/support/pendulum/preparation/prepare_imported_manifests.py --output /tmp/pendulum_imported_metadata
```

The output contains `A/` and `OLD_C/` trees. `SERIALIZATION_PROVENANCE.json` maps each file to its recorded path, source index and serialization hash. The utility uses Python's standard library and requires a new output directory.

These generated manifests serialize index values. They are not the original manifest bytes and can have different file hashes. Use the original files listed in `replication_inputs/Pendulum/files.csv` when exact bytes are required.

## Scope

The utility writes metadata only. It does not load models, execute experiments or create audit seals and cost receipts. The input bundle includes the block-10 MSU manifest, native binaries, compact seals and training evidence. Eleven committed journal stores are external resources. [input_availability_20261226.json](../../replication/input_availability_20261226.json) lists input availability.
