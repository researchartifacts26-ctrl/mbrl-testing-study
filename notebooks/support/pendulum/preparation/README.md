# Imported native manifests

The current package supplies all 99 original manifest files through `replication_inputs/Pendulum/files.csv`. Use `notebooks/support/replication/prepare_native_inputs.py` for current preparation. The serializer below is retained only with its earlier metadata-preparation verification; no manifest reconstruction is needed for the current bundle.

The two original native indexes are retained in `retained_native_indexes.zip`. Their exact bytes match the protected input hashes in `../provenance/handoff_manifest.json`. The archive contains metadata only.

The helper serializes the 99 imported native manifest entries selected by `../provenance/final_c_minimum_native_inputs.csv`: 16 from A and 83 from OLD_C. It preserves every entry value and copies both complete indexes without changing their bytes. The full indexes are needed because the original continuation pins their complete file hashes.

## Prepare

From the repository root, choose a new directory outside the repository and the original execution roots:

```bash
python notebooks/support/pendulum/preparation/prepare_imported_manifests.py --output /tmp/pendulum_imported_metadata
```

The output contains `A/` and `OLD_C/` trees with the original index files and selected `manifest.json` files. `SERIALIZATION_PROVENANCE.json` maps every staged file to its original path and records its source index and serialization hash. Existing output directories are refused. The helper uses only Python's standard library.

The generated manifest files are **serializations of retained index values, not recovered original manifest bytes**. Keep this provenance with the files. If restoring an archived execution tree, use the recorded paths and fill only missing files; preserve any existing originals.

## Scope

This prepares metadata only. It does not start or modify the continuation, load a model, or create experimental records, audit seals or cost receipts. The current input bundle supplies the recovered block-10 MSU manifest, selected binaries, compact seals and recovered training evidence. The eleven committed record stores remain external resources. Current availability is recorded in `../../replication/input_availability_20261226.json`; the original inventory retains its historical labels.
