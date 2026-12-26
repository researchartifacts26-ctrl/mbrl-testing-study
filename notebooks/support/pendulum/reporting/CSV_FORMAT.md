# Saved records

`ordered_records/` retains every field of the original verified projected record stream. `stores.csv` records the store identity, source, job, source digest, row count and shard offsets. `groups.csv` holds repeated values shared by records from the same store and record type. The ordered event shards hold the remaining fields. The JSON schema contains only transport structure and integrity metadata. Nested-value shapes remove repeated object keys without changing their values.

Use `csv_io.EventReader` to obtain the original dictionaries. Its `events(store_id)` iterator preserves the original event order and checks each shard and the canonical store digest. The original `start`, request, native decision, provenance and projection-omission fields remain present. An omission marker means that the original compact snapshot omitted that payload; it does not supply a reconstructed trajectory.

`normalized/` stores the source-bound session, matching, fixed-panel and native observations used by the later recorded analyses. Nonempty cells contain JSON values. Empty cells mean that a key was absent. JSON `null`, `false`, numeric zero, empty lists and empty objects are distinct. `csv_io.Store` restores and verifies these objects. Large row collections are split into ordered CSV shards.

The reporting adapter recalculates the original common, return, taxonomy and prefix reductions from the event CSVs. It recalculates native and statistical results using the original functions. The fixed-panel catalogue and the retained native return suites are separately checked. Saved reference tables and images are used only after calculation to compare the outputs.

The separate `input_selection/` data and support directory supplies the later S8.5 analysis. Its reader can use the same ordered-record iterator for physical-input checks.
