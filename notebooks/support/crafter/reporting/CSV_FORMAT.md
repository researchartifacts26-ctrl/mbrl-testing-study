# Saved CSV inputs

The input directory contains `records/`, `text/`, `schema.json` and `provenance.json`. `records/` holds ordered rows from the original CSVs. `text/` holds the exact text of configuration, run-summary and validation records. All CSV files are sharded below 24 MB. The schema maps each original relative filename to its fields, shard, byte offset and row count.

Scalar CSV cells contain the recorded field values. Repeated nested JSON container structures are stored once in `schema.json`. A cell beginning with `~S` contains its structure identifier and ordered leaf values; `~R` escapes an original cell with a reserved prefix. This removes repeated JSON field names without dropping information. The reader restores the original field strings, including nulls, booleans, lists and numeric values.

Use the provided reader for a particular original file:

```python
from csv_io import Reader

data = Reader("results/Crafter")
config = data.json("metadata/effective_config.json")
runs = data.rows("reviews/live_v2/run_metrics.csv")
```

The same `rows` method reads a run's original `episode_metrics.csv` or `native_decision_index.csv` using its relative path from `schema.json`. `raw` reconstructs the original bytes and checks their size and SHA-256. The export checks each source file by this round trip. The reporting adapter also verifies the schema, shard and original source hashes.

The CSV data contain all episode and native-index fields. Raw image tensors and their sidecars are outside this transport. The store includes per-case numerical measurements from the selected-array audit used by the replay summary. N08 calculates that summary from these measurements; it does not rerun the image-array audit. The source snapshot and CSV transport have separate identities.

`input_selection/` has a separate schema and adapter. It contains the S8.5 selection measurements and their source-field check, with denominators defined separately from the main records.
