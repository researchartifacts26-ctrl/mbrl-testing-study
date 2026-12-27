# Saved CSV inputs

The input directory contains `records/`, `text/`, `schema.json` and `provenance.json`. `records/` holds ordered rows from the original CSVs. `text/` holds the exact text of configuration, run-summary and validation records. All CSV files are sharded below 24 MB. The schema maps each original relative filename to its fields, shard, byte offset and row count.

Scalar CSV cells are unchanged. Repeated nested JSON container structures are stored once in `schema.json`. A cell beginning with `~S` contains its structure identifier and ordered leaf values; `~R` escapes an original cell with a reserved prefix. This removes repeated JSON field names without dropping information. The reader restores the original field strings, including nulls, booleans, lists and numeric values.

Use the provided reader for a particular original file:

```python
from csv_io import Reader

data = Reader("results/Crafter")
config = data.json("metadata/effective_config.json")
runs = data.rows("reviews/live_v2/run_metrics.csv")
```

The same `rows` method reads a run's original `episode_metrics.csv` or `native_decision_index.csv` using its relative path from `schema.json`. `raw` reconstructs the original bytes and checks their size and SHA-256. Every retained original file was verified by this round trip at export. The reporting adapter also verifies the schema, shard and original source hashes.

The public data retain all episode and native-index fields. Raw image tensors and their sidecars are omitted. Their original selected-array audit was run at export, and its per-case numerical comparison measurements are retained in the CSV store for the unchanged replay-summary reduction. N08 does not claim to repeat the omitted image-array audit. The original source snapshot inventory and the smaller public CSV input have separate identities.

`input_selection/` has a separate schema and adapter. It contains the later S8.5 selection export and its source-field cross-check. It does not change the main records or their original denominators.
