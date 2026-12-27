# Crafter input selection

The export contains 119,996 eligible executions from 240 runs. Its rows have been compared with the episode CSVs by episode ID, canonical input ID, physical execution index, failure outcome, framework, condition and repetition. Exporter count checks are included.

The runtime replaces the environment result's preliminary case ID with the digest of `canonical_case`. The key includes environment identity, world seed, action prefix, observation intervention and setup/environment settings. It excludes agent seed, condition, framework, repetition and execution ID. A canonical ID can therefore occur under different agent seeds.

The calculation compares clean and non-clean runs with equal eligible execution counts. It produces 18 S8.5 rows from 176 eligible comparisons. Four unequal-size comparisons are excluded without truncation. Means give each repetition equal weight, with observed minima and maxima reported separately. These summaries have no confidence interval or significance test.

All eligible comparisons have zero shared canonical input IDs. World seeds are disjoint in 175 comparisons. GMBT memory scaling, repetition 6 shares world seed 0: the clean records have zero prefix steps and the compared record has nine. Their canonical IDs differ. These records are exported for inspection. Episode CSVs do not include complete action-prefix payloads, so they cannot independently reconstruct every canonical digest from its full input recipe.

Set, sequence and frequency equality are separate outputs. Selected-input overlap does not establish matched failure effects. Component/replay analysis uses a separate reporting input.

[provenance.json](provenance.json) identifies `EMSE_Online_Resource_2_S85_verified.tex` as the table definition and comparison target. Values are calculated from CSV records before comparison. [Final-document checks](../../replication/validation/final_or2/SCOPE.md) have a separate record.
