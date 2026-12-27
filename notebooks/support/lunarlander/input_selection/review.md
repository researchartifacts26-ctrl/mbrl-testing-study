# LunarLander input selection

The export contains 111,000 eligible episode rows from 222 runs. Its decompressed bytes and exporter count checks are included. Eligible counts, failure counts, distinct input counts, distinct failing-input counts, failure rates and run labels agree with the main run-metric CSV for all 222 runs.

There are 153 clean-versus-compared pairs with equal eligible execution counts. Another 28 compared runs have no matching clean run in this export and are listed separately. The 21 calculated publication rows match the `tab:selection_lunar` reference table, including run denominators and displayed values. Repetition means and observed ranges use the definition in that supplement. These summaries have no significance test or confidence interval.

Set, frequency and sequence comparisons are separate outputs. The calculation measures overlap of saved input-recipe identifiers. All compared identifiers are disjoint, including sham. This does not establish a fault-driven change in selection or a matched change in task outcomes.

The broker hashes the complete `input_spec`. Condition, controller, role and policy seed belong to a separate request; episode IDs use another construction. The source files identify these operations. The export contains neither per-test reset specifications nor event-chain files, so the calculation cannot check those complete payloads. Its output label is `recorded_input_id_overlap_reproduced`.

## Sources

[provenance.json](provenance.json) identifies the source archives and reference document:

- `LunarLander-20261221T012542Z-1-001.zip`: identifiers, outcomes and coverage.
- `RQ7_Account_3_Crafter_LunarLander_CartPole(1).ipynb`: exporter count checks.
- `EMSE_RQ7_Input_Selection_Export.zip`: expected run identities, counts and source-head references.
- `EMSE_Online_Resource_2_S85_verified.tex`: table definition and comparison target.

[Final-document checks](../../replication/validation/final_or2/SCOPE.md) have a separate record. This calculation does not train models, run simulators or infer missing matched-failure outcomes from input overlap.
