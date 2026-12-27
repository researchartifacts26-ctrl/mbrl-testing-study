# Online Resource 2 table checks

This directory contains table-validation records. Expected PDF values are comparison targets; analysis outputs are calculated from their source data.

`verification.json` combines three disjoint numerical/protocol checks and the qualitative R2 check, covering R1–R120. `table_checks.csv` records each table's scope and result. `cell_checks.csv` lists the table, row, field, expected value, calculated value, comparison rule and source. `scope_checks.csv` contains R2's five qualitative applicability checks.

## Check units

Check counts are not counts of independent observations or unique scalar values. Configuration checks include individual interval bounds, denominators and row coverage. Framework checks include displayed fields such as identifiers, native units, statuses and interval pairs. Cross-table checks include selected values, ranks and availability labels. `check_kind` identifies these units. One source record can support several tables.

- `match`: agreement under the stated exact or displayed-precision rule.
- `recorded_interval_only`: a saved interval bound matches the PDF without independent recalculation in this check.
- `interval_not_recomputed`: the exact final interval procedure is unavailable in this check.
- `interval_difference`: a displayed R102 interval cell differs from the available calculation; each cell contains two bounds.

All checked non-interval values, denominators and native statuses match. These records identify twelve table families with unavailable final interval procedures and seventeen differing R102 interval cells. [Bootstrap variation](../../bootstrap_variation.md) describes the saved-data interval calculations, endpoint comparisons and unresolved historical-caller scope.

## Sources

`source_manifest.csv` lists source IDs and SHA-256 hashes. Paths are repository-relative or use `{analysis_output}` for the directory selected in N08. Directory references occur only in qualitative scope checks and have no file hash. When several files share an output label, their source IDs identify the checked bytes.

Each comparison uses its configuration's analysis unit, eligibility rules, controller, native claim and timing scope. Matched percentages use per-run denominators. Unsupported procedures, missing measurements and inconclusive decisions have separate labels. Structural native controls differ from independently checked empirical truth. The Taxi native-truth calculation compares saved reference censuses without replaying policies or complete journals.

N08 and the configuration analysis code calculate the outputs. These table checks do not execute experiments, train policies or replay trajectories.
