# Final Online Resource 2 checks

This directory contains the final table review, not experimental input data. Expected PDF values are validation targets only; they are not used to calculate the analysis outputs.

`verification.json` combines three disjoint numerical/protocol reviews and the qualitative review of R2. Together they cover Tables R1–R120. `table_checks.csv` records the scope and result for each table. `cell_checks.csv` identifies the table, row, field, expected displayed value, actual value, comparison rule and source for every checked item. `scope_checks.csv` preserves R2's five qualitative applicability reviews.

## Check units

Check counts are not counts of unique numeric scalars or independent observations. The configuration review checks individual interval bounds and includes denominator and row-coverage checks. The framework review checks complete displayed fields, including identifiers, native units, status labels and a displayed interval pair as one cell. The cross-table review checks selected numbers, ranks and availability labels. `check_kind` preserves these distinctions. Source records can support more than one table.

`match` means the named field agrees under the stated exact or displayed-precision comparison. `recorded_interval_only` means an existing recorded interval bound agrees with the PDF but was not independently recalculated. `interval_not_recomputed` identifies an exact final interval procedure that is unavailable. `interval_difference` identifies a displayed R102 interval cell that differs from the available original calculation; each such cell contains two bounds.

All checked non-interval values, denominators and native statuses match. Twelve table families retain missing final interval-procedure limits. R102 separately has seventeen differing interval cells. These values were not silently accepted, overwritten or replaced with another bootstrap seed. The existing source procedures remain unchanged.

## Sources and scope

`source_manifest.csv` resolves the source IDs and preserves SHA-256 hashes for the checked files. Paths are relative to the repository, or use `{analysis_output}` for the output directory selected in N08. A directory reference is used only for qualitative scope review and has no file hash. If more than one hashed file shares an output label, its source ID identifies the particular checked bytes.

The review preserves each configuration's analysis unit, eligibility, controller, native claim and timing scope. Matched percentages retain their correct per-run denominators. Unsupported procedures, missing measurements and inconclusive decisions are not converted to zeros. Structural native controls remain distinct from independently revalidated empirical truth. The Taxi native truth audit compares saved exhaustive reference censuses; it does not replay policies or full historical journals.

The original experiments, trained policies, trajectories and scientific procedures were not rerun or changed for this review. Internal review scripts and intermediate PDF-extraction files are not included here. The per-configuration analysis code and N08 remain the calculation routes.
