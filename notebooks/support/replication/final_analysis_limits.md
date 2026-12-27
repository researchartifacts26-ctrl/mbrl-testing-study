# Analysis scope

`final_table_sources.csv` maps the 120 tables in Online Resource 2 and manuscript Tables 3–11 to their data and calculations. Manuscript Tables 1–2 describe the study and protocol. Source paths are relative to the repository; `{analysis_output}` is the output directory selected in N08.

The map records calculation checks separately from comparisons with the final documents. A source mapping identifies data and code. A calculation receipt lists the fields checked. Neither implies that every table cell was checked or that the underlying episodes were replayed.

The Online Resource 2 checks cover R1's protocol and counts, R2's qualitative scope and the 118 numerical tables. All checked non-interval values, counts, native statuses and denominators match the mapped outputs. The `final_pdf_*` columns distinguish matching fields, recorded intervals, unavailable interval procedures and differing interval cells. A checked field can be a scalar, interval pair, identifier or status; field counts are not counts of independent observations.

The manuscript-table calculation checks selected fields in Tables 3–5 and 8–11. Table 6 uses the computational-cost figure calculation; Table 7 uses the saved repetition vectors. Stability calculations also check the summaries in Online Resource 2 R70–R80. CartPole's matched-case calculation checks R109–R110.

## Intervals

Interval calculations use the saved observations and the estimators listed in `final_table_sources.csv`. FrozenLake R82, Figure 3 and the five-framework R107 scope have separate verification records. The additional interval checks cover R83, R84, R87, R88, R102, R105, R107, R108, R111 and R112.

Across these checks, all 1,214 scalar fields match the publication at its reported precision. Of 196 nonconstant interval pairs, 105 differ at that precision. The published and calculated endpoints are compatible with the declared finite-bootstrap diagnostic at the simultaneous level within each configuration. [Bootstrap variation](bootstrap_variation.md) lists the pointwise exceptions and diagnostic scope. This compatibility does not identify the historical calling code or establish a unique cause for every difference.

Calculation receipts specify the source functions, source hashes and fixed calls. Published endpoints are comparison targets only. The 77 groups without intervals have their documented descriptive or unavailable-interval status.

Pendulum R112 uses within-batch resampling and a seed derived from a version and label. The historical matched-rate label is unavailable, and its relation to the general seed on Online Resource 1 page 21 is unresolved. The analysis uses one declared matched-rate label and records this limitation in every output row and its receipt. The two execution batches and the incomplete STARLA group are separate.

`validation/bootstrap_variation_20261227/` contains the diagnostic records. `remaining_final_reporting.csv` describes the interval scopes and unavailable historical callers. These calculations read saved observations; they do not require RL execution or additional episode uploads.

## Units and eligibility

- **Analysis units.** Task failure rate is calculated within each eligible tester repetition and then averaged. CartPole controller profiles are separate. Native decisions use their own claim and unit. Unresolved outcomes are excluded from resolved-outcome denominators. Unsupported, unavailable and inconclusive outcomes have separate labels.
- **Statistics.** The calculation uses the test functions, multiplicity families and eligibility rules specified for each configuration. Stability is the sample standard deviation across tester repetitions of a fixed subject. Pendulum comparisons use their matching execution batches and runtime settings.
- **Taxi native references.** AdaStop reward and minimum-reference classifications are calculated from saved exhaustive subject/reference return censuses. This checks the saved truth labels without policy execution, trajectory replay or a complete journal-chain audit.
- **FrozenLake.** GMBT is descriptive. Matched outcomes use one repetition per framework and condition, without a repeated-run confidence interval. Input overlap uses distinct-state counts and the 53-state domain; intersections are exact only where those counts identify them. The successor/reward μPRL populations are aggregated from saved blocks. Other native population outcomes are saved procedure results.
- **CartPole.** Clean counterparts exist for injected failures only. New-failure rates use all eligible injected tests within each repetition. QD-Testing's action-swap comparison is unresolved and has partial counts. CureFuzz uses the stated value-sign cap. The records cannot count prevented failures.
- **Input identities.** LunarLander and Crafter overlap calculations use recorded input identifiers. Complete physical/setup payloads have not been independently verified, so identifier overlap does not establish exact physical equivalence.
- **Costs.** Timing outputs specify the activity and completeness of each measurement. Nested inference time is not added to episode time, and shared work is not counted twice. Missing timers are unavailable.
- **Trace checks.** CSV aggregation checks saved measurements and calculations. It does not replay every trajectory, fault oracle, training process or native decision. Calculation receipts identify any additional checks.

Definitions are in `supplementary/Online_Resource_1_Experimental_Settings.pdf` and `supplementary/Online_Resource_2_Detailed_Results.pdf`. The [framework scope tables](fidelity_index.md) identify original procedures, task adaptations, restricted variants and unsupported procedures.
