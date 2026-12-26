# Analysis scope

`final_table_sources.csv` maps all 120 tables in Online Resource 2 and the nine empirical manuscript tables (Tables 3–11) to saved data and calculation routes. Manuscript Tables 1–2 describe the study and protocol. The map uses repository-relative source paths; `{analysis_output}` is the output directory selected in N08.

The calculation and final-document status columns have different meanings. A source mapping identifies available evidence and code. A successful route receipt confirms the comparisons named in that receipt. It does not establish that every cell of every final table was checked or that the original episodes were replayed. The map records these distinctions explicitly. Validation paths identify files written by the corresponding analysis route.

Named final-PDF checks cover all 120 Online Resource 2 table families: R1's protocol and count fields, R2's qualitative scope, and the 118 numerical tables. All checked non-interval values, counts, native statuses and denominators match the mapped data outputs. The map's `final_pdf_*` columns keep matching fields, recorded-only intervals, missing interval procedures and differing interval cells separate. A field check can refer to a scalar, a displayed interval pair, an identifier or a status; these totals are not counts of unique numeric observations.

The final manuscript table route checks the selected values for Tables 3–5 and 8–11 against the final manuscript targets. Table 6 is covered by the computational-cost figure route; Table 7 uses the saved repetition vectors. The stability route also checks the final saved summaries used in Online Resource 2, Tables R70–R80. CartPole's separate matched-case route checks Tables R109–R110.

## Interval procedures

Final Online Resource 1 supplies the interval methods, seeds and resample counts. R8 and R11 are now recalculated using the unchanged original LunarLander and Crafter functions with those settings. All 42 Figure 3 means and 37 applicable interval pairs agree at publication precision, and Figures 3–7 are generated. The exact historical final calling script has not been retrieved; this verification uses the recorded observations, original functions and published protocol.

The same approach reproduces all ten R82 failure-label interval pairs and the fifteen R107 pairs for QD-Testing, Indago, MDPFuzz, GMBT and CureFuzz. Their actual eligible denominators are preserved, including 499 matched MDPFuzz cases per repetition. The 26 December targeted check reproduced 41 R82 fields and 120 fields for the five-framework R107 scope. The recorded endpoints are comparison targets, not inputs to the calculation.

The following final intervals remain numerically unresolved. The documented method and available calling settings must be reconciled with the reported endpoints. Final executed calling code may help establish provenance, but the historical caller itself is not required when the documented calculation can be faithfully reproduced:

| Configuration | Online Resource 2 tables | Unresolved scope |
|---|---|---|
| Taxi | R105 | Matched newly failing-rate intervals |
| Connect4 | R83; R107, STARLA only | Tactical-label intervals and the three corrected STARLA matched intervals |
| Cartpole | R102 | Seventeen non-clean interval cells differ under the retained original group-seeded procedure |
| LunarLander | R84; R108 | Failure-type and matched newly failing-rate intervals |
| Crafter | R87; R88; R111 | Failure-type, symptom and matched newly failing-rate intervals |
| Pendulum | R112 | Matched-rate resampling within execution batches, including the original caller's label/seed binding |

The compact CSVs retain the observations, means, counts and denominators. The earlier fixed-procedure audit checked 159 interval pairs: 184 of 318 displayed bounds matched and 134 differed. Those checks are preserved in `validation/additional_intervals_20261225/`. They are not a search over alternative random seeds, row orders or estimators. R102's seventeen differing interval cells are a separate check. For R112, the source helper derives its random state from a version and caller label; the final matched-rate caller is still missing, so a new label or replacement seed is not introduced.

N08 reports process completion separately from full scientific reproduction. A route can finish its supported calculations while final supplementary interval differences remain. Figure 7 uses matched counts and means; generating it does not establish reproduction of all supplementary matched-rate intervals.

`final_table_sources.csv` retains the dated final-PDF audit columns and adds current protocol-update columns. Historical receipt counts describe their original scope. The current calculation receipt is `validation/reporting_update_20261226.json`; the affected table families and reporting sources are listed in `remaining_final_reporting.csv`. Additional final calling code may help reconcile the differing values. No new experiment or large episode upload is required for this analysis item.

## Evidence and eligibility

- **Analysis units.** Task FR is calculated within each eligible tester repetition and then averaged. CartPole controller profiles remain separate. Native decisions use their own claim and unit. Unresolved outcomes do not enter resolved-outcome denominators. Unsupported, unavailable and inconclusive outcomes remain explicit.
- **Statistics.** The original test functions, planned multiplicity families and comparison eligibility remain in use. Stability uses sample SD across tester repetitions of a fixed subject. Pendulum comparisons preserve their matching execution batches and runtime settings.
- **Taxi native references.** AdaStop's reward and minimum reference classifications are recalculated from the saved exhaustive subject/reference return censuses using the original comparison. This checks the retained truth labels without fresh policy execution, trajectory replay or a full journal-chain audit.
- **FrozenLake.** GMBT remains descriptive. Matched outcomes use one repetition per framework and condition; no repeated-run CI is claimed. Input overlap uses distinct-state counts and the 53-state domain: exact overlap is calculated only where those counts identify it. The separate successor/reward μPRL populations are reaggregated from retained blocks; the other native population outcomes remain saved procedure results.
- **CartPole.** Clean counterparts were recorded for injected failures only. New-failure rates use all eligible injected tests within a repetition. The incomplete QD-Testing action-swap comparison retains its unresolved status and available partial counts. The restricted CureFuzz value-sign cap is preserved. These records cannot count prevented failures.
- **Input identities.** LunarLander and Crafter overlap calculations retain the documented distinction between recorded input identifiers and independently verified complete physical/setup payloads. Missing payload verification is not converted to a claim of exact physical equivalence.
- **Costs.** Timing outputs retain their recorded activity and completeness scope. Nested inference time is not added to episode time; shared or reused work is not counted twice. Missing timers remain unavailable.
- **Trace verification.** CSV reaggregation validates saved measurements and their calculation. It does not imply a fresh replay of all trajectories, fault oracles, training processes or native decisions. Per-route receipts state any additional checks performed.

The authoritative definitions and qualifications are in `supplementary/Online_Resource_1_Experimental_Settings.pdf` and `supplementary/Online_Resource_2_Detailed_Results.pdf`. The framework scope files in this directory distinguish original procedures, adapted implementations, restricted variants and unsupported procedures.
