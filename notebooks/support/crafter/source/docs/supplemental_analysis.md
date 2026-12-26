# Supplemental analysis of committed experiment evidence

`crafter_revision.analysis_extra.supplemental_tables(runs, metrics, discovery_truth, config)` returns CSV-ready rows. It uses the existing reader outputs and performs no environment execution, learner update, tester refitting, checkpoint loading, trace loading or experiment-state write. Duplicate run identities and incompatible joins fail explicitly.

## Measured cost effectiveness

For an eligible common-search run with complete timing and strictly positive measured marginal duration `t` seconds, the reported rates are:

- Failure yield per hour: `3600 * task_failures / t`.
- Distinct failing cases per hour: `3600 * distinct_failing_cases / t`.
- Physical execution throughput: `3600 * charged_physical_executions / t`.
- Eligible outcome throughput: `3600 * eligible_task_episodes / t`.

Repeated failing configurations increase failure yield but do not manufacture distinct cases. A measured zero failure count with valid positive duration gives a zero failure yield; missing timing, no eligible observations, native mixed units or a nonpositive denominator produce null with a reason. An observed elapsed lower bound never becomes an exact rate denominator.

The denominator is the existing framework marginal wall-time definition, excluding separately attributed shared-preparation wait and native learning. Cold campaign setup is not silently amortized. These rates describe observed work on its recorded hardware; they do not estimate campaign makespan or hardware-independent algorithm speed. A partial run can have a descriptive rate for its observed interval, but it cannot enter the complete-run association or Pareto comparison.

## Cumulative discovery curves

`cumulative_discovery_curves` contains one point per charged physical attempt. Controls, invalid executions and interrupted attempts remain in the execution count and measured cost. Task-yield counters include only eligible tested-subject outcomes in a common-search framework. Native population and formal-property units are excluded from these common curves.

The curve distinguishes committed episodes, eligible outcomes, controls, uncommitted attempts, task failures, distinct failing cases and observed failure-semantic groups. Curve points are dependent observations within one tester run.

Completed execution durations and recorded interrupted-duration lower bounds contribute to an explicitly labelled cumulative lower bound. An interruption with an unknown tail makes the exact cumulative execution time null. Inclusive framework wall-time points use the recorded completion-boundary observation flag; absent boundaries and missing elapsed tails remain null. Later notebook timestamps are not used to reconstruct elapsed time. The supplied curves do not extrapolate beyond the observed physical ledger or manufacture confidence intervals from adaptive episodes.

### Aggregate curves and uncertainty

`aggregate_physical_discovery_curves` reports the mean cumulative failure count and mean cumulative distinct-case count across exactly ten unique, complete tester runs with matching subject and scientific configuration. The default grid contains every 50 physical executions, the shared last reached prefix, and mandatory checkpoints at 300 and 500. A checkpoint unavailable in any one of the ten runs is retained as null with its reached-run count; nine completed observations do not become a ten-run estimate.

Pointwise 95% percentile intervals resample the ten whole run values, using 2,000 bootstrap draws by default. One saved run-resampling plan is reused across curve points, preserving their dependence. These are pointwise intervals, not a simultaneous confidence band. Constant empirical outcomes produce a labelled degenerate interval; this does not establish zero population uncertainty. At most 2,000 draws are accepted by this bounded analysis. Raw adaptive episodes are never resampled as independent observations.

`aggregate_time_discovery_curves` additionally requires matching recorded hardware/concurrency and a common contiguous observed wall-time prefix in every run. A missing boundary ends that run's usable prefix. Time-grid counts are right-continuous step functions of observed completed outcomes, starting at the known empty run origin and ending no later than the shortest supported endpoint. No linear outcome interpolation or tail carry-forward beyond observed follow-up is used. The grid contains at most 50 points by default. When common support cannot be established, the aggregate table contains explicit omission reasons and the per-run curves remain available. The time axis is summed observed active framework-invocation wall time, not calendar downtime or campaign makespan.

## Exploratory effectiveness–efficiency association

Two endpoint pairs are fixed for each search framework and condition:

| Effectiveness | Efficiency |
|---|---|
| Eligible task failure rate | Charged physical executions per measured marginal hour |
| Distinct failing cases | Charged physical executions per measured marginal hour |

Using physical throughput avoids directly correlating a failure count with a yield ratio that contains that same count. Outcome-dependent episode length, adaptive search paths and common denominators can still influence the relationship, so it remains an exploratory within-framework association rather than a causal speed claim.

Each test requires exactly the ten declared, unique, completed tester runs. Subject, scientific configuration, recorded hardware, concurrency profile, cost definition and observed physical exposure must match. Missing, unfinished, incompatible or constant-endpoint groups receive null results with reasons.

Spearman correlation uses average ranks. A deterministic Monte Carlo permutation of efficiency ranks produces a two-sided add-one p-value: `(extreme_draws + 1) / (draws + 1)`. The default is 2,000 permutations; `statistics.supplemental_permutation_resamples` can prospectively declare another positive count. The seed and attainable p-value resolution are exported. The null requires independent tester runs and exchangeable efficiency ranks, conditional on the declared subject and execution profile.

Holm adjustment retains the complete planned family of 11 search frameworks × 2 endpoint pairs per condition, including unavailable tests. No outcome-selected subset defines the family. No native p-values are averaged, and repeated use of a trained population does not create independent learner observations.

## Descriptive Pareto points

The two descriptive diagrams maximize either task failures or distinct failing cases while minimizing measured marginal wall time. A point is an observed tester run, not a framework average or an architecture ranking. Comparison is restricted to matching subject/configuration/condition, hardware/concurrency, cost definition and charged physical budget. At least two different frameworks must have compatible observations.

Dominance requires being at least as good on both axes and strictly better on one. Exact ties therefore do not dominate one another. Missing scope evidence or timing leaves Pareto membership undefined. A nondominated observed point does not establish statistical superiority or a universal preferred framework.

## Observed complementarity

Pairwise overlap tables distinguish four positive-set units:

1. Exact canonical case IDs with at least one observed eligible task failure.
2. Observed failure-semantic groups.
3. Independently verified component fault-instance IDs with an induced failure.
4. Independently verified positive case–fault units.

The table reports observed intersection, union, exclusive positive counts and Jaccard (`intersection / union`) when the observed union exists. An empty positive union is undefined, not perfect agreement. A framework with no eligible observations has an unknown overlap, not an empty negative set. The tables disclose whether observed repetitions and physical budgets match.

Component positives require matching source-case and fault identities, distinct independently replayed clean/fault episodes, verified replay and a behavioural induced-failure classification. Unvalidated source executions remain unknown even when another execution of the same configuration has been validated. Missing semantic evidence is counted explicitly. Shared subjects, controls and populations remain dependent evidence.

These are descriptive unions of **observed positives**. Their Jaccard values are not estimates of true fault recall, exhaustive fault overlap, probability of failure or expected counterfactual gain from combining testers. An absent positive means it was not observed in the available evidence; it does not prove that the case is safe or the fault undetectable. `truth_recall` and `true_fault_overlap` remain null because no exhaustive truth denominator has been established.

## Verification

`tests/test_analysis_extra.py` checks rate arithmetic and repeated cases, null denominators, control/interruption charging, missing elapsed tails, the complete planned multiplicity family, missing/constant/incompatible ten-run groups, shared-prefix run-level intervals, time-support truncation, strict Pareto dominance and ties, observed-set overlap versus unknown truth, duplicate identities and nonmutation of inputs. One test also uses the actual runtime journal and read-only reader. All physics and data in these checks are development fixtures, not production measurements.
