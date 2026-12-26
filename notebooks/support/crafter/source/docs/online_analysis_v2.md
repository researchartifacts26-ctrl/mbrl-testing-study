# Incremental saved-evidence analysis

The prospective notebook publishes compact reports as its existing tests finish. Reporting does not run an agent, reset Crafter, load model weights, reread trace NPZ files, or invent missing outcomes. It consumes episode and native-decision records already verified in the context's immutable journal.

## Integration API

Call `crafter_revision.online_analysis_v2.update_context(ctx, force=False)` after durable checkpoints. It publishes on its first call, then after 25 newly committed episodes or 120 seconds, whichever occurs first. Call it with `force=True` after the final status and session record are committed. Its optional configuration is `execution.online_analysis_options = {"enabled": True, "every_episodes": 25, "every_seconds": 120}`. The runtime additionally controls whether to call it through `execution.online_analysis`.

The function caches an accumulator on the context. A resumed context rebuilds once from its already verified in-memory journal, then processes only unseen request and decision identities. Repeated calls cannot duplicate episodes. It does not modify or checkpoint the journal. The runtime should record its reporting work in a separate cost scope and keep experiment evidence intact if an export fails.

Only the preparation/coordinator worker calls `rollup(config, make_figures=False)`, normally after completed jobs with a 120-second throttle, and once with `make_figures=True` at the end. This function returns a JSON-safe dictionary with report paths and counts. Its only run scan is `reviews/live_v2/runs/*/*/summary.json` inside the current study. It does not scan the parent experiment tree or reconstruct historical data from multi-gigabyte traces. Changing the reporting cadence is an execution convenience; the declared scientific profile and outcome definitions must remain fixed.

## Files

Every run writes to `reviews/live_v2/runs/<stage>/<run_id>/`. Production, reference, validation, and profiling remain distinct. Each owner writes its own files, using atomic replacement; `summary.json` is published last and is the coordinator's input. Every summary records its immutable journal head and record count. If interrupted during an export, the last published summary remains readable and can be regenerated without another environment execution.

| Per-run file | Evidence retained |
|---|---|
| `summary.json` | Identity, status, provenance, protocol/horizon, sufficient statistics, missing-data coverage and scope notes |
| `episode_metrics.csv` | One row per committed physical execution, with episode/case/trace identities, roles, observed outcomes, precursor categories, horizon records and costs |
| `native_decision_index.csv` | Decision and native-unit identities, source episode IDs, verdict, variant and supplied statistics |
| `native_claims.csv` | Separate positive, negative and unavailable counts for each claim, unit and native variant |
| `discovery_progress.csv` | Cumulative common failures, distinct failing cases and observed label diversity against charged physical indices, completed physical steps and observed execution-call seconds |
| `horizon_outcomes.csv` | Available/missing endpoints, deaths, common failures, return and new achievements at predeclared cuts |

Coordinator tables include `all18_availability.csv`, `run_metrics.csv`, native claims and horizon results by run, fault activation/component effects, common primary failure types, observed outcomes, precursor symptoms/events, execution issues, achievement attainment, and `stability_and_execution_cost.csv`. `report.json` identifies every source run head and any rejected summary. The two progress figures show completed-run common failure rates with observed run ranges, and overlapping descriptive outcome counts. They are generated from the compact summaries only. Missing optional Matplotlib is reported without corrupting the tables.

## Interpretation rules

Common task failure rates require an explicitly eligible, complete, tested-subject endpoint in the production search profile. Setup-only executions, comparison controls, native variants, and native-monitor endpoints are excluded. Administrative truncation can be an observed outcome while remaining outside the primary failure label. Resource depletion, health loss, repeated actions and absent progress are observable symptoms or temporal precursors. Their occurrence does not establish a root cause. Failure-evidence availability counts distinguish missing instrumentation from an observed absence of categories.

Native decisions retain their framework-specific claim and unit. A pairwise violation, population mutation verdict, sequential comparison, or temporal-property verdict cannot be pooled into one interchangeable alarm rate. An unavailable native verdict remains unavailable. The all-18 table supplies both planned prerequisite reasons and observed run status; its execution counters do not assert zero detection for an unavailable framework. No alarm automatically becomes a correctly detected injected fault. Activation and component-effect evidence are reported separately from behavioral failures and alarms.

The prospective h250 profile and its justification are written into reports. Shorter policy horizons reuse the observed prefixes of the same trajectories; they are not reruns of adaptive testers at those horizons. Death before a cut uses the failure-evidence module's absorbing episode-end convention. An alive trajectory without sufficient follow-up remains unavailable. Results from historical h540 studies or other scientific configurations are not merged.

Execution-call time is nested within broader invocation scopes. It must not be added again to those scopes. Seconds per measured execution use only records with a measured call time. Milliseconds per physical step use a numerator and denominator from exactly the same records having both time and steps. Missing interrupted tails remain unknown. `recorded_session_snapshots_closed` describes the journal snapshots; it does not imply that the report currently being published has finished. When reporting runs inside the runtime's analysis scope, `reporting_tail_unrecorded` is true, `invocation_timing_complete` is false, and total invocation time remains unavailable. The runtime's later final session commit records that analysis cost authoritatively. The compact summary retains an explicitly bounded earlier snapshot. Interrupted attempts consume physical budget but never manufacture a completed endpoint or an agent failure.

Stability is described by the mean, minimum, maximum and sample standard deviation across completed independent tester-run records, conditional on the fixed subject assets. Episodes within an adaptive tester are not treated as independent repetitions, and no episode-based confidence intervals are produced. Multiple completed identities for the same framework/condition/repetition suppress that aggregate until their relationship is resolved. Figures label the number of completed repetitions and use observed ranges, not confidence intervals. APFD and native fault-detection accuracy remain unavailable without their required fault matrices and matched independent truth.

## Verification

`python -m unittest tests.test_online_analysis_v2 tests.test_online_runtime_integration_v2` uses real immutable Journal commits and synthetic episode/decision records. The nine saved-evidence tests verify resume/idempotence, role exclusions, separate native units, missing-timer coverage, missing failure evidence, real component-delta field names, all-18 unstarted statuses, historical-study rejection, fixed-model and repetition-level aggregation, and interrupted-attempt accounting. Deliberately nonexistent trace paths ensure reporting never depends on replaying or rereading environment traces. Four integration tests exercise actual `RuntimeContext` checkpoints and finalization with `overnight_settings`, covering periodic publication, exact-key reuse, export-error recovery, coordinator throttling/ownership and analysis without restoring a subject. The finalization test verifies the distinction between closed recorded session snapshots and the unrecorded reporting tail.
