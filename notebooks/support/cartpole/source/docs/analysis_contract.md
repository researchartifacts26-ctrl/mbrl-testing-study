# Analysis contract and interpretation

`cartpole_revision.analysis.review(study_root, repetition=1,
output_dir=..., final=False)` reads committed evidence and creates a bounded
review export. It never invokes an experiment, creates a writer, modifies a
source artifact, repairs a commit, or starts native learning. The output directory
must be explicitly supplied and cannot be a production evidence/state directory.

Each new commit contains a small JSON analysis-state projection, bound to the
same identity, sequence and immutable manifest as the exact resume pickle. It
contains native summaries/decisions, status/reasons, execution totals/profile
and selected engine status/count metadata, including nested engine state.
Model tensors, optimizers, replay/archive internals and RNG objects remain only
in the exact resume state. `CommitStore.analysis_state()` checks the JSON
projection's manifest entry, byte count, SHA256, identity and sequence. Review
uses this method and never calls `restore()` or unpickles a resume state; hashing
resume bytes for integrity does not load their objects or import Torch.

The new commit manifest schema is version 2. Older commits without a projection
remain resumable by the experiment runner but are explicitly marked
`unsupported_analysis_state_schema` by lightweight review. There is no silent
pickle/Torch fallback and no read-only migration that rewrites experiment files.

## Evidence integrity and partial execution

Each job's HEAD is captured once. Analysis follows that immutable parent chain
even if another runtime publishes a newer HEAD during review. HEAD/manifest and
evidence chunk hashes, identity compatibility, committed file sizes, the latest
state checksum, exact execution IDs and duplicated scientific units are checked.
Corruption/conflicting identities are exported as integrity failures. Such a job
does not contribute a valid metric. Exact duplicate committed executions are
deduplicated and disclosed; duplicated exports cannot become extra repetitions.

Expected but unstarted or blocked jobs come from `workload_plan.json` and compact
job status files. Native preparation/population pipelines without a committed
result remain `not_executed`; a missing verdict is never represented as FR=0.
Frameworks are all visible even when some native prerequisites are missing.

The diagnostic manifest contains selected repetition, exact source identities,
captured HEAD hashes, export hashes and integrity findings. The ZIP filename
contains the selected repetition. At most 24 representative full execution or
validation-pair traces are included by default. Full raw evidence remains in the
experiment tree. The HTML report embeds its figures and is standalone.

## Exported tables

| Export | Meaning |
|---|---|
| `summary.csv` | All eighteen frameworks; code availability, committed/completed jobs and status counts. Conditions/controllers are not pooled into one FR. |
| `per_run_metrics.csv` | Each actual tester run, physical execution count, eligible episode numerator/denominator, exact failing configurations, semantic groups, censored TTF and actual N=300 prefix. |
| `failure_types.csv` | Multi-label physical failure and diagnostic/success counts, with primary-failure flags and denominators. |
| `fault_exposure.csv` | Observed component reads/changes plus independent matched clean/fault validation, including inactive/masked/ineffective/unresolved status. |
| `fault_discovery.csv` | Per framework/controller/condition/repetition, distinct seeded fault identities with at least one independently confirmed induced failure; repeated induced cases, inherited failures and unresolved confirmations remain separate counts. |
| `native_decisions.csv` | Native property, population, mutation, robustness and relaxation outcomes, retaining their own units and pending verdicts. |
| `native_truth_summary.csv` | False-positive numerators and denominators only where independent truth and alarm explicitly match in claim and unit. Unknown/noncomparable truth is counted separately. |
| `costs.csv` | Exclusive physical scopes, parent/child relationships, unique native/training assets, shared controls, persistence receipts and runtime-session lower bounds. |
| `efficiency_summary.csv` | All available completed-run cost observations, mean, SD and run bootstrap interval; expected ten-run count and missing timing count remain explicit. |
| `completeness.csv` | Expected/observed job status, blocked/missing/inconclusive native work and timing gaps. |
| `statistics.csv` | Run-level descriptive intervals and, only for a requested final review with complete counts, justified compatible-group tests. |
| `integrity.csv` | Hash, identity, duplicate/conflicting history issues. |

## Primary oracle and units

The primary common endpoint is physical CartPole failure before its 500-step
survival limit. A surviving time-limit truncation is success. The historical
return-below-350 diagnostic remains separate and is never used to turn every
timeout/truncation into failure.

A common-rate denominator requires an actual fresh physical execution, a full
eligible policy episode, no process/invalid-action error, and agreement with the
independent physical-state oracle. Incomplete surviving prefixes are not clean
successes. Native domains such as FS/MDPMorph property cases, STARLA sensor
episodes, pi-Fuzz reachable-state relations, AdaStop arm comparisons, and
tester-controlled setup paths cannot enter a reset-episode ranking simply
because part of their execution used a policy.

Native physical failure yield is a separately named event-per-charged-execution
quantity. It is not native adequacy, a population kill rate, or a shared
cross-framework FR. Native decision tables retain those source-defined claims.
`native_exact_distinct_failing_configurations` also retains independently
verified exact failing inputs in heterogeneous native domains, even when the
common-episode count is inapplicable. These configuration counts do not become
native property verdicts or seeded-fault discoveries.

## Diversity, fault catalogue and TTF

Exact failing configurations use the complete float64 physical start, elapsed
wrapper count, environment settings and full declared intervention, including
tester-controlled setup sequences. The recorded exact `input_id` is used when
available, with a canonical complete-input fallback. There is no
arbitrary decimal rounding. Repeating an episode does not create another exact
configuration or another root fault.

Generated failures under an injected component/planner condition can receive an
independent clean confirmation after the tester has consumed its ordinary
feedback. Analysis checks the matching subject, controller, request, oracle,
code identity, saved clean execution, byte count and SHA256, initial state,
physical truth and observed internal fault activation. A discovery requires a
verified failing faulty execution and a surviving clean execution at the same
generated input. Each seeded fault identity contributes at most one discovery
to a tester run, however many such failures it produces. A clean execution that
also fails establishes inherited failure, not discovery. Missing, mismatched or
corrupt evidence remains unresolved and cannot establish discovery. These are
conditional discoveries from the declared seeded catalogue, not inferred
counts of unknown real-world root causes. A bounded set of complete matching
clean/fault pairs takes priority in the representative-trace export.

The optional semantic grouping is the connected components of final physical
failure states under Euclidean distance ≤0.1 after scaling by
`[2.4, 3.0, 12π/180, 3.5]`. It is predeclared, order-independent and descriptive.
This grouping and multi-label physical fault types are distinct from the
catalogue of injected component/planner fault identities.

Classical APFD/APFDc are returned only by `apfd_metrics` for an explicitly
validated boolean ordered test×fault matrix with unique test/fault IDs. The
validation must establish independent fault truth, ordering and fault-specific
detection. Undetected catalogue faults make these classical values undefined;
fault coverage is still reported. No clipped score, invented detection position
or failing-episode-as-fault transformation is used. APFDc uses actual test costs.

The first verified common failure determines TTF in charged physical execution
order. No observed failure yields a right-censored observation at the actual
execution limit. Execution-time TTF is an observed marginal lower bound; total
TTF remains undefined unless complete setup/generation/recovery allocation is
established. Missing active time is never inferred from later wall-clock dates.

## Cost hierarchy and reuse

Execution-wall time is a parent scope. Inference/planning, simulator and other
execution timers are child scopes. They must not be added to their parent.
Committed job-active segments use exclusive interval lengths and session/segment
IDs. Cumulative totals may reconcile them but are not summed as additional work.

Shared native training assets are counted once by training ID, and evaluation
assets once by their full scientific identity. An exact-prefix reduced-budget
mutant carries inherited original learning cost as a lineage scope; that cost
is not counted a second time as physical learning. Its actual additional work
is separate. Indago's fitted predictor asset is likewise a one-time tester fit,
not base-agent retraining per consumer or repetition.

The analyzer reads unique assets under `assets/native`, shared Indago fit
receipts, job commit-persistence receipts, and runtime session statuses. If a
learner lacks a complete accounting trail for interrupted uncommitted time,
its saved cost is explicitly an observed lower bound. Simultaneous session wall
times are not summed and relabelled as campaign makespan. Shared setup is not
arbitrarily allocated to individual frameworks; any amortization must be
separately declared.

Audited job recovery receipts remain part of timing interpretation even when
the restored older commit had a closed segment or a completed status. Its
measured active time remains an observed lower bound; a separate unknown-time
cost and integrity note preserve the lost interval. Recovery never supplies an
invented duration or erases that missingness from a completed run.

Native learner invocation segments are read once by segment ID, including
unfinished invocations and completed inference-cache loads. Their wall timer is
the parent of learning, loading and persistence children. A completed learner's
cumulative costs are reconciliation values when those invocation segments are
available, not additional physical costs. Native recovery receipts preserve
unknown lost learning time. Unfinished score suites expose verified committed
case counts/costs and their observed cumulative wall lower bound. The final
canonical evaluation receipt supersedes these partial costs exactly once,
including the publication interval before progress cleanup; its timing-gap and
lower-bound flags survive completion.

Clean counterfactual controls under `assets/counterfactual_controls` are charged
once by their immutable artifact identity, even when several frameworks, faults
or repetitions consume them. Manifest reads and confirmation-evidence
verification are cached within the review. Full clean traces are retained only
for the bounded representative export; verified truth and identity summaries
serve repeated consumers. Compact native evaluation and CUSUM cost receipts
take precedence over their full-array evidence for cost-only inspection, so a
receipt and its source file never become two physical costs. Shared-asset costs
refer to the observed study cache; selecting one repetition does not arbitrarily
allocate the entire shared preparation cost to it.

## Statistics

The independent unit for common comparisons is an identified tester run,
conditional on its subject and declared assets. Adaptive episodes are never
treated as independent runs. Bootstrap intervals resample run metrics (2,000
resamples); one run remains descriptive with no bootstrap interval.

Final inference requires the expected ten valid completed observations and all
declared compatible frameworks, rather than a top-five subset. With explicitly
independent tester-trial metadata, analysis uses Kruskal–Wallis across complete
groups and all pairwise two-sided Mann–Whitney U tests, with Cliff's delta and
Holm adjustment across the complete pairwise family. These tests compare
distributions; a simple location interpretation requires additional shape
assumptions.

Friedman and paired exact sign-flip tests require a complete, unique common
block catalogue and `pairing_verified=True`. Equal repetition numbers alone
never establish pairing. Exact sign flips enumerate all 2^n signs for up to
20 matched blocks and require paired exchangeability/symmetry under the null.
Native p-values are never averaged, and shared original/mutant populations are
not multiplied by tester repetitions. Conditional mechanism results do not
remove the task/architecture confound of the seven-subject study.

## Verification

The analysis tests are development evidence. They check read-only source bytes
and modification times, partial/censored handling, corruption/conflicts,
duplicate exports, valid metric denominators, APFD/APFDc formulas, exact
sign-flip/Holm arithmetic, explicit pairing, all-framework completeness gates,
claim-matched false positives, and scientific-domain separation.
Additional tests cover repeated induced versus inherited failures, refusal to
accept a claimed induced result contradicted by the saved clean trace,
counterfactual corruption, single-read shared manifests, single-charge shared
controls, exact native setup identities, and compact-receipt cost deduplication.
Recovery regressions cover a restored closed/completed job with unknown time,
partial-to-completed native score publication without duplicate costs, preserved
completed-receipt timing gaps, and unique learner invocation segments without
double-counting cumulative reconciliation values.
Actual fitted GMBT and CureFuzz fixture tests verify that their saved resume
states still contain real Torch tensors and optimizer history, while review
succeeds with both `restore()` and `pickle.loads` disabled. A fresh-process test
also rejects every attempted Torch import and successfully reviews the fitted
GMBT fixture. Projection tampering and unsupported legacy-schema handling are
checked separately. These are development fixtures, not production results.
