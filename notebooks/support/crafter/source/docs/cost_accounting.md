# Recorded cost hierarchy and its limits

`crafter_revision.cost_analysis.cost_tables(config, production_runs)` reads saved
metadata and verified journals. It does not import a learner, load weights,
instantiate Crafter, fit a tester, or launch an experiment. Its scope is the
selected production runs plus all recorded shared calibration, development
profiling, independent validation, setup, and local native preparation for the
study. Shared preparation is not multiplied by the number of consumers or tester
repetitions.

## What the tables contain

| Table | Unit and interpretation |
|---|---|
| `cost_sources` | One unique journal or setup invocation, with observed elapsed time and completeness. |
| `cost_scope_components` | Each session's latest recorded exclusive components, with its parent and exclusions. |
| `cost_scope_totals` | Measured components by experimental stage and scope; separately reports included and excluded portions. |
| `cost_execution_counts` | Actual attempts, committed episodes, physical steps, and observed interrupted work. |
| `cost_episode_measurements` | Unique episode call measurements and setup-prefix counts; these are child details, not extra parent cost. |
| `cost_native_learning` | Unique training instances, cumulative measured exposure, snapshots, receipt timings, and historical imported assets. |
| `cost_setup_segments` | Inventory/staging, checkpoint loading/synchronization, cache publication, verification and measured recording overhead. |
| `cost_artifact_preparation` | Saved fitting/build durations, visible separately from the parent tester scopes that may already contain them. |
| `cost_exclusions` | Explicit overlap, nested measurements, interruption evidence and clock-boundary residuals. |
| `cost_coverage` | Missing history, incomplete timing and stage coverage. |
| `cost_summary` | Conservative resource-time and physical/imagination/update lower bounds, with an explicit unknown campaign elapsed time. |

The reader deduplicates journals by their identity and verified head and uses the
latest committed snapshot for each session ID. It reads the separate `reference`,
`profile`, and `validation` journal trees as well as the supplied production
journals. A repeated cache lookup is not a new physical execution. Source trace
arrays and giant checkpoint/replay files are unnecessary for this review.

## Parent and child measurements

An inclusive context clock is not an additional component on top of its exclusive
scopes. Episode call durations, artifact builder receipts, native backend timing
and parent timing can describe overlapping work, so they remain separately
identified. The parent `shared_preparation_wait` scope can contain a whole child
calibration run; it is not added to that child's cost. Artifact preparation
receipts can include nested environment or reference calls and are not added
again to tester preparation scopes.

For native learning, each instance's cumulative snapshots are combined by their
maximum observed counters and elapsed values, never by summing checkpoints.
Parent `native_learning` scopes can include initialization and final restoration
that the backend receipt excludes. Conversely, a durable learner receipt may
extend beyond the last saved parent session snapshot. Where an exact cross-link
is unavailable, `max(parent observations, unique local receipt observations)` is
a conservative lower bound for their union. The table preserves both original
measurements and does not call this maximum a complete elapsed total. Imported
historical learning assets remain visible with their measured preparation cost;
they are excluded from newly performed work in this campaign.

## Interleaved validation contexts

The fault-panel runner opens several condition contexts while using one resident
model. Their inclusive clocks overlap. New runs label an inactive context as
`validation_context_idle` and enter its active scope only for that condition's
evaluation, comparison and checkpoint operations. Idle overlap is excluded from
active-work totals. Older validation journals without this distinction retain
their raw measurements, but their potentially overlapping `tester_overhead` is
excluded from the conservative sum. Independently recorded per-context elapsed
times remain diagnostic values rather than campaign elapsed time.

## Setup, verification and interruptions

Each restore invocation now saves a unique receipt in
`metadata/cost_invocations/setup_restore`. Boundaries distinguish inventory and
staging, checkpoint load and synchronization, and inference-cache publication.
The compatible `restore_receipt.json` remains a latest pointer containing the
same invocation ID. A resident subject is returned without another restore.

Preflight records each verification invocation separately. Reusing its in-memory
gate preserves the original `verification_seconds` and
`verification_initial_seconds`; `verification_call_seconds` measures the current
call and `verification_reused` identifies the cache hit. Physical verification
probes are counted only when they actually run. The unchanged replay check now
reports the measured action count for both trials explicitly.

Receipts are published before a stage starts and after its observed boundary. A
killed runtime leaves an active/incomplete record with a known lower bound and
an unknown tail. A caught exception records its observed endpoint and failed
work status. Prior legacy latest receipts are retained before replacement where
available, but overwritten earlier installation, loading or verification history
cannot be reconstructed. The delivered experiment notebook also records every
dependency-setup invocation in this format, including an invocation that requests
a kernel restart after installation. An older installer receipt retains
latest-only coverage; repeated past installations are not silently assigned zero cost.

No duration is reconstructed from file modification times or calendar
timestamps. No sum of context clocks, CPU/GPU work intervals or worker durations
is labelled campaign makespan. `campaign_elapsed_seconds` therefore remains
null until a common supervisor interval is explicitly measured. Incomplete
native history, unclosed sessions, interrupted episodes and unrecorded standalone
inventory calls retain visible missing-coverage reasons.

The cost contracts use bounded development fixtures and synthetic monotonic
clocks. They verify double-count exclusions, latest-snapshot deduplication,
interruption handling, setup segmentation, preserved verification timing, and
explicit validation idle scopes. They do not execute or retrain the user's agent.
