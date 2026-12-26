# Evidence schema and interpretation

All JSON is finite: undefined values use null and a reason. Numeric trace arrays may retain an actually observed nonfinite value as error evidence; they are never converted into a successful episode. Schema version1 is frozen with the release and prospective configuration.

## Stable identities

| Field | Unit |
|---|---|
| study_id, scientific_config_id, source_id | Protocol/source identity |
| model_id, baseline_model_id, checkpoint tensor identity | Actual restored learned subject; never a training-instance ID alias |
| run_id, tester_rep | Independent tester trial, or explicitly marked native execution anchor |
| training_instance_id, training_seed, independent_block | Actual independent learning asset |
| original_mutant_pair_id, population_verdict_id | Native matched pair and population decision |
| fault_instance_id | Declared model/component/operator/magnitude identity |
| dataset_split_id | Calibration, genuine learning history, chronology or validation split |
| case_id, stochastic_trial_id, episode_id, request_key, attempt_id | Physical configuration, stochastic evaluation, logical result, request and charged physical attempt |
| decision_id, unit_id, claim | Native decision and its exact truth/analysis unit |

## Episode evidence

Each committed result retains the complete case, world/agent seed, action prefix or adaptive setup controller, environment identity, initial/final state witnesses, actual action-history hash, observation intervention, actual/effective and experiment conditions, tested-subject/control/native-variant role, validity, oracle eligibility, primary/diagnostic/behaviour labels, return/policy return, whole/policy length, complete/start/newly unlocked achievement values, inventory, fault activation and physical cost counters.

`trace_path`, `trace_sha256` and `trace_bytes` point to compressed NPZ evidence. Arrays include physical and observed RGB images, proposed and executed actions, actual/base rewards, actor probabilities, fixed latent projection, semantic physical-state descriptors, full state/RNG/history fingerprints, inventory, achievements, positions and termination flags. A JSON sidecar holds the feature keys, activation sequence and oracle evidence. Full fingerprints are identity witnesses, not an environment restoration API.

Tester state, pending requests, fitted-artifact pointers, private RNG and native decisions are committed in a hash-linked journal. HEAD and previous HEAD are compact. Monitoring reads a small status file rather than rescanning the history. Cache-hit results are not fresh executions. Interrupted attempts are separately charged and never given a task-failure label.

## Timing

Each invocation has observed elapsed segments, exclusive scopes, hardware identity, worker ownership and completion/missing-tail status. Episode records include ordered physical execution index and observed inclusive time to completion. First-failure timing is exact only when all preceding segments are observed. Inference/environment timers are children of physical-execution time; they are not added again. Setup, shared preparation and native training are visible and separate from marginal testing. Elapsed downtime between sessions is not active compute time.

## Review products

The selected-repetition export includes completion, per-run metrics, failure types, semantic diversity, state-cell counts, native decisions, native outcomes by subject/role, claim-specific false-positive numerator/denominator/unknown counts, independent panel evidence, matched discovery truth, verified component-detection summaries, oracle sensitivity, all eligible final comparisons and representative raw traces. Incomplete histories and incompatible identities remain visible. Ten observed adaptive episodes are not ten independent tester repetitions.

APFD/APFDc are null with an explicit reason unless a justified distinct-fault catalogue and common ordered detection matrix are supplied. No-failure TTF is censored. Unknown truth is excluded from known-negative/known-positive denominators and reported. The diagnostic ZIP is a read-only review export, not a complete worker state suitable for resuming production; full raw evidence and native checkpoints remain in the owned result tree.
