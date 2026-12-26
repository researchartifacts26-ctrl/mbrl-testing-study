# Crafter v2: observed outcomes and temporal symptoms

## Scope

`failure_evidence.py` reads scalar arrays already collected by the episode
executor. It makes no environment/model call, changes no random state or action,
and does not modify the existing common-task oracle. This is richer evidence for
interpretation and failure diversity, not a newly certified root-cause oracle.

The episode result contains a compact `failure_evidence` object. Aligned compact
transition columns are retained in the compressed NPZ trace. Thus ordinary
online analysis can consume committed sufficient statistics without reopening
images, weights or full traces. Source input arrays remain unmodified.

## Three separate categories

| Category | Recorded labels | Meaning |
|---|---|---|
| Observed eligible policy outcomes | `death`, `administrative_truncation`, `no_new_achievement`, `achievement_below_threshold` | Endpoint facts under the declared policy-phase contract. Truncation alone is not a task failure. |
| Temporal symptoms | `health_loss`, `food_depleted`, `drink_depleted`, `energy_depleted`, `repeated_action_without_observed_progress`, `achievement_stagnation` | Measured trajectory patterns. These are not added to common-task failures or native alarms. |
| Execution/setup issues | `execution_error`, `numerical_error`, `action_domain_error`, `setup_only_no_subject_test`, `setup_target_unreached`, `terminated_during_setup`, `native_monitor_endpoint_outside_common_horizon`, `incomplete_or_invalid_common_test` | Invalid/unavailable common comparisons, distinct from agent-task failure yield. The original exception and phase remain available. |

The existing common oracle remains the authority for `result.failure` and
`result.failure_types`. The nested evidence has explicit naming/scope so generic
analysis cannot silently combine resource symptoms, truncations and native
alarms into a new failure rate.

## Precursors and death cause

Each successful transition records its health delta, post-transition survival
resources, position change, newly unlocked achievement count, and event bit mask.
The already saved inventory/position/action arrays give the full before/after
context. Aggregates additionally count health loss when food, drink or energy
was already depleted **before** that transition. These are temporal associations.

`death_cause` is `unresolved` when death is observed and `None` otherwise.
`direct_damage_mechanism_observed` is false. We do not intercept or replace native
damage functions, and therefore do not assert that depletion, combat, sleep or
any other co-occurring condition caused the death. A causal death-type label
would need separate event-level mechanism evidence or validation. No number of
distinct such symptoms is presented as a number of underlying defects.

Counts cover transitions, including the final transition. They are not all
strictly preterminal events. The trace's physical/policy steps and phases permit
later explicit temporal filtering without new simulator execution.

## Declared diagnostic windows

Recommended configuration (read via `config.get`; root controls scientific
configuration identity):

```python
failure_evidence = {
    "schema": "crafter_observed_outcomes_v2",
    "policy_horizons": [100, 150, 200, 250],
    "repeated_action_window": 20,
}
```

The effective achievement stagnation window is the existing
`oracle.stagnation_window` (200 by default). Repetition means the same **executed**
action for the declared number of consecutive policy transitions with no observed
position change, positive inventory change, or newly unlocked achievement.
These mechanically described patterns can include legitimate behavior; neither
pattern alone establishes an agent defect. Setup actions do not contribute to
policy repetition/stagnation counters.

## Horizon summaries

Requested positive cuts no greater than the live horizon are recorded, plus the
live horizon itself. Each summary includes return, health, named and counted
**new** achievements since policy handover, death and administrative-cut status.

- A death before a cut is a fully observed terminal outcome. No post-death actions
  or achievements are invented; the episode ended at death.
- A still-alive trajectory shorter than the cut lacks follow-up and is marked
  unavailable rather than counted as survival or success at that cut.
- If the source episode is invalid/ineligible, its observable prefix can remain
  available diagnostically, but `common_task_failure` remains null and primary
  comparison labels are empty. `source_episode_oracle_eligible` is explicit.
- Achievements already unlocked during setup are not policy progress.
- An attempted action with no successfully recorded transition is counted as an
  unmatched proposal/selection, never fabricated into the transition arrays.

These are summaries of one executed trajectory. They do not recreate the corpus,
return feedback, future input choices or effectiveness of an adaptive testing
campaign run at a different live horizon. The new 250-step profile also cannot
provide 300/540-step follow-up or establish competence on later crafting goals.

## Compact trace schema

Original trace columns are retained. Additional columns are:

| Column | Alignment |
|---|---|
| `evidence_physical_step` | Successful transitions, numbered 1..N |
| `evidence_policy_step` | Successful transitions; zero during setup |
| `evidence_resource_state` | N+1 state rows; health, food, drink, energy |
| `evidence_health_delta` | Successful transition health changes |
| `evidence_new_achievement_count` | New distinct achievements per transition |
| `evidence_moved` | Whether position changed |
| `evidence_event_mask` | uint16 bits defined by `EVENT_BITS` |
| `evidence_repeated_action_run` | Consecutive no-observed-progress same-action count |
| `evidence_steps_without_new_achievement` | Policy steps since latest new achievement |

Full latent/RSSM tensors are not introduced. The FS reader separately distinguishes
available actor/projected-feature evidence from unavailable full tensors.

## Verification and limitations

`python -m unittest tests.test_failure_evidence_v2 -v` passes 12 synthetic tests.
The tests include exact same fake-executor action history/hash/oracle outputs with
a deliberately failing diagnostic, aligned setup/policy accounting, death versus
censoring, incomplete follow-up, no mutation of inputs, and compressed NPZ
roundtrip with `allow_pickle=False`. No real Crafter environment, model inference,
weights, training, or live reset is used by these tests. Live integration remains
part of the notebook's real preflight/validation gate.
