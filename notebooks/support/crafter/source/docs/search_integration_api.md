# Search-to-runner contract

All methods call `search.run_framework(ctx, state)`. The configuration builder
should merge `search.default_settings()` into `config['frameworks']` **before**
freezing the scientific configuration. This makes hidden method budgets visible.

Common case fields: `world_seed`, `agent_seed`, `max_steps` (the full unchanged
policy-suffix horizon), `action_prefix` (authentic forced actions),
`observation_transform` (only sensor channel). Native control fields:

| Field | Consumer and semantics |
|---|---|
| `setup_only: true` | SBF and π-Fuzz controlled exploration. Execute exactly the requested prefix; no policy suffix; never apply the common full-policy oracle |
| `native_candidate_type` | Declares a source-specific prefix domain; may extend to `episode.native_setup_max_steps`, never silently shorten the policy horizon |
| `setup_controller` | DLBT serialized learned MDP policy; call `choose_setup_action` after each observed state |
| `max_setup_steps` | DLBT bounded setup allowance, additional to the unchanged policy horizon; all steps counted |
| `native_monitor` | SBF native absorbing goal/death monitor; belongs to its separate diagnostic endpoint, not the common episode failure table |
| `verify_policy_consistency` | STARLA crossover replay must compare proposed and executed actions, and cannot assume synthetic crossover is a real policy path |

`choose_setup_action(controller, physical_vector, state)` returns a dictionary
with `action`, `state`, `target_reached`, `inconclusive`, and `reason`. Its state
is private to an episode. On target reach, control passes to Dreamer. An unsafe
or unreachable setup is inconclusive, not a policy failure.

Observation transformation `nr_heuristic` calls
`search_oracles.apply_nr_heuristic(image, spec, private_attack_rng)`. Its fields
are `magnitude` (random/observation/space), `direction`
(same/opposite/shared/independent) and normalized `epsilon`. The FGSM/PGD
transform retains the backend's exact same-carry and fixed-RNG gradient path.
No additive operation is applied to categorical action IDs.

Required saved evidence: `case`, `return`, `policy_return`, `length`, `valid`,
`process_error`, `oracle_eligible`, `failure`, `failure_types`, `final_health`,
`achievements`, `prefix_steps`, `setup_target_reached`, `trace_path`, and stable
IDs. Trace arrays include T+1 `semantic_state_features` (eight dimensions),
T `actions`, T `proposed_actions`, T `rewards`, T×17
`action_probabilities`, and actual full-state fingerprints. STARLA additionally
requires a source-valid T×17 `action_values` array and explicit capability; its
absence is not filled with actor logits.

Every `ctx.prepare` builder writes files below its provided output directory
and returns JSON metadata. The return value is a manifest dictionary with
`path`, `artifact_id`, `identity` and `reused`. The runner publishes immutable
files and checksums before recording the pointer. `ctx.latest_state` preserves
the last committed adaptive state when a later scientific prerequisite fails.
