# CartPole search and robustness: source-to-code evidence

Implementation: `cartpole_revision/frameworks/search.py`, version `cartpole_search_v1`.
These are independent implementations of named, task-adapted variants. They are
not claims that the author's entire benchmark portfolio or every optional variant
has been reproduced. No production result from the user's checkpoint has been
executed locally. Development fixtures are explicitly separated in the tests.

## Six-framework evidence table

| Framework and source | Entry point and defining mechanism | CartPole adaptation and input prerequisites | Output / independent unit | Verified locally and material limits |
|---|---|---|---|---|
| **QD-Testing** — Mazouni et al., *Testing for Fault Diversity in Reinforcement Learning*, AST 2024, §§3–5, Algorithm 1; DOI [10.1145/3644032.3644458](https://doi.org/10.1145/3644032.3644458); supplied `QD_Testing.pdf` | `MapElites`: uniform initialization; selection from the archive; continuous configuration mutation; actual trajectory behavior descriptor; minimum-return replacement within a niche. | The declared descriptor is mean physical cart position and mean pole angle, not input novelty or a failure hash. A 50×50 grid plus explicit overflow niches is used. Initial states are four values in the declared reset domain (default ±0.05). Forty initialization executions leave 460 possible mutations at cap 500. | Real executed candidate; final archive elite is an additional native output. Tester repetitions, not trajectories, are independent repeats. | Minimum-return archive replacement, actual descriptor use, and pending-episode resume equivalence tested. This is the source's MAP-Elites variant; Novelty Search is not silently included. Descriptor coverage is behavioral coverage, not distinct injected faults. |
| **STARLA** — Zolfagharian et al., TSE 2023, Eq. 2–7, §§IV-C–F, Algorithms 2–3; DOI [10.1109/TSE.2023.3269804](https://doi.org/10.1109/TSE.2023.3269804); supplied `STARLA.pdf`; [author artifact](https://github.com/amirhosseinzlf/STARLA) | `STARLA`: Q-bucket abstraction; fitted Random Forest; reward, failure probability and certainty objectives; MOSA preference sorting, Pareto fronts and crowding; abstraction-matched trajectory crossover; actual sensor mutation; final archive replay. | MuZero **root action values** replace model-free action values under the separately identified MCTS controller. Policy logits are never passed off as Q values. RF data may come from actual initial-population executions, which the paper explicitly permits (IV-D5); genuine training episodes are optional supplementation. Single-class fit is reported inconclusive. A 40-episode population, 10 generations, 75% attempted crossover, tournament size 10 and bounded sensor standard deviation 0.005 are prospective settings. | Synthetic candidates are computation, never executed failures. Only actual replay produces a native candidate verdict; sensor-intervened executions remain a distinct condition. | Actual RF fit, grouped holdout diagnostics, source abstraction, MOSA and deterministic resume tested with fixtures. Head-only controller is ineligible for this Q abstraction. Learned policy-head probabilities or supplied planning probabilities identify the certainty quantity. Full source-native meaning for model-free Q values is an adaptation, not equivalence. |
| **Indago** — Biagiola and Tonella, *Testing of Deep Reinforcement Learning Agents with Surrogate Models*, TOSEM, §§4.1–4.3, Algorithm 1; DOI [10.1145/3631970](https://doi.org/10.1145/3631970); supplied `Indago.pdf`; [author artifact](https://github.com/matteobiagiola/drl-testing-experiments) | `fit_indago_asset` and `Indago`: class-weighted softmax MLP, failure-seeded hill climbing, largest-absolute-gradient coordinate saliency with gradient-directed mutation, actual selected-input evaluation. | Requires **genuine, chronological, provenance-linked training episodes**, including configurations and both outcome classes. Missing history is an artifact gap, not scientific inapplicability. The default filters the initial 30% within each training instance. Fit/validation/test split by exact initial configuration. The frozen fitted predictor is reusable across tester trials that declare the same source asset. | Executed selected configuration; held-out predictor confusion matrix is a separate diagnostic. Ten testers sharing a predictor are conditional tester trials, not ten fits or training populations. | Actual Adam/weighted-CE fitting, finite-difference saliency verification, grouped split identities, missing-history gate, and resume tested. The requested historical checkpoint alone does **not** supply the missing learning history. A new continuation history can only be used as a separately identified transfer/continuation condition. |
| **MDPFuzz** — Pang et al., ISSTA 2022, Algorithms 1–3; original author version [arXiv:2112.02807v4](https://arxiv.org/abs/2112.02807v4); [author repository and detailed algorithms](https://github.com/Qi-Pang/MDPFuzz); supplied PDF is explicitly the later replicability study | `MDPFuzz`, `OnlineGMM`, `sequence_log_density`: sensitivity-weighted corpus; actual neighboring executions; two full-covariance mixtures for states and state pairs; sequence density; incremental sufficient-statistics EM; lower-return or low-density retention. | Twenty initial seeds, with a charged actual neighbor probe for every retained seed. The same actual parent outcome is reused for sensitivity; it is never counted as a fresh execution. Fixed state scaling `[2.4, 3, 12π/180, 3.5]`, ten components, online rate 0.01, covariance floor 0.001, density threshold 0.01. Mixture initialization uses the first actual trace; this numerical initialization choice is declared. | All actual executions, with initialization/probe/mutation roles preserved. A discovered task failure does not by itself establish avoidability without independent solvability evidence. | Sensitivity requires a real probe; dual mixture dimensions, stable density, exact mixture restoration and tester resumption tested. Actual transition samples are retained. Density is calculated in log space without clipping densities to one. The source's bug claim needs solvable inputs; the common report must retain unknown solvability rather than invent it. |
| **pi-Fuzz** — Steinmetz et al., *Metamorphic Relations via Relaxations*, ISSTA 2022, Definition 2, Proposition 3, Algorithms 1–2; DOI [10.1145/3533767.3534392](https://doi.org/10.1145/3533767.3534392); supplied `pi_Fuzz.pdf`; [author artifact](https://github.com/Practical-Formal-Methods/pi-fuzz) | `PiFuzz`: random-walk pool, normalized Euclidean diversity filter, incremental pool reuse, BasicSeedBugOracle with a task-specific relaxation, and independent witness execution. | Reflection `(x,v,θ,ω) → (−x,−v,−θ,−ω)` with action complement `1−a` is a CartPole transition symmetry. Elapsed wrapper steps are unchanged. A successful mirrored episode provides an action-complement witness for the failed source. One hundred charged auxiliary walks of at most 25 steps build a reachable-state pool. The walk is a generator unit, never a shortened test episode. | Source/follow-up/witness case; walks are auxiliary physical executions. The domain is reachable physical states plus elapsed steps, and is kept separate from standard-reset-only endpoints. | Actual Gymnasium CartPole transition symmetry tested with mirrored actions to tight tolerance. Pending phases and resumption tested. A claimed avoidable failure remains unresolved if witness execution or symmetry check fails. Only the Basic oracle is selected; no artificial random padding on native pool exhaustion. |
| **NR-RL** — Liu, Lee and Sarkar, AI Open 5 (2024), §3.2 and Fig. 1; DOI [10.1016/j.aiopen.2024.08.005](https://doi.org/10.1016/j.aiopen.2024.08.005); supplied `NR_RL.pdf`; [author artifact](https://github.com/super864/Natural-Robustness-RL) | `NaturalRobustness`, `perturb_vector`, `perturb_observation`, `perturb_action`: nine black-box magnitude/direction profiles on each observation/action channel; paired clean and attacked executions; profile-specific return differences. | Default strengths 0.25, 0.5, 1 and 2; six starts per profile. Exactly 72 attack profiles × 6 executions + 6 shared actual controls = **438 physical executions**. CartPole's infinite observation velocity bounds cannot define finite perturbation widths: explicitly declared scales are used. Physical action direction is encoded as ±1, then projected with ties retaining the original action. | Paired attack profile conditional on a controller and shared control starts. It is a robustness measurement, not a native binary alarm or universal FPR. | All profiles, budget accounting, exact numeric formulas, projection ties and resume tested. Native FGSM/PGD/MAS actor-loss attacks are excluded: the source's continuous actor training objective is absent and MCTS/action projection is nondifferentiable. A differentiable surrogate-head attack would be a new separately named adaptation, not these native operators. |

## Exact engine/evaluator contract

`make_engine(name, settings, rng)` returns an engine with `ask()`, `tell(rows)`,
`done`, `status`, `blocking_reasons`, `native_decisions`, `diagnostics`,
`state_dict()` and `load_state_dict(state)`.

`ask()` returns either one request or `[]`. Calling it again before `tell()`
returns the identical pending request without advancing any RNG. A request has
`request_id`, `start`, `seed`, `role`, `kind`, and `elapsed_steps`. Commit the
physical evidence and the corresponding tester state together. A repeated
episode after interruption must be replayed from the same pending request and
must not duplicate a committed execution ID.

Every ordinary result contains its original `request`, `episode_id`, finite
`return`, boolean task `failure` and `success`, and `trace` with physical `states`
(initial state and all successors), observed `observations`, executed `actions`
and actual `rewards`. STARLA additionally needs step-aligned `q_values` and
`logits` or identified `policy_probabilities`. If outcomes are unknown because
of a process error, do not call `tell` with a fabricated task label.

Special requests:

- `kind="pool_walk"`: execute `walk_steps` from the exact physical state and
  elapsed wrapper count; use the policy for the whole walk when
  `walk_use_policy` is true, otherwise sample legal actions. Stop on physical
  termination. The resulting trajectory is an auxiliary generator execution,
  not a failed survival test. All real transitions are saved.
- `kind="witness_replay"`: execute exactly `action_sequence` on the specified
  physical start and elapsed count. Evaluate physical survival at the full
  remaining horizon. This is a constructive witness, not the tested policy.
- `kind="starla_mutation"`: preserve the candidate's action-consistent prefix
  using the same observation-only replay rule below, then apply the declared
  one-step `sensor_intervention` at its specified step and continue the actual
  controller. Save every real physical state and every substituted observation.
  A prefix that remains action-inconsistent must be marked as such.
- `kind="starla_replay"`: use each real physical observation first. If its
  selected action differs from `expected_action_sequence`, provide the saved
  candidate observation to the controller. If the action still differs, mark
  `replay_consistent=False`; never teleport the physical simulator state. The
  full actual execution determines the task outcome. Return a boolean
  `replay_consistent` and explicit override counts.
- `attack`: apply NR-RL's perturbation helper to the observation or selected
  physical-action direction at every step. Use a private attack RNG, separate
  from the controller RNG, so drawing attack noise does not shift controller
  tie-break streams. Return `changed_observation_steps` and
  `changed_action_steps` (actual changes after projection).

The initial-state bounds, source checkpoint/controller/fault identities, oracle,
and native settings must be included in the parent campaign identity. Cached
assets are not compatible merely because filenames match.

## Status and completion interpretation

`complete` means the declared execution cap was reached. `exhausted_native_pool`
means the native design completed its finite grid/archive/pool before the cap;
do not pad it. `blocked_missing_artifact` is different from `ineligible` and
from `inconclusive`. A blocked or inconclusive engine is stopped for scheduling,
but must not be counted as a completed scientific native result. When the cap
ends mid-pair, the pending native population/property verdict is incomplete
even though all committed physical rows remain available.

The N=300 prefix is calculated only when an actual ordered execution stream
reaches 300. Initialization and auxiliary physical executions remain charged,
and their role-specific denominators are shown. A 300-prefix is not relabelled
as a separately configured 300-budget method.

## Reuse and cost

All engines consume a resident subject provided by the evaluator. No network
loads or base-agent training occur in this module. Indago fitting is a unique
tester asset with its own hash, actual data provenance, split IDs and fit time;
it should be prepared once per compatible data/configuration identity. STARLA
RF fitting is conditional on its actual trial initialization, so one trial's
adaptive training data are not silently shared with another. Tree persistence
is numerical data, with no pickle loading. MDPFuzz's GMMs and all mutable
archives belong to their individual tester trial.

## Local verification record

`tests/search_mechanisms.py` contains 16 tests. They cover all six method paths,
native mathematical mechanisms, actual CartPole reflection semantics,
independent predictor gradient verification, and outstanding-request recovery.
Executed command: `PYTHONPATH=package python -m pytest -q tests/search_mechanisms.py`.
Observed result: **16 passed**. All policy/Q/training-history fixtures in those
tests are development fixtures, not reconstructed production evidence.

The original MDPFuzz paper was retrieved on 12 November 2026 from its author's
arXiv record, version 4 (11 April 2023), including Algorithms 1–3 and the density
equations; the supplied replicability study was not mistaken for the original.
The original pi-Fuzz author repository was checked for its wrapper/mutator/
oracle separation and requirement for a task-specific relaxation.
