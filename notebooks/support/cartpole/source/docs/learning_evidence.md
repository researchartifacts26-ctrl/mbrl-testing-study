# MuZero CartPole: native learning and statistical evidence

This document describes the CartPole learning methods and their development tests.

## Sources and entry points

The procedure descriptions use the six primary papers and the source contracts listed
below. Repository URLs and commits identify the source references. The MuZero network
uses the pinned MuZero-General source documented in its vendor manifest.

| Framework | Primary source and mechanism | Executable entry point | CartPole adaptation and required data | Statistical unit and limitation |
|---|---|---|---|---|
| AdaStop | [AdaStop](https://arxiv.org/abs/2306.10882), §§3.2, 4, Eqs. 7–9, Algorithm 3: cumulative absolute permutation paths, identity permutation, surviving paths, discrete alpha expenditure, step-down family | `frameworks.learning.AdaStopEngine`; `SequentialPermutation` | Compare independently reset episode-return scores for two fixed, identified controllers/checkpoints. Default 10 scores per arm per look, 2,000 permutation paths and a maximum 500 physical executions; stop when source procedure stops. Clean versus identical sham is an identified null. | One sequential score-law comparison, conditional on the frozen subjects. It is not an independent-training-population comparison. Non-rejection is not equivalence. Ties are treated conservatively. |
| F-Oracle | [Fuzzy Logic Guided Reward Function Variation](https://arxiv.org/abs/2406.19812), Eqs. 3–8, Algorithms 1–3: intended state/action policies, fuzzy reward variation, actual learning logs, compliance trend and post-convergence degradation | `FuzzyRewardPolicy`, `fuzzy_compliance`, `fuzzy_trend`, `execute_native('F-Oracle', …)` | Ten predeclared intended policies with 16 separated reference states including the reset origin. States use explicit physical scaling, nearest-reference membership has radius δ/2, actions use categorical equality, and reward is step membership. Each trial genuinely continues the recovered weights under that reward policy. | One reward-policy learning trial; final program-suite verdict after all required policies. Algorithm 2 uses state membership for filtering; the printed Eq. 9 uses a different filter. This implementation chooses the explicit Algorithm 2 and records this choice. Constant zero-support traces can pass the published trend rule and are flagged; a source “pass” is not proof of correctness. |
| CUSUM-RL | [Testing Stationarity and Change Point Detection in Reinforcement Learning](https://arxiv.org/abs/2203.01707), supplied v3, §§3.1–3.3, Eqs. 7–14: action-indicator sieve FQI, influence matrix and shared Gaussian multipliers across splits | `fit_sieve_fqi`, `cusum_sieve`, `execute_native('CUSUM-RL', …)` | A separately labelled exploratory transition dataset from the actual controller. Degree-two polynomial basis on scaled physical states, splits at predeclared episode boundaries, physical terminal masks, no artificial reset edges. Default primary statistic is empirical L1; no full-space supremum is invented from observed points. | One chronological dataset. The null concerns the environment's optimal Q function, not an internal stationary MuZero fault. Rank, conditioning, convergence, degenerate residuals and optimal-action ties are checked. The finite episodic split adaptation does not inherit an unproved continuing-trajectory asymptotic guarantee. Exact source online change-point localization is outside this declared offline assay. |
| AlphaTest | [Testing the Plasticity of Reinforcement Learning Based Systems](https://doi.org/10.1145/3511701), Algorithms 1–4 and §3.4: cheap multiplier determination, genuine continued adaptation, anti-regression, exponential candidates, binary frontier refinement and neighbour-interpolated heatmaps | `execute_native('AlphaTest', …)`, `_run_alpha`, `alpha_heatmap` | Original `masscart=1`, `masspole=.1`, declared upper domain `[10,4]`; actual cloned MuZero learning at every measured adaptation point; three independent continuation seeds per point; adaptation and regression predicates explicitly mean return ≥350. Those predicates are native-study settings, separate from the primary 500-step physical-survival oracle. | A search point with independent continuation blocks and a resulting frontier. Baseline must first satisfy the original-environment predicate. Dominance is disabled unless a specific monotonicity premise is declared. `validate_first` stops after one actual adaptation block, leaving the point pending. Interpolation cells are marked as estimates and never count as executions. |
| RLMutation | [Mutation Testing of Deep Reinforcement Learning Based on Real Faults](https://arxiv.org/abs/2301.05651), §III, Algorithms 1–2, §IV: real learning-program mutants, healthy-population boundary generation, source killing rules, nontrivial FOM selection and bounded HOM/subsumption | `execute_native('RLMutation', …)`, `_bounds_environments`, `source_gaussian_glm`, `mutation_relations` | Six selected first-order operators: RN, NDF, MTS, ILF, PAC and POC. Each is active in an explicitly identified continuation window. Ten matched original/mutant continuation pairs; common originals reused. Boundary environments vary cart/pole mass. At most two HOM combinations are created from FOM with nonempty, nonuniversal source killing sets. | Native population decisions across independent continuation blocks. Source Gaussian GLM/effect/power, population reward-ratio rule, and paired exact sensitivity remain distinct. Source GLM is inconclusive for unequal constant groups. The carried source artifact's Cohen-d-versus-ANOVA-f power discrepancy is disclosed by reporting both, not silently “corrected” away. |
| μPRL | [μPRL](https://arxiv.org/abs/2408.15150), supplied v1, Table II and §IV-B: paired training seeds, training-set replay, Fisher killing, weaker-original exclusions, likely-equivalence, triviality, mutation adequacy | `execute_native('μPRL', …)`, `muprl_pair`, `muprl_population` | Three supported source operator families: SDF target-discount changes, NEI continuation-budget reductions, SLS replay warm-up delay. Multiple prespecified configurations. Ten genuine matched continuation pairs; original/mutant reset sequences must be identical prefixes. The full original training-reset set is replayed for filtering. | A mutant configuration across genuine independent continuation blocks, then a test-suite adequacy score. Source two-sided Fisher is retained; paired McNemar is an explicitly separate sensitivity result. Weaker originals are excluded from the denominator; empty denominator means unknown. Non-killable means likely-equivalent only in this tested training set, not proved equivalence. |

## Actual MuZero continuation

`native_learning.MuZeroContinuation` trains a clone of the identified checkpoint. Its action targets are the actual MCTS visit distributions generated by `NativeAdapter.self_play`. It has recurrent unrolls, distributional reward/value prediction, a policy loss, n-step return targets, prioritized replay, importance weights, gradient scaling and optimizer updates. It saves complete model/optimizer/replay/RNG and pending-update state. Horizons, planning simulations and environmental physics remain controlled by the root's verified subject adapter.

The default proposed continuation is **100 episodes, 10 optimizer updates per episode after warm-up, batch size 32, unroll length 5, TD length 10, discount .99, Adam learning rate .001, weight decay .0001, value-loss coefficient .25, PER alpha .6 and beta 1, and a 200-episode replay limit**. These are declared new-program settings. They are not presented as recovered historical trainer metadata and are not proof that 100 episodes suffice for a given native learning question. Actual-device profiling and inspection of the workload occur before the notebook's native-learning switch is selected. Gradient clipping at 10 and absorbing-boundary loss masks are part of this new program's source identity.

The output unit is a continuation instance conditional on one pretrained checkpoint. Ten such instances are independent continuation seeds, not ten independent original base-agent trainings. Their common initialization and reused control populations remain explicit.

The historical checkpoint is not retrained or replaced. Full historical resumption would require matching source configuration, optimizer/replay, update counters and RNG history; this module makes no such claim.

### Operator sites

| Operator | Actual implemented site | Exposure evidence and exclusions |
|---|---|---|
| RN | Gaussian noise in real observed rewards used to construct training targets; probability .5 and standard deviation .5 by default | Saves the unmodified environment trajectory and separately the corrupted learning trajectory. |
| NDF | Discount 1.0 in continuation target construction | A learner-target mutation; the evaluation controller retains its declared identity. |
| MTS | Remove selected physical-terminal bootstrap masks and use an actual network value at the final physical state | The true terminal flag remains saved. The explicit final value prevents this operator accidentally becoming ineffective because a pre-zeroed target was reused. |
| ILF | Replace categorical cross-entropy head losses with squared error on predicted probabilities and target distributions | Actual gradients and updates change; no inference weight-noise substitute. |
| PAC | Replace the verified prediction-policy head's ELU/ReLU activations with tanh | MuZero-General uses ELU. A test confirms the actual policy output changes while the representation activation is retained. Missing activation sites block the job rather than generating an inactive mutant. |
| POC | Adam becomes SGD at the same declared learning rate | Actual optimizer program changes during continuation. |
| SDF | Specified discount changes in genuine n-step value targets | Explicit target-construction adaptation; it does not claim an inference-time planner fault. |
| NEI | Stop at the specified earlier completed episode/update boundary | The clean continuation saves genuine quarter/half-prefix checkpoints. Matching NEI configurations reuse those exact prefixes, with zero new training cost and provenance; no late restart impersonates a from-start mutation. |
| SLS | Delay the real replay warm-up/update start | A genuine replay-based learner parameter, not a disabled acting-time model head. |

RLMutation's full 11-operator library is not claimed. The selected six-operator panel covers reward/data, agent-target/loss and policy/optimizer sites. The unselected observation-corruption operators would require an intervention in the training environment's observation path, and a post hoc replay edit is not labelled as their native execution. The source NR operator has no matching reverse-return recursion in this forward n-step implementation. μPRL operators requiring entropy regularization, a Polyak target network, epsilon decay or an on-policy rollout-length parameter have no matching target here; they are not silently renamed to a different MuZero mechanism. The seven source proposed-only operators are not claimed as ports of the source's implemented-eight profile.

## Reuse, resumption and workloads

`native_workload_plan` gives the concrete job specifications/IDs, independent blocks, exposure bounds and consumers without running learning. F-Oracle's intended policy descriptors are deterministic and their exact IDs are available in the plan. AlphaTest and RLMutation additionally disclose outcome-dependent search/HOM bounds: the exact next job is materialized when its legitimate dependency is available, never guessed beforehand.

Training identity contains effective source/program, checkpoint, controller, seed, learner settings, reward policy, environment parameters, operator and exposure window. It does not contain the requesting framework or tester repetition. The six frameworks share the same native artifact root. Completed jobs load the final inference weights without deserializing optimizer/replay. Matching native evaluation cases share one content-identified result irrespective of consumer, while their original physical cost remains attached to the single producer.

Default first-block cost is not hidden:

- RLMutation: one clean continuation plus six genuine mutants, then training-reset replay; population decisions remain pending.
- μPRL: the matched clean continuation can be reused, with SDF/SLS jobs and exact prefix reuse for matching NEI settings. Training-reset replay is reused wherever identities match.
- F-Oracle: one intended-policy continuation and its actual compliance trend; the program verdict waits for the other policies.
- AlphaTest: bounded source multiplier evaluations, one actual adaptation block and its applicable regression evaluation; independent-block and frontier outputs remain pending.
- CUSUM-RL: actual auxiliary trajectories and tester fitting only.
- AdaStop: no subject learning; sequential independent evaluation scores only.

Native training, population replay, calibration, final testing and recovery have separate declared cost units. None is described as “covered” by the common 500 physical-execution episode cap. The script does not construct a ten-by-every-fault training cross-product.

`NativeJobRunner` keeps immutable genuine episode traces, a checksum-identified current checkpoint and its preceding valid checkpoint, plus required exact prefix checkpoints. A learning checkpoint includes pending optimizer-update work and all RNG states. Disconnecting during an uncommitted episode repeats that episode from the preceding reproducible boundary; committed optimizer updates are not repeated. Finished weights-only cache hits do not reload replay or optimizer state. Reused prefix costs are recorded as historical shared costs and zero new physical training, preventing double-counting.

## Verification and acceptance status

The local development tests use the real MuZero-General tensor network and expressly synthetic short trajectories. They check nonzero optimization, exact interrupted/resumed parameter equality at an optimizer boundary, native MTS target activation, PAC activation on the actual ELU policy head, exact NEI prefix reuse, weights-only cache hits, AdaStop sequential/resume equivalence, fuzzy state filtering/trends, source μPRL filtering/unknown denominators, CUSUM positive-control detection and support rejection, and shared training identities.

Checkpoint loading, controller settings and hardware compatibility are checked by the
notebook's runtime gates. Development fixtures test software behavior and are separate
from experiment repetitions.

### Recovery and cost records

Development tests cover first-block execution, continuation and analysis-only scheduler
paths for the four learning consumers. Repeating `validate_first` stops at the same
AlphaTest block. Recovery keeps a damaged native checkpoint and restores a valid
preceding checkpoint with a receipt. That receipt records rejected hashes, the recovered
episode/update boundary, repeated work and the observed timing lower bound. Lost active
time is recorded as unknown.

Every native invocation saves a compact cumulative cost segment at durable boundaries. Complete invocation wall time is a parent scope; learning, loading and persistence are children. A prior unfinalized invocation leaves a timing-gap receipt. CPU learning does not initialize or save unrelated CUDA RNG state. Exact optimizer resumption checks device type and parameter precision.

Native evaluation artifacts have compact `.cost.json` companions with stable model/case identities, case outcomes, physical execution count, measured cost, a raw-evidence pointer and SHA256. Their raw traces are verified once at creation/import/recovery and then guarded by size/mtime within the session. Compatible score-only reuse reads the compact outcome receipt rather than reloading all trajectory arrays. Uncommitted raw evidence without a receipt is preserved and that bounded unit is repeated; it is never accepted as completed work. Completed native reports are reused without rerunning fits or learning. CUSUM auxiliary trajectories also have compact cost receipts.

Generated test suites for μPRL may contain explicit request dictionaries with actual initial states and seeds, not merely seed integers. Such suites use `NativeAdapter.evaluate_cases` so mutation adequacy refers to the actual generated configurations. Their episode IDs incorporate evaluated model/training identity, preventing an original and mutant rollout from colliding simply because they share a reset seed.

`NativeJobRunner.training_history` exports genuine clean continuation history with the initialization checkpoint, final weight hash, episode index and actual update count before each episode. It marks that the initialization hash is a lineage identifier, not the weights used in every episode. Guidance trained from this history must target the final continuation subject or be explicitly declared transfer guidance; it cannot be presented as recovered historical training logs.

### Learning targets and mutation randomness

Nonterminal time-limit endpoints use their value bootstrap. Policy and reward losses
have separate masks, so a missing endpoint policy does not become a uniform training
target. Configuration-only mutation operators use no replay RNG draws. A development
test compares a separately executed shortened NEI run with the matching clean prefix
in weights, update count, replay priorities and RNG state.

`NativeAdapter.deadline` is an optional absolute monotonic deadline. A normal `SessionBudgetReached` control exception is raised at a committed boundary. The learner saves complete state before pausing; population evaluation saves each individual score episode; CUSUM saves auxiliary episodes, resumable FQI coefficients and multiplier batches. AlphaTest, F-Oracle and mutation loops check before beginning another native unit. This permits a graceful session pause without changing an episode's horizon or reducing search simulations. A running episode or optimizer/FQI update is allowed to reach its safe boundary, so the session can exceed the nominal deadline by that bounded in-flight unit and persistence overhead. Re-running the same configuration resumes unfinished native units without re-executing committed score episodes.

Unfinished optimizer resumption additionally checks a concrete numerical-execution fingerprint: accelerator model and capability (or CPU capability/model), Torch/CUDA/cuDNN versions, precision, deterministic/TF32 settings and thread count. A changed runtime is not silently asserted to reproduce exact optimizer history. Completed inference assets remain reusable without loading learner state. Original environment rewards are preserved separately from reward-policy and mutation-adjusted learning rewards.
