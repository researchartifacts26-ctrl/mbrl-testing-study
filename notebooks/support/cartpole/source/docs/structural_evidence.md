# Structural and generative methods: CartPole implementation evidence

This document distinguishes executable implementation, development verification,
and scientific applicability. The development checks use real Gymnasium 0.29.1
physics and an explicitly identified fixture controller. They do **not** establish
that the user's checkpoint loaded, that its MCTS configuration is historical, or
that a production campaign has run.

## Source-to-code evidence table

| Framework | Primary source and entry point | Implemented mechanism | CartPole adaptation and supported conditions | Prerequisites and native unit | Verification and limitations |
|---|---|---|---|---|---|
| DLBT | Tappler and Aichernig, *Differential Safety Testing of Deep RL Agents Enabled by Automata Learning*, supplied `DLBT.pdf`, sections 4.3-4.5, Algorithms 1-2; [author artifact](https://github.com/mtappler/dlbt-smb-rl). `DLBTEngine`, `learn_dlbt_model`, `synthesize_reachability`, `setup_action`. | Actual AALpy IOAlergia MDP learning from executed policy traces; maximum-reachability policy synthesis; online model tracking with nearest-observation fallback; physical setup followed by the tested policy; Fisher exact differential safety decisions. | Four predeclared physical risk regions, a four-dimensional observation abstraction, and clean-versus-current-condition arms. Compatible clean, sham, historical-head and verified-planner component conditions are separately identified. Setup termination is inconclusive. Statistical interpretation is conditional on the frozen policies. | AALpy 2.0.0; full physical states/actions for identified learning episodes; both identified controllers. One conditional safety trial or one differential policy-pair decision. | Development checks execute IOAlergia and actual setup/suffix mechanics. The corrected inference uses fixed alpha allocation over goals and maximum balanced looks; source-style unadjusted crossings are diagnostics. Unreached goals are inconclusive. No universal FPR or safety equivalence follows from nonrejection. |
| SBF | Tappler et al., *Search-Based Testing of Reinforcement Learning*, [IJCAI 2022](https://doi.org/10.24963/ijcai.2022/72), supplied `SBF.pdf`, sections 3-6 and Algorithms 1-3. `SBFEngine`. | Physically replayed depth-first action-tree search, backtracking and boundary extraction; interval and action-combination safety suites; actual insert/remove/change/append mutations and crossover of action traces; normalized coverage/reward fitness; fresh reference-versus-policy performance pairs. | Goal is survival to the unchanged 500-step horizon. A declared, untrained pole-balance expression orders DFS actions; it is independent of the subject network. Each root-to-terminal path is a physical execution. Tester-controlled traces, safety suffixes and performance comparisons retain separate roles. | Reproducible physical start and elapsed-step handling; tester prefix execution; full traces. Native units are DFS paths, boundary safety suffixes, fuzz traces and matched performance comparisons. | Development check finds a 500-step physical reference and executes fuzz/performance stages. Empty boundary suites remain empty; no unrelated tests pad them. A search cap or missing reference is a resource/search outcome, not scientific inapplicability. Bad-branch propagation applies only to the actually explored binary replay tree; no continuous-state safety proof is claimed. |
| GMBT | Li et al., *Generative Model-Based Testing on Decision-Making Policies*, [ASE 2023](https://doi.org/10.1109/ASE56229.2023.00153), supplied `GMBT.pdf`, section III, Eq. 6 and Algorithm 1; [author artifact](https://github.com/lizhuo-1994/mdp_testing). `GMBTEngine`. | Real denoising diffusion fitting and reverse sampling, normal/generated execution schedule, terminal-cell counts and novelty feedback. Corrected profile fits a differentiable input-to-novelty surrogate from actual executed samples and backpropagates its predicted novelty through the denoised sample into the generator. | `corrected_surrogate_guidance_v1` is an explicit study adaptation. `source_detached_guidance_v1` reproduces the absence of a guidance gradient as a diagnostic, using this package's standard DDPM; it is **not** bit-for-bit replication of the author's nonstandard diffusion code. Conditions cannot share fitted guidance unless subject, controller, fault and fitting-data identity match. | PyTorch; genuine normal/generated cases under the identified subject. Native output is an executed generated test, with fitting stages and normal cases separately identified and charged. | Development tests verify fitted weights, reverse generation, nonzero corrected guidance gradients, zero detached gradients, exact pending-request recovery and optimizer restoration. The original discrete novelty count does not supply an end-to-end derivative. The correction cannot be presented as an unchanged native author algorithm. |
| CureFuzz | He et al., *Curiosity-Driven Testing for Sequential Decision-Making Process*, [ICSE 2024](https://doi.org/10.1145/3597503.3639149), supplied `CureFuzz.pdf`, Algorithms 1-3 and Eq. 2; [author artifact](https://github.com/soarsmu/CureFuzz). `CureFuzzEngine`. | Fixed randomly initialized target network, genuinely trained RND predictor with per-state online updates, trajectory-average curiosity, reward/curiosity/robustness energy, weighted corpus selection, bounded mutations, real terminal-state robustness probes, failure and interesting-seed retention. | Physical CartPole termination is the crash oracle; return below 350 alone is not a crash. Inputs remain in the declared reset domain. State scales and energy coefficients are explicit. Each robustness probe is another charged physical execution. | PyTorch, full trajectories, genuine seed/probe outcomes. Native unit is a mutated seed with its actual robustness probe; search, initialization and probe roles remain distinct. | Development test confirms target weights never change, predictor weights do change, seed/probe accounting, and resume with full optimizer state. RND is tester fitting, not MuZero training. Source-paper mechanisms take precedence over artifact deviations. |
| FS | Varshosaz et al., *Formal Specification and Testing for Reinforcement Learning*, [PACMPL/ICFP 2023](https://doi.org/10.1145/3607835), supplied `FS.pdf`, section 5.1, Eqs. 17-20; section 5.2, Eq. 29; limitations/future work in section 7. `FSEngine`, `cartpole_physics`. | Executable generic problem/observation/initial-state/transition-domain and action-domain properties, plus a separately identified CartPole-specific physical transition specification and finite-reward property. | These native **problem-property** tests apply to this continuous task. The independent scalar physical transition specification tests simulator/plumbing behavior. It is not an oracle that equates MuZero latent dynamics with physical state transitions. | Full float64 physical state trace, actual action/reward/observation traces, declared physical parameters. Native unit is one property case. | Real Gym physics agrees with the independent scalar specification; a changed physical successor triggers a violation. The paper's BDL/TD-update distribution oracle and epsilon-greedy selection law are **scientifically inapplicable** to MuZero's supervised recurrent optimizer and MCTS selection; this is recorded explicitly, not replaced by a fake Q update. Neural update/property extensions are not attributed to FS. |
| MDPMorph | Li et al., *MDPMorph: An MDP-Based Metamorphic Testing Framework for Deep Reinforcement Learning Agents*, [full ISSRE 2025 paper](https://valerio-terragni.github.io/assets/pdf/li-issre-2025.pdf), section III and MR2/MR4/MR5. `MDPMorphEngine`. | Actual identical-input, matched-randomness source/follow-up executions; reward-progress checks at observed different prefixes (MR2); full state-sequence repeatability (MR4); full reward-sequence repeatability (MR5). Each pair uses two physical executions. | Deterministic CartPole/controller profile with predeclared numerical tolerances. Positive unit rewards justify the narrowly specified MR2 comparison. MR4/5 test conditional repeatability. A consistent but badly performing deterministic policy can satisfy these relations. | Verified deterministic inference, restored controller RNG where relevant, physical starts and full state/reward traces. Native unit is one metamorphic pair supporting separately reported relation verdicts. | Tests verify between-member recovery, identical starts/seeds, two-execution charging, and state perturbation detected by MR4 while MR5 remains unchanged. MR1/3 are not enabled without an independently justified smoothness/threshold condition; discrete argmax/MCTS decisions can change near action boundaries. No nine-relation or learned-threshold claim is made. |

## Implementation choices and scientific boundaries

### DLBT

The first 40 executions are genuine automata-learning episodes, alternating the
clean and current-condition controllers. They consume the same 500-execution
allocation. Four predeclared goals correspond to pole-angle and cart-position
risk regions. Physical setup uses the learned stochastic model's reachability
policy. A maximum of 250 setup steps and 20 tested-policy steps define the
**native conditional-safety assay**, not a shortened complete-task endpoint.
The environment's actual 500-step elapsed-time limit is retained throughout.

The runner must report `setup.reached`, `setup.reason`, `setup_terminated` and
`policy_steps`. A failed or unsupported setup is never a policy-suffix failure.
The learner, learned rows, reachability values and policy, nearest-observation
fallback counts, conclusive/inconclusive trials, raw p-values, allocated alpha
and per-arm failure/pass counts remain inspectable. Alpha is conservatively
allocated across all predeclared goals and possible balanced looks.

Learning episodes from a changed subject/controller/fault are not compatible
with a different model identity merely because the physical environment is the
same. Within a job, the fitted automaton is persisted and not relearned on resume.

### SBF

The native search operates on a fixed legitimate reset configuration per tester
trial. It explores actual action paths, with root replay for backtracking. The
action-order expression is `angle + .18*angular_velocity + .015*position +
.03*velocity`. This is a declared heuristic to order binary DFS branches; it is
not the subject policy and is not counted as a new trained baseline.

The reference horizon remains 500. DFS receives 25% of the physical execution
cap, boundary testing at most 20%, and action-trace fuzzing 40%; the remainder
supports fresh reference/policy performance pairs. An empty safety suite is
valid evidence that this finite search found no boundary on its reference.
Source population size and number of generations are explicitly scaled to this
study's cap: population 12, native mutation/crossover/fitness retained. There is
no claim that this is equivalent in power to the published wall-time budget.

Tester-controlled failures cannot be pooled with trained-policy failure yield.
Policy suffixes reached through an unsafe prefix are inconclusive. The native
performance comparison reports the difference in observed cumulative rewards;
it does not turn an arbitrary negative difference into a universal failure alarm.

### GMBT

The supplied author implementation makes its novelty loss independent of the
denoiser's parameters. Adding a detached loss to the report does not provide
guidance. The paper's discrete terminal-grid count itself is also
nondifferentiable. The default corrected profile therefore makes a concrete,
visible modification: a small supervised novelty predictor is fitted from
actual executed inputs and their observed terminal-cell novelties. During
generator updates, its weights are frozen but the gradient through its **input**
is retained. The generated denoised input remains attached to the denoiser.
The saved fit report contains the measured guidance-gradient norm and whether
it exceeded `1e-12`; an ineffective gradient is retained as a result.

The diffusion network has the paper's hidden widths `[256,512,256]`, a two-value
time encoding, 50 diffusion steps and standard DDPM noise/reversal equations.
Initial fitting uses 200 optimizer updates, subsequent fits 50, and surrogate
fits 100. These are predeclared tester-fitting settings, not recovered native
constants. Forty genuine initialization cases leave room for search. Subsequent
blocks contain 20 generated and 20 new normal executions. Source Algorithm 1
executes normal cases, whereas one narrative passage says the initial normal
cases are not executed; this implementation explicitly follows Algorithm 1.

Inputs are represented using an invertible atanh coordinate transform within
the declared input bounds and decoded with tanh. This avoids replacing invalid
generations with unrelated random cases. Terminal novelty uses a declared
fixed-width physical grid `[.2,.5,.025,.5]`; this is a tester guidance abstraction,
not a root-fault catalogue or failure-diversity definition. Window data and
counts are reset after a fit as in the source schedule. Full execution evidence
remains in the campaign journal.

The alternative detached profile is an explicit mechanism diagnostic using the
same DDPM equations. It is not claimed to exactly replicate the author's
different forward mean or other implementation details.

### CureFuzz

RND uses a fixed target and a trainable predictor with two 64-unit hidden layers
and 64 output units. The target and predictor are independently initialized.
Each actually encountered state is processed and followed by a predictor
update in the source Algorithm 1 order. Predictor error is averaged over the
trajectory. Physical state normalization is `[2.4,3,pi/15,3]`.

The source Eq. 2 energy is evaluated stably in log space:
`exp(-alpha*return) + exp(beta*curiosity) + gamma*robustness`, with declared
`alpha=.01`, `beta=10`, `gamma=1`. Selection uses normalized energy. Robustness
is the Euclidean distance between the original and physically executed probe
terminal states. Forty initialization seeds and their probes consume 80 of the
500 executions, leaving a meaningful guided mutation phase. Initialization,
search and robustness cases remain separately identifiable. Every seed/probe
unit is completed or retained as pending; the last unmatched budget slot is not
filled with unrelated work.

### FS and MDPMorph

For FS, measured property violations, common task failures and excluded update
properties have distinct fields. No neural training is necessary to test the
applicable problem-definition properties. A property passes only the observed
generated case; a finite run is not a proof over all continuous physical states.

For MDPMorph, the implementation uses the full research paper, not only the
supplied short tool paper. The full paper permits domain-specified thresholds
in its Running mode. Accordingly, this exact deterministic profile does not
invent threshold-training populations. Tolerances are numerical comparison
tolerances with a declared source, and pair trajectories are never taken from
unrelated cached executions. The other relation families that require additional
assumptions or calibration are not represented as completed tests.

MR2 uses actual recorded reward prefixes with `i>j`, and is inconclusive when
fewer than two steps exist. It is meaningful for the unchanged CartPole positive
unit-reward semantics; it must be disabled or respecified if a reward-policy
intervention changes those premises. MR4/5 compare the entire corresponding
sequences; unequal lengths are explicit violations, not NaN distances. The
runner must reset the independent controller RNG to the pair's matching seed.

## Runner and state contract

```python
engine = make_engine(name, settings, np.random.default_rng(tester_seed))
requests = engine.ask()       # idempotent until tell
rows = [execute(r) for r in requests]
engine.tell(rows)             # accepts exactly matching request IDs
state = engine.state_dict()   # deep snapshot; serialize transactionally
```

The runner should retain `request` unchanged in each row. Every row includes
`trace.states` (float64 physical state, initial plus every successor),
`trace.observations`, `trace.actions`, `trace.rewards`, `return`,
`physical_failure`, `success`, and the setup fields described above. Each request
is one charged physical execution even when its native role is a prefix or
tester-controlled path. These are not automatically eligible complete-policy
episodes.

`setup_action(request, observation, state)` returns an action and updated state.
For DLBT, `None` ends setup, either because the target was reached or for the
recorded inconclusive reason. For SBF DFS, the callback supplies tester actions
until termination or the genuine task horizon. The runner first applies
`action_prefix` if present. `action_sequence` means only the supplied sequence
is tester-controlled; it does not request a hidden subject suffix.

Serialized state includes the pending request, RNG, counts, fitted networks,
optimizer states, corpus, traces needed by the native method, automaton and
reachability arrays, current pair member, DFS frontier and tested prefixes,
fuzz population and native verdicts. An interruption within an uncommitted fit
repeats that fit from its previous durable RNG and model state. No historical
subject weights are changed by these six engines.

## Development verification

`tests/test_structural_mechanisms.py` contains ten passing checks:

1. Independent CartPole physics versus actual Gym steps and an injected successor error.
2. Metamorphic recovery between source and follow-up members, with two-execution accounting.
3. A changed state sequence triggers MR4 without incorrectly triggering MR5.
4. Real RND predictor training, immutable target weights and optimizer/RNG recovery.
5. Real diffusion fitting, reverse generation and nonzero attached guidance.
6. Explicit zero guidance gradients for the detached diagnostic profile.
7. Actual IOAlergia learning and online reachability setup on real trajectories.
8. DLBT stops within its cap and does not accidentally repeat learning after model restoration.
9. SBF executes a real 500-step reference, action-trace fuzzing and performance comparisons.
10. Changed scientific settings reject incompatible engine state.

Observed command: `PYTHONPATH=package python -m pytest -q
package/tests/test_structural_mechanisms.py`. Result: **10 passed**. This covers
mechanism and recovery code paths with fixtures; production checkpoint,
controller, component exposure and statistical adequacy remain runtime gates.

## Root-runner integration verification

`tests/test_structural_integration.py` adds **13 passing integration checks**
with the actual vendored MuZero network classes and deliberately constructed
development weights. These checks include a real 500-step survival episode;
physical-start preservation; exact sham behavior; 25 recurrent simulations per
planner step; inactive recurrent faults under head-only inference; full physical
snapshot recovery; FS trace consumption; between-member metamorphic recovery
through the immutable commit store; DLBT unsupported-setup stopping; SBF native
roles; strict loading of an actual PyTorch serialization ZIP; cache-tamper
revalidation; nonfinite-checkpoint rejection; and conflicting-writer/hash guards.

The private-RNG MCTS and pinned reference MCTS produced exactly identical tree
values, rewards, visit counts, depths and RNG-consumption state when supplied
matching generator draws for three development seeds. This verifies the
refactoring's arithmetic and draw semantics, not the historical checkpoint.

These tests **do not constitute validation of the user's saved checkpoint**.
The fixture definition and artificial weights are labelled in the test file.

## Campaign and read-only analysis verification

`tests/test_structural_campaign.py` adds five integration checks with the same
explicit development checkpoint. The default all-eighteen preflight restores
that real serialization strictly, resolves all five native workload plans and
checks both controller paths under six component conditions. It does not run
production jobs or train a replacement base agent.

The six structural methods then execute through `campaign.run_job` with small
development tester caps, retaining the actual CartPole-v1 horizon of 500. The
first audited invocation committed 42 physical executions and 19,791 physical
steps. Its read-only review showed all eighteen framework names, excluded the
formal/metamorphic/setup units from common FR, preserved all evidence HEADs and
reported the unsupported DLBT goal as inconclusive. Reopening the six completed
jobs executed zero additional episodes. A separate deadline-pause case restored
the initial engine/RNG and continued four metamorphic executions without an
invented timing gap. The command `PYTHONPATH=package pytest -q
package/tests/test_structural_campaign.py` produced **4 passed**.

A subsequently added fifth check runs `NativeAdapter.self_play` through the
actual vendored model, real 25-simulation MCTS and real Gym episodes, then
performs two genuine continuation updates. It verifies normalized visit targets
in increments of 1/25, complete physical traces, unchanged original model
weights and changed clone weights. This adapter/learner integration check passed
in **8.93 seconds**, retaining the real 500-step horizon and natural termination.

DLBT summaries distinguish corrected significant differences, unsupported goals
and budget-limited nonrejection; nonrejection is never called equivalence. SBF
summaries distinguish reference discovery from search exhaustion and report the
observed reference length and executed safety/fuzz/performance units. The
scheduler's exhausted-work flag is separate from these scientific conclusions.
Analysis uses the committed native summary and cannot turn an inconclusive
native verdict into a complete conclusion merely because a physical cap ended.

Before adding that fifth campaign check, the combined development verification
command over these three test modules completed with **27 passed in 25.15 seconds**
in the local CPU environment; the additional integration check passed separately.
This duration is a test-suite observation, not a Colab throughput forecast.
