# Search frameworks: source mechanisms, Crafter adaptations, and claim limits

## Scope of the code and evidence

These eleven entry points are implemented in `crafter_revision/search.py`.
Their execution uses the verified resident Dreamer subject through the same
accounted episode runner. No random policy is installed as a fallback. Random
initialization, mutation, sampling, and exploratory action prefixes below are
parts of the named native tester, not another benchmark.

**Implementation, methodological eligibility, and actual execution are three
separate questions.** The development tests exercise real tester fitting code
and interruption recovery on explicitly labelled fixtures. They do not establish
that the user's Drive checkpoint was restored or that a production campaign
finished. Some native operators have unmet scientific preconditions on this
subject; those remain visible as such rather than receiving invented scores.

| Framework and source | Entry point and implemented native mechanism | Prospective Crafter adaptation | Prerequisite and native output unit | Verification / material limitation |
|---|---|---|---|---|
| DLBT, supplied paper §4.1–4.5, Algorithms 1–2; [author artifact](https://github.com/mtappler/dlbt-smb-rl/tree/7d1a01aa72fed46d83d7ce4d655e1e551b3951c4) | `search_models.run_dlbt`: actual AALpy 2.0.0 IOAlergia, learned labelled MDP, maximum reachability policy, adaptive setup, nearest-observation recovery, policy suffix safety; alternating differential Fisher test with source early stopping per target | Fixed symbolic abstraction of physical health/resources, location, achievement count and time. Targets low health, food or drink. Frozen common full policy horizon after setup | Disjoint actual calibration traces. Native unit: attempted target-reaching safety test; failed setup is inconclusive. The restored clean checkpoint is the default comparison subject: clean/sham negative controls, component-fault comparisons | Actual AALpy fitting and adaptive setup tested. Learned model does not prove physical dynamics Markov in the abstraction. Source repeated Fisher looks are native diagnostic outcomes, not unadjusted confirmatory study p-values. Clean comparison executions are charged and retained separately from the tested subject task-yield denominator; each target receives floor(cap/represented targets) attempts unless it stops earlier |
| QD-Testing, [paper](https://doi.org/10.1145/3644032.3644458), Algorithm 1 | `search_basic.run_qd`: MAP-Elites initialization, uniform elite selection, categorical valid mutation, descriptor placement and quality replacement | Two-dimensional descriptor: terminal health and distinct-achievement fraction; quality is negative realized policy-suffix return. Grid and quality are fixed before results | No subject learning. Native unit: executed candidate and behaviour niche; common task oracle remains separate | Exact interrupted-run equivalence tested. Grid coverage is behaviour coverage, not root-fault diversity |
| STARLA, [paper](https://doi.org/10.1109/TSE.2023.3269804), §IV.C–F | `search_models.run_starla`: Q-vector buckets, fitted class-balanced Random Forest, return/failure-probability/certainty objectives, MOSA preference fronts, matching-abstract-state crossover, valid domain mutation, physical consistency replay | Authentic reset/history replay with consistency checks. Synthetic episode candidates are not recorded as executed faults | Source-valid per-action action-value vectors and actual actor probabilities. Native unit: replayed candidate / search archive | **Default Dreamer acting path has no per-action Q head.** Actor logits and scalar value are rejected as substitutions. The complete conditional path is provided, but this architectural precondition is unsatisfied; output says scientifically inapplicable. MOSA and export primitives are tested, not a real Dreamer STARLA experiment |
| Indago, [paper](https://doi.org/10.1145/3631970), §4, Algorithm 1 | `search_models.run_indago`: weighted neural failure classifier, genuine learning-history filter, configuration-group holdout, failure-seeded saliency hill climbing, executed final candidate | One-hot action-prefix fields; seed bits represent categorical world identity. One hidden layer of 32 units with BatchNorm/ReLU follows the inspected author architecture; finite HC limits and categorical encoding are explicit task settings | Actual chronology, configuration, labels and training identity from genuine learning. Missing history is a missing artifact, not scientific inapplicability. Native unit: executed selected configuration | Real neural fit and diagnostic split tested. A frozen-agent calibration dataset is never relabelled as original training history. Diagnostic classifier FP is not framework-wide FPR |
| NR-RL, [paper](https://doi.org/10.1016/j.aiopen.2024.08.005), §3.2–3.3 | `search_oracles.run_nr`: observation-channel random and magnitude/direction attacks; actual same-carry FGSM and PGD when available; independent fresh control/attack pair; realized return differences | Pixels normalized to [0,1], perturbations clipped to legal image range. FGSM/PGD extension targets current actor decision log-probability, with fixed pre-action carry/RNG. This is an explicit discrete actor objective, not a claim to reproduce the continuous-action paper's complete training loss | Native unit: matched initial-history control/attack pair; two charged physical executions. Categorical action-channel MAS/additive operators are unsupported | Pair charging and input immutability tested. Changed actions can change later environment RNG consumption; identical seed integers are not a guarantee of event-by-event stochastic coupling |
| SBF, [paper](https://doi.org/10.24963/ijcai.2022/72), Algorithms 1–3 | `search_oracles.run_sbf`: bounded DFS reference search, unsafe successor probes along successful reference, simple/interval/action boundary suites, mutated high-return witness traces, simple/robust policy performance comparisons | Native goal monitor: one distinct achievement; unsafe monitor: death. Full histories are represented by authentic action-prefix execution. Native setup cost is fully charged | A successful reference is required before boundary and performance claims. Native units: controlled transition/path probe, policy suffix, witness-policy comparison | Bounded DFS can consume its declared setup allowance without finding a solution. Such runs are inconclusive. Unexplored/pruned states are never declared bad. Current deterministic seed-conditioned sampling does not claim complete stochastic boundary identification. Genetic fuzzing includes crossover, repeated insertion/removal/change/append mutation, fitness-proportional parent choice and normalized coverage/positive/negative reward fitness; each generation contributes its fittest witness |
| MDPFuzz, [original paper](https://doi.org/10.1145/3533767.3534388), [author source](https://github.com/Qi-Pang/MDPFuzz); supplied PDF is a later replicability paper | `search_basic.run_mdpfuzz`: corpus, real local sensitivity probes, reward/trajectory-coverage retention, marginal and transition GMMs, online EM sufficient statistics, sensitivity-weighted seed choice | Declared eight-dimensional physical-state descriptor sequence. One categorical prefix edit is a valid history perturbation; seed integers are not treated as physical distance | Native unit: executed mutation or sensitivity probe; each charged. Native catastrophic failure is actual death, separate from low achievement | GMM restore and interrupted adaptive search tested. Coverage is over a declared abstraction; it is not full-state occupancy. Valid initial cases and completed real sensitivity probes are necessary; valid initial rollouts that later die are admitted by the v2 lifecycle |
| π-Fuzz, [paper](https://doi.org/10.1145/3533767.3534392), §3,6–7, Definition 2 | `search_oracles.run_pi_fuzz`: reachable random-walk pool, explicit diversity filter, actual easier-case execution, harder-case relaxation witness, seed-bug verdict, proof provenance | Complete history/RNG must be included in a state for the recurrent subject. Provider has to certify the success-preserving relaxation and sample only valid related states | Native unit: relaxation pair and avoidability witness. Requires an audited nontrivial Crafter relaxation provider | **No such relation has been established from the supplied evidence.** Increasing health, changing pixels or modifying inventory is not automatically a valid relaxation. The method is gated as scientifically inapplicable in this adapter; no generic fuzzing result masquerades as a native π-Fuzz oracle |
| GMBT, [paper](https://doi.org/10.1109/ASE56229.2023.00153), §III, Algorithm 1, Eq.6; [pinned artifact](https://github.com/lizhuo-1994/mdp_testing/tree/db3f74fde1f40fe65d9e52f94f041b42ab2debff) | `search_models.run_gmbt`: real time-conditioned reverse diffusion, normal initialization, generated cases, terminal-grid novelty, periodic normal refresh and model refinement; connected score-function novelty gradient | Seed bits, prefix length and categorical action interval representation produce legal reset/history inputs. The score-function estimator differentiates expected novelty through sampled Gaussian ancestral paths, allowing discrete decoding without pretending the environment is differentiable | Native unit: executed generated/normal case and fitted generator version. No Dreamer retraining. Paths, tensors and optimizer are immutable reusable artifacts | Actual nonzero novelty gradient and interrupted generation equivalence tested. This is explicitly a **corrected paper-objective adaptation**, not identical reproduction of the released detached-novelty scalar. Its variance and finite fitting budget are limitations; nonzero gradient alone does not establish improved failure discovery |
| CureFuzz, [paper](https://doi.org/10.1145/3597503.3639149), Algorithms 1–3, Eq.2 | `search_basic.run_curefuzz`: fixed random target, sequential predictor updates, intrinsic novelty, real terminal-distance robustness probes, reward/novelty/robustness energy and weighted corpus mutation | The same fixed physical-state descriptors; categorical prefix edits. Predictor is tester learning, not subject retraining | Native unit: initialization/mutation/probe. Catastrophic death is native crash; low reward alone is not | Fixed target, exact optimizer restoration and interrupted-run equivalence tested. V2 follows paper admission by novelty OR lower return after valid initialization, not every benchmark-script lifecycle. All observed states are processed; no unannounced temporal subsampling |
| MDPMorph, [full research paper](https://valerio-terragni.github.io/assets/pdf/li-issre-2025.pdf), MR4 and assumptions; supplied short paper | `search_oracles.run_mdpmorph`: actual source/follow-up pairs, observed-trajectory distance, fixed or independently calibrated threshold, separate native verdict | MR4 repetition from identical episode initialization, recurrent reset and RNG. The measured relation concerns observed physical descriptors. Other relations require additional premises | Native unit: metamorphic pair; each pair consumes two executions. Optional threshold training needs independent labels and disjoint calibration pairs | Exact matched-repeat fixture tested. This limited repeatability relation does not detect a consistently bad deterministic policy. Other eight relations' continuity, reward and convergence premises are not silently asserted for tiled Crafter observations and recurrent Dreamer |

## Prospective v2 lifecycle supersession

The MDPFuzz and CureFuzz descriptions in this section supersede the earlier
noncrashing-initial-corpus gate. They are declared Crafter adaptations, not
unqualified claims of complete native equivalence. A valid initial case remains
eligible for the corpus after its actual sensitivity/robustness probe even when
its later policy rollout dies. Invalid setup and execution errors remain
ineligible. Later crashing mutations are recorded but not admitted as new seeds.

MDPFuzz identifies this change as `mdpfuzz_initial_admission_v2`. CureFuzz uses
`curefuzz_paper_lifecycle_v2`: paper Algorithm 2 and Section 3.4 admit a
noncrashing mutation when novelty exceeds the fixed threshold **or** policy
return is lower than its selected parent's. Robustness contributes to seed
energy. No extra robustness-admission threshold or undocumented expiry is added.
Some pinned author benchmark scripts use additional robustness thresholds,
corpus counters and task-specific crash definitions. This is the paper-targeted
profile, not exact equivalence with those scripts. Selected-parent metadata is
part of the pending transaction; resume does not choose a new comparator.

Both lifecycle identifiers reject legacy adaptive checkpoints. New results need
a new scientific run identity and cannot silently correct historical outcomes.
The initialization budget counts actual executions, including probes and invalid
attempts, not admitted seed count. A candidate still awaiting its probe at the
cap remains pending. The shorter live horizon is an explicitly separate study
profile, not a published native failure deadline or the papers' wall-time budget.

The eight descriptors remain a task abstraction rather than complete Markov
state. Prefix edits are categorical reachable-history perturbations; their
edit-distance proxy is not physical distance. CureFuzz robustness is terminal
Euclidean distance in that descriptor space. Native crash means observed death;
low achievement and resource/stagnation symptoms are separately reported. A
MDPFuzz sensitivity decision is a sensitivity output, not an explicit native
negative crash verdict for its probe episode.

`tests/test_lifecycle_v2.py` packages nine scripted lifecycle regression scenarios.
They test actual runner control flow with scripted numerical models and outcomes;
they do not validate learned density/RND numerics, GPU execution, the saved user
checkpoint, or failure-discovery effectiveness. Existing validation logs are
historical evidence of their recorded source and must not be read as new v2
production receipts.

## Reuse and load

The expensive Dreamer is already resident. Search methods do not reload its
checkpoint for each episode. Their small models run on CPU, leaving the accelerator
for Dreamer. `ctx.prepare` content-addresses fitted MDP/classifier/diffusion artifacts;
its identity includes model, input dataset, configuration and independent tester
run where appropriate. Adaptive models are not shared between repetitions.

Initialization and sensitivity/robustness probes consume the same 500 physical
execution cap as later search. MAP-Elites uses 50 initialization executions;
MDPFuzz and CureFuzz allocate 60 charged initialization/probe executions. GMBT
starts with 60 executed normal cases, then performs genuine diffusion generation
and periodic refinement. These are prospective resource choices, not claimed
universal constants from the papers. With a 300-event prefix, the code retains the
actual prefix of this 500-cap setup; it does not pretend to be an independently
configured 300-budget experiment.

The eight state features are health/9, food/9, drink/9, energy/9, x/world-width,
y/world-height, distinct-achievement-count/22, and elapsed-steps/common-horizon.
Prefix rewards are excluded from policy-score guidance through `policy_return`.
These are fixed numerical descriptions for search, not complete Markov states or
root-cause identities. Whole physical-state/history fingerprints remain separate.
World seeds are exact integers, but no algorithm assumes nearby seed numbers
mean nearby worlds. Prefix actions always execute through the real environment,
and Dreamer's recurrent history receives the actually executed action.

## Recovery protocol

Before each physical request the selected case, its deterministic request key,
role, parent and metadata are durably checkpointed. After execution, method
feedback, archives, model state and RNG are checkpointed. If the episode was
committed but feedback was not, replaying the same request reads the committed
evidence and completes feedback without another physical execution. This also
works for the final request at the cap. A request interrupted before its episode
commit is restarted from the reproducible episode boundary; the campaign records
its interrupted physical work separately. Native fitting snapshots are stored as
NPZ/JSON data, with no executable model pickle required for tester recovery.

## What the local tests establish

`tests/test_search_methods.py` contains 19 development tests using NumPy, SciPy,
scikit-learn, AALpy 2.0.0 and CPU PyTorch 2.5.1. The tests cover categorical
input encoding; actual IOAlergia fitting; DLBT setup decisions; QD, MDPFuzz,
CureFuzz and GMBT interrupted equivalence; GMM/RND optimizer restoration;
connected GMBT gradient; actual Indago fitting; pair charging; exact MR4
repeatability; and refusal to fabricate unsupported relaxation/boundary claims.
The log is `validation/search_method_tests.log`. None is a test of the user's
actual saved Dreamer checkpoint. Production restoration, learned tensor identity,
valid world generation, first real outcomes and full-cost profiling remain Colab
acceptance gates.

Additional `tests/test_search_runtime_integration.py` checks the actual runtime journals, artifact publication, charged budgets and restart flow with fixture physics. Its log is `validation/search_runtime_integration_tests.log`.


### GMBT correction ledger

The forward diffusion mean uses `sqrt(alpha_bar) * x0`, consistently with the
Gaussian diffusion posterior used as the denoising target. The pinned released
artifact instead contains `alpha_bar * x0` in its forward sampler. Together with
the connected expected-novelty gradient, this is an explicit paper-level
mathematical correction. The distribution, fitting-step counts, generated
inputs and gradient diagnostics identify this variant; it must not be cited as
bit-identical artifact replication. Score-function gradients can have substantial
variance. The local test proves only that the novelty term changes parameters,
not that it produces more faults or better coverage on the real subject.


### Selective trace reading

Search feedback requests only the NPZ members it needs. Semantic-state coverage
and corpus updates do not decompress RGB observation arrays; DLBT loads actions
and semantic descriptors, STARLA loads its required Q/probability/action arrays,
and SBF loads reward/state-fingerprint evidence. The complete original trace
remains saved. This changes I/O only, not inference, observations, horizons,
random draws or scientific outcomes. A compatibility path retains the older
one-argument loader for development contexts. Two focused checks—legacy/selective
semantic reading and actual `RuntimeContext` QD execution—passed; see
`validation/search_selective_trace_tests.log`.
