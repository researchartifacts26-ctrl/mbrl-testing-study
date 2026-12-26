# Native statistical, learning and specification frameworks

This document describes implemented executable paths. It does **not** claim that the user's Dreamer checkpoint, native learner state or native populations have been executed in this workspace. Development fixtures exercise mechanics and recovery; their receipts are marked `development_fixture` and are rejected by the production path.

## Preserved scientific units

| Framework | Entry point | Source mechanism retained | Native output and independent unit | Necessary task adaptation or limitation |
|---|---|---|---|---|
| AdaStop | `native.run_adastop` | Cumulative two-sided permutation statistics, surviving permutation paths, sequential alpha expenditure, identity path, step-down family implementation, early stopping | One sequential comparison; independent reset episode scores conditional on fixed checkpoints | This does not compare independently trained algorithm populations. Independent streams are used for its two arms. |
| F-Oracle | `native.run_foracle` | Intended reference policies, fuzzy reward variations, actual full-learning trajectories, Algorithm 2 compliance and Algorithm 3 trend, program-level passing fraction | One reward-policy learning trial; one aggregate learning-program verdict | Fixed raw image block means define the state metric; categorical actions use exact equality. A continuation-origin assay is explicitly a continuation-window variant. |
| CUSUM-RL | `native.run_cusum`, `native_stats.linear_cusum` | Chronological segment FQI, action-specific linear sieve, fitted-TD influence matrices, shared Gaussian multiplier paths, maximum over the prespecified split family | One chronological dataset stationarity decision | A raw image PCA representation is not established as Markov. Computed algorithm diagnostics are separated from eligible inference; the default native verdict is inconclusive when that premise or support fails. |
| AlphaTest | `native.run_alphatest` | Verified baseline requirement, actual continual learning, multiplier calibration, exponential/binary search, adaptation and original-environment regression, source neighbor interpolation | Independent continuation trial; observed environment point; bounded frontier | Two explicitly declared wrapper dimensions are control reliability and reward scale. Dominance shortcuts are disabled because their premises are unproved for Crafter. |
| RLMutation | `native.run_rlmutation` | Genuine source-phase learner mutations, independent original/mutant blocks, generated boundary environments, native distribution/effect/power diagnostics, optional actual higher-order composition and kill-set comparison | Trained original-mutant pair; one native population decision per operator/environment | Experience corruption is implemented at its declared learning-data phase, never as frozen action noise. Continuation windows are not called full-training mutants. Native and paired sensitivity tests remain separate. |
| FS | `native.run_fs` | Authentic reachable-state generation, source observation/domain/closure/initial-state/action properties | One witnessed formal problem-property case | Dreamer has no tabular Q initialization, epsilon-greedy policy or BDL tabular update. These clauses have explicit scientific applicability records. Numerical latent/probability checks are named Dreamer extensions. |
| μPRL | `native.run_muprl` | Matched originals/mutants, source Fisher killing, weaker-original exclusion, training-set killability, triviality, closest eligible configuration, weak QOC ranking, genuinely fitted strong failure predictor, mutation score and sensitivity | Independent trained pair; configuration population; generator population | Actual original training configurations are required. Numerical world-seed IDs are not used as semantic predictor features. Matched McNemar is a separate sensitivity analysis, not an undisclosed replacement for Fisher. |

## Sources and audit locations

The supplied PDFs in the common reference were read directly. Primary online records were checked on 11 November 2026 for titles and artifacts. These are independent implementations of the cited mechanisms, with explicit Crafter adaptations; no unchanged original author implementation is claimed.

| Method | Primary source | Relevant locations |
|---|---|---|
| AdaStop | [Mathieu et al., AdaStop](https://arxiv.org/abs/2306.10882), TMLR 2024 | Supplied paper §§3.2,4, equations 7–9 and Algorithm 3 |
| F-Oracle | [Zhang et al., Fuzzy Logic Guided Reward Function Variation](https://arxiv.org/abs/2406.19812) | §3.1 equations 3–8; Algorithms 1–3; [author artifact](https://github.com/QixinWangCpsLab/RL-testing-new) |
| CUSUM-RL | [Li et al., Testing Stationarity and Change Point Detection in Reinforcement Learning](https://arxiv.org/abs/2203.01707) | Supplied paper §§3.1–3.3, FQI and multiplier influence equations; [author artifact](https://github.com/limengbinggz/CUSUM-RL) |
| AlphaTest | [Biagiola and Tonella, Testing the Plasticity of Reinforcement Learning Based Systems](https://doi.org/10.1145/3511701) | Algorithms 1–4 and §3.4; [author artifact](https://github.com/testingautomated-usi/rl-plasticity-experiments) |
| RLMutation | [Mutation Testing of Deep Reinforcement Learning Based on Real Faults](https://github.com/FlowSs/RLMutation) | Supplied ICST 2023 paper §III, Algorithms 1–2, §IV; author artifact |
| FS | [Varshosaz et al., Formal Specification and Testing for Reinforcement Learning](https://doi.org/10.1145/3607835) | PACMPL 7(ICFP), article 193; §4.3, §5.1 equations 17–21, §5.2 equations 27–32 |
| μPRL | [μPRL paper](https://arxiv.org/abs/2408.15150), [ICSE 2025 replication package](https://github.com/testingautomated-usi/muPRL) | Table II, §IV-B killing/filter procedure, §V-B weak/strong generators, equations 1–2 |

The F-Oracle arXiv record is cited as an arXiv record; no unverified journal publication is asserted.

## Reuse and learning origin

`native_assets.base_job` forms the training identity from the effective source/configuration, initialization or continuation origin, independent block, training/data-stream seeds, operator configuration and phase, reward/environment modification, physical-step exposure and optimizer-update cap. Source and replay manifest identities use their canonical contents, so changing a manifest in place cannot reuse an incompatible job; the same manifest copied to another location retains its identity. A requesting framework and a tester repetition do not prevent reuse. Both mutation frameworks share an unmodified original only when this complete identity matches.

Ten tester repetitions do not create ten independent trained original-mutant pairs. Each receipt retains its `training_instance_id`, training seed, block and origin. Aggregate native decisions have a separate `population_verdict_id`, which excludes the tester-repetition execution anchor. Pair IDs and shared-original identities remain in the population evidence. A clean historical checkpoint is a fixed common ancestor; repeated independently seeded continuation blocks support inference conditional on that ancestor. They are not independent full trainings from initialization.

Native learning is enabled only through the concrete workload plan. The manager checks both a permitted job ID or family and a shared invocation-level job cap. Missing saved assets, missing replay/state, unselected expensive work and scientific inapplicability are different statuses. Ordinary acting-component jobs never call the learner.

The continuation-window profile requires full learner tensors, optimizer/slow-target/normalizer state and compatible replay. Its new collection stream is explicitly seeded; it does not claim exact continuation of the historical process's environment/RNG history. Once such a job has started, disconnect recovery uses its saved full native snapshot, including replay, optimizer, RNG, environment/collector and source stream state. An inference checkpoint remains useful for acting even if these learning artifacts are absent. No arbitrary fresh optimizer is used to impersonate continuation. `NEI` reduces the declared matching exposure prefix; a saved earlier checkpoint is eligible only if its source/seed/process prefix is identical.

### Required budget fields

`native_learning.steps` and `native_learning.max_updates` must be positive, explicit values before a new native job runs. They are intentionally unset until the actual restored source is profiled. Source batch size, sequence length, training ratio, precision and imagination settings are retained except where a particular scientifically declared operator changes its own target. A performance shortcut must not silently alter these settings.

The population count is a distinct declared setting, `native_learning.training_blocks`. `blocks_this_invocation` determines which independent blocks may be built, including F-Oracle reward-policy instances and AlphaTest continuation restarts. Exact completed assets can still be reused outside that creation selector. The first review can contain one genuine block with a pending population verdict. `max_new_jobs_this_invocation` is global across framework contexts rather than reset for each method. When multiple workers are used, only the declared preparation owner creates shared native dependencies; other workers read completed immutable artifacts without Drive locks.

Native physical evaluation caps belong in each framework's `native_evaluation_cap`; they are not hidden additions to the common 500-execution budget. Example maximum planning caps for the delivered default profiles are 1,000 for AlphaTest and 12,000 for each mutation pipeline, covering complete populations and calibration. These are maximum safeguards, not predictions of time or promises that every possible boundary search fits. A smaller cap leaves an explicit incomplete result. Exact costs are measured; runtime and disk forecasts remain unknown until profiling the user's source.

### Prospective native operator profile

The delivered comparison uses a selected, explicitly listed operator profile. It is not an exhaustive replication of every operator proposed in the source papers. Parameters remain visible in `native.default_settings` and the saved workload plan. Known ineffective configurations are retained in activation/filter evidence rather than removed after seeing framework rankings.

| Framework | Operator | Declared Dreamer site or status |
|---|---|---|
| RLMutation | RN | Gaussian perturbation of real learning-data rewards, with recorded application probability |
| RLMutation | M | Independent replacement of reward and successor information within the declared training-data corruption stage |
| RLMutation | Ra | Successor/reward replacement from the same sampled alternate experience, preserving their mutual association |
| RLMutation | R | Repeated preceding reward/observation with current input/action context at the declared learning-data site |
| RLMutation | MTS | Missing intrinsic-terminal signal in real learner data; never treat a Colab disconnect as termination |
| RLMutation | MSU | Missing state update at the declared learning-data site; source-order/alignment checks are required |
| RLMutation | NDF, NR, ILF, PAC, POC | Outside this selected profile. This is not a claim of scientific inapplicability: some have real neural source targets, but their transformations are not claimed by this release. |
| μPRL | SDF | Source discount represented by the real agent horizon parameter; a finite compatible discount is explicit |
| μPRL | NEI | Genuine shorter matching exposure prefix, with matching source/init/seed/data-stream identity |
| μPRL | SEC | Actual imagination actor entropy coefficient `agent.imag_loss.actent` |
| μPRL | SNU | Actual slow-value target update interval `agent.slowvalue.every` |
| μPRL | SPV | Actual slow-value target averaging rate `agent.slowvalue.rate` |
| μPRL | SNR | The source operator targets an on-policy collected rollout length. Dreamer imagination length is not silently substituted. |
| μPRL | SMR | The source epsilon-minimum target is absent from this categorical Dreamer policy; actor unimix is not silently substituted. |
| μPRL | SLS | Outside the selected profile; no verified matching learning-start transformation is claimed. |
| μPRL | SPR, SRS, NRS, MNA, MNO, SBS, SER | The source table marks these proposed rather than implemented in its eight-operator artifact profile; not part of the present reproduction target. |

## Source details that affect interpretation

### AdaStop

The Monte Carlo family calibration accounts for paths that crossed earlier boundaries. It divides spent probability mass by the original number of permutation paths, rather than resetting an uncorrected p-value at every look. Strict boundary crossing makes ties conservative. Row zero is the observed identity allocation. Score streams are independent across arms; common random numbers are not quietly introduced into an independent-sample test.

Clean/sham comparisons can have a known identical score-generating law, allowing claim-level false-positive evidence. A changed component recipe does not itself prove unequal return laws. Nonrejection never means equivalence.

### F-Oracle

The state representation is a fixed 4 × 4 RGB block-mean vector normalized by 255. Feature scaling is fitted only on a separately identified reference split, and then held fixed. The intended policy chooses actions on actual reference states. The compact membership radius is one half the minimum reference-state separation, as in the source. The triangular function inside that radius is an explicitly declared nonincreasing fuzzy membership. Rewards increase with state/action membership.

Algorithm 2 filters on state membership, following its pseudocode; an action disagreement therefore contributes zero rather than being removed. Algorithm 3 uses its range-based convergence lower bound. The paper prose/equation discrepancies are not blended into a new undocumented oracle. If no learning state ever has reference support, the zero compliance series is reported as unsupported rather than a positive correctness certificate.

Actual chronological learning traces are mandatory. A sequence of frozen-policy evaluation returns cannot serve as a learning trend. The optional post-learning original-task evaluations have their own role and do not determine the native fuzzy verdict.

### CUSUM-RL

The null concerns optimal-Q stationarity in the declared environment state representation. A stationary internal encoder/RSSM fault is not automatically a nonstationarity alternative. A chronological dataset is supplied by a provenance manifest; generic calibration episodes are not reordered into a purported time series.

The basis is fitted on independent reference data. Every specified split must have full action-feature rank, finite and well-conditioned design/influence matrices and converged FQI. No pseudoinverse or ridge invents missing support. The same multiplier for each transition is reused across all splits. Zero residual bootstrap distributions and nonunique fitted greedy actions remain visible.

Completed segment fits are immutable prepared artifacts keyed by dataset, fixed basis and fitting configuration. FQI iterates are checkpointed every 25 iterations, and multiplier state every 64 draws. Recovery reuses those compatible fits and RNG state instead of refitting the expensive tester unnecessarily.

RGB observations are partially observed, and PCA introduces another information reduction. This package does not establish the source Markov/sieve regularity assumptions for Crafter from those vectors. The default `markov_state_verified=False` keeps any computed bootstrap p-value in a clearly labelled algorithm diagnostic field, with `native_alarm=null`. It must not be switched merely to obtain a significant result. A different justified state representation requires a new declared scientific profile and its supporting evidence.

### AlphaTest and RLMutation environment boundaries

The environment variant uses a declared action-reliability wrapper and reward scaling. Action dropout executes the no-op action in the real environment; Dreamer's recurrent context receives the action actually executed. Environment RNG streams and wrapper configuration are recorded. Reward scaling is a task adaptation, not an alleged physical property of the original Crafter world.

AlphaTest starts from the verified baseline checkpoint, performs full source learning at each selected point and evaluates regression on the original environment. Interpolated volume cells are estimates rather than physical executions. If the initial trained agent does not satisfy the predeclared capability requirement, its plasticity precondition is unresolved; the method is not replaced with a frozen robustness sweep.

RLMutation builds boundary environments using healthy trained populations. A source distribution test with too few effective units or undefined variance remains inconclusive; no arbitrary boundary is guessed. Source Gaussian GLM/effect/power diagnostics are retained alongside the paired exact sign-flip test on genuine independent blocks. The original artifact's use of Cohen's d where an ANOVA function expects f is disclosed with both literal and corrected diagnostics. Observed power does not replace uncertainty analysis.

When enabled, higher-order mutations create real composed learner programs after nontrivial first-order selection. Kill-set/subsumption evidence concerns only the actually executed environment set.

### μPRL

The native primary killing rule is Fisher's exact test, with original-weaker pairs removed from the retained denominator. Exact matched McNemar is reported separately because this implementation also preserves matching input identities. Triviality uses mutant failures among originally successful training configurations, with the source 90% criterion. Likely equivalence is a conditional empirical filtering label, not proof of program equivalence.

The closest nontrivial killable configuration requires the actual original parameter value. If it is absent, selection is pending rather than guessed. The weak generator ranks predeclared candidate executions by a Crafter quality-of-control measure combining observed health margin and the achievement target. The strong generator fits a real neural predictor on native training replay outcomes and uses initial-image features of disjoint candidate worlds. It never treats integer world-seed distance as semantic similarity. Candidate probes, selected source executions and selected mutant executions are all charged. One-class training evidence makes the strong predictor inconclusive; artificial labels are not added.

Mutation scores preserve operator and configuration denominators. Sensitivity is undefined when the strong score is zero or incomplete, rather than silently setting an undefined ratio to zero.

## Verification evidence

`tests/test_native_methods.py` verifies sequential spending, source and paired mutation rules, fuzzy support/filter/trend behavior, FQI support rejection, real failure-predictor fitting, immutable native identities, no hidden training, AdaStop interrupted/resumed equivalence, and full explicit-fixture F-Oracle/AlphaTest/μPRL paths. Fixture tests establish implementation behavior over controlled synthetic data. They do not establish checkpoint restoration, adequate agent performance, power, population completeness or the actual Colab runtime cost.

`tests/test_native_runtime_integration.py` uses the actual `RuntimeContext`, append-only journal and artifact manager with explicitly marked fixture physics/checkpoints. It checks loss of feedback after an already committed episode, native caps and cache accounting, resident subject switches, shared job caps, first-block enforcement across learner families, manifest-content identity, preparation ownership, pending-state transitions, population-versus-tester IDs and read-only review. The review test verifies that original/mutant task rates have separate denominators and that alarms without independently matched claim-level truth do not enter FPR denominators.
