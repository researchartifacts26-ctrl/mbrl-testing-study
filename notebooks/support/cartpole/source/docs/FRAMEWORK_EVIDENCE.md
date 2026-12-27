# Framework evidence register — MuZero CartPole

This register covers exactly the eighteen names and ordering in `config.FRAMEWORKS`.
It records executable mechanisms and declared adaptations, **not completed production
results**. Development checks do not establish that the user's saved checkpoint,
its observed performance, or the new planner profile has been validated on Colab.
The complete source locations, prerequisites, output paths and limitations are in
[framework_evidence.csv](framework_evidence.csv) and the linked detailed evidence.

**Controller and storage conventions.** H means the recovered historical policy-head
controller, eligible for the clean baseline. P means the separately accepted
`declared_mcts25` profile. P component conditions are used only where the campaign
eligibility gate permits them; `workload_plan.json` is the concrete controller/condition
schedule. J means `jobs/<job_id>/`: immutable `chunks`, committed engine/native state,
RNG, HEAD and previous HEAD. N means `native/<framework>/result.json` and the identified
`assets/native/native_reports` artifact; compatible learner states/traces/evaluation
receipts live under `assets/native`. T means tester fitting, and L means genuine
MuZero continuation of a cloned saved checkpoint. L is a separately declared new
learning program; its blocks are not independent original base-agent trainings.
The continuation workloads require the inspected native-learning switch. No new
base training is needed for the reusable historical inference subject.

| Framework / primary source | Implemented mechanism | Declared adaptation or limitation | Eligibility and additional work | Saved outputs / fidelity |
|---|---|---|---|---|
| [AdaStop](https://arxiv.org/abs/2306.10882) | Cumulative permutation paths, surviving-path alpha expenditure and step-down comparison. | Fixed-subject episode-return laws; nonrejection is not equivalence. | H clean; P eligible conditions. No L. | J: scores, permutation/RNG state and verdict. Source mechanism; conditional statistical unit. |
| [F-Oracle](https://arxiv.org/abs/2406.19812) | Intended policies, fuzzy rewards, real policy learning and compliance-trend oracle. | Ten declared policies; Algorithm 2 filtering; zero-support caveat. | Separate P native pipeline; L under each reward policy. | N: per-policy trends/verdict; shared training logs. New-program continuation adaptation. |
| [CUSUM-RL](https://arxiv.org/abs/2203.01707) | Sieve FQI, influence matrix and shared Gaussian multipliers. | Offline episodic splits and empirical L1; support checks can be inconclusive. Not an internal-fault null. | Separate P dataset pipeline; exploratory episodes and T; no L. | N: dataset, FQI/bootstrap recovery and statistic. No unproved continuing-trajectory guarantee. |
| [DLBT](https://github.com/mtappler/dlbt-smb-rl) | IOAlergia, reachability setup, physical suffixes and Fisher differential safety. | Four risk goals; corrected alpha allocation; unreached setup is inconclusive. | H clean; P eligible conditions. AALpy T; no L. | J: automata, setup/suffix traces and per-goal decisions. Conditional safety assay. |
| [QD-Testing](https://doi.org/10.1145/3644032.3644458) | MAP-Elites archive selection, mutation and minimum-return niche replacement. | Cart-position/pole-angle descriptor, declared grid and initialization. | H clean; P eligible conditions. No L or fitted surrogate. | J: archive, descriptors and executions. Selected MAP-Elites variant; no Novelty Search claim. |
| [STARLA](https://doi.org/10.1109/TSE.2023.3269804) | Q abstraction, RF, three objectives, MOSA, crossover/mutation and real replay. | MCTS root Q substitutes for model-free Q; sensor replay is a distinct domain. One-class fit is inconclusive. | P only; logits cannot supply Q. Per-trial RF T; no L. | J: fitted trees, population/archive and actual replay. Explicit Q-semantic adaptation. |
| [Indago](https://doi.org/10.1145/3631970) | Weighted MLP, failure-seeded hill climbing and saliency-directed mutation. | Genuine chronological history and final-subject/controller provenance required. | Missing/mismatched history is artifact-blocked; genuine one-class or insufficient split support is inconclusive. Clean/sham gates. One reusable T; no manufactured L. | J + assets/indago: fit/splits and selected cases. Implemented pipeline; missing artifact is not scientific nonapplicability. |
| [AlphaTest](https://doi.org/10.1145/3511701) | Multiplier search, genuine adaptation, anti-regression, frontier refinement and heatmap. | Declared mass domain and return>=350 predicates; interpolation is not execution. | Separate P native pipeline; L, three blocks per measured point. | N: frontier/search state and flagged estimates. Explicit continuation/domain adaptation. |
| [NR-RL](https://doi.org/10.1016/j.aiopen.2024.08.005) | Nine black-box observation/action profiles with paired controls. | Finite scales and discrete-action projection; FGSM/PGD/MAS absent. | H clean; P clean/sham. 438 default physical cases; no L. | J: attack changes and paired returns. Selected black-box robustness subset. |
| [SBF](https://doi.org/10.24963/ijcai.2022/72) | Physical DFS/backtracking, boundary suites, trace fuzzing and performance pairs. | Untrained action-order heuristic; scaled stage budget. Missing reference is search-inconclusive. | H clean; P eligible conditions. Tester-controlled paths; no L. | J: replay tree/reference, suites, fuzz population and pairs. No continuous-state proof. |
| [MDPFuzz](https://arxiv.org/abs/2112.02807v4) | Sensitivity corpus, real probes, dual GMMs, online EM and sequence-density feedback. | Declared scaling/mixture numerics; solvability is a separate prerequisite for avoidability. | H clean; P eligible conditions. Online GMM T; no L. | J: corpus, sufficient statistics and roles. Original-paper mechanism, not a replicability-paper substitute. |
| [pi-Fuzz](https://doi.org/10.1145/3533767.3534392) | Reachable-state pool, Basic relaxation oracle and constructive witness replay. | CartPole reflection/action complement at the same elapsed time; witness must verify. | H clean; P eligible conditions. Auxiliary/source/mirror/witness cases; no L. | J: pool and verified relation cases. Selected Basic oracle; separate reachable-state domain. |
| [GMBT](https://doi.org/10.1109/ASE56229.2023.00153) | DDPM fitting/sampling and executed novelty-guided generation. | Default fitted differentiable novelty surrogate explicitly corrects detached/discrete guidance; detached mode is diagnostic. | H clean; P eligible conditions. Diffusion/surrogate T; no L. | J: weights/optimizers, measured gradients and cases. Corrected study adaptation, not unchanged author algorithm. |
| [CureFuzz](https://doi.org/10.1145/3597503.3639149) | Fixed RND target, trained predictor, energy corpus and physical robustness probes. | Physical crash oracle, declared scales/coefficients; every probe charged. | H clean; P eligible conditions. Online RND T; no L. | J: target/predictor/optimizer, energy and probes. Task-adapted paper mechanism. |
| [RLMutation](https://arxiv.org/abs/2301.05651) | Real program mutants, population boundaries/killing, FOM and bounded HOM relations. | Selected RN/NDF/MTS/ILF/PAC/POC; source statistical discrepancies retained and disclosed. | Separate P native pipeline; L, ten matched continuation pairs. | N: population/pair/HOM evidence and learner assets. Six-operator subset, not full library. |
| [FS](https://doi.org/10.1145/3607835) | Problem-domain properties plus independent scalar physical-transition specification. | BDL/TD-update distribution and epsilon-greedy laws are scientifically inapplicable to MuZero. | H clean; P clean/sham. Physical property cases; no L. | J: property verdicts and explicit exclusions. Applicable subset; no fabricated neural-update oracle. |
| [MDPMorph](https://valerio-terragni.github.io/assets/pdf/li-issre-2025.pdf) | Matched physical pairs for reward-prefix progression and state/reward repeatability. | Selected MR2/4/5; positive-reward/determinism premises. A consistently poor policy may pass. | H clean; P clean/sham. Two executions per pair; no L. | J: full pairs and relation verdicts. Three justified relations, not the full portfolio. |
| [μPRL](https://arxiv.org/abs/2408.15150) | Paired learning, training replay, Fisher filtering and generated-suite mutation adequacy. | Selected SDF/NEI/SLS; weaker originals excluded, empty denominators unknown; exact NEI prefix reuse. | Separate P native pipeline; L, ten matched continuation pairs. | N: pair/configuration filters, scores and prefix receipts. Supported source families on a new continuation program. |

## Executable entry points, analysis units and development checks

The module prefixes below mean `cartpole_revision.frameworks.search`,
`cartpole_revision.frameworks.structural`, and `cartpole_revision.frameworks.learning`.
The CSV contains full callable paths and exact test references. All checks below
use development fixtures. Synthetic feedback tests do not become physical
experiments; real Gym/vendored-MuZero integration uses deliberately constructed
fixture weights, not the user's historical checkpoint. The shared native learner
also has a real Gym/MCTS continuation test; bounded scheduler tests do not
establish full population results or validate every operator empirically.

| Framework | Entry point | Native analysis unit | Focused development verification |
|---|---|---|---|
| AdaStop | `learning.make_engine("AdaStop", …)` | Sequential fixed-controller return-law comparison. | Permutation sequence and exact state/RNG resume. |
| F-Oracle | `learning.execute_native("F-Oracle", …)` | Reward-policy continuation trial; ten-policy default portfolio. | Fuzzy filtering/trend; bounded two-policy schedule. |
| CUSUM-RL | `learning.execute_native("CUSUM-RL", …)` | Chronological dataset and prespecified split family. | FQI/multiplier support gates and iteration resume. |
| DLBT | `structural.make_engine("DLBT", …)` | Goal/arm setup and conditional-safety suffix trials. | Actual IOAlergia; unsupported setup prevents suffix. |
| QD-Testing | `search.make_engine("QD-Testing", …)` | Initial-state policy execution; independent tester trials. | Archive replacement and pending-request restore. |
| STARLA | `search.make_engine("STARLA", …)` | Trajectory/sensor-intervention candidate and replay. | Required Q semantics; one-class status; state restore. |
| Indago | `search.fit_indago_asset; search.make_engine("Indago", …)` | Selected execution plus separately identified history fit. | Actual MLP/saliency fixture; artifact and support gates. |
| AlphaTest | `learning.execute_native("AlphaTest", …)` | Measured adaptation point across continuation blocks. | Bounded two-block search, first-block resume and heatmap. |
| NR-RL | `search.make_engine("NR-RL", …)` | Attack-profile/scale cases with shared clean controls. | Reduced grid, return formula and signed projection. |
| SBF | `structural.make_engine("SBF", …)` | Reference/setup/suffix/action-suite cases and pairs. | Physical search/fuzz paths; root evaluator roles/horizon. |
| MDPFuzz | `search.make_engine("MDPFuzz", …)` | Initial-state execution or charged sensitivity probe. | Both GMMs, real probe requests and density-state restore. |
| pi-Fuzz | `search.make_engine("pi-Fuzz", …)` | Elapsed-time relation with source/mirror/witness cases. | Actual Gym reflection symmetry and request restore. |
| GMBT | `structural.make_engine("GMBT", …)` | Generated initial-state execution; fitting cost separate. | Actual DDPM fit, attached/detached gradients and restore. |
| CureFuzz | `structural.make_engine("CureFuzz", …)` | Initial-state execution or charged robustness probe. | Actual RND update, frozen target and optimizer restore. |
| RLMutation | `learning.execute_native("RLMutation", …)` | Program configuration across matched continuation blocks. | Selected MTS/PAC operators and bounded NDF/ILF schedule. |
| FS | `structural.make_engine("FS", …)` | Applicable formal property by physical execution. | Independent scalar physics and full-precision traces. |
| MDPMorph | `structural.make_engine("MDPMorph", …)` | Source/follow-up pair costing two executions. | Pair restore, relation verdict and accounting separation. |
| μPRL | `learning.execute_native("μPRL", …)` | Mutant configuration across matched continuation pairs. | Fisher filters, exact NEI prefix and bounded SDF/NEI schedule. |

## Evidence and reporting boundaries

Detailed evidence: [search and robustness](search_evidence.md),
[structural and generative methods](structural_evidence.md),
[learning and statistical methods](learning_evidence.md), and
[analysis contract](analysis_contract.md).

Every actual physical execution retains its native role. Initial-state policy episodes,
controlled setup/suffixes, sensor/action interventions, relation pairs, statistical
populations and learning trials do not share an automatic failure-rate denominator.
A common 500-execution cap does not cover hidden continuation training. No pending,
artifact-blocked or inconclusive verdict is converted into FR=0. Applicable FS
problem properties execute even though its specific update/selection laws are
scientifically inapplicable; Indago's missing historical training evidence is a
different, potentially remediable artifact dependency.

Resume state includes mutable tester assets, learner optimizer/replay state where
required, pending units and RNG. Immutable compatible assets are reused by scientific
identity. Source code availability, passing development tests, dependency readiness,
scientific applicability and completion of actual production repetitions remain
separate facts. See the saved workload plan and generated completeness tables for
runtime status; this static register does not predeclare successful outcomes.
