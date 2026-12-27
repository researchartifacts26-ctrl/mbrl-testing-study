# DreamerV3–Crafter: H250 study profile

This directory contains the Crafter controller, testing methods, analysis code and development tests. Use [N06_DreamerV3_Crafter.ipynb](../../../N06_DreamerV3_Crafter.ipynb) to configure and run the study. Source and dependency versions are specified in the configuration and manifests.

## Experiment settings

The H250 profile uses `crafter_revision.config.overnight_settings`, all registered frameworks, four conditions and ten planned tester repetitions where repetitions are the applicable unit. Learning populations and chronological datasets have their own units and are not counted as repeated tester runs.

The common comparison budget is **500 charged physical executions per run**. Setup, calibration, probes, validation, native evaluations and learning have separate roles and budgets in the records. Interrupted physical executions are charged. Completed executions can be reused when their request identities match.

The observation horizon is **250 subject-policy actions after setup**. DLBT setup has a 150-action cap. Other native setup histories have a 250-action bound; ordinary action prefixes have a separate 32-action bound. A test with setup can therefore execute more than 250 environment actions. Crafter's environment time limit is 10,000 actions.

H250 is a short-horizon profile informed by a clean calibration mean of 245.075 under H540. It uses separate seeds. The calibration informed the design, so H250 is not an independent confirmation of that calibration. Prefix outcomes at 100, 150, 200 and 250 actions come from the same trajectories; they are not separately executed adaptive search campaigns. A living trajectory at the cap is recorded as censored.

## Outcomes

The common task endpoint is death or failure to obtain at least one new achievement after policy handover. Records also contain survival, achievement shortfall, policy return, health losses, food/drink/energy depletion, achievement stagnation and repeated actions without observed progress. Numerical errors, invalid actions, missing evidence, setup-only attempts and unreached setup targets have separate execution and eligibility fields.

Event traces describe the timing and co-occurrence of observations. They do not identify a cause of death from endpoint inventory or health alone. The event arrays are stored in NPZ trajectories, with episode summaries in the journal.

| Question | Recorded evidence |
|---|---|
| RQ1 | Common-task outcomes and framework-native decisions, with their respective units and eligibility rules |
| RQ2 | Discovery progression by charged executions, environment steps and measured time |
| RQ3 | Results for DreamerV3–Crafter; cross-configuration analysis requires the other configurations |
| RQ4 | Execution time per test and milliseconds per environment step, with timing coverage and nesting |
| RQ5 | Completed tester runs and between-run variation |
| RQ6 | Primary outcomes, precursor symptoms and execution issues |
| RQ7 | Replay, clean/sham controls, fault activation and component validation |

Adaptive episodes are not treated as independent repetitions. Observed failure categories do not establish distinct underlying defects. Timing totals exclude duplicate nested measurements and identify missing intervals.

## Testing methods

The registry contains eighteen methods. Their implementation profiles and prerequisites are described in [native_fidelity_v2.md](docs/native_fidelity_v2.md), [search_framework_fidelity.md](docs/search_framework_fidelity.md) and the framework evidence tables. Runtime status is recorded in `metadata/native_readiness_worker_0.json`, `metadata/workload_plan.json` and `reviews/live_v2/framework_availability.csv`.

| Method | Scope and requirements |
|---|---|
| DLBT | Finite-remaining-horizon controller with Bellman/replay checks, positive-health and physical-clock gates. Unsupported abstract transitions are inconclusive. Setup-only and target-unreached attempts are outside native effectiveness denominators. |
| MDPFuzz, CureFuzz | Valid initial cases enter after their probes; later crashes are recorded outside the corpus. CureFuzz admits noncrashing mutations for novelty or lower return. Both use declared Crafter input and state representations. |
| FS | Checks actor probabilities, proposed/executed actions, initial health, the physical clock and time limit. Missing witnesses yield unknown results. |
| STARLA | The actor/scalar-value interface lacks the selected all-action Q and deterministic-policy contracts. |
| pi-Fuzz | Requires a justified nontrivial Crafter relaxation relation. |
| Indago | Requires identified training configurations and outcomes. Calibration rollouts do not supply training history. |
| CUSUM-RL | Held because episode order in the adapter has not been validated against the source within-trajectory time semantics. State/Markov and action-support requirements also apply. |
| F-Oracle | Requires policy learning under fuzzy reward functions and the corresponding learning trajectories. |
| RLMutation, μPRL | Use learner-program mutations and independent learning blocks. Compatible assets can be reused by identity. New learning is disabled by default because authenticated learner/replay origins and validated exposure are required. |
| AlphaTest | Checks baseline success and the declared domain before adaptation. An unsuccessful baseline leaves the native premise inconclusive. |
| Other procedures | Task-specific implementations with the selected observations, relations and statistical units listed in the method documents. |

MDPFuzz and CureFuzz use eight physical-state descriptors and reset-plus-action-history inputs. The descriptors do not establish a Markov state, and categorical prefix edit distance is not a physical distance between world seeds. CureFuzz uses its declared paper-lifecycle rule; benchmark-specific author-script rules may differ. Its crash endpoint is observed death.

## Execution and recovery

- One Dreamer checkpoint is resident per process. The acting cache is used after checking its inventory, selection, metadata and payload hashes.
- Tester networks use Torch 2.5.1 CPU when installation is required. The default is two CPU threads and one GPU subject worker.
- Tester preparations and learning assets are reused by identity. The mutation plan contains 130 unique jobs: 10 shared originals, 60 RLMutation and 60 μPRL. Prerequisites and execution budgets still apply to each job.
- Reports refresh every 25 new episodes or about 120 seconds at safe checkpoints, and at close.
- Worker ownership assigns disjoint jobs to separately provisioned resources. The default is one worker. Shared inputs must be prepared before their consumers run; Google Drive is not a distributed lock. Multi-GPU batching within one process has not been validated.

After interruption, resume with the same notebook settings and study directory. Different horizons, seeds or method settings require a different study identity. `metadata/launch_worker_0.json` records invocation status and stopping reason. Missing prerequisites, unsupported contracts and partial runs have explicit statuses.

## Analysis

`reviews/live_v2/` contains framework availability, run metrics, task outcomes, precursor events, execution issues, achievements, native claims, horizon summaries, activation, stability and cost tables. Per-run directories contain episode metrics, discovery progress and native decisions. Journals and NPZ traces provide the underlying records.

`MODE='analyze_only'` produces reports from saved records without environment execution. `crafter_revision.analysis.review(CONFIG, ...)` provides additional trace analysis. Runtime reports state their timing coverage; missing intervals are not imputed.

`validation_v2/` contains mechanical and synthetic development checks. Experiment outcomes require the runtime's checkpoint, CUDA, controller and replay checks and the corresponding execution records.

## Sources

- [Crafter 1.2.2](https://pypi.org/project/crafter/1.2.2/): environment time limit and termination behavior.
- [Crafter benchmark paper](https://arxiv.org/abs/2109.06780).
- Framework references, source revisions and adaptations: `docs/framework_evidence.json`, `docs/search_framework_evidence.json` and `docs/native_framework_evidence.json`.
- [Controller and oracle profiles](docs/historical_reconciliation.md): distinctions between the fallback, H540 and H250 profiles.
