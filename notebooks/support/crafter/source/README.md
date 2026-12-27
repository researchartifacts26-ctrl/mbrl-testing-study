# DreamerV3–Crafter applicability study: prospective v2, H=250

This package accompanies `DreamerV3_Crafter_Overnight_v2_H250.ipynb`. Open that notebook in your restored Python 3.12 / NVIDIA L4 Colab runtime, choose **Run all**, and approve the ordinary Google Drive mount if requested. The notebook contains this complete source package, verifies its hashes, installs/reuses pinned dependencies in a separate Python process, checks the real checkpoint and CUDA, and proceeds automatically into the declared campaign. No source ZIP upload is needed. The separately supplied ZIP is for inspection and reproducibility.

The default output directory is:

`/content/drive/MyDrive/mbrl-testing-revision/dreamerv3_crafter/dreamerv3_crafter_revision_v2_h250`

The original attachment and old 540-step campaign are preserved. Scientific identities, source hashes, calibration split, and seeds distinguish this new profile. This release is an implementation revision, not evidence that the study or all eighteen native methods are already complete.

## What runs

The default is `MODE='continue_campaign'`, all registered frameworks, all four conditions, and ten planned tester repetitions where tester repetitions are the correct unit. Each framework's prerequisites are checked; missing prerequisites remain visible. Independent native learning populations and chronological datasets are not copied ten times and presented as ten independent repetitions.

The common comparison budget remains **500 charged physical executions per run**. Setup, calibration, probes, validation, native evaluations and genuine learning have their own recorded roles and budgets. An interrupted physical execution is charged; a committed execution is reused by its exact request identity when the notebook resumes. A completed invocation is not automatically a complete study. A Colab disconnection can require another invocation; the notebook does not promise that the entire declared study fits into one night.

The new cap is **250 subject-policy actions** after setup. DLBT setup is capped at **150 actions**; other native setup histories have an explicit bound of 250, while ordinary action prefixes retain their separate 32-action bound. Consequently a test with setup can execute more than 250 total environment actions. All of these costs remain counted. The native Crafter environment time limit stays 10,000, distinct from this study's observation horizon.

The 250 choice is a prospective short-horizon profile informed by the earlier capped clean calibration mean of 245.075 under H=540. It is neither a literature-standard failure deadline nor a proof of an ideal horizon. Earlier data informed this design choice, so it is not an independent confirmation of those earlier findings. New seeds are used. Prefix outcomes at 100, 150, 200 and 250 actions are derived from the same trajectories; they do not reproduce the different adaptive search campaigns that would have resulted from independently running each horizon. A capped living trajectory is not labelled dead.

## Failure evidence and the seven RQs

The original common task endpoint, death or failure to obtain the declared minimum of one new achievement after policy handover, remains separately identified. Additional evidence includes survival/death/censoring, achievement attainment and shortfall, policy return, health losses, food/drink/energy depletion, achievement stagnation and repeated actions without observed progress. Numerical/action-domain errors, missing evidence, setup-only attempts and unachieved setup targets have separate execution/eligibility fields. These are not all asserted to be additional task failures.

The trace records temporal co-occurrence and progression. It does **not** infer that starvation, thirst, exhaustion or combat caused a death from endpoint inventory or health alone; death cause remains unresolved. The small event arrays are included in each NPZ trajectory and sufficient statistics are committed with each episode. No extra environment reset, policy action or random draw is introduced for this classification.

| RQ | Integrated evidence and interpretation |
|---|---|
| RQ1 | Common-task failures and framework-native claim/decision units are separate. An alarm is not an automatically correct fault detection. |
| RQ2 | Discovery progression by charged executions and observed environment steps, plus recorded time where covered. Setup/probe executions are visible. |
| RQ3 | This notebook supplies the DreamerV3–Crafter configuration. Cross-configuration conclusions require the other tested configurations; algorithm-only attribution is unsupported. |
| RQ4 | Recorded execution time per test and matched milliseconds per environment step, with separate parent timing scopes and explicit missing tails. Nested measurements are not added twice. |
| RQ5 | Completed tester-run counts and descriptive between-run spread; no pooled-episode confidence interval pretending adaptive episodes are independent trials. |
| RQ6 | Observable primary outcomes, precursor symptoms and execution issues are separate; categories are not counted as distinct underlying defects. |
| RQ7 | Independent replay/clean/sham/component validation and recorded fault activation/component effects precede interpretations of missing behavioral failures or alarms. |

## Framework fidelity and limitations

The registry retains all eighteen requested methods. This package does **not** claim that all eighteen now execute their full original native experiments on this checkpoint. `metadata/native_readiness_worker_0.json`, `metadata/workload_plan.json`, and `reviews/live_v2/framework_availability.csv` identify the implementation profile, prerequisites and observed execution status. Read these alongside `docs/native_fidelity_v2.md` and `docs/search_framework_fidelity.md`.

| Method or group | Treatment in this release |
|---|---|
| DLBT | Corrected finite-remaining-horizon controller, Bellman/replay mechanics checks, live positive-health/physical-clock gates, and explicit setup target eligibility. Unsupported abstract transitions stop inconclusively. A setup-only or target-unreached attempt is not a subject test or native effectiveness result. Abstraction and finite-budget scope remain declared. |
| MDPFuzz, CureFuzz | Corrected prospective paper-lifecycle adaptations: valid initial cases can enter after their probes even if the policy later dies. Later crashes are recorded but not admitted as corpus entries. CureFuzz restores novelty **or lower return** for noncrashing mutation admission. Representation and input-domain adaptations remain declared. |
| FS | Observed actor probabilities, proposed/executed actions and independent initial-health/clock/time-limit evidence. A missing witness yields unknown, not an assumed pass. |
| STARLA | Current actor/scalar-value interface lacks the native all-action Q contract and the selected deterministic-policy contract. This is an evaluated-profile/interface limitation, not a universal claim about MBRL. |
| pi-Fuzz | A justified nontrivial Crafter relaxation contract is not supplied. This is an adapter/domain-contract gap. |
| Indago | Requires genuine identified training-history configurations/outcomes. Calibration rollouts are not substituted for learning history. |
| CUSUM-RL | Native result held: the retained adapter uses episode order, whereas source within-trajectory time semantics have not been validated; state/Markov representation and action-support requirements also remain. Supplying a history path cannot cure this implementation gap. |
| F-Oracle | Genuine fuzzy-reward policy training and its learning trajectories are required. Ordinary old reward logs or a frozen inference checkpoint are not replacements. |
| RLMutation, μPRL | Genuine learner-program mutations and independent learning blocks are retained. Exact compatible saved assets can be reused. Default new-learning gate is off because authenticated full learner/replay origins and a validated exposure are not supplied. |
| AlphaTest | Tests its baseline-success requirement and bounded domain before any adaptation claim. An unsuccessful baseline yields an inconclusive native premise, not proof that all MBRL agents are incompatible. |
| Other executable procedures | Source-derived, explicitly scoped Crafter adaptations; observation/relational subsets and fixed-checkpoint statistical units remain visible. No full-author-benchmark equivalence is implied. |

The MDPFuzz/CureFuzz implementation uses eight recorded physical-state descriptors and authentic reset-plus-action-history cases. Those descriptors do not prove a Markov state. Categorical prefix edit distance is not physical distance between world seeds. CureFuzz follows the declared paper-lifecycle rule; some author benchmark scripts contain additional benchmark-specific admission/corpus rules, so exact script equivalence is not claimed. Its native crash mapping remains observed death, separately from the richer common-task diagnostics.

## Resource optimizations that preserve the declared units

- One resident Dreamer checkpoint per process; real restore and replay verification are reused within that process.
- The original acting-only cache can be reused only after its inventory, selection, metadata and copied payload hashes agree. Only the checkpoint artifact is reused across studies, not old scientific outcomes.
- Tester networks use the pinned Torch 2.5.1 CPU build when installation is needed; an already matching build is reused. Two CPU threads and one GPU subject worker avoid oversubscription.
- Exact compatible tester preparations and learning artifacts are reused by identity. The standard mutation population plan is 130 unique genuine jobs (10 shared originals, 60 RLMutation, 60 μPRL), not a new population for every tester repetition. This count is not a promise that those jobs can now run or are cheap.
- No inference-only weight noise is relabelled as a training mutation. No update count, learning origin, population size or scientific budget is silently reduced.
- Compact run reports refresh every 25 new episodes or approximately 120 seconds at safe checkpoints, plus close. Leader rollups read compact summaries, not every trajectory.
- Registered worker ownership supports disjoint jobs on separately provisioned resources. Default is one worker. Shared preparation must be produced by the preparation worker first; do not run duplicate owners or assume Google Drive provides a distributed lock. Multi-GPU batching in one process has not been validated.

## Reading results without rerunning experiments

`reviews/live_v2/` contains `report.json`, framework availability, run metrics, common primary failure types, observed outcomes, precursor symptoms/events, execution issues, achievement attainment, native claims, horizon outcomes, activation, stability/cost tables, and descriptive figures. Per-run subdirectories retain episode metrics, discovery progress and complete native-decision details. Raw journals and NPZ traces remain the evidence source for additional CPU-only analyses.

Set `MODE='analyze_only'` to refresh compact reports without environment execution. Full legacy forensic analysis is available explicitly through `crafter_revision.analysis.review(CONFIG, ...)` after the run; it reads saved evidence and does not require rerunning tests. Its heavier trace scans are not the automatic default. Reported live times have stated coverage/boundaries; missing timing tails are not filled with guesses. The old 179.84-hour lower bound is not imported into this new campaign.

If execution stops, rerun **the same notebook with the same controls**. Do not change scientific options inside a started study directory. Use a new study identity for changed horizons, seeds, or framework semantics. Pending prerequisites, unsupported contracts, errors and partial runs remain visible rather than being filled with zeros. `metadata/launch_worker_0.json` reports the latest invocation's status and stopping reason.

## Validation boundary and primary sources

`validation_v2/` contains offline mechanical/synthetic checks of this release. No user weights, real Colab GPU or live Crafter campaign were run during notebook construction. The actual runtime performs its own checkpoint, CUDA, controller and replay gates before production. Generated tables/figures are provisional until their trial completion, eligibility and provenance are checked.

Crafter's documented native time limit and termination semantics: https://pypi.org/project/crafter/1.2.2/

Crafter benchmark paper: https://arxiv.org/abs/2109.06780

Framework source URLs, selected revisions and adaptation boundaries are recorded in `docs/framework_evidence.json`, `docs/search_framework_evidence.json`, and `docs/native_framework_evidence.json`. The supplied original notebook is the historical implementation reference, not proof that each retained adapter is a complete native reproduction.
