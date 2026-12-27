# Native fidelity and feasibility in the prospective Crafter profile

This package is an explicitly scoped applicability implementation. Code presence, a successfully restored inference runtime, and a method's native alarm are different facts. None establishes that all 18 published frameworks have been reproduced faithfully or that an injected fault has been correctly detected. The original archive and historical results are not rewritten by this revision.

## DLBT correction actually used by the runner

`crafter_revision.search_models.run_dlbt` calls the integrated finite-horizon compiler, not the former stationary/unbounded value-iteration controller. The reviewed diagnostic helper is identified by SHA-256 `4d6e4b49c25938f8d9008600c210a743b9e6136152b8f96177d41502224b65df`. The integrated module also records its own source hash in the prepared-controller identity and verification receipt.

The backward recurrence uses values at `remaining−1` when selecting the action for `remaining`. Each compiled remaining-step row is checked independently in dictionary form. This catches a syntactically valid, rehashed but Bellman-inconsistent controller. A deterministic synthetic preflight also checks a remaining-budget action switch, raw positive health, physical clock consistency, unsupported-transition stopping, and the setup cap. These checks do not reset an environment or read weights.

Prepared artifacts comprise `controllers.json` and `controller_validation.json` beneath the separate `dlbt_controllers` artifact. Controllers include their model provenance, full source graph, compressed remaining-step action table, checksum, semantic horizon, fallback policy, and unresolved scientific limitations. Old unversioned pending cases are rejected instead of being silently resumed using a different controller.

### Declared execution variant

The setup is one sequential environment trajectory from one fresh reset, with at most 150 setup actions. The callback's elapsed-step count must agree with the physical semantic clock. The normalizing horizon is taken from the actual `episode.max_steps`, including 250 for the new short-horizon profile; a 540 normalization is not retained accidentally.

The new execution profile sets `fallback_policy="stop"`. An unsupported observation transition cannot trigger an action obtained by nearest-state projection. Such a setup stops inconclusively. A directly observed known target label can be recognized with finite, positive raw health even if the transition that reached it was not in the graph; that unmodeled path remains flagged and does not validate graph reachability. Target-unmet setup runs produce no subject-test phase. A native pass/fail requires a safely reached target, a valid oracle-eligible row, and at least one subject-policy action. Ineligible setup attempts remain visible as inconclusive work and costs, outside the native pass/fail denominator.

This is a named corrected bounded variant. The source abstraction still bins living low health and zero health together, and coarse elapsed bins do not prove physically timed graph reachability. Raw checks prevent accepting death as a live target; they do not repair the model's abstract probabilities. The `production_ready=False` field means full native scientific equivalence is not certified; mechanically guarded prospective execution remains explicitly identified. The native repeated Fisher looks, when used, remain optional-stopping source decisions rather than confirmatory study p-values.

Recommended explicit settings for the notebook are:

```python
config['frameworks']['DLBT'].update(
    controller_version='crafter_dlbt_finite_horizon_v2',
    fallback_policy='stop',
    setup_steps=150,
)
```

## All18 methods receive scoped feasibility evidence

Call `native_readiness_v2.native_readiness_report(config, subject_description=None, archive_inventory=None)` before the campaign. `planning.workload_plan` embeds the same report. The report reads small JSON manifests and file metadata, counts source-format replay chunks, and checks declared input sizes/hash-record coverage. It does not hash or deserialize weights, authenticate replay payloads, execute CUDA, fit a tester, or launch learning.

The report separates these cases:

| Method or group | Finding for this implementation/profile | Permitted conclusion |
|---|---|---|
| STARLA | Current sampled Dreamer actor does not expose the required source-valid all-action Q abstraction | A subject-interface contract is unsupported here; no claim of universal MBRL incompatibility |
| pi-Fuzz | No validated nontrivial Crafter relaxation contract is instantiated | Missing task-adapter contract; the framework itself is not declared impossible |
| Indago | Needs authentic identified learning histories and true labels/configurations | Unlinked or invalid history is an artifact limitation; frozen calibration does not replace it |
| F-Oracle | Needs real reward-policy learning plus complete ordered learning-epoch traces | Missing receipts/disabled creation do not prove native incompatibility |
| RLMutation and μPRL | Need genuine selected learning operators and matched original/mutant populations; μPRL additionally needs actual original training configurations | Partial/bounded continuation must be labeled as such; inference weight noise is not a faithful replacement |
| AlphaTest | Needs valid baseline/regression measurements and genuine bounded adaptations | Its adaptive frontier jobs are additional, separately capped work |
| CUSUM-RL | Current adapter uses episode-index time; native within-trajectory time-axis equivalence is unresolved, alongside pixel/PCA Markov sufficiency and action/state support | Hold native claims even when a chronological manifest exists; no new Dreamer training is intrinsically required by CUSUM |
| DLBT | Corrected bounded controller with explicit abstraction limitations | Report the declared variant and setup outcomes; no corrected FR follows from setup-only execution |
| Other implemented methods | Declared subsets/variants and runtime preconditions are recorded individually | Mechanical and live evidence, not registry membership, determine what was actually evaluated |

CUSUM is explicitly held in planning. The v2 execution dispatcher must honor the same contract gate. Merely setting `markov_state_verified=True` or supplying a chronological path is not a validation of the different time axis. No speculative within-trajectory rewrite is introduced in this revision.

## Genuine native learning and reuse

The existing backend contains a real full Dreamer learner bridge: world-model, imagination, actor/value, and optimizer updates; original batch/sequence and training ratio are preserved. Transition/reward mutations are applied where training consumes data, and configuration mutations change the corresponding learning setting. They are not replaced by perturbing inference weights.

With the default six selected RLMutation operators and six μPRL operators over ten independent blocks, the fixed preparation plan has 130 unique jobs: 10 matched originals, 60 RLMutation jobs, 60 μPRL jobs. The same original scientific job is reused across framework consumers. The key contains the source/configuration, origin, seed, data schedule, operator, exposure, and implementation identity, but not the requesting framework or tester repetition. Reusing the artifact does not create another independent training block. Ten tester repetitions therefore do not turn 130 preparation jobs into 1300 jobs. F-Oracle reward policies and AlphaTest adaptive frontiers have separate bounded dependency counts.

The configured original/mutant populations remain genuine learning populations. Reducing independent blocks or exposure changes the scientific profile and precision; it must be disclosed. A shorter continuation is not a full-training mutant. There is no claim that hundreds of fitted testers are thousands or millions of newly trained Dreamer agents.

An exact native receipt is consulted before all new-learning creation gates, including invocation block selection and the new-job cap. Exact completed jobs can therefore be reused without spending another learning job. Source/replay inputs are authenticated on actual native use, using complete manifest coverage; already authenticated unchanged files are cached by path, hash, size, modification time, and change time within the process.

### What can run from the available evidence

The supplied restoration output authenticates the pinned inference package/configuration and reports inference-weight size. It does not itself authenticate a full optimizer checkpoint, replay contents, training RNG/data-stream state, or a native-learning receipt. Inventory of a roughly 2 GB `agent.pkl` and 2080 replay chunks is a concrete recovery lead. It does not prove those components have been recovered compatibly, nor that original initial configurations/learning trajectories are present in the form required by Indago/μPRL/F-Oracle.

The bounded native learner can be attempted only when an appropriate origin is explicitly declared, required manifests are linked, file identity is authenticated by the backend, full-tree restore/replay checks succeed, positive step/update caps are set, and exact job IDs or a declared family are selected. `source_training_manifest` uses `checkpoint_dir`; `replay_manifest` uses `directory`. Each contains a `files` list of paths, sizes, and SHA-256 hashes covering all required checkpoint/replay files. A metadata-ready report intentionally leaves `payload_content_authenticated=False` until actual backend checks occur.

`allow_new_learning=False` means new learning is disabled in this invocation. It does not mean the user never authorized research work or that the framework cannot run. Missing manifest links mean the selected origin has not been established. The diagnostic searches only declared manifests and exact job IDs; it never claims to have searched an entire machine or archive. Independent supported methods can continue while native prerequisites remain pending.

If native execution is enabled after real provenance recovery, set positive `steps`, `max_updates`, `max_new_jobs_this_invocation`, explicit `allowed_training_job_ids` (preferred) or `allowed_job_families`, and `blocks_this_invocation`. Do not change `origin_kind` to bypass a failed continuation check: source-random `from_start` is a different experiment and may be much more expensive. The notebook should preserve default inference-only execution while these inputs are unresolved and export the precise pending reasons.

## Verification scope

The new synthetic tests verify finite-horizon policy mechanics, live setup gates, exact current-horizon integration, source integrity, zero-subject-test exclusion, honest artifact attribution, CUSUM's held contract, unique-job accounting, and missing-FS-evidence behavior. Native reuse/runtime tests check the real orchestration paths using explicitly synthetic subjects. They do not establish real GPU execution, native-method effectiveness, fault activation, or all published assumptions.
