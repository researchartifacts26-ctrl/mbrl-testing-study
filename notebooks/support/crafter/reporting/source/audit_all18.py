#!/usr/bin/env python3
"""Read-only evidence aggregation and source-text authentication. No study imports.

The notes are an analytical transcription of inspected source, not runtime tests.
Usage: python audit_all18.py --package-root DIR --source ZIP_OR_STAGED_DIR --out DIR
The original --results-zip spelling remains an alias for --source.
"""
from __future__ import annotations
import argparse, ast, collections, csv, hashlib, io, json
from pathlib import Path
import zipfile

EXPECTED_PACKAGE = '3a462fce46c94ff29367ad19d4bdeee781f232af1ca54328d30ba7f4ebf8753f'
EXPECTED_REVIEWED_SCIENTIFIC_CONTENT = '45751c093bf1735071c7a5bf271fc41d01db4341829d11edeabcbaef8383f7ca'
SUMMARY_SCIENTIFIC_FIELDS = (
    'run_id','framework','condition','tester_rep','stage','protocol','policy_horizon',
    'status','reason','model_id','scientific_config_id','study_id','study_manifest_id',
    'charged_physical_executions','committed_episodes','common_eligible_episodes',
    'common_task_failures','common_failure_rate','common_failure_rate_reason',
    'native_decision_records','native_fault_detection_accuracy',
    'native_fault_detection_accuracy_reason','native_claims',
)
# Explicit bookkeeping names only. Do NOT remove every key containing 'time':
# native_time_limit, episode_timeout, timer and step/update counts can be part of
# the scientific contract rather than wall-clock bookkeeping.
SEMANTIC_BOOKKEEPING_FIELDS = frozenset({
    'generated_at','generated_at_utc','created_at','created_at_utc','updated_at',
    'recorded_at','timestamp','session_id','worker_id','hardware_id',
    'source_mtime_ns','source_ctime_ns','read_finished_at',
})
NATIVE_INDEX_JSON_FIELDS = frozenset({'native_detail','evidence_episode_ids','independent_truth'})
COMMON_SIX = {'GMBT','MDPMorph','NR-RL','QD-Testing','MDPFuzz','CureFuzz'}
PRIMARY_REVIEW_SCOPE = {
 'AdaStop':'Current full primary paper Algorithm 3 and sequential-test sections checked for independently trained-policy population versus this fixed-checkpoint adaptation; no proof or exhaustive equivalence certification.',
 'F-Oracle':'Primary paper identity/abstract and author repository attribution checked. Detailed pipeline contract here comes from the authenticated historical audit and inspected Crafter code, not a new full author-code audit.',
 'CUSUM-RL':'Primary paper identity/abstract checked. The unsupported current temporal-axis/state-support gate is directly in authenticated source; full native-statistical assumptions were not re-proved.',
 'DLBT':'Five saved DLBT/AALpy primary author files locally rehashed against pinned-source receipts; controller, sampling and learning source reviewed. Web repository open unavailable; no new remote commit resolution or full method-equivalence proof.',
 'QD-Testing':'Author repository/primary publication identity checked; evaluated MAP-Elites implementation inspected. No newly pinned full author-code diff or complete optimizer-variant equivalence audit.',
 'STARLA':'Author repository identity checked; current all-action-Q capability gate inspected. Detailed source contract relies on the authenticated recorded audit; no newly executed native search or full author-code equivalence check.',
 'Indago':'Author repository training/classifier workflow instructions checked and conditional Crafter predictor code inspected. No new full historical source-tree comparison or native predictor validation.',
 'AlphaTest':'Author repository identity checked; actual baseline index and conditional adaptation code inspected. No adaptation experiment or full new author-code comparison.',
 'NR-RL':'Primary article identity, observation/action attack scope and author-code attribution checked; evaluated attack variants and saved metadata inspected. Direct repository open unavailable; no full revalidation of every source attack formula.',
 'SBF':'Official primary proceedings/search record checked; current bounded DFS/reference/safety/fuzz code inspected. Full PDF web open unavailable; detailed contract uses authenticated historical audit, not a new exhaustive author implementation comparison.',
 'MDPFuzz':'Primary replication repository identity checked and saved pinned mdpfuzz/pool author files rehashed; initial versus later corpus-admission source inspected. No full state-density equivalence proof for the Crafter representation.',
 'pi-Fuzz':'Author repository identity checked and current unproved-relaxation gate inspected. No new Crafter relaxation proof or complete re-derivation of the native theorem.',
 'GMBT':'Current connected parameter path inspected. Prior attached author-source static audit and archive receipt checked; its commit label was not independently remote-resolved. Current repository identity checked; no production optimizer tensors/gradient diagnostics supplied.',
 'CureFuzz':'Author repository identity and saved pinned benchmark author sources rehashed and selected lifecycle differences inspected; current paper-lifecycle/RND code inspected. No claim of identical benchmark artifact reproduction.',
 'RLMutation':'Primary paper identity/abstract checked; selected conditional mutation pipeline/source-phase operators inspected. No full new author-code/operator-equivalence or learned-population validation.',
 'FS':'Current full author-hosted primary PDF equations 19–20 and 27–32 checked against the domain/TD distinction; current property-evidence code inspected. No proof of complete formal correctness.',
 'MDPMorph':'Current full primary PDF MR4/MR5 definitions and assumption/threshold discussion checked; four saved author MR4/MR5 source files rehashed. Current evaluated MR4 semantics and zero-threshold configuration inspected. No claim of every relation/assumption reproduced.',
 'μPRL':'Primary paper identity/abstract checked; selected conditional learner operators, filtering and generator pipeline inspected. No new exhaustive author-code diff or mutation population validation.',
}

# All mechanisms below are the inspected Crafter variant; no assertion that an
# entire published implementation has been reproduced is encoded in this table.
NOTES = {
 'AdaStop': dict(
  evaluated_mechanism='Cumulative sequential permutation test with surviving permutation paths and step-down decisions. Two independent episode-score streams compare the clean fixed checkpoint with the selected fixed-condition checkpoint. Ten scores per arm per look, 10,000 permutations, alpha 0.05, at most 500 executions.',
  interface_additions='Crafter undiscounted episode returns and independent reset/agent streams provide the score samples; no paired common-random-number substitution.',
  omissions='No population of independently trained RL agents; no algorithm-level training-population claim; nonrejection is not equivalence.',
  learning='No subject learning in this fixed-checkpoint score-distribution variant.',
  fidelity='Executed statistical mechanism under an explicitly narrower fixed-checkpoint population.',
  disposition_class='executed_declared_variant',
  comparison='Native sequential-comparison outcomes only; not one common-FR denominator or independent training repetitions.',
  native_note='20 of 40 sequential comparisons rejected; conditions and individual comparisons are retained. A rejection is a score-distribution decision, not independently verified fault detection.',
  refs=['crafter_revision/native.py::run_adastop','crafter_revision/native_stats.py::SequentialPermutation']),
 'F-Oracle': dict(
  evaluated_mechanism='Only the native prerequisite gate was observed. Conditional code samples fuzzy reference-state/action policies, changes rewards during real learning, validates ordered learning traces, computes fuzzy compliance and trend, and compares the resulting policy-level verdicts.',
  interface_additions='Image-block features, compact fuzzy state membership and Crafter categorical intended actions; continuation-origin assets and checksummed learning traces are required by this selected realization.',
  omissions='No reward-policy learner, compliance trend assay, learned population or bug-classification effectiveness was executed in the current evidence.',
  learning='Requires actual reward-varied learning or exact compatible saved completed receipts with full ordered epoch traces. Frozen evaluation episodes cannot replace learning history.',
  fidelity='Conditional implementation exists; native effectiveness unavailable because exact assets were not linked and new learning was disabled.',
  disposition_class='missing_native_artifact_or_unexecuted_learning',
  comparison='Applicability and recorded prerequisite cost only; do not assign zero FR or zero native detection.',
  native_note='One prerequisite anchor is not ten independent trials. The saved gate does not prove that all source archives or the whole Drive lack recoverable assets.',
  refs=['crafter_revision/native.py::_fuzzy_policy','crafter_revision/native.py::_learning_epochs','crafter_revision/native.py::run_foracle','crafter_revision/native_backend.py::fuzzy_reward']),
 'CUSUM-RL': dict(
  evaluated_mechanism='The H250 implementation explicitly returns unsupported before the retained diagnostic adapter. That adapter constructs image/PCA sieve features and linear FQI/TD-influence multiplier statistics, but assigns episode order to the temporal index.',
  interface_additions='Fixed image/PCA representation and categorical action support would require a justified native statistical state representation.',
  omissions='Native within-trajectory time-axis correspondence, Markov sufficiency and state/action support were not validated. No stationarity test was executed.',
  learning='Does not inherently require new Dreamer training. An adequate chronological transition dataset is an additional artifact prerequisite, separate from the adapter defect.',
  fidelity='Known implementation-contract gap; distinguish it from intrinsic native impossibility and from missing data.',
  disposition_class='implementation_gap',
  comparison='Applicability and prerequisite cost only; no native stationarity result or common failure-rate denominator.',
  native_note='One unsupported chronological-dataset anchor. A stationary internal-agent fault is not automatically the environment nonstationarity alternative tested by the native method.',
  refs=['crafter_revision/native.py::run_cusum','crafter_revision/native_stats.py::linear_cusum','crafter_revision/native_readiness_v2.py::native_readiness_report']),
 'DLBT': dict(
  evaluated_mechanism='IOAlergia/AALpy 2.0.0 learns an MDP from actual calibration traces; finite-horizon reachability controllers attempt low-health, low-food and low-drink targets with at most 150 setup actions. Unsupported transitions stop. Eligible post-target policy trials alternate with clean comparisons, with target-wise repeated Fisher decisions and predeclared target budgets.',
  interface_additions='Crafter semantic state bins, raw health/clock handover gates, a bounded finite-horizon controller, complete Bellman-row/controller verification and explicit no-fallback behavior.',
  omissions='No unrestricted exact-state native DLBT claim; coarse observation/clock abstraction is not a verified Markov model or calibrated physical reachability probability. Setup misses are excluded from subject-test denominators. Unadjusted repeated Fisher looks are not confirmatory study p-values.',
  learning='Tester MDP fitting only from saved calibration data; no subject retraining.',
  fidelity='Executed corrected bounded setup variant with sharply limited target support.',
  disposition_class='executed_bounded_variant_with_conditional_support',
  comparison='Report separate target/subject-role outcomes and setup yield; 431 common-eligible tested-subject endpoints exist only for memory scaling, so exclude from the six balanced all-condition common-FR rankings.',
  native_note='19,920 setup attempts; 891 binary post-target safety outcomes across both arms (885 failures, 6 passes); 19,029 ineligible attempts. 431 tested-subject common endpoints have 429 common failures. The 105 Fisher looks are repeated dependent looks; 120 target-stop records include targets without usable comparisons. No native efficacy claim follows from a completed run label.',
  refs=['crafter_revision/search_models.py::_learn_dlbt','crafter_revision/search_models.py::reachability_controller','crafter_revision/search_models.py::run_dlbt','crafter_revision/runtime.py::RuntimeContext.evaluate']),
 'QD-Testing': dict(
  evaluated_mechanism='MAP-Elites archive over terminal health and achievement bins; authentic reset seed and bounded action-prefix mutations; uniform occupied-cell parent selection; replace an incumbent when policy-suffix return is lower. Fifty initialization executions, 10 by 11 descriptor bins.',
  interface_additions='Crafter seed/prefix input codec, two task-specific behavior descriptors, negative return as quality, and death as the native crash label.',
  omissions='Descriptor bins measure observable behavior diversity, not distinct underlying defects; no universal reachable-state coverage denominator or literal reproduction of every author benchmark.',
  learning='No subject training or learned tester model; adaptive archive state only.',
  fidelity='Executed paper-based independent task adaptation with declared representation and oracle.',
  disposition_class='executed_declared_variant',
  comparison='Eligible for common-task failure and discovery curves at matched physical budgets; native episode crash outcomes retained separately. Independent unit is tester repetition, not every adaptive case.',
  native_note='15,730 native crash positives among 19,999 binary episode records. Common failure also includes horizon-bounded no-achievement, so its numerator differs.',
  refs=['crafter_revision/search_basic.py::run_qd','crafter_revision/_search_common.py::mutate_case']),
 'STARLA': dict(
  evaluated_mechanism='The actual gate rejected the selected Dreamer interface before search. Conditional code would use all-action Q-value abstraction, a random-forest failure predictor and multiobjective evolutionary search.',
  interface_additions='Only categorical action-history candidates and a potential Q-vector capability contract are defined; no Q vector is fabricated.',
  omissions='Dreamer acting exposes categorical actor probabilities and scalar value, not the required action-value vector. Actor logits/probabilities were not substituted. No STARLA search or native failure population was executed.',
  learning='Conditional tester predictor fitting would be needed; obtaining a newly trained Q head would be a new adaptation outside the evaluated profile.',
  fidelity='Unsupported source contract in this evaluated subject interface; not a claim of impossibility for all MBRL agents.',
  disposition_class='unsupported_contract_in_evaluated_profile',
  comparison='Applicability only; no zero efficacy or FR entry.',
  native_note='Forty gated slots are 40 records of the same interface limitation, not 40 negative experimental trials.',
  refs=['crafter_revision/search_models.py::_q_buckets','crafter_revision/search_models.py::run_starla','crafter_revision/dreamer.py::DreamerSubject']),
 'Indago': dict(
  evaluated_mechanism='The actual runs stopped at the genuine-learning-history prerequisite. Conditional code discards an early chronology fraction, requires both outcome classes, forms configuration-grouped train/validation splits, fits a weighted neural failure predictor, then performs saliency-guided hill climbing.',
  interface_additions='One-hot categorical prefix/world-seed features, grouped split identity and recorded true history labels; bounded 100-epoch predictor and 25-step/10-neighbor search settings.',
  omissions='No eligible learning-history dataset, trained failure predictor or native generated test campaign was established. Frozen calibration traces were not relabeled as subject learning.',
  learning='Requires authentic identified learning histories; a verified saved history can satisfy this without retraining the subject. Predictor fitting alone is tester training.',
  fidelity='Conditionally implemented but native prerequisite not met by supplied linked history.',
  disposition_class='missing_native_history',
  comparison='Applicability and recorded prerequisite cost only; unavailable rather than zero FR.',
  native_note='Forty pending slots, zero charged subject executions; chronology, true labels, configuration identity and independent split constraints remain material.',
  refs=['crafter_revision/search_models.py::run_indago','crafter_revision/search_models.py::_mlp','crafter_revision/search_models.py::_group_split']),
 'AlphaTest': dict(
  evaluated_mechanism='Ten real baseline evaluations were executed; success rate 0.4 failed the frozen 0.8 baseline requirement. Conditional adaptation, exponential multiplier search, binary frontier refinement and regression checks were not reached.',
  interface_additions='Declared control-reliability/action-dropout and reward-scale environment rectangle; bounded continuation trials; no unproved dominance shortcut.',
  omissions='No adapted agents, plasticity frontier, adaptation/regression population or interpolation-based effectiveness conclusion. Baseline failure is not evidence that the framework itself cannot work.',
  learning='Would require real continuation learning or exact saved adaptation receipts after the initial baseline precondition; authenticated learner/replay inputs apply to this chosen origin.',
  fidelity='A genuine native precondition was measured and failed; main pipeline remains inconclusive.',
  disposition_class='measured_native_precondition_failed',
  comparison='Report baseline precondition and 10-execution cost; no AlphaTest native effectiveness or common-FR ranking.',
  native_note='One execution anchor, not ten independent tester repetitions. The baseline had 10 eligible native evaluations, mean return 12.31 and success rate 0.4.',
  refs=['crafter_revision/native.py::run_alphatest','crafter_revision/native.py::_environment','crafter_revision/native_backend.py::NativeEnvironment']),
 'NR-RL': dict(
  evaluated_mechanism='Matched control/attack observation pairs using nine heuristic perturbation combinations and capability-gated FGSM/PGD; epsilons 0.025, 0.05 and 0.1, PGD 25 steps. Pair alarm is a negative observed policy-return difference.',
  interface_additions='Image normalization and a differentiable floating observation relaxation for the recurrent categorical policy, preserving matched initial case/history and initial RNG.',
  omissions='Continuous additive/MAS action-channel operators are excluded for discrete categorical action IDs. Initial pairing does not guarantee coupled exogenous randomness after trajectories branch. A single observed return decrease is not a population-level robustness or fault-detection proof.',
  learning='No subject learning; white-box derivatives use the saved fixed actor.',
  fidelity='Executed observation-channel subset with declared image/recurrent-policy adaptation.',
  disposition_class='executed_operator_subset',
  comparison='Common endpoints are available, with both physical members of each pair charged; use pair-native metrics and run-level uncertainty rather than treating pairs as independent agent trainings.',
  native_note='5,237 of 10,000 attack/control pairs had reduced observed return. Zero baseline return leaves relative-change ratios undefined, not zero.',
  refs=['crafter_revision/search_oracles.py::run_nr','crafter_revision/dreamer.py::DreamerSubject']),
 'SBF': dict(
  evaluated_mechanism='Bounded actual-action DFS finds a successful reference prefix; sampled boundary probes and safety/interval suites follow; action-sequence fuzzing uses coverage, positive reward and negative reward terms. Performance alarms compare a policy execution with a successful reference replay.',
  interface_additions='Authentic reachable action prefixes and physical state/history fingerprints; goal is at least one achievement; declared finite DFS and fuzz budgets; each native comparison charges both physical executions.',
  omissions='Bounded DFS failure is not proof of an unreachable goal or bad state. Sampled stochastic witnesses are not universal transition statements. Short goal/termination monitors and setup/reference roles do not supply the common H250 subject endpoint.',
  learning='No subject retraining or surrogate model; adaptive search/reference construction only.',
  fidelity='Executed bounded paper-based action-sequence adaptation, with four inconclusive DFS runs.',
  disposition_class='executed_bounded_search_with_inconclusive_runs',
  comparison='Native reference/policy and boundary-witness units only; no common-FR denominator despite substantial physical execution.',
  native_note='36 budget-exhausted runs and 4 inconclusive runs; 82 of 5,990 reference/policy comparisons alarmed, and 0 of 2,132 boundary probes reported a witness. These are separate native questions.',
  refs=['crafter_revision/search_oracles.py::run_sbf','crafter_revision/search_oracles.py::_sbf_monitor']),
 'MDPFuzz': dict(
  evaluated_mechanism='Online marginal/joint Gaussian-mixture trajectory coverage, sensitivity-weighted corpus selection, lower-return or low-coverage mutation admission, and real sensitivity probes. Version mdpfuzz_initial_admission_v2 retains valid initialization cases after probes even when their policy rollout crashes; later crashing mutations are recorded but not admitted.',
  interface_additions='Eight semantic trajectory descriptors and reset-seed/categorical-prefix mutations; input distance is a declared codec distance, not a physical-state metric. Lifecycle-changing identities refuse legacy resume.',
  omissions='Descriptor density is not complete Markov-state occupancy. Sensitivity probe records are numeric metrics, not additional binary crash verdicts. This is a task adaptation of the stated replication mechanism.',
  learning='Online tester mixture fitting and corpus adaptation; no subject learning.',
  fidelity='Executed corrected corpus-lifecycle adaptation tied to authenticated source.',
  disposition_class='executed_declared_variant',
  comparison='Common endpoints available; charge initialization and sensitivity probes. Native crash denominator excludes numeric probe-only decisions.',
  native_note='14,912 crash positives among 18,020 binary generated-case records; 1,980 sensitivity records are nonbinary metrics, not missing crash tests. Common failures are 16,448 of 20,000 physical eligible episodes.',
  refs=['crafter_revision/search_basic.py::run_mdpfuzz','crafter_revision/search_basic.py::OnlineGaussianMixture','crafter_revision/search_basic.py::sequence_log_density']),
 'pi-Fuzz': dict(
  evaluated_mechanism='The actual runs stopped because no verified nontrivial success-preserving relaxation was supplied. Conditional reachable-walk pool, diversity and relaxation-oracle code was not executed.',
  interface_additions='A complete state/history and matched environment-randomness relaxation interface is required; arbitrary inventory, pixel and prefix mutations are not declared relaxations.',
  omissions='No source-justified relaxation proof, native oracle pairs or policy-fault outcomes. The missing relation is not a theorem that no Crafter relaxation can exist.',
  learning='No inherent subject retraining; task-specific relation justification is the unresolved requirement.',
  fidelity='Unsupported relation contract in the evaluated profile, distinct from an intrinsic framework limitation.',
  disposition_class='unsupported_contract_in_evaluated_profile',
  comparison='Applicability only; no zero native violation or common FR.',
  native_note='Forty gated slots and zero physical executions. A wrapper/proxy cannot be counted as native simply because it produces a perturbed input.',
  refs=['crafter_revision/search_oracles.py::run_pi_fuzz']),
 'GMBT': dict(
  evaluated_mechanism='A posterior-mean diffusion generator with a connected score-function novelty correction. Saved sampled reverse paths are fixed, but Gaussian log probabilities are rebuilt through self.mean(path[index], k), which depends on generator parameters; cost times log probability is differentiated. Sixty initial executions, 2,000 initial denoising steps, 50 diffusion steps, 50-case tuning intervals, 20 normal refresh cases and 100 tuning denoising steps.',
  interface_additions='Crafter reset-seed/categorical-prefix codec, eight terminal semantic descriptors and novelty visit counts; square-root alpha-bar forward noising; correction and update schedule are explicit adaptations.',
  omissions='Not an unchanged reproduction of the released author artifact, not the detached-guidance implementation from another configuration, and not proof of an unbiased full history-dependent novelty gradient. Production gradient diagnostics and generator tensors are outside this audit; recorded native indexes do not reconstruct gradients.',
  learning='Tester generator fitting only; no subject retraining.',
  fidelity='Executed corrected score-function variant, identified by all current binary decision summaries as paper_objective_score_function_correction. Static connectivity and fixture-test source do not establish every production gradient norm or guidance benefit.',
  disposition_class='executed_corrected_variant',
  comparison='Common endpoints and native episode-crash counts are available under the corrected-variant label. Causal fault-discovery claims remain subject to separate replay validation.',
  native_note='16,429 native crash positives among 19,998 binary records; 16,432 common task failures. The source fixture test checks nonzero gradients/parameter changes, but this read-only audit did not execute it and lacks live update diagnostic files.',
  refs=['crafter_revision/search_models.py::DiffusionGenerator','crafter_revision/search_models.py::run_gmbt','tests/test_search_methods.py::NeuralTesterTests.test_diffusion_guidance_has_actual_gradient']),
 'CureFuzz': dict(
  evaluated_mechanism='Sequential random-network-distillation novelty with fixed target and trained predictor; real terminal-state robustness probes; reward/novelty/robustness seed energy. Version curefuzz_paper_lifecycle_v2 retains valid initial cases after probes; later noncrashing mutations are admitted when novel OR lower return than the selected parent.',
  interface_additions='Eight semantic trajectory descriptors, seed/prefix inputs, terminal Euclidean robustness, persisted selected-parent identity and bounded RND model; lifecycle changes require a new scientific identity.',
  omissions='No additional robustness admission threshold or corpus expiry. The declared target is the paper lifecycle, not identical benchmark-specific repository heuristics. Semantic novelty is not a count of distinct defects.',
  learning='Actual tester RND fitting; no subject learning.',
  fidelity='Executed corrected paper-lifecycle task adaptation with genuine RND updates in the implementation; saved outcome counts alone do not measure the benefit of each energy term.',
  disposition_class='executed_declared_variant',
  comparison='Common endpoints available, including charged initialization/probe cost; native episode crash and numeric robustness outputs remain separate.',
  native_note='16,535 native catastrophic-failure positives among 19,999 binary episode records; 1,979 robustness records are numeric metrics rather than missing or negative alarms.',
  refs=['crafter_revision/search_basic.py::run_curefuzz','crafter_revision/search_basic.py::RND','crafter_revision/search_basic.py::log_energy']),
 'RLMutation': dict(
  evaluated_mechanism='Only the exact-asset/new-learning prerequisite gate was observed. Conditional code prepares real original/mutant learning populations, evaluates them on shared baseline cases, constructs boundary environments, and applies source Gaussian-GLM/effect/power criteria with separately labeled paired sensitivity.',
  interface_additions='Selected RN, M, Ra, R, MTS and MSU transition-ingestion mutations act at the learner boundary while preserving clean physical trace truth. Continuation-origin and learning-block identities are explicit; source-phase learning is required.',
  omissions='Other native operators and higher-order mutation are outside the frozen selected profile (higher_order=false). No real original/mutant population, boundary suite or killing result is established. Inference-only weight perturbations do not stand in for training-phase mutations.',
  learning='Requires actual original and source-phase mutant learning or exact compatible completed receipts; continuation requires matching learner, optimizer/replay identity and exposure.',
  fidelity='Selected conditional native pipeline exists but assets were unlinked and new learning disabled; current result is unavailable, not failed efficacy.',
  disposition_class='missing_native_artifact_or_unexecuted_learning',
  comparison='Applicability and prerequisite cost only; no mutation score or common FR.',
  native_note='One anchor, zero physical executions. A snapshot of acting weights does not satisfy a matched mutant-training population.',
  refs=['crafter_revision/native.py::run_rlmutation','crafter_revision/native_backend.py::TransitionMutator','crafter_revision/native_backend.py::_operator_configuration']),
 'FS': dict(
  evaluated_mechanism='Reachable problem-domain property cases inspect observation domain, actual initial nonterminal evidence, transition observation closure and real actor action domain. Separate Dreamer numerical diagnostics are recorded as extensions.',
  interface_additions='Crafter actual trace evidence and provenance for health/time predicates; frozen categorical actor output checks; explicit clause applicability.',
  omissions='Tabular Q initialization, epsilon-greedy sampling and Bellman/BDL tabular TD updates are outside this Dreamer profile. Numerical neural checks do not validate those omitted source clauses or the complete program.',
  learning='No subject learning for evaluated domain clauses; native learning-update clauses were not evaluated.',
  fidelity='Executed declared formal-property subset with extensions kept separate.',
  disposition_class='executed_operator_subset',
  comparison='Native property-case violation outcomes only; not common task FR and not a proof of complete formal correctness.',
  native_note='0 violations among 1,600 actual property cases; 40 applicability-contract records have no binary alarm by design.',
  refs=['crafter_revision/native.py::run_fs','crafter_revision/fs_evidence.py::evaluate_trace']),
 'MDPMorph': dict(
  evaluated_mechanism='MR4 only: repeat the same complete initial episode/history/RNG case, compare observed eight-feature semantic state trajectories with summed Euclidean distance plus a length penalty, and alarm when distance exceeds the frozen threshold plus numerical tolerance (both zero). Each pair charges two physical executions.',
  interface_additions='Complete recurrent-history/RNG matching and Crafter semantic state projection; the strict zero threshold is explicitly frozen, with no threshold-training manifest in this study.',
  omissions='MR1.1/1.2/1.3, MR2, MR3.1/3.2/3.3 and MR5 were not executed. MR5 is reward-sequence consistency in the primary paper and is omitted here; native incompatibility is not established. No new relation or post-result threshold selection is introduced.',
  learning='No subject learning in evaluated MR4; optional threshold calibration code exists but was not used by the frozen threshold_manifest=null configuration.',
  fidelity='Executed narrow MR4 observed-trajectory repeatability subset; do not label this as all of MDPMorph or MR4/MR5.',
  disposition_class='executed_operator_subset',
  comparison='Both common physical endpoints and native paired violations are available. A consistent failing trajectory can satisfy MR4; pairs are correlated, so use tester-level stability rather than pretending 20,000 independent cases.',
  native_note='0 violations among 10,000 MR4 pairs while 16,822 of 20,000 common endpoints failed the task criterion. This is compatible with the relation asking repeatability rather than task success.',
  refs=['crafter_revision/search_oracles.py::run_mdpmorph','crafter_revision/search_oracles.py::_trajectory_distance','tests/test_search_methods.py::SearchTests.test_mdpmorph_exact_repetition']),
 'μPRL': dict(
  evaluated_mechanism='Only the exact-native-asset gate was observed. Conditional code creates actual original/mutant learning blocks, replays recorded training configurations, applies source Fisher killing and triviality filters, selects the nearest eligible mutant configuration, and constructs weak quality-of-control and learned strong-predictor suites.',
  interface_additions='Selected SDF, NEI, SEC, SNU and SPV learner operators map to Dreamer discount horizon, training exposure, entropy regularization and slow-value update schedule/rate; matched original configuration and provenance are required.',
  omissions='SNR/SMR and other unevaluated operators are not silently replaced by recurrent inference faults. No native mutant filtering, strong predictor or weak/strong mutation score was executed. One-class predictors or an empty eligible mutant set would be inconclusive, not zero effectiveness.',
  learning='Requires real source-phase original/mutant learning populations or exact compatible completed receipts and actual training-configuration histories; shorter exposure must be an actual matching prefix.',
  fidelity='Selected conditional pipeline, currently unavailable due to unlinked assets/new-learning gate; no native effectiveness established.',
  disposition_class='missing_native_artifact_or_unexecuted_learning',
  comparison='Applicability and recorded prerequisite cost only; mutation-score denominator unavailable.',
  native_note='One anchor, zero physical executions. Ten planned learning blocks must not be confused with ten executed populations.',
  refs=['crafter_revision/native.py::run_muprl','crafter_revision/native.py::_training_cases','crafter_revision/native_backend.py::_operator_configuration']),
}

def sha(data): return hashlib.sha256(data).hexdigest()
def ensure(condition,message):
    if not condition:raise ValueError(message)
def semantic_value(value):
    if isinstance(value,dict):
        return {k:semantic_value(v) for k,v in value.items() if k not in SEMANTIC_BOOKKEEPING_FIELDS}
    if isinstance(value,list):return [semantic_value(v) for v in value]
    return value
def canonical_bytes(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf-8')
def reviewed_scientific_content(z,summaries):
    """Authenticate scientific content, not export bytes or timing tails.

    The fixed empirical prose is allowed only for this reviewed set of outcomes.
    Full native index fields (including claim truth, p-values, baseline details,
    mechanism counters and case/episode identity) are retained. Export timestamps
    and explicitly named session/hardware bookkeeping are removed recursively.
    Extra traces, resource samples, timing tails and regenerated CSV ordering do
    not change this digest. A changed native verdict or denominator does.
    """
    per_run={};indexes={}
    for summary in summaries:
        missing=[key for key in SUMMARY_SCIENTIFIC_FIELDS if key not in summary]
        ensure(not missing,'Missing required scientific summary fields: '+str(missing))
        rid=summary['run_id']
        ensure(rid not in per_run,'Duplicate production summary: '+rid)
        row={key:summary[key] for key in SUMMARY_SCIENTIFIC_FIELDS}
        row['native_claims']=sorted(row['native_claims'],key=lambda x:(x['claim'],x['unit'],str(x.get('native_variant'))))
        member=f'reviews/live_v2/runs/production/{rid}/native_decision_index.csv'
        data=z.read(member);native_rows=[]
        reader=csv.DictReader(io.StringIO(data.decode('utf-8-sig')))
        ensure(reader.fieldnames is not None and {'decision_id','claim','unit','native_alarm','native_detail'}.issubset(reader.fieldnames),'Missing native index schema: '+member)
        for value in reader:
            parsed={}
            for key,item in value.items():
                if key in SEMANTIC_BOOKKEEPING_FIELDS:continue
                if key in NATIVE_INDEX_JSON_FIELDS and item:
                    # Current independent_truth is either empty or JSON. If a
                    # future exporter uses a plain explanatory string, preserve
                    # the string rather than invent a parsed truth assignment.
                    try:item=json.loads(item)
                    except json.JSONDecodeError:pass
                parsed[key]=None if item=='' else semantic_value(item)
            native_rows.append(parsed)
        ids=[x['decision_id'] for x in native_rows]
        ensure(len(ids)==len(set(ids)),'Duplicate native decision ID: '+member)
        native_rows.sort(key=lambda x:x['decision_id'])
        content=dict(summary=semantic_value(row),native_decisions=native_rows)
        per_run[rid]=sha(canonical_bytes(content));indexes[member]=sha(data)
    return dict(schema='crafter_reviewed_scientific_content_v1',
                semantic_sha256=sha(canonical_bytes(per_run)),per_run_semantic_sha256=per_run,
                source_native_index_sha256=indexes,
                summary_fields=list(SUMMARY_SCIENTIFIC_FIELDS),
                native_scope='Every production native-index field; JSON details parsed; rows sorted by decision ID',
                excluded_bookkeeping_fields=sorted(SEMANTIC_BOOKKEEPING_FIELDS),
                full_raw_trace_contents_in_digest=False,
                additional_trace_coverage_or_timing_tails_change_digest=False)
class EvidenceStore:
    """Read only a supplied ZIP or an explicit staged study directory.

    Directory inventory is bounded to the already-generated reviews and metadata
    trees. It does not enumerate weights, inference caches, external Drive paths,
    or execute a study analysis command. Member reads reject path traversal.
    """
    def __init__(self,path):
        self.path=Path(path);self.archive=None
        if self.path.is_dir():
            self.kind='staged_directory';self.root=self.path.resolve()
            self.names=sorted(str(p.relative_to(self.root)) for name in ['reviews','metadata']
                              if (self.root/name).is_dir() for p in (self.root/name).rglob('*') if p.is_file())
        elif self.path.is_file() and zipfile.is_zipfile(self.path):
            self.kind='zip';self.archive=zipfile.ZipFile(self.path);self.names=self.archive.namelist()
        else:raise ValueError('Source must be a supplied ZIP or staged study directory')
        required=['metadata/study_manifest.json','reviews/live_v2/run_metrics.csv']
        missing=[name for name in required if name not in self.names]
        if missing:raise ValueError('Source root lacks required saved reports: '+', '.join(missing))
    def __enter__(self):return self
    def __exit__(self,*exc):
        if self.archive:self.archive.close()
    def namelist(self):return list(self.names)
    def read(self,name):
        if Path(name).is_absolute() or '..' in Path(name).parts:raise ValueError('Unsafe evidence member name')
        if self.archive:return self.archive.read(name)
        path=(self.root/name).resolve()
        if not path.is_relative_to(self.root):raise ValueError('Evidence member escapes staged source')
        return path.read_bytes()
def write_json(path,data): path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def write_csv(path,rows):
    if not rows: return
    fields=list(rows[0])
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:
            w.writerow({k:json.dumps(v,ensure_ascii=False,sort_keys=True) if isinstance(v,(list,dict)) else v for k,v in r.items()})
def function_locations(text):
    tree=ast.parse(text); locations={}
    def visit(nodes,prefix=''):
        for n in nodes:
            if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
                name=prefix+n.name; locations[name]=[n.lineno,n.end_lineno]
                if isinstance(n,ast.ClassDef): visit(n.body,name+'.')
    visit(tree.body)
    return locations
def inspect_native_metadata(z,summaries):
    """Optional immutable native-index detail scan, with missing files explicit."""
    result={};names=set(z.namelist())
    for framework in ['NR-RL','GMBT','CureFuzz','QD-Testing','MDPMorph']:
        claims=collections.Counter();attacks=collections.Counter();variants=collections.Counter();lifecycle=collections.Counter();versions=collections.Counter();distances=collections.Counter();perrun={};receipts={};missing=[]
        for s in summaries:
            if s['framework']!=framework:continue
            name=f"reviews/live_v2/runs/production/{s['run_id']}/native_decision_index.csv"
            if name not in names:missing.append(name);continue
            data=z.read(name);receipts[name]=sha(data);minimum=None;maximum=None
            key='rnd_updates' if framework=='CureFuzz' else 'fit_version' if framework=='GMBT' else 'archive_size' if framework=='QD-Testing' else None
            for r in csv.DictReader(io.StringIO(data.decode('utf-8-sig'))):
                d=json.loads(r.get('native_detail') or '{}');claims[r['claim']]+=1
                if r.get('native_variant'):variants[r['native_variant']]+=1
                if 'attack' in d:attacks[json.dumps(d['attack'],sort_keys=True)]+=1
                if 'lifecycle_schema' in d:lifecycle[d['lifecycle_schema']]+=1
                if 'fit_version' in d:versions[d['fit_version']]+=1
                if 'distance' in d:distances[str(d['distance'])]+=1
                if key and key in d:
                    v=d[key];minimum=v if minimum is None else min(minimum,v);maximum=v if maximum is None else max(maximum,v)
            if key:perrun[s['run_id']]={f'min_{key}':minimum,f'max_{key}':maximum}
        result[framework]=dict(claims=dict(claims),native_variants=dict(variants),attack_config_counts=dict(attacks),lifecycle_schema_counts=dict(lifecycle),fit_version_counts=dict(versions),trajectory_distance_counts=dict(distances),per_run_counters=perrun,native_index_receipts=receipts,missing_native_indexes=missing)
    return dict(scope='Recorded native-index metadata, not independent reconstruction of optimizer updates or native correctness. Missing staged indexes are explicit.',data=result)
def main():
    p=argparse.ArgumentParser();p.add_argument('--package-root',type=Path,required=True);p.add_argument('--source','--results-zip',dest='source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((a.package_root/'release_manifest.json').read_text())
    checks=[]
    for name,expected in manifest['files'].items():
        actual=sha((a.package_root/name).read_bytes())
        checks.append(dict(path=name,expected_sha256=expected,actual_sha256=actual,match=expected==actual))
    computed_id=sha(json.dumps(manifest['files'],sort_keys=True,separators=(',',':')).encode())
    ensure(computed_id==manifest['package_id']==EXPECTED_PACKAGE and all(x['match'] for x in checks),'Evaluated source package authentication failed')
    spec=list(csv.DictReader((a.package_root/'docs/framework_evidence.csv').open(encoding='utf-8-sig')))
    ensure(set(NOTES)=={x['framework'] for x in spec} and len(spec)==18,'Framework registry is not the reviewed eighteen-framework scope')
    with EvidenceStore(a.source) as z:
        source_kind=z.kind
        summaries=[json.loads(z.read(n)) for n in z.namelist() if '/production/' in n and n.endswith('/summary.json')]
        run_csv=list(csv.DictReader(io.StringIO(z.read('reviews/live_v2/run_metrics.csv').decode('utf-8-sig'))))
        run_csv={r['run_id']:r for r in run_csv if r['stage']=='production'}
        study=json.loads(z.read('metadata/study_manifest.json'))
        frozen=study['definition']['scientific_configuration']
        summary_refs={json.loads(z.read(n))['run_id']:dict(member=n,sha256=sha(z.read(n))) for n in z.namelist() if '/production/' in n and n.endswith('/summary.json')}
        # Read native decision indexes as immutable evidence, not as code.
        alpha=next(r for r in summaries if r['framework']=='AlphaTest')
        alpha_member=f"reviews/live_v2/runs/production/{alpha['run_id']}/native_decision_index.csv"
        alpha_rows=list(csv.DictReader(io.StringIO(z.read(alpha_member).decode('utf-8-sig'))))
        alpha_detail=json.loads(alpha_rows[0]['native_detail'])
        absent_diagnostics=[n for n in z.namelist() if 'guidance' in n.lower() or 'gmbt_generator' in n.lower()]
        mechanism_metadata=inspect_native_metadata(z,summaries)
        selected_source_receipts={x['member']:x['sha256'] for x in summary_refs.values()}
        for name in ['metadata/study_manifest.json','reviews/live_v2/run_metrics.csv',alpha_member]:selected_source_receipts[name]=sha(z.read(name))
        selected_source_digest=sha(json.dumps(selected_source_receipts,sort_keys=True,separators=(',',':')).encode())
        scientific_content=reviewed_scientific_content(z,summaries)
    ensure(len(summaries)==525==len(run_csv),'This frozen completed-cohort audit requires all 525 production summaries and registry rows')
    scientific_content['expected_semantic_sha256']=EXPECTED_REVIEWED_SCIENTIFIC_CONTENT
    scientific_content['matches_reviewed_content']=scientific_content['semantic_sha256']==EXPECTED_REVIEWED_SCIENTIFIC_CONTENT
    write_json(a.out/'reviewed_scientific_content_check.json',scientific_content)
    ensure(scientific_content['matches_reviewed_content'],
           'Saved scientific outcomes/native data differ from the reviewed December 6 evidence. The frozen empirical prose was not reused. Review the semantic-content diagnostic and update the fidelity assessment for the changed evidence; this message does not request a campaign rerun.')
    metric_checks=[]
    for s in summaries:
        r=run_csv[s['run_id']]
        for key in ['framework','condition','status','common_eligible_episodes','common_task_failures','charged_physical_executions','native_decision_records']:
            ensure(str(s[key])==r[key],'Saved summary/registry mismatch: '+str((s['run_id'],key,s[key],r[key])))
        metric_checks.append(s['run_id'])
    source_index={}
    for entry in spec:
        implementation_files=json.loads(entry['implementation_files'])
        for name in implementation_files+json.loads(entry['verification_files']):
            authenticated=name in manifest['files']
            optional_verification_only=not authenticated and name not in implementation_files
            ensure(authenticated or optional_verification_only,
                   'Implementation source is outside the authenticated release: '+name)
            if name not in source_index:
                path=a.package_root/name
                if not path.is_file():
                    ensure(optional_verification_only,'Missing mandatory authenticated source: '+name)
                    source_index[name]=dict(sha256=None,present=False,manifest_authenticated=False,
                        optional_verification_only=True,symbols={},
                        availability_reason='Historical verification-only reference is outside the 74-file release manifest and is not supplied; no authentication or verification result is claimed.')
                    continue
                data=path.read_bytes()
                source_index[name]=dict(sha256=sha(data),present=True,manifest_authenticated=authenticated,
                    optional_verification_only=optional_verification_only,
                    availability_reason='Supplied ancillary verification-only source is not authenticated by the release manifest.' if optional_verification_only else None,
                    symbols=function_locations(data.decode()) if name.endswith('.py') else {})
    # Some ancillary interface evidence is outside the per-framework file list.
    for name in ['crafter_revision/runtime.py','crafter_revision/dreamer.py','crafter_revision/planning.py','crafter_revision/fs_evidence.py','crafter_revision/_search_common.py','crafter_revision/native_readiness_v2.py']:
        data=(a.package_root/name).read_bytes()
        ensure(name in manifest['files'],'Interface source is outside the authenticated release: '+name)
        source_index[name]=dict(sha256=sha(data),present=True,manifest_authenticated=True,
                               optional_verification_only=False,availability_reason=None,symbols=function_locations(data.decode()))
    rows=[];counts=[];native=[];bycond=[];sources=[];bad_refs=[]
    for entry in spec:
        f=entry['framework'];notes=NOTES[f];g=[r for r in summaries if r['framework']==f]
        stat=dict(collections.Counter(r['status'] for r in g))
        refs=[]
        for ref in notes['refs']:
            name,symbol=ref.split('::'); item=source_index[name];lines=item['symbols'].get(symbol)
            if lines is None or not item['manifest_authenticated'] or not item['present']:bad_refs.append(ref)
            refs.append(dict(file=name,symbol=symbol,lines=lines,sha256=item['sha256']))
        row=dict(framework=f,observed_runs=len(g),conditions=sorted({r['condition'] for r in g}),status_counts=stat,
                 disposition_class=notes['disposition_class'],evaluated_mechanism=notes['evaluated_mechanism'],
                 interface_additions=notes['interface_additions'],omissions_and_limits=notes['omissions'],learning_prerequisite=notes['learning'],
                 fidelity_assessment=notes['fidelity'],charged_physical_executions=sum(r['charged_physical_executions'] for r in g),
                 primary_contract_verification_scope=PRIMARY_REVIEW_SCOPE[f],full_native_equivalence_established=False,
                 common_eligible_episodes=sum(r['common_eligible_episodes'] for r in g),common_task_failures=sum(r['common_task_failures'] for r in g),
                 balanced_common_comparison_eligible=f in COMMON_SIX,comparison_scope=notes['comparison'],native_output_unit_from_contract=entry['native_output_unit'],
                 native_interpretation=notes['native_note'],native_fault_detection_accuracy=None,
                 accuracy_unavailable_reason='Independent truth matched to each native claim/unit is not supplied; activation and behavioral outcomes are separate.',
                 frozen_parameters=frozen['frameworks'][f],source_references=refs,primary_sources=json.loads(entry['sources']),
                 underlying_spec_status_is_preexecution=True,source_package_id=EXPECTED_PACKAGE)
        rows.append(row)
        for (status,reason),number in collections.Counter((r['status'],r.get('reason')) for r in g).items():
            counts.append(dict(framework=f,status=status,reason=reason,runs=number,interpretation_class=notes['disposition_class']))
        for cond in sorted({r['condition'] for r in g}):
            h=[r for r in g if r['condition']==cond]
            bycond.append(dict(framework=f,condition=cond,runs=len(h),status_counts=dict(collections.Counter(r['status'] for r in h)),
                               physical=sum(r['charged_physical_executions'] for r in h),common_eligible=sum(r['common_eligible_episodes'] for r in h),common_failures=sum(r['common_task_failures'] for r in h)))
        claims=collections.defaultdict(collections.Counter)
        for r in g:
            for c in r['native_claims']:
                key=(c['claim'],c['unit'],c.get('native_variant'))
                for k in ['decision_records','positive','negative','unavailable']:claims[key][k]+=c[k]
        for (claim,unit,variant),totals in claims.items():
            nonbinary=claim in {'mdpfuzz_sensitivity','curefuzz_terminal_robustness','formal_specification_clause_applicability','mdpmorph_operator_scope','nr_action_channel_eligibility'}
            native.append(dict(framework=f,claim=claim,unit=unit,native_variant=variant,**totals,
                               unavailable_field_semantics='No binary alarm by design: numeric metric or scope declaration' if nonbinary else 'No eligible binary native decision when unavailable > 0',
                               independent_units_not_assumed=True))
        for idx,src in enumerate(json.loads(entry['sources']),1):
            url=src.get('url') or src.get('repository')
            sources.append(dict(framework=f,reference_id=f'{f}:{idx}',title=src.get('title'),url=url,repository=src.get('repository'),
                                doi=src.get('doi'),recorded_commit=src.get('commit'),recorded_release=src.get('release'),locations=src.get('locations'),
                                provenance='Historical authenticated framework_evidence.csv; commit not newly remote-resolved by this audit',note=src.get('note')))
    ensure(not bad_refs,'Missing inspected source symbols: '+str(bad_refs))
    qa=dict(framework_count=len(rows),production_summary_count=len(summaries),unique_production_run_ids=len({r['run_id'] for r in summaries}),
            total_physical=sum(r['charged_physical_executions'] for r in summaries),total_common_eligible=sum(r['common_eligible_episodes'] for r in summaries),
            balanced_six_common_eligible=sum(r['common_eligible_episodes'] for r in summaries if r['framework'] in COMMON_SIX),
            balanced_six_common_failures=sum(r['common_task_failures'] for r in summaries if r['framework'] in COMMON_SIX),
            common_eligible_framework_count=sum(r['common_eligible_episodes']>0 for r in rows),
            native_accuracy_null_run_count=sum(r.get('native_fault_detection_accuracy') is None for r in summaries),
            source_files_verified=len(checks),source_file_hashes_all_match=True,package_id=EXPECTED_PACKAGE,
            ancillary_verification_references=[dict(path=name,**item) for name,item in source_index.items() if item.get('optional_verification_only')],
            source_kind=source_kind,results_zip_sha256=sha(a.source.read_bytes()) if source_kind=='zip' else None,
            selected_source_evidence_sha256=selected_source_digest,all_525_summary_metrics_match_export_csv=True,
            reviewed_scientific_content_sha256=scientific_content['semantic_sha256'],
            frozen_empirical_prose_semantically_authenticated=True,
            alpha_baseline=alpha_detail.get('baseline'),gmbt_production_guidance_files_present=absent_diagnostics,
            gmbt_guidance_inventory_scope='Complete supplied ZIP member list' if source_kind=='zip' else 'Explicit staged reviews and metadata trees only; unlisted original-study artifacts were not searched',
            no_experimental_modules_imported=True,new_subject_executions=0,new_training_jobs=0,experimental_source_modified=False,
            analysis_scope='Current saved-result aggregates and authenticated source semantics; no new fidelity/efficacy experiments')
    ensure(qa['total_physical']==170334 and qa['native_accuracy_null_run_count']==525,'Reviewed physical-execution/native-accuracy aggregate mismatch')
    ensure(qa['balanced_six_common_eligible']==119996 and qa['balanced_six_common_failures']==98057,'Reviewed common-outcome aggregate mismatch')
    ensure(qa['source_files_verified']==74,'Expected all 74 evaluated source files')
    write_json(a.out/'all18_fidelity_applicability.json',rows);write_csv(a.out/'all18_fidelity_applicability.csv',rows)
    write_csv(a.out/'framework_run_dispositions.csv',counts);write_csv(a.out/'framework_condition_support.csv',bycond)
    write_csv(a.out/'native_claim_units_by_framework.csv',native);write_csv(a.out/'primary_sources.csv',sources)
    write_json(a.out/'source_reference_index.json',source_index);write_json(a.out/'source_authentication.json',dict(manifest_sha256=sha((a.package_root/'release_manifest.json').read_bytes()),computed_package_id=computed_id,file_checks=checks))
    write_json(a.out/'fidelity_audit_qa.json',qa);write_json(a.out/'production_summary_receipts.json',summary_refs)
    write_json(a.out/'observed_native_mechanism_metadata.json',mechanism_metadata)
    write_json(a.out/'selected_source_evidence_receipts.json',selected_source_receipts)
    write_json(a.out/'frozen_framework_configuration.json',dict(protocol=frozen['protocol'],episode=frozen['episode'],frameworks=frozen['frameworks'],study_identity=study['identity']))
    md=['# Crafter H250: all 18 framework fidelity and applicability audit','',
        'Analysis date: 6 December 2026. Scope: the saved DreamerV3–Crafter H250 study only. This is an applicability audit of the **actually evaluated variants**, not a certification that every published framework was reproduced in full. No study module was imported, no subject or environment was run, no training was performed, and no experimental source was changed.','',
        '## Evidence and interpretation','',
        f'The authenticated package is `{EXPECTED_PACKAGE}`. All 74 release-manifest file hashes match, and the canonical manifest file-map hash reproduces that package ID. The source is a {source_kind}; its selected evidence-member receipt digest is `{selected_source_digest}`.'+ (f' The supplied ZIP SHA256 is `{qa["results_zip_sha256"]}`.' if qa['results_zip_sha256'] else '') +' All 525 production summaries match the exported run-metrics fields used here. Its aggregate counts are 170,334 charged physical executions. There are 119,996 common-eligible endpoints across the six balanced methods and another 431 conditional DLBT endpoints.','',
        'The source registry (`docs/framework_evidence.csv`, decoded as UTF-8 with BOM) was written before production execution. Its pending/runtime-preflight fields are historical specification fields; current saved outcomes supersede them. Existence of a conditional function or fixture test is not evidence that its native pipeline ran. Source references below identify functions and their authenticated file hashes in source_reference_index.json.','',
        'Historical verification-only references outside the canonical release manifest are optional and explicitly labeled unavailable or unauthenticated in the source index. They are not counted among the 74 authenticated files or used as authenticated mechanism evidence. All implementation, interface and mechanism references remain mandatory.','',
        f'The fixed empirical explanations in this audit are gated by scientific-content digest `{EXPECTED_REVIEWED_SCIENTIFIC_CONTENT}` over each production run\'s outcome/identity fields and complete native decision-index contents. Mutable export timestamps and explicitly named session/hardware bookkeeping are excluded. Additional saved traces and elapsed-time tails can be supplied without changing this scope. A changed verdict, denominator, baseline detail or native decision prevents the old prose from being published. This is a frozen-cohort report, not a generic audit of future experimental results.','',
        'A completed or budget-exhausted job means its configured procedure stopped under its rule. It does not establish independent fault detection. Every one of the 525 summaries leaves native fault-detection accuracy unavailable. Common-task failures, native binary alarms, numeric native diagnostics, prerequisites and support declarations use separate denominators. Records whose schema calls them unavailable can be nonbinary numeric/scope records by design, rather than a failed computation.','',
        'Forty slots mean four condition profiles times ten tester repetitions for a fixed subject. Five native-only methods use one execution anchor each; that anchor is not an independent training population. Adaptive cases, matched pairs, sequential looks and shared controls must not be treated as independent replicates.','',
        '## All 18 methods','',
        '| Method | Current saved disposition | Physical executions | Common-eligible endpoints | Reporting scope |',
        '|---|---|---:|---:|---|']
    for r in rows:
        status='; '.join(f'{n} {s}' for s,n in r['status_counts'].items())
        scope='Balanced common outcomes + own native units' if r['balanced_common_comparison_eligible'] else 'Conditional target outcomes + native units' if r['framework']=='DLBT' else 'Native units / applicability only'
        md.append(f"| {r['framework']} | {status} | {r['charged_physical_executions']:,} | {r['common_eligible_episodes']:,} | {scope} |")
    md += ['', 'The saved `scientifically_inapplicable` statuses for STARLA and pi-Fuzz are interpreted narrowly as unsupported contracts in the evaluated profile. CUSUM-RL is an implementation gap. Indago, F-Oracle, RLMutation and μPRL are missing linked native artifacts/history or unexecuted learning, not native impossibility. AlphaTest measured a failed baseline precondition. SBF retained four inconclusive bounded searches.','',
           '## Exact evaluated mechanisms and limits','']
    for i,r in enumerate(rows,1):
        md += [f"### {i}. {r['framework']}",'',f"**Assessment:** {r['fidelity_assessment']}",'',r['evaluated_mechanism'],'',
               f"**Interface/adaptation:** {r['interface_additions']}",'',f"**Omissions and limits:** {r['omissions_and_limits']}",'',
               f"**Learning/history requirement:** {r['learning_prerequisite']}",'',f"**Observed native evidence:** {r['native_interpretation']}",'',
               f"**Comparison eligibility:** {r['comparison_scope']}",'',f"**Primary-contract verification scope:** {r['primary_contract_verification_scope']}",'', '**Authenticated source:** '+ '; '.join(f"`{x['file']}::{x['symbol']}` (lines {x['lines'][0]}–{x['lines'][1]})" for x in r['source_references'])+'.','',
               '**Primary contract sources:** '+ '; '.join(f"[{s.get('title') or s.get('repository')}]({s.get('url') or s.get('repository')})" for s in r['primary_sources'] if s.get('url') or s.get('repository'))+'.','']
    md += ['## Cross-configuration reporting rule','',
           'This table is the Crafter instantiation of the common reporting template. Preserve the same field definitions across other configurations, but fill them from each configuration’s actual code, frozen manifest and saved evidence. Do not transfer Crafter’s corrected GMBT label to a detached-guidance configuration or transfer another configuration’s fault to Crafter. Do not infer MR5 execution from the MDPMorph paper or from another notebook. Keep capability limitations, missing artifacts, implementation gaps, finite-budget inconclusiveness, measured failed preconditions and zero observed native alarms distinct.','',
           '## Files and reproducibility','',
           '`audit_all18.py --source ZIP_OR_STAGED_DIR --package-root EVALUATED_PACKAGE --out REPORT/fidelity` reads the supplied saved-results ZIP or explicit staged study directory and authenticated source text. The original `--results-zip` flag remains an alias. It does not import experimental modules. The CSV/JSON preserve exact frozen parameters, source references, current status counts and comparison scope. `native_claim_units_by_framework.csv` retains every native claim separately. `framework_condition_support.csv` makes condition-specific support visible. `primary_sources.csv` records the source registry’s bibliography and original commit provenance without inventing missing pins.','']
    (a.out/'all18_fidelity_applicability.md').write_text('\n'.join(md),encoding='utf-8')
    bib=['# Primary bibliography and provenance','',
         'Bibliographic identity and historical commit labels below are transcribed from authenticated docs/framework_evidence.csv. A recorded commit is not automatically a new remote verification. Current web access can verify a paper/repository identity without verifying that every historic source file matches the commit. Missing pins remain missing. GMBT’s prior attached-source audit explicitly states its archive-comment commit was not independently resolved against the remote repository.','']
    for r in sources:
        if r['url']:
            bib.append(f"- **{r['reference_id']}** — [{r['title'] or r['repository']}]({r['url']})."+ (f" Recorded commit: `{r['recorded_commit']}`." if r['recorded_commit'] else '') + (f" Locations: {r['locations']}." if r['locations'] else '') + (f" Note: {r['note']}" if r['note'] else ''))
    (a.out/'primary_sources.md').write_text('\n'.join(bib)+'\n',encoding='utf-8')
    print(json.dumps(qa,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
