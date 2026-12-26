"""Evidence-bound endpoint and lineage decisions for the pinned PETS snapshot.

Pure standard-library analysis. This module neither opens original experiment
files nor edits historical completion labels. A terminal native population
outcome is different from a common testing repetition and from publication
approval. Unknown values and projection omissions never become zero.
"""
from collections import Counter, defaultdict
import hashlib
import json

VERSION = "pets_publication_evidence_audit_v1"
FRAMEWORKS = ("AdaStop", "F-Oracle", "CUSUM-RL", "DLBT", "QD-Testing", "STARLA",
              "Indago", "AlphaTest", "NR-RL", "SBF", "MDPFuzz", "pi-Fuzz", "GMBT",
              "CureFuzz", "RLMutation", "FS", "MDPMorph", "μPRL")
ORIGINAL_SOURCE_ID = "31dfafdf8f6ce79f6adce9ce49d54d63d9b90607ec333664d1b9c0268d2c4f83"
EMBEDDED_ORIGINAL_ZIP_SHA256 = "cf7be17c9bbec9462fde3a372f7e71861ac1dbda4a26db6b94b3cc2f3618af2c"
# Recomputed from the original package embedded in BOTH uploaded execution
# notebooks, using planning.source_identity(): canonical digest of file hashes.
ORIGINAL_SOURCE_FILE_SHA256 = {
    "__init__.py": "2603a5d9316a2c4a6c5a015ac0dc8e5b092120c6d956596b1f861de772a2669c",
    "_learning_alpha.py": "00fe2b2dd990ac55879ad2fdc94cabfa13626de391dcfafe9fd79e906eb00955",
    "_learning_common.py": "de11b0292b4a51b7ee1d382e167c665a5d81d0f76a340231f8d85a392d8c9552",
    "_learning_population.py": "d39620ffb4c290fa8b0c61536f68a2ec5a15bcfbcee1abc93a36f2964d93cf1e",
    "_learning_stats.py": "f330545a4c5a9b8c4841a91208ce1347235a637a9901c9729a850fc88c3395a0",
    "analysis.py": "0670896855e2d3f57e455c6d67309a0822a18886cc8643c423e3df4201e9c439",
    "campaign.py": "71de4dcf953b48ddd5b5e37419a2fdfabb2f582e3989c07ab69bb7e142bc9780",
    "config.py": "23b26ef42f9457198afd9fd0b2b64e477d881e5310d548c10685d7ef3f930b76",
    "context.py": "f8e73d8fbe1b76c250438cab03600e231d4642227698eb036566f534cec71eff",
    "fuzz_math.py": "418355ae6b6fc6404a45455dc0e75f977a986c087365f63a5568634e9267e72d",
    "learning_analysis.py": "2b907e3b9c2bff9f6c97088222af2ff2c2fe15d9d4db79ae5d4df91e72b7a8e4",
    "methods_fuzz.py": "f83b29d42cc8d3285bd34b73b0269bada80ea0bbcaef39c14bfcb09c4a02835a",
    "methods_guided.py": "72af5ac37248a14705ea12c73b152893f36ad303cedd36311eaf63cb909d4b0d",
    "methods_learning.py": "28dae2238a0702eb3d674f05c7a282519afc38eb6b38164ec453ec7556197517",
    "persistence.py": "8e9df35dfab0fc71a8ffaaad6a2b27a317fb42c5cbf0821640dfc72e8d48a10c",
    "planning.py": "a484dc177e4ef5e82c59f6c68012bc0cc4e24141d8fa305277e17237070ff4dd",
    "statistics.py": "024a522e24e4b4f542f3b1de2ef7166fbb5e5a0098ba671eb0c802e4b903401f",
    "subject.py": "f8e54ef71939b78f2844b38ee39ec0e42aca973e17c92af6dae2b24c24338407",
    "task.py": "7135187db0b7067410e88ee2ed4cda606a5922897283d4af56eba5bad33db99f",
    "training.py": "f8c15617615a6c9855fe0b4fae61cec0328eccf32f058e15fa5f36cc66c37797",
    "util.py": "67b267f3f5b1f3bbf568d984cae336c2316c10c68d3e0bb88cff39a774e61588",
}

ENDPOINT_NOTES = {
    "AdaStop": "Sequential two-arm return-distribution comparison; mixed arm identities are not one-controller whole-run task FR.",
    "F-Oracle": "Learning-program fuzzy compliance trend under reward variants; a native heuristic alarm is not independently established program fault truth.",
    "CUSUM-RL": "Optimal-Q stationarity for an explicitly action-grid-restricted MDP; inconclusive alarms remain abstentions, not true negatives.",
    "DLBT": "Differential target-population cost monitoring and guided-prefix policy-suffix safety; separate claims and actors, not whole-policy FR.",
    "QD-Testing": "Task failure on executed test episodes; archive-elite outcome is a separate method endpoint.",
    "STARLA": "Archive candidate replay and eligible policy episodes; invalid replay and tester-fit inconclusiveness remain visible; retained ledger dispute stays unresolved.",
    "Indago": "Task failure under generated tests for the saved controller; test-generator training is not another independent trained agent repetition.",
    "AlphaTest": "Continual adaptation/regression frontier from native training; not a common fixed-controller testing repetition.",
    "NR-RL": "Performance under declared sensor/actuator perturbations; robustness controls are a selected subset, not whole-run common FR.",
    "SBF": "Policy performance relative to a tester-controlled fuzz trace; intervention and policy executions are separate actors.",
    "MDPFuzz": "Task failure on generated test episodes for the saved fixed controller.",
    "pi-Fuzz": "Avoidable-failure relaxation-pair endpoint and native witnesses; not_exposed does not establish an optimal or fault-free policy.",
    "GMBT": "Task failure on generated test episodes; paired guidance does not turn episode failures into independent causal faults.",
    "CureFuzz": "Task failure on generated test episodes for the saved fixed controller.",
    "RLMutation": "Independent trained-mutant population killing; corrected C handoff is an explicit execution variant, not extra tester repetitions or historical process-error erasure.",
    "FS": "Common task FR and formal/property contract verdicts are distinct endpoints; low return is not itself an FS property violation.",
    "MDPMorph": "Common task FR and separately specified metamorphic-relation verdicts; stochastic CEM does not provide universal deterministic MR truth.",
    "μPRL": "Mutant killability/triviality calibration precedes generator adequacy; an empty eligible mutant set yields undefined mutation scores, not score zero.",
}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _omitted(value):
    return isinstance(value, dict) and (value.get("__projection_omitted__") is True
                                       or value.get("__analysis_summary_omitted__") is True)


def _terminal(s):
    values = s.get("method_summaries", [])
    return values[-1].get("status") if values else None


def _population_ids(s):
    ids = set()
    for item in s.get("method_summaries", []):
        value = item.get("summary")
        if isinstance(value, dict):
            for body in (value, value.get("block_evidence", {})):
                if isinstance(body, dict) and isinstance(body.get("population_verdict_id"), str):
                    ids.add(body["population_verdict_id"])
    for wrapper in s.get("publication_native_records", []):
        row = wrapper.get("record", {})
        if isinstance(row.get("population_verdict_id"), str):
            ids.add(row["population_verdict_id"])
    return sorted(ids)


def _identity(s):
    return s.get("identity") or s["store"].get("identity") or {}


def _lineage_key(s, population_id):
    st, ident = s["store"], _identity(s)
    job = st.get("job") or {}
    return (job.get("framework"), job.get("condition"), st.get("execution_variant"),
            ident.get("source_id"), ident.get("scientific_config_id"), population_id)


def _declared_list_count(value):
    return len(value) if isinstance(value, list) else None


def _base_row(s):
    st, job = s["store"], s["store"].get("job") or {}
    return {"store_id": st["store_id"], "source": st.get("source"),
            "execution_variant": st.get("execution_variant"), **job,
            "declared_status_preserved": st.get("declared_status"),
            "declared_complete_preserved": st.get("declared_complete"),
            "terminal_method_status": _terminal(s), "index_sha256": st.get("index_sha256")}


def _duplicate_guarded_views(summaries):
    """Apply the exact common-run identity key used by scientific_core.

    This audit can also consume small evidence-only synthetic summaries, so it
    does not require recomputation of unrelated full statistical tables. Only
    local views of the common eligibility flags are changed, never input data.
    """
    groups = defaultdict(list)
    for s in summaries:
        st, ident = s["store"], _identity(s)
        job = st.get("job") or {}
        labels = {**job, **ident}
        if st.get("kind") == "unit" and labels.get("stage") == "testing":
            key = (st.get("execution_variant"), *(labels.get(k) for k in
                ("framework", "condition", "tester_rep", "scientific_config_id",
                 "source_id", "controller_id", "oracle_id")))
            groups[key].append(st["store_id"])
    duplicate_ids = {sid for values in groups.values() if len(values) > 1 for sid in values}
    output = []
    for s in summaries:
        if s["store"]["store_id"] not in duplicate_ids:
            output.append(s)
            continue
        common = dict(s.get("common", {}))
        common["comparison_candidate"] = False
        common["hold_reasons"] = list(common.get("hold_reasons", []))
        if "duplicate_declared_common_run_identity" not in common["hold_reasons"]:
            common["hold_reasons"].append("duplicate_declared_common_run_identity")
        output.append({**s, "common": common})
    return output


def source_definition_evidence():
    calculated = hashlib.sha256(_canonical(ORIGINAL_SOURCE_FILE_SHA256)).hexdigest()
    if calculated != ORIGINAL_SOURCE_ID:
        raise ValueError("Embedded original source evidence hash manifest changed")
    definitions = [
        ("primary_task_oracle", "task.py", "oracle / rollout",
         "Finite task_return=sum(base_rewards), complete 200 steps, elapsed_steps=0 and no process error; failure iff task_return <= -300 including equality. Altered reward total is not substituted."),
        ("primary_actor_eligibility", "task.py", "rollout",
         "Full task oracle plus no action prefix, physical overrides, hook, changed environment options or action grid; metadata primary_task_eligible/common_endpoint_eligible must not exclude the episode."),
        ("fault_cem_low_elites", "subject.py", "PETSSubject.plan / elite selection",
         "reverse_elites selects the lowest predicted-return elites using order[:n_elite], rather than the normal highest-return elites. It does not reduce the elite fraction."),
        ("fault_conditions", "config.py", "FAULTS",
         "dyn_delta_0p9 scales active learned state increments by 0.9; member_lock_0 forces model member 0; clean/sham are identity controls; cem_low_elites reverses elite ordering."),
        ("active_time_clock", "context.py", "MethodContext.__init__ / execute",
         "The recorded clock is previous session observed-wall lower-bound sum plus current session elapsed time; incomplete earlier tails remain gaps. Do not sum episode cumulative clocks."),
        ("counterfactual_matching", "campaign.py", "_counterfactual_sample",
         "Predeclared first eligible cases require request replay, full task oracle, initial physical state, before/after environment and planner RNG states, and corresponding planner candidate/member draw layout. Shared integer seeds alone are explicitly insufficient."),
        ("APFD_design", "analysis.py", "unit endpoint analysis",
         "Original analysis leaves APFD/APFDc undefined without a complete ordered test-by-independent-fault detection matrix; input-region bins and episode failures are not causal root faults."),
    ]
    return {"declared_original_source_id": ORIGINAL_SOURCE_ID,
            "source_manifest_digest_recomputed": calculated,
            "embedded_execution_package_sha256": EMBEDDED_ORIGINAL_ZIP_SHA256,
            "execution_notebook_sources": [
                {"file": "PETS_Parallel_A_Reps_2_5(1).ipynb",
                 "sha256": "5461f722b892f965f2f7e023ae665b3104e3ef6d85bccd3ed149afd8744f5639"},
                {"file": "PETS_Pendulum_RLMutation_C_Continuation(1).ipynb",
                 "sha256": "d65745423566ea72294296c875c0225677ae75d2588b5d47f30774243d9b1a43"}],
            "source_extraction_method": "Parsed embedded literal ZIP payloads from notebook code using AST without executing either notebook; all twenty-one member file bytes matched the saved original package source identity.",
            "file_sha256": dict(ORIGINAL_SOURCE_FILE_SHA256),
            "binding_scope": "Exact original package file-hash manifest matches saved A/B source_id. This does not independently attest runtime monkeypatches, replay experiments, or make C's distinct execution variant equivalent.",
            "definitions": [{"definition_id": key, "file": name, "sha256": ORIGINAL_SOURCE_FILE_SHA256[name],
                             "symbol": symbol, "implemented_definition": text}
                            for key, name, symbol, text in definitions]}


def aggregate_audit(summaries):
    summaries = sorted(list(summaries), key=lambda s: s["store"]["store_id"])
    if len(summaries) > 2000 or len({s["store"]["store_id"] for s in summaries}) != len(summaries):
        raise ValueError("Evidence audit requires bounded, unique store summaries")
    summaries = _duplicate_guarded_views(summaries)
    source_evidence = source_definition_evidence()
    units = [s for s in summaries if s["store"].get("kind") == "unit"]
    by_framework = defaultdict(list)
    for s in units:
        by_framework[(s["store"].get("job") or {}).get("framework")].append(s)
    unknown = sorted(str(x) for x in set(by_framework) - set(FRAMEWORKS))
    if unknown:
        raise ValueError("Unknown framework in evidence audit: " + repr(unknown))

    endpoint_rows = []
    for framework in FRAMEWORKS:
        observed = by_framework.get(framework, [])
        candidate = [s for s in observed if s.get("common", {}).get("comparison_candidate") is True]
        native_claims, native_verdicts = set(), Counter()
        for s in observed:
            for g in s.get("native_groups", []):
                native_claims.add((g.get("claim"), g.get("unit")))
                native_verdicts.update(g.get("verdicts", {}))
        decision = ("NOT_OBSERVED_IN_INPUT" if not observed else
                    "INCLUDE_SUPPORTED_COMMON_RUNS_AND_SEPARATE_NATIVE_CLAIMS" if candidate else
                    "REPORT_NATIVE_OR_SCOPED_ENDPOINT_SEPARATELY")
        endpoint_rows.append({"framework": framework, "decision": decision,
            "observed_unit_stores": len(observed), "common_comparison_candidate_runs": len(candidate),
            "numeric_scoped_common_rates": sum(s.get("common", {}).get("failure_rate") is not None for s in observed),
            "declared_status_counts_preserved": dict(sorted(Counter(s["store"].get("declared_status") for s in observed).items())),
            "stage_counts": dict(sorted(Counter((s["store"].get("job") or {}).get("stage") for s in observed).items())),
            "hold_reason_counts": dict(sorted(Counter(r for s in observed for r in s.get("common", {}).get("hold_reasons", [])).items())),
            "native_claim_units": [{"claim": c, "unit": u} for c, u in sorted(native_claims, key=repr)],
            "native_verdict_counts": dict(sorted(native_verdicts.items())),
            "endpoint_interpretation": ENDPOINT_NOTES[framework],
            "task_failure_is_detector_false_positive": False,
            "evidence_store_ids": [s["store"]["store_id"] for s in observed]})

    populations, calibration_rows, population_rows, operator_rows = defaultdict(list), [], [], []
    for s in units:
        job = s["store"].get("job") or {}
        if job.get("stage") == "native_population":
            for pid in _population_ids(s):
                populations[_lineage_key(s, pid)].append(s)
        for wrapper in s.get("publication_native_records", []):
            r, provenance = wrapper.get("record", {}), wrapper.get("provenance", {})
            if r.get("record_type") == "note" and r.get("kind") == "operator_eligibility":
                operators = r.get("operators")
                if isinstance(operators, dict) and not _omitted(operators):
                    for operator, reason in sorted(operators.items()):
                        operator_rows.append({**_base_row(s), "operator": operator, "eligibility_statement": reason,
                                              "note_id": r.get("note_id"), "event_index": provenance.get("event_index"),
                                              "raw_chunk_sha256": provenance.get("raw_chunk_sha256")})
            if job.get("stage") != "native_population" or r.get("record_type") != "native_decision":
                continue
            calibration = r.get("calibration")
            calibration_available = isinstance(calibration, dict) and not _omitted(calibration)
            calibrated = calibration if calibration_available else {}
            for configuration, result in sorted(calibrated.items()):
                if not isinstance(result, dict) or _omitted(result):
                    continue
                calibration_rows.append({**_base_row(s), "population_verdict_id": r.get("population_verdict_id"),
                    "configuration": configuration, **result, "decision_id": r.get("decision_id"),
                    "raw_chunk_sha256": provenance.get("raw_chunk_sha256"),
                    "scope": "Stored native calibration result; training blocks are the population unit, not tester repetitions."})
            all_complete = bool(calibrated) and all(isinstance(v, dict) and not _omitted(v)
                and v.get("status") == "complete" for v in calibrated.values())
            no_killable = all_complete and all(v.get("killable") is False for v in calibrated.values())
            native_status = r.get("verdict")
            consistent_terminal = (native_status == _terminal(s) == s["store"].get("declared_status"))
            resolution = ("TERMINAL_CALIBRATION_NO_ELIGIBLE_MUTANTS_SCORES_UNDEFINED"
                          if consistent_terminal and native_status == "no_eligible_nontrivial_killable_mutants"
                          and no_killable and r.get("selected_configurations") == [] else
                          "TERMINAL_NATIVE_POPULATION_REPORTED"
                          if consistent_terminal and native_status == "complete"
                          and s["store"].get("declared_complete") is True else
                          "RECORDED_NATIVE_OUTCOME_REQUIRES_QUALIFIED_INTERPRETATION")
            tests = r.get("first_order_tests")
            omitted_test_groups = {key: value for key, value in tests.items() if _omitted(value)} if isinstance(tests, dict) and not _omitted(tests) else {}
            population_rows.append({**_base_row(s), "population_verdict_id": r.get("population_verdict_id"),
                "native_verdict": native_status, "resolution": resolution,
                "decision_id": r.get("decision_id"), "event_index": provenance.get("event_index"),
                "raw_chunk_sha256": provenance.get("raw_chunk_sha256"),
                "training_blocks_declared_by_decision": r.get("training_blocks"),
                "calibration_configurations_observed": len(calibrated) if calibration_available else None,
                "all_calibration_statuses_complete": all_complete if calibration_available else None,
                "all_calibrated_configurations_not_killable": no_killable if calibration_available else None,
                "selected_configurations_count": _declared_list_count(r.get("selected_configurations")),
                "mutation_score_strong": r.get("mutation_score_strong"),
                "mutation_score_weak": r.get("mutation_score_weak"),
                "undefined_reason": r.get("undefined_reason"),
                "nontrivial_first_order_configurations_count": _declared_list_count(r.get("nontrivial_first_order_configurations")),
                "higher_order_results_count": _declared_list_count(r.get("higher_order_results")),
                "pending_higher_order_configurations_count": _declared_list_count(r.get("pending_higher_order_configurations")),
                "unresolved_boundary_candidates_count": _declared_list_count(r.get("unresolved_boundary_candidates")),
                "first_order_test_group_count": len(tests) if isinstance(tests, dict) and not _omitted(tests) else None,
                "omitted_first_order_test_groups": omitted_test_groups,
                "native_numeric_test_tables_reconstructed": False,
                "projection_omission_counts": wrapper.get("projection_omission_counts", {}),
                "interpretation": "Recorded population endpoint only. Empty eligible or higher-order lists are retained literally; undefined scores remain null. Historical block completion flags are not rewritten."})

    resolved_population_stores = {row["store_id"] for row in population_rows
                                  if row["resolution"].startswith("TERMINAL_")}
    lineage_rows = []
    for s in units:
        st, job = s["store"], s["store"].get("job") or {}
        ids = _population_ids(s)
        disputed = "retained_STARLA_session_ledger_dispute_not_resolved_by_projection" in s.get("common", {}).get("hold_reasons", [])
        if st.get("declared_status") == "complete" and job.get("stage") == "testing" and not disputed:
            continue
        linked = [p for pid in ids for p in populations.get(_lineage_key(s, pid), [])
                  if p["store"]["store_id"] != st["store_id"]]
        linked_ids = sorted({p["store"]["store_id"] for p in linked})
        terminal_links = [p for p in linked
                          if p["store"]["store_id"] in resolved_population_stores]
        ambiguous_link = len(linked_ids) > 1
        notes = s.get("population_lineage_notes", [])
        populations_from_notes = [n.get("population_identity") for n in notes
                                 if isinstance(n.get("population_identity"), dict)]
        imported = sorted({b for item in populations_from_notes for b in item.get("imported_training_blocks", [])})
        fresh = sorted({b for item in populations_from_notes for b in item.get("freshly_evaluated_training_blocks", [])})
        runtimes = [n.get("runtime") for n in notes if isinstance(n.get("runtime"), dict)]
        if disputed:
            disposition = "RECORDED_METHOD_COMPLETE_BUT_EXTERNAL_SESSION_LEDGER_DISPUTE_RETAINED"
        elif st.get("declared_status") == "pending_population" and ambiguous_link:
            disposition = "PENDING_BLOCK_HAS_AMBIGUOUS_POPULATION_TARGETS"
        elif st.get("declared_status") == "pending_population" and terminal_links:
            disposition = "PENDING_BLOCK_RECORD_LINKED_TO_SAVED_TERMINAL_POPULATION"
        elif job.get("stage") == "native_population":
            disposition = "REPORT_POPULATION_TERMINAL_OUTCOME_SEPARATELY"
        elif st.get("declared_status") == "process_error":
            disposition = "ORIGINAL_PROCESS_ERROR_RETAINED_NOT_REPLACED_BY_OTHER_VARIANT"
        elif str(st.get("declared_status", "")).startswith("inconclusive"):
            disposition = "REPORT_RECORDED_INCONCLUSIVE_ENDPOINT_NOT_AS_ZERO"
        else:
            disposition = "REPORT_NATIVE_STAGE_AND_STATUS_AS_RECORDED"
        lineage_rows.append({**_base_row(s), "disposition": disposition,
            "population_verdict_ids": ids, "matching_population_store_ids": linked_ids,
            "population_link_ambiguous": ambiguous_link,
            "linked_terminal_population_store_ids": sorted({p["store"]["store_id"] for p in terminal_links}),
            "pending_status_rewritten": False, "imported_training_blocks": imported,
            "freshly_evaluated_training_blocks": fresh,
            "imported_blocks_counted_as_new_executions": False,
            "cross_gpu_time_pooling_enabled": False,
            "observed_gpu_names": sorted({r.get("gpu", {}).get("name") for r in runtimes if r.get("gpu", {}).get("name")}),
            "original_partial_block_import_policy": sorted({str(n.get("old_partial_block10_observations_imported")) for n in notes if "old_partial_block10_observations_imported" in n}),
            "external_session_ledger_verified": False,
            "lineage_notes_available": len(notes)})

    candidates = sum(s.get("common", {}).get("comparison_candidate") is True for s in units)
    source_bound = sum(_identity(s).get("source_id") == ORIGINAL_SOURCE_ID for s in summaries)
    known_populations = sum(r["resolution"].startswith("TERMINAL_") for r in population_rows)
    readiness = [
        {"item": "all_framework_endpoint_mapping", "status": "COMPUTED_FOR_OBSERVED_SNAPSHOT", "completed_output": "All eighteen canonical frameworks have an explicit common/native/scoped endpoint decision; absence is explicit.", "requires_new_experiments": False},
        {"item": "primary_oracle_and_fault_definitions", "status": "SOURCE_HASH_BOUND_FOR_ORIGINAL_A_B", "completed_output": "Original source manifest, complete-horizon <= -300 oracle and fault definitions are supplied. C keeps its distinct execution identity.", "bound_store_count": source_bound, "requires_new_experiments": False},
        {"item": "common_run_comparison_scope", "status": "COMPUTED_SCOPED_CANDIDATES", "completed_output": "Eligible whole-evaluation run identities are separated from mixed-arm, subset-only and native populations.", "candidate_runs": candidates, "requires_new_experiments": False},
        {"item": "native_population_resolution", "status": "SAVED_OUTCOMES_EXTRACTED" if population_rows else "NATIVE_DETAIL_NOT_PROVIDED", "completed_output": "Terminal native population outcomes and calibration values are reported without changing historical pending or process-error stores.", "terminal_population_outcomes": known_populations, "requires_new_experiments": False},
        {"item": "scientific_publication_authorization", "status": "AUTHOR_REVIEW_REQUIRED", "completed_output": "Computable evidence is separated from design-dependent unavailable metrics; investigator acceptance and external validity are not automated.", "requires_new_experiments": None},
    ]
    gaps = [
        {"gap_id": "APFD_INDEPENDENT_FAULT_MATRIX", "endpoint": "APFD / APFD-time", "classification": "NOT_ESTIMABLE_FROM_THIS_TEST_DESIGN", "missing_evidence": "Approved distinct causal fault catalogue and common ordered test-by-fault detection matrix, plus admissible costs for time weighting.", "action": "Declare unavailable for this snapshot rather than substitute failing episodes or behavior bins. If retained as a manuscript claim, use a separately justified prospective design.", "blocks_other_completed_tables": False},
        {"gap_id": "EXACT_TIMING_COST_LEDGER", "endpoint": "exact TTF / total method runtime / cross-GPU efficiency", "classification": "REQUIRES_ADDITIONAL_SAVED_TIMING_EVIDENCE", "missing_evidence": "Complete original per-session timing/cost ledgers and hardware boundaries, including missing tails and shared preparation/training ownership.", "action": "Publish only explicitly scoped episode execution costs or active-time lower bounds from this notebook. Read targeted saved ledgers before any exact-runtime claim; do not rerun experiments merely to fabricate historical costs.", "blocks_other_completed_tables": False},
        {"gap_id": "COUNTERFACTUAL_DRAW_MATCHING", "endpoint": "induced versus inherited causal failure attribution", "classification": "REQUIRES_TARGETED_MATCHING_EVIDENCE", "missing_evidence": "The full matched_cases verdicts and matching reasons are projection-omitted; exact RNG and planner-draw/initial-state equivalence are not established by matched IDs alone.", "action": "Report selected matched-input/request outcomes descriptively. Recover existing counterfactual_summary.json or the pinned raw summary event before causal labels; matching seeds alone is insufficient.", "blocks_other_completed_tables": False},
        {"gap_id": "NATIVE_OMITTED_TEST_DETAILS", "endpoint": "RLMutation detailed first-order GLM/effect/power results", "classification": "REQUIRES_TARGETED_RAW_DECISION", "missing_evidence": "Nested first_order_tests and boundary-search lists are projection-omitted with hashes, while final population status and selection lists are preserved.", "action": "Use the extracted terminal population table now. Recover the exact native population decision identified by store/event/raw_chunk_sha256 for full numeric mutant test tables; do not substitute new p-values or invent omitted entries.", "blocks_other_completed_tables": False},
        {"gap_id": "STARLA_EXTERNAL_SESSION_LEDGER", "endpoint": "STARLA A member_lock_0 tester repetition 3 status", "classification": "REQUIRES_TARGETED_SESSION_METADATA", "missing_evidence": "The projected complete method_summary does not reconcile the earlier external latest-session/terminal-receipt discrepancy.", "action": "Retain the existing separate-interpretation status and inspect the original saved session ledger/terminal receipt for that exact unit. Do not rerun or rewrite it automatically.", "blocks_other_completed_tables": False},
        {"gap_id": "INFERENCE_SCOPE_ACCEPTANCE", "endpoint": "publication wording and generalization", "classification": "AUTHOR_METHOD_REVIEW", "missing_evidence": "Metadata pairing alone does not prove exchangeability, independence of adaptive generation, or generalization to independently trained agents/environments.", "action": "Retain the original exploratory comparison family and qualify conclusions as repeated test generation conditional on the saved controller. Author review should accept this scope or specify a separate design.", "blocks_other_completed_tables": False},
    ]
    # Exact compact provenance makes any follow-up recovery targeted, not a
    # broad experiment-directory rescan or an invitation to rerun everything.
    gap_by_id = {row["gap_id"]: row for row in gaps}
    gap_by_id["NATIVE_OMITTED_TEST_DETAILS"]["target_records"] = [
        {key: row.get(key) for key in ("store_id", "execution_variant", "decision_id",
                                      "event_index", "raw_chunk_sha256")}
        for row in population_rows if row.get("framework") == "RLMutation"
        and row.get("omitted_first_order_test_groups")]
    gap_by_id["STARLA_EXTERNAL_SESSION_LEDGER"]["target_stores"] = [
        {key: row.get(key) for key in ("store_id", "source", "execution_variant", "condition", "tester_rep")}
        for row in lineage_rows if row["disposition"] ==
        "RECORDED_METHOD_COMPLETE_BUT_EXTERNAL_SESSION_LEDGER_DISPUTE_RETAINED"]
    gap_by_id["COUNTERFACTUAL_DRAW_MATCHING"]["saved_asset_name"] = "counterfactual_summary.json"
    return {"version": VERSION, "source_definition_evidence": source_evidence,
        "summary": {"frameworks_mapped": len(endpoint_rows), "frameworks_observed": len(by_framework),
                    "unit_stores_audited": len(units), "common_candidate_runs": candidates,
                    "original_source_identity_bound_stores": source_bound,
                    "native_population_decisions_extracted": len(population_rows),
                    "native_calibration_rows_extracted": len(calibration_rows),
                    "terminal_native_population_outcomes": known_populations,
                    "linked_pending_block_records": sum(r["disposition"] == "PENDING_BLOCK_RECORD_LINKED_TO_SAVED_TERMINAL_POPULATION" for r in lineage_rows),
                    "historical_statuses_modified": 0, "new_experiments_required_to_compute_these_tables": False,
                    "publication_finalized": False, "scientific_validity_finalized": False,
                    "remaining_publication_gap_ids": [g["gap_id"] for g in gaps]},
        "tables": {"framework_endpoint_decisions": endpoint_rows, "publication_readiness": readiness,
                   "status_lineage_audit": lineage_rows, "measurement_gaps": gaps,
                   "native_population_outcomes": population_rows, "native_mutant_calibration": calibration_rows,
                   "native_operator_eligibility": operator_rows}}
