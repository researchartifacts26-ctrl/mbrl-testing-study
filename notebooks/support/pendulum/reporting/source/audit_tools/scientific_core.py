"""Pure, deterministic summaries of verified PETS projected records.

No simulator, model, data collection, inference library or Drive operation is
used here. Stored task-failure flags and native claim truth are different
endpoints. The output is an auditable analysis candidate, not a publication
authorization. All rates expose their actual denominator and sampling frame.
"""
from collections import Counter, defaultdict
import hashlib
import json
import math
import statistics

VERSION = "pets_comparison_scientific_core_v1"
IDENTITY_FIELDS = ("study_id", "scientific_config_id", "source_id", "controller_id",
                   "model_id", "subject_id", "oracle_id", "taxonomy_id")
EPISODE_IDENTITY_FIELDS = ("controller_id", "model_id", "subject_id", "oracle_id", "taxonomy_id")
MAX_RECORDS_PER_STORE = 250000
MAX_EPISODE_LINKS = 10000
MAX_NATIVE_GROUPS = 512
MAX_METHOD_SUMMARIES = 256
MAX_SESSIONS = 1024


class ScientificError(RuntimeError):
    pass


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _bounded(value, depth=0):
    """Keep small semantic summaries, explicitly mark any additional omission."""
    if value is None or type(value) in (bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ScientificError("Nonfinite scientific value")
        return value
    if isinstance(value, str) and len(value) <= 4096:
        return value
    if isinstance(value, dict) and value.get("__projection_omitted__") is True:
        return value
    if depth < 7 and isinstance(value, dict) and len(value) <= 128:
        return {str(k): _bounded(v, depth + 1) for k, v in sorted(value.items())}
    if depth < 7 and isinstance(value, list) and len(value) <= 64:
        return [_bounded(v, depth + 1) for v in value]
    return {"__analysis_summary_omitted__": True, "type": type(value).__name__,
            "length": len(value) if isinstance(value, (str, list, dict)) else None,
            "sha256": hashlib.sha256(_canonical(value)).hexdigest()}


def _number(value, *, nonnegative=False):
    return (type(value) in (int, float) and math.isfinite(value)
            and (not nonnegative or value >= 0))


def _label(value):
    if value is None:
        return "<null>"
    if isinstance(value, str):
        return value
    return _canonical(value).decode("utf-8")


def _rate(numerator, denominator):
    return numerator / denominator if denominator else None


def summarize_store(store_summary, wrappers_iter, *, emit=None):
    """Summarize one complete store in its verified event order.

    Common task rows require a unit/testing store, evaluation budget_scope,
    literal True primary/oracle eligibility, literal bool failure and no process
    error. A numerical subset rate is distinct from a whole-run comparison.
    """
    if not isinstance(store_summary, dict) or not isinstance(store_summary.get("store_id"), str):
        raise ScientificError("A bound store identity is required")
    store = _bounded({k: store_summary.get(k) for k in (
        "store_id", "source", "kind", "job_id", "job", "execution_variant",
        "declared_status", "declared_complete", "parent_store_id", "identity", "identity_hash",
        "chunks_total", "events_total", "index_sha256")})
    sid, job = store["store_id"], store.get("job") or {}
    identity = store.get("identity") or {}
    is_common_store = store.get("kind") == "unit" and job.get("stage") == "testing"
    types, scopes, roles, exclusions = Counter(), Counter(), Counter(), Counter()
    native, summaries, links, counterfactual_links = {}, [], [], []
    sessions, session_max, seen_ids, seen_native_ids = set(), {}, set(), set()
    identity_mismatches, taxonomy, native_verdicts = Counter(), Counter(), Counter()
    eligible, failures, evaluation_episodes, episode_count = 0, 0, 0, 0
    missing_tail, invalid_wall, invalid_active, invalid_exclusive = 0, 0, 0, 0
    wall_sum, active_max, active_last, active_monotonic = 0.0, 0.0, None, True
    active_observations, exclusive_sums, fit_cost_sum, fit_cost_known = 0, Counter(), 0.0, 0
    fit_cost_missing, fit_reused, first_failure, last_index = 0, 0, None, None
    first_failure_missing_tail = None
    min_return, max_return, return_sum, return_count = None, None, 0.0, 0
    cf_bad_links = 0
    population_notes = []

    for ordinal, wrapper in enumerate(wrappers_iter):
        if ordinal >= MAX_RECORDS_PER_STORE:
            raise ScientificError("Scientific store record bound exceeded")
        if not isinstance(wrapper, dict) or not isinstance(wrapper.get("record"), dict):
            raise ScientificError("Malformed projected record wrapper")
        provenance, r = wrapper.get("provenance", {}), wrapper["record"]
        index = provenance.get("event_index")
        if (provenance.get("store_id") != sid or type(index) is not int or index < 0
                or (last_index is None and index != 0)
                or (last_index is not None and index != last_index + 1)):
            raise ScientificError("Scientific record identity/order is discontinuous")
        last_index = index
        rt = r.get("record_type")
        if not isinstance(rt, str):
            raise ScientificError("Projected scientific record type is unavailable")
        types[rt] += 1
        if emit is not None and ordinal % 1000 == 0:
            emit("Summarizing verified scientific records", store_id=sid, records=ordinal + 1)
        if rt == "episode":
            episode_count += 1
            episode_id = r.get("episode_id")
            if not isinstance(episode_id, str) or episode_id in seen_ids:
                raise ScientificError("Missing or duplicate episode identity in a store")
            seen_ids.add(episode_id)
            scope = r.get("budget_scope")
            scopes[_label(scope)] += 1
            roles[_label(r.get("role"))] += 1
            if scope == "evaluation":
                evaluation_episodes += 1
            session = r.get("session_id")
            if isinstance(session, str):
                sessions.add(session)
                if len(sessions) > MAX_SESSIONS:
                    raise ScientificError("Session bound exceeded")
            if r.get("active_time_has_missing_tail") is True:
                missing_tail += 1
            active = r.get("active_time_lower_bound_seconds")
            if _number(active, nonnegative=True):
                active_observations += 1
                if active_last is not None and active < active_last:
                    active_monotonic = False
                active_last = active
                active_max = max(active_max, active)
                if isinstance(session, str):
                    session_max[session] = max(session_max.get(session, 0.0), active)
            else:
                invalid_active += 1
            wall = r.get("wall_seconds")
            if _number(wall, nonnegative=True):
                wall_sum += wall
            else:
                invalid_wall += 1
            exclusive = r.get("exclusive_costs")
            if isinstance(exclusive, dict) and not exclusive.get("__projection_omitted__"):
                for key, value in exclusive.items():
                    if _number(value, nonnegative=True):
                        exclusive_sums[str(key)] += value
                    else:
                        invalid_exclusive += 1
            else:
                invalid_exclusive += 1
            reasons = []
            if not is_common_store:
                reasons.append("not_common_testing_store")
            if scope != "evaluation":
                reasons.append("outside_evaluation_scope")
            if r.get("primary_endpoint_eligible") is not True:
                reasons.append("primary_endpoint_not_true")
            if r.get("oracle_eligible") is not True:
                reasons.append("oracle_not_true")
            if type(r.get("failure")) is not bool:
                reasons.append("failure_not_boolean")
            if r.get("process_error") is not None:
                reasons.append("process_error")
            exclusions.update(reasons)
            eligible_row = not reasons
            if eligible_row:
                eligible += 1
                failure = r["failure"]
                failures += int(failure)
                for key in EPISODE_IDENTITY_FIELDS:
                    if (identity.get(key) is None or r.get(key) != identity.get(key)):
                        identity_mismatches[key] += 1
                for key in ("framework", "condition", "tester_rep"):
                    if r.get(key) != job.get(key):
                        identity_mismatches[key] += 1
                labels = r.get("taxonomy_labels")
                if isinstance(labels, list) and all(isinstance(x, str) for x in labels):
                    taxonomy.update(set(labels))
                value = r.get("task_return")
                if _number(value):
                    return_sum += value
                    return_count += 1
                    min_return = value if min_return is None else min(min_return, value)
                    max_return = value if max_return is None else max(max_return, value)
                if failure and first_failure is None:
                    first_failure = {"eligible_ordinal": eligible, "event_index": index,
                                     "episode_id": episode_id,
                                     "active_lower_bound_seconds": active_max if active_observations else None}
                    first_failure_missing_tail = missing_tail > 0
            if is_common_store and scope == "evaluation":
                if len(links) >= MAX_EPISODE_LINKS:
                    raise ScientificError("Common episode link bound exceeded")
                activation = r.get("activation") if isinstance(r.get("activation"), dict) else {}
                links.append({"episode_id": episode_id, "input_id": r.get("input_id"),
                              "request_id": r.get("request_id"), "failure": r.get("failure"),
                              "eligible": eligible_row, "event_index": index,
                              "component_read": activation.get("component_read"),
                              "changed_internal": activation.get("changed_internal")})
            if store.get("kind") == "counterfactual_validation":
                metadata = r.get("metadata") if isinstance(r.get("metadata"), dict) else {}
                match = metadata.get("matched_fault_episode_id")
                if not isinstance(match, str):
                    cf_bad_links += 1
                if len(counterfactual_links) >= MAX_EPISODE_LINKS:
                    raise ScientificError("Counterfactual link bound exceeded")
                counterfactual_links.append({"episode_id": episode_id, "input_id": r.get("input_id"),
                    "matched_fault_episode_id": match, "source_request_id": metadata.get("source_request_id"),
                    "failure": r.get("failure"), "oracle_eligible": r.get("oracle_eligible"),
                    "process_error_present": r.get("process_error") is not None,
                    "primary_endpoint_eligible": r.get("primary_endpoint_eligible"), "budget_scope": scope})
        elif rt == "method_summary":
            if len(summaries) >= MAX_METHOD_SUMMARIES:
                raise ScientificError("Method-summary bound exceeded")
            summaries.append(_bounded({"event_index": index, "status": r.get("status"),
                                       "session_id": r.get("session_id"),
                                       "scope_counts": r.get("scope_counts"), "summary": r.get("summary")}))
        elif rt == "native_decision":
            decision_id = r.get("decision_id")
            if isinstance(decision_id, str):
                if decision_id in seen_native_ids:
                    raise ScientificError("Duplicate native-decision identity in a store")
                seen_native_ids.add(decision_id)
            claim, unit, truth_reason = r.get("claim"), r.get("unit"), r.get("truth_reason")
            key = (_label(claim), _label(unit), _label(truth_reason), _label(r.get("false_positive_rate_applicable", "<not_declared>")))
            if key not in native:
                if len(native) >= MAX_NATIVE_GROUPS:
                    raise ScientificError("Native claim-group bound exceeded")
                native[key] = dict(claim=claim, unit=unit, truth_reason=truth_reason,
                    false_positive_rate_applicable=r.get("false_positive_rate_applicable"),
                    records=0, truth_negative=0, truth_positive=0, truth_unknown=0,
                    fp=0, tn=0, tp=0, fn=0, negative_truth_abstentions=0,
                    positive_truth_abstentions=0, alarm_unknown=0, alarm_true=0,
                    alarm_false=0, verdicts=Counter())
            g = native[key]
            g["records"] += 1
            g["verdicts"][_label(r.get("verdict"))] += 1
            native_verdicts[_label(r.get("verdict"))] += 1
            truth, alarm = r.get("truth"), r.get("native_alarm")
            g["truth_negative" if truth is False else "truth_positive" if truth is True else "truth_unknown"] += 1
            g["alarm_false" if alarm is False else "alarm_true" if alarm is True else "alarm_unknown"] += 1
            if type(truth) is bool and type(alarm) is bool:
                g["tp" if truth and alarm else "fn" if truth else "fp" if alarm else "tn"] += 1
            elif truth is False:
                g["negative_truth_abstentions"] += 1
            elif truth is True:
                g["positive_truth_abstentions"] += 1
        elif rt == "note":
            if r.get("mechanism") == "tester_fit_asset":
                if r.get("reused") is True:
                    fit_reused += 1
                value = r.get("new_fit_wall_seconds")
                if _number(value, nonnegative=True):
                    fit_cost_sum += value
                    fit_cost_known += 1
                else:
                    fit_cost_missing += 1
            if any(k in r for k in ("population_identity", "recovery_mapping", "old_partial_block10_observations_imported")):
                if len(population_notes) < 64:
                    population_notes.append(_bounded(r))
    record_count = sum(types.values())
    if store.get("events_total") is not None and record_count != store["events_total"]:
        raise ScientificError("Scientific count disagrees with the complete store")
    terminal = summaries[-1]["status"] if summaries else None
    holds = []
    if store.get("kind") != "unit":
        holds.append("counterfactual_evidence_not_an_independent_testing_run")
    elif job.get("stage") != "testing":
        holds.append("native_block_not_common_testing_run")
    if store.get("declared_complete") is not True or store.get("declared_status") != "complete":
        holds.append("store_not_declared_complete")
    if terminal != "complete":
        holds.append("terminal_method_summary_not_complete")
    if (store.get("source") == "A" and job.get("framework") == "STARLA"
            and job.get("condition") == "member_lock_0" and job.get("tester_rep") == 3):
        holds.append("retained_STARLA_session_ledger_dispute_not_resolved_by_projection")
    if not eligible:
        holds.append("no_eligible_common_evaluation_episode")
    if identity_mismatches:
        holds.append("eligible_episode_identity_differs_from_declared_run")
    method_flags_false = []
    if summaries and isinstance(summaries[-1].get("summary"), dict):
        for key in ("common_failure_rate_eligible", "primary_full_policy_failure_rate_eligible"):
            if summaries[-1]["summary"].get(key) is False:
                method_flags_false.append(key)
    if method_flags_false:
        holds.append("method_summary_declares_common_endpoint_ineligible")
    frame = ("no_eligible_common_evaluation" if not eligible else
             "whole_evaluation" if eligible == evaluation_episodes else "eligible_subset_only")
    if frame == "eligible_subset_only":
        holds.append("eligible_subset_sampling_frame_requires_separate_interpretation")
    common = {"eligible_episodes": eligible, "failures": failures,
              "failure_rate": _rate(failures, eligible), "sampling_frame": frame,
              "comparison_candidate": is_common_store and not holds,
              "hold_reasons": holds, "method_common_flags_false": method_flags_false,
              "eligible_identity_mismatches": dict(sorted(identity_mismatches.items())),
              "first_failure_eligible_ordinal": None if first_failure is None else first_failure["eligible_ordinal"],
              "first_failure_event_index": None if first_failure is None else first_failure["event_index"],
              "first_failure_episode_id": None if first_failure is None else first_failure["episode_id"],
              "first_failure_status": "no_eligible_common_episode" if not eligible else
                  "not_observed_in_recorded_eligible_sequence" if first_failure is None else "observed_failure",
              "ttf_active_time_lower_bound_seconds": None if first_failure is None else first_failure["active_lower_bound_seconds"],
              "first_failure_prefix_has_missing_tail": first_failure_missing_tail,
              "exact_ttf_seconds": None,
              "task_return_mean": _rate(return_sum, return_count), "task_return_min": min_return,
              "task_return_max": max_return, "task_return_count": return_count,
              "taxonomy_label_counts": dict(sorted(taxonomy.items()))}
    native_rows = []
    for key in sorted(native):
        g = native[key]
        g["verdicts"] = dict(sorted(g["verdicts"].items()))
        known_neg = g["fp"] + g["tn"]
        g["binary_negative_truth_denominator"] = known_neg
        g["declared_truth_negative_alarm_fraction"] = (None if g["false_positive_rate_applicable"] is False
                                                       else _rate(g["fp"], known_neg))
        g["interpretation"] = "Conditional on stored native-claim truth and observed binary alarms; unknown truth and abstentions excluded and counted separately; not a common task-failure rate."
        native_rows.append(g)
    return {"version": VERSION, "store": store, "identity": {k: identity.get(k) for k in IDENTITY_FIELDS},
            "counts": {"records": record_count, "record_types": dict(sorted(types.items())),
                       "episode_count": episode_count, "evaluation_episodes": evaluation_episodes,
                       "episode_by_scope": dict(sorted(scopes.items())), "episode_by_role": dict(sorted(roles.items())),
                       "exclusion_reason_counts_nonexclusive": dict(sorted(exclusions.items()))},
            "common": common,
            "timing": {"episode_wall_seconds_sum": wall_sum, "invalid_or_missing_episode_wall_count": invalid_wall,
                       "active_time_lower_bound_max_seconds": active_max if active_observations else None,
                       "active_time_value_count": active_observations, "invalid_or_missing_active_time_count": invalid_active,
                       "active_time_monotonic_in_record_order": active_monotonic,
                       "session_count": len(sessions), "session_observed_active_maxima_seconds": dict(sorted(session_max.items())),
                       "missing_tail_episodes": missing_tail, "exclusive_cost_sums_seconds": dict(sorted(exclusive_sums.items())),
                       "invalid_or_missing_exclusive_cost_count": invalid_exclusive,
                       "observed_new_fit_cost_seconds_sum": fit_cost_sum, "observed_new_fit_cost_count": fit_cost_known,
                       "fit_cost_missing_or_not_new_count": fit_cost_missing, "reused_fit_note_count": fit_reused,
                       "exact_total_runtime_seconds": None,
                       "interpretation": "Active-time values are cumulative/lower-bound observations; maxima are never summed. Episode wall and component sums are descriptive, not exact full method runtime, and are not added to the active-time lower bound."},
            "native_groups": native_rows, "native_verdict_counts": dict(sorted(native_verdicts.items())),
            "method_summaries": summaries, "population_lineage_notes": population_notes,
            "episode_links": links, "counterfactual_links": counterfactual_links,
            "counterfactual_missing_link_count": cf_bad_links,
            "publication_metrics_finalized": False}


def _run_row(s):
    st, c, t, counts = s["store"], s["common"], s["timing"], s["counts"]
    job = st.get("job") or {}
    row = {k: st.get(k) for k in ("store_id", "source", "kind", "parent_store_id", "job_id", "execution_variant", "declared_status", "declared_complete")}
    row.update({k: job.get(k) for k in ("framework", "condition", "stage", "tester_rep", "training_block")})
    row.update(s["identity"])
    row.update(terminal_status=s["method_summaries"][-1]["status"] if s["method_summaries"] else None,
               record_count=counts["records"], episode_count=counts["episode_count"],
               evaluation_episodes=counts["evaluation_episodes"], primary_eligible_episodes=c["eligible_episodes"],
               failures=c["failures"], common_failure_rate=c["failure_rate"], sampling_frame=c["sampling_frame"],
               comparison_candidate=c["comparison_candidate"], hold_reasons=c["hold_reasons"],
               first_failure_eligible_ordinal=c["first_failure_eligible_ordinal"],
               first_failure_event_index=c["first_failure_event_index"], first_failure_status=c["first_failure_status"],
               ttf_active_lower_bound_seconds=c["ttf_active_time_lower_bound_seconds"], exact_ttf_seconds=None,
               first_failure_prefix_has_missing_tail=c["first_failure_prefix_has_missing_tail"],
               missing_tail_episodes=t["missing_tail_episodes"],
               active_time_lower_bound_max_seconds=t["active_time_lower_bound_max_seconds"],
               episode_wall_seconds_sum=t["episode_wall_seconds_sum"],
               task_return_mean=c["task_return_mean"], taxonomy_label_counts=c["taxonomy_label_counts"],
               eligible_identity_mismatches=c["eligible_identity_mismatches"])
    return row


def aggregate_summaries(summaries):
    """Create run-level tables; episodes are never independent repetitions."""
    summaries = sorted(summaries, key=lambda s: s["store"]["store_id"])
    if len({s["store"]["store_id"] for s in summaries}) != len(summaries):
        raise ScientificError("Duplicate store summary")
    if any(s.get("version") != VERSION for s in summaries):
        raise ScientificError("Scientific summary version mismatch")
    by_id = {s["store"]["store_id"]: s for s in summaries}
    runs = [_run_row(s) for s in summaries if s["store"].get("kind") == "unit"]
    # Duplicate common run identity is a hold, never an extra replicate.
    duplicates = defaultdict(list)
    for r in runs:
        if r["stage"] == "testing":
            duplicates[(r["execution_variant"], r["framework"], r["condition"], r["tester_rep"],
                        r["scientific_config_id"], r["source_id"], r["controller_id"], r["oracle_id"])].append(r)
    for group in duplicates.values():
        if len(group) > 1:
            for r in group:
                r["comparison_candidate"] = False
                r["hold_reasons"] = list(r["hold_reasons"]) + ["duplicate_declared_common_run_identity"]
    framework_groups = defaultdict(list)
    for r in runs:
        framework_groups[(r["framework"], r["condition"], r["execution_variant"], r["stage"])].append(r)
    framework_rows = []
    for key, rows in sorted(framework_groups.items(), key=lambda item: repr(item[0])):
        candidates = [r for r in rows if r["comparison_candidate"]]
        rates = [r["common_failure_rate"] for r in candidates]
        observed = [r["common_failure_rate"] for r in rows if r["common_failure_rate"] is not None]
        framework_rows.append(dict(zip(("framework", "condition", "execution_variant", "stage"), key),
            planned_stores=len(rows), comparison_candidate_runs=len(candidates),
            excluded_or_held_runs=len(rows)-len(candidates), observed_numeric_subset_runs=len(observed),
            mean_run_failure_rate=statistics.mean(rates) if rates else None,
            median_run_failure_rate=statistics.median(rates) if rates else None,
            sample_sd_run_failure_rate=statistics.stdev(rates) if len(rates)>1 else None,
            min_run_failure_rate=min(rates) if rates else None, max_run_failure_rate=max(rates) if rates else None,
            observed_subset_mean_run_failure_rate=statistics.mean(observed) if observed else None,
            candidate_repetitions=sorted(r["tester_rep"] for r in candidates if type(r["tester_rep"]) is int),
            candidate_store_ids=[r["store_id"] for r in candidates],
            source_store_counts=dict(sorted(Counter(r["source"] for r in rows).items())),
            sampling_frame_counts=dict(sorted(Counter(r["sampling_frame"] for r in rows).items())),
            no_failure_observed_candidate_runs=sum(r["first_failure_status"]=="not_observed_in_recorded_eligible_sequence" for r in candidates),
            statistical_unit="tester repetition conditional on saved fixed controller; not episodes or new trained agents"))
    native_rows = []
    for s in summaries:
        if s["store"].get("kind") != "unit":
            continue
        prefix = _run_row(s)
        for g in s["native_groups"]:
            native_rows.append({**{k: prefix[k] for k in ("store_id", "source", "framework", "condition", "stage", "tester_rep", "training_block", "execution_variant", "declared_status", "terminal_status")}, **g})
    counterfactual_rows = []
    for s in summaries:
        if s["store"].get("kind") != "counterfactual_validation":
            continue
        st, parent_id = s["store"], s["store"].get("parent_store_id")
        parent = by_id.get(parent_id)
        episode_map = {} if parent is None else {r["episode_id"]: r for r in parent["episode_links"]}
        counter, pairs_seen = Counter(), set()
        for cf in s["counterfactual_links"]:
            fault_id = cf.get("matched_fault_episode_id")
            if fault_id in pairs_seen:
                counter["duplicate_parent_episode_reference"] += 1
            pairs_seen.add(fault_id)
            match = episode_map.get(fault_id)
            if match is None:
                counter["missing_parent_episode_link"] += 1
                continue
            if (not isinstance(cf.get("input_id"), str) or not isinstance(cf.get("source_request_id"), str)
                    or cf.get("input_id") != match.get("input_id")
                    or cf.get("source_request_id") != match.get("request_id")):
                counter["input_or_request_mismatch"] += 1
                continue
            counter["matched_declared_input_and_request"] += 1
            if not match["eligible"]:
                counter["parent_not_primary_common_eligible"] += 1
            if (cf.get("oracle_eligible") is not True or cf.get("process_error_present") is not False
                    or type(cf.get("failure")) is not bool or type(match.get("failure")) is not bool):
                counter["paired_outcome_unavailable"] += 1
                continue
            counter[("fault_fail" if match["failure"] else "fault_pass") + "__" +
                    ("clean_fail" if cf["failure"] else "clean_pass")] += 1
        counterfactual_rows.append({"store_id": st["store_id"], "parent_store_id": parent_id,
            "source": st.get("source"), **(st.get("job") or {}), "validation_episodes": s["counts"]["episode_count"],
            "parent_store_present": parent is not None, **dict(counter),
            "scope": "Selected matched validation cases only; not an independent repetition, population FPR, or exhaustive fault-attribution denominator.",
            "full_rng_trace_matching_verified": False})
    readiness = [
        {"metric":"common_task_failure_rate", "status":"COMPUTED_SCOPED_DESCRIPTIVE", "definition":"Stored Boolean failure count / eligible evaluation episode count; one rate per testing run. Partial sampling frames and unresolved statuses are separate."},
        {"metric":"first_failure_eligible_ordinal", "status":"COMPUTED_SCOPED_DESCRIPTIVE", "definition":"One-based index in the stored eligible episode sequence, not APFD or an independent fault-detection count. No-failure runs retain null plus explicit observation status."},
        {"metric":"ttf_active_time_lower_bound", "status":"COMPUTED_LOWER_BOUND_ONLY", "definition":"Maximum recorded cumulative active-time lower bound observed through the first eligible task failure. Missing tails and resets are preserved. Not exact TTF."},
        {"metric":"exact_TTF_APFD_time_total_runtime", "status":"HELD_TIMING_SEMANTICS", "definition":"Do not promote lower-bound clocks or sum overlapping recorded cost fields into exact full-runtime metrics."},
        {"metric":"APFD", "status":"HELD_FAULT_CATALOGUE", "definition":"No approved independent fault catalogue and test-by-fault detection matrix is established by these projections. Episode failures and behavior bins are not distinct faults."},
        {"metric":"native_declared_truth_false_alarm_fraction", "status":"COMPUTED_WHERE_BINARY_TRUTH_AND_ALARM_EXIST", "definition":"FP/(FP+TN), separately within each native claim/unit/truth reason; unknown truths and abstentions explicitly counted. Explicit inapplicability leaves the rate null."},
        {"metric":"clean_sham_task_failure_as_FPR", "status":"PROHIBITED_CONFLATION", "definition":"Clean or sham task failure is still a task endpoint, not automatically a testing false positive."},
        {"metric":"counterfactual_case_outcomes", "status":"COMPUTED_SELECTED_CASE_AUDIT", "definition":"Only linked selected cases; full raw trace/RNG equivalence and population causal fault attribution remain unverified."},
    ]
    hold_counts = Counter(reason for r in runs for reason in r["hold_reasons"])
    record_types = Counter()
    for s in summaries:
        record_types.update(s["counts"]["record_types"])
    return {"version":VERSION,
        "summary":{"stores_summarized":len(summaries),"unit_stores":len(runs),
                   "counterfactual_stores":len(counterfactual_rows),
                   "records_summarized":sum(s["counts"]["records"] for s in summaries),
                   "record_type_counts":dict(sorted(record_types.items())),
                   "common_comparison_candidate_runs":sum(r["comparison_candidate"] for r in runs),
                   "observed_numeric_common_rate_runs":sum(r["common_failure_rate"] is not None for r in runs),
                   "hold_counts_nonexclusive":dict(sorted(hold_counts.items())),
                   "publication_ready":False,"scientific_validity_finalized":False},
        "protocol":{"scope":"Reproducible descriptive candidate analysis of the verified saved-record projection.",
                    "common_episode_filter":"unit/testing, evaluation budget_scope, primary_endpoint_eligible is True, oracle_eligible is True, Boolean failure, process_error is None",
                    "common_comparison_candidate":"Complete store and terminal summary, whole evaluation frame, matching actual episode/run identity, no retained external status dispute, and no explicit method-level common-endpoint ineligibility.",
                    "fixed_controller_inference_only":True,"task_failure_is_not_native_alarm":True,
                    "omitted_fields_are_not_imputed":True,"no_failure_is_not_zero_time":True},
        "tables":{"run_metrics":runs,"framework_condition_summary":framework_rows,
                  "native_claim_summary":native_rows,
                  "eligibility_audit":[{k:r[k] for k in ("store_id","framework","condition","source","tester_rep","training_block","stage","execution_variant","declared_status","terminal_status","sampling_frame","comparison_candidate","hold_reasons","eligible_identity_mismatches")} for r in runs],
                  "timing_audit":[{"store_id":s["store"]["store_id"],"source":s["store"].get("source"),"kind":s["store"].get("kind"),**(s["store"].get("job") or {}),**s["timing"]} for s in summaries],
                  "counterfactual_audit":counterfactual_rows,"metric_readiness":readiness}}
