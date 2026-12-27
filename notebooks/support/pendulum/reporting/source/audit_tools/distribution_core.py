"""Exact saved-return distributions and additional read-only publication evidence.

The original oracle is never edited. Alternative thresholds reclassify the same
saved cases; they do not simulate adaptive testers under a different oracle.
"""
from collections import Counter, defaultdict
from bisect import bisect_left
import hashlib
import json
import math
import statistics

import scientific_core as base_core

VERSION = "pets_publication_distribution_core_v1"
ORACLE_ID = "pendulum_return_le_-300_h200_v1"
ORIGINAL_THRESHOLD = -300.0
THRESHOLDS = (-1000.0, -500.0, -400.0, -350.0, -300.0, -250.0)
HISTOGRAM_EDGES = (-2500., -2200., -2000., -1900., -1800., -1700., -1600., -1500.,
                   -1400., -1300., -1200., -1000., -750., -500., -400., -350., -300.,
                   -250., -200., -100., 0.)
MAX_SUMMARY_BYTES = 30 * 1024 * 1024
MAX_NATIVE_BYTES = 2 * 1024 * 1024
MAX_EPISODES = 100000
COLUMNS = (
    "episode_id", "event_index", "task_return", "return", "failure", "oracle_eligible",
    "primary_endpoint_eligible", "budget_scope", "role", "steps", "start_elapsed_steps",
    "oracle_id", "oracle_reason", "taxonomy_labels", "process_error", "invalid_action",
    "terminated", "truncated", "active_time_lower_bound_seconds", "active_time_has_missing_tail",
    "wall_seconds", "exclusive_costs", "activation", "input_id", "request_id",
    "matched_fault_episode_id", "source_request_id", "controller_id", "model_id", "subject_id",
    "effective_controller_id", "numerical_evaluation", "trace", "start", "environment_rng_before",
    "environment_rng_after", "planner_rng_before", "planner_rng_after", "fault_instance_id",
    "dataset_split_id", "session_id", "semantic_group", "common_eligible", "framework",
    "condition", "tester_rep", "training_block")
INTERNED = frozenset(("oracle_eligible", "primary_endpoint_eligible", "budget_scope", "role",
    "oracle_id", "oracle_reason", "taxonomy_labels", "process_error", "invalid_action",
    "terminated", "truncated", "activation", "controller_id", "model_id", "subject_id",
    "effective_controller_id", "numerical_evaluation", "fault_instance_id", "dataset_split_id",
    "session_id", "semantic_group", "framework", "condition", "training_block", "start",
    "environment_rng_before", "environment_rng_after", "planner_rng_before", "planner_rng_after"))


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _marker(value):
    if value is None:
        return None
    if isinstance(value, dict) and value.get("__projection_omitted__") is True:
        return {"sha256": value.get("sha256"), "payload_retained": False,
                "digest_scope": "original projection omission claim; payload not re-read"}
    return {"sha256": hashlib.sha256(canonical(value)).hexdigest(), "payload_retained": True,
            "digest_scope": "retained projected value, canonical JSON"}


def _common_eligible(meta, record):
    return (meta.get("kind") == "unit" and (meta.get("job") or {}).get("stage") == "testing"
            and record.get("budget_scope") == "evaluation"
            and record.get("primary_endpoint_eligible") is True
            and record.get("oracle_eligible") is True and type(record.get("failure")) is bool
            and record.get("process_error") is None)


def summarize_store(store_summary, wrappers_iter, *, emit=None):
    dictionaries = {k: [] for k in sorted(INTERNED)}
    intern_maps = {k: {} for k in INTERNED}
    rows, native_records = [], []
    omissions, native_bytes = Counter(), 0
    native_stage = (store_summary.get("job") or {}).get("stage") in ("native_block", "native_population")

    def observed():
        nonlocal native_bytes
        for wrapper in wrappers_iter:
            record = wrapper.get("record", {})
            rt = record.get("record_type")
            if rt == "episode":
                if len(rows) >= MAX_EPISODES:
                    raise base_core.ScientificError("Episode scalar extraction bound exceeded")
                start = record.get("start") if isinstance(record.get("start"), dict) else {}
                metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
                values = {k: record.get(k) for k in COLUMNS}
                values.update(event_index=wrapper.get("provenance", {}).get("event_index"),
                    start_elapsed_steps=start.get("elapsed_steps"),
                    start={k: start.get(k) for k in ("theta", "omega", "elapsed_steps", "env_seed",
                                                   "planner_seed", "hook_seed", "domain_id")},
                    matched_fault_episode_id=metadata.get("matched_fault_episode_id"),
                    source_request_id=metadata.get("source_request_id"),
                    common_eligible=_common_eligible(store_summary, record))
                for key in ("environment_rng_before", "environment_rng_after", "planner_rng_before", "planner_rng_after"):
                    values[key] = _marker(record.get(key))
                encoded = []
                for key in COLUMNS:
                    value = values[key]
                    if key in INTERNED:
                        serialized = canonical(value)
                        mapping = intern_maps[key]
                        if serialized not in mapping:
                            mapping[serialized] = len(dictionaries[key])
                            dictionaries[key].append(value)
                        value = mapping[serialized]
                    encoded.append(value)
                rows.append(encoded)
                for omission in wrapper.get("projection_omissions", []):
                    omissions[str(omission.get("path")) + ":" + str(omission.get("reason"))] += 1
            if ((native_stage and rt in ("native_decision", "method_summary"))
                    or (rt == "note" and record.get("kind") == "operator_eligibility")):
                native_bytes += len(canonical(wrapper))
                if native_bytes > MAX_NATIVE_BYTES:
                    raise base_core.ScientificError("Native retained-record budget exceeded; no silent truncation")
                native_records.append(wrapper)
            yield wrapper

    summary = base_core.summarize_store(store_summary, observed(), emit=emit)
    if sum(row[COLUMNS.index("common_eligible")] is True for row in rows) != summary["common"]["eligible_episodes"]:
        raise base_core.ScientificError("Distribution/common episode eligibility disagreement")
    summary["version_distribution"] = VERSION
    summary["publication_scalars"] = {"version": VERSION, "columns": list(COLUMNS), "rows": rows,
        "dictionaries": dictionaries, "interned_columns": sorted(INTERNED),
        "episode_count": len(rows), "projection_omission_counts": dict(sorted(omissions.items())),
        "extraction_scope": "Every episode; selected exact scalar fields, small evidence objects and trace pointers. Full traces are not copied or re-read. RNG omission hashes remain claims, not retained raw states."}
    summary["publication_native_records"] = native_records
    if len(canonical(summary)) > MAX_SUMMARY_BYTES:
        raise base_core.ScientificError("Complete store summary exceeds 30 MiB; no lossy fallback")
    return summary


def iter_episode_scalars(summary):
    data = summary.get("publication_scalars")
    if (summary.get("version_distribution") != VERSION or not isinstance(data, dict)
            or data.get("version") != VERSION or data.get("columns") != list(COLUMNS)
            or data.get("interned_columns") != sorted(INTERNED)):
        raise base_core.ScientificError("Incompatible publication scalar summary")
    rows, dictionaries = data["rows"], data["dictionaries"]
    if len(rows) != data.get("episode_count"):
        raise base_core.ScientificError("Publication scalar row-count mismatch")
    for row in rows:
        if not isinstance(row, list) or len(row) != len(COLUMNS):
            raise base_core.ScientificError("Publication scalar row shape mismatch")
        decoded = dict(zip(COLUMNS, row))
        for key in INTERNED:
            index = decoded[key]
            if type(index) is not int or not 0 <= index < len(dictionaries[key]):
                raise base_core.ScientificError("Publication scalar dictionary reference invalid")
            decoded[key] = dictionaries[key][index]
        yield decoded


def quantile(sorted_values, probability):
    if not sorted_values:
        return None
    position = (len(sorted_values) - 1) * probability
    low, high = math.floor(position), math.ceil(position)
    return sorted_values[low] + (position - low) * (sorted_values[high] - sorted_values[low])


def distribution(values):
    if any(not _finite(v) for v in values):
        raise base_core.ScientificError("Distribution includes nonfinite/nonnumeric values")
    v = sorted(values)
    return {"finite_returns": len(v), "minimum": v[0] if v else None,
            "q01": quantile(v, .01), "q05": quantile(v, .05), "q25": quantile(v, .25),
            "median": quantile(v, .5), "q75": quantile(v, .75), "q95": quantile(v, .95),
            "q99": quantile(v, .99), "maximum": v[-1] if v else None,
            "mean": statistics.mean(v) if v else None,
            "sample_sd": statistics.stdev(v) if len(v) > 1 else None,
            "quantile_method": "Exact sorted saved values; linear interpolation at (n-1)*p"}


def _lineage(summary):
    meta = summary["store"]
    return {"store_id": meta["store_id"], "source": meta.get("source"), "kind": meta.get("kind"),
            "parent_store_id": meta.get("parent_store_id"), "execution_variant": meta.get("execution_variant"),
            **{k: (meta.get("job") or {}).get(k) for k in ("framework", "condition", "stage", "tester_rep", "training_block")},
            "comparison_candidate": summary["common"]["comparison_candidate"],
            "sampling_frame": summary["common"]["sampling_frame"],
            "hold_reasons": summary["common"]["hold_reasons"],
            "profile_id": hashlib.sha256(canonical(summary["identity"])).hexdigest()}


def _cohort(summary, row):
    if summary["store"]["kind"] == "counterfactual_validation":
        return "selected_counterfactual_validation"
    if row["common_eligible"] is True:
        return "whole_evaluation_comparison_candidate" if summary["common"]["comparison_candidate"] else "restricted_or_held_common_eligible"
    return "noncommon_or_ineligible:" + str(row.get("budget_scope"))


def _group_fields(lineage, cohort):
    return {k: lineage.get(k) for k in ("framework", "condition", "kind", "stage", "execution_variant", "profile_id")} | {"cohort": cohort}


def _marker_equal(a, b, *, retained_only=False):
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(a.get("sha256"), str) or not isinstance(b.get("sha256"), str):
        return None
    if retained_only and (a.get("payload_retained") is not True or b.get("payload_retained") is not True):
        return None
    return a["sha256"] == b["sha256"]


def aggregate_summaries(summaries):
    summaries = list(summaries)
    result = base_core.aggregate_summaries(summaries)
    tables = result["tables"]
    # The base aggregator can discover cross-store duplicate logical runs. Its
    # post-aggregate eligibility supersedes the isolated-store candidate flag.
    decisions = {r["store_id"]: r for r in tables["run_metrics"]}
    summaries = [{**s, "common": {**s["common"],
        "comparison_candidate": decisions[s["store"]["store_id"]]["comparison_candidate"],
        "hold_reasons": decisions[s["store"]["store_id"]]["hold_reasons"]}}
        if s["store"]["store_id"] in decisions else s for s in summaries]
    returns, taxonomy, activation, first, oracle, sensitivities = [], [], [], [], [], []
    groups, threshold_groups = {}, {}
    parent_needed = defaultdict(set)
    cf_rows = []
    for summary in summaries:
        if summary["store"]["kind"] == "counterfactual_validation":
            parent = summary["store"].get("parent_store_id")
            for row in iter_episode_scalars(summary):
                parent_needed[parent].add(row.get("matched_fault_episode_id"))
                cf_rows.append((_lineage(summary), row))
    parent_records = {}

    for summary in sorted(summaries, key=lambda x: x["store"]["store_id"]):
        lineage = _lineage(summary)
        by_cohort = defaultdict(list)
        common_rows = []
        oracle_counts = Counter()
        for row in iter_episode_scalars(summary):
            by_cohort[_cohort(summary, row)].append(row)
            if row["common_eligible"]:
                common_rows.append(row)
            if row["episode_id"] in parent_needed[lineage["store_id"]]:
                parent_records[(lineage["store_id"], row["episode_id"])] = row
            oracle_counts["episodes"] += 1
            known = row.get("oracle_id") == ORACLE_ID
            oracle_counts["recognized_oracle_id" if known else "unrecognized_oracle_id"] += 1
            evaluable = (known and _finite(row.get("task_return")) and row.get("steps") == 200
                         and row.get("start_elapsed_steps") == 0 and row.get("process_error") is None)
            if evaluable and type(row.get("failure")) is bool:
                oracle_counts["finite_complete_boolean_verdicts_checked"] += 1
                oracle_counts["failure_boolean_disagreements"] += row["failure"] != (row["task_return"] <= ORIGINAL_THRESHOLD)
            elif row.get("oracle_eligible") is True:
                oracle_counts["declared_eligible_but_rule_prerequisites_unavailable_or_inconsistent"] += 1
            else:
                oracle_counts["outside_complete_numeric_return_oracle_scope"] += 1
            if row.get("oracle_eligible") is True and evaluable is not True:
                oracle_counts["eligible_rule_scope_disagreements"] += 1
        oracle.append({**lineage, **dict(oracle_counts), "original_oracle_id": ORACLE_ID,
            "original_operator": "<=", "original_threshold": ORIGINAL_THRESHOLD, "horizon": 200,
            "return_field": "task_return", "original_oracle_changed": False})

        for cohort, records in sorted(by_cohort.items()):
            vals = [r["task_return"] for r in records if _finite(r.get("task_return"))]
            info = {**lineage, "cohort": cohort, "episodes": len(records),
                    "stored_failures": sum(r.get("failure") is True for r in records),
                    "stored_nonfailures": sum(r.get("failure") is False for r in records),
                    "stored_unknown_verdicts": sum(type(r.get("failure")) is not bool for r in records),
                    "missing_or_nonnumeric_returns": len(records) - len(vals), **distribution(vals)}
            returns.append(info)
            group_fields = _group_fields(lineage, cohort)
            key = canonical(group_fields)
            if key not in groups:
                groups[key] = {"fields": group_fields, "values": [], "episodes": 0, "stores": set(), "reps": set(), "verdict_counts": Counter()}
            group = groups[key]
            group["values"].extend(vals)
            group["episodes"] += len(records)
            group["verdict_counts"].update("stored_failures" if r.get("failure") is True else "stored_nonfailures" if r.get("failure") is False else "stored_unknown_verdicts" for r in records)
            group["stores"].add(lineage["store_id"])
            if type(lineage["tester_rep"]) is int:
                group["reps"].add(lineage["tester_rep"])
            labels = Counter()
            label_verdicts = defaultdict(Counter)
            bad_labels = 0
            for r in records:
                ls = r.get("taxonomy_labels")
                if isinstance(ls, list) and all(isinstance(label, str) for label in ls):
                    labels.update(set(ls))
                    for label in set(ls):
                        label_verdicts[label]["failure_true_count" if r.get("failure") is True else "failure_false_count" if r.get("failure") is False else "failure_unknown_count"] += 1
                else:
                    bad_labels += 1
            for label, count in sorted(labels.items()):
                taxonomy.append({**lineage, "cohort": cohort, "label": label, "count": count,
                    "episodes": len(records), "fraction": count / len(records),
                    "labels_are_multilabel": True, "missing_taxonomy_records": bad_labels,
                    "normal_horizon_truncation_alone_is_failure": False, **dict(label_verdicts[label])})
            ac = Counter()
            read_sum = 0
            for r in records:
                value = r.get("activation") if isinstance(r.get("activation"), dict) else {}
                for field in ("component_read", "changed_internal"):
                    flag = value.get(field)
                    ac[field + ("_true" if flag is True else "_false" if flag is False else "_unknown")] += 1
                if _finite(value.get("target_reads")) and value["target_reads"] >= 0:
                    read_sum += value["target_reads"]
                else:
                    ac["target_reads_missing_or_invalid"] += 1
            activation.append({**lineage, "cohort": cohort, "episodes": len(records), **dict(ac),
                               "target_reads_sum": read_sum, "causal_failure_attribution_established": False})

        if common_rows:
            usable = [r for r in common_rows if r.get("oracle_id") == ORACLE_ID
                      and _finite(r.get("task_return")) and r.get("steps") == 200
                      and r.get("start_elapsed_steps") == 0]
            cohort = _cohort(summary, common_rows[0])
            first.append({**lineage, "cohort": cohort, "eligible_episodes": len(common_rows),
                "failures": summary["common"]["failures"],
                "first_failure_eligible_ordinal": summary["common"]["first_failure_eligible_ordinal"],
                "first_failure_status": summary["common"]["first_failure_status"],
                "last_observed_eligible_ordinal": len(common_rows),
                "no_failure_observed": summary["common"]["failures"] == 0,
                "stored_run_complete": summary["store"].get("declared_complete") is True,
                "ttf_active_time_lower_bound_seconds": summary["common"]["ttf_active_time_lower_bound_seconds"],
                "exact_ttf_seconds": None,
                "scope": "Recorded eligible sequence only. No-failure is an observation/censoring status, not zero time or proof of no detectable fault."})
            for threshold in THRESHOLDS:
                failed = sum(r["task_return"] <= threshold for r in usable)
                no_loss = len(usable) == len(common_rows)
                rate = failed / len(usable) if usable and no_loss else None
                first_at = next((i + 1 for i, r in enumerate(usable) if r["task_return"] <= threshold), None)
                record = {**lineage, "cohort": cohort, "threshold": threshold, "operator": "<=",
                    "original_threshold": ORIGINAL_THRESHOLD, "is_original_threshold": threshold == ORIGINAL_THRESHOLD,
                    "sensitivity_scope": "Same fixed saved episode cases, not rerun adaptive testers or an oracle replacement",
                    "eligible_episodes": len(common_rows), "usable_returns": len(usable),
                    "threshold_failures": failed, "failure_rate": rate,
                    "first_failure_ordinal_on_same_cases": first_at if no_loss else None,
                    "complete_return_denominator": no_loss, "original_oracle_changed": False}
                sensitivities.append(record)
                key_fields = _group_fields(lineage, cohort) | {"threshold": threshold}
                key = canonical(key_fields)
                if key not in threshold_groups:
                    threshold_groups[key] = {"fields": key_fields, "rates": [], "eligible": 0, "failures": 0, "missing_runs": 0}
                group = threshold_groups[key]
                group["eligible"] += len(usable)
                group["failures"] += failed
                if rate is None:
                    group["missing_runs"] += 1
                else:
                    group["rates"].append(rate)

    group_distributions, histograms, condition_groups = [], [], {}
    for key in sorted(groups):
        g = groups[key]
        group_id = hashlib.sha256(key).hexdigest()[:20]
        fields = {**g["fields"], "group_id": group_id, "episodes": g["episodes"],
                  "n_stores": len(g["stores"]), "tester_repetitions": sorted(g["reps"]),
                  **dict(g["verdict_counts"]),
                  "scope": "Pooled observed-return distribution only; episodes are not independent experimental repetitions."}
        group_distributions.append({**fields, **distribution(g["values"])})
        if fields["cohort"] == "whole_evaluation_comparison_candidate":
            condition_fields = {k: fields[k] for k in ("condition", "kind", "stage", "execution_variant", "profile_id", "cohort")}
            condition_key = canonical(condition_fields)
            if condition_key not in condition_groups:
                condition_groups[condition_key] = {"fields": condition_fields, "values": [], "frameworks": [],
                                                  "stores": set(), "reps": set(), "episodes": 0}
            pooled = condition_groups[condition_key]
            pooled["values"].extend(g["values"])
            pooled["frameworks"].append(fields["framework"])
            pooled["stores"].update(g["stores"])
            pooled["reps"].update(g["reps"])
            pooled["episodes"] += g["episodes"]
        bins = Counter(bisect_left(HISTOGRAM_EDGES, v) for v in g["values"])
        for i in range(len(HISTOGRAM_EDGES) + 1):
            histograms.append({**fields, "bin_index": i,
                "lower_exclusive": HISTOGRAM_EDGES[i - 1] if i else None,
                "upper_inclusive": HISTOGRAM_EDGES[i] if i < len(HISTOGRAM_EDGES) else None,
                "count": bins[i], "finite_return_denominator": len(g["values"]),
                "fraction": bins[i] / len(g["values"]) if g["values"] else None})
    condition_distributions, condition_histograms = [], []
    for key in sorted(condition_groups):
        g = condition_groups[key]
        fields = {**g["fields"], "group_id": hashlib.sha256(key).hexdigest()[:20],
            "frameworks_present": sorted(g["frameworks"]), "episodes": g["episodes"],
            "n_stores": len(g["stores"]), "tester_repetitions": sorted(g["reps"]),
            "scope": "All compatible candidate frameworks pooled descriptively; no independent-episode or independent-framework inference."}
        condition_distributions.append({**fields, **distribution(g["values"])})
        bins = Counter(bisect_left(HISTOGRAM_EDGES, v) for v in g["values"])
        for i in range(len(HISTOGRAM_EDGES) + 1):
            condition_histograms.append({**fields, "bin_index": i,
                "lower_exclusive": HISTOGRAM_EDGES[i - 1] if i else None,
                "upper_inclusive": HISTOGRAM_EDGES[i] if i < len(HISTOGRAM_EDGES) else None,
                "count": bins[i], "finite_return_denominator": len(g["values"]),
                "fraction": bins[i] / len(g["values"]) if g["values"] else None})
    threshold_group_rows = []
    for key in sorted(threshold_groups):
        g = threshold_groups[key]
        threshold_group_rows.append({**g["fields"], "complete_runs": len(g["rates"]),
            "incomplete_return_denominator_runs": g["missing_runs"],
            "mean_run_failure_rate": statistics.mean(g["rates"]) if g["rates"] else None,
            "min_run_failure_rate": min(g["rates"]) if g["rates"] else None,
            "max_run_failure_rate": max(g["rates"]) if g["rates"] else None,
            "total_usable_returns": g["eligible"], "total_threshold_failures": g["failures"],
            "original_oracle_changed": False,
            "scope": "Unweighted mean of saved-run threshold reclassifications; no rerunning or reoptimization."})

    pairs = []
    for lineage, cf in cf_rows:
        parent = parent_records.get((lineage.get("parent_store_id"), cf.get("matched_fault_episode_id")))
        linked = (parent is not None and isinstance(cf.get("input_id"), str)
                  and isinstance(cf.get("source_request_id"), str)
                  and parent.get("input_id") == cf["input_id"]
                  and parent.get("request_id") == cf["source_request_id"])
        pair_valid = (linked and parent.get("common_eligible") is True and cf.get("oracle_eligible") is True
                      and cf.get("process_error") is None and cf.get("steps") == 200
                      and cf.get("start_elapsed_steps") == 0 and type(cf.get("failure")) is bool)
        numeric = pair_valid and _finite(parent.get("task_return")) and _finite(cf.get("task_return"))
        pairs.append({**lineage, "counterfactual_episode_id": cf.get("episode_id"),
            "matched_fault_episode_id": cf.get("matched_fault_episode_id"),
            "declared_input_and_request_match": linked,
            "paired_complete_numeric_outcome_eligible": bool(numeric),
            "fault_return": parent.get("task_return") if parent else None,
            "clean_return": cf.get("task_return"),
            "return_difference_fault_minus_clean": parent["task_return"] - cf["task_return"] if numeric else None,
            "fault_failure": parent.get("failure") if parent else None, "clean_failure": cf.get("failure"),
            "parent_common_eligible": parent.get("common_eligible") if parent else None,
            "clean_oracle_eligible": cf.get("oracle_eligible"),
            "environment_rng_before_retained_digest_equal": _marker_equal(parent.get("environment_rng_before"), cf.get("environment_rng_before"), retained_only=True) if parent else None,
            "planner_rng_before_declared_digest_equal": _marker_equal(parent.get("planner_rng_before"), cf.get("planner_rng_before")) if parent else None,
            "planner_rng_before_both_payloads_retained": bool(parent and isinstance(parent.get("planner_rng_before"), dict) and isinstance(cf.get("planner_rng_before"), dict)
                and parent["planner_rng_before"].get("payload_retained") is True and cf["planner_rng_before"].get("payload_retained") is True),
            "full_rng_trace_matching_verified": False,
            "scope": "Selected linked cases; declared/hash consistency is not full matched-trace verification or a population causal estimate."})

    tables.update(return_distributions=returns, return_distribution_groups=group_distributions,
        condition_pooled_return_distributions=condition_distributions,
        condition_pooled_return_histograms=condition_histograms,
        return_histograms=histograms, threshold_sensitivity_runs=sensitivities,
        threshold_sensitivity_groups=threshold_group_rows, failure_taxonomy=taxonomy,
        first_failure_audit=first, activation_audit=activation,
        matched_case_return_effects=pairs, oracle_consistency=oracle)
    result["version_distribution"] = VERSION
    result["protocol"]["return_distribution_addendum"] = {
        "original_oracle_id": ORACLE_ID, "original_threshold": ORIGINAL_THRESHOLD,
        "threshold_sensitivity_grid": list(THRESHOLDS), "thresholds_change_primary_oracle": False,
        "diagnostic_extended_thresholds": [-1000., -500.], "historical_sensitivity_thresholds": [-400., -350., -300., -250.],
        "histogram_upper_inclusive_edges": list(HISTOGRAM_EDGES),
        "return_field": "task_return", "full_episode_scalars_retained_in_store_checkpoints": True,
        "pooled_return_distribution_is_independent_trial_inference": False,
        "full_trace_assets_read": False, "scientific_validity_finalized": False}
    result["summary"].update(episode_scalar_rows=sum(s["publication_scalars"]["episode_count"] for s in summaries),
        retained_native_record_count=sum(len(s["publication_native_records"]) for s in summaries),
        original_oracle_changed=False,
        oracle_boolean_disagreements=sum(r.get("failure_boolean_disagreements", 0) for r in oracle),
        oracle_scope_disagreements=sum(r.get("eligible_rule_scope_disagreements", 0) for r in oracle),
        return_distribution_groups=len(group_distributions), threshold_sensitivity_run_rows=len(sensitivities))
    return result
