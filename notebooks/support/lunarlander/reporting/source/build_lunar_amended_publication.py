#!/usr/bin/env python3
"""Reproduce a bounded, export-based MuZero–LunarLander reporting amendment.

Inputs are immutable captured reporting files plus one exact continuation ZIP.
This program does not import campaign code, run a policy, fit a model, read a
live experiment tree, infer absent native truth, or reconstruct the omitted
full native-decision datasets. It verifies and amends six known units, retains
unchanged common endpoints, and optionally renders all 28 tables / seven figures.

Only a fresh output directory is written. An already completed build may be
reused only after its input identity and every recorded output hash match.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import csv
import gzip
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import re
import sys
import time
import zipfile

sys.dont_write_bytecode = True
import continuation_audit as ca
import native_summary_math as ns

VERSION = "lunar_export_amendment_v2"
REPORTING_ID = "MuZero_Lunar Lander"
FILE_STEM = "MuZero_Lunar_Lander"
FRAMEWORKS = tuple(ns.FRAMEWORKS)
ANALYSIS_ID = "8e569a53694a5d38848f341cb8d8cbbf7b3c60639f2ca044e606dda345b9cee5"
TABLE_IDS = ["T1", "T2", "T3", "T4", "T5"] + [f"S{i}" for i in range(1, 24)]
FIGURE_IDS = ("F1", "F2", "F3", "SF1", "SF2", "SF3", "SF4")
TYPE_FIELDS = ("crash", "out_of_bounds", "timeout", "landing_success")
TARGET_UIDS = set(ca.TARGETS.values())
COMMON_FIELDS = (
    "common_eligible_episodes", "common_endpoint_family", "comparable_run", "failure_rate",
    "task_failures", "historical_return50_denominator", "historical_return50_failure_rate",
    "historical_return50_failures", "ttf_status", "ttf_physical_tests", "ttf_active_seconds",
    "ttf_censor_at_seconds", "ttf_censor_at_tests", "first_observed_failure_physical_index",
    "ttf_seconds_lower_bound", "seconds_per_task_failure_execution_only", "status", "apfd", "apfd_time",
)
LIMITS = [
    "Conditional amendment of a captured 830-unit report; 824 units are carried forward from the verified prior export, not re-read from live Drive.",
    "Six final heads, preserved head/ledger prefixes, 360 new episode events and six new decisions are independently checked in the exact returned continuation archive.",
    "The prior native binding diagnostic covers 100 captured unit products; it is a cached binding audit, not an independent reread of all historical raw episodes.",
    "Complete execution or report generation does not certify native scientific validity, independent truth, historical training independence, or full executable replication.",
    "All 20 μPRL populations have recorded procedure status complete; adequacy sensitivity remains unavailable because SDF is trivial and NEI is not killable under the declared rule.",
    "The source label likely_equivalent_within_declared_exposure is a bounded method classification, not proof of behavioral equivalence.",
    "The CPU continuation has a separate cost stratum; overlapping episode, invocation and worker timers are not added, and no cross-hardware speed ranking is inferred.",
    "Three large original native datasets remain absent from the review export. They are identified by original size and SHA-256, not sampled, fabricated, or presented as regenerated.",
]


def need(value, message):
    if not value:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(value):
    return sha(canonical(value))


def json_read(path):
    return json.loads(Path(path).read_bytes(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def decode_cell(value):
    if value == "":
        return None
    if value in ("True", "true"):
        return True
    if value in ("False", "false"):
        return False
    if value[0:1] in ("[", "{"):
        return json.loads(value)
    if re.fullmatch(r"-?(?:0|[1-9][0-9]*)", value):
        return int(value)
    if re.fullmatch(r"-?(?:[0-9]+\.[0-9]*|[0-9]*\.[0-9]+|[0-9]+[eE][+-]?[0-9]+)(?:[eE][+-]?[0-9]+)?", value):
        result = float(value)
        need(math.isfinite(result), "Nonfinite CSV value")
        return result
    return value


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return [{k: decode_cell(v) for k, v in row.items()} for row in csv.DictReader(f)]


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, (list, dict))
                             else "" if v is None else v for k, v in row.items()})


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def hardware_identity(value):
    if not isinstance(value, dict) or not value:
        return None
    ignored = {"pid", "process_id", "session_id", "invocation_id", "started_at", "timestamp", "worker_id", "hostname"}
    identity = {k: v for k, v in value.items() if k not in ignored}
    return digest(identity) if identity else None


def invocation_timing(head):
    invocations = head.get("invocations", [])
    values = [r.get("observed_seconds_lower_bound") for r in invocations]
    complete = bool(invocations) and all(r.get("finished") is True and finite(v) and v >= 0
                                       for r, v in zip(invocations, values))
    ids = [hardware_identity(r.get("hardware")) for r in invocations]
    known_ids = sorted({v for v in ids if v is not None})
    known_times = [v for v in values if finite(v) and v >= 0]
    hardware_complete = bool(ids) and all(v is not None for v in ids)
    return {"invocation_count": len(invocations), "invocation_timing_complete": complete,
            "invocation_seconds_observed_lower_bound": sum(known_times) if known_times else None,
            "invocation_wall_seconds": sum(values) if complete else None,
            "hardware_ids": known_ids, "hardware_identity_complete": hardware_complete,
            "invocations_without_hardware_identity": sum(v is None for v in ids),
            "hardware_compatible_within_run": len(known_ids) == 1 and hardware_complete}


def verify_inputs(export_root, reporting_source, binding_root, continuation_zip, fidelity_json):
    roots = {"export_root": Path(export_root), "reporting_source": Path(reporting_source), "binding_root": Path(binding_root)}
    pins = json_read(Path(__file__).with_name("INPUT_PINS.json"))["files"]
    actual = []
    for row in pins:
        path = roots[row["key"]] / row["relative_path"]
        need(path.is_file() and not path.is_symlink(), f"Required regular input missing: {path}")
        raw = path.read_bytes()
        need(len(raw) == row["size_bytes"] and sha(raw) == row["sha256"], f"Pinned input changed: {path}")
        actual.append({**row, "input_path": str(path.resolve())})
    need(ca.file_hash(Path(continuation_zip)) == ca.ARCHIVE_SHA, "Returned continuation ZIP is not the pinned archive")
    actual.append({"key": "continuation_zip", "relative_path": Path(continuation_zip).name,
                   "input_path": str(Path(continuation_zip).resolve()), "size_bytes": ca.ARCHIVE_BYTES,
                   "sha256": ca.ARCHIVE_SHA})
    if fidelity_json:
        f = Path(fidelity_json)
        need(f.is_file() and not f.is_symlink(), "Fidelity JSON must be a regular file")
        actual.append({"key": "fidelity_json", "relative_path": f.name, "input_path": str(f.resolve()),
                       "size_bytes": f.stat().st_size, "sha256": sha(f.read_bytes())})
    for name in ("build_lunar_amended_publication.py", "continuation_audit.py", "native_summary_math.py", "INPUT_PINS.json"):
        p = Path(__file__).with_name(name)
        actual.append({"key": "amendment_code", "relative_path": name, "input_path": str(p.resolve()),
                       "size_bytes": p.stat().st_size, "sha256": sha(p.read_bytes())})
    owner = json_read(roots["export_root"] / "OWNER.json")
    need(owner["analysis_id"] == ANALYSIS_ID and owner["source_id"] == ca.SOURCE_ID
         and owner["study_fingerprint"] == ca.FINGERPRINT, "Prior export identity mismatch")
    return actual, owner


def assert_number_equal(left, right, label):
    need((left == right) or (finite(left) and finite(right) and math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-8)), label)


def baseline_native_wrappers(unit, head):
    rows = []
    for category in ("native_decisions", "population_decisions"):
        for i, record in enumerate(head["summary"][category]):
            rows.append({**unit, "record_category": category, "record_index": i,
                         "claim": record.get("claim"), "decision_unit": record.get("unit"),
                         "native_alarm": record.get("native_alarm"), "truth": record.get("truth"),
                         "saved_status": record.get("status"), "record": record})
    return rows


def read_six(archive, coverage, metrics):
    results = {}
    for rep, uid in ca.TARGETS.items():
        old = ca.envelope(archive, f"evidence/baseline/{uid}/commit.json.gz")
        new = ca.envelope(archive, f"evidence/units/{uid}/commit.json.gz")
        old_sha, new_sha = digest(old), digest(new)
        old_ledger = ca.envelope(archive, f"evidence/baseline/{uid}/physical_attempts.json.gz")
        ledger = ca.envelope(archive, f"evidence/units/{uid}/physical_attempts.json.gz")
        need(coverage[uid]["source_current_head_payload"] == old_sha, f"Prior coverage does not bind continuation baseline: {uid}")
        need(new["events"][:1159] == old["events"] and ledger[:1141] == old_ledger, "Original durable prefix changed")
        need(new["invocations"][:-1] == old["invocations"], "Historical invocation prefix changed")
        unit = {k: coverage[uid][k] for k in ("unit_id", "framework", "condition", "tester_rep")}
        need(unit["framework"] == "μPRL" and unit["condition"] == "native_learning" and unit["tester_rep"] == rep,
             "Wrong targeted scientific unit")
        for key, value in invocation_timing(old).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                assert_number_equal(metrics[uid][key], value, f"Prior timing mismatches old head: {uid}:{key}")
            else:
                need(metrics[uid][key] == value, f"Prior timing mismatches old head: {uid}:{key}")
        old_inputs = {digest(r["input"]) for r in old_ledger if r["status"] == "finished"}
        need(len(old_inputs) == metrics[uid]["distinct_input_ids"], "Prior distinct-input count disagrees with finished ledger")
        episodes = []
        decision = None
        for ref in new["events"][1159:]:
            payload = ca.envelope(archive, f"evidence/units/{uid}/{ref['path']}")
            hashed = digest(payload)
            need(hashed == ref["hash"], "Appended event differs from head reference")
            event = payload["event"]
            if event["record_type"] == "episode":
                result = event["result"]
                need(result["oracle_eligible"] is True and type(result["failure"]) is bool
                     and result["common_eligible"] is False and result["policy_origin"] == "derived_trained_policy"
                     and result["role"] == "native_evaluation" and result["comparison_stratum"] == "ordinary_task",
                     "Appended episode changed the intended cohort")
                need(all(type(result["outcome"].get(k)) is bool for k in TYPE_FIELDS), "Missing failure-type evidence")
                episodes.append(result)
            else:
                need(event["record_type"] == "decision" and decision is None, "Unexpected appended event")
                decision = {"event": event, "reference": ref, "payload": payload,
                            "compressed_sha256": sha(archive.read(f"evidence/units/{uid}/{ref['path']}"))}
        need(len(episodes) == 60 and decision is not None, "Targeted extension must add exactly60 episodes and1decision")
        issues = []
        pop = ns._populations(baseline_native_wrappers(unit, new), issues)
        need(not issues and len(pop) == 2 and all(r["procedure_status"] == "complete" and r["sensitivity"] is None for r in pop),
             "Final population linkage/status differs")
        old_pop = ns._populations(baseline_native_wrappers(unit, old), [])
        results[uid] = {"unit": unit, "old": old, "new": new, "old_sha": old_sha, "new_sha": new_sha,
                        "old_ledger": old_ledger, "ledger": ledger, "episodes": episodes,
                        "decision": decision, "populations": pop, "old_populations": old_pop}
    return results


def amend_metrics(metrics, coverage, units):
    changed = []
    for uid, record in units.items():
        m, c = metrics[uid], coverage[uid]
        before_m, before_c = copy.deepcopy(m), copy.deepcopy(c)
        need(c["physical_attempts"] == 1141 and c["committed_episodes"] == 1140 and c["committed_decisions"] == 19
             and c["saved_summary_status"] == "population_pending", "Unexpected old targeted counts/status")
        known_inputs = {digest(r["input"]) for r in record["ledger"] if r["status"] == "finished"}
        ep_seconds = sum(r["execution_seconds"] for r in record["episodes"])
        for key in ("complete", "head_complete", "primary_complete"):
            m[key] = True
        m.update(invocation_timing(record["new"]))
        m.update(physical_attempts=1201, physical_completed=1200, saved_summary_status="complete",
                 distinct_input_ids=len(known_inputs), duplicate_execution_rate=1-len(known_inputs)/1200)
        need(m["episode_timing_complete"] is True, "Old episode timing is incomplete; cannot manufacture a total")
        for key in ("execution_seconds", "execution_seconds_observed_lower_bound"):
            need(finite(m[key]), "Prior execution time unavailable")
            m[key] += ep_seconds
        for key in COMMON_FIELDS:
            need(m.get(key) == before_m.get(key), f"Native amendment changed common endpoint: {key}")
        c.update(head_complete=True, primary_endpoint_complete=True, physical_attempts=1201,
                 committed_episodes=1200, committed_decisions=20, primary_event_count=1220,
                 saved_summary_status="complete", source_current_head_payload=record["new_sha"],
                 attempt_statuses=dict(Counter(r["status"] for r in record["ledger"])),
                 verification="returned continuation archive; exact prior head/ledger prefix plus60 episodes and1decision verified")
        for dataset, old, new in (("run_metrics", before_m, m), ("execution_coverage", before_c, c)):
            for key in set(old) | set(new):
                if old.get(key) != new.get(key):
                    changed.append({"dataset": dataset, "unit_id": uid, "field": key, "before": old.get(key),
                                    "after": new.get(key), "source": "verified returned continuation head/ledger/events"})
    return changed


def amend_failure_types(rows, units):
    changed = 0
    for row in rows:
        if row.get("unit_id") not in units:
            continue
        data = units[row["unit_id"]]
        need(row["outcome_type"] in TYPE_FIELDS and row["denominator"] == 1140 and row["unknown_type_evidence"] == 0,
             "Unexpected prior native type denominator")
        row["numerator"] += sum(r["outcome"][row["outcome_type"]] for r in data["episodes"])
        row["denominator"] += 60
        row["fraction"] = row["numerator"] / row["denominator"]
        changed += 1
    need(changed == 24, "Expected exactly four outcome rows per amended unit")


def pool(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(k) for k in keys)].append(row)
    output = []
    for key, selected in sorted(groups.items(), key=lambda p: repr(p[0])):
        known = [r for r in selected if finite(r.get("numerator")) and finite(r.get("denominator")) and r["denominator"] > 0]
        n = sum(r["numerator"] for r in known) if known else None
        d = sum(r["denominator"] for r in known) if known else None
        output.append({**dict(zip(keys, key)), "numerator": n, "denominator": d, "fraction": n/d if d else None,
                       "source_rows": len(selected), "known_source_rows": len(known), "status": "computed" if known else "unavailable",
                       "scope": "pooled descriptive counts; no episode-level independent-sample inference"})
    return output


def amend_framework_summary(row):
    row = copy.deepcopy(row)
    need(row["framework"] == "μPRL" and row["saved_record_count"] == 214, "Unexpected old native summary")
    row["saved_record_count"] = 220
    row["record_category_counts"] = {"native_decisions": 200, "population_decisions": 20}
    row["claim_specific_outcome_counts"] = {"completed_population_sensitivity_unavailable": 20}
    row["raw_record_alarm_counts_not_sample_sizes"] = {"null": 220}
    row["raw_record_truth_counts_not_sample_sizes"] = {"null": 220}
    need(row["predictor_status_counts"] == {'"fit"': 87, '"single_class_calibration_uninformative"': 107}, "Unexpected predictor baseline")
    row["predictor_status_counts"] = {'"fit"': 93, '"single_class_calibration_uninformative"': 107}
    if "compact_decision_records" in row:
        need(row["compact_decision_records"] == 194 and row["exact_summary_records"] == 214,
             "Unexpected compact summary baseline")
        row.update(compact_decision_records=200, exact_summary_records=220,
                   assessment_outcome_counts={"native_alarm_unresolved": 200})
    return row


def correct_native_exclusion_metadata(statistical_analysis):
    """Remove only stale completion reasons; preserve every selected value/test.

    Independent fresh selection reconciliation established exactly40 affected
    metadata fields. The six units remain outside common inference because
    their native cohort has no common endpoint; completion is no longer a
    valid additional exclusion reason. Original source files are not changed.
    """
    differences = []
    target_reps = set(ca.TARGETS)
    for population, bundle in (("primary_endpoint_complete", statistical_analysis),
                               ("head_complete", statistical_analysis["head_complete_sensitivity"])):
        remove = {"primary_endpoint_incomplete"}
        if population == "head_complete":
            remove.add("head_not_complete")
        for table, expected_rows in (("aggregates", 3), ("gaps", 3), ("efficiency", 1)):
            selected = [r for r in bundle[table] if r["framework"] == "μPRL" and r["condition"] == "native_learning"]
            need(len(selected) == expected_rows, "Unexpected native exclusion metadata inventory")
            for row in selected:
                before = copy.deepcopy(row)
                for excluded in row["excluded_repetitions"]:
                    if excluded["tester_rep"] in target_reps:
                        need(remove <= set(excluded["reasons"]), "Expected historical completion reasons are missing")
                        excluded["reasons"] = sorted(set(excluded["reasons"]) - remove)
                    else:
                        need(not (remove & set(excluded["reasons"])), "Unexpected completion issue in an untargeted repetition")
                if "reason_counts" in row:
                    row["reason_counts"] = dict(sorted(Counter(reason for r in row["excluded_repetitions"] for reason in r["reasons"]).items()))
                row["reasons"] = sorted(set(row["reasons"]) - remove)
                need(row["n"] == 0 and row["status"] == "unavailable", "Native row unexpectedly entered common inference")
                for field in before:
                    if before[field] != row[field]:
                        need(field in {"excluded_repetitions", "reason_counts", "reasons"}, "Numerical result changed during metadata correction")
                        differences.append({"population": population, "table": table,
                                            "framework": "μPRL", "condition": "native_learning",
                                            "endpoint": row.get("endpoint", "invocation_wall_seconds"),
                                            "field": field, "before": before[field], "after": row[field]})
    need(len(differences) == 40, "Expected exactly40 statistical metadata field changes")
    return {"schema": "lunar_statistical_exclusion_metadata_correction_v1", "field_changes": differences,
            "field_change_count": 40, "target_repetitions": sorted(target_reps),
            "changed_metadata_fields": ["excluded_repetitions", "reason_counts", "reasons"],
            "selected_cohorts_changed": False, "estimates_intervals_tests_changed": False,
            "source_files_modified": False,
            "reason": "Six recorded native procedures are now complete; other common-endpoint exclusions continue to apply"}


def amend_bindings(binding_root, old_bindings, coverage, units):
    root = Path(binding_root)
    result = json_read(root / "VERIFICATION_RESULT.json")
    need(result["analysis_id"] == ANALYSIS_ID and result["full_cohort_binding_verification_passed"] is True
         and result["errors"] == [] and result["verified_units"] == 100, "Prior binding diagnostic did not pass")
    for pin in json_read(root / "OUTPUT_FILE_CHECKSUMS.json"):
        raw = (root / pin["path"]).read_bytes()
        need(len(raw) == pin["bytes"] and sha(raw) == pin["sha256"], "Binding output checksum mismatch")
    checks = read_csv(root / "unit_checks.csv")
    direct = read_csv(root / "native_summary_bindings.csv")
    derived = read_csv(root / "derived_population_bindings.csv")
    need(len(checks) == 100 and len(direct) == 1424 and len(derived) == 44, "Prior binding inventory differs")
    for row in checks:
        uid = row["unit_id"]
        expected = units[uid]["old_sha"] if uid in units else coverage[uid]["source_current_head_payload"]
        need(row["source_head_payload_sha256"] == expected and row["consistency_against_captured_head_refs"] is True,
             "Binding diagnostic uses a different prior head")
    need(all(r["literal_match_count"] == 0 and r["exact_match_count_after_metadata_restore"] == 1
             and r["summary_fields_changed"] == 0 for r in direct), "Unexpected old direct binding status")
    for uid, item in units.items():
        latest = item["new"]["summary"]["native_decisions"][-1]
        event = item["decision"]["event"]
        raw = event.get("result", event.get("decision", event.get("record")))
        need(isinstance(raw, dict), "No raw native decision object")
        added = {k: v for k, v in raw.items() if k not in latest}
        need(set(added) == {"decision_id", "truth", "truth_reason"}
             and added["truth"] is None and added["truth_reason"] == "independent truth for this native claim is unavailable"
             and all(k in raw and raw[k] == v for k, v in latest.items()),
             "New raw decision differs beyond explicit bookkeeping metadata")
        need("episode_ids" not in raw and "evidence_episode_ids" not in raw and raw["native_alarm"] is None,
             "New decision has a different reference/alarm schema; cannot reuse unresolved-reference aggregate")
        ref = item["decision"]["reference"]
        new_row = {**item["unit"], "record_category": "native_decisions", "record_index": 19,
                   "claim": latest.get("claim"), "decision_id": raw.get("decision_id"), "literal_match_count": 0,
                   "exact_match_count_after_metadata_restore": 1,
                   "binding_kind": "exact_raw_payload_digest_after_explicit_metadata_restore",
                   "added_field_names": sorted(added), "summary_sha256": digest(latest), "matched_raw_decision_sha256": digest(raw),
                   "event_index": ref["index"], "event_sha256": ref["hash"], "source_head_payload_sha256": item["new_sha"],
                   "source_reference": {**ref, "compressed_file_sha256": item["decision"]["compressed_sha256"],
                                        "head_payload_sha256": item["new_sha"], "journal_path": f"units/{uid}"},
                   "native_alarm": latest.get("native_alarm"), "saved_truth": latest.get("truth"),
                   "summary_fields_changed": 0, "native_validity_certified": False}
        direct.append(new_row)
        old_rows = [r for r in direct if r["unit_id"] == uid and r["record_index"] != 19]
        need(len(old_rows) == 19, "Expected19 preserved native bindings")
        for row in old_rows:
            i = row["record_index"]
            need(row["summary_sha256"] == digest(item["old"]["summary"]["native_decisions"][i])
                 and item["new"]["summary"]["native_decisions"][i] == item["old"]["summary"]["native_decisions"][i],
                 "Preserved summary changed")
            row["current_amended_head_payload_sha256"] = item["new_sha"]
            row["amended_binding_scope"] = "exact preserved summary and head-reference prefix; historical raw event not reread here"
        for row in derived:
            if row["unit_id"] != uid:
                continue
            p = item["new"]["summary"]["population_decisions"][row["record_index"]]
            members = [r for r in direct if r["unit_id"] == uid and
                       item["new"]["summary"]["native_decisions"][r["record_index"]]["operator"] == p["operator"]]
            members.sort(key=lambda r: r["record_index"])
            need(len(members) == 10, "Population needs ten recorded pair members")
            row.update(population_verdict_id=p["population_verdict_id"], saved_status=p["status"],
                       declared_unique_training_pair_count=10, pair_requirement_met=True,
                       member_summary_indices=[r["record_index"] for r in members],
                       member_decision_ids=[r["decision_id"] for r in members],
                       member_event_sha256=[r["event_sha256"] for r in members],
                       source_amended_head_payload_sha256=item["new_sha"])
    lookup = {(r["unit_id"], r["record_category"], r["record_index"]): r for r in direct + derived}
    need(len(lookup) == 1474, "Duplicate or missing combined binding keys")
    combined = []
    for row in old_bindings:
        row = copy.deepcopy(row)
        key = (row["unit_id"], row["record_category"], row["record_index"])
        binding = lookup[key]
        need(row["identical_current_decision_event_count"] == 0, "Prior literal diagnostic unexpectedly changed")
        row.update(binding_status="verified_against_saved_cache_or_returned_extension",
                   binding_kind=binding["binding_kind"],
                   metadata_restored_direct_match_count=binding.get("exact_match_count_after_metadata_restore"),
                   direct_event_match_required=row["record_category"] == "native_decisions",
                   native_validity_certified=False,
                   evidence_scope="prior100-unit cache diagnostic; targeted prefix preserved" if row["unit_id"] in units
                   else "prior100-unit cache diagnostic; not a new live-head read")
        if row["unit_id"] in units:
            row["baseline_source_head_payload_sha256"] = row["source_head_payload_sha256"]
            row["source_head_payload_sha256"] = units[row["unit_id"]]["new_sha"]
            row["current_amended_head_payload_sha256"] = units[row["unit_id"]]["new_sha"]
        combined.append(row)
    for row in direct[-6:]:
        combined.append({k: row[k] for k in ("unit_id", "framework", "condition", "tester_rep", "record_category", "record_index", "source_head_payload_sha256")}
                        | {"identical_current_decision_event_count": 0,
                           "binding_status": "verified_against_saved_cache_or_returned_extension", "binding_kind": row["binding_kind"],
                           "metadata_restored_direct_match_count": 1, "direct_event_match_required": True,
                           "native_validity_certified": False, "evidence_scope": "returned raw appended decision verified"})
    need(len(combined) == 1474 and len(direct) == 1430 and len(derived) == 44, "Amended binding conservation failed")
    return direct, derived, combined


def build(*, export_root, reporting_source, binding_root, continuation_zip, output_root,
          fidelity_json=None, render=False):
    started = time.perf_counter()
    paths = {"export_root": Path(export_root), "reporting_source": Path(reporting_source),
             "binding_root": Path(binding_root), "continuation_zip": Path(continuation_zip), "output_root": Path(output_root)}
    inputs, owner = verify_inputs(export_root, reporting_source, binding_root, continuation_zip, fidelity_json)
    identity = [{k: r[k] for k in ("key", "relative_path", "size_bytes", "sha256")} for r in inputs]
    amended_id = digest({"schema": VERSION, "reporting_id": REPORTING_ID, "inputs": identity, "render": bool(render)})
    out = paths["output_root"].absolute()
    for p in [out, *out.parents]:
        need(not p.is_symlink(), "Output must not traverse symlinks")
    for key, root in paths.items():
        if key == "output_root":
            continue
        source = root.resolve()
        need(out != source and source not in out.parents and out not in source.parents,
             "Output must not overlap any input tree")
    if out.exists():
        result_path = out / "AMENDMENT_MANIFEST.json"
        need(result_path.is_file() and (out / "OUTPUT_CHECKSUMS.json").is_file(), "Partial output exists: preserve it and select a fresh output directory")
        previous = json_read(result_path)
        need(previous["amended_analysis_id"] == amended_id, "Existing output belongs to another input/code/render identity")
        for row in json_read(out / "OUTPUT_CHECKSUMS.json"):
            p = out / row["path"]
            need(p.is_file() and not p.is_symlink() and p.stat().st_size == row["bytes"] and sha(p.read_bytes()) == row["sha256"],
                 "Completed output changed; do not overwrite it")
        return previous | {"reused_verified_output": True}
    out.mkdir(parents=True)
    pub = out / "publication"
    numerical = pub / "numerical"
    numerical.mkdir(parents=True)
    export = paths["export_root"]
    oldnum = export / "publication/numerical"
    data = {p.stem: read_csv(p) for p in sorted(oldnum.glob("*.csv"))}
    original_data = copy.deepcopy(data)
    tables = {tid: json_read(export / f"publication/tables/{tid}.json") for tid in TABLE_IDS}
    old_tables = copy.deepcopy(tables)
    coverage = {r["unit_id"]: r for r in data["execution_coverage"]}
    metrics = {r["unit_id"]: r for r in data["run_metrics"]}
    need(len(coverage) == len(metrics) == 830 and set(coverage) == set(metrics), "830-unit prior coverage is incomplete or duplicated")
    need({r["framework"] for r in coverage.values()} == set(FRAMEWORKS), "Framework inventory changed")
    audit = ca.audit(paths["continuation_zip"])
    write_json(out / "CONTINUATION_AUDIT_CHECKPOINT.json", audit)
    with zipfile.ZipFile(paths["continuation_zip"]) as archive:
        units = read_six(archive, coverage, metrics)
        amendment = ca.read_json(archive, "evidence/AMENDMENT.json")
        runtime = ca.read_json(archive, "evidence/RUNTIME_RECEIPT.json")
        execution = ca.read_json(archive, "evidence/EXECUTION_RECEIPT.json")
        run_result = ca.read_json(archive, "evidence/RUN_RESULT.json")
    changes = amend_metrics(metrics, coverage, units)
    statistical_analysis = json_read(oldnum / "statistical_analysis.json")
    statistical_before = copy.deepcopy(statistical_analysis)
    statistical_metadata_correction = correct_native_exclusion_metadata(statistical_analysis)
    # Update only the same metadata fields in duplicate exported CSV/table views.
    for name, bundle_name in (("statistics_aggregates", "aggregates"), ("statistics_gaps", "gaps"),
                              ("statistics_efficiency", "efficiency")):
        corrected = {(r["framework"], r["condition"], r.get("endpoint")): r for r in statistical_analysis[bundle_name]}
        for row in data[name]:
            if row["framework"] == "μPRL" and row["condition"] == "native_learning":
                source = corrected[(row["framework"], row["condition"], row.get("endpoint"))]
                for field in ("excluded_repetitions", "reason_counts", "reasons"):
                    if field in row:
                        row[field] = copy.deepcopy(source[field])
    for table_name, bundle_name in (("S3", "aggregates"), ("S11", "gaps")):
        corrected = {(r["framework"], r["condition"], r["endpoint"]): r for r in statistical_analysis[bundle_name]}
        for row in tables[table_name]:
            if row["framework"] == "μPRL" and row["condition"] == "native_learning":
                source = corrected[(row["framework"], row["condition"], row["endpoint"])]
                for field in ("excluded_repetitions", "reason_counts", "reasons"):
                    row[field] = copy.deepcopy(source[field])
    amend_failure_types(data["failure_types"], units)
    direct, derived, bindings = amend_bindings(binding_root, data["native_summary_event_bindings"], coverage, units)
    data["native_summary_event_bindings"] = bindings
    data["native_summary_direct_bindings"] = direct
    data["native_summary_derived_bindings"] = derived
    # The six raw decisions have no resolved native alarm/truth. The prior full
    # assessment dataset is absent: update only audited aggregate counters, never
    # reconstruct missing historical per-decision rows from those aggregates.
    for name in ("native_assessment_framework_summary", "native_assessment_framework_coverage"):
        data[name] = [amend_framework_summary(r) if r["framework"] == "μPRL" else r for r in data[name]]
    for name in ("native_assessment_reference_crosstabs", "native_assessment_claim_reference_crosstabs"):
        selected = [r for r in data[name] if r["framework"] == "μPRL"]
        need(len(selected) == 1 and selected[0]["record_count_not_sample_size"] == 194
             and selected[0]["native_outcome"] == "native_alarm_unresolved" and selected[0]["selected_for_inference"] is False,
             "Prior μPRL reference aggregate is not the expected unresolved cohort")
        selected[0]["record_count_not_sample_size"] = 200
    populations = data["native_population_outcomes"]
    pop_by_key = {(r["unit_id"], r["record_index"]): r for r in populations}
    for uid, item in units.items():
        for old_pop, new_pop in zip(item["old_populations"], item["populations"]):
            prior = pop_by_key[(uid, old_pop["record_index"])]
            need(prior == old_pop, "Prior population table does not match baseline saved summaries")
            prior.clear()
            prior.update(new_pop)
        invocation = item["new"]["invocations"][-1]
        row = {**item["unit"], "record_kind": "tester_invocation", **invocation,
               "hardware_identity": hardware_identity(invocation.get("hardware")), "add_to_child_costs": False}
        # CSV serialization preserves prior optional fields as null on new rows.
        old_columns = list(data["cost_invocations"][0])
        data["cost_invocations"].append({k: row.get(k) for k in old_columns})
    need(len(data["cost_invocations"]) == len(original_data["cost_invocations"]) + 6, "Invocation accounting delta differs")
    review = json_read(oldnum / "native_summary_review.json")
    review["saved_record_count"] = 1474
    review["framework_summary"] = [amend_framework_summary(r) if r["framework"] == "μPRL" else r for r in review["framework_summary"]]
    review["native_populations"] = populations
    review["amendment_provenance"] = {"amended_analysis_id": amended_id, "original_source_sha256": review["source_sha256"],
                                     "returned_continuation_sha256": ca.ARCHIVE_SHA,
                                     "scope": "Six verified summaries replace their exact baseline rows; other saved-summary conclusions retained"}
    review["source_sha256"] = digest({"prior_summary_sha256": sha((oldnum / "native_summary_review.json").read_bytes()),
                                     "continuation_zip_sha256": ca.ARCHIVE_SHA})
    review["source_hash_kind"] = "composite_provenance_digest; not a claim that a full1474-record input file exists"
    # Same table slots and full numerical records; no native rank is introduced.
    for row in tables["T1"]:
        if row["item"] == "Reporting identity":
            row["value"] = REPORTING_ID
        if row["item"] == "Head-complete units":
            row["value"] = sum(r["head_complete"] is True for r in coverage.values())
        if row["item"] == "Primary-endpoint-complete units":
            row["value"] = sum(r["primary_endpoint_complete"] is True for r in coverage.values())
    # Recreate identity/coverage rows explicitly because old report labels differ
    # across exports; retain the one exact subject identity from its source row.
    subject_rows = [r for r in tables["T1"] if "subject" in r["item"].lower()]
    tables["T1"] = [
        {"item": "Reporting identity", "value": REPORTING_ID, "scope": "MuZero–LunarLander only"},
        {"item": "Campaign", "value": owner["study_id"], "scope": "Frozen source identity retained; six-unit cap amendment separately recorded"},
        *(subject_rows[:1]),
        {"item": "Captured primary units", "value": 830, "scope": "Prior checked export plus six exact returned extensions; no new830-unit live audit"},
        {"item": "Head-complete units", "value": sum(r["head_complete"] is True for r in coverage.values()), "scope": "Saved procedure completion, not native validity"},
        {"item": "Primary-endpoint-complete units", "value": sum(r["primary_endpoint_complete"] is True for r in coverage.values()), "scope": "Common and native endpoint scopes remain distinct"},
        {"item": "Amendment", "value": "6 units;360 new episodes;6 new native decisions", "scope": "Original cap1200; authorized cap1201 only for six listed μPRL units; six prior unknown attempts remain charged"},
    ]
    for row in tables["T3"]:
        row["source"] = "captured verified unit products; six explicitly audited returned extensions"
        if row["framework"] == "μPRL":
            row.update(head_complete_units=10, primary_endpoint_complete_units=10,
                       saved_status_counts={"complete": 10}, native_decision_records=200)
    if fidelity_json:
        fidelity = json_read(fidelity_json)
        need(isinstance(fidelity, list) and len(fidelity) == 18 and {r["framework"] for r in fidelity} == set(FRAMEWORKS),
             "Fidelity JSON must contain exactly the18 named framework rows")
        lookup = {r["framework"]: r for r in fidelity}
        tables["S1"] = [lookup[fw] for fw in FRAMEWORKS]
    for row in tables["S2"]:
        if row["framework"] == "μPRL":
            row.update(head_complete=10, primary_complete=10, physical_attempts=12006, committed_episodes=12000,
                       unresolved_attempts=6, status_counts={"complete": 10})
    tables["S5"] = data["native_assessment_framework_summary"]
    tables["S6"] = data["native_assessment_reference_crosstabs"]
    for row in tables["S14"]:
        if row["view"] == "tester_invocation_lower_bound" and row["group"] == "μPRL":
            row["seconds"] = sum(r["invocation_seconds_observed_lower_bound"] for r in metrics.values() if r["framework"] == "μPRL")
            row["scope"] += "; six CPU amended-continuation invocations are separately identified and not a hardware-comparable speed benchmark"
    for row in tables["S15"]:
        if row.get("unit_id") in units and row.get("item") == "run_timing":
            row["hardware_ids"] = metrics[row["unit_id"]]["hardware_ids"]
            row["invocation_timing_complete"] = metrics[row["unit_id"]]["invocation_timing_complete"]
    pooled = pool(data["failure_types"], ("framework", "condition", "cohort", "policy_origin", "role", "outcome_type"))
    # Carry the original row ordering while replacing matching amended counts.
    keys = ("framework", "condition", "cohort", "policy_origin", "role", "outcome_type")
    pooled_by_key = {tuple(r.get(k) for k in keys): r for r in pooled}
    for i, row in enumerate(tables["S17"]):
        if row["framework"] == "μPRL":
            tables["S17"][i] = pooled_by_key[tuple(row.get(k) for k in keys)]
    tables["S18"] = [r for r in populations if r["framework"] == "μPRL"]
    for row in tables["S19"]:
        if row["item"] == "Full original reviewer/manuscript reconciliation":
            row.update(status="reviewed_manuscript_and_current_editor_reviews_recovered",
                       effect="Current source documents support the separately supplied reviewer crosswalk; this is not a fresh full-text audit of all18 framework papers")
        if row["item"] == "Combined root integration":
            row.update(status="signature_compatible_additive_adapter_supplied",
                       effect="Observed shared Taxi contract checked; registry remains unchanged and explicit additive installation is supplied")
    tables["S19"].append({"item": "Export-based amendment scope", "status": "conditional_snapshot",
                         "effect": "Six final μPRL units and native cache binding resolution are integrated; omitted large native datasets and824 live heads were not reread"})
    tables["S20"] = [
        {"item": "prior830-unit verification", "status": "retained_from_captured_checked_export", "value": 830, "scope": "Source report identity and input file hashes verified; not a new live source audit"},
        {"item": "targeted continuation verification", "status": "passed_bounded_raw_review", "value": 6, "scope": "Exact old prefixes,360 new episodes,6new decisions and final states checked"},
        {"item": "native cache binding resolution", "status": "passed_with_scientific_limits", "value": "1430direct +44derived", "scope": "1424prior direct records plus6raw additions; derived populations use exact member multisets"},
        {"item": "source_snapshot", "status": "non_atomic_conditional", "value": amended_id, "scope": "No global filesystem snapshot or fresh830-head equality claimed"},
        {"item": "binary_model_replication", "status": "not_certified", "value": None, "scope": "Returned runtime/asset receipts checked; full historical executable replication remains separate"},
        {"item": "root_adapter", "status": "additive_integration_hook_supplied_separately", "value": None, "scope": "Shared registry remains unchanged; installation requires the supplied additive adapter"},
    ]
    tables["S21"].extend([
        {"setting": "amended_continuation.execution_device", "value": "cpu", "source": "returned RUNTIME_RECEIPT; separate from earlier mixed-device workload"},
        {"setting": "amended_continuation.physical_cap", "value": 1201, "source": "authorized six-unit amendment; original scientific config retained"},
        {"setting": "amended_continuation.controller_native_mutant_training_updates", "value": 0, "source": "frozen reused assets; small failure-predictor calibration remains part of executed method"},
    ])
    for row in tables["S22"]:
        row["rows"] = len(tables[row["id"]])
        row["status"] = "export_based_amendment_with_explicit_snapshot_scope"
    render_manifest = json_read(export / "publication/render_manifest.json")
    figures = {}
    for f in render_manifest["figures"]:
        fid = f["id"]
        cells = json_read(export / f"publication/figures/{fid}_Muzero_Lunarlander.json")
        # New native episodes do not enter any common/task/matched figure. SF3
        # is an inventory of boolean timer gates, all unchanged in these6runs.
        if fid == "SF3":
            for uid in TARGET_UIDS:
                old = next(r for r in original_data["run_metrics"] if r["unit_id"] == uid)
                for key in ("invocation_timing_complete", "episode_timing_complete", "hardware_compatible_within_run"):
                    need(old[key] == metrics[uid][key], "Timing-coverage figure needs a new cell calculation")
                need((old["invocation_count"] > 0) == (metrics[uid]["invocation_count"] > 0), "Invocation-coverage gate changed")
        suffix = " Missing cells retain their explicit status; none is imputed as zero. All numeric values and aggregation definitions are supplied by the analysis, not calculated by this renderer."
        caption = f["caption"]
        if caption.endswith(suffix):
            caption = caption[:-len(suffix)]
        figures[fid] = {"title": f["title"], "rows": f["rows"], "row_key": f["row_key"],
                        "columns": f["columns"], "cells": cells, "value_kind": f["value_kind"],
                        "vmin": f["scale"][0], "vmax": f["scale"][1],
                        "caption": caption + " Values carried forward after verifying the amended native cohort is outside these endpoints (SF3 gate values unchanged)."}
    # Record unchanged source payloads byte-for-byte; changed tables are newly
    # serialized only under this fresh amendment directory.
    unchanged = []
    changed_names = set()
    for name, rows in data.items():
        if name in original_data and rows == original_data[name]:
            source = oldnum / (name + ".csv")
            raw = source.read_bytes()
            (numerical / source.name).write_bytes(raw)
            unchanged.append({"path": source.name, "sha256": sha(raw), "bytes": len(raw)})
        else:
            write_csv(numerical / (name + ".csv"), rows)
            changed_names.add(name)
    for p in sorted(oldnum.glob("*.json")):
        if p.name == "native_summary_review.json":
            write_json(numerical / p.name, review)
        elif p.name == "statistical_analysis.json":
            write_json(numerical / p.name, statistical_analysis)
        else:
            raw = p.read_bytes()
            (numerical / p.name).write_bytes(raw)
            unchanged.append({"path": p.name, "sha256": sha(raw), "bytes": len(raw)})
    write_json(numerical / "continuation_independent_audit.json", audit)
    write_csv(numerical / "muprl_continuation_binary_comparisons.csv", audit["block10_raw_comparisons"])
    write_csv(numerical / "muprl_continuation_population_denominators.csv", audit["population_results"])
    write_json(numerical / "muprl_amendment.json", amendment)
    write_json(numerical / "muprl_runtime_receipt.json", runtime)
    write_json(numerical / "muprl_execution_receipt.json", execution)
    write_json(numerical / "muprl_continuation_run_result.json", run_result)
    write_json(out / "INPUT_CHECKSUMS.json", inputs)
    write_json(out / "FIELD_CHANGE_LEDGER.json", changes)
    write_json(out / "STATISTICAL_METADATA_CORRECTION.json", statistical_metadata_correction)
    write_json(out / "NORMALIZED_TABLES.json", tables)
    write_json(out / "NORMALIZED_FIGURES.json", figures)
    contract = json_read(paths["reporting_source"] / "lunar_reporting/assets/REPORTING_CONTRACT.json")
    contract = copy.deepcopy(contract)
    contract["reporting_id"] = REPORTING_ID
    contract["source_reporting_id"] = owner["reporting_id"]
    write_json(out / "REPORTING_CONTRACT.json", contract)
    # Prove carry-forward is outside the changed scientific cohort; no endpoint
    # or unknown-value replacement is allowed in a common row.
    old_metrics = {r["unit_id"]: r for r in original_data["run_metrics"]}
    need(all(metrics[uid] == old_metrics[uid] for uid in metrics if uid not in TARGET_UIDS), "Untargeted run metric changed")
    need(all(coverage[uid] == next(r for r in original_data["execution_coverage"] if r["unit_id"] == uid)
             for uid in coverage if uid not in TARGET_UIDS), "Untargeted coverage row changed")
    need(all(metrics[uid]["common_eligible_episodes"] == 0 and metrics[uid]["failure_rate"] is None
             and metrics[uid]["ttf_status"] == "inapplicable_endpoint" for uid in TARGET_UIDS), "Native common endpoint leaked")
    counts = {"units": 830,
              "baseline_head_complete": sum(r["head_complete"] is True for r in original_data["execution_coverage"]),
              "amended_head_complete": sum(r["head_complete"] is True for r in coverage.values()),
              "baseline_primary_complete": sum(r["primary_endpoint_complete"] is True for r in original_data["execution_coverage"]),
              "amended_primary_complete": sum(r["primary_endpoint_complete"] is True for r in coverage.values()),
              "amended_units": 6, "added_episode_events": 360, "added_decision_events": 6,
              "unresolved_physical_attempts": sum(r["unresolved_physical_attempts"] for r in coverage.values()),
              "muprl_unresolved_physical_attempts": 6,
              "muprl_completed_populations": sum(r["framework"] == "μPRL" and r["procedure_status"] == "complete" for r in populations),
              "muprl_defined_sensitivity": sum(r["framework"] == "μPRL" and r["sensitivity"] is not None for r in populations)}
    need(counts["amended_head_complete"] == counts["baseline_head_complete"] + 6
         and counts["amended_primary_complete"] == counts["baseline_primary_complete"] + 6
         and counts["muprl_completed_populations"] == 20 and counts["muprl_defined_sensitivity"] == 0, "Completion arithmetic differs")
    content_manifest = json_read(export / "REVIEW_CONTENTS_MANIFEST.json")
    manifest = {"schema": VERSION, "reporting_id": REPORTING_ID, "filesystem_slug": "muzero_lunarlander",
                "file_stem": FILE_STEM, "original_reporting_id": owner["reporting_id"],
                "original_analysis_id": ANALYSIS_ID, "amended_analysis_id": amended_id,
                "source_id": ca.SOURCE_ID, "study_fingerprint": ca.FINGERPRINT,
                "status": "export_based_amendment_complete_with_scientific_limits",
                "fresh_live830_verification": False, "campaign_executed_by_this_build": False,
                "native_validity_certified": False, "all_native_accuracy_metrics_certified": False,
                "execution_counts": counts, "native_binding_counts": {"direct": 1430, "derived": 44, "total": 1474},
                "targeted_units": [{**u["unit"], "baseline_head_sha256": u["old_sha"], "final_head_sha256": u["new_sha"]} for u in units.values()],
                "scientific_limits": LIMITS, "unchanged_common_evidence_files": unchanged,
                "changed_numerical_csvs": sorted(changed_names),
                "changed_numerical_jsons": ["native_summary_review.json", "statistical_analysis.json"],
                "statistical_metadata_correction_fields": 40,
                "statistical_cohorts_estimates_intervals_tests_unchanged": True,
                "changed_table_slots": [tid for tid in TABLE_IDS if tables[tid] != old_tables[tid]],
                "figure_cells_carried_forward": list(FIGURE_IDS),
                "excluded_large_source_datasets": content_manifest["too_large_files"],
                "reporting_rqs": contract["research_questions"], "render_requested": bool(render)}
    validation = {"schema": "lunar_amendment_validation_v1", "status": "passed",
                  "pinned_source_files_verified": len(inputs), "common_endpoints_unchanged": True,
                  "untargeted824_run_rows_unchanged": True, "untargeted824_coverage_rows_unchanged": True,
                  "exact_six_baseline_heads_match_export": True, "new_episode_ids_unique": 360,
                  "old_unknown_attempts_preserved": 6, "all18_frameworks_retained": True,
                  "native_nulls_preserved": True, "full_raw_native_reassessment_performed": False,
                  "statistical_completion_exclusion_metadata_corrected": True,
                  "statistical_metadata_fields_changed": 40,
                  "expected_table_slots": 28, "expected_figure_slots": 7, "execution_counts": counts}
    if render:
        source = (paths["reporting_source"] / "lunar_reporting/render.py").read_text(encoding="utf-8")
        # This already-inspected reporting-only renderer is copied under output;
        # only its presentation identity is changed. Old sources remain intact.
        source = source.replace("Muzero_Lunarlander", FILE_STEM)
        source = source.replace('"reporting_id": "' + FILE_STEM + '"', '"reporting_id": ' + repr(REPORTING_ID))
        copied = out / "renderer_source/render.py"
        copied.parent.mkdir()
        copied.write_text(source, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("lunar_amended_presentation_renderer", copied)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for fid, fs in figures.items():
            # The source manifest already includes the renderer's fixed claim
            # limit. Supply that limit once, since the renderer appends it.
            fs["caption"] = fs["caption"].replace(module.FIGURE_LIMITS[fid], "", 1).strip()
        metadata = {t["id"]: {"title": t["title"], "status": "amended_export_with_explicit_eligibility",
                    "reason": "Captured prior evidence with six verified extensions; scientific scopes remain distinct",
                    "display_columns": t["display_columns"], "max_display_rows": None}
                    for t in render_manifest["tables"]}
        metadata["S1"]["display_columns"] = [c for c in metadata["S1"]["display_columns"] if any(c in r for r in tables["S1"])]
        rendered = module.render_report(pub, tables, figures, table_metadata=metadata,
                     report_metadata={"title": REPORTING_ID + ": amended saved-evidence report",
                                      "status": manifest["status"], "analysis_id": amended_id,
                                      "scope_note": " ".join(LIMITS[:4])})
        need(len(rendered["tables"]) == 28 and len(rendered["figures"]) == 7 and rendered["reporting_id"] == REPORTING_ID,
             "Rendered inventory/identity differs")
        validation["rendered_table_slots"] = 28
        validation["rendered_figure_slots"] = 7
        preview = {"schema": "root_preview_figure_manifest_v1", "reporting_id": REPORTING_ID,
                   "figures": [{"id": f["id"], "title": f["title"], "status": f["status"], "caption": f["caption"],
                                "files": {"png": "../publication/figures/" + f["panels"][0]["files"]["png"]},
                                "all_panels": [{"png": "../publication/figures/" + p["files"]["png"],
                                                "svg": "../publication/figures/" + p["files"]["svg"]} for p in f["panels"]]}
                               for f in rendered["figures"]]}
        write_json(out / "figures/figure_manifest.json", preview)
    else:
        for tid, rows in tables.items():
            write_json(pub / f"tables/{tid}.json", rows)
            write_csv(pub / f"tables/{tid}.csv", rows)
        for fid, spec in figures.items():
            write_json(pub / f"figures/{fid}_{FILE_STEM}.json", spec["cells"])
    manifest["analysis_build_seconds"] = time.perf_counter() - started
    manifest["analysis_cost_scope"] = "This reporting-only build; not added to any measured experimental execution timer"
    write_json(out / "VALIDATION.json", validation)
    write_json(out / "AMENDMENT_MANIFEST.json", manifest)
    records = [{"path": p.relative_to(out).as_posix(), "bytes": p.stat().st_size, "sha256": sha(p.read_bytes())}
               for p in sorted(out.rglob("*")) if p.is_file() and "__pycache__" not in p.parts]
    write_json(out / "OUTPUT_CHECKSUMS.json", records)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("export-root", "reporting-source", "binding-root", "continuation-zip", "output-root"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--fidelity-json", type=Path)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    result = build(**vars(args))
    print(json.dumps({k: result[k] for k in ("status", "reporting_id", "amended_analysis_id", "execution_counts", "native_binding_counts")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
