"""Recover pinned saved metadata omitted from the compact PETS projection.

Read-only with respect to all supplied inputs. This module does not import or
execute an experiment package. It writes new derived evidence products only.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import sys
import zipfile


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pets_harmonized_v1/base"))
import publication_pipeline as pipe

ORDERED_NAME = "PETS_Pendulum_Ordered_Record_Review_20261201T165729Z_776adfdd.zip"
AUDIT_NAME = "PETS_Pendulum_Evidence_Audit_v1_2_20261201T144702Z.zip"
PLAN_SHA = "b699ad33cd0bf044c49d8ab5f48ded837b2bc8c202b287daebee7634076ea6ea"
INVENTORY_SHA = "521d322cd4f1c858a04a59d53a70be44576d9ce17a125fbef7fc46919685fb5a"
CAMPAIGN_SHA = "af8e44c0e1884c55ee655f795a908ca9572c7fedc4fb0570f41cdcdea34a1599"
STARLA_ID = "97886c1a38f4164e1ed7cadf99ccec5d3408368a82a5fe98a56112be66f99a11"


def emit(message, **kw):
    print(message, json.dumps(kw, ensure_ascii=False) if kw else "", flush=True)


def checked_member(z, name, expected=None, size=None, cap=128 << 20):
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or "\\" in name:
        raise ValueError("Unsafe member")
    info = z.getinfo(name)
    if info.file_size > cap:
        raise ValueError("Oversized metadata")
    raw = z.read(name)
    if size is not None and len(raw) != size:
        raise ValueError("Metadata length mismatch: " + name)
    if expected is not None and pipe.sha(raw) != expected:
        raise ValueError("Metadata checksum mismatch: " + name)
    return raw


def checked_json(z, name, expected=None, size=None):
    return pipe.parse(checked_member(z, name, expected, size))


def verify_manifested_member(z, item):
    name = item["path"]
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or "\\" in name:
        raise ValueError("Unsafe manifested member")
    info = z.getinfo(name)
    if info.file_size != item["bytes"] or info.file_size > 512 << 20:
        raise ValueError("Invalid manifested metadata size")
    h, count = hashlib.sha256(), 0
    with z.open(name) as stream:
        while True:
            block = stream.read(1 << 20)
            if not block:
                break
            count += len(block)
            h.update(block)
    if count != item["bytes"] or h.hexdigest() != item["sha256"]:
        raise ValueError("Manifested metadata content mismatch")


def save_json(path, value):
    with path.open("xb") as stream:
        stream.write(pipe.canonical(value) + b"\n")


def save_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (json.dumps(v, sort_keys=True, ensure_ascii=False)
                                  if isinstance(v, (dict, list)) else v)
                             for k, v in row.items()})


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def meta(store):
    return {"store_id": store["store_id"], "source": store["source"],
            "kind": store["kind"], "parent_store_id": store["parent_store_id"],
            **store["job"]}


def validate_case(case):
    errors = []
    matched = case.get("status") == "matched"
    flags = ("primary_request_verified", "request_replay_verified", "draw_consumption_verified_matched")
    if matched:
        if not all(case.get(k) is True for k in flags):
            errors.append("matched_case_missing_required_positive_verdict")
        if case.get("matching_reasons") != []:
            errors.append("matched_case_has_rejection_reasons")
        if case.get("same_integer_seeds_alone_used_as_truth") is not False:
            errors.append("seed_only_truth_not_explicitly_rejected")
        for prefix in ("fault", "clean"):
            ret, failed = case.get(prefix + "_return"), case.get(prefix + "_failure")
            if not finite(ret) or type(failed) is not bool or failed != (ret <= -300.0):
                errors.append(prefix + "_oracle_inconsistent")
        ff, cf = case.get("fault_failure"), case.get("clean_failure")
        if case.get("induced_failure") is not bool(ff and not cf):
            errors.append("induced_verdict_inconsistent")
        if case.get("inherited_failure") is not bool(ff and cf):
            errors.append("inherited_verdict_inconsistent")
    else:
        if case.get("induced_failure") is not None or case.get("inherited_failure") is not None:
            errors.append("unresolved_case_has_causal_truth")
    return errors


def close(output, *, analysis_path=None, ordered_path=None, audit_path=None, compact_path=None):
    output.mkdir(parents=True, exist_ok=False)
    recovered = ROOT / "pets_closure_v1/recovered_sources"
    analysis_path = Path(analysis_path) if analysis_path is not None else ROOT / "pets_harmonized_v1/reference_pets/ANALYSIS.json"
    ordered_path = Path(ordered_path) if ordered_path is not None else recovered / ORDERED_NAME
    audit_path = Path(audit_path) if audit_path is not None else recovered / AUDIT_NAME
    compact_path = Path(compact_path) if compact_path is not None else ROOT / "harmonization_sources/verified_analysis_v1-20261203T215305Z-1-001.zip"
    analysis = json.loads(analysis_path.read_text())
    run_by_id = {r["store_id"]: r for r in analysis["tables"]["run_metrics"]}
    with zipfile.ZipFile(ordered_path) as ordered, zipfile.ZipFile(audit_path) as audit:
        plan_raw = checked_member(ordered, "plan.json", PLAN_SHA)
        plan = pipe.parse(plan_raw)
        inv_raw = checked_member(ordered, "seed_controls/control/file_inventory.json", INVENTORY_SHA)
        inventory = pipe.parse(inv_raw)
        # The older packet is bound to the later ordered plan by its inventory
        # and the later compact snapshot by the exact pinned plan SHA.
        if checked_member(audit, "control/file_inventory.json") != inv_raw:
            raise ValueError("Audit inventory differs from later pinned ordered plan")
        export_raw = checked_member(audit, "export_manifest.json")
        export = pipe.parse(export_raw)
        all_names = audit.namelist()
        expected = {f["path"] for f in export["files"]} | {"export_manifest.json"}
        if len(all_names) != len(set(all_names)) or set(all_names) != expected:
            raise ValueError("Duplicate/unmanifested metadata archive members")
        for i, item in enumerate(export["files"]):
            verify_manifested_member(audit, item)
            if i % 1000 == 0:
                emit("Verifying full metadata audit", verified=i, total=len(export["files"]))
        stores = {s["store_id"]: s for s in plan["stores"]}
        by_root = {s["store_root"]: s for s in stores.values()}
        by_path = defaultdict(list)
        for item in inventory:
            if item.get("copy_path"):
                by_path[item["source_path"]].append(item)
        campaign = checked_json(audit, "evidence/" + CAMPAIGN_SHA + ".json", CAMPAIGN_SHA)
        if pipe.digest(campaign["scientific_config"]) != campaign["scientific_config_id"]:
            raise ValueError("Scientific configuration digest mismatch")
        if campaign["scientific_config_id"] != plan["scientific_identity"]["scientific_config_id"]:
            raise ValueError("Campaign configuration does not bind planned snapshot")
        save_json(output / "effective_campaign_configuration.json", campaign)

        cf_cases, cf_terminal = [], {}
        terminal_rows = {}
        all_target_ids = set()
        for sid, store in stores.items():
            raw_sha = store["last_hash"]
            member = "evidence/" + raw_sha + ".json.gz"
            raw = checked_member(audit, member, raw_sha)
            payload = pipe.parse(gzip.decompress(raw))
            if payload["identity_hash"] != store["identity_hash"]:
                raise ValueError("Terminal payload identity mismatch")
            if payload["start_index"] + len(payload["events"]) != store["events_total"]:
                raise ValueError("Terminal payload count mismatch")
            record = payload["events"][-1]
            if record.get("record_type") != "method_summary":
                raise ValueError("Expected terminal method summary")
            terminal_rows[sid] = record
            if store["kind"] != "counterfactual_validation":
                continue
            cases = record["summary"]["matched_cases"]
            cf_terminal[sid] = {"raw_chunk_sha256": raw_sha, "event_index": payload["start_index"],
                               "matched_cases_digest": pipe.digest(cases), "cases": len(cases)}
            parent_root = str(Path(store["store_root"]).parent)
            sidecars = by_path.get(parent_root + "/counterfactual_summary.json", [])
            sidecar_checks = []
            for item in sidecars:
                side = checked_json(audit, item["copy_path"], item["sha256"], item["bytes"])
                sidecar_checks.append(side == cases)
            if not sidecar_checks or not all(sidecar_checks):
                raise ValueError("Counterfactual sidecar/terminal mismatch")
            for index, case in enumerate(cases):
                errors = validate_case(case)
                if errors:
                    raise ValueError((sid, index, errors))
                row = {**meta(store), "selected_case_index": index, **case,
                       "full_terminal_payload_sha256": raw_sha,
                       "saved_verdict_consistency_passed": True,
                       "original_trace_arrays_reverified_here": False}
                cf_cases.append(row)
                all_target_ids.update(v for v in [case.get("fault_episode_id"), case.get("clean_episode_id")] if v)

        session_rows = []
        sessions_by_store = defaultdict(dict)
        unmatched_sessions = []
        for source_path, versions in by_path.items():
            selected = [v for v in versions if v["purpose"] in {"final_session_receipt", "historical_session_receipt"}]
            if not selected:
                continue
            item = max(selected, key=lambda v: v["read_at"])
            receipt = checked_json(audit, item["copy_path"], item["sha256"], item["bytes"])
            store_root = str(Path(source_path).parent.parent)
            store = by_root.get(store_root)
            if store is None:
                unmatched_sessions.append(source_path)
                continue
            sid = store["store_id"]
            identity_match = receipt.get("identity") == store["identity"]
            rows = receipt.get("exclusive_cost_ledger", [])
            scope_totals = defaultdict(float)
            invalid_costs = 0
            for cost in rows:
                value = cost.get("exclusive_seconds")
                if finite(value) and value >= 0 and cost.get("complete") is True:
                    scope_totals[str(cost.get("scope", "missing"))] += value
                else:
                    invalid_costs += 1
            hw = receipt.get("hardware", {})
            row = {**meta(store), "session_id": receipt.get("session_id"),
                   "receipt_sha256": item["sha256"], "receipt_source_path": source_path,
                   "receipt_distinct_versions": len({v["sha256"] for v in selected}),
                   "identity_matches_store": identity_match,
                   "status": receipt.get("status"),
                   "started_at": receipt.get("started_at"),
                   "last_durable_at": receipt.get("last_durable_at"),
                   "last_durable_commit": receipt.get("last_durable_commit"),
                   "observed_wall_lower_bound_seconds": receipt.get("observed_wall_lower_bound_seconds"),
                   "unobserved_tail_possible": receipt.get("unobserved_tail_possible"),
                   "exclusive_cost_complete": receipt.get("exclusive_cost_complete"),
                   "new_executions": receipt.get("new_executions"), "reused_executions": receipt.get("reused_executions"),
                   "scopes": receipt.get("scopes"), "ledger_rows": len(rows),
                   "invalid_cost_rows": invalid_costs, "exclusive_costs_seconds": dict(scope_totals),
                   "device": hw.get("device"), "hardware_id": hw.get("hardware_id"),
                   "hardware": hw,
                   "scope": "Session-local active wall and exclusive ledger only; no shared training/preparation allocation."}
            session_rows.append(row)
            sessions_by_store[sid][row["session_id"]] = row

        # Read the compact ordered records, verifying every pinned receipt and
        # compressed projection. Retain only selected scalar episode links and
        # session IDs; no raw traces or experiment assets are opened.
        bindings = pipe.Bindings(source_zip=compact_path)
        source = pipe.Source(bindings)
        try:
            pipe._check_source_pins(source, bindings, lambda *a, **kw: None)
            groups, types = pipe._inventory(source, bindings, lambda *a, **kw: None)
            observed_sessions = defaultdict(set)
            linked_episodes = {}
            session_episode_counts = defaultdict(Counter)
            session_first_event, session_last_event = {}, {}
            first_failures = {}
            checked_cf = set()
            for i, group in enumerate(groups):
                sid = group["store"]["store_id"]
                for wrapper in pipe._wrappers(source, group, lambda *a, **kw: None, {}):
                    record = wrapper["record"]
                    session = record.get("session_id")
                    if session:
                        observed_sessions[sid].add(session)
                    if record.get("record_type") == "method_summary" and sid in cf_terminal:
                        if wrapper["provenance"]["raw_chunk_sha256"] != cf_terminal[sid]["raw_chunk_sha256"]:
                            raise ValueError("Counterfactual terminal differs from compact projection")
                        omitted = record.get("summary", {}).get("matched_cases")
                        if isinstance(omitted, dict) and omitted.get("__projection_omitted__"):
                            if omitted["sha256"] != cf_terminal[sid]["matched_cases_digest"]:
                                raise ValueError("Recovered matching verdict hash differs from projection omission commitment")
                        elif pipe.digest(omitted) != cf_terminal[sid]["matched_cases_digest"]:
                            raise ValueError("Recovered matching verdict differs from retained compact value")
                        checked_cf.add(sid)
                    if record.get("record_type") != "episode":
                        continue
                    key = (sid, session)
                    session_episode_counts[key][record.get("budget_scope")] += 1
                    session_first_event.setdefault(key, wrapper["provenance"]["event_index"])
                    session_last_event[key] = wrapper["provenance"]["event_index"]
                    if record.get("episode_id") in all_target_ids:
                        linked_episodes[(sid, record["episode_id"])] = {
                            k: record.get(k) for k in ("episode_id", "input_id", "failure", "task_return", "steps",
                                                       "oracle_eligible", "process_error", "start", "request",
                                                       "environment_rng_before", "environment_rng_after",
                                                       "planner_rng_before", "planner_rng_after", "planner_diagnostics")}
                    run = run_by_id.get(sid)
                    if run and wrapper["provenance"]["event_index"] == run.get("first_failure_event_index"):
                        first_failures[sid] = {
                            "session_id": session, "event_index": wrapper["provenance"]["event_index"],
                            "active_time_lower_bound_seconds": record.get("active_time_lower_bound_seconds"),
                            "active_time_has_missing_tail": record.get("active_time_has_missing_tail"),
                            "episode_wall_seconds": record.get("wall_seconds"),
                            "episode_id": record.get("episode_id")}
                if i % 100 == 0:
                    emit("Crosslinking compact records to recovered metadata", stores=i, total=len(groups))
            if checked_cf != set(cf_terminal):
                raise ValueError("Some recovered CF summaries did not bind compact projection")
            pipe._check_source_pins(source, bindings, lambda *a, **kw: None)
        finally:
            source.close()

        for row in cf_cases:
            errors = []
            fault = linked_episodes.get((row["parent_store_id"], row.get("fault_episode_id")))
            clean = linked_episodes.get((row["store_id"], row.get("clean_episode_id")))
            if fault is None:
                errors.append("selected_fault_episode_absent")
            if row.get("clean_episode_id") and clean is None:
                errors.append("selected_clean_episode_absent")
            for label, episode in (("fault", fault), ("clean", clean)):
                if episode is None:
                    continue
                if (episode["input_id"] != row["input_id"] or
                    episode["failure"] != row[label + "_failure"] or
                    episode["task_return"] != row[label + "_return"]):
                    errors.append(label + "_scalar_link_disagrees")
                if row["status"] == "matched" and not (
                        episode["steps"] == 200 and episode["oracle_eligible"] is True and
                        episode["process_error"] is None and episode["start"].get("elapsed_steps") == 0):
                    errors.append(label + "_full_episode_ineligible")
            row["episode_scalar_crosslinks_passed"] = not errors
            row["crosslink_errors"] = errors
            if errors:
                raise ValueError((row["store_id"], row["selected_case_index"], errors))

        timing_rows, missing_receipts = [], []
        for sid, store in stores.items():
            sessions = sessions_by_store.get(sid, {})
            observed = observed_sessions[sid]
            missing = sorted(observed - set(sessions))
            for session in missing:
                missing_receipts.append({**meta(store), "session_id": session,
                                         "source_path": store["store_root"] + "/sessions/" + session + ".json"})
            terminal = terminal_rows[sid]
            final = sessions.get(terminal.get("session_id"))
            terminal_match = bool(final and final["last_durable_commit"] == store["last_hash"] and
                                  final["status"] == terminal["status"])
            all_closed = bool(sessions) and not missing and all(
                r["unobserved_tail_possible"] is False and r["exclusive_cost_complete"] is True and
                r["identity_matches_store"] and r["invalid_cost_rows"] == 0
                for r in sessions.values())
            selected_run = run_by_id.get(sid, {})
            first = first_failures.get(sid, {})
            first_session = first.get("session_id")
            # Scope is a recorded active timer through first completed outcome,
            # not total end-to-end framework cost or lifetime trained-agent cost.
            first_complete = bool(first and first["active_time_has_missing_tail"] is False and
                                  first_session in sessions and
                                  sessions[first_session]["identity_matches_store"])
            totals = defaultdict(float)
            for session, r in sessions.items():
                r["observed_episode_scope_counts"] = dict(session_episode_counts[(sid, session)])
                r["first_observed_event"] = session_first_event.get((sid, session))
                r["last_observed_event"] = session_last_event.get((sid, session))
                for k, v in r["exclusive_costs_seconds"].items():
                    totals[k] += v
            wall = sum(r["observed_wall_lower_bound_seconds"] for r in sessions.values()
                       if finite(r["observed_wall_lower_bound_seconds"]))
            row = {**meta(store), "comparison_candidate": selected_run.get("comparison_candidate", False),
                   "observed_session_ids": sorted(observed), "metadata_session_ids": sorted(sessions),
                   "missing_observed_session_receipts": missing,
                   "all_observed_session_receipts_recovered": not missing,
                   "recorded_session_receipts_closed": all_closed,
                   "terminal_receipt_matches_commit_and_status": terminal_match,
                   "recorded_session_wall_seconds_sum": wall,
                   "closed_recorded_active_method_wall_seconds": wall if all_closed and terminal_match else None,
                   "recorded_exclusive_ledger_sums_seconds": dict(totals),
                   "session_hardware_ids": sorted({r["hardware_id"] for r in sessions.values() if r["hardware_id"]}),
                   "session_devices": sorted({r["device"] for r in sessions.values() if r["device"]}),
                   "mixed_session_hardware": len({r["hardware_id"] for r in sessions.values() if r["hardware_id"]}) > 1,
                   "first_failure_record": first,
                   "first_failure_recorded_active_clock_no_prior_tail": first_complete,
                   "first_failure_recorded_active_seconds": first.get("active_time_lower_bound_seconds") if first_complete else None,
                   "exact_end_to_end_method_cost_available": False,
                   "all_process_lifetime_tail_costs_recovered": False,
                   "scope": "Recorded MethodContext session clocks and ledgers. Closed-clock values exclude shared fits/training/import costs and post-snapshot shutdown; resumed interrupted tails remain unavailable."}
            timing_rows.append(row)

        grouped = defaultdict(list)
        for r in cf_cases:
            grouped[(r["framework"], r["condition"])].append(r)
        cf_groups = []
        for (fw, cond), rows in sorted(grouped.items()):
            counts = Counter(r["status"] for r in rows)
            matched = [r for r in rows if r["status"] == "matched"]
            outcomes = Counter((r["fault_failure"], r["clean_failure"]) for r in matched)
            cf_groups.append({"framework": fw, "condition": cond, "selected_cases": len(rows),
                              "status_counts": dict(counts), "saved_matching_verdict_passed": len(matched),
                              "induced_failure": outcomes[(True, False)], "inherited_failure": outcomes[(True, True)],
                              "fault_pass_clean_fail": outcomes[(False, True)], "both_pass": outcomes[(False, False)],
                              "observed_action_difference": sum(r.get("observed_action_difference") is True for r in matched),
                              "matching_reason_counts": dict(Counter(reason for r in rows for reason in r.get("matching_reasons", []))),
                              "scope": "Selected cases with hash-bound saved matching verdicts; not full-population causal rate or independent-agent inference."})

        starla_timing = next(r for r in timing_rows if r["store_id"] == STARLA_ID)
        starla_terminal = terminal_rows[STARLA_ID]
        starla = {"status": "RESOLVED_AS_RECORD_COMPLETE_WITH_INCOMPLETE_FINAL_SESSION_COST",
                  "store_id": STARLA_ID, "job": stores[STARLA_ID]["job"],
                  "full_ordered_projected_chain_verified": True,
                  "terminal_index_complete": stores[STARLA_ID]["declared_complete"],
                  "terminal_method_summary": starla_terminal,
                  "committed_evaluation_episodes": run_by_id[STARLA_ID]["evaluation_episodes"],
                  "cost_observation": starla_timing,
                  "historical_open_session_not_rewritten": True,
                  "interpretation": "Observed experiment records and complete terminal method summary are present. The final session receipt stops one evaluation behind and remains open; this withholds complete final-session elapsed cost, not the committed episodes. Native/sampling-frame eligibility remains a separate decision."}
        candidate_timing = [r for r in timing_rows if r["comparison_candidate"]]
        report = {"version": "pets_evidence_closure_v1", "new_experiments_started": False,
                  "input_files_modified": False, "locks_modified": False,
                  "verification": {"audit_archive_manifested_files_checked": len(export["files"]),
                                   "audit_export_manifest_sha256": pipe.sha(export_raw),
                                   "metadata_inventory_sha256": INVENTORY_SHA, "ordered_plan_sha256": PLAN_SHA,
                                   "all_compact_records_reverified": sum(types.values()),
                                   "compact_stores_reverified": len(groups),
                                   "matched_terminal_projection_commitments_checked": len(checked_cf),
                                   "raw_trace_arrays_reverified": False},
                  "effective_configuration": campaign,
                  "counterfactual_summary": {
                      "selected_cases": len(cf_cases),
                      "status_counts": dict(Counter(r["status"] for r in cf_cases)),
                      "saved_matching_verdict_recovered": True,
                      "all_case_episode_scalar_crosslinks_passed": all(r["episode_scalar_crosslinks_passed"] for r in cf_cases),
                      "matching_reason_counts": dict(Counter(reason for r in cf_cases for reason in r.get("matching_reasons", []))),
                      "original_draw_trace_arrays_replayed_here": False,
                      "scope": "Saved full matching verdicts, field-hash commitments, and selected episode scalar links. Original generation checked physical-state, RNG and draw-layout equality; those full arrays were not replayed in this audit."},
                  "counterfactual_groups": cf_groups, "counterfactual_cases": cf_cases,
                  "timing_summary": {
                      "unique_saved_session_receipts": len(session_rows),
                      "unmapped_receipt_source_paths": unmatched_sessions,
                      "missing_observed_session_receipts": len(missing_receipts),
                      "candidate_runs": len(candidate_timing),
                      "candidate_closed_recorded_active_clocks": sum(r["closed_recorded_active_method_wall_seconds"] is not None for r in candidate_timing),
                      "candidate_first_failure_no_prior_tail": sum(r["first_failure_recorded_active_clock_no_prior_tail"] for r in candidate_timing),
                      "candidate_cross_hardware_sessions": sum(r["mixed_session_hardware"] for r in candidate_timing),
                      "exact_end_to_end_framework_runtime_claim": False,
                      "missing_interruption_tails_can_be_reconstructed_by_rerun": False},
                  "session_rows": session_rows, "timing_rows": timing_rows,
                  "starla_resolution": starla, "missing_session_targets": missing_receipts,
                  "remaining_interpretation": [
                      "Use recovered saved-case matched attribution only for the selected validation cases.",
                      "Session-local active time is not end-to-end framework cost. Shared training/fitting/import allocation and lost interruption tails are not repaired by rerunning.",
                      "STARLA record completeness is resolved separately from exact elapsed-cost completeness."]}
        save_json(output / "evidence_closure.json", report)
        save_json(output / "counterfactual_terminal_bindings.json", cf_terminal)
        save_csv(output / "counterfactual_cases.csv", cf_cases)
        save_csv(output / "counterfactual_groups.csv", cf_groups)
        save_csv(output / "recorded_session_costs.csv", session_rows)
        save_csv(output / "timing_coverage.csv", timing_rows)
        save_json(output / "STARLA_resolution.json", starla)
        save_json(output / "missing_session_targets.json", missing_receipts)
        emit("Saved evidence closure", output=str(output), counterfactual=report["counterfactual_summary"],
             timing=report["timing_summary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--analysis", type=Path)
    parser.add_argument("--ordered-zip", type=Path)
    parser.add_argument("--audit-zip", type=Path)
    parser.add_argument("--compact-zip", type=Path)
    args = parser.parse_args()
    close(args.output.resolve(), analysis_path=args.analysis, ordered_path=args.ordered_zip,
          audit_path=args.audit_zip, compact_path=args.compact_zip)
