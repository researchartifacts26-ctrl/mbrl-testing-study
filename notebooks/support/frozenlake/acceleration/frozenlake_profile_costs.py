#!/usr/bin/env python3
"""Separate execution-profile qualification for a committed FrozenLake export.

Reads existing analysis and acceleration journals. Writes a new derived export;
never edits original metrics, receipts, experiment state, or efficiency tables.
Scientific outcome equivalence does not imply homogeneous timing evidence.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import statistics


VERSION = "frozenlake_execution_profile_costs_v1"
JOURNAL_SCHEMA = "frozenlake_native_acceleration_journal_v1"
GATE_SCHEMA = "frozenlake_native_acceleration_gate_v1"
READER_SHA256 = "dca487b167f72b8510354ce5f9c92d76a848ddec4b2354daeffadaf335311383"
PROFILE_NAME = "fused_bulk_rng_python_indices_scalar_reduction"
REQUIRED_CASES = {
    "clean", "fresh_incomplete_model", "uniform_pairs", "no_truncation_bootstrap",
    "mutation_reward_noise", "mutation_mangled", "mutation_random_transition",
    "mutation_repeat_transition", "mutation_missing_terminal",
    "mutation_missing_state_update", "mutation_no_discount",
    "panel_planner_max_to_min", "panel_model_successor_replace",
    "panel_model_reward_offset", "panel_model_termination_flip",
}


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _profile_digest(value):
    # The execution-profile module uses indented ASCII JSON, unlike the frozen
    # campaign's compact UTF-8 identity. Preserve both encodings exactly.
    return _hash((json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _read_json(path, hashes):
    path = Path(path).resolve()
    data = path.read_bytes()
    hashes[str(path)] = _hash(data)
    return json.loads(data)


def _object(value):
    return json.loads(value) if isinstance(value, str) and value else value or {}


def _number(value):
    if value in (None, ""):
        return None
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError("Cost/count values must be finite and nonnegative")
    return result


def _true(value):
    return value is True or value == "True" or value == "true"


def _time(value):
    if not value:
        return None
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        return None
    return result.astimezone(timezone.utc)


def _verified_export(directory, hashes):
    directory = Path(directory).resolve()
    marker = _read_json(directory / "EXPORT_COMMITTED.json", hashes)
    if (marker.get("complete_export_collection") is not True or
            marker.get("schema") != "frozenlake_readonly_analysis_recovery_v1" or
            marker.get("sidecar_sha256") != READER_SHA256 or marker.get("input_campaign_modified") is not False):
        raise ValueError("Use an original complete, committed analysis export")
    files = marker.get("files", {})
    contents = {}
    for name in ("analysis_manifest.json", "cost_invocations.csv", "run_metrics.csv"):
        path = directory / name
        data = path.read_bytes()
        if not isinstance(files.get(name), str) or _hash(data) != files[name]:
            raise ValueError("Original committed export hash differs: " + name)
        hashes[str(path)] = _hash(data)
        contents[name] = data
    manifest = json.loads(contents["analysis_manifest.json"])
    fingerprint = marker.get("campaign_fingerprint")
    if (not _sha(fingerprint) or not _sha(marker.get("source_identity_sha256")) or
            manifest.get("campaign_fingerprint") != fingerprint):
        raise ValueError("Original export and analysis manifest identify different campaigns")
    costs = list(csv.DictReader(io.StringIO(contents["cost_invocations.csv"].decode("utf-8-sig"))))
    units = list(csv.DictReader(io.StringIO(contents["run_metrics.csv"].decode("utf-8-sig"))))
    return marker, manifest, costs, units


def _verify_profile_receipt(start, source_sha, hashes):
    """Audit captured provenance only; never import/run a gate or live subject."""
    provenance = start.get("provenance") or {}
    if provenance.get("test_only") is not False or provenance.get("source_identity_preserved") is not True:
        raise ValueError("Fixture or unspecified production provenance cannot qualify campaign timing")
    gate_path = Path(provenance.get("gate_receipt", "")).resolve()
    if not gate_path.is_file():
        raise ValueError("Recorded equality-gate receipt is unavailable")
    gate = _read_json(gate_path, hashes)
    if hashes[str(gate_path)] != start["gate_receipt_sha256"]:
        raise ValueError("Recorded equality-gate receipt hash differs")
    if (gate.get("schema") != GATE_SCHEMA or gate.get("status") != "passed" or
            gate.get("profile_name") != PROFILE_NAME or gate.get("overlay_sha256") != start["overlay_sha256"] or
            gate.get("gate_id") != provenance.get("gate_id")):
        raise ValueError("Recorded equality gate does not bind this execution profile")
    identity_keys = ("schema", "overlay_sha256", "profile_name", "reference", "source_profile", "runtime_fingerprint_sha256")
    expected_profile = _profile_digest({key: gate[key] for key in identity_keys})
    if gate.get("profile_id") != expected_profile or start["profile_id"] != expected_profile:
        raise ValueError("Execution profile identifier does not match recorded immutable inputs")
    reference = gate["reference"]["full_source_config_fingerprint"]
    source = {Path(name).name: value for name, value in reference.items()
              if Path(name).parent.as_posix() == "src/frozenlake_revision" and name.endswith(".py")}
    if not source or _hash(_json_bytes(source)) != source_sha:
        raise ValueError("Profile gate frozen source differs from committed analysis source")
    if (_profile_digest(reference) != provenance.get("frozen_source_config_fingerprint_sha256") or
            _profile_digest(gate["runtime"]) != gate["runtime_fingerprint_sha256"] or
            gate["runtime_fingerprint_sha256"] != provenance.get("runtime_fingerprint_sha256")):
        raise ValueError("Recorded frozen-source/runtime provenance is inconsistent")
    source_profile = gate["source_profile"]
    if (_profile_digest(source_profile["files"]) != source_profile["profile_evidence_sha256"] or
            source_profile["profile_evidence_sha256"] != provenance.get("source_profile_evidence_sha256") or
            source_profile["run_id"] != provenance.get("source_profile_run_id") or
            source_profile.get("selected_candidate") != PROFILE_NAME):
        raise ValueError("Recorded source-profile evidence identity is inconsistent")
    equality = gate.get("equality", {})
    cases = equality.get("cases", [])
    if (equality.get("all_checks_passed") is not True or len(cases) != 15 or
            {row.get("case") for row in cases} != REQUIRED_CASES or
            any(row.get("exact_every_completed_plan_and_final_state") is not True or
                row.get("episodes_per_implementation") != 8 or row.get("real_steps", 0) < 1 for row in cases) or
            equality.get("rng", {}).get("all_samples_and_complete_rng_state_equal") is not True or
            equality.get("reduction", {}).get("bitwise_min_max_checks") != 24802 or
            len(equality.get("dispatch", [])) != 3 or any(row.get("exact") is not True for row in equality["dispatch"]) or
            equality.get("disposable_engineering_episodes") != 240 or
            equality.get("production_training_episodes") != 0 or equality.get("production_evaluation_executions") != 0):
        raise ValueError("Recorded equality-gate coverage is incomplete")
    return {"profile_id": expected_profile, "gate_receipt_sha256": start["gate_receipt_sha256"],
        "gate_receipt": str(gate_path), "runtime_fingerprint_sha256": gate["runtime_fingerprint_sha256"],
        "source_profile_run_id": source_profile["run_id"],
        "source_profile_evidence_sha256": source_profile["profile_evidence_sha256"],
        "qualification": "Recorded gate/provenance audited; no fresh runtime gate, ancestry audit, or production execution."}


def _load_journals(root, marker, hashes, expected_campaign_id=None):
    root = Path(root).resolve()
    calls, scopes, issues, profiles = defaultdict(list), [], [], {}
    if not root.exists():
        return calls, scopes, ["No acceleration receipt root exists; training profile cannot be inferred."], profiles
    binding_fields = ("execution_id", "profile_id", "gate_receipt_sha256", "overlay_sha256")
    for start_path in sorted(root.glob("*/start.json")):
        start = _read_json(start_path, hashes)
        if start.get("schema") != JOURNAL_SCHEMA or start.get("event") != "execution_start":
            continue
        runner = start.get("runner_identity") or {}
        if runner.get("campaign_fingerprint") != marker["campaign_fingerprint"]:
            issues.append("Unbound or different-campaign execution scope: " + start_path.parent.name)
            continue
        if expected_campaign_id and runner.get("campaign_id") not in (None, expected_campaign_id):
            issues.append("Campaign ID differs from original export: " + start_path.parent.name)
            continue
        valid = (start.get("execution_id") == start_path.parent.name and
                 all(_sha(start.get(k)) for k in binding_fields if k != "execution_id"))
        started = _time(start.get("started_at_utc"))
        if not valid or started is None:
            issues.append("Incomplete execution-profile identity: " + start_path.parent.name)
            continue
        try:
            profile = _verify_profile_receipt(start, marker["source_identity_sha256"], hashes)
        except (OSError, ValueError, KeyError, TypeError) as error:
            issues.append("Unqualified profile scope " + start_path.parent.name + ": " + str(error))
            continue
        profiles[profile["profile_id"]] = profile
        scopes.append(start)
        end_path = start_path.parent / "finish.json"
        if end_path.exists():
            end = _read_json(end_path, hashes)
            if (end.get("event") != "execution_finish" or end.get("schema") != JOURNAL_SCHEMA or
                    any(end.get(k) != start[k] for k in binding_fields)):
                raise ValueError("Execution start/finish identity conflict")
        for folder in sorted((start_path.parent / "training").glob("*")):
            if not folder.is_dir():
                continue
            mapping_path, finish_path = folder / "native_started.json", folder / "finish.json"
            mapping = _read_json(mapping_path, hashes) if mapping_path.exists() else None
            finish = _read_json(finish_path, hashes) if finish_path.exists() else None
            if mapping is None and finish is None:
                continue
            first = mapping or finish
            call_issues = []
            if first.get("call_id") != folder.name:
                call_issues.append("native call directory/identity differs")
            if mapping and (mapping.get("event") != "native_started" or
                            mapping.get("mapping_written_before_native_episode_execution") is not True):
                call_issues.append("mapping does not identify the pre-execution boundary")
            if finish and finish.get("event") != "training_finish":
                call_issues.append("finish does not identify a completed training invocation")
            for row in (mapping, finish):
                if row is None:
                    continue
                if row.get("schema") != JOURNAL_SCHEMA or any(row.get(k) != start[k] for k in binding_fields):
                    call_issues.append("profile/gate/overlay identity differs from execution scope")
                if mapping is not None and any(row.get(k) != mapping.get(k) for k in
                        ("call_id", "unit_id", "unit_session_id", "training_id", "native_session_id")):
                    call_issues.append("native call identity conflicts")
            if mapping is None:
                call_issues.append("missing durable pre-execution native-session mapping")
            if finish is None:
                call_issues.append("unfinished training call; elapsed cost is unknown")
            elif finish.get("status") != "complete" or finish.get("exception_type"):
                call_issues.append("training call did not finish successfully")
            actual = _number(finish.get("actual_new_training_episodes")) if finish else None
            durable = _number(finish.get("durable_new_training_episodes")) if finish else None
            if finish and (actual is None or durable is None or durable > actual):
                call_issues.append("missing or inconsistent physical/durable training counts")
            if finish and finish.get("durability_after_failed_commit_unknown"):
                call_issues.append("failed commit may have published; observed durable count is only a lower bound")
            if finish:
                native_end = (finish.get("native_receipts") or {}).get(
                    str(first.get("native_session_id")) + ".finished.json", {})
                captured = native_end.get("record") or {}
                if (not captured or _hash(_json_bytes(captured) + b"\n") != native_end.get("sha256") or
                        captured.get("session_id") != first.get("native_session_id") or
                        captured.get("training_id") != first.get("training_id") or
                        captured.get("new_training_episodes") != actual):
                    call_issues.append("captured original native finished receipt does not support the counts/identity")
            if mapping is not None and not all(mapping.get(k) for k in
                    ("unit_id", "unit_session_id", "training_id", "native_session_id", "call_id")):
                call_issues.append("incomplete original unit/native session identifiers")
            key = (first.get("unit_id"), first.get("unit_session_id"))
            if not all(key):
                issues.append("Unjoinable training receipt: " + str(folder))
                continue
            calls[key].append({"profile_id": start["profile_id"], "execution_id": start["execution_id"],
                "call_id": first.get("call_id"), "training_id": first.get("training_id"),
                "native_session_id": first.get("native_session_id"), "actual_new_training_episodes": actual,
                "durable_new_training_episodes": durable,
                "durable_episode_count_is_lower_bound": bool((finish or {}).get("durable_episode_count_is_lower_bound")),
                "pre_completed": (finish or mapping or {}).get("pre_completed"),
                "post_completed": (finish or mapping or {}).get("post_completed"),
                "receipt_directory": str(folder), "issues": sorted(set(call_issues))})
    declared_ids = {s["runner_identity"].get("campaign_id") for s in scopes
                    if s["runner_identity"].get("campaign_id")}
    if len(declared_ids) > 1:
        raise ValueError("Campaign-bound scopes disagree on their explicit campaign ID")
    return calls, scopes, issues, profiles


def _classify_invocation(row, calls, cutoff):
    unit, session = row.get("unit_id"), row.get("session_id")
    matched = calls.get((unit, session), [])
    phases = _object(row.get("exclusive_seconds"))
    wall = _number(row.get("wall_seconds"))
    native_seconds = _number(phases.get("native_training", 0)) or 0.0
    profile_ids = sorted({c["profile_id"] for c in matched})
    problems = [problem for call in matched for problem in call["issues"]]
    actual = sum(c["actual_new_training_episodes"] or 0 for c in matched)
    durable = sum(c["durable_new_training_episodes"] or 0 for c in matched)
    effective, reason = None, None
    if wall is None:
        category, reason = "unknown", "Original invocation has no finished wall-time receipt."
    elif matched:
        if problems:
            category, reason = "unknown", "; ".join(sorted(set(problems)))
        elif len(profile_ids) != 1:
            category, reason = "mixed", "Multiple execution profiles occur within this invocation."
        elif actual > 0:
            category, effective = "accelerated", profile_ids[0]
        else:
            category, reason = "no_new_training", "Profile was entered but no fresh training episodes were executed."
    elif native_seconds == 0:
        category, reason = "no_native_training", "Scoped training acceleration is not applicable to this invocation."
    else:
        started = _time(row.get("started_at"))
        finished = started + timedelta(seconds=wall) if started is not None else None
        if cutoff is not None and finished is not None and finished < cutoff:
            category, effective = "historical_baseline", "historical_frozen_baseline"
            reason = "Predates the first campaign-bound acceleration scope; historical baseline attribution."
        else:
            category, reason = "unknown", "Training time has no matched profile journal after/beyond the activation boundary."
    return {"unit_id": unit, "session_id": session, "framework": row.get("framework"),
        "condition": row.get("condition"), "run": row.get("run"), "status": row.get("status"),
        "started_at": row.get("started_at"), "known_wall_seconds": wall,
        "native_training_phase_seconds": native_seconds, "timing_partition_valid": _true(row.get("timing_partition_valid")),
        "profile_category": category, "effective_training_profile": effective,
        "requested_profile_ids": profile_ids, "profile_reason": reason,
        "actual_new_training_episodes_in_journals": actual if matched else None,
        "durable_new_training_episodes_in_journals": durable if matched else None,
        "durable_journal_episode_count_is_lower_bound": any(c["durable_episode_count_is_lower_bound"] for c in matched),
        "training_call_ids": [c["call_id"] for c in matched],
        "native_session_ids": [c["native_session_id"] for c in matched],
        "profile_journal_directories": [c["receipt_directory"] for c in matched]}


def _unit_rows(source_units, invocations):
    grouped = defaultdict(list)
    for row in invocations:
        grouped[row["unit_id"]].append(row)
    result = []
    for original in source_units:
        rows = grouped.get(original["unit_id"], [])
        categories = {r["profile_category"] for r in rows}
        profiles = sorted({r["effective_training_profile"] for r in rows if r["effective_training_profile"]})
        if not rows or "unknown" in categories:
            classification, profile = "unknown", None
        elif "mixed" in categories or len(profiles) > 1:
            classification, profile = "mixed", None
        elif profiles:
            profile = profiles[0]
            classification = "historical_baseline" if profile == "historical_frozen_baseline" else "accelerated"
        else:
            classification, profile = "no_new_training", "unchanged_no_new_native_training"
        known = [r["known_wall_seconds"] for r in rows if r["known_wall_seconds"] is not None]
        complete = bool(rows) and len(known) == len(rows) and all(r["timing_partition_valid"] for r in rows)
        homogeneous = classification not in {"mixed", "unknown"}
        original_eligible = _true(original.get("intrinsic_timing_comparable"))
        hardware = _object(original.get("hardware_ids")) or []
        hardware_known = isinstance(hardware, list) and len(hardware) == 1 and hardware[0] not in {"unknown", ""}
        eligible = homogeneous and complete and original_eligible and hardware_known and _true(original.get("procedure_terminal"))
        reason = []
        if not homogeneous:
            reason.append("mixed or unknown execution profile")
        if not complete:
            reason.append("missing or invalid original timing coverage")
        if not original_eligible:
            reason.append("original intrinsic-timing gate is not satisfied")
        if not _true(original.get("procedure_terminal")):
            reason.append("native procedure remains nonterminal")
        if not hardware_known:
            reason.append("one identified measured hardware profile is required")
        result.append({"unit_id": original["unit_id"], "framework": original.get("framework"),
            "condition": original.get("condition"), "run": original.get("run"), "status": original.get("status"),
            "profile_category": classification, "effective_training_profile": profile,
            "observed_effective_profiles": profiles, "known_native_wall_seconds": sum(known) if known else None,
            "observed_invocations": len(rows), "unknown_elapsed_invocations": len(rows) - len(known),
            "original_intrinsic_timing_comparable": original_eligible,
            "profile_homogeneous": homogeneous, "profile_qualified_intrinsic_timing_eligible": eligible,
            "qualification_reason": "; ".join(reason) or None,
            "hardware_ids": hardware,
            "retained_for_actual_resource_cost": True})
    return result


def _summary(units):
    grouped = defaultdict(list)
    for row in units:
        grouped[(row["framework"], row["condition"], row["profile_category"],
                 row["effective_training_profile"] or "unqualified", tuple(sorted(row["hardware_ids"])))].append(row)
    result = []
    for key, rows in sorted(grouped.items()):
        known = [r["known_native_wall_seconds"] for r in rows if r["known_native_wall_seconds"] is not None]
        eligible = [r for r in rows if r["profile_qualified_intrinsic_timing_eligible"]]
        values = [r["known_native_wall_seconds"] for r in eligible]
        hardware = sorted({x for r in eligible for x in r["hardware_ids"]})
        comparable_hardware = bool(eligible) and len(hardware) == 1 and hardware[0] != "unknown"
        result.append({"framework": key[0], "condition": key[1], "profile_category": key[2],
            "effective_training_profile": key[3], "observed_units": len(rows),
            "total_known_resource_wall_seconds": sum(known) if known else None,
            "profile_qualified_intrinsic_units": len(eligible), "eligible_run_ids": [r["run"] for r in eligible],
            "eligible_mean_wall_seconds": statistics.mean(values) if values else None,
            "eligible_median_wall_seconds": statistics.median(values) if values else None,
            "eligible_minimum_wall_seconds": min(values) if values else None,
            "eligible_maximum_wall_seconds": max(values) if values else None,
            "hardware_ids": hardware, "same_measured_hardware": comparable_hardware,
            "observed_hardware_stratum": list(key[4]),
            "inferential_ci_reported": False,
            "cross_profile_speed_ratio_reported": False,
            "interpretation": "descriptive per-profile costs only; mixed/unknown retain resource totals but are excluded from intrinsic timing"})
    return result


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _write_csv(path, rows):
    fields = list(rows[0]) if rows else ["unit_id", "profile_category"]
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})


def supplement(analysis_directory, receipts_root, output_directory):
    """Create an immutable, separate timing supplement; return its receipt."""
    analysis_directory, receipts_root, output_directory = map(lambda p: Path(p).resolve(),
        (analysis_directory, receipts_root, output_directory))
    if output_directory.exists() or any(output_directory == p or output_directory.is_relative_to(p)
                                        for p in (analysis_directory, receipts_root)):
        raise ValueError("Use a new output directory outside original exports and execution journals")
    input_hashes = {}
    marker, manifest, costs, source_units = _verified_export(analysis_directory, input_hashes)
    campaign_id = marker.get("campaign_id") or manifest.get("campaign_id")
    calls, scopes, issues, profiles = _load_journals(receipts_root, marker, input_hashes, campaign_id)
    cutoff = min((_time(s["started_at_utc"]) for s in scopes), default=None)
    native = [r for r in costs if r.get("accounting_scope") == "native_unit"]
    native_keys = [(r.get("unit_id"), r.get("session_id")) for r in native]
    if len(set(native_keys)) != len(native_keys):
        raise ValueError("Duplicate original native invocation identity; resource cost must not be counted twice")
    joined = [_classify_invocation(row, calls, cutoff) for row in native]
    units = _unit_rows(source_units, joined)
    validation = [r for r in costs if r.get("accounting_scope") == "independent_validation"]
    warnings = [
        "Original efficiency tables are unstratified and must not be presented as homogeneous execution-profile evidence.",
        "Use this supplement's profile-qualified fields for native timing interpretation; original outcome metrics remain unchanged.",
        "Historical baseline attribution uses the first campaign-bound acceleration activation and observed invocation timestamps; it is not a fresh audit of historic executable memory.",
        "Mixed/unknown execution profiles retain all known actual resource costs and are excluded from homogeneous intrinsic-timing summaries.",
        "Independent-validation costs remain unstratified by I/O profile and may include original and source_snapshot_cache_v1 loading; no homogeneous validation-efficiency claim is made.",
        "Known worker wall time is not campaign makespan. Missing interrupted elapsed durations remain unknown.",
        "Acceleration journal and orchestration wall times contain child costs and are not added to original native/validation totals.",
        "Profile gates and source-profile evidence are audited as recorded provenance; review does not re-run a production gate or re-verify original commit ancestry.",
    ]
    report = {"schema": VERSION, "status": "complete", "campaign_fingerprint": marker["campaign_fingerprint"],
        "campaign_id_in_original_export": campaign_id,
        "campaign_ids_in_bound_execution_scopes": sorted({s["runner_identity"]["campaign_id"]
            for s in scopes if s["runner_identity"].get("campaign_id")}),
        "original_export_directory": str(analysis_directory), "original_export_marker_sha256": input_hashes[str(analysis_directory / "EXPORT_COMMITTED.json")],
        "original_source_identity_sha256": marker.get("source_identity_sha256"),
        "source_export_efficiency_requires_profile_qualification": True,
        "original_metrics_or_efficiency_files_modified": False,
        "profile_qualified_native_view": True, "independent_validation_profile_qualified": False,
        "validation_io_profile": "unstratified; may include original and source_snapshot_cache_v1",
        "first_observed_acceleration_activation_utc": cutoff.isoformat() if cutoff else None,
        "profile_ids": sorted({s["profile_id"] for s in scopes}),
        "verified_recorded_profile_provenance": profiles,
        "original_export_members_verified": ["analysis_manifest.json", "cost_invocations.csv", "run_metrics.csv"],
        "native_invocation_profile_counts": dict(Counter(r["profile_category"] for r in joined)),
        "native_unit_profile_counts": dict(Counter(r["profile_category"] for r in units)),
        "known_native_worker_wall_seconds": sum(r["known_wall_seconds"] or 0 for r in joined),
        "unknown_native_elapsed_invocations": sum(r["known_wall_seconds"] is None for r in joined),
        "known_independent_validation_worker_wall_seconds": sum(_number(r.get("wall_seconds")) or 0 for r in validation),
        "unknown_validation_elapsed_invocations": sum(_number(r.get("wall_seconds")) is None for r in validation),
        "profile_journal_issues": issues, "warnings": warnings, "input_sha256": input_hashes,
        "journal_calls_outside_selected_export": sum(len(value) for key, value in calls.items() if key not in set(native_keys)),
        "profile_attribution_is_observational_not_causal_speed_measurement": True,
        "supplement_sha256": _hash(Path(__file__).read_bytes()),
        "new_subject_or_validation_executions": 0, "execution_profile_receipts_are_audited_source_data": True}
    for path, expected in input_hashes.items():
        if _hash(Path(path).read_bytes()) != expected:
            raise ValueError("Analysis/journal input changed during qualification: " + path)
    output_directory.mkdir(parents=True, exist_ok=False)
    _write_csv(output_directory / "profile_invocations.csv", joined)
    _write_csv(output_directory / "profile_native_units.csv", units)
    _write_csv(output_directory / "profile_efficiency_summary.csv", _summary(units))
    _write_json(output_directory / "profile_accounting.json", report)
    (output_directory / "READ_BEFORE_USING_EFFICIENCY.txt").write_text("\n\n".join(warnings) + "\n", encoding="utf-8")
    exported = {p.name: _hash(p.read_bytes()) for p in sorted(output_directory.iterdir()) if p.is_file()}
    commitment = {"schema": VERSION, "status": "complete", "campaign_fingerprint": marker["campaign_fingerprint"],
        "original_export_marker_sha256": report["original_export_marker_sha256"], "files": exported,
        "original_outputs_modified": False, "source_export_efficiency_requires_profile_qualification": True}
    _write_json(output_directory / "PROFILE_COSTS_COMMITTED.json", commitment)
    return {"status": "complete", "output_directory": str(output_directory),
        "profile_costs_commit_sha256": _hash((output_directory / "PROFILE_COSTS_COMMITTED.json").read_bytes()),
        "campaign_fingerprint": marker["campaign_fingerprint"],
        "source_export_efficiency_requires_profile_qualification": True}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-directory", required=True)
    parser.add_argument("--receipts-root", required=True)
    parser.add_argument("--output-directory", required=True)
    args = parser.parse_args(argv)
    print(json.dumps(supplement(args.analysis_directory, args.receipts_root, args.output_directory), sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
