"""Read cost evidence without retaining policy trajectories.

The accounting formulas and returned tables follow the frozen cost_accounting
module. Only per-context evidence storage changes: full cost receipts remain
available, while episode timing columns use temporary local files. The existing
verified batch reader still checks every journal checksum and chain.
"""

from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
import struct
import tempfile

from cost_accounting import _label, _payloads, _read, _seconds, _sum
from study_io import digest

SOURCE_COST_SHA256 = "1eccdeede5af72b0cea1f1a77cc92010a275a7dae642d06d1c0272892120b7f9"

_TIMER_FIELDS = ("inference_seconds", "environment_seconds", "tester_intervention_seconds",
                 "oracle_seconds", "independent_trace_validation_seconds")
_TIMER_RECORD = struct.Struct("<5d")


class _SessionEvidence:
    """Retain output receipts and scalar episode timings, without trajectories."""

    def __init__(self, files, work_dir=None):
        self.cost_events = []
        self.episode_count = 0
        self.elapsed_max = 0.0
        self._has_event = False
        self.all_trace_timers_present = True
        self._timers = files.enter_context(tempfile.TemporaryFile(mode="w+b", dir=work_dir))

    def add(self, event):
        elapsed = event.get("invocation_elapsed_seconds", 0.0)
        self.elapsed_max = max(self.elapsed_max, elapsed) if self._has_event else elapsed
        self._has_event = True
        if event.get("record_type") == "cost":
            self.cost_events.append(event)
        elif event.get("record_type") == "episode":
            self.episode_count += 1
            self.all_trace_timers_present &= "independent_trace_validation_seconds" in event
            self._timers.write(_TIMER_RECORD.pack(
                *(float(event.get(field) or 0.0) for field in _TIMER_FIELDS)))

    def timer_sum(self, field):
        """Use the same ordered built-in sum as the frozen implementation."""
        column = _TIMER_FIELDS.index(field)
        self._timers.seek(0)

        def values():
            while block := self._timers.read(_TIMER_RECORD.size * 2048):
                for row in _TIMER_RECORD.iter_unpack(block):
                    yield row[column]

        return sum(values())


def cost_tables(project, study_id, progress=None, work_dir=None):
    """Return normalized cost tables for an existing manifest, without reruns.

The returned dict contains lists of JSON/CSV-compatible dictionaries. Only
``cost_invocations.measured_wall_seconds`` is additive across invocations.
Every other duration identifies its containing interval or artifact scope.
"""
    project = Path(project)
    root = project / "results/taxi/dynaq" / str(study_id)
    manifest = _read(root / "manifest.json")
    if digest(manifest["definition"]) != manifest["fingerprint"]:
        raise ValueError("Campaign manifest checksum mismatch")
    invocations, components, uses, gaps = [], [], [], []
    sessions, context_rows = {}, defaultdict(list)
    folders = sorted(root.rglob("invocations"))
    for context_index, folder in enumerate(folders, 1):
        with ExitStack() as files:
            directory = folder.parent
            if progress is not None:
                progress(f"Cost context {context_index}/{len(folders)}: {directory.relative_to(root)}")
            starts = {p.name.removesuffix(".started.json"): _read(p) for p in folder.glob("*.started.json")}
            finishes = {p.name.removesuffix(".finished.json"): _read(p) for p in folder.glob("*.finished.json")}
            events_by_session = defaultdict(lambda: _SessionEvidence(files, work_dir))
            planning_by_session = defaultdict(lambda: defaultdict(float))
            journal = directory / ("planning" if (directory / "planning").exists() else "records")
            for batch_index, payload in enumerate(_payloads(journal), 1):
                session = payload["session_id"]
                if journal.name == "planning":
                    for event in payload["events"]:
                        for field in ("planning_seconds", "planning_cpu_seconds", "diagnostic_seconds", "diagnostic_cpu_seconds"):
                            planning_by_session[session][field] += _seconds(event.get(field)) or 0.0
                    planning_by_session[session]["committed_updates"] += len(payload["events"])
                else:
                    for event in payload["events"]:
                        events_by_session[session].add(event)
                if progress is not None and batch_index % 100 == 0:
                    episodes_read = sum(item.episode_count for item in events_by_session.values())
                    progress(f"Cost context {context_index}/{len(folders)}: "
                             f"{batch_index} verified batches, {episodes_read} policy episodes")
            for session in sorted(set(starts) | set(finishes) | set(events_by_session) | set(planning_by_session)):
                start, finish = starts.get(session), finishes.get(session)
                identity = (finish or start or {}).get("identity")
                if identity is None:
                    raise ValueError(f"Committed cost evidence has no invocation identity: {directory}/{session}")
                label = _label(directory, root, identity, study_id)
                evidence = events_by_session[session]
                cost_events = evidence.cost_events
                hardware = (finish or {}).get("hardware_id") or (start or {}).get("runtime", {}).get("hardware_id")
                row = {**label, "session_id": session, "hardware_id": hardware,
                       "started_at": (start or {}).get("started_at"), "finished_at": (finish or {}).get("finished_at"),
                       "status": (finish or {}).get("status", "unfinished_no_finish_record"),
                       "has_start_record": start is not None, "has_finish_record": finish is not None,
                       "measured_wall_seconds": _seconds((finish or {}).get("wall_seconds")),
                       "measured_cpu_seconds": _seconds((finish or {}).get("cpu_seconds")),
                       "new_policy_executions": (finish or {}).get("new_executions", evidence.episode_count),
                       "committed_policy_executions": evidence.episode_count,
                       "lost_unrecorded_wall_time_possible": finish is None,
                       "physical_wall_interval_additive": True,
                       "recorded_elapsed_lower_bound_seconds": evidence.elapsed_max}
                sessions[session] = row
                wall = row["measured_wall_seconds"]
                independent = sum(event["wall_seconds"] for event in cost_events
                                  if event["category"] == "independent_alarm_validation")
                row["independent_alarm_validation_seconds"] = independent
                row["named_component_seconds_additive"] = False
                if journal.name == "planning":
                    recorded = planning_by_session[session]
                    row.update({"execution_seconds": 0.0, "training_call_seconds": 0.0,
                                "planning_backup_seconds": recorded["planning_seconds"],
                                "planning_diagnostic_seconds": recorded["diagnostic_seconds"],
                                "committed_planning_updates": int(recorded["committed_updates"]),
                                "context_persistence_seconds": _seconds((finish or {}).get("persistence_seconds")),
                                "context_recovery_seconds": None,
                                "recovery_only": bool(finish is not None and
                                    finish.get("committed_after", 0) == finish.get("committed_before", 0)),
                                "partition_description": "planning, diagnostics, checkpoint persistence, remaining setup/recovery"})
                    measured = recorded["planning_seconds"] + recorded["diagnostic_seconds"] + (row["context_persistence_seconds"] or 0.0)
                    remainder = None if wall is None else wall - measured
                    row["planning_setup_and_recovery_seconds"] = max(0.0, remainder) if remainder is not None else None
                    row["native_algorithm_and_recording_overhead_seconds"] = None
                else:
                    row.update({"execution_seconds": _seconds((finish or {}).get("execution_seconds")),
                                "training_call_seconds": _seconds((finish or {}).get("training_seconds")),
                                "context_persistence_seconds": _seconds((finish or {}).get("persistence_seconds")),
                                "context_recovery_seconds": _seconds((finish or {}).get("recovery_seconds")),
                                "recovery_only": row["status"] == "skipped",
                                "partition_description": "execution, training calls, persistence, recovery, independent alarm validation, remaining native overhead"})
                    measured = sum(row[field] or 0.0 for field in ("execution_seconds", "training_call_seconds",
                        "context_persistence_seconds", "context_recovery_seconds", "independent_alarm_validation_seconds"))
                    remainder = None if wall is None else wall - measured
                    row["native_algorithm_and_recording_overhead_seconds"] = max(0.0, remainder) if remainder is not None else None
                    for field in ("inference_seconds", "environment_seconds", "tester_intervention_seconds", "oracle_seconds"):
                        row["execution_" + field] = evidence.timer_sum(field)
                    trace_field = "independent_trace_validation_seconds"
                    trace_validation = (evidence.timer_sum(trace_field) if evidence.episode_count and
                        evidence.all_trace_timers_present else
                        0.0 if row["execution_seconds"] == 0 else None)
                    row["execution_independent_trace_validation_seconds"] = trace_validation
                    row["independent_trace_validation_measurement_available"] = trace_validation is not None
                    row["native_execution_without_independent_trace_seconds"] = (
                        row["execution_seconds"] - trace_validation
                        if row["execution_seconds"] is not None and trace_validation is not None else None)
                    row["native_wall_without_independent_validation_seconds"] = (
                        wall - independent - trace_validation if wall is not None and trace_validation is not None else None)
                    row["execution_component_timers_additive_to_wall"] = False
                    training_events = [event for event in cost_events if event["category"] == "training"]
                    observed_training = _sum(training_events, "wall_seconds")
                    row["unattributed_training_call_seconds"] = (max(0.0, row["training_call_seconds"] - observed_training)
                        if row["training_call_seconds"] is not None else None)
                tolerance = max(1e-9, (wall or 0.0) * 1e-6)
                row["partition_consistent"] = remainder is not None and remainder >= -tolerance
                row["recorded_partition_excess_seconds"] = max(0.0, -remainder) if remainder is not None else None
                if remainder is not None and remainder < -tolerance:
                    row["native_algorithm_and_recording_overhead_seconds"] = None
                    row["planning_setup_and_recovery_seconds"] = None
                    gaps.append({**label, "session_id": session, "issue": "nested_or_inconsistent_partition_timers",
                                 "unknown_wall_seconds": None, "details": "Component sums exceed the measured parent interval; no residual is invented."})
                if finish is None:
                    gaps.append({**label, "session_id": session, "issue": "started_without_finished_invocation",
                                 "unknown_wall_seconds": None, "details": "Committed evidence survives, but elapsed time after its last timestamp is unknown."})
                if (row.get("unattributed_training_call_seconds") or 0.0) > tolerance:
                    gaps.append({**label, "session_id": session, "issue": "training_call_cost_has_no_new_artifact_receipt",
                                 "unknown_wall_seconds": row["unattributed_training_call_seconds"],
                                 "details": "The parent invocation measured this time; artifact attribution is unavailable, possibly after resumed reuse of an already-recorded cost key."})
                for event in cost_events:
                    component = {**label, "session_id": session, "hardware_id": hardware,
                        "key": event["key"], "category": event["category"], "wall_seconds": event["wall_seconds"],
                        "cpu_seconds": event.get("cpu_seconds"), "details": event.get("details", {}),
                        "contained_in_invocation_wall": True, "add_to_invocation_wall": False,
                        "known_disjoint_from_execution": event["category"] == "independent_alarm_validation"}
                    components.append(component)
                    if event["category"] == "training":
                        detail = event["details"]
                        uses.append({**label, "session_id": session, "hardware_id": hardware,
                            "training_id": detail["training_id"], "recorded_at": event.get("recorded_at"),
                            "training_directory": detail["directory"], "request_key": event["key"],
                            "actual_call_wall_seconds": event["wall_seconds"], "actual_call_cpu_seconds": event.get("cpu_seconds"),
                            "new_episodes": detail["new_episodes"], "requested_episodes": detail["episodes"],
                            "reused_completed_artifact": bool(detail["reused_completed_artifact"]),
                            "add_to_invocation_wall": False})
                invocations.append(row)
                context_rows[str(directory)].append(row)

    # One row per artifact, counting actual saved training episodes once.
    artifact_rows = []
    by_training = defaultdict(list)
    for use in uses:
        by_training[use["training_id"]].append(use)
    training_directories = sorted(path for path in
        (project / "agents/dynaq/taxi/complete_training").glob("*") if path.is_dir())
    for artifact_index, directory in enumerate(training_directories, 1):
        identifier = directory.name
        if progress is not None:
            progress(f"Training costs {artifact_index}/{len(training_directories)}: {identifier}")
        episode_count = planning_updates = current_episodes = 0
        lifetime_wall = lifetime_cpu = current_wall = current_cpu = 0.0
        known_sessions, hardware_ids = set(), set()
        complete, definition = False, None
        for batch_index, payload in enumerate(_payloads(directory / "journal"), 1):
            definition = payload["identity"]["definition"]
            complete = payload["complete"]
            session = payload["session_id"]
            known_sessions.add(session)
            hardware_ids.add(payload["hardware_id"])
            for event in payload["events"]:
                episode_count += 1
                planning_updates += int(event.get("planning_updates", 0))
                seconds, cpu_seconds = _seconds(event.get("training_seconds")) or 0.0, _seconds(event.get("training_cpu_seconds")) or 0.0
                lifetime_wall += seconds
                lifetime_cpu += cpu_seconds
                if session in sessions:
                    current_episodes += 1
                    current_wall += seconds
                    current_cpu += cpu_seconds
            if progress is not None and batch_index % 100 == 0:
                progress(f"Training costs {artifact_index}/{len(training_directories)}: "
                         f"{batch_index} verified batches, {episode_count} saved training episodes")
        consumers = sorted(by_training[identifier], key=lambda row: (row["recorded_at"] or "", row["session_id"], row["request_key"]))
        if not consumers and not known_sessions.intersection(sessions):
            continue
        for index, use in enumerate(consumers):
            use["first_observed_consumer_in_this_study"] = index == 0
            use["use_kind"] = "new_training" if use["new_episodes"] else "completed_artifact_reuse" if use["reused_completed_artifact"] else "resumed_artifact_access"
        artifact_rows.append({"study_id": study_id, "training_id": identifier,
            "training_directory": str(directory), "complete": complete,
            "configured_episodes": (definition or {}).get("config", {}).get("episodes"),
            "unique_saved_episodes": episode_count, "unique_saved_planning_updates": planning_updates,
            "unique_training_episode_seconds_lifetime": lifetime_wall,
            "unique_training_episode_cpu_seconds_lifetime": lifetime_cpu,
            "unique_training_episodes_this_study": current_episodes,
            "unique_training_episode_seconds_this_study": current_wall,
            "unique_training_episode_cpu_seconds_this_study": current_cpu,
            "preexisting_training_episodes": episode_count - current_episodes,
            "observed_consumer_calls": len(consumers),
            "observed_producing_calls": sum(use["new_episodes"] > 0 for use in consumers),
            "observed_completed_reuse_calls": sum(use["reused_completed_artifact"] for use in consumers),
            "actual_training_call_seconds_recorded_this_study": _sum(consumers, "actual_call_wall_seconds"),
            "new_episodes_with_call_receipts": sum(use["new_episodes"] for use in consumers),
            "training_episodes_without_call_receipt": max(0, current_episodes - sum(use["new_episodes"] for use in consumers)),
            "hardware_ids": sorted(hardware_ids), "training_sessions": sorted(known_sessions),
            "first_observed_consumer": consumers[0]["context_directory"] if consumers else None,
            "add_to_invocation_wall": False,
            "interpretation": "Unique episode timers are nested within measured training calls; historical training is not charged to every consumer."})

    assays = []
    for directory, rows in sorted(context_rows.items()):
        active = [row for row in rows if not row["recovery_only"]]
        measured = [row for row in active if row["has_finish_record"]]
        hardware = sorted({row["hardware_id"] for row in active if row["hardware_id"]})
        uninterrupted = (len(active) == 1 and active[0]["status"] == "complete" and
                         active[0]["has_start_record"] and active[0]["partition_consistent"])
        label = {key: rows[0][key] for key in ("study_id", "task", "agent", "cost_scope", "framework", "condition", "run", "context_directory")}
        result = {**label, "invocations": len(rows), "active_invocations": len(active),
            "recovery_only_invocations": sum(row["recovery_only"] for row in rows),
            "unfinished_invocations": sum(not row["has_finish_record"] for row in rows),
            "interrupted_or_error_invocations": sum(row["status"] not in {"complete", "skipped"} for row in rows),
            "measured_active_wall_seconds": _sum(measured, "measured_wall_seconds"),
            "measured_recovery_only_wall_seconds": _sum([row for row in rows if row["recovery_only"]], "measured_wall_seconds"),
            "measured_all_invocation_wall_seconds": _sum(rows, "measured_wall_seconds"),
            "hardware_ids": hardware, "single_known_hardware": len(hardware) == 1 and all(row["hardware_id"] for row in active),
            "uninterrupted_active_invocation": uninterrupted,
            "comparable_timing_observation": uninterrupted and len(hardware) == 1,
            "comparison_requires_same_hardware_id": True,
            "lost_wall_time_unknown": any(row["lost_unrecorded_wall_time_possible"] for row in rows),
            "physical_totals_count_shared_training_at_actual_producer_only": True}
        for field in ("execution_seconds", "training_call_seconds", "context_persistence_seconds", "context_recovery_seconds",
                      "independent_alarm_validation_seconds", "native_algorithm_and_recording_overhead_seconds",
                      "planning_backup_seconds", "planning_diagnostic_seconds"):
            result[field] = _sum(measured, field)
        for field in ("execution_independent_trace_validation_seconds", "native_execution_without_independent_trace_seconds",
                      "native_wall_without_independent_validation_seconds"):
            result[field] = _sum(measured, field) if measured and all(row.get(field) is not None for row in measured) else None
        result["comparable_validation_adjusted_timing_observation"] = (
            result["comparable_timing_observation"] and result["native_wall_without_independent_validation_seconds"] is not None)
        if any(row.get("native_algorithm_and_recording_overhead_seconds") is None for row in measured):
            result["native_algorithm_and_recording_overhead_seconds"] = None
        assays.append(result)

    totals = []
    grouped = defaultdict(list)
    for row in invocations:
        grouped[(row["cost_scope"], row["hardware_id"])].append(row)
    for (scope, hardware), rows in sorted(grouped.items(), key=lambda pair: str(pair[0])):
        totals.append({"study_id": study_id, "cost_scope": scope, "hardware_id": hardware,
            "invocations": len(rows), "closed_invocations": sum(row["has_finish_record"] for row in rows),
            "unfinished_invocations": sum(not row["has_finish_record"] for row in rows),
            "measured_wall_seconds": _sum(rows, "measured_wall_seconds"),
            "measured_cpu_seconds": _sum(rows, "measured_cpu_seconds"),
            "measured_recovery_only_wall_seconds": _sum([row for row in rows if row["recovery_only"]], "measured_wall_seconds"),
            "is_complete_end_to_end_wall_measurement": False,
            "interpretation": "Sum of recorded non-overlapping invocation intervals only; external setup and missing intervals are excluded."})
    for path in sorted((root / "conditions").glob("block_*/observed_model_validation.json")):
        check = _read(path)
        components.append({"study_id": study_id, "task": "taxi", "agent": "dynaq",
            "cost_scope": "independent_model_validation", "framework": "ConditionPreparation",
            "run": int(path.parent.name.removeprefix("block_")), "condition": "source_learned_model",
            "key": str(path), "category": "independent_source_model_validation",
            "wall_seconds": check.get("validation_seconds"), "cpu_seconds": check.get("validation_cpu_seconds"),
            "contained_in_invocation_wall": False, "add_to_invocation_wall": False,
            "measurement_scope": "latest saved validation only; repeated earlier validations may have been overwritten"})
    for name, explanation in (
        ("external_setup_and_analysis", "Package installation, file copying, notebook idle time and analysis commands have no encompassing wall timer here."),
        ("condition_preparation_outside_planning", "Site/schedule construction, state exports and catalogue assembly outside measured planning/census calls are not separately timed."),
        ("training_call_subcomponents", "Training-call wall includes learner recovery and checkpoint I/O; unique episode timers isolate learning work but do not identify every remaining training subcomponent.")):
        gaps.append({"study_id": study_id, "cost_scope": "study_measurement_boundary", "issue": name,
                     "unknown_wall_seconds": None, "details": explanation})
    return {"cost_invocations": invocations, "cost_assays": assays, "cost_components": components,
            "training_artifact_costs": artifact_rows, "training_uses": uses,
            "cost_scope_totals": totals, "cost_measurement_gaps": gaps}
