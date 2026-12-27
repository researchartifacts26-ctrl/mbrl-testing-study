"""Read and reduce Taxi journals one verified batch at a time.

The metric definitions and row schema mirror the frozen analysis module. Raw
trajectories are released after each batch; only small counters and sets remain.
"""

from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path

import analysis as original
from study_io import digest


class JournalStream:
    """Read-only snapshot of a journal; final metadata follows full iteration."""

    def __init__(self, directory, identity):
        self.directory = Path(directory)
        self.identity = identity
        self.paths = sorted(self.directory.glob("batch_*.json.gz"))
        self.previous_hash = None
        self.next_index = 0
        self.last_state = None
        self.complete = False
        self.verified = False
        self.hashes = []
        self.chain = []
        self.file_hashes = {}

    def iter_batches(self):
        previous_hash, next_index, complete = None, 0, False
        self.previous_hash, self.next_index, self.last_state = None, 0, None
        self.complete = False
        self.verified = False
        hashes, chain = [], []
        for expected_batch, path in enumerate(self.paths):
            try:
                raw = path.read_bytes()
                compressed_hash = hashlib.sha256(raw).hexdigest()
                envelope = json.loads(gzip.decompress(raw))
                del raw
            except Exception as exc:
                raise ValueError(f"Damaged committed batch; preserve it for recovery: {path}") from exc
            payload = envelope["payload"]
            if payload.get("schema_version") != 1:
                raise ValueError(f"Unsupported batch schema: {path}")
            actual_hash = digest(payload)
            if envelope["sha256"] != actual_hash:
                raise ValueError(f"Batch checksum mismatch: {path}")
            if payload["identity"] != self.identity or payload["batch_index"] != expected_batch:
                raise ValueError(f"Foreign, duplicate, or missing batch: {path}")
            if payload["previous_hash"] != previous_hash or payload["start_index"] != next_index:
                raise ValueError(f"Broken checkpoint chain: {path}")
            for offset, event in enumerate(payload["events"]):
                if event["execution_index"] != next_index + offset:
                    raise ValueError(f"Noncontiguous event index: {path}")
            if complete:
                raise ValueError("Records were appended after native completion")
            next_index += len(payload["events"])
            if payload["end_index"] != next_index:
                raise ValueError(f"Wrong checkpoint boundary: {path}")
            existing_hash = self.file_hashes.get(str(path))
            if existing_hash is not None and existing_hash != compressed_hash:
                raise ValueError(f"Committed batch changed during analysis: {path}")
            self.file_hashes[str(path)] = compressed_hash
            previous_hash = actual_hash
            complete = payload["complete"]
            hashes.append(actual_hash)
            chain.append((next_index, actual_hash))
            self.previous_hash = previous_hash
            self.next_index = next_index
            self.last_state = payload["method_state"]
            self.complete = complete
            self.hashes, self.chain = hashes, chain
            yield payload
            del envelope, payload
        self.verified = True

    def events(self):
        for payload in self.iter_batches():
            yield from payload["events"]
            del payload


def read_unit_stream(directory, expected_identity):
    directory = Path(directory)
    subject_path = directory / "subject.json"
    if not subject_path.exists():
        return None
    subject = json.loads(subject_path.read_text())
    if subject["fingerprint"] != digest(subject["definition"]):
        raise ValueError(f"Subject identity checksum mismatch: {directory}")
    if subject["definition"]["identity"] != expected_identity:
        raise ValueError("Unexpected subject identity in run directory")
    invocations, missing_finishes = [], []
    # Preserve the frozen reader's invocation order for identical sums/output.
    for start in (directory / "invocations").glob("*.started.json"):
        finish = start.with_name(start.name.replace(".started.json", ".finished.json"))
        if not finish.exists():
            missing_finishes.append(start.name)
        else:
            result = json.loads(finish.read_text())
            if result["status"] != "skipped":
                invocations.append(result)
    return {"subject": subject["definition"],
            "journal": JournalStream(directory / "records", expected_identity),
            "invocations": invocations, "uncaptured_invocations": missing_finishes}


class RunningSum:
    """Compensated real summation used by modern Python's built-in sum."""

    def __init__(self):
        self.high = 0.0
        self.low = 0.0

    def add(self, value):
        total = self.high + value
        if abs(self.high) >= abs(value):
            self.low += (self.high - total) + value
        else:
            self.low += (value - total) + self.high
        self.high = total

    def value(self):
        return self.high + self.low if self.low and math.isfinite(self.low) else self.high


def derive_unit_stream(unit, data, emit, on_record=None, require_policy_origin=False):
    """Emit episode/curve/alarm rows; return (metric, four diversity rows).

    emit(kind, row) must consume or persist each row without retaining raw
    trajectories. on_record is optional for additional one-pass reductions.
    """
    base = original.base_row(unit)
    primary_q = data["subject"]["primary_q_sha256"]
    episodes = common_count = failure_count = decisions = alarms = inconclusive = 0
    environment_transitions = subject_actions = all_actions = setup_actions = 0
    policies, failed_starts, initial = set(), set(), set()
    visited, policy_visited, policy_nonterminal, state_actions = set(), set(), set(), set()
    all_states_seen, types_seen = set(), set()
    type_counts, signature_counts = Counter(), Counter()
    first_failure_index = first_failure_wall = None
    trace_validation_measured = True
    sums = {key: RunningSum() for key in (
        "independent_validation", "trace_validation", "subject_inference",
        "all_inference", "environment", "oracle", "tester_intervention")}

    for record in data["journal"].events():
        if on_record is not None:
            on_record(record)
        kind = record["record_type"]
        if kind == "cost":
            if record["category"] == "independent_alarm_validation":
                sums["independent_validation"].add(record["wall_seconds"])
            continue
        if kind == "decision":
            decisions += 1
            truth, alarm = record.get("truth"), record["native_alarm"]
            alarms += alarm is True
            inconclusive += alarm is None
            boolean_truth = type(truth) is bool
            confusion = (("T" if truth == alarm else "F") + ("P" if alarm else "N")
                         if boolean_truth and type(alarm) is bool else None)
            emit("alarm", {**base, **record, "independent_truth_available": boolean_truth,
                           "confusion_class": confusion,
                           "false_positive_denominator_member": boolean_truth and truth is False and type(alarm) is bool,
                           "false_negative_denominator_member": boolean_truth and truth is True and type(alarm) is bool})
            continue
        if kind != "episode":
            continue
        if require_policy_origin and record.get("policy_origin") not in {
                "primary_subject", "reference_policy", "derived_trained_policy"}:
            raise ValueError("A current-schema execution is missing its policy-origin identity")
        episodes += 1
        policies.add(record["q_sha256"])
        environment_transitions += record["steps"]
        setup_actions += record["setup_steps"]
        same_subject = original.primary_policy_record(record, primary_q)
        is_common = original.common_episode(record, primary_q)
        outcome = record["outcome"]
        trace_validation_measured &= "independent_trace_validation_seconds" in record
        sums["trace_validation"].add(record.get("independent_trace_validation_seconds", 0.0))
        sums["all_inference"].add(record["inference_seconds"])
        sums["environment"].add(record["environment_seconds"])
        sums["oracle"].add(record["oracle_seconds"])
        sums["tester_intervention"].add(record.get("tester_intervention_seconds", 0))
        if same_subject:
            sums["subject_inference"].add(record["inference_seconds"])
            visited.add(record["start_state"])
            all_states_seen.add(record["start_state"])
        for step in record["trajectory"]:
            all_actions += step["actor"] == "policy"
            if same_subject:
                subject_actions += step["actor"] == "policy"
                visited.add(step["next_state"])
                all_states_seen.update((step["state"], step["next_state"]))
                if (step["phase"] == "policy" and step["actor"] == "policy"
                        and not record["role"].startswith("auxiliary")):
                    policy_visited.update((step["state"], step["next_state"]))
                    policy_nonterminal.add(step["state"])
                    state_actions.add((step["state"], step["selected_action"]))
        if is_common:
            common_count += 1
            failure_count += outcome["failure"]
            initial.add(record["start_state"])
            type_counts.update(set(outcome["failure_types"]))
            if outcome["failure"]:
                failed_starts.add(record["start_state"])
                types_seen.update(outcome["failure_types"])
                signature_counts["+".join(sorted(outcome["failure_types"]))] += 1
                if first_failure_index is None:
                    first_failure_index = episodes
                    first_failure_wall = record["invocation_elapsed_seconds"]
        emit("curve", {**base, "charged_execution": episodes, "common_subject_episodes": common_count,
                       "initial_configurations_seen": len(initial), "initial_coverage_300": len(initial) / 300,
                       "visited_states_seen": len(policy_visited), "visited_coverage_500": len(policy_visited) / 500,
                       "reachable_coverage_404": len(policy_visited) / 404,
                       "nonterminal_coverage_400": len(policy_nonterminal) / 400,
                       "all_interaction_coverage_500": len(all_states_seen) / 500,
                       "distinct_failing_starts": len(failed_starts), "failure_types_seen": len(types_seen)})
        emit("episode", {**base, "episode_id": record["episode_id"], "record_key": record["key"],
                         "role": record["role"], "q_sha256": record["q_sha256"],
                         "policy_origin": record.get("policy_origin", "unrecorded_legacy_origin"),
                         "primary_subject": same_subject,
                         "common_endpoint_eligible": is_common, "start_state": record["start_state"],
                         "end_state": record["end_state"], "return": record["return"],
                         "steps": record["steps"], "setup_steps": record["setup_steps"],
                         "policy_steps": record["policy_steps"], "task_failure": outcome["failure"],
                         "failure_types": outcome["failure_types"],
                         "failure_signature": "+".join(sorted(outcome["failure_types"])),
                         "exclusive_failure_type": original.exclusive_type(outcome["failure_types"])
                              if outcome["failure"] else None,
                         "metadata": record["metadata"], "attack": record["attack"],
                         "environment_settings": record["environment"], "seed": record["environment_seed"],
                         "execution_seconds": record["execution_seconds"],
                         "inference_seconds": record["inference_seconds"],
                         "independent_trace_validation_seconds": record.get("independent_trace_validation_seconds"),
                         "source_directory": str(data["journal"].directory)})

    invocations = data["invocations"]
    wall = sum(r["wall_seconds"] for r in invocations)
    elapsed = sum(r["execution_seconds"] for r in invocations)
    training = sum(r["training_seconds"] for r in invocations)
    persistence = sum(r["persistence_seconds"] for r in invocations)
    recovery = sum(r["recovery_seconds"] for r in invocations)
    overhead_with_validation = sum(r["other_framework_seconds"] for r in invocations)
    independent_validation = sums["independent_validation"].value()
    trace_validation = sums["trace_validation"].value()
    tolerance = max(1e-9, wall * 1e-6)
    residual = overhead_with_validation - independent_validation
    partition_consistent = residual >= -tolerance and all(
        r["wall_seconds"] - r["execution_seconds"] - r["training_seconds"] -
        r["persistence_seconds"] - r["recovery_seconds"] >= -max(1e-9, r["wall_seconds"] * 1e-6)
        for r in invocations)
    overhead = max(0.0, residual) if partition_consistent and not data["uncaptured_invocations"] else None
    adjusted_wall = wall - independent_validation - trace_validation
    adjusted_available = (trace_validation_measured and partition_consistent
                          and adjusted_wall >= -tolerance and not data["uncaptured_invocations"])
    continuous = (len(invocations) == 1 and partition_consistent and invocations[0]["status"] == "complete"
                  and not data["uncaptured_invocations"] and invocations[0].get("recovered_records", 0) == 0)
    metric = {**base, "complete": data["journal"].complete,
              "comparison_group": "initial_state_search" if unit["framework"] in original.COMPARABLE else "native_assay",
              "primary_eligible": unit["framework"] in original.COMPARABLE,
              "primary_q_sha256": primary_q, "distinct_evaluated_policies": len(policies),
              "actual_executions": episodes, "environment_transitions": environment_transitions,
              "subject_policy_actions": subject_actions, "all_evaluated_policy_actions": all_actions,
              "setup_actions": setup_actions, "common_subject_episodes": common_count,
              "common_task_failures": int(failure_count),
              "failure_rate": failure_count / common_count if common_count else None,
              "distinct_failing_starts": len(failed_starts) if common_count else None,
              "failure_type_count": len(type_counts) if common_count else None,
              "failure_types": sorted(type_counts), "failure_signatures": dict(signature_counts),
              "initial_configuration_coverage_300": len(initial) / 300,
              "visited_state_coverage_500": len(policy_visited) / 500,
              "reachable_state_coverage_404": len(policy_visited) / 404,
              "nonterminal_state_coverage_400": len(policy_nonterminal) / 400,
              "state_action_coverage_2400": len(state_actions) / 2400,
              "auxiliary_inclusive_state_coverage_500": len(visited) / 500,
              "native_decisions": decisions, "native_alarms": alarms, "native_inconclusive": inconclusive,
              "wall_seconds": wall, "execution_seconds": elapsed, "training_seconds": training,
              "framework_overhead_seconds": overhead, "persistence_seconds": persistence,
              "independent_alarm_validation_seconds": independent_validation,
              "independent_trace_validation_seconds": trace_validation if trace_validation_measured else None,
              "native_wall_without_independent_validation_seconds": max(0.0, adjusted_wall) if adjusted_available else None,
              "timing_partition_consistent": partition_consistent,
              "tester_and_validation_residual_seconds": overhead_with_validation,
              "recovery_seconds": recovery, "cpu_seconds": sum(r["cpu_seconds"] for r in invocations),
              "subject_inference_seconds": sums["subject_inference"].value(),
              "all_policy_inference_seconds": sums["all_inference"].value(),
              "environment_seconds": sums["environment"].value(),
              "oracle_seconds": sums["oracle"].value(),
              "tester_intervention_seconds": sums["tester_intervention"].value(),
              "charged_executions_per_wall_second": episodes / wall if wall else None,
              "wall_seconds_per_common_failure": wall / failure_count if failure_count else None,
              "first_failure_execution_index": first_failure_index,
              "first_failure_wall_seconds": first_failure_wall if first_failure_index is not None and continuous else None,
              "first_failure_censored": first_failure_index is None,
              "censoring_execution_count": episodes, "censoring_wall_seconds": wall if continuous else None,
              "timing_complete": not data["uncaptured_invocations"], "timing_comparable": continuous,
              "hardware_ids": sorted({r["hardware_id"] for r in invocations}),
              "uncaptured_invocations": data["uncaptured_invocations"],
              "zero_failures_not_equivalence": bool(common_count and failure_count == 0)}
    diversity = [{**base, "failure_type": label, "failure_episodes": type_counts[label],
                  "eligible_episodes": common_count, "all_failed_episodes": int(failure_count),
                  "prevalence_over_episodes": type_counts[label] / common_count if common_count else None,
                  "prevalence_over_failures": type_counts[label] / failure_count if failure_count else None,
                  "multi_label": True, "exclusive_signature_counts": dict(signature_counts)}
                 for label in original.FAILURE_TYPES]
    return metric, diversity
