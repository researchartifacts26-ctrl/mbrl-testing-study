"""Incremental, saved-evidence-only reporting for the prospective Crafter profile.

No model/environment imports, trace reads, resets or training occur here. Journal
commits remain authoritative. Each owner writes its own run directory; a single
coordinator can combine the small summaries without replaying experiments.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import io
import json
import math
from pathlib import Path
import statistics
import time

from .config import FRAMEWORKS, paths, scientific_config
from .util import EvidenceError, atomic_bytes, digest, now, read_json, write_json


SCHEMA = "crafter_online_saved_evidence_v2"
COMPLETE = {"completed", "budget_exhausted"}


def number(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def ratio(a, b):
    return a / b if b else None


def labels(value):
    return sorted({str(x) for x in value}) if isinstance(value, (list, tuple, set)) else []


def _csv(path, rows, columns):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v, ensure_ascii=False, sort_keys=True, allow_nan=False)
                         if isinstance(v, (dict, list, tuple)) else v for k, v in row.items()})
    atomic_bytes(path, stream.getvalue().encode("utf-8-sig"))


EPISODE_COLUMNS = [
    "episode_id", "case_id", "physical_execution_index", "framework", "condition",
    "experiment_condition", "tester_rep", "stage", "role", "output_role", "model_id",
    "common_eligible", "oracle_eligible", "failure", "failure_types", "diagnostic_types",
    "outcome_types", "symptom_types", "execution_issue_types", "death_cause",
    "causal_claim", "precursor_counts", "policy_progress", "horizon_outcomes",
    "distinct_achievements", "named_new_achievements", "policy_return", "policy_length",
    "physical_steps", "prefix_steps", "death", "truncated", "setup_target_reached",
    "execution_seconds", "activation", "world_seed", "agent_seed", "initial_state_fingerprint",
    "action_sequence_hash", "trace_path", "trace_sha256", "ineligible_reason", "evidence_schema",
    "failure_evidence_status", "failure_evidence_reason", "health_loss_events_by_phase",
]
DECISION_COLUMNS = ["decision_id", "claim", "unit", "unit_id", "native_variant", "status",
                    "native_alarm", "evidence_episode_ids", "linked_physical_execution_index_max",
                    "p_value", "statistic", "threshold", "effect_size", "reason",
                    "population_verdict_id", "truth", "truth_reason", "independent_truth", "native_detail"]
CURVE_COLUMNS = ["episode_id", "physical_execution_index", "completed_records",
                 "observed_completed_physical_steps", "observed_execution_call_seconds",
                 "common_eligible_episodes", "common_task_failures", "distinct_failing_cases",
                 "observed_primary_failure_type_count", "observed_outcome_type_count",
                 "observed_symptom_type_count"]


def compact_episode(row):
    """Keep interpretation dimensions separate; unavailable remains null."""
    evidence = row.get("failure_evidence") or {}
    case = row.get("case") or {}
    role = row.get("output_role", "tested_subject")
    common = bool(row.get("common_endpoint_eligible") and row.get("oracle_eligible")
                  and isinstance(row.get("failure"), bool) and role == "tested_subject"
                  and not case.get("setup_only") and not case.get("native_monitor"))
    physical = number((row.get("cost") or {}).get("environment_steps", row.get("length")))
    named = row.get("newly_unlocked_achievements")
    if not isinstance(named, dict):
        named = (row.get("raw_oracle_evidence") or {}).get("achievements")
    named = named if isinstance(named, dict) else {}
    result = {k: row.get(k) for k in EPISODE_COLUMNS}
    result.update(
        output_role=role, common_eligible=common,
        physical_steps=int(physical) if physical is not None and physical >= 0 else None,
        prefix_steps=row.get("prefix_steps"),
        policy_return=number(row.get("policy_return", row.get("return"))),
        policy_length=row.get("policy_length", row.get("test_length")),
        execution_seconds=number(row.get("execution_seconds")),
        failure_types=labels(row.get("failure_types")), diagnostic_types=labels(row.get("diagnostic_types")),
        outcome_types=labels(evidence.get("outcome_types")),
        symptom_types=labels(evidence.get("symptom_types")),
        execution_issue_types=labels(evidence.get("execution_issue_types")),
        death_cause=evidence.get("death_cause"), causal_claim=evidence.get("causal_claim"),
        precursor_counts=evidence.get("precursor_counts", {}),
        policy_progress=evidence.get("policy_progress", {}),
        horizon_outcomes=evidence.get("horizon_outcomes", []),
        named_new_achievements=sorted(k for k, v in named.items() if number(v) is not None and float(v) > 0),
        world_seed=case.get("world_seed"), agent_seed=case.get("agent_seed"),
        evidence_schema=evidence.get("schema"), activation=row.get("activation") or {},
        failure_evidence_status=evidence.get("status", "unavailable"),
        failure_evidence_reason=evidence.get("reason") if evidence else "no_failure_evidence_recorded",
        health_loss_events_by_phase=evidence.get("health_loss_events_by_phase"),
        ineligible_reason=row.get("ineligible_reason", row.get("reason")),
    )
    if number(result.get("distinct_achievements")) is None:
        result["distinct_achievements"] = len(result["named_new_achievements"]) if named else None
    if result["execution_seconds"] is not None and result["execution_seconds"] < 0:
        result["execution_seconds"] = None
    return result


class _RunAccumulator:
    def __init__(self, ctx):
        self.run_id, self.stage = ctx.run_id, ctx.stage
        self.requests = set()
        self.decision_ids = set()
        self.episode_by_id = {}
        self.episodes, self.decisions, self.curves = [], [], []
        self.native = {}
        self.common_n = self.failures = 0
        self.failing_cases = set()
        self.primary_types, self.outcomes, self.symptoms, self.issues = Counter(), Counter(), Counter(), Counter()
        self.precursors, self.achievements = Counter(), Counter()
        self.returns, self.achievement_counts, self.policy_lengths = [], [], []
        self.steps = self.call_seconds = 0.0
        self.timed_steps = self.timed_seconds = 0.0
        self.timed_calls = self.missing_steps = self.missing_time = 0
        self.activation = Counter()
        self.activation_delta_max = None
        self.component_delta_max = {}
        self.evidence_available = self.common_evidence_available = 0
        self.horizons = {}
        self.last_publish = 0.0
        self.last_published_count = 0
        self.last_published_decisions = 0

    def consume(self, ctx):
        if (ctx.run_id, ctx.stage) != (self.run_id, self.stage):
            raise EvidenceError("An online analyzer cannot cross run/stage identities")
        if len(ctx.journal.requests) < len(self.requests):
            raise EvidenceError("Verified journal shrank inside an active online context")
        for key, request in ctx.journal.requests.items():
            if key in self.requests:
                continue
            row = compact_episode(request["result"])
            episode_id = row.get("episode_id")
            if not episode_id or episode_id in self.episode_by_id:
                raise EvidenceError("Duplicate or absent episode identity in online evidence")
            self.requests.add(key)
            self.episodes.append(row)
            self.episode_by_id[episode_id] = row
            steps, elapsed = row["physical_steps"], row["execution_seconds"]
            if steps is None:
                self.missing_steps += 1
            else:
                self.steps += steps
            if elapsed is None or elapsed < 0:
                self.missing_time += 1
            else:
                self.timed_calls += 1
                self.call_seconds += elapsed
                if steps is not None:
                    self.timed_seconds += elapsed
                    self.timed_steps += steps
            self.issues.update(row["execution_issue_types"])
            available = row["failure_evidence_status"] == "available"
            self.evidence_available += int(available)
            if row["common_eligible"]:
                self.common_n += 1
                self.common_evidence_available += int(available)
                if row["failure"]:
                    self.failures += 1
                    if row.get("case_id"):
                        self.failing_cases.add(row["case_id"])
                    self.primary_types.update(row["failure_types"])
                self.outcomes.update(row["outcome_types"])
                self.symptoms.update(row["symptom_types"])
                for name, count in row["precursor_counts"].items():
                    if number(count) is not None and count >= 0:
                        self.precursors[name] += count
                self.achievements.update(row["named_new_achievements"])
                for field, target in (("policy_return", self.returns), ("distinct_achievements", self.achievement_counts),
                                      ("policy_length", self.policy_lengths)):
                    value = number(row.get(field))
                    if value is not None:
                        target.append(value)
            active = row["activation"].get("active", row["activation"].get("activated", row["activation"].get("injection_applied")))
            effective = row["activation"].get("numerically_effective")
            if row.get("condition") not in ("clean", "sham", None):
                self.activation["intended_fault_execution_records"] += 1
                self.activation["active_true" if active is True else "active_false" if active is False else "active_unavailable"] += 1
                self.activation["effective_true" if effective is True else "effective_false" if effective is False else "effective_unavailable"] += 1
                delta = number(row["activation"].get("max_abs_delta", row["activation"].get("internal_delta_norm")))
                if delta is not None:
                    self.activation_delta_max = delta if self.activation_delta_max is None else max(delta, self.activation_delta_max)
                for key in ("encoder_delta_norm", "memory_delta_norm", "posterior_delta_norm"):
                    value = number(row["activation"].get(key))
                    if value is not None:
                        self.component_delta_max[key] = max(self.component_delta_max.get(key, value), value)
                for key in ("component_read", "encoder_read", "rssm_transition_read", "rssm_posterior_read", "actor_read"):
                    if row["activation"].get(key) is True:
                        self.activation[key + "_records"] += 1
            # Do not mix control/native-monitor subjects into the common horizon panel.
            if row["common_eligible"]:
                for cut in row["horizon_outcomes"]:
                    horizon = cut.get("policy_horizon")
                    if not isinstance(horizon, int):
                        continue
                    group = self.horizons.setdefault(horizon, {"policy_horizon": horizon, "available": 0,
                        "unavailable": 0, "deaths": 0, "common_failures": 0, "failure_labels_available": 0,
                        "achievement_sum": 0.0, "achievement_count": 0, "return_sum": 0.0, "return_count": 0})
                    if cut.get("available") is not True:
                        group["unavailable"] += 1
                        continue
                    group["available"] += 1
                    group["deaths"] += int(cut.get("death") is True)
                    if isinstance(cut.get("common_task_failure"), bool):
                        group["failure_labels_available"] += 1
                        group["common_failures"] += int(cut["common_task_failure"])
                    for source, target in (("new_distinct_achievements", "achievement"), ("policy_return", "return")):
                        value = number(cut.get(source))
                        if value is not None:
                            group[target + "_sum"] += value
                            group[target + "_count"] += 1
            self.curves.append(dict(episode_id=episode_id,
                physical_execution_index=row["physical_execution_index"], completed_records=len(self.episodes),
                observed_completed_physical_steps=self.steps, observed_execution_call_seconds=self.call_seconds,
                common_eligible_episodes=self.common_n, common_task_failures=self.failures,
                distinct_failing_cases=len(self.failing_cases), observed_primary_failure_type_count=len(self.primary_types),
                observed_outcome_type_count=len(self.outcomes), observed_symptom_type_count=len(self.symptoms)))
        for decision in ctx.journal.decisions:
            decision_id = decision.get("decision_id") or digest(decision)
            if decision_id in self.decision_ids:
                continue
            self.decision_ids.add(decision_id)
            native_variant = decision.get("native_variant")
            variant_text = json.dumps(native_variant, sort_keys=True, ensure_ascii=False) if isinstance(native_variant, (dict, list)) else native_variant
            key = (decision.get("claim", "unspecified_claim"), decision.get("unit", "unspecified_unit"), variant_text)
            group = self.native.setdefault(key, dict(claim=key[0], unit=key[1], native_variant=key[2],
                decision_records=0, positive=0, negative=0, unavailable=0))
            alarm = decision.get("native_alarm", decision.get("alarm"))
            alarm = alarm if isinstance(alarm, bool) else None
            group["decision_records"] += 1
            group["positive" if alarm is True else "negative" if alarm is False else "unavailable"] += 1
            linked = decision.get("evidence_episode_ids", decision.get("episode_ids", [])) or []
            indices = [self.episode_by_id[e]["physical_execution_index"] for e in linked if e in self.episode_by_id
                       and isinstance(self.episode_by_id[e]["physical_execution_index"], int)]
            item = {field: decision.get(field) for field in DECISION_COLUMNS}
            item.update(decision_id=decision_id, native_alarm=alarm, native_variant=native_variant,
                        evidence_episode_ids=linked,
                        linked_physical_execution_index_max=max(indices) if indices else None,
                        native_detail={k:v for k,v in decision.items() if k not in DECISION_COLUMNS})
            self.decisions.append(item)

    def summary(self, ctx):
        sessions = list(ctx.journal.sessions.values())
        recorded_sessions_closed = bool(sessions) and all(s.get("closed") and s.get("timing_complete")
            and number(s.get("cost", {}).get("inclusive_elapsed_seconds")) is not None for s in sessions)
        # RuntimeContext calls us from its measured online_analysis scope. Its
        # final cost snapshot is committed after this report is published; do
        # not label the earlier closed-session snapshot as the whole duration.
        reporting_tail_unrecorded = getattr(getattr(ctx, "cost", None), "current", None) == "online_analysis"
        timing_complete = recorded_sessions_closed and not reporting_tail_unrecorded
        observed_seconds = sum((number(s.get("cost", {}).get("inclusive_elapsed_seconds")) or 0) for s in sessions)
        exclusive = Counter()
        for session in sessions:
            for name, value in session.get("cost", {}).get("exclusive_seconds", {}).items():
                if number(value) is not None:
                    exclusive[name] += value
        identity = dict(ctx.journal.identity)
        horizon_rows = []
        for value in sorted(self.horizons.values(), key=lambda x: x["policy_horizon"]):
            horizon_rows.append({**value, "death_fraction": ratio(value["deaths"], value["available"]),
                "common_failure_fraction": ratio(value["common_failures"], value["failure_labels_available"]),
                "mean_new_distinct_achievements": ratio(value["achievement_sum"], value["achievement_count"]),
                "mean_policy_return": ratio(value["return_sum"], value["return_count"])})
        attempts = list(ctx.journal.attempts.values())
        return dict(schema=SCHEMA, generated_at=now(), study_id=ctx.config["study_id"],
            subject_id=ctx.config.get("subject_id"), identity=identity, run_id=ctx.run_id,
            framework=ctx.framework, condition=ctx.condition, tester_rep=ctx.rep, stage=ctx.stage,
            scientific_config_id=identity.get("scientific_config_id"), model_id=identity.get("model_id"),
            study_manifest_id=ctx.config.get("study_manifest_id"),
            protocol=ctx.config.get("protocol"),
            policy_horizon=ctx.config.get("episode", {}).get("max_steps"),
            horizon_origin=ctx.config.get("episode", {}).get("horizon_origin"),
            horizon_change_justification=ctx.config.get("episode", {}).get("horizon_change_justification"),
            configured_policy_horizons=ctx.config.get("failure_evidence", {}).get("policy_horizons"),
            hardware_id=ctx.config.get("runtime_hardware", {}).get("hardware_id"),
            worker_id=ctx.config.get("execution", {}).get("worker_id"),
            journal_head_sha256=ctx.journal.head_hash, journal_record_count=ctx.journal.index,
            status=ctx.status, reason=getattr(ctx, "status_reason", None),
            charged_physical_executions=len(attempts), committed_episodes=len(self.episodes),
            interrupted_attempts=sum(bool(a.get("interrupted")) for a in attempts),
            observed_interrupted_steps_lower_bound=sum(a.get("recovery_evidence", {}).get("observed_steps_lower_bound", 0) or 0 for a in attempts if a.get("interrupted")),
            common_eligible_episodes=self.common_n, common_task_failures=self.failures,
            common_failure_rate=ratio(self.failures, self.common_n),
            common_failure_rate_reason=None if self.common_n else "no_eligible_common_subject_endpoints",
            distinct_failing_cases=len(self.failing_cases), primary_failure_type_counts=dict(self.primary_types),
            observed_outcome_counts=dict(self.outcomes), symptom_episode_counts=dict(self.symptoms),
            execution_issue_episode_counts=dict(self.issues), precursor_event_counts=dict(self.precursors),
            failure_evidence_available_records=self.evidence_available,
            failure_evidence_missing_records=len(self.episodes)-self.evidence_available,
            common_failure_evidence_available_records=self.common_evidence_available,
            common_failure_evidence_missing_records=self.common_n-self.common_evidence_available,
            named_achievement_episode_counts=dict(self.achievements),
            mean_policy_return=statistics.fmean(self.returns) if self.returns else None,
            mean_new_distinct_achievements=statistics.fmean(self.achievement_counts) if self.achievement_counts else None,
            mean_observed_policy_steps=statistics.fmean(self.policy_lengths) if self.policy_lengths else None,
            first_common_failure_physical_execution=next((r["physical_execution_index"] for r in self.episodes if r["common_eligible"] and r["failure"]), None),
            native_claims=list(self.native.values()), native_decision_records=len(self.decisions),
            horizon_outcomes=horizon_rows, fault_activation={**dict(self.activation),
                "max_recorded_component_delta":self.activation_delta_max,
                "component_delta_maxima":dict(self.component_delta_max)},
            recorded_completed_physical_steps=self.steps, measured_execution_calls=self.timed_calls,
            observed_execution_call_seconds=self.call_seconds,
            matched_time_step_seconds=self.timed_seconds, matched_timed_physical_steps=self.timed_steps,
            seconds_per_measured_execution=ratio(self.call_seconds, self.timed_calls),
            milliseconds_per_matched_physical_step=ratio(1000*self.timed_seconds, self.timed_steps),
            missing_execution_timer_records=self.missing_time, missing_physical_step_records=self.missing_steps,
            observed_invocation_seconds_lower_bound=observed_seconds,
            total_invocation_seconds=observed_seconds if timing_complete else None,
            invocation_timing_complete=timing_complete, exclusive_scope_seconds=dict(exclusive),
            recorded_session_snapshots_closed=recorded_sessions_closed,
            reporting_tail_unrecorded=reporting_tail_unrecorded,
            invocation_timer_scope="latest committed sessions; excludes export currently being published and any later session commit",
            costs_nested_do_not_add_to_parent_scopes=True,
            interpretation="common task outcomes, native claims, symptoms and execution issues are separate; none counts distinct root defects",
            native_fault_detection_accuracy=None,
            native_fault_detection_accuracy_reason="requires independent truth matched to each native claim and unit",
            APFD=None, APFD_reason="no common ordered test-by-distinct-fault matrix supplied",
            computation_scope="already verified in-memory immutable journal; no trace reread or experiment execution")


def update_context(ctx, *, force=False):
    """Publish after 25 new episodes/120s or force; safe to call after commits.

    New contexts rebuild once from their already-verified journal. An interrupted
    export therefore cannot duplicate or manufacture an experiment record.
    """
    options = ctx.config.get("execution", {}).get("online_analysis_options", ctx.config.get("online_analysis", {}))
    if options.get("enabled", True) is False:
        return None
    accumulator = getattr(ctx, "_online_analysis_v2", None)
    if accumulator is None:
        accumulator = _RunAccumulator(ctx)
        ctx._online_analysis_v2 = accumulator
    count = len(ctx.journal.requests)
    elapsed = time.monotonic() - accumulator.last_publish
    every = max(1, int(options.get("every_episodes", 25)))
    interval = max(1.0, float(options.get("every_seconds", 120)))
    if not force and accumulator.last_publish and count - accumulator.last_published_count < every and elapsed < interval:
        return None
    accumulator.consume(ctx)
    directory = paths(ctx.config)["reviews"] / "live_v2" / "runs" / ctx.stage / ctx.run_id
    directory.mkdir(parents=True, exist_ok=True)
    summary = accumulator.summary(ctx)
    _csv(directory/"episode_metrics.csv", accumulator.episodes, EPISODE_COLUMNS)
    _csv(directory/"native_decision_index.csv", accumulator.decisions, DECISION_COLUMNS)
    _csv(directory/"native_claims.csv", summary["native_claims"], ["claim","unit","native_variant","decision_records","positive","negative","unavailable"])
    _csv(directory/"discovery_progress.csv", accumulator.curves, CURVE_COLUMNS)
    _csv(directory/"horizon_outcomes.csv", summary["horizon_outcomes"], ["policy_horizon","available","unavailable","deaths","death_fraction","common_failures","failure_labels_available","common_failure_fraction","mean_new_distinct_achievements","mean_policy_return"])
    # Publication marker is last: coordinators consume only this atomic file.
    write_json(directory/"summary.json", summary)
    accumulator.last_publish = time.monotonic()
    accumulator.last_published_count = count
    accumulator.last_published_decisions = len(accumulator.decisions)
    return summary


def _group_rows(summaries, field):
    rows = []
    for summary in summaries:
        common = {k:summary.get(k) for k in ("run_id","framework","condition","tester_rep","stage","model_id","status")}
        for name, count in summary.get(field, {}).items():
            rows.append({**common, "label": name, "count": count,
                         "common_eligible_episodes": summary["common_eligible_episodes"]})
    return rows


def rollup(config, *, make_figures=False):
    """Coordinator-only aggregation of compact summaries; never scans traces.

    Run owners write disjoint shards. When multiple runtimes are used, only the
    preparation worker should call this function for their common output tree.
    """
    directory = paths(config)["reviews"] / "live_v2"
    directory.mkdir(parents=True, exist_ok=True)
    science = digest(scientific_config(config))
    summaries, rejected = [], []
    for path in sorted((directory/"runs").glob("*/*/summary.json")):
        try:
            value = read_json(path)
            if value.get("schema") != SCHEMA or value.get("study_id") != config["study_id"]:
                raise EvidenceError("Different study or reporting schema")
            if value.get("scientific_config_id") != science:
                raise EvidenceError("Different scientific configuration")
            summaries.append(value)
        except (ValueError, OSError, KeyError, EvidenceError) as exc:
            rejected.append({"path":str(path), "reason":str(exc)})
    production = [s for s in summaries if s["stage"] == "production"]
    run_columns = ["run_id","framework","condition","tester_rep","stage","status","reason","model_id","scientific_config_id","hardware_id","worker_id",
                   "charged_physical_executions","committed_episodes","common_eligible_episodes","common_task_failures","common_failure_rate","common_failure_rate_reason",
                   "mean_policy_return","mean_new_distinct_achievements","mean_observed_policy_steps","distinct_failing_cases","first_common_failure_physical_execution",
                   "native_decision_records","failure_evidence_available_records","failure_evidence_missing_records",
                   "common_failure_evidence_available_records","common_failure_evidence_missing_records",
                   "recorded_completed_physical_steps","measured_execution_calls","observed_execution_call_seconds",
                   "seconds_per_measured_execution","milliseconds_per_matched_physical_step","observed_invocation_seconds_lower_bound","total_invocation_seconds",
                   "invocation_timing_complete","exclusive_scope_seconds","interrupted_attempts","observed_interrupted_steps_lower_bound","journal_head_sha256","generated_at",
                   "protocol","policy_horizon","horizon_origin","horizon_change_justification"]
    _csv(directory/"run_metrics.csv", summaries, run_columns)
    from .planning import eligibility
    description_path = paths(config)["metadata"] / "subject_description.json"
    description = read_json(description_path) if description_path.is_file() else {}
    planned = eligibility(config, description)
    by_framework = defaultdict(list)
    for s in production:
        by_framework[s["framework"]].append(s)
    coverage = []
    for framework in FRAMEWORKS:
        observed = by_framework[framework]
        contracts = [p for p in planned if p["framework"] == framework]
        coverage.append(dict(framework=framework,
            observed_runs=len(observed), observed_status_counts=dict(Counter(s["status"] for s in observed)),
            recorded_reasons=sorted({s["reason"] for s in observed if s.get("reason")}),
            planned_statuses=sorted({p["execution_status"] for p in contracts}),
            prerequisite_reasons=sorted({p["precondition_reason"] for p in contracts if p.get("precondition_reason")}),
            committed_episodes=sum(s["committed_episodes"] for s in observed),
            native_decision_records=sum(s["native_decision_records"] for s in observed),
            native_boolean_verdicts=sum(g["positive"]+g["negative"] for s in observed for g in s["native_claims"]),
            common_eligible_episodes=sum(s["common_eligible_episodes"] for s in observed),
            availability="recorded_progress" if observed else "not_started_or_prerequisite_pending",
            unavailable_is_not_zero_detection=True))
    _csv(directory/"all18_availability.csv", coverage, list(coverage[0]))
    native_rows, horizon_rows, activation_rows = [], [], []
    for s in summaries:
        identity = {k:s[k] for k in ("run_id","framework","condition","tester_rep","stage","status")}
        native_rows.extend({**identity, **g} for g in s["native_claims"])
        horizon_rows.extend({**identity, **g} for g in s["horizon_outcomes"])
        activation_rows.append({**identity, **s["fault_activation"], "interpretation":"activation/component effect only; no automatic true-positive label"})
    _csv(directory/"native_claims_by_run.csv", native_rows, ["run_id","framework","condition","tester_rep","stage","status","claim","unit","native_variant","decision_records","positive","negative","unavailable"])
    _csv(directory/"horizon_outcomes_by_run.csv", horizon_rows, ["run_id","framework","condition","tester_rep","stage","status","policy_horizon","available","unavailable","deaths","death_fraction","common_failures","failure_labels_available","common_failure_fraction","mean_new_distinct_achievements","mean_policy_return"])
    _csv(directory/"fault_activation_by_run.csv", activation_rows, ["run_id","framework","condition","tester_rep","stage","status","intended_fault_execution_records","active_true","active_false","active_unavailable","effective_true","effective_false","effective_unavailable","max_recorded_component_delta","component_delta_maxima","component_read_records","encoder_read_records","rssm_transition_read_records","rssm_posterior_read_records","actor_read_records","interpretation"])
    type_columns=["run_id","framework","condition","tester_rep","stage","model_id","status","label","count","common_eligible_episodes"]
    for filename, field in [("common_primary_failure_types.csv","primary_failure_type_counts"),
                            ("observed_outcomes.csv","observed_outcome_counts"),
                            ("precursor_symptoms.csv","symptom_episode_counts"),
                            ("precursor_event_counts.csv","precursor_event_counts"),
                            ("execution_issues.csv","execution_issue_episode_counts"),
                            ("achievement_attainment.csv","named_achievement_episode_counts")]:
        _csv(directory/filename, _group_rows(summaries, field), type_columns)
    groups=defaultdict(list)
    for s in production:
        groups[(s["framework"],s["condition"])].append(s)
    stable=[]
    for (framework, condition), values in sorted(groups.items()):
        completed=[s for s in values if s["status"] in COMPLETE and s["common_eligible_episodes"]]
        repetitions=Counter(s["tester_rep"] for s in completed)
        ambiguous=any(n>1 for n in repetitions.values())
        models=sorted({str(s.get("model_id")) for s in completed})
        mixed_models=len(models)>1
        rates=[s["common_failure_rate"] for s in completed] if not (ambiguous or mixed_models) else []
        timed=sum(s["measured_execution_calls"] for s in values)
        calls=sum(s["observed_execution_call_seconds"] for s in values)
        matched_secs=sum(s["matched_time_step_seconds"] for s in values)
        matched_steps=sum(s["matched_timed_physical_steps"] for s in values)
        stable.append(dict(framework=framework,condition=condition, observed_runs=len(values),
            complete_common_tester_repetitions=len(rates), ambiguous_repetition_identities=ambiguous,
            completed_model_ids=models, incompatible_subject_assets=mixed_models,
            mean_run_common_failure_rate=statistics.fmean(rates) if rates else None,
            min_run_common_failure_rate=min(rates) if rates else None,
            max_run_common_failure_rate=max(rates) if rates else None,
            sample_sd_run_common_failure_rate=statistics.stdev(rates) if len(rates)>1 else None,
            inference_reason="incompatible_subject_assets" if mixed_models else
                             "ambiguous_multiple_completed_identities" if ambiguous else
                             "descriptive_completed_run_spread_only; no_episode_independence_assumption" if rates else "no_completed_common_tester_repetitions",
            measured_execution_calls=timed, observed_execution_call_seconds=calls,
            seconds_per_measured_execution=ratio(calls,timed),
            matched_timed_physical_steps=matched_steps,
            milliseconds_per_matched_physical_step=ratio(1000*matched_secs,matched_steps),
            cost_interpretation="same-covered-record ratios; pooled hardware descriptive; nested in parent scopes"))
    _csv(directory/"stability_and_execution_cost.csv", stable, list(stable[0]) if stable else ["framework","condition","complete_common_tester_repetitions","mean_run_common_failure_rate"])
    figure_status={"requested":bool(make_figures),"created":[]}
    if make_figures:
        try:
            figure_status["created"]=_figures(directory, stable, production)
        except (ImportError, ValueError, RuntimeError, OSError) as exc:
            figure_status.update(error_type=type(exc).__name__,reason=str(exc))
    report=dict(schema=SCHEMA,generated_at=now(),study_id=config["study_id"],scientific_config_id=science,
        protocol=config.get("protocol"), policy_horizon=config.get("episode", {}).get("max_steps"),
        horizon_origin=config.get("episode", {}).get("horizon_origin"),
        horizon_change_justification=config.get("episode", {}).get("horizon_change_justification"),
        configured_policy_horizons=config.get("failure_evidence", {}).get("policy_horizons"),
        observed_runs=len(summaries),production_runs=len(production),rejected_summaries=rejected,
        all18_availability=coverage,figures=figure_status,
        source_run_heads=[{"run_id":s["run_id"],"stage":s["stage"],"head":s["journal_head_sha256"],"generated_at":s["generated_at"]} for s in summaries],
        scope="compact saved progress; partial runs visible; no simulated outcomes; historical studies excluded",
        warnings=["Do not add execution-call seconds to parent timing scopes.",
                  "No native alarm is automatically a correctly detected fault.",
                  "Temporal precursors are not verified causes or distinct defects.",
                  "Unexecuted and unavailable native decisions are not zero alarms.",
                  "Only completed tester-run spread is summarized; no pooled episode confidence intervals.",
                  "A cap reached through interruptions is a budget outcome, not evidence of complete eligible testing."])
    write_json(directory/"report.json",report)
    return {"directory":str(directory),"report":str(directory/"report.json"),
            "observed_runs":len(summaries),"production_runs":len(production),"figures":figure_status}


def _figures(directory, stable, production):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors={"clean":"#0072B2","sham":"#E69F00","rssm_memory_scale":"#009E73","rssm_posterior_permute":"#CC79A7"}
    made=[]
    eligible=[r for r in stable if r.get("mean_run_common_failure_rate") is not None]
    fig,ax=plt.subplots(figsize=(10,5.6))
    if eligible:
        frameworks=[f for f in FRAMEWORKS if any(r["framework"]==f for r in eligible)]
        conditions=[c for c in colors if any(r["condition"]==c for r in eligible)]
        width=.75/max(1,len(conditions))
        for j,c in enumerate(conditions):
            for i,f in enumerate(frameworks):
                item=next((r for r in eligible if r["framework"]==f and r["condition"]==c),None)
                if item is None:continue
                mean=item["mean_run_common_failure_rate"]
                x=i+(j-(len(conditions)-1)/2)*width
                ax.bar(x,mean*100,width,color=colors[c],label=c if i==0 else None)
                ax.plot([x,x],[item["min_run_common_failure_rate"]*100,item["max_run_common_failure_rate"]*100],color="#333333",lw=1)
                ax.text(x,mean*100+1.4,str(item["complete_common_tester_repetitions"]),ha="center",fontsize=7)
        ax.set_xticks(range(len(frameworks)),frameworks,rotation=25,ha="right")
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=colors[c],label=c.replace("rssm_","").replace("_"," ")) for c in conditions],fontsize=8)
        ax.set_ylim(0,112)
    else:
        ax.text(.5,.5,"No completed common-endpoint tester runs yet",ha="center",va="center",transform=ax.transAxes)
    ax.set_ylabel("Common task failure rate (%)")
    ax.set_title("Live saved results: mean across completed tester runs\nWhiskers: observed run range; labels: completed repetitions",fontsize=11)
    ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout();fig.savefig(directory/"common_failure_progress.png",dpi=160);plt.close(fig)
    made.append("common_failure_progress.png")
    counts=Counter()
    for s in production:counts.update(s.get("observed_outcome_counts",{}))
    fig,ax=plt.subplots(figsize=(9,4.5))
    if counts:
        names=sorted(counts);ax.barh(names,[counts[n] for n in names],color="#0072B2")
        ax.set_xlabel("Recorded common-endpoint episodes (labels can overlap)")
    else:ax.text(.5,.5,"No eligible outcome labels recorded yet",ha="center",va="center",transform=ax.transAxes)
    ax.set_title("Observed outcomes across current production records\nDescriptive counts; symptoms and execution issues are separate CSVs",fontsize=11)
    ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout();fig.savefig(directory/"observed_outcome_types.png",dpi=160);plt.close(fig)
    made.append("observed_outcome_types.png")
    return made
