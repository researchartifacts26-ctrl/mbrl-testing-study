"""Apply reviewed saved STARLA observations to a new reporting object only.

The export is not a new experiment or independent trajectory replay.  Full
cost-timer coverage and cross-framework hardware eligibility are not inferred
from a first-failure clock.  The original amendment dictionaries stay intact.
"""
from __future__ import annotations

import copy
from collections import Counter
import statistics

from report_io import CONDITIONS, ORDER
from saved_observations import assert_verified_observations


SOURCE_SHA256 = "a027c910b3565e10f9284810d322c3c6c4b9c6774ece8ac3f8cb7d4a728a7a4b"
CLOCK_SCOPE = "active cumulative marginal testing seconds at first verified common failure"


def _require(value, message):
    if not value:
        raise ValueError(message)


def apply_saved_observations(data, tables, amendments, observations):
    """Fill only supported clean/sham labels and 50 first-failure clock fields."""
    assert_verified_observations(observations)
    payload = observations["payload"]
    tm = {t["id"]: t for t in tables}
    clocks = {r["job_id"]: r for r in payload["clock_rows"]}
    per_run = amendments["starla"]["per_run"]
    _require(set(clocks) == {r["job_id"] for r in per_run}, "Recovered clocks differ from the current STARLA jobs")
    _require("starla_observation_recovery" not in data, "Saved observations already integrated")
    primary = payload["primary_clean_sham_rows"]

    for condition in ("clean", "sham"):
        rows = [r for r in primary if r["condition"] == condition]
        _require(len(rows) == 5000, "Recovered primary symptom denominator differs")
        counts = Counter(label for r in rows if r["verified_failure"] for label in r["labels"])
        symptoms = [r for r in data["symptoms"] if r["framework"] == "STARLA" and r["condition"] == condition]
        _require(len(symptoms) == 5 and all(r["count"] is None for r in symptoms),
                 "Only the ten previously missing current STARLA symptom cells may be filled")
        for row in symptoms:
            count = counts[row["symptom"]]
            row.update(count=count, eligible_games=len(rows), rate=count / len(rows),
                       status="available_verified_saved_primary_records",
                       numerator_scope="labels_on_common_failing_games",
                       denominator_scope="all_common_eligible_games",
                       independent_episode_trace_replay=False,
                       reason="Reviewed primary saved-execution labels, restricted to common failing games; not matched counterparts or fresh trajectory replay.",
                       source="starla_v2_missing_observations.zip:primary_clean_sham_rows",
                       source_archive_sha256=SOURCE_SHA256)

    recovered_runs = []
    for original in per_run:
        clock = clocks[original["job_id"]]
        _require((clock["condition"], clock["tester_rep"], clock["execution_index"]) ==
                 (original["condition"], original["tester_rep"], original["TTF_execution_index"]),
                 "Recovered first-failure order differs from the completed run summary")
        recovered_runs.append({**copy.deepcopy(original),
                              "elapsed_TTF_seconds": clock["eligible_ttf_seconds"],
                              "elapsed_TTF_reason": clock["eligibility_reason"],
                              "elapsed_TTF_definition": CLOCK_SCOPE,
                              "elapsed_TTF_source": "starla_v2_missing_observations.zip:clock_rows",
                              "elapsed_TTF_source_sha256": SOURCE_SHA256,
                              "full_timer_coverage_restored": False,
                              "cross_framework_time_comparability_restored": False})
    timed = [r["eligible_ttf_seconds"] for r in clocks.values() if r["clock_eligible"]]
    row = next(r for r in data["ttf_summary"] if r["framework"] == "STARLA")
    _require(row["event_observed"] == len(clocks), "Recovered observed-event support differs")
    row.update(timed_events=len(timed), clock_missing_on_event=len(clocks) - len(timed),
               median_active_marginal_ttf_seconds=statistics.median(timed) if timed else None,
               elapsed_clock_definition=CLOCK_SCOPE,
               elapsed_clock_source="starla_v2_missing_observations.zip:clock_rows",
               native_alarm_clock="Not a detector-alarm clock; the recovered clocks measure first common task failure.",
               cross_framework_time_comparability_restored=False)

    condition_summaries = []
    for condition in CONDITIONS:
        rows = [r for r in clocks.values() if r["condition"] == condition]
        seconds = [r["eligible_ttf_seconds"] for r in rows if r["clock_eligible"]]
        condition_summaries.append({
            "condition": condition, "jobs": len(rows), "timed_events": len(seconds),
            "clock_missing_on_event": len(rows) - len(seconds),
            "mean_ttf_seconds": statistics.mean(seconds) if seconds else None,
            "sd_ttf_seconds": statistics.stdev(seconds) if len(seconds) >= 2 else None,
            "median_ttf_seconds": statistics.median(seconds) if seconds else None,
            "min_ttf_seconds": min(seconds) if seconds else None,
            "max_ttf_seconds": max(seconds) if seconds else None,
            "clock_scope": CLOCK_SCOPE, "hardware_ids": sorted({r["hardware_id"] for r in rows}),
            "cross_framework_time_comparability_restored": False,
        })

    recovery = {
        "status": "verified_saved_observations", "source_zip_sha256": SOURCE_SHA256,
        "source_payload_sha256": "56eb9ff1f03a9ccb4d097781c97f0b2a19980c58f49dea6fd2faa3f8ed7b36a5",
        "clock_records": len(clocks), "eligible_clocks": len(timed),
        "complete_primary_label_jobs": len({r["job_id"] for r in primary}),
        "primary_label_records": len(primary), "recovered_symptom_cells": 10,
        "clock_definition": CLOCK_SCOPE, "full_timer_coverage_restored": False,
        "cross_framework_time_comparability_restored": False,
        "new_experiments": False, "independent_trajectory_replay": False,
        "verification": copy.deepcopy(observations["verification_summary"]),
        "scope": "Returned saved-record export reconciled with the completed review handoff and its read receipts; raw journal chunks are not included or independently reread here.",
    }
    data["starla_observation_recovery"] = recovery
    data["starla_first_failure_clocks"] = copy.deepcopy(payload["clock_rows"])
    data["starla_clock_summary"] = condition_summaries
    data["starla_recovered_per_run"] = recovered_runs
    data["revision"]["observation_recovery"] = recovery
    data["evidence_scope_by_key"].update(
        starla_observation_recovery=recovery["scope"],
        starla_first_failure_clocks="Verified saved active clocks; not native alarms, elapsed idle time or complete cost coverage.",
        starla_clock_summary="Descriptive within-STARLA summaries only; no mixed-hardware framework ranking.",
        starla_recovered_per_run="Original current STARLA-v2 metrics with separately recovered first-failure clocks; no outcome change.",
    )
    tm["S13"].update(rows=copy.deepcopy(data["ttf_summary"]), display_rows=copy.deepcopy(data["ttf_summary"]),
                    notes="Median execution index is among observed common-failure events, not a survival-adjusted estimate. All 50 STARLA-v2 first-failure active marginal clocks are now available from the verified saved export. Two Indago observed events still lack eligible clocks. These are not native-alarm clocks; no-common-endpoint jobs remain unavailable, not censored. Recovered clocks do not restore full cost-timer coverage or cross-framework hardware comparability. See the separate STARLA clock summary for values in seconds.")
    tm["S17"].update(rows=copy.deepcopy(data["symptoms"]),
                    display_rows=copy.deepcopy([r for r in data["symptoms"] if r["framework"] in ORDER[:6]
                       and r["condition"] in ["clean", *CONDITIONS[2:]]
                       and r["symptom"] in {"loss", "immediate_blunder", "missed_immediate_block", "missed_immediate_win"}]),
                    notes="Overlapping observable labels, not underlying defects. Numerators count labels on common failing games; denominators are all common-eligible games. STARLA-v2 clean/sham labels are recovered from 10,000 verified saved primary-execution records. Fault-condition labels retain the prior saved counterpart-verdict source. No fresh independent episode replay was performed; historical STARLA symptoms are never substituted.")
    tm["S15"]["notes"] = tm["S15"]["notes"].replace(
        "V2 cost segments are observed lower bounds; its per-episode elapsed discovery clocks are unavailable. No tail is imputed.",
        "V2 cost segments remain observed lower bounds. Fifty first-failure active clocks were recovered separately, not full-cost timer coverage. No missing tail or cross-session idle time is imputed.")
    lineage = {"identity": "STARLA saved-observation export", "value": SOURCE_SHA256,
               "verification": "Exact returned bytes, campaign/subject/job identities, saved-outcome order and read receipts reconciled; no new experiment or independent raw-journal replay."}
    tm["S20"]["rows"].append(lineage)
    tm["S20"]["display_rows"] = copy.deepcopy(tm["S20"]["rows"])
    return recovery
