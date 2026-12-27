"""Fail-closed integration of the reviewed STARLA-v2 saved-observation export.

Only the two byte-pinned ZIPs are read.  This is a reconciliation of exported
records and their read receipts with the frozen completed review, NOT a fresh
raw-journal, trajectory, policy, or checkpoint audit.  The export contains all
500 primary execution observations for each of twenty clean/sham jobs, and
only the first-failure observation for each of the thirty injected-fault jobs.

``load_observations`` returns ``payload``, ``verification_summary``,
``clock_by_job`` (50 job-id -> clock mappings), ``primary_by_job`` (20 job-id
-> ordered 500-row lists), ``primary_job_summaries`` (20 records),
``symptoms_by_condition`` (clean/sham -> totals, zero-completed symptom counts,
and per-failing-game rates), and ``clock_summary_by_condition`` (five conditions
-> n/mean/sd/minimum/maximum/median of eligible recorded marginal clocks).

No cross-framework elapsed-time inference or complete timer-coverage claim is
authorized by these recovered observations.  Observed and marginal clocks were
sampled separately; small marginal > observed differences are retained exactly.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import io
import json
import math
from pathlib import Path
import re
import stat
import statistics
import zipfile

from amendments import ARCHIVE_PINS, CONDITIONS, SYMPTOMS, _Archive, _json, _safe_name


SCHEMA = "connect4_starla_v2_missing_observations_export_v1"
PINNED_ARCHIVE_SHA256 = "a027c910b3565e10f9284810d322c3c6c4b9c6774ece8ac3f8cb7d4a728a7a4b"
PINNED_ARCHIVE_BYTES = 2029331
PINNED_PAYLOAD_SHA256 = "56eb9ff1f03a9ccb4d097781c97f0b2a19980c58f49dea6fd2faa3f8ed7b36a5"
PINNED_PAYLOAD_BYTES = 12494965
PINNED_CAMPAIGN_ID = "188b5faf370b5872cebb3459ca98eb12475224b015f0ec191e1b627ba0a691f5"
PAYLOAD_NAME = "starla_v2_missing_observations.json"
CLOCK_DEFINITION = "active cumulative marginal testing seconds at first verified common failure; total observed active seconds retained separately"
CLOCK_SAMPLING = "separate successive monotonic samples; their difference is not a measured excluded-cost estimate"
FLAGS = ("verified_failure", "task_loss", "illegal_action", "draw", "win")
ROW_FIELDS = {"job_id", "condition", "tester_rep", "event_id", "event_index", "execution_index",
              "charged_index", "case_id", "execution_identity", "session_id", "hardware_id", *FLAGS,
              "labels", "cumulative_observed_seconds", "cumulative_marginal_testing_seconds",
              "marginal_exceeds_observed_seconds", "clock_sampling", "source"}
CLOCK_FIELDS = {"clock_eligible", "eligible_ttf_seconds", "eligibility_reason", "timing_gaps",
                "observation_cap", "right_censored", "clock_definition",
                "original_full_cohort_time_comparability_restored"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _fingerprint(value):
    return _sha(_canonical(value))


def _integer(value, label, minimum=0, maximum=None):
    _require(type(value) is int and value >= minimum and (maximum is None or value <= maximum),
             "Invalid integer: " + label)
    return value


def _number(value, label):
    _require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
             "Missing, negative or nonfinite value: " + label)
    return value


def _digest(value, label, prefix=""):
    _require(isinstance(value, str) and re.fullmatch(re.escape(prefix) + r"[0-9a-f]{64}", value),
             "Invalid identity/hash: " + label)


def _read_export(path):
    path = Path(path)
    _require(path.is_file() and not path.is_symlink(), "Observation ZIP must be an ordinary file")
    _require(path.stat().st_size == PINNED_ARCHIVE_BYTES, "Wrong observation ZIP size")
    with path.open("rb") as stream:
        raw = stream.read(PINNED_ARCHIVE_BYTES + 1)
    _require(len(raw) == PINNED_ARCHIVE_BYTES and _sha(raw) == PINNED_ARCHIVE_SHA256,
             "Wrong reviewed observation ZIP identity")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        entries = archive.infolist()
        names = [entry.filename for entry in entries]
        _require(len(names) == 2 and set(names) == {PAYLOAD_NAME, "export_manifest.json"},
                 "Observation ZIP member set differs")
        for entry in entries:
            _safe_name(entry.filename)
            _require(not entry.is_dir() and not entry.flag_bits & 1
                     and not stat.S_ISLNK(entry.external_attr >> 16), "Unsupported observation ZIP member")
            _require(entry.file_size <= 16 * 1024 * 1024, "Observation ZIP member too large")
        payload_bytes = archive.read(PAYLOAD_NAME)  # zipfile verifies CRC while reading.
        manifest = _json(archive.read("export_manifest.json"))
    _require(len(payload_bytes) == PINNED_PAYLOAD_BYTES and _sha(payload_bytes) == PINNED_PAYLOAD_SHA256,
             "Wrong reviewed payload identity")
    _require(manifest.get("payload") == {"path": PAYLOAD_NAME, "bytes": len(payload_bytes),
                                        "sha256": _sha(payload_bytes)}, "Payload manifest mismatch")
    return _json(payload_bytes), manifest


def _load_review(path):
    archive = _Archive(path, "starla")
    try:
        manifest = archive.read_json("STARLA_MANIFEST.json")
        config = archive.read_json("STARLA_EXECUTED_CONFIG.json")
        jobs = archive.read_json("STARLA_EXPECTED_JOBS.json")
        parallel = archive.read_json("parallel_execution_summary.json")
        tasks = {row["job_id"]: row for row in parallel["task_results"]}
        _require(len(jobs) == len(parallel["task_results"]) == len(tasks) == 50,
                 "Frozen job/task inventory differs")
        _require(manifest["campaign_id"] == PINNED_CAMPAIGN_ID
                 and _fingerprint({k: manifest[k] for k in ("scientific_config", "source", "subject")})
                 == PINNED_CAMPAIGN_ID, "Frozen campaign definition differs")
        contracts = {}
        keys = set()
        for job in jobs:
            jid, definition = job["job_id"], job["definition"]
            _require(jid == _fingerprint(definition) and jid not in contracts,
                     "Frozen job definition mismatch/duplicate")
            key = (job["condition"], job["tester_rep"])
            _require(key not in keys and key[0] in CONDITIONS and type(key[1]) is int
                     and 1 <= key[1] <= 10, "Frozen condition/repetition mismatch")
            keys.add(key)
            _require(definition["subject"] == manifest["subject"] and definition["framework"] == "STARLA"
                     and definition["condition"] == key[0] and definition["tester_rep"] == key[1]
                     and definition["source"] == manifest["source"]["sha256"]
                     and definition["config"] == _fingerprint(manifest["scientific_config"]),
                     "Foreign frozen job configuration")
            summary = archive.read_json("starla_job_summaries/" + jid + ".json")
            native = archive.read_json("starla_native/" + jid + ".json")
            diagnostic = archive.read_json("starla_diagnostics/" + jid + ".json")
            decisions = [row for row in native["events"] if row["record_type"] == "native_decision"]
            _require(len(decisions) == 500 and summary["common_fr_eligible_games"] == 500
                     and summary["status"] == "complete" and summary["complete_execution_receipt"] is True
                     and summary["complete_cap_primary_comparison_eligible"] is True,
                     "Frozen primary cohort is incomplete")
            _require(tasks[jid]["status"] == "finished" and tasks[jid]["outcome"]["complete"] is True
                     and tasks[jid]["outcome"]["executions"] == 500, "Frozen task not complete")
            contracts[jid] = {"job": job, "summary": summary, "task": tasks[jid],
                              "decisions": decisions, "cost_segments": native["cost_segments"],
                              "counterfactuals": diagnostic["counterfactuals"]}
        return {"manifest": manifest, "config": config, "contracts": contracts,
                "source_results_root": str(Path(parallel["plan_path"]).parent.parent)}
    finally:
        archive.close()


def _validate_receipts(audit, contract):
    receipts = audit.get("input_receipts")
    _require(isinstance(receipts, list) and 4 <= len(receipts) <= 1258,
             "Missing or excessive job input receipts")
    by_path, starts, finishes, chunks = {}, set(), set(), []
    for receipt in receipts:
        _require(set(receipt) == {"path", "bytes", "sha256"}, "Unexpected read receipt fields")
        path = receipt["path"]
        _safe_name(path)
        _require(path not in by_path, "Duplicate read receipt")
        _integer(receipt["bytes"], "receipt bytes", 1, 64 * 1024 * 1024)
        _digest(receipt["sha256"], "receipt SHA256")
        if path.startswith("sessions/"):
            match = re.fullmatch(r"sessions/([0-9a-f]{32})\.(started|finished)\.json", path)
            _require(match is not None, "Malformed session receipt path")
            (starts if match[2] == "started" else finishes).add(match[1])
        elif path.startswith("chunks/"):
            match = re.fullmatch(r"chunks/(\d{6})-([0-9a-f]{16})\.json\.gz", path)
            _require(match is not None and match[2] == receipt["sha256"][:16], "Chunk receipt path/hash differ")
            chunks.append(int(match[1]))
        else:
            _require(path in {"definition.json", "index.json"}, "Unexpected input-read scope")
        by_path[path] = receipt
    _require(by_path.get("definition.json", {}).get("sha256") == contract["job"]["job_id"],
             "Definition receipt differs from frozen job")
    _require(by_path.get("index.json", {}).get("sha256") == contract["task"]["index_sha256"],
             "Index receipt differs from frozen completed index")
    _require(starts and finishes.issubset(starts), "Session receipts lack matching starts")
    _require(chunks == list(range(audit["event_chunks_read"])), "Chunk receipt order/count differs")
    return by_path, starts, sorted(starts - finishes)


def _validate_row(row, contract, audit, receipts, sessions, *, clock=False):
    _require(set(row) == ROW_FIELDS | (CLOCK_FIELDS if clock else set()), "Unexpected observation row fields")
    job = contract["job"]
    _require(all(row[k] == job[k] for k in ("job_id", "condition", "tester_rep")), "Foreign observation job")
    index = _integer(row["execution_index"], "execution index", 1, 500)
    _require(type(row["charged_index"]) is int and row["charged_index"] == index, "Charged index differs")
    event_index = _integer(row["event_index"], "event index", 0, audit["event_records_read"] - 1)
    _require(row["event_id"] == _fingerprint([job["job_id"], event_index]), "Observation event identity differs")
    _digest(row["case_id"], "case ID", "case_")
    _digest(row["execution_identity"], "execution identity", "execution_")
    _require(row["session_id"] in sessions, "Observation lacks its session receipt")
    _digest(row["hardware_id"], "hardware ID")
    _require(all(type(row[k]) is bool for k in FLAGS), "Nonboolean saved outcome")
    _require(sum(row[k] for k in FLAGS[1:]) == 1, "Saved outcomes not exclusive/exhaustive")
    _require(row["verified_failure"] == (row["task_loss"] or row["illegal_action"]), "Common oracle flags differ")
    labels = row["labels"]
    _require(isinstance(labels, list) and all(isinstance(x, str) and x in SYMPTOMS for x in labels)
             and labels == sorted(set(labels)), "Unknown, duplicate or unordered symptom labels")
    for label, field in (("loss", "task_loss"), ("illegal_action", "illegal_action"), ("draw", "draw")):
        _require((label in labels) == row[field], "Saved label/outcome differs: " + label)
    observed = _number(row["cumulative_observed_seconds"], "observed clock")
    marginal = _number(row["cumulative_marginal_testing_seconds"], "marginal clock")
    _require(row["clock_sampling"] == CLOCK_SAMPLING
             and row["marginal_exceeds_observed_seconds"] == max(0., marginal - observed),
             "Recorded clock-sampling diagnostic differs")
    source = row["source"]
    _require(isinstance(source, dict) and set(source) == {"events_path", "events_sha256", "commit_id"},
             "Malformed observation source receipt")
    _digest(source["commit_id"], "commit ID")
    _require(source["events_path"].startswith("chunks/")
             and receipts.get(source["events_path"], {}).get("sha256") == source["events_sha256"],
             "Observation chunk does not match read receipt")
    native = contract["decisions"][index - 1]
    offset = 2 if job["condition"] in ("clean", "sham") else 3
    _require(native["event_index"] == event_index + offset and native["event_id"]
             == _fingerprint([job["job_id"], native["event_index"]]), "Native/execution event order differs")
    _require(native["fitness"][0] == (-1 if row["illegal_action"] else int(row["win"]) - int(row["task_loss"])),
             "Saved outcome disagrees with frozen native fitness")
    _require(native["session_id"] == row["session_id"] and native["hardware_id"] == row["hardware_id"],
             "Observation hardware/session differs from frozen native event")
    if job["condition"] not in ("clean", "sham"):
        pair = contract["counterfactuals"][index - 1]
        _require(pair["fault_event_id"] == row["event_id"] and pair["case_id"] == row["case_id"],
                 "Fault first-failure event differs from frozen matched record")
        verdict = pair["fault_verified"]
        _require(all(row[k] == verdict[k] for k in FLAGS) and labels == sorted(verdict["labels"]),
                 "Fault first-failure verdict differs from frozen matched record")


def _validate_payload(payload, manifest, review):
    """Content validation separated from byte pins for mutation regression tests."""
    for value in (payload, manifest):
        _require(value.get("schema") == SCHEMA and value.get("status") == "exported_for_review_not_auto_ingested",
                 "Unexpected export schema/status")
        _require(value.get("source_review_sha256") == ARCHIVE_PINS["starla"]
                 and value.get("existing_inputs_modified") is False, "Unexpected export provenance")
    _require(all(payload.get(k) == 0 and type(payload.get(k)) is int for k in
                 ("experiments_executed", "checkpoint_state_bytes_read", "reusable_asset_metadata_files_read")),
             "Export exceeded authorized read-only scope")
    _require(all(manifest.get(k) == 0 and type(manifest.get(k)) is int for k in
                 ("new_experiments", "raw_checkpoint_states_read", "reusable_asset_metadata_read")),
             "Manifest exceeded authorized read-only scope")
    _require(payload.get("source_campaign_id") == PINNED_CAMPAIGN_ID
             and payload.get("subject_contract") == review["manifest"]["subject"]
             and payload.get("source_results_root") == review["source_results_root"],
             "Export campaign/subject/source root differs")
    _require(datetime.fromisoformat(payload["created_at_utc"]).utcoffset().total_seconds() == 0,
             "Export timestamp is not UTC")
    _require(isinstance(payload.get("interpretation_limits"), list) and len(payload["interpretation_limits"]) == 9,
             "Missing exported interpretation limits")
    contracts = review["contracts"]
    clocks = payload.get("clock_rows")
    audits = payload.get("job_audits")
    primary = payload.get("primary_clean_sham_rows")
    _require(isinstance(clocks, list) and len(clocks) == 50 and isinstance(audits, list) and len(audits) == 50
             and isinstance(primary, list) and len(primary) == 10000, "Wrong observation support")
    clock_by_job = {r["job_id"]: r for r in clocks}
    audit_by_job = {r["job_id"]: r for r in audits}
    _require(set(clock_by_job) == set(audit_by_job) == set(contracts), "Duplicate/missing/foreign export jobs")
    primary_by_job = defaultdict(list)
    for row in primary:
        _require(row.get("job_id") in contracts and row.get("condition") in ("clean", "sham"),
                 "Unexpected primary label job")
        primary_by_job[row["job_id"]].append(row)
    expected_primary = {jid for jid, c in contracts.items() if c["job"]["condition"] in ("clean", "sham")}
    _require(set(primary_by_job) == expected_primary, "Incomplete clean/sham label cohort")
    primary_summaries, condition_counts, condition_outcomes = [], defaultdict(Counter), defaultdict(Counter)
    for jid, contract in contracts.items():
        audit, clock = audit_by_job[jid], clock_by_job[jid]
        job, summary = contract["job"], contract["summary"]
        full = job["condition"] in ("clean", "sham")
        _require(all(audit.get(k) == job[k] for k in ("job_id", "condition", "tester_rep")), "Foreign audit job")
        _require(audit.get("checkpoint_state_bytes_read") == 0, "Audit read checkpoint states")
        for key in ("event_chunks_read", "event_records_read", "recorded_commits", "recorded_execution_rows_read"):
            _integer(audit.get(key), key, 1)
        _require(audit["event_chunks_read"] <= audit["recorded_commits"] <= 1000,
                 "Recorded chunk/commit counts differ")
        _require(audit["recorded_execution_rows_read"] <= 500, "Export execution count exceeds cap")
        _require(audit.get("scope") == ("all_500_primary_executions" if full else
                 "verified_prefix_through_first_failure_not_complete_raw_journal_recheck"), "Audit scope differs")
        receipts, sessions, gaps = _validate_receipts(audit, contract)
        _validate_row(clock, contract, audit, receipts, sessions, clock=True)
        _require(clock["verified_failure"] is True and clock["execution_index"] == summary["TTF_execution_index"]
                 and clock["execution_index"] <= audit["recorded_execution_rows_read"], "First failure differs from frozen review")
        _require(clock["observation_cap"] == 500 and clock["right_censored"] is False
                 and clock["original_full_cohort_time_comparability_restored"] is False
                 and clock["clock_definition"] == CLOCK_DEFINITION, "Clock interpretation changed")
        _require(type(clock["clock_eligible"]) is bool and clock["timing_gaps"] == gaps
                 and clock["clock_eligible"] == (not bool(gaps)), "Clock/session-gap eligibility differs")
        _require(clock["eligible_ttf_seconds"] == (clock["cumulative_marginal_testing_seconds"] if not gaps else None)
                 and clock["eligibility_reason"] == ("no_unmatched_session_start_receipts" if not gaps else
                 "timing_gap_unmatched_session_start"), "Eligible clock differs from recorded marginal clock")
        if not full:
            _require(audit["symptoms_on_failing_games"] is None, "Fault prefix misreported as full label coverage")
            continue
        rows = primary_by_job[jid]
        _require(len(rows) == audit["recorded_execution_rows_read"] == 500
                 and audit["event_chunks_read"] == audit["recorded_commits"], "Incomplete full primary journal export")
        _require([r["execution_index"] for r in rows] == list(range(1, 501)), "Primary execution order differs")
        _require([r["event_index"] for r in rows] == sorted({r["event_index"] for r in rows}),
                 "Duplicate/unordered primary event")
        # execution_identity identifies an executed case/configuration, not its
        # chronological occurrence. Repeated cases legitimately reuse it. The
        # event_id/charged_index identify the 500 distinct recorded occurrences.
        execution_cases = {}
        for row in rows:
            _require(execution_cases.setdefault(row["execution_identity"], row["case_id"]) == row["case_id"],
                     "One execution identity refers to conflicting cases")
        prior_observed = prior_marginal = -1
        source_commits = {}
        for row in rows:
            _validate_row(row, contract, audit, receipts, sessions)
            _require(row["cumulative_observed_seconds"] >= prior_observed
                     and row["cumulative_marginal_testing_seconds"] >= prior_marginal,
                     "Primary cumulative clocks moved backwards")
            prior_observed, prior_marginal = row["cumulative_observed_seconds"], row["cumulative_marginal_testing_seconds"]
            src = row["source"]
            _require(source_commits.setdefault(src["events_path"], src["commit_id"]) == src["commit_id"],
                     "Exported chunk has inconsistent commit identity")
        failing = [r for r in rows if r["verified_failure"]]
        _require(len(failing) == summary["task_failures"]
                 and len({r["case_id"] for r in rows}) == summary["unique_start_cases"]
                 and len({r["case_id"] for r in failing}) == summary["unique_failing_start_cases"],
                 "Primary failure/distinct-start counts differ from frozen review")
        _require({k: clock[k] for k in ROW_FIELDS} == failing[0], "Clock and first primary failure differ")
        counts = Counter(label for row in failing for label in row["labels"] if label != "draw")
        _require(dict(counts) == audit["symptoms_on_failing_games"], "Symptom tally differs from read audit")
        outcomes = {key: sum(row[key] for row in rows) for key in FLAGS[1:]}
        condition_counts[job["condition"]].update(counts)
        condition_outcomes[job["condition"]].update(outcomes)
        primary_summaries.append({"job_id": jid, "condition": job["condition"], "tester_rep": job["tester_rep"],
                                  "eligible_games": 500, "failing_games": len(failing),
                                  "outcomes": outcomes, "symptom_counts": {s: counts[s] for s in SYMPTOMS}})
    expected_summary = {"clock_records": len(clocks), "eligible_clocks": sum(c["clock_eligible"] for c in clocks),
        "clock_records_with_timing_gaps": sum(not c["clock_eligible"] for c in clocks),
        "complete_primary_label_jobs": len(primary_by_job), "primary_label_records": len(primary),
        "event_chunks_read": sum(a["event_chunks_read"] for a in audits),
        "job_input_bytes_first_pass": sum(r["bytes"] for a in audits for r in a["input_receipts"])}
    _require(payload["summary"] == expected_summary, "Export support summary differs from its records")
    symptoms = {}
    for condition in ("clean", "sham"):
        counts, outcomes = condition_counts[condition], condition_outcomes[condition]
        failures = outcomes["task_loss"] + outcomes["illegal_action"]
        symptoms[condition] = {"n_jobs": 10, "eligible_games": 5000, "failing_games": failures,
            "counts": {s: counts[s] for s in SYMPTOMS}, "outcomes": dict(outcomes),
            "rates_per_failing_game": {s: counts[s] / failures if failures else None for s in SYMPTOMS}}
    clock_summary = {}
    for condition in CONDITIONS:
        values = [r["eligible_ttf_seconds"] for r in clocks if r["condition"] == condition and r["clock_eligible"]]
        clock_summary[condition] = {"n": len(values), "mean": statistics.mean(values) if values else None,
            "sd": statistics.stdev(values) if len(values) > 1 else None,
            "minimum": min(values) if values else None, "maximum": max(values) if values else None,
            "median": statistics.median(values) if values else None}
    verification = {"status": "verified_saved_export", "source_review_sha256": ARCHIVE_PINS["starla"],
        "observation_archive_sha256": PINNED_ARCHIVE_SHA256, "payload_sha256": PINNED_PAYLOAD_SHA256,
        **expected_summary, "native_scores_reconciled": len(primary) + 30,
        "fault_first_verdicts_reconciled": 30, "index_receipts_matched_to_frozen_review": 50,
        "raw_journal_bytes_in_export": False, "independent_episode_trace_replay": False,
        "full_fault_journals_reaudited": False, "full_timer_coverage_established": False,
        "cross_framework_time_comparability_restored": False, "experiments_executed": 0,
        "evidence_scope": "Pinned saved-export records and recorded read receipts reconciled with frozen review; raw source bytes are not included in this ZIP.",
        "clock_sampling": CLOCK_SAMPLING,
        "clock_marginal_above_observed_count": sum(c["marginal_exceeds_observed_seconds"] > 0 for c in clocks),
        "clock_max_marginal_above_observed_seconds": max(c["marginal_exceeds_observed_seconds"] for c in clocks)}
    return {"payload": payload, "verification_summary": verification, "clock_by_job": clock_by_job,
            "primary_by_job": dict(primary_by_job), "primary_job_summaries": primary_summaries,
            "symptoms_by_condition": symptoms, "clock_summary_by_condition": clock_summary}


def assert_verified_observations(observations):
    """Refuse fabricated/mutated payloads at downstream optional integration gates."""
    _require(isinstance(observations, dict) and isinstance(observations.get("payload"), dict),
             "Expected verified observation result")
    _require(_fingerprint(observations["payload"]) == PINNED_PAYLOAD_SHA256,
             "Observation payload changed after verification")
    summary = observations.get("verification_summary", {})
    _require(summary.get("status") == "verified_saved_export"
             and summary.get("observation_archive_sha256") == PINNED_ARCHIVE_SHA256
             and summary.get("payload_sha256") == PINNED_PAYLOAD_SHA256
             and summary.get("source_review_sha256") == ARCHIVE_PINS["starla"],
             "Observation verification provenance differs")
    return True


def load_observations(observation_zip, starla_zip):
    """Read and reconcile the exact reviewed supplement; never execute experiments."""
    payload, manifest = _read_export(observation_zip)
    result = _validate_payload(payload, manifest, _load_review(starla_zip))
    assert_verified_observations(result)
    return result
