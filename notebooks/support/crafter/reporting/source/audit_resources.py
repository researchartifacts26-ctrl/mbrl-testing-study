#!/usr/bin/env python3
"""Audit saved Crafter resource observations; never execute the subject or tester.

Usage: python audit_resources.py --source STUDY_DIR --out OUTPUT_DIR

The twelve expected hashes identify current saved copies in the 6 December 2026
missing-evidence export. They are not historical pre-execution commitments.
All quantiles describe recorded observations (linear interpolation, p*(n-1)).
No process CPU integral, campaign energy, or framework resource ranking is made.
"""
from __future__ import annotations

import argparse
import collections
import csv
from datetime import datetime
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import zipfile


EXPORT_MANIFEST_SHA256 = "e82238b52373614cb119f842c1d5f4efb6b46c5d85d7d1671f0ef0d2a4353213"
EXPECTED_PLAN_SHA256 = "d7c1b49e85c8c4b153f18528447bd9fd54e66fd65067ecc4adb7f1cb775223a9"
EXPECTED = {
    "20261125T022335Z_79537d57_worker_0.csv": ("5fb87b0f3ee757bb3ef05748bf8d14eabf18c829f3241caeb34b41fe21584b8b", 403933),
    "20261126T010238Z_902e079f_worker_0.csv": ("c0cbe77e2fb1784af308144497fb206bbe6076e9578b0607f535d42b07660bd0", 403948),
    "20261126T235757Z_d28b1180_worker_0.csv": ("9a2a756ae4b348838d2830cefcf167bf99e685ce2347d651932ab27cfe6a45d5", 404895),
    "20261127T222115Z_f3b7ad6e_worker_0.csv": ("7c9d6067e38d62e9b4c23145cb67f06927d7a66926a5e90ebc0e94d7b7b585e7", 403444),
    "20261128T221850Z_9bf2973d_worker_0.csv": ("d0aa958d4104cfe69b01d32c7298432f97867522647000998dcf5439ea7491f4", 403281),
    "20261129T212227Z_4cb70c6c_worker_0.csv": ("2e628666310e5d7a1a62d0e8dfc790eeb6c1547f35f96d5c63b0321480b23bfd", 402661),
    "20261130T204646Z_1d4e6073_worker_0.csv": ("929193789205e114261565322053ebd82f724b3755e7d6dd71b985a5343feeef", 406162),
    "20261201T210449Z_ee579404_worker_0.csv": ("5b5407fce15a3f9063df79f3dd1d9b28b2a5b9f464df1c3e26455eec17a95089", 403432),
    "20261202T202645Z_0171fd1d_worker_0.csv": ("10358da066c1f6cb0dc542c1ea0410450852a5173057e5d287b0728cf18e3f0c", 404378),
    "20261203T214900Z_d86efa9e_worker_0.csv": ("3bc54888b86d78ed1c39dc69c0ebb41946b2d5eb48aae2c82da6d521812f867c", 401258),
    "20261204T214227Z_3c5a02e1_worker_0.csv": ("9c2c8cc09fdac287739443d39e59a10f461cadc719a37189b7e9f09514a53ebd", 116611),
    "20261205T220519Z_595b4d48_worker_0.csv": ("6010cb3715aa624d159441bb2f969a05b2beefafa189460e17f23f6c5fded838", 75183),
}
FIELDS = ["utc", "elapsed_seconds", "child_pid", "host_load_1min",
          "host_memory_available_bytes", "host_memory_total_bytes",
          "process_tree_cpu_seconds", "process_tree_rss_bytes",
          "gpu_samples_json", "sample_seconds", "warnings"]
NUMERIC_FIELDS = [f for f in FIELDS if f not in {"utc", "gpu_samples_json", "warnings"}]
WINDOW_SCOPE = "Recorded worker_0 observation window; no run/framework/phase attribution; not a complete invocation or campaign duration"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def dump_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def dump_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def quantile(values, p):
    values = sorted(values)
    index = p * (len(values) - 1)
    left, right = math.floor(index), math.ceil(index)
    return values[left] + (values[right] - values[left]) * (index - left)


def stats(values, prefix):
    return {prefix + "_min": min(values), prefix + "_sample_mean": statistics.fmean(values),
            prefix + "_median": statistics.median(values), prefix + "_p95": quantile(values, .95),
            prefix + "_max": max(values)}


def load_json(source, relative, input_hashes):
    raw = (source / relative).read_bytes()
    input_hashes.append({"source_ref": relative, "sha256": sha256(raw), "bytes": len(raw)})
    return json.loads(raw)


def verify_export(export, source):
    """Optionally verify the delivered plan, manifest and enclosing resource part."""
    plan_raw = (export / "expected_plan.json").read_bytes()
    manifest_raw = (export / "final_evidence_manifest.json").read_bytes()
    if sha256(plan_raw) != EXPECTED_PLAN_SHA256 or sha256(manifest_raw) != EXPORT_MANIFEST_SHA256:
        raise ValueError("The supplied missing-evidence export is not this frozen export")
    plan, manifest = json.loads(plan_raw), json.loads(manifest_raw)
    planned = {r["path"] for r in plan["files"] if r["kind"] == "resource_sample"}
    expected = {"metadata/resource_samples/" + f for f in EXPECTED}
    if planned != expected:
        raise ValueError("Resource-plan path inventory differs")
    records = {r["path"]: r for r in manifest["files"] if r["kind"] == "resource_sample"}
    if set(records) != expected:
        raise ValueError("Resource-manifest path inventory differs")
    checked, parts = [], []
    for part in manifest["parts"]:
        path = export / part["path"]
        with zipfile.ZipFile(path) as archive:
            members = set(archive.namelist()) & expected
            if not members:
                continue
            part_raw = path.read_bytes()
            if sha256(part_raw) != part["sha256"] or len(part_raw) != part["size_bytes"]:
                raise ValueError("Resource ZIP part hash or size mismatch")
            receipts = [n for n in archive.namelist() if n.endswith("export_part_receipt.json")]
            if len(receipts) != 1:
                raise ValueError("Expected one resource-part receipt")
            receipt = json.loads(archive.read(receipts[0]))
            receipt_records = {r["path"]: r for r in receipt["files"] if r["kind"] == "resource_sample"}
            parts.append({"path": part["path"], "sha256": part["sha256"], "bytes": len(part_raw),
                          "resource_members_checked": len(members)})
            for member in sorted(members):
                if archive.namelist().count(member) != 1:
                    raise ValueError("Duplicate resource ZIP member")
                payload = archive.read(member)  # Also checks member CRC.
                record, part_record = records[member], receipt_records[member]
                digest, size = sha256(payload), len(payload)
                expected_hash, expected_size = EXPECTED[Path(member).name]
                ok = (digest == record["sha256"] == part_record["sha256"] == expected_hash
                      and size == record["size_bytes"] == part_record["size_bytes"] == expected_size
                      and payload == (source / member).read_bytes()
                      and record["status"] == "copied")
                if not ok:
                    raise ValueError("Resource export provenance mismatch: " + member)
                checked.append(member)
    if set(checked) != expected or len(checked) != len(expected):
        raise ValueError("Resource members missing or duplicated across parts")
    return {"supplied_export_checked": True, "expected_plan_sha256": sha256(plan_raw),
            "final_evidence_manifest_sha256": sha256(manifest_raw), "resource_paths": sorted(checked),
            "resource_parts": parts, "planned_manifest_receipt_zip_and_merged_bytes_match": True,
            "source_snapshot_scope": manifest["snapshot_scope"],
            "historical_payload_hash_available": False,
            "scope": "All twelve planned resources only; this check does not certify full historical campaign coverage"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--export", type=Path, help="Optional directory containing the recovered expected_plan.json, final_evidence_manifest.json and parts")
    args = parser.parse_args()
    source, out = args.source.resolve(), args.out.resolve()
    if source == out or source in out.parents:
        raise ValueError("--out must be outside --source; evidence is read-only")
    out.mkdir(parents=True, exist_ok=True)
    sample_dir = source / "metadata/resource_samples"
    found = {p.name for p in sample_dir.glob("*.csv")}
    checks, input_hashes = [], []
    for filename, (expected_hash, expected_size) in EXPECTED.items():
        path = sample_dir / filename
        raw = path.read_bytes() if path.is_file() else b""
        checks.append({"source_ref": "metadata/resource_samples/" + filename,
                       "exists": path.is_file(), "expected_sha256": expected_hash,
                       "sha256": sha256(raw) if path.is_file() else None,
                       "sha256_matches_current_export": path.is_file() and sha256(raw) == expected_hash,
                       "bytes": len(raw), "expected_bytes": expected_size,
                       "size_matches_current_export": path.is_file() and len(raw) == expected_size,
                       "historical_payload_hash_available": False})
    dump_csv(out / "resource_file_checks.csv", checks)
    if not all(r["sha256_matches_current_export"] and r["size_matches_current_export"] for r in checks):
        raise ValueError("Resource payload verification failed; see resource_file_checks.csv")
    export_check = (verify_export(args.export.resolve(), source) if args.export else {
        "supplied_export_checked": False,
        "expected_plan_sha256": EXPECTED_PLAN_SHA256,
        "final_evidence_manifest_sha256": EXPORT_MANIFEST_SHA256,
        "scope": "Merged resource bytes checked against the twelve current-export hashes embedded in the audit source; optional --export independently rechecks the delivered plan, receipts and ZIP part"})
    dump_json(out / "resource_export_provenance.json", export_check)
    windows, drops, gaps, intervals, all_observations = [], [], [], [], []
    ranges, gpu_groups, host_groups = [], collections.defaultdict(list), collections.defaultdict(list)
    for check in checks:
        relative = check["source_ref"]
        raw = (source / relative).read_bytes()
        input_hashes.append({"source_ref": relative, "sha256": check["sha256"], "bytes": len(raw)})
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8")))
        if reader.fieldnames != FIELDS:
            raise ValueError("Unexpected resource CSV schema: " + relative)
        rows = list(reader)
        if len(rows) < 2:
            raise ValueError("At least two observations required: " + relative)
        window_id = Path(relative).stem
        times, nums, gpus = [], [], []
        for i, row in enumerate(rows):
            timestamp = datetime.fromisoformat(row["utc"])
            if timestamp.utcoffset() is None:
                raise ValueError("Resource timestamp lacks a time zone")
            numeric = {k: float(row[k]) for k in NUMERIC_FIELDS}
            if not all(math.isfinite(v) and v >= 0 for v in numeric.values()):
                raise ValueError(f"Nonfinite or negative resource field: {relative}:{i+2}")
            if numeric["host_memory_available_bytes"] > numeric["host_memory_total_bytes"]:
                raise ValueError("Available host memory exceeds total")
            gpu = json.loads(row["gpu_samples_json"])
            if len(gpu) != 1:
                raise ValueError("This frozen audit expects one GPU observation per sample")
            gpu = gpu[0]
            for key in ("index", "utilization_percent", "memory_used_MiB", "memory_total_MiB", "power_W"):
                gpu[key] = float(gpu[key])
                if not math.isfinite(gpu[key]) or gpu[key] < 0:
                    raise ValueError("Invalid GPU telemetry value")
            if gpu["utilization_percent"] > 100 or gpu["memory_used_MiB"] > gpu["memory_total_MiB"]:
                raise ValueError("Out-of-range GPU telemetry")
            times.append(timestamp)
            nums.append(numeric)
            gpus.append(gpu)
            gpu_groups[gpu["name"]].append(gpu)
            host_groups[gpu["name"]].append(numeric)
            all_observations.append({"window_id": window_id, "source_ref": relative,
                "csv_row_number": i + 2, "utc": row["utc"], **numeric,
                "gpu_name": gpu["name"], "gpu_index": gpu["index"],
                **{"gpu_"+k: gpu[k] for k in ("utilization_percent", "memory_used_MiB", "memory_total_MiB", "power_W")},
                "warnings": row["warnings"]})
        if len({n["child_pid"] for n in nums}) != 1 or len({g["name"] for g in gpus}) != 1:
            raise ValueError("PID or GPU name changes inside an observation window")
        delta, clock_drift, sample_overhead = [], [], []
        for i in range(len(rows)):
            clock_drift.append((times[i] - times[0]).total_seconds() -
                               (nums[i]["elapsed_seconds"] - nums[0]["elapsed_seconds"]))
            if i == 0:
                continue
            dt = nums[i]["elapsed_seconds"] - nums[i-1]["elapsed_seconds"]
            utc_dt = (times[i] - times[i-1]).total_seconds()
            if dt <= 0 or utc_dt <= 0:
                raise ValueError("Non-increasing resource timestamps")
            delta.append(dt)
            sample_overhead.append(dt - 60.0 - nums[i-1]["sample_seconds"])
            intervals.append({"window_id": window_id, "from_csv_row": i+1,
                "to_csv_row": i+2, "elapsed_interval_seconds": dt,
                "utc_interval_seconds": utc_dt,
                "interval_exceeds_90s_descriptive_flag": dt > 90,
                "interval_exceeds_120s_descriptive_flag": dt > 120})
            change = nums[i]["process_tree_cpu_seconds"] - nums[i-1]["process_tree_cpu_seconds"]
            if change < 0:
                drops.append({"window_id": window_id, "source_ref": relative,
                    "from_csv_row": i+1, "to_csv_row": i+2,
                    "from_utc": rows[i-1]["utc"], "to_utc": rows[i]["utc"],
                    "cpu_counter_before_seconds": nums[i-1]["process_tree_cpu_seconds"],
                    "cpu_counter_after_seconds": nums[i]["process_tree_cpu_seconds"],
                    "cpu_counter_change_seconds": change,
                    "interpretation": "A live-process sum can decrease when children exit; do not treat this as cumulative CPU accounting or assume a timer reset"})
        gpu_name = gpus[0]["name"]
        span = (times[-1] - times[0]).total_seconds()
        ranges.append((times[0], times[-1], window_id))
        window = {"window_id": window_id, "source_ref": relative, "sha256": check["sha256"],
            "observations": len(rows), "start_utc": rows[0]["utc"], "end_utc": rows[-1]["utc"],
            "span_hours": span/3600, "elapsed_span_seconds": nums[-1]["elapsed_seconds"]-nums[0]["elapsed_seconds"],
            "interval_seconds_min": min(delta), "interval_seconds_median": statistics.median(delta),
            "interval_seconds_p95": quantile(delta, .95), "interval_seconds_max": max(delta),
            "intervals_exceeding_90s": sum(d > 90 for d in delta),
            "intervals_exceeding_120s": sum(d > 120 for d in delta),
            "max_absolute_utc_elapsed_drift_seconds": max(map(abs, clock_drift)),
            "child_pid": int(nums[0]["child_pid"]), "gpu_name": gpu_name,
            "gpu_memory_total_MiB": gpus[0]["memory_total_MiB"],
            **stats([g["utilization_percent"] for g in gpus], "gpu_utilization_percent"),
            **stats([g["memory_used_MiB"] for g in gpus], "gpu_memory_used_MiB"),
            **stats([g["power_W"] for g in gpus], "gpu_power_W"),
            **stats([n["process_tree_rss_bytes"]/2**30 for n in nums], "process_tree_rss_GiB"),
            **stats([n["host_load_1min"] for n in nums], "host_load_1min"),
            "host_memory_total_bytes": nums[0]["host_memory_total_bytes"],
            "host_memory_total_distinct_values": len({n["host_memory_total_bytes"] for n in nums}),
            "host_memory_available_bytes_min": min(n["host_memory_available_bytes"] for n in nums),
            "cpu_counter_first_seconds": nums[0]["process_tree_cpu_seconds"],
            "cpu_counter_last_seconds": nums[-1]["process_tree_cpu_seconds"],
            "cpu_counter_max_seconds": max(n["process_tree_cpu_seconds"] for n in nums),
            "cpu_counter_decreases": sum(d["window_id"] == window_id for d in drops),
            "warnings_rows": sum(bool(r["warnings"].strip()) for r in rows),
            "sample_seconds_median": statistics.median(n["sample_seconds"] for n in nums),
            "sample_seconds_max": max(n["sample_seconds"] for n in nums),
            "wait60_plus_sample_residual_seconds_max": max(sample_overhead),
            "scope": WINDOW_SCOPE}
        windows.append(window)
    ranges.sort()
    union_seconds, cursor = 0.0, ranges[0][0]
    for first, last, window_id in ranges:
        if first > cursor:
            if cursor != ranges[0][0]:
                gaps.append({"previous_observed_end_utc": cursor.isoformat(), "next_observed_start_utc": first.isoformat(),
                             "gap_hours": (first-cursor).total_seconds()/3600, "next_window_id": window_id})
            cursor = first
        if last > cursor:
            union_seconds += (last-cursor).total_seconds()
            cursor = last
    span_seconds = (ranges[-1][1] - ranges[0][0]).total_seconds()
    sum_window_seconds = sum((last-first).total_seconds() for first, last, _ in ranges)
    aggregate = []
    for gpu_name, samples in sorted(gpu_groups.items()):
        host = host_groups[gpu_name]
        aggregate.append({"gpu_name": gpu_name,
            "windows": sum(w["gpu_name"] == gpu_name for w in windows), "observations": len(samples),
            "sum_observed_window_hours": sum(w["span_hours"] for w in windows if w["gpu_name"] == gpu_name),
            **stats([g["utilization_percent"] for g in samples], "gpu_utilization_percent"),
            **stats([g["memory_used_MiB"] for g in samples], "gpu_memory_used_MiB"),
            **stats([g["power_W"] for g in samples], "gpu_power_W"),
            **stats([n["process_tree_rss_bytes"]/2**30 for n in host], "process_tree_rss_GiB"),
            "scope": "Descriptive pooled recorded observations by device name; not time-integrated, not independent trials, not device-performance comparison"})
    profile = load_json(source, "metadata/profile.json", input_hashes)
    effective = load_json(source, "metadata/effective_config.json", input_hashes)
    launch = load_json(source, "metadata/launch_worker_0.json", input_hashes)
    progress = load_json(source, "metadata/progress_worker_0.json", input_hashes)
    hardware = []
    for relative, h in [("metadata/profile.json", profile["hardware"]),
                         ("metadata/effective_config.json", effective["runtime_hardware"])]:
        hardware.append({"source_ref": relative, "hardware_id": h.get("hardware_id"),
            "gpu": h.get("gpu"), "cpu_count": h.get("cpu_count"), "python": h.get("python"),
            "scope": "Saved metadata record; CPU count and hardware ID not measured in resource CSVs"})
    summaries = [load_json(source, str(p.relative_to(source)), input_hashes)
                 for p in sorted((source / "reviews/live_v2/runs").glob("*/*/summary.json"))]
    costs = []
    for scope, selected in [("all_recorded", summaries), ("production", [s for s in summaries if s["stage"] == "production"])]:
        costs.append({"scope": scope, "runs": len(selected),
            "execution_call_hours": sum(s["observed_execution_call_seconds"] for s in selected)/3600,
            "invocation_lower_bound_hours": sum(s["observed_invocation_seconds_lower_bound"] for s in selected)/3600,
            "invocation_timing_complete_runs": sum(bool(s["invocation_timing_complete"]) for s in selected),
            "reporting_tail_unrecorded_runs": sum(bool(s["reporting_tail_unrecorded"]) for s in selected),
            "closed_recorded_session_snapshot_runs": sum(bool(s["recorded_session_snapshots_closed"]) for s in selected),
            "known_total_invocation_seconds_runs": sum(s["total_invocation_seconds"] is not None for s in selected),
            "reported_hardware_ids": dict(collections.Counter(s["hardware_id"] for s in selected)),
            "comparison_to_observation_windows": "Different scopes; not additive, not an attribution map or coverage denominator"})
    latest = max(windows, key=lambda w: w["end_utc"])
    reconciliation = {"recorded_costs": costs,
        "latest_sample_window_span_seconds": latest["span_hours"]*3600,
        "latest_launcher_phase_elapsed_seconds_observed": launch.get("elapsed_seconds_observed"),
        "latest_launcher_elapsed_time_scope": launch.get("elapsed_time_scope"),
        "progress_heartbeat_utc": progress.get("heartbeat_at"),
        "latest_resource_observation_utc": latest["end_utc"],
        "seconds_from_last_resource_observation_to_latest_saved_heartbeat":
            (datetime.fromisoformat(progress["heartbeat_at"])-datetime.fromisoformat(latest["end_utc"])).total_seconds(),
        "interpretation": "The saved heartbeat is later than the last sample, and the launcher phase clock differs from the observation window. No exact interval-to-run/phase crosswalk is present in these CSVs. Neither discrepancy reconstructs missing costs."}
    summary = {"schema": "crafter_resource_observation_audit_v1", "configuration": "dreamer_V3_Crafter",
        "study_id": "dreamerv3_crafter_revision_v2_h250", "expected_resource_files": len(EXPECTED),
        "verified_resource_files": len(checks), "extra_unanalyzed_resource_filenames": sorted(found-set(EXPECTED)),
        "current_export_manifest_sha256": EXPORT_MANIFEST_SHA256,
        "expected_plan_sha256": EXPECTED_PLAN_SHA256, "historical_payload_hashes_available": False,
        "observations": len(all_observations), "gpu_window_counts": dict(collections.Counter(w["gpu_name"] for w in windows)),
        "first_observation_utc": ranges[0][0].isoformat(), "last_observation_utc": ranges[-1][1].isoformat(),
        "observed_window_union_hours": union_seconds/3600, "sum_observed_window_hours": sum_window_seconds/3600,
        "overlap_hours": (sum_window_seconds-union_seconds)/3600,
        "calendar_span_hours_between_first_and_last_observation": span_seconds/3600,
        "between_window_unobserved_hours_in_that_span": (span_seconds-union_seconds)/3600,
        "between_window_gap_count": len(gaps),
        "interval_seconds_min": min(i["elapsed_interval_seconds"] for i in intervals),
        "interval_seconds_median": statistics.median(i["elapsed_interval_seconds"] for i in intervals),
        "interval_seconds_max": max(i["elapsed_interval_seconds"] for i in intervals),
        "intervals_exceeding_90s": sum(i["interval_exceeds_90s_descriptive_flag"] for i in intervals),
        "intervals_exceeding_120s": sum(i["interval_exceeds_120s_descriptive_flag"] for i in intervals),
        "cpu_counter_decrease_count": len(drops), "windows_with_cpu_counter_decreases": len({d["window_id"] for d in drops}),
        "warnings_rows": sum(w["warnings_rows"] for w in windows),
        "all_schema_numeric_range_timestamp_checks_passed": True,
        "quantile_method": "Sort values; linearly interpolate at p*(n-1). Quantiles and means are over recorded observations, not a time-integrated process.",
        "interval_gap_flags": "90s and 120s are retrospective descriptive checks, not a preregistered acceptance rule.",
        "scope": WINDOW_SCOPE, "environment_executions": 0, "native_algorithms_executed": False,
        "complete_historical_resource_coverage_certified": False,
        "complete_invocation_timing_certified": False, "campaign_makespan_seconds": None,
        "cumulative_cpu_hours": None, "campaign_energy_kWh": None, "billing_cost": None,
        "resource_ranking_by_framework": None}
    dump_csv(out / "S26_resource_windows.csv", windows)
    dump_csv(out / "resource_gpu_observation_summary.csv", aggregate)
    dump_csv(out / "resource_observations.csv", all_observations)
    dump_csv(out / "resource_intervals.csv", intervals)
    dump_csv(out / "resource_cpu_counter_decreases.csv", drops)
    dump_csv(out / "resource_between_window_gaps.csv", gaps)
    dump_csv(out / "resource_hardware_metadata.csv", hardware)
    dump_csv(out / "resource_input_hashes.csv", input_hashes)
    dump_json(out / "resource_audit_summary.json", summary)
    dump_json(out / "resource_cost_scope_reconciliation.json", reconciliation)
    report = f'''# Saved resource observation audit

All {len(EXPECTED)} requested resource CSVs match the current missing-evidence export hashes and sizes. They contain {len(all_observations):,} observations in {len(windows)} worker_0 windows. The hashes authenticate these recovered copies, not a historical pre-execution snapshot. The original missing-file gap is closed for this explicit set.

The first observation is {summary['first_observation_utc']} and the last is {summary['last_observation_utc']}. The union of the first-to-last intervals in each file is {union_seconds/3600:.6f} hours, with {(sum_window_seconds-union_seconds)/3600:.6f} hours of overlap. This is sampled-window coverage, not measured continuous GPU work or campaign makespan. The {span_seconds/3600:.6f}-hour calendar envelope includes {(span_seconds-union_seconds)/3600:.6f} hours between those windows. No values are imputed across the {len(gaps)} gaps or outside the observed endpoints.

## What the observations support

Eight windows report NVIDIA L4 and four report Tesla T4. The files therefore directly confirm mixed device names within the sampled periods. They do not contain CPU counts, hardware hashes, run IDs, framework labels, stages, conditions or phase boundaries. The profile and effective-configuration metadata remain separate records. A matching GPU name alone does not prove their CPU count or hardware hash applies to every window. The evaluated online-analysis source obtains summary hardware_id from the current configuration; that field is not a per-session hardware history.

All recorded timestamps increase within their files and numeric fields are finite and in the checked ranges. The observed intervals range from {summary['interval_seconds_min']:.6f} to {summary['interval_seconds_max']:.6f} seconds (median {summary['interval_seconds_median']:.6f}). There are {summary['intervals_exceeding_90s']} intervals above 90 seconds and {summary['intervals_exceeding_120s']} above 120 seconds. These are descriptive checks. Zero recorded warning rows does not establish that every process was observed: the recovered launcher skips individual process lookup errors without logging them.

S26 reports medians, 95th percentiles, means and maxima of recorded device utilization and memory observations. They are valid descriptive summaries of these samples. Sample maxima are not continuous peaks. The device telemetry is read by a GPU-level nvidia-smi query, so it is not isolated to one test or framework. Pooling the observations by device gives a description of the collected windows, not a controlled comparison of the two GPUs. Zero utilization at every sampled instant in the last window does not establish zero GPU work between observations. Host load is a host load observation, not a CPU-utilization percentage. Process-tree RSS is the sum of observed live-process RSS, not unique physical memory assigned to the campaign.

## Why CPU totals and energy are not reconstructed

There are {len(drops)} decreases in the process_tree_cpu_seconds field across all {len(windows)} files. The recovered Continue notebook sampler sums user plus system time over the launcher child and its currently live descendants at each observation. A child can disappear from that sum when it exits. A decrease is therefore not evidence of a timer reset, and the last value is not an account of all CPU time used. Summing positive increments also loses or misallocates work as processes enter and leave. No cumulative CPU hours or CPU-utilization ranking is reported.

Interpolating adjacent power readings could produce an approximate GPU-device energy integral over each observed window, under an extra interpolation assumption. It would omit unobserved intervals, endpoints, CPU/host power and process attribution. The CSVs do not validate those assumptions. This audit keeps power as sampled descriptive readings and does not report campaign energy, billing cost or a complete utilization integral.

## Relationship to invocation accounting

The saved summaries still record {costs[0]['execution_call_hours']:.6f} execution-call hours and {costs[0]['invocation_lower_bound_hours']:.6f} invocation lower-bound hours across {costs[0]['runs']} runs. Production accounts for {costs[1]['execution_call_hours']:.6f} and {costs[1]['invocation_lower_bound_hours']:.6f} hours respectively. These scopes are nested; do not add them. The resource-window duration is another scope and is not added to either total. It cannot be used as their coverage denominator.

All {costs[0]['runs']} invocation-completeness flags remain false and all summaries mark an unrecorded reporting tail. The latest observation precedes the saved heartbeat by {reconciliation['seconds_from_last_resource_observation_to_latest_saved_heartbeat']:.6f} seconds. The latest resource-window span is {reconciliation['latest_sample_window_span_seconds']:.6f} seconds; the launch receipt records {reconciliation['latest_launcher_phase_elapsed_seconds_observed']:.6f} seconds for its stated runner phase. These are different clocks and scopes. The recovered samples do not reconstruct complete setup, finalization, export or later session tails. No complete historical resource coverage, makespan, per-framework resource ranking or timing inference is claimed.

## Source and reproduction scope

Run `python audit_resources.py --source STUDY_DIR --out OUTPUT_DIR`. Add `--export MISSING_EXPORT_DIRECTORY` to independently recheck the delivered plan, manifest, part receipt, ZIP hash, member CRCs and merged payload equality. The audit reads CSV/JSON/ZIP evidence only. It does not import the evaluated package, train an agent, execute a native method or step an environment. Inputs and outputs are hashed. The expected twelve resource hashes were taken from final_evidence_manifest.json SHA256 {EXPORT_MANIFEST_SHA256}, plan SHA256 {EXPECTED_PLAN_SHA256}.

Sampler interpretation was checked against the separately recovered DreamerV3_Crafter_Continue_v2_H250.ipynb, SHA256 d7da11eb283760f6692b39e6dbcc98da60c8ee01cfc105b676d5cf737db3b49f, code cell 12, extracted-cell SHA256 1d9edc77f8106ef4f29a5bc9539e6383d9707a3271f8e85c42bebd046b73669d. Its schema and algorithm match the CSVs. This notebook is a recovered launcher reference; the CSVs do not bind each historical execution to that notebook hash. CPU-counter nonmonotonicity is independently established from the CSV values themselves. The authenticated evaluated source crafter_revision/online_analysis_v2.py, summary(), supplies the invocation-tail and hardware-ID semantics.
'''
    (out / "resource_findings.md").write_text(report, encoding="utf-8")
    outputs = [{"path": p.name, "bytes": p.stat().st_size, "sha256": sha256(p.read_bytes())}
               for p in sorted(out.iterdir()) if p.is_file() and p.name != "resource_audit_manifest.json"]
    dump_json(out / "resource_audit_manifest.json", {"schema": "crafter_resource_audit_outputs_v1",
        "analysis_code_sha256": sha256(Path(__file__).read_bytes()), "outputs": outputs,
        "environment_executions": 0, "native_algorithms_executed": False,
        "source_read_only": True, "complete_historical_resource_coverage_certified": False})
    print(json.dumps({"verified_resource_files": len(checks), "observations": len(all_observations),
                      "window_union_hours": union_seconds/3600, "cpu_counter_decreases": len(drops),
                      "output": str(out)}, indent=2))


if __name__ == "__main__":
    main()
