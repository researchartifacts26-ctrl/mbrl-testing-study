"""Analysis-only reduction of the frozen Taxi campaign with bounded trace memory.

Execution journals are read-only. Per-unit derived shards are committed to the
analysis folder, so a later invocation can verify and reuse completed work.
"""

import csv
import gc
import gzip
import json
from pathlib import Path
import resource
import time
import uuid

import analysis as original
from study_io import digest, file_hash, utc_now, write_json
from streaming_units import read_unit_stream, derive_unit_stream


ANALYSIS_ID = "analysis_streaming_v1"
LARGE_TABLES = {"episode": "episode_index.csv.gz", "curve": "coverage_progress.csv.gz",
                "alarm": "native_decisions.csv.gz", "pair": "matched_counterfactuals.csv.gz"}


def progress(message):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"[{utc_now()}] {message} | peak worker RAM {peak:.0f} MiB", flush=True)


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


class RowShards:
    def __init__(self, directory, kinds):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.files = {kind: gzip.open(self.directory / (kind + ".jsonl.gz"), "wt",
                                     encoding="utf-8", compresslevel=3) for kind in kinds}
        self.fields = {kind: {} for kind in kinds}
        self.counts = {kind: 0 for kind in kinds}

    def emit(self, kind, row):
        self.fields[kind].update(dict.fromkeys(row))
        self.files[kind].write(json.dumps(row, ensure_ascii=False, allow_nan=False,
                                         separators=(",", ":")) + "\n")
        self.counts[kind] += 1

    def close(self):
        for stream in self.files.values():
            stream.close()

    def descriptors(self):
        self.close()
        return {kind: {"file": kind + ".jsonl.gz", "count": self.counts[kind],
                       "fields": list(self.fields[kind]),
                       "sha256": file_hash(self.directory / (kind + ".jsonl.gz"))}
                for kind in self.files}


def source_files(directory, root):
    """Inputs that determine one unit's rows, including timing and census data."""
    paths = [directory / "subject.json"]
    paths.extend(sorted((directory / "records").glob("batch_*.json.gz")))
    paths.extend(sorted((directory / "invocations").glob("*.json")))
    if (directory / "summary.json").exists():
        paths.append(directory / "summary.json")
    subject = json.loads((directory / "subject.json").read_text())
    primary_q = subject["definition"].get("primary_q_sha256")
    if primary_q:
        census = root / "reference" / primary_q / "census.json"
        if census.exists():
            paths.append(census)
    return sorted(set(paths))


def snapshot(paths, project):
    facts, small_hashes = {}, {}
    for path in paths:
        stat = path.stat()
        key = str(path.relative_to(project))
        facts[key] = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        if not path.name.startswith("batch_"):
            small_hashes[key] = file_hash(path)
    return {"files": facts, "small_file_hashes": small_hashes}


def load_cache(directory, expected_key, project):
    receipt = directory / "result.json"
    if not receipt.exists():
        return None
    saved = json.loads(receipt.read_text())
    payload = saved["payload"]
    if saved["sha256"] != digest(payload) or payload["cache_key"] != expected_key:
        raise ValueError(f"Derived cache checksum/identity failed: {receipt}")
    # File metadata only locates a candidate. Reuse always verifies bytes.
    last_notice = time.monotonic()
    for index, (name, expected) in enumerate(payload["input_hashes"].items(), 1):
        if file_hash(project / name) != expected:
            raise ValueError(f"Previously analyzed evidence changed: {name}")
        if time.monotonic() - last_notice >= 30:
            progress(f"  Verifying cached inputs: {index}/{len(payload['input_hashes'])} files")
            last_notice = time.monotonic()
    for desc in payload["shards"].values():
        if file_hash(directory / desc["file"]) != desc["sha256"]:
            raise ValueError(f"Derived shard checksum failed: {directory / desc['file']}")
    payload["cache_directory"] = str(directory)
    return payload


def commit_cache(staging, target, payload):
    write_json(staging / "result.json", {"sha256": digest(payload), "payload": payload})
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        # A prior killed write has no committed receipt. It is derived data.
        if (target / "result.json").exists():
            raise FileExistsError(f"Another analysis committed this unit: {target}")
        target.rename(target.with_name(target.name + ".unfinished_" + uuid.uuid4().hex[:8]))
    staging.rename(target)
    payload["cache_directory"] = str(target)
    return payload


def census_metrics(metric, subject, root):
    path = root / "reference" / subject["primary_q_sha256"] / "census.json"
    if not path.exists():
        return
    saved = json.loads(path.read_text())
    if saved["sha256"] != digest(saved["payload"]):
        raise ValueError("Reference census checksum mismatch during analysis")
    states = saved["payload"]["states"]
    failures = [states[str(state)] for state in original.RESET_STATES if states[str(state)]["failure"]]
    types = {label for row in failures for label in row["failure_types"]}
    metric.update(reference_failing_reset_states=len(failures),
                  failure_scenario_recall=(metric["distinct_failing_starts"] / len(failures)
                      if failures and metric["distinct_failing_starts"] is not None else None),
                  reference_failure_types=sorted(types),
                  reference_failure_type_coverage=(len(set(metric["failure_types"]) & types) / len(types)
                      if types and metric["common_subject_episodes"] else None))


def reduce_native(project, root, unit, campaign_fingerprint, analysis_fingerprint,
                  cache_root, require_policy_origin, config):
    from streaming_derived import UnitDerived
    directory = root / "runs" / unit["condition"] / original.slug(unit["framework"]) / f"run_{unit['run']:02d}"
    if not (directory / "subject.json").exists():
        return None
    paths = source_files(directory, root)
    before = snapshot(paths, project)
    key = digest({"analysis": analysis_fingerprint, "unit": unit, "inputs": before})
    target = cache_root / "native" / unit["condition"] / original.slug(unit["framework"]) / f"run_{unit['run']:02d}" / key
    cached = load_cache(target, key, project)
    if cached is not None:
        progress("  Reused verified per-unit analysis")
        return cached
    staging = target.with_name(key + ".partial_" + uuid.uuid4().hex[:8])
    writer = RowShards(staging, ("episode", "curve", "alarm"))
    derived = UnitDerived()
    data = read_unit_stream(directory, {"fingerprint": campaign_fingerprint, **unit})
    last_notice = time.monotonic()
    seen = 0

    def emit(kind, row):
        nonlocal last_notice, seen
        writer.emit(kind, row)
        derived.consume(kind, row)
        if kind == "episode":
            seen += 1
        if time.monotonic() - last_notice >= 30:
            progress(f"  {unit['framework']} / {unit['condition']} / {unit['run']:02d}: {seen:,} episodes read")
            last_notice = time.monotonic()

    try:
        metric, diversity = derive_unit_stream(unit, data, emit,
                                               require_policy_origin=require_policy_origin)
        journal = data["journal"]
        if not journal.verified:
            raise RuntimeError("Journal reduction stopped before full validation")
        summary = None
        if journal.complete:
            committed = (journal.last_state or {}).get("native_summary")
            summary_path = directory / "summary.json"
            summary = json.loads(summary_path.read_text()) if summary_path.exists() else committed
            if summary is not None and committed is not None and summary != committed:
                raise ValueError("Native summary does not match its committed completion evidence")
        census_metrics(metric, data["subject"], root)
        hashes = dict(before["small_file_hashes"])
        hashes.update({str(Path(name).relative_to(project)): value for name, value in journal.file_hashes.items()})
        if source_files(directory, root) != paths or snapshot(paths, project) != before:
            raise ValueError(f"Unit inputs changed while being read; rerun analysis after its writer finishes: {directory}")
        payload = {"cache_key": key, "unit": unit, "metric": metric, "diversity": diversity,
                   "summary": summary, "derived": derived.finish(metric, summary or {}, config),
                   "complete": bool(journal.complete), "input_hashes": hashes,
                   "journal_hashes": {str(Path(name).relative_to(project)): value
                                      for name, value in journal.file_hashes.items()},
                   "shards": writer.descriptors(), "last_event_index": journal.next_index,
                   "last_payload_sha256": journal.previous_hash}
        return commit_cache(staging, target, payload)
    finally:
        writer.close()


def reduce_counterfactual(project, root, subject_path, campaign_fingerprint,
                          analysis_fingerprint, cache_root):
    directory = subject_path.parent
    subject = json.loads(subject_path.read_text())
    identity = subject["definition"]["identity"]
    if identity["fingerprint"] != campaign_fingerprint:
        raise ValueError("Foreign counterfactual study")
    paths = source_files(directory, root)
    before = snapshot(paths, project)
    key = digest({"analysis": analysis_fingerprint, "identity": identity, "inputs": before})
    target = cache_root / "counterfactual" / key
    cached = load_cache(target, key, project)
    if cached is not None:
        progress("  Reused verified counterfactual analysis")
        return cached
    staging = target.with_name(key + ".partial_" + uuid.uuid4().hex[:8])
    writer = RowShards(staging, ("pair",))
    data = read_unit_stream(directory, identity)
    count = induced = inherited = 0
    try:
        for record in data["journal"].events():
            if record["record_type"] == "decision":
                writer.emit("pair", record)
                count += 1
                induced += record["induced_failure"]
                inherited += record["inherited_failure"]
        journal = data["journal"]
        detection = {"framework": identity["framework"].replace("CounterfactualValidation_", ""),
                     "condition": identity["condition"], "run": identity["run"],
                     "complete": journal.complete, "validated_pairs": count,
                     "new_failing_episodes": induced, "inherited_failing_episodes": inherited,
                     "detected_observable_internal_fault": bool(induced),
                     "intervention_scope": "matched_planning_exposure_subject_under_the_actual_test_rule",
                     "native_alarm_claim": False}
        hashes = dict(before["small_file_hashes"])
        hashes.update({str(Path(name).relative_to(project)): value for name, value in journal.file_hashes.items()})
        if source_files(directory, root) != paths or snapshot(paths, project) != before:
            raise ValueError(f"Counterfactual inputs changed while being read: {directory}")
        payload = {"cache_key": key, "detection": detection, "input_hashes": hashes,
                   "shards": writer.descriptors(), "last_event_index": journal.next_index,
                   "last_payload_sha256": journal.previous_hash}
        return commit_cache(staging, target, payload)
    finally:
        writer.close()


def merge_shards(path, records, kind):
    selected = [item for item in records if kind in item["shards"]]
    fields = list(dict.fromkeys(field for item in selected for field in item["shards"][kind]["fields"]))
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    count = 0
    with gzip.open(temporary, "wt", encoding="utf-8", newline="", compresslevel=3) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for item in selected:
            desc = item["shards"][kind]
            actual = 0
            for row in read_rows(Path(item["cache_directory"]) / desc["file"]):
                normalized = {key: json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
                              if isinstance(value, (dict, list, tuple)) else value for key, value in row.items()}
                writer.writerow(normalized)
                actual += 1
            if actual != desc["count"]:
                raise ValueError("Derived row count differs from its cache receipt")
            count += actual
    temporary.replace(path)
    return count


def save_small(path, rows):
    """Preserve the original pandas serialization for compact aggregate tables."""
    suffix = "".join(path.suffixes)
    temporary = path.with_name(path.stem + "." + uuid.uuid4().hex + suffix)
    original.save_table(temporary, rows)
    temporary.replace(path)


def analyze(project, study_id, analysis_audit, execution_errata):
    from campaign import expected_units
    from streaming_derived import finalize_derived, draw_coverage_figures
    from streaming_costs import cost_tables
    from inferential_statistics import compare_runs, compare_fault_detection, summarize_runs
    from learning_frameworks import finalize_learning_assays
    project = Path(project)
    root = project / "results/taxi/dynaq" / study_id
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["fingerprint"] != digest(manifest["definition"]):
        raise ValueError("Campaign manifest checksum mismatch")
    config = manifest["definition"]["config"]
    planned = expected_units(config)
    units_path = root / "expected_units.json"
    catalogue_path = root / "fault_catalogue.json"
    global_sources = {str(path): file_hash(path) if path.exists() else None
                      for path in (manifest_path, units_path, catalogue_path)}
    units = json.loads(units_path.read_text()) if units_path.exists() else planned
    if units != planned:
        raise ValueError("Expected campaign units changed")
    output = project / "statistical_analysis/taxi" / study_id / ANALYSIS_ID
    figures = project / "artifacts/taxi" / study_id / ANALYSIS_ID
    output.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    started = utc_now()
    write_json(output / "analysis_status.json", {"status": "running", "started_at": started,
               "analysis_id": ANALYSIS_ID, "analysis_audit": analysis_audit,
               "execution_errata": execution_errata})
    fingerprint = digest({"analysis_audit": analysis_audit, "execution_errata": execution_errata})
    caches, coverage, run_rows, diversity, summaries = [], [], [], [], []
    for index, unit in enumerate(units, 1):
        progress(f"Native unit {index}/{len(units)}: {unit['condition']} / {unit['framework']} / repetition {unit['run']:02d}")
        item = reduce_native(project, root, unit, manifest["fingerprint"], fingerprint,
                             output / "cache", manifest["definition"].get("schema_version", 1) >= 3, config)
        summary = item["summary"] if item is not None else None
        coverage.append({**unit, "recorded": item is not None, "complete": bool(item and item["complete"]),
                         "framework_status": "native_assay_with_documented_Taxi_scope",
                         "native_status": summary.get("status", "complete") if summary else "pending",
                         "native_variant": summary.get("variant") if summary else None})
        if item is not None:
            caches.append(item)
            run_rows.append(item["metric"])
            diversity.extend(item["diversity"])
            if summary is not None:
                summaries.append(summary)
        gc.collect()
    counterfactuals = []
    subjects = sorted((root / "counterfactual_validation").glob("*/*/run_*/subject.json"))
    for index, path in enumerate(subjects, 1):
        progress(f"Counterfactual unit {index}/{len(subjects)}: {path.parent.relative_to(root)}")
        counterfactuals.append(reduce_counterfactual(project, root, path, manifest["fingerprint"],
                                                    fingerprint, output / "cache"))
        gc.collect()
    detection = [item["detection"] for item in counterfactuals]
    save_small(output / "framework_run_coverage.csv", coverage)
    save_small(output / "run_metrics.csv", run_rows)
    save_small(output / "failure_diversity.csv", diversity)
    save_small(output / "mbrl_detection_by_run.csv", detection)
    row_counts = {}
    for kind, name in LARGE_TABLES.items():
        progress(f"Writing {name} from verified per-unit shards")
        row_counts[kind] = merge_shards(output / name, counterfactuals if kind == "pair" else caches, kind)
    catalogue = json.loads(catalogue_path.read_text()) if catalogue_path.exists() else []
    save_small(output / "fault_catalogue.csv", [
        {key: value for key, value in row.items() if key not in {"subject_census", "reference_census"}}
        for row in catalogue])
    progress("Finalizing native mutation populations with the recorded finite-GLM correction")
    native = finalize_learning_assays(summaries, required_runs=config["repetitions"])
    write_json(output / "mutation_native_analysis.json", native)
    for name, rows in native.items():
        if isinstance(rows, list):
            save_small(output / (name + ".csv"), rows)
    progress("Calculating original run-level statistics")
    comparisons = compare_runs(run_rows, config)
    aggregates = summarize_runs(run_rows, n_resamples=config["statistics"]["bootstrap_samples"], seed=config["master_seed"])
    save_small(output / "run_aggregates.csv", aggregates)
    save_small(output / "pairwise_statistics.csv", comparisons)
    run_lookup = {(row["framework"], row["condition"], row["run"]): row for row in run_rows}
    diversity_aggregates = []
    for label in original.FAILURE_TYPES:
        per_run = [{**row, "complete": run_lookup[(row["framework"], row["condition"], row["run"])]["complete"]}
                   for row in diversity if row["failure_type"] == label]
        values = summarize_runs(per_run, n_resamples=config["statistics"]["bootstrap_samples"],
                                seed=config["master_seed"], metrics=("failure_episodes", "eligible_episodes",
                                "prevalence_over_episodes", "prevalence_over_failures"))
        diversity_aggregates.extend({**row, "failure_type": label, "multi_label": True} for row in values)
    save_small(output / "failure_diversity_aggregates.csv", diversity_aggregates)
    save_small(output / "mbrl_detection_statistics.csv", compare_fault_detection(detection, run_rows, config))
    progress("Calculating native endpoints, failure diversity and reviewer tables")
    derived = finalize_derived([item["derived"] for item in caches], run_rows, detection, catalogue, config)
    for name, rows in derived.items():
        save_small(output / (name + ".csv"), rows)
    progress("Reading cost receipts without retaining trajectories")
    costs = cost_tables(project, study_id, progress=progress)
    for name, rows in costs.items():
        save_small(output / (name + ".csv"), rows)
    del costs
    gc.collect()
    progress("Rendering overview and failure-diversity figures")
    original.draw_figures(figures, run_rows, [], diversity, derived["native_alarm_validation"])
    curves = [{"unit": item["unit"], "path": Path(item["cache_directory"]) / item["shards"]["curve"]["file"]}
              for item in caches]
    draw_coverage_figures(figures, curves, progress=progress)
    save_small(output / "framework_by_task.csv", [{**row, "dataset": study_id,
               "environment_color": original.ENVIRONMENT_COLORS["Taxi-v3"],
               "framework_color": original.FRAMEWORK_COLORS[row["framework"]]} for row in run_rows])
    completed = sum(row["complete"] for row in coverage)
    report = {"study_id": study_id, "profile": config["profile"], "planned_native_units": len(units),
              "completed_native_units": completed, "campaign_complete": completed == len(units),
              "frameworks": list(original.FRAMEWORKS), "framework_count": 18,
              "actual_saved_policy_and_auxiliary_executions": row_counts["episode"],
              "native_decisions": row_counts["alarm"], "validated_counterfactual_pairs": row_counts["pair"],
              "reference_census_executions_are_separate": True,
              "fault_catalogue_available": catalogue_path.exists(), "random_testing_benchmark": False,
              "coverage_denominators": {"initial": 300, "nonterminal": 400, "reachable": 404, "encoded": 500},
              "statistics_scope": "Compatible initial-state searches only; other methods retain native target-specific tests",
              "timing_scope": "Complete native invocations; interrupted unrecorded time flagged, not imputed",
              "analysis_sources": {name: file_hash(Path(original.__file__).with_name(name)) for name in
                  ("analysis.py", "inferential_statistics.py", "native_statistics.py", "reviewer_analyses.py", "cost_accounting.py")},
              "raw_record_hashes": {key: value for item in caches for key, value in item["journal_hashes"].items()},
              "counterfactual_source_hashes": {key: value for item in counterfactuals for key, value in item["input_hashes"].items()},
              "execution_errata": execution_errata, "analysis_errata": [analysis_audit],
              "analysis_id": ANALYSIS_ID, "analysis_started_at": started, "analysis_finished_at": utc_now(),
              "derived_unit_caches": [str(Path(item["cache_directory"]).relative_to(project)) for item in caches + counterfactuals],
              "worker_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
              "output_directory": str(output), "figure_directory": str(figures),
              "analysis_cost_scope": "This postprocessing invocation is separate from experimental framework cost."}
    for name, expected in global_sources.items():
        path = Path(name)
        observed = file_hash(path) if path.exists() else None
        if observed != expected:
            raise ValueError(f"Campaign input changed during analysis; rerun after its writer finishes: {name}")
    write_json(output / "analysis_manifest.json", report)
    write_json(output / "analysis_status.json", {"status": "complete", "started_at": started,
               "finished_at": utc_now(), "analysis_audit": analysis_audit, "execution_errata": execution_errata})
    (output / "README.md").write_text(
        f"# Taxi analysis: {ANALYSIS_ID}\n\nCompleted native units: {completed}/{len(units)}.\n\n"
        "This version reads the frozen experiment journals without executing a policy, training, or changing a budget. "
        "One verified journal batch is held at a time. Per-unit derived shards are saved and checked before reuse. "
        "Large CSV indexes are written incrementally; the original run-level inferential procedures are retained.\n\n"
        "Undefined rates remain missing. Native decision units, task failures, injected faults and training populations "
        "remain separately identified. Coverage denominators remain 300 standard resets, 400 reachable nonterminal "
        "states, 404 reachable observations and 500 encoded observation IDs.\n\n"
        "Counterfactual validation, preparation and shared training keep separate cost ledgers. Nested cost categories "
        "must not be added twice. Unfinished invocation time remains flagged rather than imputed. The analysis's own "
        "runtime is reported separately from experimental efficiency.\n\n"
        "Tables keep the original filenames in this versioned analysis folder. Figures keep every actual prefix; "
        "early-stopped runs are not padded. Original outputs and immutable journals remain in their original folders.\n\n"
        "A complete analysis does not certify framework fidelity or resolve earlier scientific limitations. "
        "Check framework_run_coverage.csv, native applicability tables and the recorded method limitations before "
        "interpreting the study.\n", encoding="utf-8")
    progress(f"Analysis complete: {completed}/{len(units)} native units; {row_counts['episode']:,} saved executions")
    print("Tables:", output, flush=True)
    print("Figures:", figures, flush=True)
    return report
