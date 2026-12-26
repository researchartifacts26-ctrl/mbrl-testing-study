"""Offline, read-only derivation of recorded PETS evaluation-budget prefixes.

This helper never imports the execution package, runs a simulator, accesses a
collector lock, or changes the source archives. It reuses the reviewed compact
snapshot reader to verify receipt hashes, selected payload hashes and record
order. Its output is an additional descriptive evidence file, not experimental
execution or permission to publish unsupported clocks/causal claims.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "base"))
import publication_pipeline as pipe

VERSION = "pets_recorded_evaluation_prefixes_v1"
ANALYSIS_SHA256 = "eeb2da8cdafc5f786f44a7cca6c7118c94b5a60754016948077391ed0dcafa00"
SOURCE_ID = "31dfafdf8f6ce79f6adce9ce49d54d63d9b90607ec333664d1b9c0268d2c4f83"
PREFIXES = (50, 100, 250, 300, 500)
IDENTITY_FIELDS = ("controller_id", "model_id", "subject_id", "oracle_id", "taxonomy_id")
DEFAULT_CODE = HERE.parent / "pets_t4_recovery/v3/recovered_gpu_v3/c_dependencies/PETS_RLMutation_C_Continuation/frozen_core/PETS_Pendulum_Complete/pets_revision"
DEFAULT_ZIP = HERE.parent / "harmonization_sources/verified_analysis_v1-20261203T215305Z-1-001.zip"


def require(condition, message):
    if not condition:
        raise pipe.AnalysisError(message)


def source_input_identity(start):
    """Source task.input_identity on already-validated saved start scalars.

    Stochastic seeds are deliberately NOT part of input_id in the source.
    This is continuous start-case identity, not independent causal-fault ID.
    """
    require(isinstance(start, dict), "Missing saved start for input identity")
    for name in ("theta", "omega"):
        require(type(start.get(name)) in (int, float) and math.isfinite(start[name]),
                "Nonfinite/missing physical input scalar")
    require(type(start.get("elapsed_steps")) is int and 0 <= start["elapsed_steps"] < 200,
            "Invalid saved elapsed-step identity")
    require(isinstance(start.get("domain_id"), str), "Missing saved input domain")
    return pipe.digest({"theta_hex": float(start["theta"]).hex(),
                        "omega_hex": float(start["omega"]).hex(),
                        "elapsed_steps": start["elapsed_steps"],
                        "domain": start["domain_id"],
                        "history_id": start.get("history_id")})


def common_eligible(record):
    return (record.get("record_type") == "episode"
            and record.get("budget_scope") == "evaluation"
            and record.get("primary_endpoint_eligible") is True
            and record.get("oracle_eligible") is True
            and type(record.get("failure")) is bool
            and record.get("process_error") is None)


def summarize_candidate(store, wrappers, reference):
    """Consume one complete selected store; never substitute an eligible ordinal."""
    sid = store["store_id"]
    job, identity = store["job"], store["identity"]
    require(store["kind"] == "unit" and job["stage"] == "testing", "Foreign testing unit")
    require(identity.get("source_id") == SOURCE_ID, "Unbound execution-source identity")
    require(reference["comparison_candidate"] is True, "Noncandidate store requested")
    evaluations, seen_episodes, seen_requests = [], set(), set()
    all_scope_counts = Counter()
    total_records = 0
    last_event = -1
    for wrapper in wrappers:
        total_records += 1
        r, provenance = wrapper["record"], wrapper["provenance"]
        require(provenance["store_id"] == sid and provenance["event_index"] == last_event + 1,
                "Wrapper identity or order differs")
        last_event = provenance["event_index"]
        if r.get("record_type") != "episode":
            continue
        episode, request_id = r.get("episode_id"), r.get("request_id")
        require(isinstance(episode, str) and episode not in seen_episodes,
                "Duplicate or missing physical episode")
        require(isinstance(request_id, str) and request_id not in seen_requests,
                "Duplicate or missing physical request")
        seen_episodes.add(episode)
        seen_requests.add(request_id)
        scope = r.get("budget_scope")
        require(isinstance(scope, str), "Missing budget scope")
        all_scope_counts[scope] += 1
        if scope != "evaluation":
            continue
        position = r.get("scope_index")
        require(type(position) is int and position == len(evaluations),
                "Evaluation positions must be unique, contiguous, zero based and ordered")
        request = r.get("request")
        require(isinstance(request, dict) and request.get("budget_scope") == scope
                and type(request.get("scope_index")) is int
                and request["scope_index"] == position,
                "Stored request disagrees with evaluation position")
        eligible = common_eligible(r)
        if eligible:
            for key in IDENTITY_FIELDS:
                require(identity.get(key) is not None and r.get(key) == identity[key],
                        "Eligible episode identity mismatch: " + key)
            for key in ("framework", "condition", "tester_rep"):
                require(r.get(key) == job.get(key), "Eligible run/job mismatch: " + key)
            require(isinstance(r.get("input_id"), str)
                    and pipe.HEX64.fullmatch(r["input_id"]) is not None,
                    "Eligible physical input identity unavailable")
            require(source_input_identity(r.get("start")) == r["input_id"],
                    "Stored input_id differs from source-defined physical-start identity")
        evaluations.append({"scope_index": position, "eligible": eligible,
                            "failure": r.get("failure") if eligible else None,
                            "input_id": r.get("input_id") if eligible else None,
                            "process_error": r.get("process_error") is not None,
                            "episode_id": episode, "request_id": request_id,
                            "event_index": provenance["event_index"],
                            "raw_chunk_sha256": provenance["raw_chunk_sha256"]})
    eligible = [r for r in evaluations if r["eligible"]]
    failures = [r for r in eligible if r["failure"]]
    require(len(evaluations) == reference["evaluation_episodes"], "Evaluation count disagreement")
    require(len(eligible) == reference["primary_eligible_episodes"], "Eligible count disagreement")
    require(len(failures) == reference["failures"], "Failure count disagreement")
    require(total_records == reference["record_count"], "Record count disagreement")
    require((len(failures) / len(eligible) if eligible else None) == reference["common_failure_rate"],
            "Run failure-rate disagreement")
    first = failures[0] if failures else None
    first_eligible = next((i + 1 for i, r in enumerate(eligible) if r["failure"]), None)
    require(first_eligible == reference["first_failure_eligible_ordinal"],
            "Saved eligible-ordinal first failure differs")
    require((first["event_index"] if first else None) == reference["first_failure_event_index"],
            "Saved first-failure event provenance differs")
    labels = {"store_id": sid, "framework": job["framework"], "condition": job["condition"],
              "tester_rep": job["tester_rep"], "source": store["source"],
              "execution_variant": store["execution_variant"], "comparison_candidate": True}
    prefixes = []
    for n in PREFIXES:
        reached = len(evaluations) >= n
        selected = [r for r in eligible if r["scope_index"] < n] if reached else []
        failed = [r for r in selected if r["failure"]]
        unique = {r["input_id"] for r in selected}
        unique_failed = {r["input_id"] for r in failed}
        prefixes.append({**labels, "prefix_budget": n,
                         "actual_charged_evaluation_executions": len(evaluations),
                         "prefix_attained": reached,
                         "charged_executions_at_prefix": n if reached else None,
                         "eligible_episodes_at_prefix": len(selected) if reached else None,
                         "failures_at_prefix": len(failed) if reached else None,
                         "FR_at_prefix": len(failed) / len(selected) if selected else None,
                         "distinct_input_ids_at_prefix": len(unique) if reached else None,
                         "distinct_failing_input_ids_at_prefix": len(unique_failed) if reached else None,
                         "duplicate_rate_at_prefix": 1 - len(unique) / len(selected) if selected else None,
                         "reason": None if selected else ("actual_evaluation_budget_prefix_not_attained"
                                                          if not reached else "no_eligible_outcomes_at_attained_prefix")})
    ff = {**labels, "event_observed": first is not None,
          "first_failure_scope_index_zero_based": first["scope_index"] if first else None,
          "first_failure_charged_evaluation_count": first["scope_index"] + 1 if first else None,
          "first_failure_eligible_ordinal": first_eligible,
          "charged_evaluation_executions": len(evaluations),
          "eligible_episodes": len(eligible), "failures": len(failures),
          "censor_at_charged_evaluation_count": None if first else len(evaluations),
          "first_failure_episode_id": first["episode_id"] if first else None,
          "first_failure_request_id": first["request_id"] if first else None,
          "first_failure_event_index": first["event_index"] if first else None,
          "first_failure_raw_chunk_sha256": first["raw_chunk_sha256"] if first else None,
          "status": "observed_common_failure" if first else "no_common_failure_observed_in_recorded_evaluation_budget",
          "exact_TTF_seconds": None,
          "clock_scope": "Recorded committed evaluation-scope executions only; excludes other scopes and uncommitted interrupted work."}
    distinct = {**labels, "eligible_episodes": len(eligible), "failures": len(failures),
                "distinct_input_ids": len({r["input_id"] for r in eligible}),
                "distinct_failing_input_ids": len({r["input_id"] for r in failures}),
                "duplicate_rate": 1 - len({r["input_id"] for r in eligible}) / len(eligible) if eligible else None,
                "charged_evaluation_executions": len(evaluations),
                "all_recorded_episode_scope_counts": dict(all_scope_counts),
                "process_error_evaluation_records": sum(r["process_error"] for r in evaluations),
                "input_identity_scope": "Exact physical start theta/omega/elapsed_steps/domain/history_id; stochastic seeds excluded. Failing cases, not independent defects."}
    return prefixes, ff, distinct


def aggregated_prefixes(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["framework"], row["condition"], row["prefix_budget"])].append(row)
    result = []
    for (framework, condition, prefix), values in sorted(groups.items()):
        attained = [r for r in values if r["prefix_attained"]]
        numeric = [r for r in attained if r["FR_at_prefix"] is not None]
        result.append({"framework": framework, "condition": condition, "prefix_budget": prefix,
                       "candidate_runs": len(values), "prefix_attained_runs": len(attained),
                       "unattained_runs": len(values) - len(attained), "numeric_FR_runs": len(numeric),
                       "mean_run_FR_at_prefix": statistics.mean(r["FR_at_prefix"] for r in numeric) if numeric else None,
                       "total_eligible_episodes_at_prefix": sum(r["eligible_episodes_at_prefix"] for r in attained),
                       "total_failures_at_prefix": sum(r["failures_at_prefix"] for r in attained),
                       "mean_distinct_failing_inputs_at_prefix": statistics.mean(r["distinct_failing_input_ids_at_prefix"] for r in attained) if attained else None,
                       "aggregation_scope": "Unweighted descriptive mean over attained recorded tester runs; nested post-hoc prefixes are not independent trials."})
    return result


def derive(source_zip, analysis_path, code_directory, output_path):
    analysis_raw = pipe.read_stable(analysis_path, 128 << 20)
    require(pipe.sha(analysis_raw) == ANALYSIS_SHA256, "Foreign reference ANALYSIS.json")
    analysis = pipe.parse(analysis_raw)
    source_def = analysis["source_definition_evidence"]
    manifest = source_def["file_sha256"]
    require(pipe.digest(manifest) == SOURCE_ID, "Reference source manifest not bound")
    verified_code = {}
    for name, expected in manifest.items():
        require(Path(name).name == name and name.endswith(".py"), "Unexpected source-code member")
        raw = pipe.read_stable(code_directory / name)
        require(pipe.sha(raw) == expected, "Original source-definition bytes differ: " + name)
        verified_code[name] = expected
    runs = {r["store_id"]: r for r in analysis["tables"]["run_metrics"] if r["comparison_candidate"] is True}
    declared = {sid for r in analysis["tables"]["run_failure_rate_intervals"] for sid in r["source_store_ids"]}
    require(len(runs) == 350 and set(runs) == declared, "Common-candidate selection differs")
    require(len({(r["framework"], r["condition"], r["tester_rep"]) for r in runs.values()}) == 350,
            "Duplicate candidate identity")
    before = source_zip.stat()
    bindings = pipe.Bindings(source_zip=source_zip)
    source = pipe.Source(bindings)
    silent = lambda *args, **kwargs: None
    prefix_rows, ff_rows, distinct_rows, store_digests = [], [], [], []
    verified_events, verified_segments = 0, 0
    try:
        pipe._check_source_pins(source, bindings, silent)
        groups, counts = pipe._inventory(source, bindings, silent)
        selected = [g for g in groups if g["store"]["store_id"] in runs]
        require(len(selected) == 350, "Compact source does not contain every selected candidate")
        for i, group in enumerate(selected):
            state = {}
            sid = group["store"]["store_id"]
            pp, ff, dd = summarize_candidate(group["store"], pipe._wrappers(source, group, silent, state), runs[sid])
            require(state.get("fully_consumed") is True, "Selected store verification did not finish")
            prefix_rows.extend(pp)
            ff_rows.append(ff)
            distinct_rows.append(dd)
            verified_events += state["events"]
            verified_segments += len(group["commits"])
            store_digests.append({"store_id": sid, "source_store_digest": group["source_store_digest"],
                                  "verified_events": state["events"], "verified_segments": len(group["commits"])})
            if (i + 1) % 25 == 0:
                print(f"Verified and derived recorded budget evidence: {i + 1}/350 stores", flush=True)
        pipe._check_source_pins(source, bindings, silent)
    finally:
        source.close()
    after = source_zip.stat()
    require((before.st_size, before.st_mtime_ns, before.st_ino) == (after.st_size, after.st_mtime_ns, after.st_ino),
            "Source ZIP changed during analysis")
    order = lambda r: (r["framework"], r["condition"], r["tester_rep"], r.get("prefix_budget", 0))
    output = {
        "version": VERSION,
        "protocol": {
            "scope": "Additional descriptive evidence for the same 350 common-comparison candidate stores only.",
            "original_oracle_changed": False, "experiments_executed": False,
            "prefix_budgets": list(PREFIXES),
            "prefix_grid_status": "300 and 500 retain the original frozen analysis.py reporting boundaries. Added 50/100/250 are retrospective descriptive diagnostics, not claimed as preregistered.",
            "scope_index_semantics": "MethodContext initializes per-scope counts to zero, records the count before increment, and reuses an identical committed request on resume. Evaluation indices must be contiguous 0..n-1 in committed order.",
            "prefix_rule": "Attained iff at least N contiguous recorded evaluation executions; select eligible episode outcomes with stored scope_index < N. Unattained prefix outcomes remain null, including 500 when only 499 are recorded.",
            "first_failure_rule": "First eligible failure in physical evaluation order; zero-based stored index and one-based charged evaluation count both retained. No failure is censored at actual recorded evaluation count, never zero time.",
            "budget_scope": "Recorded committed physical evaluation executions only. Excludes native_evaluation, calibration, validation, training, generation, fit costs, and uncommitted interrupted executions; not whole-campaign cost.",
            "eligible_rule": analysis["protocol"]["common_episode_filter"],
            "input_id_definition": "SHA256 of exact theta/omega float.hex, elapsed_steps, domain_id, history_id. Stochastic seeds are excluded by the original definition. Distinct failing physical start cases are NOT independent root defects.",
            "process_errors_are_task_failures": False,
            "exact_time_recovered": False,
            "new_significance_tests": False,
            "within_run_prefixes_independent": False,
        },
        "verification": {
            "reference_analysis_sha256": ANALYSIS_SHA256,
            "source_id": SOURCE_ID, "source_definition_file_sha256": verified_code,
            "source_code_executed": False,
            "source_receipt_inventory_verified": True,
            "pinned_commit_digest": bindings.commit_digest,
            "source_receipts": bindings.segments, "source_stores": bindings.stores,
            "source_events": bindings.events,
            "selected_stores_payloads_verified": 350,
            "selected_segments_payloads_verified": verified_segments,
            "selected_events_order_verified": verified_events,
            "selected_store_digests": sorted(store_digests, key=lambda r: r["store_id"]),
            "all_995_store_payloads_reverified_this_helper": False,
            "all_selected_input_ids_recomputed_from_saved_starts": True,
            "source_pin_checks_before_and_after_passed": True,
            "source_archive_stat_stable": True,
            "source_write_count": 0,
            "collector_locks_accessed": False,
            "raw_full_trajectory_archives_read": False,
        },
        "summary": {
            "candidate_runs": len(runs), "prefix_rows": len(prefix_rows),
            "charged_evaluation_count_distribution": {str(k): v for k, v in sorted(Counter(r["charged_evaluation_executions"] for r in distinct_rows).items())},
            "prefix_attained_runs": {str(n): sum(r["prefix_budget"] == n and r["prefix_attained"] for r in prefix_rows) for n in PREFIXES},
            "first_failure_observed_runs": sum(r["event_observed"] for r in ff_rows),
            "no_failure_observed_runs": sum(not r["event_observed"] for r in ff_rows),
            "physical_first_count_differs_from_eligible_ordinal_runs": sum(r["first_failure_charged_evaluation_count"] != r["first_failure_eligible_ordinal"] for r in ff_rows),
            "eligible_episodes": sum(r["eligible_episodes"] for r in distinct_rows),
            "failures": sum(r["failures"] for r in distinct_rows),
            "process_error_evaluation_records": sum(r["process_error_evaluation_records"] for r in distinct_rows),
            "scientific_validity_finalized": False,
        },
        "run_prefix_rows": sorted(prefix_rows, key=order),
        "first_failure_physical_rows": sorted(ff_rows, key=order),
        "run_distinctness_rows": sorted(distinct_rows, key=order),
        "prefix_summary_rows": aggregated_prefixes(prefix_rows),
    }
    require(output_path.parent.resolve() == HERE, "Output is restricted to this helper's task folder")
    if output_path.exists():
        existing = pipe.read_stable(output_path, 32 << 20)
        require(pipe.parse(existing) == output, "Existing prefix evidence differs; refusing overwrite")
        print("Identical existing evidence retained:", output_path)
    else:
        with output_path.open("xb") as stream:
            stream.write(pipe.canonical(output) + b"\n")
        require(pipe.parse(pipe.read_stable(output_path, 32 << 20)) == output, "Output readback mismatch")
    print(json.dumps(output["summary"], indent=2))
    print("Evidence file:", output_path)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-zip", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--analysis", type=Path, default=HERE / "reference_pets/ANALYSIS.json")
    parser.add_argument("--code-directory", type=Path, default=DEFAULT_CODE)
    parser.add_argument("--output", type=Path, default=HERE / "additional_prefix_evidence.json")
    args = parser.parse_args()
    derive(args.source_zip.resolve(), args.analysis.resolve(), args.code_directory.resolve(), args.output.resolve())
