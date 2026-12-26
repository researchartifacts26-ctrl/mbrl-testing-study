"""Independent, read-only numerical audit of the supplied Taxi result export.

This script never runs an RL agent, imports campaign code, or changes inputs.
It verifies exported run summaries and study-level inference. It cannot
reconstruct omitted raw trajectories or certify native framework algorithms.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
import hashlib
from itertools import combinations
import json
from math import comb
from pathlib import Path
from pathlib import PurePosixPath
import stat
import tempfile
import zipfile

import numpy as np
import pandas as pd


@contextmanager
def evidence_directory(source):
    """Accept a Drive export folder or ZIP, never extracting over source files."""
    source = Path(source).expanduser().resolve()
    if source.is_dir():
        yield source
        return
    if not source.is_file() or not zipfile.is_zipfile(source):
        raise ValueError("--evidence must be a result-export directory or ZIP")
    with tempfile.TemporaryDirectory(prefix="taxi_statistics_export_") as scratch:
        destination = Path(scratch)
        with zipfile.ZipFile(source) as archive:
            members = archive.infolist()
            if sum(member.file_size for member in members) > 2_000_000_000:
                raise ValueError("Export exceeds the bounded 2 GB extraction limit")
            names = [member.filename for member in members]
            if len(names) != len(set(names)):
                raise ValueError("ZIP contains duplicate member names")
            for member in members:
                path = PurePosixPath(member.filename)
                if (path.is_absolute() or ".." in path.parts or "\\" in member.filename
                        or stat.S_ISLNK(member.external_attr >> 16)):
                    raise ValueError(f"Unsafe ZIP member: {member.filename}")
            archive.extractall(destination)
        yield destination


def verify_export_receipt(directory):
    """Verify an export receipt if supplied; absence is reported, not concealed."""
    path = directory / "review_export.json"
    if not path.is_file():
        return {"status": "receipt_not_supplied", "verified_files": 0}
    receipt = json.loads(path.read_text())
    expected = receipt.get("included_file_sha256", {})
    if not isinstance(expected, dict) or not expected:
        raise ValueError("Export receipt contains no expected file hashes")
    for name, wanted in expected.items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or "\\" in name:
            raise ValueError("Unsafe receipt path")
        source = directory / name
        if not source.is_file():
            raise ValueError(f"Receipt-referenced evidence is missing: {name}")
        actual = hashlib.sha256(source.read_bytes()).hexdigest()
        if actual != wanted:
            raise ValueError(f"Evidence hash mismatch: {name}")
    return {"status": "all_receipt_hashes_match", "verified_files": len(expected)}


def tables_directory(directory):
    """Support both exported tables/ and the flat Drive analysis directory."""
    candidates = [path for path in (directory / "tables", directory)
                  if (path / "run_metrics.csv").is_file()]
    if len(candidates) != 1:
        raise ValueError("Expected exactly one saved run_metrics.csv in the supplied directory or its tables/ child")
    return candidates[0]


def progress(message):
    print(f"[Taxi statistics audit] {message}", flush=True)


def finite(value):
    return value is not None and not pd.isna(value) and np.isfinite(float(value))


def close(left, right, *, atol=1e-10):
    if not finite(left) or not finite(right):
        return not finite(left) and not finite(right)
    return bool(np.isclose(float(left), float(right), rtol=1e-10, atol=atol))


def list_value(value):
    if isinstance(value, str):
        return json.loads(value)
    return [] if pd.isna(value) else list(value)


def vector(value):
    out = np.asarray(value, dtype=float)
    if out.ndim != 1 or len(out) == 0 or not np.isfinite(out).all():
        raise ValueError("Expected a nonempty, finite one-dimensional sample")
    return out


@lru_cache(maxsize=8)
def sign_matrix(n):
    if n > 20:
        raise ValueError("Exact audit supports at most 20 matched blocks")
    return np.asarray([[(1 if (i >> j) & 1 else -1) for j in range(n)]
                       for i in range(1 << n)], dtype=float)


@lru_cache(maxsize=8)
def allocation_matrix(total, left_n):
    if comb(total, left_n) > 2_000_000:
        raise ValueError("Too many allocations for bounded exact audit")
    return np.asarray(list(combinations(range(total), left_n)), dtype=int)


def permutation_p(left, right, *, paired):
    """Two-sided exact randomization probability, including ties and identity."""
    a, b = vector(left), vector(right)
    if paired:
        if len(a) != len(b):
            raise ValueError("Matched samples must have equal length")
        differences = a - b
        observed = differences.mean()
        null = np.sum(sign_matrix(len(a)) * differences[None, :], axis=1) / len(a)
        scale = np.max(np.abs(differences))
    else:
        pool = np.r_[a, b]
        pool -= pool.mean()
        observed = pool[:len(a)].mean() - pool[len(a):].mean()
        group_sums = pool[allocation_matrix(len(pool), len(a))].sum(axis=1)
        null = group_sums / len(a) - (pool.sum() - group_sums) / len(b)
        scale = np.max(np.abs(pool))
    tolerance = 64 * np.finfo(float).eps * scale
    tail_count = np.count_nonzero(np.abs(null) + tolerance >= abs(observed))
    return float(tail_count / len(null))


def holm(values):
    """Missing planned contrasts reserve a family position but remain missing."""
    result = [None] * len(values)
    candidates = sorted((float(x), i) for i, x in enumerate(values) if finite(x))
    running = 0.0
    for rank, (p, i) in enumerate(candidates):
        if p < 0 or p > 1:
            raise ValueError("Invalid p-value")
        running = max(running, min(1.0, p * (len(values) - rank)))
        result[i] = running
    return result


def bootstrap_bounds(left, right=None, *, paired=False, seed=0, resamples=10000,
                     confidence=.95):
    """Reproduce documented run/block percentile bootstrap, not episode draws."""
    a = vector(left)
    b = None if right is None else vector(right)
    rng = np.random.default_rng(seed)
    if paired and b is not None:
        if len(a) != len(b):
            raise ValueError("Matched samples must have equal length")
        a = a - b
        b = None
    values = a[rng.integers(len(a), size=(resamples, len(a)))].mean(axis=1)
    if b is not None:
        values -= b[rng.integers(len(b), size=(resamples, len(b)))].mean(axis=1)
    low, high = np.quantile(values, [(1-confidence)/2, (1+confidence)/2], method="linear")
    return (None, None) if low == high else (float(low), float(high))


def safe_json(value):
    if isinstance(value, dict):
        return {str(k): safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_json(v) for v in value]
    if isinstance(value, np.generic):
        return safe_json(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def audit_comparisons(table, name, source_index, *, native=False, detection=False,
                      verify_bootstrap=True):
    results = []
    progress(f"Checking {name}: {len(table)} saved contrasts")
    for ordinal, (index, row) in enumerate(table.iterrows(), start=1):
        left = list_value(row["fault_values" if native else "values_left"])
        right = list_value(row["clean_values" if native else "values_right"])
        available = finite(row.p_value)
        paired = native or detection or row.condition != "published"
        calculated = permutation_p(left, right, paired=paired) if available else None
        source_match = None
        if native:
            keys = (row.framework, row.native_claim, row.native_unit, row.variant,
                    row.intervention_scope, row.endpoint)
            source_left = source_index.get((*keys, row.condition), [])
            source_right = source_index.get((*keys, "clean"), [])
            source_match = (np.allclose(left, source_left, rtol=1e-12, atol=1e-12)
                            if len(left) == len(source_left) else False) and (
                            np.allclose(right, source_right, rtol=1e-12, atol=1e-12)
                            if len(right) == len(source_right) else False)
        else:
            metric = "fault_detection" if detection else row.endpoint
            source_left = source_index.get((row.framework_left, row.condition, metric), [])
            source_right = source_index.get((row.framework_right, row.condition, metric), [])
            source_match = (np.allclose(left, source_left, rtol=1e-12, atol=1e-12)
                            if len(left) == len(source_left) else False) and (
                            np.allclose(right, source_right, rtol=1e-12, atol=1e-12)
                            if len(right) == len(source_right) else False)
        effect_match = None
        calculated_difference = None
        if available:
            a, b = vector(left), vector(right)
            calculated_difference = float(a.mean() - b.mean())
            if paired:
                expected_effect = float(np.mean(a > b) + .5 * np.mean(a == b))
            else:
                expected_effect = float(np.sign(a[:, None] - b).mean())
            effect_match = close(expected_effect, row["matched_win_fraction" if native else "effect_size"])
        ci_checked = False
        ci_match = None
        if verify_bootstrap and available:
            bounds = bootstrap_bounds(left, right, paired=paired, seed=int(row.ci_seed),
                resamples=int(row.ci_resamples), confidence=float(row.ci_confidence_level))
            ci_checked = True
            ci_match = close(bounds[0], row.ci_low) and close(bounds[1], row.ci_high)
        results.append({"table": name, "source_row": int(index), "condition": row.condition,
            "framework": row.framework if native else "",
            "framework_left": "" if native else row.framework_left,
            "framework_right": "" if native else row.framework_right,
            "endpoint": row.endpoint, "test_status": row.test_status,
            "p_recorded": row.p_value, "p_recomputed": calculated,
            "p_matches": close(calculated, row.p_value), "vectors_match_run_table": bool(source_match),
            "difference_matches": close(calculated_difference, row.mean_difference),
            "effect_matches": effect_match, "ci_checked": ci_checked, "ci_matches": ci_match,
            "holm_family": row.holm_family, "p_adjusted_recorded": row.p_adjusted,
            "holm_family_size_recorded": int(row.holm_family_size)})
        if ordinal % 100 == 0 or ordinal == len(table):
            progress(f"{name}: {ordinal}/{len(table)} contrasts checked")
    out = pd.DataFrame(results)
    for family, indices in out.groupby("holm_family").groups.items():
        subset = out.loc[indices]
        adjusted = holm(subset.p_recomputed.tolist())
        for idx, p in zip(indices, adjusted):
            out.loc[idx, "p_adjusted_recomputed"] = p
            out.loc[idx, "holm_matches"] = close(p, out.loc[idx, "p_adjusted_recorded"])
            out.loc[idx, "holm_family_size_matches"] = len(subset) == out.loc[idx, "holm_family_size_recorded"]
    return out


def audit_directory(args):
    tables = tables_directory(args.evidence)
    required_files = ["run_metrics.csv", "run_aggregates.csv", "mbrl_detection_by_run.csv",
                      "native_endpoint_by_run.csv", "fault_catalogue.csv", "pairwise_statistics.csv",
                      "mbrl_detection_statistics.csv", "native_clean_fault_statistics.csv"]
    missing = [str(tables / name) for name in required_files if not (tables / name).is_file()]
    if missing:
        raise FileNotFoundError("Required saved analysis tables are missing: " + ", ".join(missing))
    receipt_check = verify_export_receipt(args.evidence)
    args.output.mkdir(parents=True, exist_ok=True)
    progress("Reading saved run-level tables; no agents or frameworks are executed")
    runs = pd.read_csv(tables / "run_metrics.csv")
    aggregates = pd.read_csv(tables / "run_aggregates.csv")
    detections = pd.read_csv(tables / "mbrl_detection_by_run.csv")
    endpoints = pd.read_csv(tables / "native_endpoint_by_run.csv")
    faults = pd.read_csv(tables / "fault_catalogue.csv")
    required = set(range(1, 11))
    duplicates = int(runs.duplicated(["framework", "condition", "run"]).sum())
    coverage = []
    for (framework, condition), group in runs.groupby(["framework", "condition"]):
        common = group[group.common_subject_episodes > 0]
        observed_failure = common[common.common_task_failures > 0]
        coverage.append({"framework": framework, "condition": condition, "runs": len(group),
            "run_ids": json.dumps(sorted(group.run.tolist())), "all_ten_blocks_present": set(group.run) == required,
            "complete_runs": int(group.complete.sum()), "common_endpoint_runs": len(common),
            "common_episode_count_min": int(group.common_subject_episodes.min()),
            "common_episode_count_max": int(group.common_subject_episodes.max()),
            "valid_failure_rate_runs": int(group.failure_rate.notna().sum()),
            "mean_failure_rate": common.failure_rate.mean(),
            "runs_with_common_failure": len(observed_failure),
            "eligible_no_failure_runs": int((common.common_task_failures == 0).sum()),
            "not_applicable_common_endpoint_runs": int((group.common_subject_episodes == 0).sum()),
            "comparable_timing_runs": int(group.timing_comparable.sum()),
            "ttf_execution_observed_runs": int(common.first_failure_execution_index.notna().sum()),
            "ttf_wall_observed_runs": int(common.first_failure_wall_seconds.notna().sum()),
            "ttf_wall_censor_time_available_runs": int(common.censoring_wall_seconds.notna().sum()),
            "note": "Common-endpoint absence is not a zero rate or a censoring observation"})
    pd.DataFrame(coverage).to_csv(args.output / "statistics_run_coverage.csv", index=False)

    eligible = runs.common_subject_episodes > 0
    recomputed_rates = runs.common_task_failures / runs.common_subject_episodes.replace(0, np.nan)
    rate_matches = np.isclose(runs.failure_rate, recomputed_rates, atol=1e-14, rtol=1e-12, equal_nan=True)
    run_index = {}
    for (framework, condition), group in runs.groupby(["framework", "condition"]):
        for metric in runs.select_dtypes(include="number").columns:
            if metric == "run":
                continue
            selected = group[group.complete & group[metric].notna()].sort_values("run")
            run_index[(framework, condition, metric)] = selected[metric].astype(float).tolist()
    detection_index = {(framework, condition, "fault_detection"): group.sort_values("run").detected_observable_internal_fault.astype(float).tolist()
        for (framework, condition), group in detections.groupby(["framework", "condition"])}
    native_fields = ["framework", "native_claim", "native_unit", "variant", "intervention_scope", "endpoint", "condition"]
    native_index = {key: group[group.value.notna()].sort_values("run").value.astype(float).tolist()
        for key, group in endpoints.groupby(native_fields, dropna=False)}
    summaries = {}
    for name, index, native, detection in [
        ("pairwise_statistics", run_index, False, False),
        ("mbrl_detection_statistics", detection_index, False, True),
        ("native_clean_fault_statistics", native_index, True, False)]:
        table = pd.read_csv(tables / f"{name}.csv")
        result = audit_comparisons(table, name, index, native=native, detection=detection,
                                  verify_bootstrap=not args.skip_bootstrap)
        result.to_csv(args.output / f"statistics_{name}_checks.csv", index=False)
        checks = ["p_matches", "vectors_match_run_table", "difference_matches", "effect_matches",
                  "ci_matches", "holm_matches", "holm_family_size_matches"]
        summaries[name] = {"rows": len(table), "p_values_available": int(table.p_value.notna().sum()),
            "nondegenerate_tested": int((table.test_status == "tested").sum()),
            "holm_rejections": int(table.reject_holm.eq(True).sum()),
            "test_status_counts": table.test_status.value_counts().to_dict(),
            "checks": {key: {"checked": int(result[key].notna().sum()),
                              "mismatches": int(result[key].eq(False).sum())} for key in checks}}
        print(name, json.dumps(safe_json(summaries[name]), sort_keys=True), flush=True)

    aggregate_checks = []
    progress(f"Checking {len(aggregates)} saved run-aggregate rows")
    for ordinal, (i, row) in enumerate(aggregates.iterrows(), start=1):
        values = list_value(row.run_values)
        calculated_values = run_index.get((row.framework, row.condition, row.metric), [])
        vectors_match = len(values) == len(calculated_values) and np.allclose(values, calculated_values, atol=1e-12, rtol=1e-12)
        expected_mean = float(np.mean(values)) if values else None
        ci_match = None
        if not args.skip_bootstrap and row.ci_status in {"approximate_small_sample_interval", "unavailable_degenerate_empirical_distribution"}:
            lo, hi = bootstrap_bounds(values, seed=int(row.ci_seed), resamples=int(row.ci_resamples),
                                      confidence=float(row.ci_confidence_level))
            ci_match = close(lo, row.ci_low) and close(hi, row.ci_high)
        aggregate_checks.append({"source_row": int(i), "framework": row.framework, "condition": row.condition,
            "metric": row.metric, "vectors_match": vectors_match,
            "mean_matches": close(expected_mean, row["mean"]),
            "valid_count_matches": len(values) == int(row.valid_runs), "ci_matches": ci_match})
        if ordinal % 100 == 0 or ordinal == len(aggregates):
            progress(f"Run summaries: {ordinal}/{len(aggregates)} checked")
    aggregate_checks = pd.DataFrame(aggregate_checks)
    aggregate_checks.to_csv(args.output / "statistics_run_aggregate_checks.csv", index=False)
    summaries["run_aggregates"] = {"rows": len(aggregates), "checks": {
        col: {"checked": int(aggregate_checks[col].notna().sum()), "mismatches": int(aggregate_checks[col].eq(False).sum())}
        for col in ["vectors_match", "mean_matches", "valid_count_matches", "ci_matches"]}}

    native_table = pd.read_csv(tables / "native_clean_fault_statistics.csv")
    native_summary = native_table.groupby("framework").agg(
        planned_contrasts=("test_status", "size"),
        p_values_available=("p_value", lambda x: x.notna().sum()),
        nondegenerate_tests=("test_status", lambda x: (x == "tested").sum()),
        holm_rejections=("reject_holm", lambda x: (x == True).sum()),
        resolution_limited_rows=("holm_first_step_below_available_p_resolution", lambda x: (x == True).sum()))
    native_summary.to_csv(args.output / "statistics_native_inference_summary.csv")
    fault_summary = []
    for condition, group in faults.groupby("condition"):
        activations = group.activation.map(json.loads)
        fault_summary.append({"condition": condition, "blocks": len(group),
            "activated_blocks": sum(x.get("activated_updates", 0) > 0 for x in activations),
            "locally_effective_blocks": sum(x.get("local_target_effect_updates", 0) > 0 for x in activations),
            "q_changed_blocks": int(group.q_changed_from_clean.sum()),
            "greedy_changed_blocks": int((group.changed_greedy_states > 0).sum()),
            "standard_reset_observable_blocks": int(group.observable_task_fault.sum()),
            "matched_episode_rows": int((detections.condition == condition).sum())})
    pd.DataFrame(fault_summary).to_csv(args.output / "statistics_fault_observability.csv", index=False)
    raw_names = ["episode_index.csv.gz", "matched_counterfactuals.csv.gz", "native_decisions.csv.gz",
                 "coverage_progress.csv.gz", "cost_components.csv"]
    raw_availability = {name: any((folder / name).is_file() for folder in (tables, args.evidence))
                        for name in raw_names}
    unavailable_common_count = int((~eligible).sum())
    summary = {"input_scope": "Saved CSV tables; this module does not audit raw chronology or import campaign code",
        "input_source": str(args.original_evidence), "receipt_check": receipt_check,
        "input_table_sha256": {name: hashlib.sha256((tables / name).read_bytes()).hexdigest() for name in required_files},
        "complete_runs": int(runs.complete.sum()), "run_rows": len(runs), "frameworks": int(runs.framework.nunique()),
        "duplicate_run_keys": duplicates,
        "groups_without_exactly_ten_runs": sum(not x["all_ten_blocks_present"] for x in coverage),
        "failure_rate_arithmetic_mismatches": int((~rate_matches).sum()),
        "undefined_common_failure_rates": int(runs.failure_rate.isna().sum()),
        "not_applicable_common_endpoint_runs_with_true_censor_flag": int(((~eligible) & runs.first_failure_censored).sum()),
        "relevant_ttf_runs": int(eligible.sum()),
        "relevant_ttf_observed": int((eligible & runs.first_failure_execution_index.notna()).sum()),
        "relevant_ttf_right_censored": int((eligible & (runs.common_task_failures == 0)).sum()),
        "within_block_policy_hash_mismatches": int((runs.groupby(["condition", "run"]).primary_q_sha256.nunique() > 1).sum()),
        "published_policy_hashes": int(runs[runs.condition == "published"].primary_q_sha256.nunique()),
        "apfd_present": any("apfd" in c.lower() for c in runs.columns),
        "native_run_inference_frameworks": sorted(native_table.framework.unique().tolist()),
        "native_population_algorithms_reexecuted": False,
        "analysis_checks": summaries,
        "raw_files_available": raw_availability,
        "raw_files_missing": [name for name, available in raw_availability.items() if not available],
        "raw_chronology_audited_by_this_module": False,
        "interpretation": [
            "All complete refers to execution records, not universally applicable or conclusive native decisions.",
            "This module does not reconstruct APFD/APFD-time or episode chronology, even when raw files are available.",
            f"{unavailable_common_count} runs have no common-subject endpoint. Their source censor flag must not be used as an ordinary no-failure observation.",
            "Common comparisons retain the saved prespecified budget-compatible search group; no additional comparisons or redesigned tests are introduced.",
            "Native run-level contrasts are audited only where present in native_clean_fault_statistics. Population-level mutation algorithms and the native framework decision procedures are not reexecuted by this module.",
            "Exact probabilities require exchangeability/sign invariance; 10 blocks limit precision and generalization.",
            "Audit validates arithmetic and exported vector alignment, not raw journals, random seed independence, native procedure fidelity, or revised framework results."
        ]}
    (args.output / "statistics_audit_summary.json").write_text(json.dumps(safe_json(summary), indent=2, allow_nan=False) + "\n")
    print(json.dumps(safe_json({k: v for k, v in summary.items() if k != "analysis_checks"}), indent=2), flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True,
                        help="Drive result-export ZIP, extracted folder with tables/, or flat saved-analysis folder")
    parser.add_argument("--output", type=Path, required=True,
                        help="Separate output directory; never use the original evidence directory")
    parser.add_argument("--skip-bootstrap", action="store_true",
                        help="Skip optional bootstrap reproduction; exact tests still run")
    args = parser.parse_args(argv)
    args.original_evidence = args.evidence.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if args.original_evidence.is_dir() and (
            args.output == args.original_evidence or args.original_evidence in args.output.parents):
        raise ValueError("Choose an output folder outside the original evidence directory")
    with evidence_directory(args.original_evidence) as directory:
        args.evidence = directory
        return audit_directory(args)


if __name__ == "__main__":
    main()
