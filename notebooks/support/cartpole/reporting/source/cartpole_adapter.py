"""Read-only CartPole–MuZero review-v3 adapter and reproducible episode analysis.

No experiment modules are imported. No inference, training, replay, or writes to
source evidence occur. All tables are derived from the supplied review archive.
Raw trajectories were reduced by the exporter; this audit verifies the retained
summary/endpoint consistency, not a new reconstruction of every raw state.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import io
import itertools
import json
import math
import platform
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPORTING_ID = "Cartpole_Muzero"
CAMPAIGN_ID = "muzero_cartpole_neural_reuse_v3"
EXPECTED_ARCHIVE_SHA256 = "38656fd8977263eff07fc19a3b8aad00233eb52dd41936e50c6404c246f5b2ff"
DRIVE_ARCHIVE = "/content/drive/MyDrive/mbrl-testing-revision/analysis_publication/Cartpole_Muzero/CartPole_DLBT_Repack_v3/review_exports/Cartpole_Muzero_Review_v3_20261221T133652Z_c363ecd6.zip"
FRAMEWORKS = ["AdaStop", "F-Oracle", "CUSUM-RL", "DLBT", "QD-Testing", "STARLA", "Indago", "AlphaTest", "NR-RL", "SBF", "MDPFuzz", "pi-Fuzz", "GMBT", "CureFuzz", "RLMutation", "FS", "MDPMorph", "μPRL"]
COMMON_FRAMEWORKS = ["QD-Testing", "MDPFuzz", "GMBT", "CureFuzz"]
PRIMARY_LABELS = ["cart_left_boundary", "cart_right_boundary", "pole_fall_left", "pole_fall_right"]
COMPLETE_STATUSES = {"complete", "completed", "exhausted_native_pool", "complete_native_grid", "complete_native_population", "complete_declared_search_budget", "complete_declared_continuation_population", "computed_episodic_adaptation"}
BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 20261221


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()


def safe_extract(archive, dest):
    """Extract only local, non-symlink archive members into a new working tree."""
    dest = Path(dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            target = (dest / info.filename).resolve()
            if not target.is_relative_to(dest) or (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"Unsafe archive member: {info.filename}")
        z.extractall(dest)
    return dest


def prepare_evidence(archive_or_directory, work_dir=None):
    p = Path(archive_or_directory).resolve()
    if p.is_dir():
        root = p
    else:
        actual = sha256_file(p)
        if actual != EXPECTED_ARCHIVE_SHA256:
            raise ValueError(f"Unexpected review ZIP checksum: {actual}; do not mix evidence versions")
        if work_dir is None:
            raise ValueError("Supply a local working directory for extraction")
        root = safe_extract(p, Path(work_dir) / "evidence")
    if not (root / "metadata/TASKS.json").is_file():
        if p.is_dir():
            raise ValueError("Directory input must be a prepared local evidence tree; source directories are not modified")
        safe_extract(root / "metadata_once.zip", root / "metadata")
    return root


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _json_safe(x):
    if isinstance(x, dict):
        return {str(k): _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, (np.integer, np.floating, np.bool_)):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def write_json(path, obj):
    Path(path).write_text(json.dumps(_json_safe(obj), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows, columns=None):
    frame = pd.DataFrame(rows, columns=columns)
    for c in frame.columns:
        if any(isinstance(v, (dict, list, tuple)) for v in frame[c]):
            frame[c] = frame[c].map(lambda v: json.dumps(_json_safe(v), ensure_ascii=False, sort_keys=True) if isinstance(v, (dict, list, tuple)) else v)
    frame.to_csv(path, index=False)
    return frame


def verify_dictionary(metadata):
    """Validate every unique DLBT setup-policy object without inflating each row."""
    d = metadata.get("dlbt_setup_policy_dictionary")
    if not d:
        return 0
    for key, asset in d["assets"].items():
        b = canonical(asset["value"])
        if hashlib.sha256(b).hexdigest() != key or len(b) != asset["canonical_bytes"]:
            raise ValueError("DLBT setup-policy dictionary asset mismatch")
    return len(d["assets"])


def _check_references(obj, dictionary):
    if isinstance(obj, dict):
        key = dictionary.get("reference_key", "__cartpole_dlbt_setup_policy_ref_v1__")
        if key in obj:
            if set(obj) != {key} or obj[key] not in dictionary["assets"]:
                raise ValueError("Unresolved DLBT setup-policy reference")
        else:
            for v in obj.values():
                _check_references(v, dictionary)
    elif isinstance(obj, list):
        for v in obj:
            _check_references(v, dictionary)


def read_unit(root, unit, task):
    path = Path(root) / "review_units" / unit["review_file"]
    if path.stat().st_size != unit["review_bytes"] or sha256_file(path) != unit["review_sha256"]:
        raise ValueError(f"Unit ZIP integrity mismatch: {unit['relative_store']}")
    with zipfile.ZipFile(path) as z:
        receipt = json.loads(z.read("REVIEW_RECEIPT.json"))
        for item in receipt["files"]:
            b = z.read(item["path"])
            if len(b) != item["bytes"] or hashlib.sha256(b).hexdigest() != item["sha256"]:
                raise ValueError(f"Payload mismatch: {path.name}/{item['path']}")
        metadata = json.loads(gzip.decompress(z.read("review_metadata.json.gz")))
        if metadata.get("identity") != receipt.get("identity"):
            raise ValueError("Metadata/receipt identity mismatch")
        if task.get("expected_identity") != metadata.get("identity"):
            raise ValueError(f"Frozen task identity mismatch: {unit['relative_store']}")
        if task.get("expected_head") and task["expected_head"] != metadata.get("frozen_head"):
            raise ValueError(f"Frozen task HEAD mismatch: {unit['relative_store']}")
        if receipt.get("frozen_head") != metadata.get("frozen_head"):
            raise ValueError("Review HEAD mismatch")
        verify_dictionary(metadata)
        with gzip.GzipFile(fileobj=z.open("review_records.jsonl.gz")) as f:
            rows = [json.loads(line) for line in f if line.strip()]
        if len(rows) != unit["record_count"]:
            raise ValueError("Review record count mismatch")
        for i, row in enumerate(rows):
            reduction = row.get("_reporting_reduction", {})
            if reduction.get("source_record_ordinal") != i:
                raise ValueError(f"Source record order mismatch at {path.name}:{i}")
            if metadata.get("dlbt_setup_policy_dictionary"):
                _check_references(row.get("request"), metadata["dlbt_setup_policy_dictionary"])
    return metadata, rows, receipt


def common_eligibility(row, identity):
    if identity.get("native_unit") != "initial_state_policy_episode":
        return False, "native_unit_not_reset_policy_episode"
    if not row.get("common_endpoint_eligible", False):
        return False, "method_specific_execution"
    if row.get("charged_physical_executions", 1) != 1 or row.get("reused", False):
        return False, "cached_or_nonfresh_execution"
    if row.get("process_error") or row.get("invalid_action"):
        return False, "execution_error_or_invalid_action"
    truth = row.get("independent_truth", {}).get("failure")
    if type(truth) is not bool or row.get("oracle_agrees_with_independent_truth") is not True:
        return False, "unknown_or_disagreeing_saved_truth"
    reduction = row.get("_reporting_reduction", {})
    if reduction.get("common_endpoint_reaudit_eligible") is not True:
        return False, "export_projection_not_eligible"
    if reduction.get("recomputed_physical_truth") != truth:
        return False, "projection_truth_disagreement"
    if not truth and not row.get("success", False):
        return False, "incomplete_survival_observation"
    return True, None


def endpoint_check(row):
    """Independent check of retained final float64 state (not full trajectory)."""
    state = row.get("final_snapshot", {}).get("physical_state")
    if not isinstance(state, list) or len(state) != 4 or not all(finite(x) for x in state):
        return "unknown_final_state"
    labels = []
    if state[0] < -2.4:
        labels.append("cart_left_boundary")
    if state[0] > 2.4:
        labels.append("cart_right_boundary")
    threshold = 12 * math.pi / 180
    if state[2] < -threshold:
        labels.append("pole_fall_left")
    if state[2] > threshold:
        labels.append("pole_fall_right")
    saved = set(row.get("independent_truth", {}).get("labels", [])) & set(PRIMARY_LABELS)
    return "agree" if set(labels) == saved else "different_final_state_vs_trajectory_labels"


def analyze_job(task, metadata, rows):
    identity = metadata["identity"]
    state = metadata.get("analysis_state", {}).get("state", {})
    native = state.get("native_summary", {})
    status = native.get("status", state.get("status", task.get("saved_status", {}).get("status")))
    fields = {k: identity.get(k) for k in ("framework", "controller", "condition", "tester_rep", "native_unit", "subject_id", "scientific_id", "comparison_group", "independent_tester_trials", "pairing_verified")}
    fields.update(job_id=task.get("job_id"), source_store=task["relative_store"], status=status,
                  planned_cap=task.get("planned_cap"), saved_completed=task.get("saved_status", {}).get("completed"))
    charged = 0
    common = []
    curves = []
    exclusions = collections.Counter()
    endpoint_checks = collections.Counter()
    roles = collections.Counter()
    labels = collections.Counter()
    distinct_inputs, distinct_failing = set(), set()
    execution_sum, execution_complete = 0., True
    first_test = first_seconds = None
    cumulative_failures = 0
    native_physical_failures = 0
    cost_values = collections.defaultdict(list)
    profiles = set()
    role_outcomes = collections.defaultdict(collections.Counter)
    diagnostics = collections.Counter()
    for ordinal, row in enumerate(rows):
        count = row.get("charged_physical_executions", 1)
        if not isinstance(count, int) or count < 0:
            raise ValueError("Invalid execution charge")
        charged += count
        roles[row.get("request", {}).get("role", "unspecified")] += 1
        role_key = (row.get("request", {}).get("role", "unspecified"),
                    row.get("request", {}).get("kind", "unspecified"),
                    row.get("native_unit", "unspecified"), row.get("condition", "unspecified"))
        role = role_outcomes[role_key]
        role["records"] += 1
        role["charged_executions"] += count
        truth_value = row.get("independent_truth", {}).get("failure")
        saved_truth_known = (type(truth_value) is bool
                             and row.get("oracle_agrees_with_independent_truth") is True
                             and row.get("_reporting_reduction", {}).get("recomputed_physical_truth") == truth_value)
        if count == 1 and not row.get("reused", False) and not row.get("process_error") and not row.get("invalid_action") and saved_truth_known:
            role["known_physical_outcomes"] += 1
            role["physical_failures"] += int(truth_value)
        else:
            role["unresolved_or_nonfresh_records"] += 1
        for key in ("low_return350_diagnostic", "invalid_action", "setup_terminated"):
            if row.get(key) is True:
                diagnostics[key] += 1
        if row.get("process_error"):
            diagnostics["process_error"] += 1
        wall = row.get("cost", {}).get("execution_wall_seconds")
        if finite(wall) and wall >= 0:
            execution_sum += wall
        else:
            execution_complete = False
        for k, v in row.get("cost", {}).items():
            if finite(v):
                if v < 0:
                    raise ValueError("Negative recorded cost")
                cost_values[k].append(float(v))
        profiles.add((row.get("device"), row.get("torch_threads")))
        native_physical_failures += bool(count and not row.get("reused", False) and row.get("physical_failure") is True)
        valid, reason = common_eligibility(row, identity)
        if valid:
            failed = row["independent_truth"]["failure"]
            check = endpoint_check(row)
            endpoint_checks[check] += 1
            if check != "agree":
                raise ValueError(f"Common endpoint inconsistency in {task['label']}, row {ordinal}: {check}")
            common.append((charged, failed, row.get("input_id")))
            distinct_inputs.add(row.get("input_id"))
            cumulative_failures += int(failed)
            if failed:
                distinct_failing.add(row.get("input_id"))
                labels.update(set(row["independent_truth"].get("labels", [])) & set(PRIMARY_LABELS))
                if first_test is None:
                    first_test = charged
                    first_seconds = execution_sum if execution_complete else None
        else:
            exclusions[reason] += 1
        # Curves only for the declared compatible reset-episode job domain.
        if identity.get("native_unit") == "initial_state_policy_episode" and count:
            curves.append({**{k: fields[k] for k in ("framework", "controller", "condition", "tester_rep", "job_id")},
                           "charged_execution": charged, "valid_common_episodes": len(common),
                           "cumulative_failures": cumulative_failures,
                           "recorded_execution_seconds": execution_sum if execution_complete else None})
    valid_n = len(common)
    failed_n = sum(int(r[1]) for r in common)
    totals = state.get("totals", {})
    unique_segments = {}
    timing_gap = bool(totals.get("timing_gap", False))
    for segment in metadata.get("commit_timing_segments", []):
        tm = segment.get("timings", {})
        if not isinstance(tm, dict):
            timing_gap = True
            continue
        sid = tm.get("segment_id", str(segment.get("sequence")))
        sec = tm.get("segment_wall_seconds")
        if not finite(sec) or tm.get("timing_complete") is not True or tm.get("missing_active_time", False):
            timing_gap = True
        if finite(sec):
            if sid in unique_segments and unique_segments[sid] != sec:
                raise ValueError("Conflicting timing segment")
            unique_segments[sid] = sec
    out = {**fields, "rows": len(rows), "charged_executions": charged,
           "valid_common_episodes": valid_n, "common_failures": failed_n,
           "fr": failed_n / valid_n if valid_n else None,
           "eligible_complete_run": bool(valid_n and status in COMPLETE_STATUSES),
           "ttf_tests": first_test, "ttf_censored": bool(valid_n and first_test is None),
           "ttf_censor_tests": charged if valid_n and first_test is None else None,
           "ttf_recorded_execution_seconds": first_seconds,
           "ttf_total_wall_seconds": None,
           "ttf_total_unavailable_reason": "setup, generation, interruptions and shared-cost allocation not fully resolved",
           "recorded_execution_seconds": execution_sum if rows else None,
           "execution_timing_complete": execution_complete if rows else None,
           "recorded_active_seconds_lower_bound": sum(unique_segments.values()) if unique_segments else None,
           "active_timing_gap": timing_gap,
           "recorded_generation_fitting_seconds": totals.get("tester_generation_and_fitting_seconds"),
           "recorded_persistence_seconds": totals.get("persistence_seconds"),
           "seconds_per_valid_common_episode": execution_sum / valid_n if valid_n and execution_complete else None,
           "unique_common_inputs": len(distinct_inputs) if valid_n else None,
           "unique_failing_common_inputs": len(distinct_failing) if valid_n else None,
           "native_physical_failure_executions": native_physical_failures,
           "excluded_rows_by_reason": dict(exclusions), "roles": dict(roles),
           "endpoint_checks": dict(endpoint_checks), "row_execution_profiles": sorted(profiles, key=str),
           "diagnostic_counts": dict(diagnostics),
           "role_outcomes": [{"role": k[0], "request_kind": k[1], "row_native_unit": k[2], "row_condition": k[3], **v} for k, v in sorted(role_outcomes.items())],
           "execution_profile": state.get("execution_profile", {}),
           "APFD": None, "APFD_reason": "no independently validated ordered test-by-fault detection matrix",
           "raw_trajectory_reaudit": False, "new_counterfactual_replay": False}
    for n in (100, 300, 500):
        subset = [r for r in common if r[0] <= n]
        reached = charged >= n
        out[f"prefix{n}_reached"] = reached
        out[f"prefix{n}_valid"] = len(subset) if reached else None
        out[f"prefix{n}_failures"] = sum(int(r[1]) for r in subset) if reached else None
        out[f"prefix{n}_fr"] = sum(int(r[1]) for r in subset) / len(subset) if reached and subset else None
    for k, values in cost_values.items():
        out[f"sum_{k}"] = sum(values)
        out[f"n_{k}"] = len(values)
    type_rows = [{**{k: fields[k] for k in ("framework", "controller", "condition", "tester_rep", "job_id")},
                  "failure_type": label, "count": labels[label], "valid_episodes": valid_n,
                  "failures": failed_n, "rate_per_episode": labels[label] / valid_n if valid_n else None,
                  "share_of_failures": labels[label] / failed_n if failed_n else None}
                 for label in PRIMARY_LABELS] if valid_n else []
    return out, curves, type_rows


def bootstrap(values, key):
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    if not len(arr):
        return {"n": 0, "mean": None, "ci_low": None, "ci_high": None}
    if len(arr) == 1:
        return {"n": 1, "mean": float(arr[0]), "ci_low": None, "ci_high": None}
    if np.ptp(arr) == 0:
        return {"n": len(arr), "mean": float(arr[0]), "ci_low": None, "ci_high": None}
    seed = int(hashlib.sha256(canonical([BOOTSTRAP_SEED, key])).hexdigest()[:16], 16)
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, len(arr), (BOOTSTRAP_RESAMPLES, len(arr)))].mean(1)
    lo, hi = np.quantile(means, [.025, .975])
    return {"n": len(arr), "mean": float(arr.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def exact_independent_permutation(left, right):
    """Sup1 S4: absolute mean difference over all allocations, not MW ranks."""
    x, y = np.asarray(left, float), np.asarray(right, float)
    combined = np.concatenate([x, y])
    n, m = len(x), len(y)
    count = math.comb(n + m, n)
    if count > 2000000:
        raise ValueError("Exact permutation enumeration exceeds declared bound")
    indices = np.fromiter((i for subset in itertools.combinations(range(n + m), n) for i in subset),
                          dtype=np.int16, count=count * n).reshape(count, n)
    left_sums = combined[indices].sum(1)
    differences = left_sums / n - (combined.sum() - left_sums) / m
    observed = abs(x.mean() - y.mean())
    extreme = int(np.count_nonzero(np.abs(differences) >= observed - 1e-12))
    return extreme / count, count, extreme


def aggregate_results(jobs, type_rows, out_dir):
    """Conditional tester-run summaries. No pseudo-replication of test rows."""
    df = pd.DataFrame(jobs)
    # Physical episode outcomes can be resolved even when a search's native
    # verdict is inconclusive (notably CureFuzz/value_sign at 80 executions).
    # Keep these observed descriptive rates; completion is a separate column.
    valid = df[df["valid_common_episodes"] > 0].copy()
    aggregate, stability, efficiency, costs, coverage = [], [], [], [], []
    for (fw, controller, condition), group in df.groupby(["framework", "controller", "condition"], sort=True):
        v = group[group["valid_common_episodes"] > 0]
        base = {"framework": fw, "controller": controller, "condition": condition}
        coverage.append({**base, "jobs": len(group), "planned_caps": sorted(set(group["planned_cap"].dropna().astype(int))),
                         "charged_executions": int(group["charged_executions"].sum()),
                         "valid_common_episodes": int(group["valid_common_episodes"].sum()),
                         "comparable_runs": len(v), "complete_native_search_runs": int(v["eligible_complete_run"].sum()),
                         "native_units": sorted(set(group["native_unit"])),
                         "status_counts": dict(collections.Counter(group["status"])),
                         "unavailable_reason": None if len(v) else "blocked or native unit not compatible with reset-policy episodes"})
        for metric in ("fr", "prefix100_fr", "prefix300_fr", "prefix500_fr"):
            vals = v[metric].dropna()
            aggregate.append({**base, "metric": metric, **bootstrap(vals, [base, metric]),
                              "run_unit": "independent tester repetition conditional on fixed subject",
                              "native_status_scope": "resolved observed task episodes; native search completion retained separately",
                              "denominator": "actual eligible episodes" if metric == "fr" else "eligible episodes in actual charged-execution prefix"})
        if len(v):
            vals = v["fr"].dropna().to_numpy(float)
            q25, q75 = np.quantile(vals, [.25, .75])
            stability.append({**base, "runs": len(vals), "median_fr": float(np.median(vals)),
                              "q25_fr": q25, "q75_fr": q75, "iqr_fr": q75 - q25,
                              "min_fr": float(vals.min()), "max_fr": float(vals.max()),
                              "sd_fr": float(np.std(vals, ddof=1)) if len(vals) > 1 else None})
            detected = v["ttf_tests"].dropna()
            times = v.loc[v["execution_timing_complete"] == True, "ttf_recorded_execution_seconds"].dropna()
            efficiency.append({**base, "runs": len(v), "detected_runs": len(detected), "censored_runs": int(v["ttf_censored"].sum()),
                               "median_ttf_tests_detected_only": detected.median() if len(detected) else None,
                               "min_ttf_tests_detected_only": detected.min() if len(detected) else None,
                               "max_ttf_tests_detected_only": detected.max() if len(detected) else None,
                               "q25_ttf_tests": detected.quantile(.25) if len(detected) else None,
                               "q75_ttf_tests": detected.quantile(.75) if len(detected) else None,
                               "median_ttf_recorded_execution_seconds": times.median() if len(times) else None,
                               "q25_ttf_recorded_execution_seconds": times.quantile(.25) if len(times) else None,
                               "q75_ttf_recorded_execution_seconds": times.quantile(.75) if len(times) else None,
                               "time_runs": len(times), "total_wall_time_available": False,
                               **{f"runs_{m}": int(v[m].notna().sum()) for m in ("prefix100_fr", "prefix300_fr", "prefix500_fr")},
                               **{f"mean_{m}": v[m].mean() if v[m].notna().any() else None for m in ("prefix100_fr", "prefix300_fr", "prefix500_fr")}})
        costs.append({**base, "jobs": len(group), "charged_executions": int(group["charged_executions"].sum()),
                      "execution_seconds_observed": group["recorded_execution_seconds"].sum(min_count=1),
                      "active_seconds_lower_bound": group["recorded_active_seconds_lower_bound"].sum(min_count=1),
                      "generation_fitting_seconds_recorded": group["recorded_generation_fitting_seconds"].sum(min_count=1),
                      "persistence_seconds_recorded": group["recorded_persistence_seconds"].sum(min_count=1),
                      "inference_seconds_recorded": group.get("sum_agent_inference_seconds", pd.Series(dtype=float)).sum(min_count=1),
                      "environment_seconds_recorded": group.get("sum_environment_seconds", pd.Series(dtype=float)).sum(min_count=1),
                      "median_run_seconds_per_episode": v["seconds_per_valid_common_episode"].median() if len(v) else None,
                      "timed_jobs": int(group["recorded_active_seconds_lower_bound"].notna().sum()),
                      "median_active_seconds_lower_bound": group["recorded_active_seconds_lower_bound"].median(),
                      "q25_active_seconds_lower_bound": group["recorded_active_seconds_lower_bound"].quantile(.25),
                      "q75_active_seconds_lower_bound": group["recorded_active_seconds_lower_bound"].quantile(.75),
                      "median_recorded_execution_seconds": group["recorded_execution_seconds"].median() if group["recorded_execution_seconds"].notna().any() else None,
                      "q25_recorded_execution_seconds": group["recorded_execution_seconds"].quantile(.25),
                      "q75_recorded_execution_seconds": group["recorded_execution_seconds"].quantile(.75),
                      "runs_with_timing_gaps": int(group["active_timing_gap"].sum()),
                      "cost_scope": "tester jobs only; shared native training/preparation separate; nested costs not additive",
                      "campaign_elapsed_wall_seconds": None})
    write_csv(out_dir / "common_failure_rates.csv", aggregate)
    write_csv(out_dir / "execution_coverage.csv", coverage)
    write_csv(out_dir / "stability.csv", stability)
    write_csv(out_dir / "efficiency.csv", efficiency)
    write_csv(out_dir / "tester_costs.csv", costs)
    diversity = []
    types = pd.DataFrame(type_rows)
    if len(types):
        for key, group in types.groupby(["framework", "controller", "condition", "failure_type"]):
            fw, controller, condition, label = key
            diversity.append({"framework": fw, "controller": controller, "condition": condition, "failure_type": label,
                              "observed_executions": int(group["count"].sum()), "eligible_episodes": int(group["valid_episodes"].sum()),
                              "failing_episodes": int(group["failures"].sum()),
                              "run_mean_rate": group["rate_per_episode"].mean(),
                              **{f"rate_{k}": value for k, value in bootstrap(group["rate_per_episode"], [key, "failure_type"]).items()},
                              "constant_observed_rate": group["rate_per_episode"].nunique() == 1,
                              "pooled_share_of_failures": group["count"].sum() / group["failures"].sum() if group["failures"].sum() else None,
                              "multi_label": True, "claim": "observable physical labels, not distinct underlying defects"})
    write_csv(out_dir / "failure_diversity.csv", diversity)
    statistics = []
    # Main clean comparisons use all available compatible methods. Indago is
    # explicitly blocked, not a zero-valued competitor. Same rep number is not
    # evidence of a paired block; saved identities declare independent trials.
    for controller, group in valid[(valid["condition"] == "clean") & valid["eligible_complete_run"]].groupby("controller"):
        names = sorted(group["framework"].unique())
        if set(names) != set(COMMON_FRAMEWORKS):
            raise ValueError("Unexpected compatible comparison set; review before inference")
        for metric in ("fr", "prefix300_fr"):
            arrays = {name: group.loc[group["framework"] == name, metric].dropna().to_numpy(float) for name in names}
            if any(len(x) != 10 for x in arrays.values()):
                statistics.append({"controller": controller, "condition": "clean", "metric": metric,
                                   "test": "not_run", "reason": "ten complete observations per eligible framework required"})
                continue
            if not group["independent_tester_trials"].eq(True).all() or group["pairing_verified"].eq(True).any():
                raise ValueError("Independence/paired block declarations require manual review")
            allsame = len(set(np.concatenate(list(arrays.values())))) == 1
            h, p = (0., 1.) if allsame else stats.kruskal(*arrays.values())
            statistics.append({"controller": controller, "condition": "clean", "metric": metric,
                               "test": "Kruskal-Wallis", "statistic": h, "p_value": p,
                               "frameworks": names, "n_per_framework": 10,
                               "scope": "conditional independent tester-run distributions; not training-population inference"})
            pairs = []
            for a, b in itertools.combinations(names, 2):
                x, y = arrays[a], arrays[b]
                pvalue, allocations, extreme = exact_independent_permutation(x, y)
                delta = float(np.mean(x[:, None] > y[None, :]) - np.mean(x[:, None] < y[None, :]))
                pairs.append({"controller": controller, "condition": "clean", "metric": metric,
                              "test": "Exact independent permutation", "framework_a": a, "framework_b": b,
                              "statistic": abs(float(x.mean() - y.mean())), "p_value": pvalue, "cliffs_delta_a_minus_b": delta,
                              "exact_allocations": allocations, "extreme_allocations": extreme,
                              "mean_difference_a_minus_b": float(x.mean() - y.mean()),
                              "n_a": len(x), "n_b": len(y), "family_size": len(names) * (len(names) - 1) // 2,
                              "multiplicity_family": "all six pairwise comparisons in this controller and metric",
                              "assumptions": "exchangeable independent tester-run labels under null conditional on fixed subject; no paired design inferred"})
            ordered = sorted(range(len(pairs)), key=lambda i: pairs[i]["p_value"])
            previous = 0.
            for rank, i in enumerate(ordered):
                previous = max(previous, min(1., (len(pairs) - rank) * pairs[i]["p_value"]))
                pairs[i].update(p_holm=previous, reject_holm_005=previous <= .05)
            statistics.extend(pairs)
    for metric in ("fr", "prefix300_fr"):
        omnibus = [r for r in statistics if r.get("metric") == metric and r.get("test") == "Kruskal-Wallis"]
        previous = 0.
        for rank, row in enumerate(sorted(omnibus, key=lambda r: r["p_value"])):
            previous = max(previous, min(1., (len(omnibus) - rank) * row["p_value"]))
            row.update(p_holm=previous, family_size=len(omnibus),
                       multiplicity_family="two controller-profile omnibus tests in this endpoint",
                       reject_holm_005=previous <= .05)
    write_csv(out_dir / "statistics_all_pairs.csv", statistics)
    return {"rates": aggregate, "coverage": coverage, "efficiency": efficiency, "stability": stability, "costs": costs, "diversity": diversity, "statistics": statistics}


def run(evidence, output):
    evidence, output = Path(evidence), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    summary = json.loads((evidence / "EXPORT_SUMMARY.json").read_text())
    if summary["campaign_id"] != CAMPAIGN_ID:
        raise ValueError("Wrong campaign")
    tasks = json.loads((evidence / "metadata/TASKS.json").read_text())
    task_map = {x["relative_store"]: x for x in tasks}
    if len(task_map) != len(tasks):
        raise ValueError("Duplicate planned stores")
    units = summary["successful_units"]
    if len({x["relative_store"] for x in units}) != len(units) or {x["relative_store"] for x in units} != set(task_map):
        raise ValueError("Incomplete or duplicated exported store inventory")
    jobs, curves, types, inventories = [], [], [], []
    row_count = 0
    for index, unit in enumerate(units):
        task = task_map[unit["relative_store"]]
        metadata, rows, receipt = read_unit(evidence, unit, task)
        row_count += len(rows)
        inventory = {"store": unit["relative_store"], "role": task["role"], "framework": task.get("framework"),
                     "controller": task.get("controller"), "condition": task.get("condition"), "tester_rep": task.get("tester_rep"),
                     "rows": len(rows), "review_file": unit["review_file"], "sha256": unit["review_sha256"],
                     "bytes": unit["review_bytes"], "payload_hashes_verified": True,
                     "frozen_identity_verified": True, "frozen_head_verified": True,
                     "dictionary_assets_verified": verify_dictionary(metadata)}
        inventories.append(inventory)
        if task["role"] == "tester_job":
            job, curve, typ = analyze_job(task, metadata, rows)
            jobs.append(job)
            curves.extend(curve)
            types.extend(typ)
        if (index + 1) % 100 == 0:
            print(f"Validated {index + 1}/{len(units)} stores; {row_count:,} retained rows", flush=True)
    if row_count != summary["records_exported"]:
        raise ValueError("Global row count mismatch")
    write_csv(output / "store_integrity.csv", inventories)
    write_csv(output / "job_metrics.csv", jobs)
    write_json(output / "job_metrics.json", jobs)
    write_csv(output / "run_failure_labels.csv", types)
    separate_roles = []
    diagnostic_rows = []
    for job in jobs:
        fields = {k: job[k] for k in ("framework", "controller", "condition", "tester_rep", "job_id", "native_unit")}
        for role in job["role_outcomes"]:
            separate_roles.append({**fields, **role})
        for key in ("low_return350_diagnostic", "invalid_action", "setup_terminated", "process_error"):
            diagnostic_rows.append({**fields, "diagnostic": key, "count": job["diagnostic_counts"].get(key, 0), "records": job["rows"],
                                    "interpretation": "diagnostic or execution issue, not a separate primary task failure type"})
    write_csv(output / "separate_role_outcomes.csv", separate_roles)
    write_csv(output / "diagnostics.csv", diagnostic_rows)
    curve_df = pd.DataFrame(curves)
    curve_df.to_csv(output / "discovery_curves.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    results = aggregate_results(jobs, types, output)
    audit = {"reporting_id": REPORTING_ID, "campaign_id": CAMPAIGN_ID, "review_archive_sha256": EXPECTED_ARCHIVE_SHA256,
             "stores_verified": len(inventories), "tester_job_stores": len(jobs), "retained_rows": row_count,
             "tester_rows": sum(x["rows"] for x in jobs), "validation_rows": row_count - sum(x["rows"] for x in jobs),
             "all_review_payload_hashes_verified": True, "all_frozen_identity_and_HEAD_checks_passed": True,
             "all_common_final_state_checks_passed": True,
             "raw_trajectories_independently_recomputed_here": False, "new_counterfactual_replay": False,
             "source_experiments_executed": False, "source_evidence_modified": False,
             "bootstrap_resamples": BOOTSTRAP_RESAMPLES, "bootstrap_seed_base": BOOTSTRAP_SEED,
             "uncertainty_scope": "tester repetitions conditional on fixed checkpoint/controller/shared assets",
             "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
             "scipy": __import__("scipy").__version__,
             "limitations": ["Review export contains reduced physical trace summaries, not full raw trajectories",
                             "Counterfactual evidence is saved annotation evidence, not fresh independent replay",
                             "Shared preparation and recovery timing are not fully allocatable to tests",
                             "APFD/APFDc unavailable without validated test-by-fault detection matrix",
                             "Frozen evidence snapshot, not live Drive state"]}
    write_json(output / "analysis_audit.json", audit)
    write_json(output / "aggregate_results.json", results)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--work-dir")
    args = parser.parse_args()
    evidence = prepare_evidence(args.evidence, args.work_dir)
    print(json.dumps(run(evidence, Path(args.output)), indent=2))


if __name__ == "__main__":
    main()
