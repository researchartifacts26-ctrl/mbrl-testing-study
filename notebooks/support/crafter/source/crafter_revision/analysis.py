"""Read-only evidence analysis and repetition-specific exports.

This module never imports JAX, instantiates an environment or launches learning.
It writes only review exports, never experiment state. Native decisions are not
converted into episode failures; missing values retain reasons.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
import csv
import base64
import html
import json
import math
from pathlib import Path
import shutil
import zipfile

import numpy as np

from .config import FRAMEWORKS, SEARCH_FRAMEWORKS, paths
from .oracles import claim_confusion
from .persistence import Journal
from .planning import eligibility, NATIVE_ONLY
from .util import EvidenceError, digest, file_hash, now, plain, read_json, stable_seed, write_json


def _csv(path, rows, *, columns=None):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    columns = columns or list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.DictWriter(out, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, allow_nan=False) if isinstance(v, (dict, list)) else v
                             for k, v in row.items() if k in columns})


def read_runs(config, *, reps=None):
    pp = paths(config)
    requested = set(reps or config["repetitions"])
    runs, seen = [], {}
    for rep in sorted(requested):
        directory = pp["runs"] / f"rep_{rep:02d}"
        if not directory.exists():
            continue
        for head_path in sorted(directory.glob("*/HEAD.json")):
            head = read_json(head_path)
            identity = head["identity"]
            run_id = head["identity_id"]
            if run_id in seen:
                if seen[run_id] != head["sha256"]:
                    raise EvidenceError("Duplicate exported run has conflicting histories")
                continue
            seen[run_id] = head["sha256"]
            journal = Journal(head_path.parent, identity, read_only=True)
            rows = [r["result"] for r in journal.requests.values()]
            if any(row.get("development_fixture") for row in rows) and not config.get("development_fixture"):
                raise EvidenceError("Production analysis refuses development fixture evidence")
            runs.append({"run_id": run_id, "identity": identity, "head": head,
                         "journal": journal, "rows": rows, "directory": head_path.parent})
    return runs


def summarize_run(run, config):
    identity, journal = run["identity"], run["journal"]
    rows = sorted(run["rows"], key=lambda r: r["physical_execution_index"])
    valid = [r for r in rows if r.get("oracle_eligible") and isinstance(r.get("failure"), bool)
             and r.get("output_role", "tested_subject") != "comparison_control"]
    failing = [r for r in valid if r["failure"]]
    cases = {r["case_id"] for r in valid}
    failing_cases = {r["case_id"] for r in failing}
    types = Counter(t for r in failing for t in set(r.get("failure_types", [])))
    diagnostics = Counter(t for r in valid for t in set(r.get("diagnostic_types", [])))
    semantic = Counter(digest(r.get("semantic_group", {})) for r in failing)
    behavioural_types = Counter(t for r in failing for t in set(r.get("behavioural_failure_labels", r.get("failure_types", []))))
    coverage = {cell for row in valid for cell in row.get("semantic_coverage_cells", [])}
    first = next((r for r in valid if r.get("failure") is True), None)
    sessions = list(journal.sessions.values())
    timing_complete = bool(sessions) and all(s.get("closed") and s.get("timing_complete") for s in sessions)
    observed_seconds = sum(s["cost"]["inclusive_elapsed_seconds"] for s in sessions)
    exclusive = Counter()
    for session in sessions:
        exclusive.update(session["cost"]["exclusive_seconds"])
    setup_wait = exclusive.get("shared_preparation_wait", 0.0)
    native_learning = exclusive.get("native_learning", 0.0)
    marginal_seconds = observed_seconds - setup_wait - native_learning
    if marginal_seconds < -1e-6:
        raise EvidenceError("Cost child scopes exceed observed inclusive elapsed time")
    # Chronological first failure time is only measured if every preceding
    # elapsed segment is available. Execution-only time is separately labelled.
    first_execution_time = None
    if first:
        first_execution_time = sum(r["execution_seconds"] for r in rows
                                   if r["physical_execution_index"] <= first["physical_execution_index"])
    comparable = identity["framework"] in SEARCH_FRAMEWORKS
    native_mixed = identity["framework"] in NATIVE_ONLY or identity["framework"] == "CUSUM-RL"
    entropy = None
    if semantic:
        probabilities = np.asarray(list(semantic.values()), float) / sum(semantic.values())
        entropy = float(-(probabilities * np.log2(probabilities)).sum())
    result = {"run_id": run["run_id"], "framework": identity["framework"], "condition": identity["condition"],
              "tester_rep": identity["tester_rep"], "model_id": identity["model_id"],
              "scientific_config_id": identity.get("scientific_config_id"),
              "native_unit": identity.get("output_unit"), "status": journal.status,
              "common_comparison_eligible": comparable,
              "charged_physical_executions": len(journal.attempts), "committed_episodes": len(rows),
              "eligible_task_episodes": len(valid), "task_failures": len(failing),
              "comparison_control_episodes": sum(r.get("output_role") == "comparison_control" for r in rows),
              "pure_reset_episodes": sum(not r.get("prefix_steps", 0) for r in valid),
              "prepared_start_episodes": sum(bool(r.get("prefix_steps", 0)) for r in valid),
              "failure_rate": len(failing) / len(valid) if valid and not native_mixed else None,
              "failure_rate_reason": "native_subjects_roles_or_population_units_are_not_one_FR_denominator" if native_mixed else None if valid else "no_oracle_eligible_episodes",
              "distinct_valid_cases": len(cases), "distinct_failing_cases": len(failing_cases),
              "repeated_case_count": len(valid) - len(cases),
              "duplicate_rate": (len(valid) - len(cases)) / len(valid) if valid else None,
              "invalid_or_incomplete_episodes": sum(not r.get("oracle_eligible") or not isinstance(r.get("failure"), bool) for r in rows),
              "invalid_execution_rate": (sum(not r.get("oracle_eligible") or not isinstance(r.get("failure"), bool) for r in rows) / len(rows)) if rows else None,
              "invalid_execution_rate_unit": "committed_execution_outcomes; generation_rejections_are_separate",
              "failure_type_count": len(types), "failure_types": dict(types),
              "behavioural_failure_type_counts": dict(behavioural_types),
              "observed_semantic_state_cells": len(coverage),
              "semantic_state_coverage_fraction": None,
              "semantic_state_coverage_reason": "reachable_state_denominator_not_established",
              "diagnostic_types": dict(diagnostics), "semantic_failure_group_count": len(semantic),
              "semantic_group_entropy_bits": entropy,
              "diversity_unit": "observed_behaviour_groups_not_root_faults",
              "first_failure_physical_execution": first["physical_execution_index"] if first else None,
              "ttf_censored": first is None, "censoring_executions": len(journal.attempts),
              "first_failure_execution_seconds": first_execution_time,
              "first_failure_wall_seconds": first.get("inclusive_elapsed_to_completion_seconds") if first and first.get("inclusive_elapsed_to_completion_observed") else None,
              "first_failure_wall_reason": None if first and first.get("inclusive_elapsed_to_completion_observed") else
              "no_failure_censored_or_prior_interrupted_timing_tail_missing",
              "observed_wall_seconds_lower_bound": observed_seconds,
              "total_wall_seconds": observed_seconds if timing_complete else None,
              "timing_complete": timing_complete,
              "timing_reason": None if timing_complete else "interrupted_or_unclosed_invocation; observed lower bound only",
              "marginal_testing_seconds": marginal_seconds if timing_complete else None,
              "shared_preparation_wait_seconds": setup_wait, "native_learning_seconds": native_learning,
              "exclusive_cost_seconds": dict(exclusive),
              "seconds_per_failure": marginal_seconds / len(failing) if timing_complete and failing else None,
              "seconds_per_failure_reason": None if timing_complete and failing else "no_failures_or_incomplete_timing",
              "physical_environment_steps": sum(r.get("cost", {}).get("environment_steps", r.get("length", 0)) for r in rows),
              "native_decisions": len(journal.decisions),
              "native_alarms": sum(d.get("alarm", d.get("native_alarm")) is True for d in journal.decisions),
              "native_inconclusive": sum(d.get("status") in ("inconclusive", "pending", "pending_prerequisite") for d in journal.decisions),
              "interrupted_attempts": sum(bool(a.get("interrupted")) for a in journal.attempts.values()),
              "APFD": None, "APFDc": None,
              "APFD_reason": "No common ordered test-by-distinct-fault detection matrix; failing episodes are not fault columns",
              "head_hash": journal.head_hash}
    if native_mixed:
        result.update(first_failure_physical_execution=None, first_failure_execution_seconds=None,
                      first_failure_wall_seconds=None, ttf_censored=None,
                      first_failure_wall_reason="native_mixed_unit; see native_outcomes_by_subject_role",
                      seconds_per_failure=None, seconds_per_failure_reason="native_mixed_unit")
    for prefix in config["budgets"]["report_prefixes"]:
        selected = [r for r in valid if r["physical_execution_index"] <= prefix]
        reached = len(journal.attempts) >= prefix
        result[f"prefix_{prefix}_reached"] = reached
        result[f"prefix_{prefix}_failures"] = sum(r["failure"] for r in selected) if reached else None
        result[f"prefix_{prefix}_eligible"] = len(selected) if reached else None
        result[f"prefix_{prefix}_reason"] = None if reached else "actual_physical_prefix_not_reached"
    return result


def completion_table(config, metrics, reps):
    by_key = defaultdict(list)
    for metric in metrics:
        by_key[(metric["framework"], metric["condition"], metric["tester_rep"])].append(metric)
    result = []
    for row in eligibility(config):
        native_unit = row["framework"] in NATIVE_ONLY or row["framework"] == "CUSUM-RL"
        execution_reps = [config["first_rep"]] if native_unit and config["first_rep"] in reps else [] if native_unit else reps
        for rep in execution_reps:
            candidates = by_key.get((row["framework"], row["condition"], rep), [])
            completed = [r for r in candidates if r["status"] in ("completed", "budget_exhausted")]
            # Supplying a previously missing external artifact creates a new
            # identified job. Retain the old pending history, but do not let it
            # hide a single valid completion or silently choose among two.
            item = completed[0] if len(completed) == 1 else candidates[0] if len(candidates) == 1 else None
            ambiguous = len(completed) > 1
            result.append({"framework": row["framework"], "condition": row["condition"],
                           "tester_rep": rep, "output_unit": row["output_unit"],
                           "tester_rep_is_execution_anchor_only": native_unit,
                           "status": "ambiguous_multiple_completed_identities" if ambiguous else item["status"] if item else
                                     "multiple_pending_identities" if candidates else "not_started",
                           "candidate_run_ids": [r["run_id"] for r in candidates],
                           "committed_episodes": item["committed_episodes"] if item else 0,
                           "native_decisions": item["native_decisions"] if item else 0,
                           "result_available": item is not None,
                           "complete_native_path": bool(item and item["status"] == "completed"),
                           "timing_complete": item["timing_complete"] if item else None})
    return result


@lru_cache(maxsize=4)
def _allocations(total, nleft):
    return np.asarray(list(combinations(range(total), nleft)), dtype=np.int16)


def exact_independent_test(left, right):
    x, y = np.asarray(left, float), np.asarray(right, float)
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not len(x) or not len(y):
        raise EvidenceError("Statistical observations must be finite nonempty run values")
    count = math.comb(len(x) + len(y), len(x))
    if count > 2_000_000:
        raise EvidenceError("Exact independent test exceeds declared small-sample allocation bound")
    values = np.concatenate([x, y]); values -= values.mean()
    sums = values[_allocations(len(values), len(x))].sum(axis=1)
    permuted = sums / len(x) - (values.sum() - sums) / len(y)
    effect = float(x.mean() - y.mean())
    tolerance = 64 * np.finfo(float).eps * max(1.0, float(np.abs(values).max()))
    p = float(np.mean(np.abs(permuted) >= abs(effect) - tolerance))
    delta = float(np.sign(x[:, None] - y).mean())
    return {"p_value": p, "mean_difference": effect, "cliffs_delta": delta,
            "permutations": count, "test": "exact_independent_label_permutation_two_sided_absolute_mean",
            "assumption": "independent tester trials and exchangeable labels under equal distributions"}


def holm(values, family_size=None):
    total = family_size or len(values)
    if total < len(values):
        raise EvidenceError("Multiplicity family cannot omit planned contrasts")
    result, previous = [None] * len(values), 0.0
    tested = sorted((v, i) for i, v in enumerate(values) if v is not None)
    for rank, (value, i) in enumerate(tested):
        previous = max(previous, min(1.0, (total - rank) * value)); result[i] = previous
    return result


def bootstrap_mean(values, *, seed, resamples):
    values = np.asarray(values, float)
    if len(values) < 2:
        return {"mean": float(values[0]) if len(values) else None, "ci_low": None, "ci_high": None,
                "ci_reason": "fewer_than_two_independent_units"}
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(0, len(values), (resamples, len(values)))].mean(axis=1)
    low, high = np.quantile(draws, [.025, .975])
    return {"mean": float(values.mean()), "ci_low": float(low), "ci_high": float(high),
            "ci_reason": "degenerate_empirical_distribution" if low == high else None,
            "ci_method": "run_level_percentile_bootstrap", "ci_seed": seed, "ci_resamples": resamples}


def inferential_analysis(metrics, config, *, selected_reps):
    """All eligible frameworks, never outcome-selected top five.

    Same repetition numbers across independently generated suites do not create
    paired blocks. A single task does not support architecture rank inference.
    """
    from scipy.stats import kruskal, spearmanr
    final = set(selected_reps) == set(config["repetitions"])
    contrasts, global_tests, summaries, correlations = [], [], [], []
    if not final:
        return {"status": "descriptive_partial_review", "reason": "final inference requires all ten declared tester trials",
                "summaries": [], "contrasts": [], "global_tests": [], "correlations": []}
    groups = defaultdict(list)
    for row in metrics:
        if row["common_comparison_eligible"]:
            groups[(row["condition"], row["framework"])].append(row)
    planned_frameworks = list(SEARCH_FRAMEWORKS)
    for condition in config["conditions"]:
        for metric in config["statistics"]["primary_metrics"] + ["marginal_testing_seconds"]:
            samples = {}
            for framework in planned_frameworks:
                rows = [r for r in groups[(condition, framework)] if r["status"] in ("completed", "budget_exhausted")]
                by_rep = {r["tester_rep"]: r for r in rows}
                eligible = (len(rows) == len(config["repetitions"]) and set(by_rep) == set(config["repetitions"]) and
                            all(r["status"] in ("completed", "budget_exhausted") and r[metric] is not None
                                for r in rows) and len({r["model_id"] for r in rows}) == 1 and
                            len({r["scientific_config_id"] for r in rows}) == 1)
                if eligible:
                    values = [by_rep[r][metric] for r in config["repetitions"]]
                    samples[framework] = values
                    summaries.append({"condition": condition, "framework": framework, "metric": metric,
                                      "n": len(values), **bootstrap_mean(values,
                                      seed=stable_seed(config["master_seed"], condition, framework, metric),
                                      resamples=config["statistics"]["bootstrap_resamples"])})
                else:
                    summaries.append({"condition": condition, "framework": framework, "metric": metric,
                                      "n": len(rows), "mean": None, "ci_low": None, "ci_high": None,
                                      "ci_reason": "missing_invalid_incompatible_or_incomplete_ten_run_set"})
            if len(samples) >= 3:
                arrays = list(samples.values())
                if len(set(np.concatenate(arrays))) == 1:
                    h, p = 0.0, 1.0
                else:
                    test = kruskal(*arrays); h, p = float(test.statistic), float(test.pvalue)
                global_tests.append({"condition": condition, "metric": metric, "frameworks": list(samples),
                                     "test": "Kruskal_Wallis_independent_tester_trials", "statistic": h, "p_value": p,
                                     "scope": "conditional_on_fixed_Crafter_subject; not architecture ranking"})
            current = []
            for left, right in combinations(planned_frameworks, 2):
                row = {"condition": condition, "metric": metric, "left": left, "right": right,
                       "family": f"{condition}/{metric}/all_prespecified_search_pairs", "p_value": None,
                       "reason": "missing_valid_ten_run_group"}
                if left in samples and right in samples:
                    row.update(exact_independent_test(samples[left], samples[right])); row["reason"] = None
                current.append(row)
            adjusted = holm([r["p_value"] for r in current])
            for row, adj in zip(current, adjusted):
                row["p_holm"] = adj
                row["reject"] = adj < config["statistics"]["alpha"] if adj is not None else None
            contrasts.extend(current)
        for framework in planned_frameworks:
            rows = [r for r in groups[(condition, framework)] if r["status"] in ("completed", "budget_exhausted")]
            if (len(rows) == 10 and {r["tester_rep"] for r in rows} == set(config["repetitions"]) and
                len({r["model_id"] for r in rows}) == 1 and len({r["scientific_config_id"] for r in rows}) == 1 and
                all(r.get("failure_rate") is not None for r in rows)):
                x = [r["failure_rate"] for r in rows]; y = [r["semantic_failure_group_count"] for r in rows]
                if len(set(x)) > 1 and len(set(y)) > 1:
                    test = spearmanr(x, y)
                    correlations.append({"condition": condition, "framework": framework, "n_runs": 10,
                                         "rho": float(test.statistic), "p_value": float(test.pvalue),
                                         "claim": "exploratory_run_level_rate_diversity_association_not_equivalence"})
    for target in (global_tests, correlations):
        adjusted = holm([r["p_value"] for r in target])
        for row, value in zip(target, adjusted): row["p_holm"] = value
    return {"status": "final_eligible_groups_only", "summaries": summaries, "contrasts": contrasts,
            "global_tests": global_tests, "correlations": correlations,
            "paired_test_note": "Friedman/Nemenyi not applied without genuinely matched independent blocks; run labels alone are not matching",
            "native_population_note": "Native p-values are retained as decisions, never averaged across reused populations"}


def _plots(output, metrics, config):
    if not metrics:
        return []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors_path = Path(__file__).resolve().parents[1] / "config" / "visual_identity.json"
    palette = read_json(colors_path)["FRAMEWORK_COLORS"]
    saved = []
    for condition in config["conditions"]:
        selected = [r for r in metrics if r["condition"] == condition and r["failure_rate"] is not None
                    and r["common_comparison_eligible"]]
        if not selected:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(13, max(4, len(set(r['framework'] for r in selected)) * .33)))
        names = [n for n in FRAMEWORKS if any(r["framework"] == n for r in selected)]
        for index, framework in enumerate(names):
            rows = [r for r in selected if r["framework"] == framework]
            for axis, field in zip(axes, ("failure_rate", "distinct_failing_cases")):
                values = [r[field] for r in rows]
                axis.scatter(values, [index] * len(values), color=palette[framework], marker="o", s=30, alpha=.8)
                axis.plot([np.mean(values)], [index], marker="|", color="black", markersize=13)
                axis.set_yticks(range(len(names)), names); axis.grid(axis="x", alpha=.2)
        axes[0].set_xlabel("Task failure rate per eligible tester run")
        axes[0].set_xlim(-.02, 1.02)
        axes[1].set_xlabel("Distinct failing configurations per tester run")
        fig.suptitle(f"DreamerV3–Crafter | {condition} | observed runs only")
        fig.tight_layout()
        target = output / f"outcomes_{condition}.png"
        fig.savefig(target, dpi=180); plt.close(fig); saved.append(target)
    return saved


def _html_table(rows, columns, *, limit=200):
    if not rows:
        return "<p>No committed evidence for this section.</p>"
    head = "".join(f"<th>{html.escape(k)}</th>" for k in columns)
    body = []
    for row in rows[:limit]:
        values = []
        for key in columns:
            value = row.get(key)
            display = "—" if value is None else f"{value:.4g}" if isinstance(value, float) else str(value)
            values.append("<td>" + html.escape(display) + "</td>")
        body.append("<tr>" + "".join(values) + "</tr>")
    return f"<div class='scroll'><table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"


def review(config, *, reps=None, sample_traces=6):
    selected = sorted(set(reps or config["repetitions"]))
    if not set(selected).issubset(config["repetitions"]):
        raise EvidenceError("Review selectors contain an unplanned repetition")
    pp = paths(config)
    label = "rep_" + "_".join(f"{r:02d}" for r in selected) if len(selected) <= 3 else "reps_" + "_".join(map(str, selected))
    output = pp["reviews"] / label
    output.mkdir(parents=True, exist_ok=True)
    # This directory is a regenerated view, never source evidence. Remove only
    # known derived figure/sample files so stale images cannot enter a new ZIP.
    for pattern in ('outcomes_*.png', 'discovery_curves_*.png', 'cost_effectiveness_*.png', 'observed_semantic_overlap_*.png'):
        for old in output.glob(pattern): old.unlink()
    if (output / 'sample_traces').exists():
        shutil.rmtree(output / 'sample_traces')
    runs = read_runs(config, reps=selected)
    metrics = [summarize_run(run, config) for run in runs]
    completion = completion_table(config, metrics, selected)
    decisions = [d for run in runs for d in run["journal"].decisions]
    # Only claim-specific independent truth/control laws support FPR. Unknown
    # positives remain unknown even when a component recipe was injected.
    confusion_groups = defaultdict(list)
    for item in decisions:
        confusion_groups[(item.get("framework"), item.get("condition"), item.get("claim"), item.get("unit"))].append(item)
    false_positive_rows = []
    for (framework, condition, claim, unit), items in confusion_groups.items():
        observations, truths = [], []
        for item in items:
            unit_id = item.get("unit_id", item.get("decision_id"))
            observations.append({"claim": claim, "unit_id": unit_id, "alarm": item.get("alarm", item.get("native_alarm"))})
            if isinstance(item.get("truth"), bool) and item.get("truth_reason"):
                truths.append({"claim": claim, "unit_id": unit_id, "positive": item["truth"]})
        false_positive_rows.append({"framework": framework, "condition": condition, "claim": claim,
                                    "unit": unit, **claim_confusion(observations, truths)})
    rows = [row for run in runs for row in run["rows"]]
    native_outcomes = []
    by_native = defaultdict(list)
    for row in rows:
        if row["framework"] in NATIVE_ONLY:
            by_native[(row["framework"], row.get("experiment_condition", row["condition"]), row.get("model_id"), row.get("role"), row.get("training_instance_id"))].append(row)
    for (framework, condition, model_id, role, training_instance), items in by_native.items():
        valid_items = [r for r in items if r.get("oracle_eligible") and isinstance(r.get("failure"), bool)]
        failures = sum(r["failure"] for r in valid_items)
        native_outcomes.append({"framework": framework, "condition": condition, "model_id": model_id,
                                "role": role, "training_instance_id": training_instance,
                                "eligible_episodes": len(valid_items), "failures": failures,
                                "descriptive_task_failure_rate": failures / len(valid_items) if valid_items else None,
                                "unit": "episodes_conditional_on_this_native_subject_and_role; not independent_training_repetitions"})
    types, sensitivity = [], []
    for row in rows:
        for category in row.get("behavioural_failure_labels", row.get("failure_types", [])):
            types.append({"framework": row["framework"], "condition": row["condition"],
                          "tester_rep": row["tester_rep"], "episode_id": row["episode_id"],
                          "case_id": row["case_id"], "failure_type": category})
        if row.get("oracle_eligible"):
            outcome_achievements = row.get("newly_unlocked_achievements", row.get("raw_oracle_evidence", {}).get("achievements", row.get("achievements", {})))
            achievements = sum(float(v or 0) > 0 for v in outcome_achievements.values())
            for threshold in config["oracle"]["sensitivity_achievement_thresholds"]:
                sensitivity.append({"episode_id": row["episode_id"], "framework": row["framework"],
                                    "condition": row["condition"], "tester_rep": row["tester_rep"],
                                    "minimum_achievements": threshold, "failure": "death" in row.get("failure_types", []) or achievements < threshold,
                                    "posthoc_relabel_only_no_new_executions": True})
    faults = []
    for file in sorted((pp["artifacts"] / "fault_validation").glob("*/validation_manifest.json")):
        faults.extend(read_json(file).get("pairs", []))
    discovery_truth = []
    selected_run_ids = {r["run_id"] for r in metrics}
    for directory in sorted((pp["artifacts"] / "discovery_validation").glob("*")):
        if directory.name in selected_run_ids:
            file = directory / "validation_manifest.json"
            if not file.exists(): file = directory / "validation_partial.json"
            if file.exists(): discovery_truth.extend(read_json(file).get("pairs", []))
    fault_detection = []
    grouped_fault = defaultdict(list)
    for row in discovery_truth:
        grouped_fault[(row["framework"], row["condition"], row["tester_rep"])].append(row)
    for (framework, condition, rep), pairs in grouped_fault.items():
        induced = [r for r in pairs if r.get("induced_failure") is True]
        known = [r for r in pairs if r.get("induced_failure") is not None]
        first_induced = min(induced, key=lambda r: r["source_physical_execution_index"], default=None)
        source = next((r for r in rows if first_induced and r["episode_id"] == first_induced["source_episode_id"]), None)
        fault_detection.append({"framework": framework, "condition": condition, "tester_rep": rep,
                                "sampled_cases": len(pairs), "known_truth_cases": len(known),
                                "unknown_truth_cases": len(pairs) - len(known), "verified_induced_cases": len(induced),
                                "verified_inherited_cases": sum(r.get("inherited_failure") is True for r in pairs),
                                "fault_behaviour_exposed": bool(induced),
                                "first_verified_induced_physical_execution": min((r["source_physical_execution_index"] for r in induced), default=None),
                                "first_verified_induced_search_wall_seconds": source.get("inclusive_elapsed_to_completion_seconds") if source and source.get("inclusive_elapsed_to_completion_observed") else None,
                                "verified_discovery_time_scope": "retrospectively_validated_search_position; independent_validation_cost_reported_separately",
                                "verified_discovery_time_reason": None if source and source.get("inclusive_elapsed_to_completion_observed") else "no_verified_induced_case_or_missing_prior_elapsed_segment",
                                "claim": "detectability_on_the_validated_search_case_subset; unsampled_cases_unknown"})
    stats = inferential_analysis(metrics, config, selected_reps=selected)
    tables = {"run_metrics": metrics, "completion": completion, "native_decisions": decisions,
              "failure_types": types, "fault_validation": faults, "oracle_sensitivity": sensitivity,
              "claim_specific_false_positives": false_positive_rows,
              "native_outcomes_by_subject_role": native_outcomes,
              "discovery_matched_truth": discovery_truth, "component_detection": fault_detection,
              "summary_statistics": stats["summaries"], "pairwise_tests": stats["contrasts"],
              "global_tests": stats["global_tests"], "rate_diversity_correlations": stats["correlations"]}
    from .analysis_extra import supplemental_tables
    from .cost_analysis import cost_tables
    tables.update(supplemental_tables(runs, metrics, discovery_truth, config))
    tables.update(cost_tables(config, runs))
    for name, table in tables.items():
        _csv(output / f"{name}_{label}.csv", table)
    write_json(output / f"analysis_{label}.json", {"created_at": now(), "selected_repetitions": selected,
               "metrics": metrics, "completion": completion, "native_decisions": decisions,
               "claim_specific_false_positives": false_positive_rows,
               "native_outcomes_by_subject_role": native_outcomes,
               "discovery_matched_truth": discovery_truth, "component_detection": fault_detection,
               "fault_validation": faults, "statistics": stats, "read_only_campaign": True,
               "cost_summary": tables["cost_summary"], "cost_coverage": tables["cost_coverage"],
               "supplemental_scope_notes": tables["supplemental_scope_notes"],
               "complete_csv_tables": {name: {"path": f"{name}_{label}.csv", "rows": len(table)} for name, table in tables.items()}})
    plots = _plots(output, metrics, config)
    from .analysis_figures import supplemental_figures
    plots += supplemental_figures(output, tables, config)
    scope_notes = [
        "This review reads immutable commits only. It does not launch learning or change experiment state.",
        "Native framework alarms, population verdicts and task failures have different units and remain separate.",
        "Zero observed failures makes TTF censored; it does not make TTF zero.",
        "APFD/APFDc are undefined without a justified common ordered test–fault matrix. Failed episodes are not distinct faults.",
        "Repeated cases and semantic behaviour groups are reported separately from known component-fault identities.",
        "One repetition is descriptive. Final tests require ten valid compatible tester trials per compared group.",
        "Crafter and Dreamer architecture are confounded in this subject; results support conditional claims.",
        "Missing native assets, failed preconditions and pending learning populations are not completed native results.",
    ]
    html_report = "<!doctype html><html><head><meta charset='utf-8'><title>Crafter review</title><style>" \
                  "body{font:15px/1.55 system-ui,sans-serif;max-width:1300px;margin:36px auto;padding:0 24px;color:#182331}" \
                  "h1,h2{color:#24445f}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:8px;border-bottom:1px solid #d7e0e8;text-align:left}" \
                  "th{background:#edf3f7}.scroll{overflow:auto}img{max-width:100%}.note{background:#edf3f7;padding:16px;border-left:4px solid #E69F00}" \
                  "</style></head><body>" \
                  f"<h1>DreamerV3–Crafter review: {html.escape(label)}</h1><p>Generated {now()}</p>" \
                  f"<div class='note'><strong>{len(runs)} run histories found.</strong> Inferential status: {html.escape(stats['status'])}. " \
                  "This is observed evidence, not a declaration that all eighteen pipelines completed.</div>" \
                  "<h2>Completion and pending work</h2>" + _html_table(completion, ["framework", "condition", "tester_rep", "status", "committed_episodes", "native_decisions", "timing_complete"], limit=1000) + \
                  "<h2>Task outcomes and diversity</h2>" + _html_table(metrics, ["framework", "condition", "tester_rep", "status", "failure_rate", "distinct_failing_cases", "failure_type_count", "semantic_failure_group_count", "ttf_censored", "total_wall_seconds"]) + \
                  "<h2>Native decisions</h2>" + _html_table(decisions, ["framework", "condition", "tester_rep", "claim", "unit", "status", "native_alarm", "reason"]) + \
                  "<h2>Native outcomes by subject and role</h2>" + _html_table(native_outcomes, ["framework", "condition", "role", "training_instance_id", "eligible_episodes", "descriptive_task_failure_rate"]) + \
                  "<h2>Claim-specific false positives</h2>" + _html_table(false_positive_rows, ["framework", "condition", "claim", "unit", "fp", "tn", "unknown", "fpr", "fpr_reason"]) + \
                  "<h2>Verified component-fault discovery</h2>" + _html_table(fault_detection, ["framework", "condition", "tester_rep", "sampled_cases", "verified_induced_cases", "verified_inherited_cases", "unknown_truth_cases", "first_verified_induced_physical_execution"]) + \
                  "<h2>Measured marginal cost effectiveness</h2>" + _html_table(tables["measured_cost_effectiveness"], ["framework", "condition", "tester_rep", "failures_per_hour", "distinct_failing_cases_per_hour", "marginal_testing_seconds", "rate_reason"]) + \
                  "<h2>Physical work and missing timing</h2><p>Selected production runs plus all recorded shared preparation, development, validation and native work. Parent and child clocks are not added twice; this is not a campaign makespan.</p>" + _html_table(tables["cost_summary"], ["metric", "value", "unit", "complete", "interpretation"]) + \
                  "<h2>Cost evidence coverage</h2>" + _html_table(tables["cost_coverage"], ["scope", "complete", "reason"]) + \
                  "<h2>Effectiveness and efficiency</h2>" + _html_table(tables["effectiveness_efficiency_associations"], ["framework", "condition", "effectiveness_endpoint", "efficiency_endpoint", "observed_runs", "rho", "p_value", "p_holm", "reason"]) + \
                  "<h2>Independent component validation</h2>" + _html_table(faults, ["condition", "case_id", "classification", "induced_failure", "inherited_failure", "replay_verified", "reason"]) + \
                  "<h2>Interpretation limits</h2><ul>" + "".join("<li>"+html.escape(x)+"</li>" for x in scope_notes) + "</ul>" + \
                  "<p>The complete tables, including missing-value reasons, curve intervals, native units, scoped Pareto points and observed overlap, are saved as CSV. Displayed tables are previews.</p>" + \
                  "".join(f"<img src='data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}' alt='{html.escape(p.stem)}'>" for p in plots) + "</body></html>"
    report_path = output / f"Crafter_Review_{label}.html"
    report_path.write_text(html_report, encoding="utf-8")
    # Deterministic representative evidence: at least a failure/success/error when present.
    chosen = []
    for predicate in (lambda r: r.get("failure") is True, lambda r: r.get("failure") is False,
                      lambda r: bool(r.get("process_error"))):
        candidate = next((r for r in rows if predicate(r) and r not in chosen), None)
        if candidate: chosen.append(candidate)
    for row in rows:
        if len(chosen) >= sample_traces: break
        if row not in chosen: chosen.append(row)
    trace_dir = output / "sample_traces"
    trace_dir.mkdir(exist_ok=True)
    for row in chosen:
        source = pp["task"] / row["trace_path"]
        if not source.exists() or file_hash(source) != row["trace_sha256"]:
            raise EvidenceError("Representative committed trace is missing or corrupt")
        shutil.copy2(source, trace_dir / f"{row['episode_id']}.npz")
        if source.with_suffix(".json").exists():
            shutil.copy2(source.with_suffix(".json"), trace_dir / f"{row['episode_id']}.json")
    write_json(trace_dir / "index.json", chosen)
    export_files = [p for p in sorted(output.rglob("*")) if p.is_file() and p.suffix != ".zip" and p.name != "export_manifest.json"]
    manifest = {"export_id": digest([label, [r["head_hash"] for r in metrics]]),
                "study_id": config["study_id"], "selected_repetitions": selected,
                "run_ids": [r["run_id"] for r in metrics], "head_hashes": [r["head_hash"] for r in metrics],
                "read_only_review_export": True, "immutable_completed_export": False,
                "includes_full_raw_evidence": False, "full_evidence_location": str(pp["task"]),
                "files": [{"path": str(p.relative_to(output)), "sha256": file_hash(p), "size_bytes": p.stat().st_size} for p in export_files]}
    write_json(output / "export_manifest.json", manifest)
    archive = output / f"DreamerV3_Crafter_Diagnostics_{label}.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as out:
        for p in [*export_files, output / "export_manifest.json"]:
            out.write(p, str(p.relative_to(output)))
    result = {"review_html": str(report_path), "diagnostic_zip": str(archive),
              "manifest": str(output / "export_manifest.json"), "selected_repetitions": selected,
              "run_count": len(runs), "statistics_status": stats["status"]}
    print(json.dumps(result, indent=2), flush=True)
    return result
