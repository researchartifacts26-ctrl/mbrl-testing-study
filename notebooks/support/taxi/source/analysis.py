"""Derive Taxi tables and figures from verified execution journals.

Physical episodes, native decisions, training populations and internal fault
instances remain different units. This module never launches a subject or
turns a statistical decision into an episode-failure vector.
"""

import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiment_core import FRAMEWORKS, REACHABLE_STATES, RESET_STATES, slug
from study_io import BatchJournal, digest, file_hash, write_json
from visual_style import FRAMEWORK_COLORS, ENVIRONMENT_COLORS, FRAMEWORK_STYLES


COMPARABLE = {"QD-Testing", "MDPFuzz", "CureFuzz", "Indago", "GMBT"}
FAILURE_TYPES = ("illegal_pickup", "illegal_dropoff", "timeout", "policy_loop")


def dataframe(rows):
    """Keep structured fields recoverable as JSON when exported to CSV."""
    normalized = []
    for row in rows:
        normalized.append({k: json.dumps(v, ensure_ascii=False, sort_keys=True, allow_nan=False)
                           if isinstance(v, (dict, list, tuple)) else v for k, v in row.items()})
    return pd.DataFrame(normalized)


def save_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    table = dataframe(rows)
    table.to_csv(path, index=False)
    return table


def read_unit(directory, expected_identity):
    subject_path = directory / "subject.json"
    if not subject_path.exists():
        return None
    subject = json.loads(subject_path.read_text())
    if subject["fingerprint"] != digest(subject["definition"]):
        raise ValueError(f"Subject identity checksum mismatch: {directory}")
    if subject["definition"]["identity"] != expected_identity:
        raise ValueError("Unexpected subject identity in run directory")
    journal = BatchJournal(directory / "records", expected_identity)
    invocations = []
    starts = list((directory / "invocations").glob("*.started.json"))
    missing_finishes = []
    for start in starts:
        finish = start.with_name(start.name.replace(".started.json", ".finished.json"))
        if not finish.exists():
            missing_finishes.append(start.name)
        else:
            result = json.loads(finish.read_text())
            if result["status"] != "skipped":
                invocations.append(result)
    return {"subject": subject["definition"], "journal": journal, "records": journal.events(),
            "invocations": invocations, "uncaptured_invocations": missing_finishes}


def base_row(unit):
    return {"task": "taxi", "environment": "Taxi-v3", "agent": "dynaq",
            "framework": unit["framework"], "condition": unit["condition"], "run": unit["run"]}


def common_episode(record, primary_q):
    outcome = record["outcome"]
    return (primary_policy_record(record, primary_q) and outcome["complete_policy_episode"] and
            outcome["standard_reset_episode"] and not record["attack"] and
            not any(record["environment"][key] != value for key, value in {
                "slip_probability": 0, "step_reward": -1, "delivery_reward": 20,
                "illegal_reward": -10, "reward_scale": 1, "safety_monitor": None}.items()) and
            record["setup_steps"] == 0)


def primary_policy_record(record, primary_q):
    # Identical numeric tables can belong to different retrained checkpoints or
    # comparison arms. Content equality alone is insufficient provenance.
    return record["q_sha256"] == primary_q and record.get("policy_origin") == "primary_subject"


def exclusive_type(types):
    if "illegal_pickup" in types and "illegal_dropoff" in types:
        return "both_illegal_actions"
    for label in ("illegal_pickup", "illegal_dropoff", "policy_loop", "timeout"):
        if label in types:
            return label
    return "other_failure"


def derive_unit(unit, data):
    base = base_row(unit)
    episodes = [r for r in data["records"] if r["record_type"] == "episode"]
    decisions = [r for r in data["records"] if r["record_type"] == "decision"]
    primary_q = data["subject"]["primary_q_sha256"]
    same_subject = [r for r in episodes if primary_policy_record(r, primary_q)]
    common = [r for r in episodes if common_episode(r, primary_q)]
    failure_count = sum(r["outcome"]["failure"] for r in common)
    failed_starts = {r["start_state"] for r in common if r["outcome"]["failure"]}
    type_counts = Counter(t for r in common for t in set(r["outcome"]["failure_types"]))
    signature_counts = Counter("+".join(sorted(r["outcome"]["failure_types"])) for r in common if r["outcome"]["failure"])
    visited = {s for r in same_subject for s in [r["start_state"], *[t["next_state"] for t in r["trajectory"]]]}
    policy_visited = {s for r in same_subject if not r["role"].startswith("auxiliary")
                      for t in r["trajectory"] if t["phase"] == "policy" and t["actor"] == "policy"
                      for s in (t["state"], t["next_state"])}
    policy_nonterminal = {t["state"] for r in same_subject if not r["role"].startswith("auxiliary")
                          for t in r["trajectory"] if t["phase"] == "policy" and t["actor"] == "policy"}
    initial = {r["start_state"] for r in common}
    state_actions = {(t["state"], t["selected_action"]) for r in same_subject
                     if not r["role"].startswith("auxiliary") for t in r["trajectory"]
                     if t["phase"] == "policy" and t["actor"] == "policy"}
    invocations = data["invocations"]
    wall = sum(r["wall_seconds"] for r in invocations)
    elapsed = sum(r["execution_seconds"] for r in invocations)
    training = sum(r["training_seconds"] for r in invocations)
    persistence = sum(r["persistence_seconds"] for r in invocations)
    recovery = sum(r["recovery_seconds"] for r in invocations)
    overhead_with_validation = sum(r["other_framework_seconds"] for r in invocations)
    independent_validation = sum(r["wall_seconds"] for r in data["records"]
        if r["record_type"] == "cost" and r["category"] == "independent_alarm_validation")
    trace_validation = sum(r.get("independent_trace_validation_seconds", 0.0) for r in episodes)
    trace_validation_measured = all("independent_trace_validation_seconds" in r for r in episodes)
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
    hardware = sorted({r["hardware_id"] for r in invocations})
    first_failure = next((r for r in common if r["outcome"]["failure"]), None)
    continuous = (len(invocations) == 1 and partition_consistent and invocations[0]["status"] == "complete" and
                  not data["uncaptured_invocations"] and invocations[0].get("recovered_records", 0) == 0)
    primary_group = "initial_state_search" if unit["framework"] in COMPARABLE else "native_assay"
    metric = {**base, "complete": data["journal"].complete, "comparison_group": primary_group,
              "primary_eligible": unit["framework"] in COMPARABLE,
              "primary_q_sha256": primary_q, "distinct_evaluated_policies": len({r["q_sha256"] for r in episodes}),
              "actual_executions": len(episodes), "environment_transitions": sum(r["steps"] for r in episodes),
              "subject_policy_actions": sum(t["actor"] == "policy" for r in same_subject for t in r["trajectory"]),
              "all_evaluated_policy_actions": sum(t["actor"] == "policy" for r in episodes for t in r["trajectory"]),
              "setup_actions": sum(r["setup_steps"] for r in episodes),
              "common_subject_episodes": len(common), "common_task_failures": int(failure_count),
              "failure_rate": failure_count / len(common) if common else None,
              "distinct_failing_starts": len(failed_starts) if common else None,
              "failure_type_count": len(type_counts) if common else None,
              "failure_types": sorted(type_counts), "failure_signatures": dict(signature_counts),
              "initial_configuration_coverage_300": len(initial) / 300,
              "visited_state_coverage_500": len(policy_visited) / 500,
              "reachable_state_coverage_404": len(policy_visited) / 404,
              "nonterminal_state_coverage_400": len(policy_nonterminal) / 400,
              "state_action_coverage_2400": len(state_actions) / 2400,
              "auxiliary_inclusive_state_coverage_500": len(visited) / 500,
              "native_decisions": len(decisions),
              "native_alarms": sum(r["native_alarm"] is True for r in decisions),
              "native_inconclusive": sum(r["native_alarm"] is None for r in decisions),
              "wall_seconds": wall, "execution_seconds": elapsed, "training_seconds": training,
              "framework_overhead_seconds": overhead, "persistence_seconds": persistence,
              "independent_alarm_validation_seconds": independent_validation,
              "independent_trace_validation_seconds": trace_validation if trace_validation_measured else None,
              "native_wall_without_independent_validation_seconds": max(0.0, adjusted_wall) if adjusted_available else None,
              "timing_partition_consistent": partition_consistent,
              "tester_and_validation_residual_seconds": overhead_with_validation,
              "recovery_seconds": recovery, "cpu_seconds": sum(r["cpu_seconds"] for r in invocations),
              "subject_inference_seconds": sum(r["inference_seconds"] for r in same_subject),
              "all_policy_inference_seconds": sum(r["inference_seconds"] for r in episodes),
              "environment_seconds": sum(r["environment_seconds"] for r in episodes),
              "oracle_seconds": sum(r["oracle_seconds"] for r in episodes),
              "tester_intervention_seconds": sum(r.get("tester_intervention_seconds", 0) for r in episodes),
              "charged_executions_per_wall_second": len(episodes) / wall if wall else None,
              "wall_seconds_per_common_failure": wall / failure_count if failure_count else None,
              "first_failure_execution_index": next((i + 1 for i, r in enumerate(episodes)
                                                       if first_failure and r["episode_id"] == first_failure["episode_id"]), None),
              "first_failure_wall_seconds": first_failure["invocation_elapsed_seconds"] if first_failure and continuous else None,
              "first_failure_censored": first_failure is None,
              "censoring_execution_count": len(episodes), "censoring_wall_seconds": wall if continuous else None,
              "timing_complete": not data["uncaptured_invocations"], "timing_comparable": continuous,
              "hardware_ids": hardware, "uncaptured_invocations": data["uncaptured_invocations"],
              "zero_failures_not_equivalence": bool(common and failure_count == 0)}
    evidence_rows, curves, diversity, alarm_rows = [], [], [], []
    starts_seen, states_seen, failing_seen, types_seen, all_states_seen = set(), set(), set(), set(), set()
    policy_states_seen, primary_count = set(), 0
    for physical_index, record in enumerate(episodes, 1):
        is_common = common_episode(record, primary_q)
        primary_count += int(is_common)
        if primary_policy_record(record, primary_q):
            all_states_seen.add(record["start_state"])
            for step in record["trajectory"]:
                all_states_seen.update((step["state"], step["next_state"]))
                if step["phase"] == "policy" and step["actor"] == "policy" and not record["role"].startswith("auxiliary"):
                    states_seen.update((step["state"], step["next_state"]))
                    policy_states_seen.add(step["state"])
        if is_common:
            starts_seen.add(record["start_state"])
            if record["outcome"]["failure"]:
                failing_seen.add(record["start_state"])
                types_seen.update(record["outcome"]["failure_types"])
        curves.append({**base, "charged_execution": physical_index, "common_subject_episodes": primary_count,
                       "initial_configurations_seen": len(starts_seen), "initial_coverage_300": len(starts_seen) / 300,
                       "visited_states_seen": len(states_seen), "visited_coverage_500": len(states_seen) / 500,
                       "reachable_coverage_404": len(states_seen) / 404,
                       "nonterminal_coverage_400": len(policy_states_seen) / 400,
                       "all_interaction_coverage_500": len(all_states_seen) / 500,
                       "distinct_failing_starts": len(failing_seen), "failure_types_seen": len(types_seen)})
        evidence_rows.append({**base, "episode_id": record["episode_id"], "record_key": record["key"],
                              "role": record["role"], "q_sha256": record["q_sha256"],
                              "policy_origin": record.get("policy_origin", "unrecorded_legacy_origin"),
                              "primary_subject": primary_policy_record(record, primary_q),
                              "common_endpoint_eligible": is_common, "start_state": record["start_state"],
                              "end_state": record["end_state"], "return": record["return"],
                              "steps": record["steps"], "setup_steps": record["setup_steps"],
                              "policy_steps": record["policy_steps"], "task_failure": record["outcome"]["failure"],
                              "failure_types": record["outcome"]["failure_types"],
                              "failure_signature": "+".join(sorted(record["outcome"]["failure_types"])),
                              "exclusive_failure_type": exclusive_type(record["outcome"]["failure_types"])
                                   if record["outcome"]["failure"] else None,
                              "metadata": record["metadata"], "attack": record["attack"],
                              "environment_settings": record["environment"], "seed": record["environment_seed"],
                              "execution_seconds": record["execution_seconds"],
                              "inference_seconds": record["inference_seconds"],
                              "independent_trace_validation_seconds": record.get("independent_trace_validation_seconds"),
                              "source_directory": str(data["journal"].directory)})
    for label in FAILURE_TYPES:
        diversity.append({**base, "failure_type": label, "failure_episodes": type_counts[label],
                          "eligible_episodes": len(common), "all_failed_episodes": int(failure_count),
                          "prevalence_over_episodes": type_counts[label] / len(common) if common else None,
                          "prevalence_over_failures": type_counts[label] / failure_count if failure_count else None,
                          "multi_label": True, "exclusive_signature_counts": dict(signature_counts)})
    for record in decisions:
        truth = record.get("truth")
        boolean_truth = type(truth) is bool
        alarm = record["native_alarm"]
        confusion = (("T" if truth == alarm else "F") + ("P" if alarm else "N")
                     if boolean_truth and type(alarm) is bool else None)
        alarm_rows.append({**base, **record, "independent_truth_available": boolean_truth,
                           "confusion_class": confusion,
                           "false_positive_denominator_member": boolean_truth and truth is False and type(alarm) is bool,
                           "false_negative_denominator_member": boolean_truth and truth is True and type(alarm) is bool})
    return metric, evidence_rows, curves, diversity, alarm_rows


def native_confusion(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["framework"], row["condition"], row["run"], row["claim"], row["unit"],
                row.get("intervention_scope", "native_target"))].append(row)
    result = []
    for key, values in groups.items():
        counts = Counter(v["confusion_class"] for v in values if v["confusion_class"] is not None)
        negatives = counts["FP"] + counts["TN"]
        positives = counts["TP"] + counts["FN"]
        result.append({"framework": key[0], "condition": key[1], "run": key[2], "claim": key[3],
                       "native_unit": key[4], "intervention_scope": key[5],
                       "TP": counts["TP"], "FP": counts["FP"], "TN": counts["TN"], "FN": counts["FN"],
                       "native_decisions": len(values), "unvalidated_or_inconclusive": len(values) - sum(counts.values()),
                       "false_positive_rate": counts["FP"] / negatives if negatives else None,
                       "false_negative_rate": counts["FN"] / positives if positives else None,
                       "precision": counts["TP"] / (counts["TP"] + counts["FP"]) if counts["TP"] + counts["FP"] else None,
                       "recall": counts["TP"] / positives if positives else None,
                       "negative_reference_cases": negatives, "positive_reference_cases": positives,
                       "scope": "This claim and native decision unit only; not a universal framework FPR"})
    return result


def native_execution_diversity(rows):
    """Descriptive taxonomy in each actual execution role, preserving lineage.

Mutant, adapted and reward-policy subjects remain visible here without being
counted as the primary checkpoint or assigned a common testing budget.
"""
    fields = ("task", "environment", "agent", "framework", "condition", "run", "policy_origin", "role")
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in fields)].append(row)
    result = []
    for key, values in groups.items():
        complete = [row for row in values if type(row["task_failure"]) is bool]
        failures = [row for row in complete if row["task_failure"]]
        for label in FAILURE_TYPES:
            count = sum(label in row["failure_types"] for row in complete)
            result.append({**dict(zip(fields, key)), "failure_type": label,
                           "complete_policy_episodes": len(complete), "other_executions": len(values) - len(complete),
                           "failure_episodes": count, "all_failed_episodes": len(failures),
                           "prevalence_over_episodes": count / len(complete) if complete else None,
                           "prevalence_over_failures": count / len(failures) if failures else None,
                           "distinct_policy_hashes": len({row["q_sha256"] for row in values}),
                           "multi_label": True, "descriptive_only": True,
                           "scope": "actual_native_execution_role_not_a_common_eighteen_way_endpoint"})
    return result


def counterfactual_tables(root, config, fingerprint):
    pairs, detection = [], []
    for path in sorted((root / "counterfactual_validation").glob("*/*/run_*/subject.json")):
        subject = json.loads(path.read_text())
        ident = subject["definition"]["identity"]
        if ident["fingerprint"] != fingerprint:
            raise ValueError("Foreign counterfactual study")
        data = read_unit(path.parent, ident)
        values = [r for r in data["records"] if r["record_type"] == "decision"]
        pairs.extend(values)
        detection.append({"framework": ident["framework"].replace("CounterfactualValidation_", ""),
                          "condition": ident["condition"], "run": ident["run"],
                          "complete": data["journal"].complete, "validated_pairs": len(values),
                          "new_failing_episodes": sum(r["induced_failure"] for r in values),
                          "inherited_failing_episodes": sum(r["inherited_failure"] for r in values),
                          "detected_observable_internal_fault": any(r["induced_failure"] for r in values),
                          "intervention_scope": "matched_planning_exposure_subject_under_the_actual_test_rule",
                          "native_alarm_claim": False})
    return pairs, detection


def draw_figures(directory, run_rows, curve_rows, diversity_rows, confusion_rows):
    directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.bbox": "tight", "svg.fonttype": "none"})
    runs, curves, diversity = pd.DataFrame(run_rows), pd.DataFrame(curve_rows), pd.DataFrame(diversity_rows)
    if runs.empty:
        return

    def save(fig, name):
        for extension in ("png", "pdf", "svg"):
            fig.savefig(directory / (name + "." + extension), dpi=180)
        plt.close(fig)

    # One concise dashboard shows every method, including native missingness.
    baseline = runs[runs.condition.isin(["published", "native_clean"])]
    fig, axes = plt.subplots(1, 3, figsize=(17, 8), sharey=True)
    for i, name in enumerate(FRAMEWORKS):
        group = baseline[baseline.framework == name]
        for ax, field, label in zip(axes, ("common_subject_episodes", "native_decisions", "wall_seconds"),
                                   ("Actual common-subject episodes", "Native decisions (different units)", "Measured run wall time (s)")):
            values = group[field].dropna().to_numpy(dtype=float) if not group.empty else np.asarray([])
            if len(values):
                ax.scatter(values, np.full(len(values), i) + np.linspace(-.12, .12, len(values)),
                           color=FRAMEWORK_COLORS[name], s=18, alpha=.75)
                ax.plot([float(values.mean())], [i], marker="|", markersize=14, color="black")
            else:
                ax.text(.01, i, "not yet recorded", transform=ax.get_yaxis_transform(), color="#777777", va="center", fontsize=8)
            ax.set_xlabel(label)
            ax.grid(axis="x", alpha=.15)
    axes[0].set_yticks(range(len(FRAMEWORKS)), FRAMEWORKS)
    axes[0].invert_yaxis()
    fig.suptitle("Taxi — every recorded repetition; marks show the run mean\nNative decisions retain their own units; this is not an eighteen-way failure-rate ranking", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, .94))
    save(fig, "taxi_framework_overview")

    if not curves.empty:
        baseline_curves = curves[curves.condition == "published"]
        selected = [n for n in FRAMEWORKS if n in set(baseline_curves.framework)]
        for denominator, field, title in ((300, "initial_coverage_300", "Initial configuration coverage (300 standard resets)"),
                                         (500, "visited_coverage_500", "Subject policy state coverage (500 observation IDs; auxiliary walks excluded)"),
                                         (500, "all_interaction_coverage_500", "Framework interaction coverage (500 observation IDs; includes tester setups)")):
            fig, ax = plt.subplots(figsize=(11, 6))
            for name in selected:
                group = baseline_curves[baseline_curves.framework == name]
                # At a prefix, average only actual runs that reached it. A
                # native early stop is never padded with synthetic executions.
                pivot = group.pivot_table(index="charged_execution", columns="run", values=field)
                count = pivot.count(axis=1)
                full = count == len(pivot.columns)
                mean = pivot.mean(axis=1)
                linestyle, marker = FRAMEWORK_STYLES[name]
                ax.plot(mean.index, mean.values, color=FRAMEWORK_COLORS[name], label=name,
                        alpha=.9, linewidth=1.6, drawstyle="steps-post", linestyle=linestyle,
                        marker=marker, markersize=3, markevery=max(1, len(mean) // 12))
                if full.any():
                    common = pivot.loc[full]
                    ax.fill_between(common.index, common.quantile(.25, axis=1), common.quantile(.75, axis=1),
                                    color=FRAMEWORK_COLORS[name], alpha=.08, step="post")
            ax.set(xlabel="Charged physical executions, including setup and probes", ylabel="Coverage fraction",
                   title=title, ylim=(0, 1.02))
            if denominator == 500:
                ax.axhline(404 / 500, color="#555555", linestyle="--", linewidth=.8)
                ax.text(.98, 404 / 500 + .015, "404 reachable encodings / 500", transform=ax.get_yaxis_transform(),
                        ha="right", fontsize=9, color="#555555")
            ax.legend(ncol=3, fontsize=8, loc="lower right")
            ax.grid(alpha=.15)
            fig.text(.01, .005, "Bands: interquartile range where all runs reached the prefix. Lines past early stops use the available runs.", fontsize=8)
            fig.tight_layout(rect=(0, .025, 1, 1))
            suffix = "_all_interactions" if field == "all_interaction_coverage_500" else ""
            save(fig, f"taxi_coverage_{denominator}" + suffix)

        fig, axes = plt.subplots(6, 3, figsize=(15, 18), sharey=True)
        both_baselines = curves[curves.condition.isin(["published", "native_clean"])]
        for ax, name in zip(axes.flat, FRAMEWORKS):
            group = both_baselines[both_baselines.framework == name]
            if group.empty or group["visited_states_seen"].max() == 0:
                ax.text(.5, .45, "No primary-policy trajectory\ncoverage in this native assay",
                        transform=ax.transAxes, ha="center", va="center", fontsize=9, color="#666666")
            else:
                for _, run in group.groupby("run"):
                    ax.step(run.charged_execution, run.visited_coverage_500, where="post",
                            color=FRAMEWORK_COLORS[name], alpha=.32, linewidth=1)
                mean = group.groupby("charged_execution").visited_coverage_500.mean()
                ax.step(mean.index, mean.values, where="post", color=FRAMEWORK_COLORS[name], linewidth=1.8)
            ax.axhline(404 / 500, color="#777777", linestyle=":", linewidth=.7)
            ax.set_title(name, loc="left", fontsize=11)
            ax.set_ylim(0, 1.02)
            ax.grid(alpha=.12)
        fig.suptitle("Taxi — framework-by-framework coverage of the identified primary Q policy\n500 encoded states; thin lines are actual runs; derivative policies retain their native tables", fontsize=14)
        fig.supxlabel("Charged physical executions in each native procedure")
        fig.supylabel("Visited primary-policy states / 500")
        fig.tight_layout(rect=(.015, .015, 1, .965))
        save(fig, "taxi_coverage_by_framework")

    if not diversity.empty:
        fault = diversity[~diversity.condition.isin(["published", "native_clean", "clean", "sham"])]
        if not fault.empty:
            applicable = fault[fault.eligible_episodes > 0]
            table = applicable.pivot_table(index="framework", columns="failure_type",
                values="failure_episodes", aggfunc="sum").reindex(index=FRAMEWORKS, columns=FAILURE_TYPES)
            fig, ax = plt.subplots(figsize=(9, 8))
            matrix = table.to_numpy(float)
            palette = plt.get_cmap("Blues").copy()
            palette.set_bad("#eeeeee")
            shown = ax.imshow(np.ma.masked_invalid(np.log1p(matrix)), aspect="auto", cmap=palette)
            ax.set_xticks(range(len(table.columns)), table.columns, rotation=25, ha="right")
            ax.set_yticks(range(len(table.index)), table.index)
            for i in range(len(table.index)):
                for j in range(len(table.columns)):
                    value = matrix[i, j]
                    label = str(int(value)) if np.isfinite(value) else "N/A"
                    ax.text(j, i, label, ha="center", va="center", fontsize=8,
                            color="white" if np.isfinite(value) and shown.get_clim()[1]
                            and np.log1p(value) > .6 * shown.get_clim()[1] else "black")
            ax.set_title("Observed common-subject failure types under MBRL fault conditions\nOverlapping counts; N/A means no eligible episodes; colors use log(1 + count)")
            fig.colorbar(shown, ax=ax, label="log(1 + failure episodes)", shrink=.7)
            fig.tight_layout()
            save(fig, "taxi_failure_diversity")


def analyze(project, study_id):
    project = Path(project)
    root = project / "results/taxi/dynaq" / study_id
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["fingerprint"] != digest(manifest["definition"]):
        raise ValueError("Campaign manifest checksum mismatch")
    config = manifest["definition"]["config"]
    from campaign import expected_units
    planned = expected_units(config)
    units_path = root / "expected_units.json"
    units = json.loads(units_path.read_text()) if units_path.exists() else planned
    if units != planned:
        raise ValueError("Expected campaign units changed")
    output = project / "statistical_analysis/taxi" / study_id
    figures = project / "artifacts/taxi" / study_id
    output.mkdir(parents=True, exist_ok=True)
    run_rows, episodes, curves, diversity, alarms, coverage, native_summaries = [], [], [], [], [], [], []
    source_hashes = {}
    for unit in units:
        directory = root / "runs" / unit["condition"] / slug(unit["framework"]) / f"run_{unit['run']:02d}"
        ident = {"fingerprint": manifest["fingerprint"], **unit}
        data = read_unit(directory, ident)
        summary = None
        if data is not None and data["journal"].complete:
            committed = (data["journal"].last_state or {}).get("native_summary")
            summary_path = directory / "summary.json"
            summary = json.loads(summary_path.read_text()) if summary_path.exists() else committed
            if summary is not None and committed is not None and summary != committed:
                raise ValueError("Native summary does not match its committed completion evidence")
        coverage.append({**unit, "recorded": data is not None, "complete": bool(data and data["journal"].complete),
                         "framework_status": "native_assay_with_documented_Taxi_scope",
                         "native_status": summary.get("status", "complete") if summary else "pending",
                         "native_variant": summary.get("variant") if summary else None})
        if data is None:
            continue
        if manifest["definition"].get("schema_version", 1) >= 3:
            for record in data["records"]:
                if record["record_type"] == "episode" and record.get("policy_origin") not in {
                        "primary_subject", "reference_policy", "derived_trained_policy"}:
                    raise ValueError("A current-schema execution is missing its policy-origin identity")
        values = derive_unit(unit, data)
        census_path = root / "reference" / data["subject"]["primary_q_sha256"] / "census.json"
        if census_path.exists():
            saved_census = json.loads(census_path.read_text())
            if saved_census["sha256"] != digest(saved_census["payload"]):
                raise ValueError("Reference census checksum mismatch during analysis")
            census_rows = saved_census["payload"]["states"]
            known_failures = [census_rows[str(s)] for s in RESET_STATES if census_rows[str(s)]["failure"]]
            known_types = {t for row in known_failures for t in row["failure_types"]}
            values[0]["reference_failing_reset_states"] = len(known_failures)
            values[0]["failure_scenario_recall"] = (values[0]["distinct_failing_starts"] / len(known_failures)
                    if known_failures and values[0]["distinct_failing_starts"] is not None else None)
            values[0]["reference_failure_types"] = sorted(known_types)
            values[0]["reference_failure_type_coverage"] = (len(set(values[0]["failure_types"]) & known_types) / len(known_types)
                    if known_types and values[0]["common_subject_episodes"] else None)
        run_rows.append(values[0])
        episodes.extend(values[1]); curves.extend(values[2]); diversity.extend(values[3]); alarms.extend(values[4])
        for path in data["journal"].directory.glob("batch_*.json.gz"):
            source_hashes[str(path.relative_to(project))] = file_hash(path)
        if summary is not None:
            native_summaries.append(summary)
    pair_rows, detection = counterfactual_tables(root, config, manifest["fingerprint"])
    confusion = native_confusion(alarms)
    save_table(output / "framework_run_coverage.csv", coverage)
    save_table(output / "run_metrics.csv", run_rows)
    save_table(output / "episode_index.csv.gz", episodes)
    save_table(output / "coverage_progress.csv.gz", curves)
    save_table(output / "failure_diversity.csv", diversity)
    save_table(output / "native_execution_failure_diversity.csv", native_execution_diversity(episodes))
    save_table(output / "native_decisions.csv.gz", alarms)
    save_table(output / "native_alarm_validation.csv", confusion)
    save_table(output / "matched_counterfactuals.csv.gz", pair_rows)
    save_table(output / "mbrl_detection_by_run.csv", detection)
    catalogue_path = root / "fault_catalogue.json"
    catalogue = json.loads(catalogue_path.read_text()) if catalogue_path.exists() else []
    faults = [{k: v for k, v in row.items() if k not in {"subject_census", "reference_census"}} for row in catalogue]
    save_table(output / "fault_catalogue.csv", faults)
    from learning_frameworks import finalize_learning_assays
    native = finalize_learning_assays(native_summaries, required_runs=config["repetitions"])
    write_json(output / "mutation_native_analysis.json", native)
    for name, rows in native.items():
        if isinstance(rows, list):
            save_table(output / (name + ".csv"), rows)
    from inferential_statistics import compare_runs, compare_fault_detection, summarize_runs
    comparisons = compare_runs(run_rows, config)
    aggregates = summarize_runs(run_rows, n_resamples=config["statistics"]["bootstrap_samples"], seed=config["master_seed"])
    save_table(output / "run_aggregates.csv", aggregates)
    save_table(output / "pairwise_statistics.csv", comparisons)
    run_lookup = {(r["framework"], r["condition"], r["run"]): r for r in run_rows}
    diversity_aggregates = []
    for label in FAILURE_TYPES:
        per_run = [{**row, "complete": run_lookup[(row["framework"], row["condition"], row["run"])]["complete"]}
                   for row in diversity if row["failure_type"] == label]
        summaries = summarize_runs(per_run, n_resamples=config["statistics"]["bootstrap_samples"],
            seed=config["master_seed"], metrics=("failure_episodes", "eligible_episodes",
                "prevalence_over_episodes", "prevalence_over_failures"))
        diversity_aggregates.extend({**row, "failure_type": label, "multi_label": True} for row in summaries)
    save_table(output / "failure_diversity_aggregates.csv", diversity_aggregates)
    save_table(output / "mbrl_detection_statistics.csv", compare_fault_detection(detection, run_rows, config))
    from native_statistics import analyze_native_endpoints
    for name, rows in analyze_native_endpoints(native_summaries, alarms, run_rows, config).items():
        save_table(output / (name + ".csv"), rows)
    from reviewer_analyses import derive_reviewer_tables
    reviewer_tables = derive_reviewer_tables(episodes, curves, run_rows, detection, catalogue, config)
    for name, rows in reviewer_tables.items():
        save_table(output / (name + ".csv"), rows)
    from cost_accounting import cost_tables
    for name, rows in cost_tables(project, study_id).items():
        save_table(output / (name + ".csv"), rows)
    draw_figures(figures, run_rows, curves, diversity, confusion)
    # These schemas can be concatenated across the later six tasks without
    # erasing task/agent/condition or the framework's native measurement unit.
    save_table(output / "framework_by_task.csv", [{**r, "dataset": study_id,
                "environment_color": ENVIRONMENT_COLORS["Taxi-v3"],
                "framework_color": FRAMEWORK_COLORS[r["framework"]]} for r in run_rows])
    complete = sum(row["complete"] for row in coverage)
    report = {"study_id": study_id, "profile": config["profile"], "planned_native_units": len(units),
              "completed_native_units": complete, "campaign_complete": complete == len(units),
              "frameworks": list(FRAMEWORKS), "framework_count": 18,
              "actual_saved_policy_and_auxiliary_executions": len(episodes),
              "native_decisions": len(alarms), "validated_counterfactual_pairs": len(pair_rows),
              "reference_census_executions_are_separate": True,
              "fault_catalogue_available": catalogue_path.exists(),
              "random_testing_benchmark": False,
              "coverage_denominators": {"initial": 300, "nonterminal": 400, "reachable": 404, "encoded": 500},
              "statistics_scope": "Compatible initial-state searches only; other methods retain native target-specific tests",
              "timing_scope": "Complete native invocations; interrupted unrecorded time flagged, not imputed",
              "analysis_sources": {name: file_hash(Path(__file__).with_name(name)) for name in
                  ("analysis.py", "inferential_statistics.py", "native_statistics.py", "reviewer_analyses.py", "cost_accounting.py")},
              "raw_record_hashes": source_hashes}
    write_json(output / "analysis_manifest.json", report)
    text = [f"# Taxi campaign {study_id}", "", f"Completed native units: **{complete}/{len(units)}**.",
            f"Profile: **{config['profile']}**. Verification output is not manuscript data.", "",
            "The eighteen frameworks have different native purposes. An undefined common task failure rate is left blank; it is not zero.", "",
            "## Coverage", "", "500 encoded IDs; 300 standard resets; 400 reachable nonterminal states; 404 reachable encodings including terminal observations.", "",
            "## Failure and fault evidence", "",
            "`failure_diversity.csv` contains overlapping type prevalence and exclusive failure signatures. `matched_counterfactuals.csv.gz` links each tested faulty-policy episode to a separately executed clean policy under the same input/attack/environment seed. Learning-program injections retain their own scope and are not pooled with one-entry planning interventions.", "",
            "`native_alarm_validation.csv` reports confusion rates only where a target-specific Boolean reference exists. No universal framework false-positive rate is inferred from task failure counts or mutant presence.", "",
            "## Statistics and cost", "",
            "Run-level tests compare the five methods sharing the initial-state-search interface and charged-execution budget. Published-checkpoint tester repetitions are independent; retrained fault conditions are paired by training block. Native mutation, distribution, stationarity, specification, and robustness tests remain separately identified.", "",
            "Wall time includes each native invocation. Execution, training, checkpoint I/O, recovery and remaining tester/recording overhead are separate columns. Pure policy inference is timed around actual argmax calls only. Reference validation, condition preparation and shared training are separate ledgers; nested cost categories must not be added twice.", "",
            "## Files", "", "All raw trajectories and algorithm states remain in immutable experiment journals. The compressed episode index links every row to its source directory, policy hash and metadata; the normalized tables can be joined by task, agent, framework, condition, run and episode ID."]
    (output / "README.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in {"raw_record_hashes", "analysis_sources"}}, indent=2), flush=True)
    return report
