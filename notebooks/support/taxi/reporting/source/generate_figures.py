"""Reproduce Taxi publication figures from saved, audited tables only.

This is a reporting adapter, not an experiment runner or a statistical test
engine.  It supports the supplied Dyna-Q/Taxi-v3 configuration only.  Future
configuration adapters must establish their own source/endpoint contracts.
No campaign module, policy, generator, or native testing procedure is imported.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import fmean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
import numpy as np


ORDER = ["QD-Testing", "MDPFuzz", "CureFuzz", "Indago", "GMBT", "STARLA",
         "NR-RL", "pi-Fuzz", "SBF", "MDPMorph", "DLBT", "AdaStop", "CUSUM-RL",
         "F-Oracle", "AlphaTest", "RLMutation", "μPRL", "FS"]
PRIMARY = ORDER[:5]
FAULTS = ["model_transition_repeat", "model_reward_sign",
          "model_premature_terminal", "model_missed_terminal", "planner_successor_min"]
CONDITIONS = ["published", "clean", "sham", *FAULTS]
CONDITION_LABELS = {"published": "Published\ncheckpoint", "clean": "Matched\nclean",
                    "sham": "Sham", "model_transition_repeat": "Transition\nrepeat",
                    "model_reward_sign": "Reward\nsign",
                    "model_premature_terminal": "Premature\nterminal",
                    "model_missed_terminal": "Missed\nterminal",
                    "planner_successor_min": "Successor\nmin"}
SYMPTOMS = [("illegal_pickup", "Illegal\npickup"),
            ("illegal_dropoff", "Illegal\ndropoff"),
            ("timeout", "Timeout"), ("policy_loop", "Policy\nloop")]
COST_SCOPES = ["native_assay", "counterfactual_validation",
               "fault_condition_preparation", "reference_census", "shared_subject_training"]
COST_LABELS = {"native_assay": "Framework assay",
               "counterfactual_validation": "Counterfactual\nvalidation",
               "fault_condition_preparation": "Fault preparation",
               "reference_census": "Reference census",
               "shared_subject_training": "Shared subject\ntraining"}
STAGES = [("activated_blocks_among_verified", "Exercised"),
          ("local_target_effect_blocks_among_verified", "Component\neffect"),
          ("greedy_policy_change_blocks_among_verified", "Greedy-policy\nchange"),
          ("new_reset_failure_blocks_among_verified", "New failure:\nreset census")]
TEAL = "#42988c"
DARK_TEAL = "#176b60"
MISSING = "#e2e5e8"
INK = "#27313a"
RESTRICTIONS = ("GMBT*: artifact-derived implementation; inactive novelty guidance.\n"
                "MDPMorph†: restricted MR4/MR5 exact-repeatability adaptation.")


def _integer(value, label, minimum=0):
    if isinstance(value, bool) or value is None or str(value).strip() == "":
        raise ValueError(f"{label}: missing or non-integer count")
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(f"{label}: invalid count {value!r}") from exc
    if not number.is_finite() or number != number.to_integral_value() or number < minimum:
        raise ValueError(f"{label}: expected integer >= {minimum}, got {value!r}")
    return int(number)


def _number(value, label, optional=False):
    if value is None or str(value).strip() == "":
        if optional:
            return None
        raise ValueError(f"{label}: missing numerical value")
    if isinstance(value, bool):
        raise ValueError(f"{label}: Boolean is not a numerical observation")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}: invalid numerical value {value!r}") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label}: non-finite numerical value")
    return result


def _rate(value, label, optional=False):
    result = _number(value, label, optional)
    if result is not None and not 0 <= result <= 1:
        raise ValueError(f"{label}: rate outside [0,1]")
    return result


def _boolean(value, label, optional=False):
    if value in ("True", "true") or value is True:
        return True
    if value in ("False", "false") or value is False:
        return False
    if optional and (value is None or value == ""):
        return None
    raise ValueError(f"{label}: expected explicit Boolean, got {value!r}")


def _csv(path, required):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or set(required) - set(fields):
            raise ValueError(f"{path.name}: missing/duplicate columns; required {sorted(required)}")
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f"{path.name}: malformed CSV row")
    if not rows:
        raise ValueError(f"{path.name}: no saved records")
    return rows


def _index(rows, keys, label):
    result = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        if any(not str(v).strip() for v in key):
            raise ValueError(f"{label}: empty identity")
        if key in result:
            raise ValueError(f"{label}: duplicate key {key}")
        result[key] = row
    return result


def _source(config_dir, relative):
    path = config_dir / relative
    if not path.resolve().is_relative_to((config_dir / "inputs").resolve()):
        raise ValueError(f"Source path escapes the configured input tree: {relative}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _stage_file(config_dir, stage, filename):
    root = config_dir / "inputs" / "validation" / stage
    matches = sorted(p for p in root.glob(f"*/{filename}") if p.is_file())
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one saved {stage}/{filename}; found {len(matches)}")
    return _source(config_dir, matches[0].relative_to(config_dir))


def _relative(config_dir, *paths):
    return [p.relative_to(config_dir).as_posix() for p in paths]


def _display(framework):
    return {"GMBT": "GMBT*", "MDPMorph": "MDPMorph†"}.get(framework, framework)


def _validated_runs(path):
    required = ["framework", "condition", "run", "task", "agent", "environment",
                "complete", "primary_eligible", "comparison_group", "primary_q_sha256",
                "actual_executions", "common_subject_episodes", "common_task_failures", "failure_rate"]
    rows = _csv(path, required)
    _index(rows, ["framework", "condition", "run"], path.name)
    if {r["framework"] for r in rows} != set(ORDER):
        raise ValueError("Taxi reporting requires the exact 18-framework source registry")
    for r in rows:
        if (r["task"], r["agent"], r["environment"]) != ("taxi", "dynaq", "Taxi-v3"):
            raise ValueError("This reporting adapter supports Dyna-Q / Taxi-v3 only")
        if r["condition"] not in CONDITIONS + ["native_clean"]:
            raise ValueError(f"Unknown Taxi condition {r['condition']!r}")
        _integer(r["run"], "run", minimum=1)
        _boolean(r["complete"], "complete")
        _boolean(r["primary_eligible"], "primary_eligible")
        physical = _integer(r["actual_executions"], "actual_executions")
        denominator = _integer(r["common_subject_episodes"], "common_subject_episodes")
        failures = _integer(r["common_task_failures"], "common_task_failures")
        if denominator > physical or failures > denominator:
            raise ValueError("Task-outcome numerator/denominator exceeds its source scope")
        rate = _rate(r["failure_rate"], "failure_rate", optional=True)
        if denominator == 0:
            if rate is not None:
                raise ValueError("No-common-endpoint run has a fabricated numerical failure rate")
        elif rate is None or not math.isclose(rate, failures / denominator, abs_tol=1e-12):
            raise ValueError("Saved failure rate disagrees with its numerator/denominator")
    return rows


def _common_plan(config_dir, runs, run_path, aggregate_path):
    aggregates = _csv(aggregate_path, ["framework", "condition", "metric", "mean", "valid_runs",
                                      "sampling_scope", "ci_low", "ci_high", "ci_status"])
    indexed = _index(aggregates, ["framework", "condition", "metric"], aggregate_path.name)
    chosen = [r for r in runs if r["framework"] in PRIMARY]
    if any(r["comparison_group"] != "initial_state_search" or
           not _boolean(r["primary_eligible"], "primary_eligible") for r in chosen):
        raise ValueError("A plotted framework is outside the saved primary comparison cohort")
    if {r["condition"] for r in chosen} != set(CONDITIONS):
        raise ValueError("The primary plot requires the eight separately named Taxi conditions")
    budgets = {_integer(r["actual_executions"], "actual_executions") for r in chosen}
    if len(budgets) != 1 or any(_integer(r["actual_executions"], "actual executions") !=
                              _integer(r["common_subject_episodes"], "common episodes") for r in chosen):
        raise ValueError("Primary frameworks do not share the same observed execution-budget contract")
    published_hashes = {r["primary_q_sha256"] for r in chosen if r["condition"] == "published"}
    if len(published_hashes) != 1 or not next(iter(published_hashes)).strip():
        raise ValueError("Published-checkpoint panel does not identify one shared frozen subject")
    records, run_records = [], []
    values = np.full((len(PRIMARY), len(CONDITIONS)), np.nan)
    for i, framework in enumerate(PRIMARY):
        for j, condition in enumerate(CONDITIONS):
            selected = [r for r in chosen if r["framework"] == framework and r["condition"] == condition]
            if not selected:
                raise ValueError(f"Missing primary source group {framework}/{condition}")
            agg = indexed.get((framework, condition, "failure_rate"))
            if agg is None:
                raise ValueError(f"Missing saved failure-rate aggregate {framework}/{condition}")
            valid = [r for r in selected if _boolean(r["complete"], "complete") and
                     _integer(r["common_subject_episodes"], "common_subject_episodes") > 0]
            n = _integer(agg["valid_runs"], "valid_runs")
            mean = _rate(agg["mean"], "saved mean failure rate", optional=True)
            if n != len(valid):
                raise ValueError("Saved aggregate support differs from eligible complete run support")
            if valid and (mean is None or not math.isclose(mean, fmean(float(r["failure_rate"]) for r in valid), abs_tol=1e-12)):
                raise ValueError("Saved mean does not equal the unweighted mean of run failure rates")
            if not valid and mean is not None:
                raise ValueError("Unsupported group contains a numerical saved mean")
            expected_scope = ("conditional_on_published_checkpoint" if condition == "published" else
                              "independent_training_blocks_with_one_tester_run_per_block")
            if agg["sampling_scope"] != expected_scope:
                raise ValueError(f"Unrecognized sampling scope for {condition}")
            lo = _rate(agg["ci_low"], "ci_low", optional=True)
            hi = _rate(agg["ci_high"], "ci_high", optional=True)
            if (lo is None) != (hi is None) or (lo is not None and lo > hi):
                raise ValueError("Invalid saved confidence interval")
            if agg["ci_status"].startswith("unavailable") and lo is not None:
                raise ValueError("Unavailable interval was replaced with numerical bounds")
            status = "available" if len(valid) == len(selected) and n > 0 else "incomplete_support"
            if status == "available":
                values[i, j] = 100 * mean
            records.append({"framework": framework, "condition": condition, "mean_run_failure_rate": mean,
                            "recorded_runs": len(selected), "valid_runs": n, "plot_status": status,
                            "sampling_scope": expected_scope, "saved_ci_low": lo, "saved_ci_high": hi,
                            "saved_ci_status": agg["ci_status"]})
            for r in sorted(selected, key=lambda x: int(x["run"])):
                run_records.append({k: r[k] for k in ["framework", "condition", "run", "complete",
                    "actual_executions", "common_subject_episodes", "common_task_failures", "failure_rate",
                    "primary_q_sha256"]})
    return {"id": "F1", "stem": "F1_taxi_common_task_outcomes", "kind": "heatmap",
            "title": "Taxi common-task failure rates", "records": records,
            "extra_csv": {"run_values_csv": ("F1_taxi_common_task_outcomes_run_values.csv", run_records)},
            "values": values, "annotations": None, "rows": [_display(x) for x in PRIMARY],
            "columns": [CONDITION_LABELS[x] for x in CONDITIONS], "height": 3.65,
            "footer": "GMBT*: artifact-derived implementation; inactive novelty guidance.",
            "published_separator": True,
            "colorbar_label": "Mean run failure rate (%)",
            "caption": ("Unweighted means of the saved per-run common-task failure proportions for the five "
                f"budget-compatible initial-state-search implementations ({next(iter(budgets)):,} physical "
                "executions per run). Published-checkpoint repetitions are conditional on one frozen policy; "
                "the other conditions use the saved matched-training-block design and are not pooled with it. "
                "These are task outcomes, not native-alarm recall. Zero observed failures do not establish "
                "absence of faults. GMBT is the retained artifact-derived implementation with inactive novelty "
                "guidance. Individual run values and the original uncertainty-status fields are exported; "
                "unavailable degenerate intervals are not replaced with zero-width intervals."),
            "source_files": _relative(config_dir, run_path, aggregate_path)}


def _observability_plan(config_dir, path):
    required = ["condition", "blocks_expected", "blocks_with_verified_saved_identity", "blocks_unresolved",
                *(x[0] for x in STAGES)]
    rows = _csv(path, required)
    indexed = _index(rows, ["condition"], path.name)
    for row in rows:
        if row["condition"] not in ["clean", "sham", *FAULTS]:
            raise ValueError("Undeclared condition in the fault-observability source")
        expected = _integer(row["blocks_expected"], "blocks_expected")
        verified = _integer(row["blocks_with_verified_saved_identity"], "verified blocks")
        unresolved = _integer(row["blocks_unresolved"], "unresolved blocks")
        if verified + unresolved != expected:
            raise ValueError("Fault-observability block coverage does not reconcile")
        if any(_integer(row[field], field) > verified for field, _ in STAGES):
            raise ValueError("Fault-stage count exceeds verified-block denominator")
    records, annotations = [], []
    values = np.full((len(FAULTS), len(STAGES)), np.nan)
    for i, condition in enumerate(FAULTS):
        r = indexed.get((condition,))
        if r is None:
            raise ValueError(f"Missing fault observability record for {condition}")
        expected = _integer(r["blocks_expected"], "blocks_expected")
        verified = _integer(r["blocks_with_verified_saved_identity"], "verified blocks")
        unresolved = _integer(r["blocks_unresolved"], "unresolved blocks")
        if verified + unresolved != expected:
            raise ValueError("Fault-observability block coverage does not reconcile")
        labels = []
        for j, (field, _) in enumerate(STAGES):
            count = _integer(r[field], field)
            if count > verified:
                raise ValueError("Fault-stage count exceeds verified-block denominator")
            status = "available" if verified else "unavailable_no_verified_blocks"
            if verified:
                values[i, j] = 100 * count / verified
            labels.append(f"{count}/{verified}" if verified else "N/A")
            records.append({"condition": condition, "stage": field, "positive_blocks": count if verified else None,
                            "verified_blocks": verified, "expected_blocks": expected,
                            "unresolved_blocks": unresolved, "status": status})
        annotations.append(labels)
    return {"id": "F2", "stem": "F2_taxi_fault_observability", "kind": "heatmap",
            "title": "Taxi injected-fault observability", "records": records, "values": values,
            "annotations": annotations, "rows": [CONDITION_LABELS[x].replace("\n", " ") for x in FAULTS],
            "columns": [label for _, label in STAGES], "height": 3.45,
            "footer": "Counts use verified blocks. Reset-census effects are not native detector outcomes.",
            "colorbar_label": "Positive / verified blocks (%)",
            "caption": ("Separately recorded fault exercise, local component effect, greedy-policy change, "
                "and newly failing standard-reset census outcomes. Each cell shows positive/verified blocks; "
                "unresolved blocks are not zeros. These probes differ in scope and do not define a universal "
                "nested detection funnel. In particular, exercise of missed-terminal without a local effect "
                "does not establish a missed detector opportunity. The reset census is not framework recall."),
            "source_files": _relative(config_dir, path)}


def _matched_plan(config_dir, path):
    rows = _csv(path, ["framework", "condition", "recorded_blocks", "valid_pair_blocks", "new_failure_blocks",
                      "no_new_failure_blocks", "not_evaluable_blocks", "new_failure_fraction_of_evaluable_blocks", "status"])
    indexed = _index(rows, ["framework", "condition"], path.name)
    if any(r["framework"] not in ORDER or r["condition"] not in FAULTS for r in rows):
        raise ValueError("Matched-outcome table contains an undeclared framework or fault")
    values = np.full((len(ORDER), len(FAULTS)), np.nan)
    records, annotations = [], []
    for i, framework in enumerate(ORDER):
        labels = []
        for j, condition in enumerate(FAULTS):
            r = indexed.get((framework, condition))
            if r is None:
                records.append({"framework": framework, "condition": condition, "recorded_blocks": None,
                    "valid_pair_blocks": None, "new_failure_blocks": None, "not_evaluable_blocks": None,
                    "new_failure_fraction_of_evaluable_blocks": None, "status": "not_recorded"})
                labels.append("N/A")
                continue
            n = _integer(r["recorded_blocks"], "recorded blocks")
            eligible = _integer(r["valid_pair_blocks"], "valid pair blocks")
            excluded = _integer(r["not_evaluable_blocks"], "not evaluable blocks")
            if eligible + excluded != n:
                raise ValueError("Matched-outcome block coverage does not reconcile")
            expected_status = ("all_recorded_blocks_evaluable" if eligible == n and n > 0 else
                               "partially_evaluable" if eligible else "not_evaluable")
            if r["status"] != expected_status:
                raise ValueError("Matched-exposure value/status contradiction")
            proportion = _rate(r["new_failure_fraction_of_evaluable_blocks"], "matched proportion", optional=True)
            if eligible:
                positive = _integer(r["new_failure_blocks"], "new-failure blocks")
                negative = _integer(r["no_new_failure_blocks"], "no-new-failure blocks")
                if positive + negative != eligible or proportion is None or not math.isclose(proportion, positive / eligible, abs_tol=1e-12):
                    raise ValueError("Matched-exposure numerator/denominator mismatch")
                if r["status"] == "not_evaluable" or (r["status"] == "all_recorded_blocks_evaluable" and excluded):
                    raise ValueError("Matched-exposure value/status contradiction")
                values[i, j] = 100 * proportion
                labels.append(f"{positive}/{eligible}")
            else:
                if r["new_failure_blocks"] or r["no_new_failure_blocks"] or proportion is not None:
                    raise ValueError("Inapplicable matched exposure was converted to a numerical zero")
                positive = None
                labels.append("N/A")
            records.append({"framework": framework, "condition": condition, "recorded_blocks": n,
                "valid_pair_blocks": eligible, "new_failure_blocks": positive, "not_evaluable_blocks": excluded,
                "new_failure_fraction_of_evaluable_blocks": proportion, "status": r["status"]})
        annotations.append(labels)
    return {"id": "F3", "stem": "F3_taxi_matched_behavioral_exposure", "kind": "heatmap",
            "title": "Taxi matched behavioral fault exposure", "records": records, "values": values,
            "annotations": annotations, "rows": [_display(x) for x in ORDER],
            "columns": [CONDITION_LABELS[x] for x in FAULTS], "height": 6.35,
            "footer": RESTRICTIONS, "colorbar_label": "Positive / evaluable blocks (%)",
            "caption": ("Blocks containing at least one faulty-policy failure and matched clean-policy pass, "
                "shown as positive/evaluable blocks for every framework and injected fault. This is observed "
                "behavioral exposure under each recorded native workflow, not native-alarm sensitivity or "
                "an eighteen-way budget-matched ranking. N/A preserves absent or excluded matched evidence, "
                "including the missed-terminal condition; it is not zero. GMBT retains inactive novelty "
                "guidance and MDPMorph retains only exact MR4/MR5 repeatability."),
            "source_files": _relative(config_dir, path)}


def _symptom_plan(config_dir, path):
    rows = _csv(path, ["framework", "condition", "symptom", "mean_run_rate", "valid_runs", "recorded_runs", "status"])
    indexed = _index(rows, ["framework", "condition", "symptom"], path.name)
    # All-condition rows are also exported, so validate them even when not plotted.
    for row in rows:
        if (row["framework"] not in ORDER or row["condition"] not in CONDITIONS + ["native_clean"]
                or row["symptom"] not in {key for key, _ in SYMPTOMS}):
            raise ValueError("Undeclared framework/condition/symptom in the saved source")
        n = _integer(row["recorded_runs"], "recorded symptom runs")
        valid = _integer(row["valid_runs"], "valid symptom runs")
        rate = _rate(row["mean_run_rate"], "mean symptom rate", optional=True)
        if valid > n or (valid == 0 and rate is not None) or (valid and rate is None):
            raise ValueError("Symptom support/value contradiction")
        expected_status = ("complete_available_runs" if valid == n and n > 0 else
                           "partial_available_runs" if valid else "not_available")
        if row["status"] != expected_status:
            raise ValueError("Symptom rate/status contradiction")
    condition = "model_reward_sign"
    values = np.full((len(ORDER), len(SYMPTOMS)), np.nan)
    records = []
    for i, framework in enumerate(ORDER):
        for j, (symptom, _) in enumerate(SYMPTOMS):
            r = indexed.get((framework, condition, symptom))
            if r is None:
                records.append({"framework": framework, "condition": condition, "symptom": symptom,
                    "mean_run_rate": None, "valid_runs": 0, "recorded_runs": 0, "status": "not_recorded"})
                continue
            n = _integer(r["recorded_runs"], "recorded symptom runs")
            valid = _integer(r["valid_runs"], "valid symptom runs")
            rate = _rate(r["mean_run_rate"], "mean symptom rate", optional=True)
            if valid > n or (valid == 0 and rate is not None):
                raise ValueError("Symptom support/value contradiction")
            if valid and rate is None:
                raise ValueError("Valid symptom runs lack their saved rate")
            if r["status"] == "complete_available_runs":
                if not valid or valid != n:
                    raise ValueError("Complete symptom summary has incomplete support")
                values[i, j] = 100 * rate
            records.append({"framework": framework, "condition": condition, "symptom": symptom,
                            "mean_run_rate": rate, "valid_runs": valid, "recorded_runs": n, "status": r["status"]})
    return {"id": "S-F1", "stem": "SF1_taxi_reward_sign_symptoms", "kind": "heatmap",
            "title": "Taxi failure symptoms: reward-sign intervention", "records": records,
            "extra_csv": {"all_conditions_csv": ("SF1_taxi_all_condition_symptom_rates.csv", rows)},
            "values": values, "annotations": None, "rows": [_display(x) for x in ORDER],
            "columns": [label for _, label in SYMPTOMS], "height": 6.35, "footer": RESTRICTIONS,
            "colorbar_label": "Mean run symptom rate (%)",
            "caption": ("Saved unweighted run means of eligible common-subject episodes with each symptom "
                "in the reward-sign condition. Symptoms can overlap; columns are not mutually exclusive "
                "fault categories. N/A means no supported common endpoint or incomplete recorded support, "
                "not zero. Framework workflows and episode denominators differ. These descriptive symptoms "
                "do not establish distinct root causes or native detection accuracy. The companion CSV "
                "retains all saved conditions. Restricted GMBT and MDPMorph labels apply."),
            "source_files": _relative(config_dir, path)}


def _ttf_plan(config_dir, path, runs, run_path):
    rows = _csv(path, ["framework", "condition", "run", "common_subject_episodes", "status", "event_observed",
                      "execution_time_or_censor", "wall_status", "chronology_source"])
    indexed = _index(rows, ["framework", "condition", "run"], path.name)
    base_runs = {(r["framework"], r["condition"], r["run"]): r for r in runs}
    if set(indexed) != set(base_runs):
        raise ValueError("First-event table does not join exactly to saved run identities")
    status_names = {"observed_failure": "observed", "right_censored_no_failure": "right_censored",
                    "not_applicable_no_common_episodes": "not_applicable"}
    counts = defaultdict(Counter)
    for r in rows:
        if r["status"] not in status_names:
            raise ValueError(f"Unsupported first-event status {r['status']!r}")
        eligible = _integer(r["common_subject_episodes"], "TTF eligible episodes")
        base = base_runs[(r["framework"], r["condition"], r["run"])]
        if eligible != _integer(base["common_subject_episodes"], "run eligible episodes"):
            raise ValueError("First-event eligibility does not match the run source")
        event = _boolean(r["event_observed"], "event_observed", optional=True)
        endpoint = _number(r["execution_time_or_censor"], "TTF observation endpoint", optional=True)
        if r["status"] == "not_applicable_no_common_episodes":
            if eligible or event is not None or endpoint is not None:
                raise ValueError("Inapplicable TTF was treated as a censored/event observation")
        elif eligible == 0 or endpoint is None or endpoint < 0 or event != (r["status"] == "observed_failure"):
            raise ValueError("First-event value/status contradiction")
        elif event != (_integer(base["common_task_failures"], "run task failures") > 0):
            raise ValueError("First-event observation disagrees with saved run failures")
        elif endpoint > _integer(base["actual_executions"], "actual executions"):
            raise ValueError("First-event endpoint exceeds recorded physical executions")
        if r["chronology_source"] != "saved_run_metrics_not_raw_reconstruction":
            raise ValueError("Unrecognized chronology source; do not infer execution order")
        counts[r["framework"]][status_names[r["status"]]] += 1
    records = [{"framework": framework, **{key: counts[framework][key] for key in status_names.values()},
                "recorded_runs": sum(counts[framework].values()),
                "aggregation": "all recorded condition cohorts; descriptive availability only"} for framework in ORDER]
    return {"id": "S-F2", "stem": "SF2_taxi_first_event_observation_status", "kind": "ttf_counts",
            "title": "Taxi first-task-failure observation status", "records": records, "footer": RESTRICTIONS,
            "caption": ("Counts of saved run records with an observed first common-task failure, no failure "
                "before the observed endpoint (right-censored), or no applicable common endpoint. Conditions "
                "are aggregated only for descriptive coverage, including separately recorded published and "
                "native-training cohorts. Counts are not an efficiency ranking or a survival comparison. "
                "The clock is the saved physical-execution index, not native-alarm latency; raw chronology "
                "was not reconstructed. Missing wall timers do not become zero-valued times."),
            "source_files": _relative(config_dir, path, run_path)}


def _cost_plan(config_dir, path):
    rows = _csv(path, ["framework", "condition", "hardware_id", "cost_scope", "status", "input_rows",
        "unique_invocations", "measured_intervals", "missing_interval_count", "duplicate_interval_count",
        "invalid_interval_count", "conflicting_duplicate_identity_count", "missing_identity_count"])
    _index(rows, ["framework", "condition", "hardware_id", "cost_scope"], path.name)
    counts = defaultdict(Counter)
    hardware = defaultdict(set)
    for r in rows:
        scope = r["cost_scope"]
        if scope not in COST_SCOPES:
            raise ValueError(f"Unrecognized cost scope {scope}")
        d = {k: _integer(r[k], k) for k in ["input_rows", "unique_invocations", "measured_intervals",
             "missing_interval_count", "duplicate_interval_count", "invalid_interval_count",
             "conflicting_duplicate_identity_count", "missing_identity_count"]}
        if any(d[k] for k in ["duplicate_interval_count", "invalid_interval_count", "conflicting_duplicate_identity_count", "missing_identity_count"]):
            raise ValueError("Cost source has unresolved identity/interval issues")
        if d["input_rows"] != d["unique_invocations"] or d["measured_intervals"] + d["missing_interval_count"] != d["unique_invocations"]:
            raise ValueError("Cost measurement coverage does not reconcile")
        expected_status = "incomplete_measured_subtotal_only" if d["missing_interval_count"] else "recorded_intervals_complete"
        if r["status"] != expected_status:
            raise ValueError("Cost completeness value/status contradiction")
        counts[scope].update({"recorded_invocations": d["unique_invocations"],
                              "measured_intervals": d["measured_intervals"],
                              "missing_intervals": d["missing_interval_count"]})
        hardware[scope].add(r["hardware_id"])
    records = []
    for scope in COST_SCOPES:
        present = scope in counts
        observation = (dict(counts[scope]) if present else
                       {key: None for key in ["recorded_invocations", "measured_intervals", "missing_intervals"]})
        records.append({"cost_scope": scope, **observation,
                        "hardware_record_count": len(hardware.get(scope, set())),
                        "status": "recorded" if present else "not_recorded"})
    return {"id": "S-F3", "stem": "SF3_taxi_cost_measurement_coverage", "kind": "cost_counts",
            "title": "Taxi invocation-timing measurement coverage", "records": records,
            "caption": ("Recorded invocation intervals with and without an available duration, grouped by "
                "cost scope. The two panels show counts on different explicitly labeled scales, not elapsed "
                "time or performance ranks. Hardware identities are retained in the source and do not prove "
                "equivalent execution conditions. Missing durations are not imputed; measured invocation "
                "subtotals are not complete end-to-end study time. Nested component timers are not added."),
            "source_files": _relative(config_dir, path)}


def prepare_figures(config_dir: Path) -> list[dict]:
    """Validate saved records and prepare plot data without writing any files."""
    config_dir = Path(config_dir).resolve()
    run_path = _source(config_dir, Path("inputs/revised/tables/run_metrics.csv"))
    aggregate_path = _source(config_dir, Path("inputs/revised/tables/run_aggregates.csv"))
    observability = _stage_file(config_dir, "provenance", "fault_observability_summary.csv")
    matched = _stage_file(config_dir, "reporting", "drive_matched_condition_summary.csv")
    symptoms = _stage_file(config_dir, "reporting", "drive_episode_symptom_summary.csv")
    ttf = _stage_file(config_dir, "reporting", "drive_ttf_by_run.csv")
    costs = _stage_file(config_dir, "reporting", "drive_cost_by_hardware_scope.csv")
    paths = [run_path, aggregate_path, observability, matched, symptoms, ttf, costs]
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    runs = _validated_runs(run_path)
    plans = [_common_plan(config_dir, runs, run_path, aggregate_path),
        _observability_plan(config_dir, observability), _matched_plan(config_dir, matched),
        _symptom_plan(config_dir, symptoms), _ttf_plan(config_dir, ttf, runs, run_path),
        _cost_plan(config_dir, costs)]
    if any(hashlib.sha256(p.read_bytes()).hexdigest() != before[p] for p in paths):
        raise ValueError("Saved inputs changed during figure-data preparation")
    for plan in plans:
        plan["source_sha256"] = {source: before[config_dir / source] for source in plan["source_files"]}
    return plans


def _format_percent(value):
    return str(int(value)) if float(value).is_integer() else f"{value:.1f}"


def _heatmap(plan):
    fig, ax = plt.subplots(figsize=(7.16, plan["height"]))
    many_rows = len(plan["rows"]) > 8
    left = .21 if many_rows or plan["id"] == "F2" else .17
    bottom, top = (.19, .90) if many_rows else (.28, .84)
    fig.subplots_adjust(left=left, right=.875, bottom=bottom, top=top)
    cmap = LinearSegmentedColormap.from_list("soft_teal", ["#f0f7f5", "#a8d3c9", DARK_TEAL])
    cmap.set_bad(MISSING)
    vals = plan["values"]
    mesh = ax.imshow(np.ma.masked_invalid(vals), cmap=cmap, vmin=0, vmax=100,
                     aspect="auto", interpolation="nearest")
    ax.set_yticks(range(len(plan["rows"])), plan["rows"], fontsize=9)
    ax.set_xticks(range(len(plan["columns"])), plan["columns"], fontsize=8.3)
    ax.tick_params(length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-.5, len(plan["columns"]), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(plan["rows"]), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.0)
    ax.tick_params(which="minor", length=0)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            value = vals[i, j]
            label = (plan["annotations"][i][j] if plan["annotations"] is not None else
                     "N/A" if np.isnan(value) else _format_percent(value))
            ax.text(j, i, label, ha="center", va="center", fontsize=8.5,
                    color="white" if not np.isnan(value) and value >= 65 else INK)
    if plan.get("published_separator"):
        ax.axvline(.5, color=INK, linewidth=1.0, linestyle=(0, (3, 2)))
    cax = fig.add_axes([.90, bottom, .018, top - bottom])
    colorbar = fig.colorbar(mesh, cax=cax, ticks=[0, 25, 50, 75, 100])
    colorbar.ax.tick_params(labelsize=7.8, length=2)
    colorbar.set_label(plan["colorbar_label"], fontsize=8, labelpad=5)
    fig.text(.025, .975, plan["title"], ha="left", va="top", fontsize=11, color=INK)
    fig.text(.025, .075 if many_rows else .055, plan.get("footer", ""), ha="left", va="bottom",
             fontsize=7.5, color=INK, linespacing=1.35)
    return fig


def _ttf_counts(plan):
    fig, ax = plt.subplots(figsize=(7.16, 6.35))
    fig.subplots_adjust(left=.21, right=.97, bottom=.18, top=.87)
    records = plan["records"]
    left = np.zeros(len(records))
    fields = [("observed", "Observed", TEAL), ("right_censored", "Right-censored", "#b8c9c6"),
              ("not_applicable", "Not applicable", MISSING)]
    for key, label, color in fields:
        values = np.array([r[key] for r in records])
        ax.barh(range(len(records)), values, left=left, color=color, label=label, height=.72,
                edgecolor="white", linewidth=.6, hatch="///" if key == "not_applicable" else None)
        for i, count in enumerate(values):
            if count:
                ax.text(left[i] + count / 2, i, str(count), ha="center", va="center", fontsize=8)
        left += values
    ax.set_yticks(range(len(records)), [_display(r["framework"]) for r in records], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, max(left) * 1.03)
    ax.set_xlabel("Saved run records across recorded conditions", fontsize=9)
    ax.tick_params(axis="both", labelsize=8, length=0)
    ax.legend(loc="lower left", bbox_to_anchor=(-.01, 1.015), ncol=3, frameon=False, fontsize=8)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#b9c0c3")
    fig.text(.025, .975, plan["title"], ha="left", va="top", fontsize=11, color=INK)
    fig.text(.025, .055, RESTRICTIONS, fontsize=7.5, color=INK, va="bottom", linespacing=1.35)
    return fig


def _cost_counts(plan):
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.65), sharey=True,
                             gridspec_kw={"width_ratios": [3.3, 1.35], "wspace": .34})
    fig.subplots_adjust(left=.26, right=.96, bottom=.21, top=.79)
    records = plan["records"]
    for ax, key, title, color in zip(axes, ["measured_intervals", "missing_intervals"],
                                    ["Measured intervals", "Missing intervals"], [TEAL, "#c47f39"]):
        values = [r.get(key, 0) if r["status"] == "recorded" else np.nan for r in records]
        ax.barh(range(len(records)), values, color=color, height=.60)
        maximum = max([v for v in values if math.isfinite(v)] + [1])
        ax.set_xlim(0, maximum * 1.30)
        for i, value in enumerate(values):
            ax.text((value if math.isfinite(value) else 0) + maximum * .035, i,
                    f"{int(value):,}" if math.isfinite(value) else "N/A", va="center", fontsize=8)
        ax.set_title(title, fontsize=9, pad=10)
        ax.set_xlabel("Count", fontsize=8)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.tick_params(axis="both", labelsize=8, length=0)
        for side in ["top", "right", "left"]:
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#b9c0c3")
    axes[0].set_yticks(range(len(records)), [COST_LABELS[r["cost_scope"]] for r in records], fontsize=8.5)
    axes[0].invert_yaxis()
    fig.text(.025, .975, plan["title"], ha="left", va="top", fontsize=11, color=INK)
    fig.text(.025, .035, "Counts describe timer coverage, not wall-time efficiency or complete study duration.",
             ha="left", va="bottom", fontsize=7.5, color=INK)
    return fig


def _write_csv(path, records):
    fields = list(dict.fromkeys(key for record in records for key in record))
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def build_figures(config_dir: Path, output_dir: Path) -> list[dict]:
    """Write fresh publication figures after all source-data checks pass.

    Returned filenames are relative to output_dir and source filenames are
    relative to config_dir, so the manifest remains usable after packaging.
    """
    config_dir, output_dir = Path(config_dir).resolve(), Path(output_dir).resolve()
    input_dir = config_dir / "inputs"
    if output_dir == config_dir or input_dir.is_relative_to(output_dir) or output_dir.is_relative_to(input_dir):
        raise ValueError("Output must not overwrite or contain the configuration input tree")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Use a new empty figure directory; existing outputs are not overwritten")
    plans = prepare_figures(config_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    style = {"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
             "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
             "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
             "svg.hashsalt": "taxi_reporting_figures_v1", "savefig.facecolor": "white"}
    with plt.rc_context(style):
        for plan in plans:
            files = {ext: f"{plan['stem']}.{ext}" for ext in ["csv", "png", "svg", "pdf"]}
            _write_csv(output_dir / files["csv"], plan["records"])
            for key, (name, records) in plan.get("extra_csv", {}).items():
                _write_csv(output_dir / name, records)
                files[key] = name
            fig = {"heatmap": _heatmap, "ttf_counts": _ttf_counts, "cost_counts": _cost_counts}[plan["kind"]](plan)
            try:
                fig.savefig(output_dir / files["png"], dpi=300)
                fig.savefig(output_dir / files["svg"], metadata={"Date": None, "Title": plan["title"]})
                fig.savefig(output_dir / files["pdf"], metadata={"Title": plan["title"],
                    "Creator": "Saved-evidence reporting adapter", "CreationDate": None, "ModDate": None})
            finally:
                plt.close(fig)
            manifest.append({"id": plan["id"], "title": plan["title"], "caption": plan["caption"],
                "files": files, "source_files": plan["source_files"], "source_sha256": plan["source_sha256"], "output_sha256": {
                    name: hashlib.sha256((output_dir / name).read_bytes()).hexdigest() for name in files.values()},
                "derivation_scope": "saved-record selection, reconciliation and descriptive display only",
                "new_statistical_tests": False, "new_policy_executions": 0,
                "native_accuracy_validated_by_figure": False})
    for plan in plans:
        if any(hashlib.sha256((config_dir / source).read_bytes()).hexdigest() != digest
               for source, digest in plan["source_sha256"].items()):
            raise ValueError("Saved inputs changed during rendering; no completion manifest written")
    with (output_dir / "figure_manifest.json").open("x", encoding="utf-8") as stream:
        json.dump({"schema_version": 1, "configuration": "dynaq_taxi",
                   "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   "scientific_scope": "Taxi only; no other configuration processed", "figures": manifest},
                  stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    figures = build_figures(args.config_dir, args.output_dir)
    print(json.dumps({"figures": [f["id"] for f in figures],
                      "manifest": str(args.output_dir / "figure_manifest.json"),
                      "scope": "saved Taxi evidence only; no experiments or statistical tests"}, indent=2))


if __name__ == "__main__":
    main()
