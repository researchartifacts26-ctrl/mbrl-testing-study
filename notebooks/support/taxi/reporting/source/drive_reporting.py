"""Read-only, streaming reporting from saved Taxi Drive tables.

No framework or agent is executed. Raw evidence is summarized only under its
recorded eligibility, Boolean-reference and measured-time contracts. Outputs
must be separate from inputs. Run this module against Drive, not snapshots.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import sqlite3
import tempfile
import time

KEY = ("framework", "condition", "run")
SYMPTOMS = ("illegal_pickup", "illegal_dropoff", "timeout", "policy_loop")
CONTROLS = {"published", "native_clean", "clean", "sham"}
SELECTORS = ("control", "target", "arm", "mr_id", "property_id", "oracle_variant",
             "attack", "parameters", "suite")
NULLS = {"", "null", "none", "nan"}


def boolean(value):
    if type(value) is bool:
        return value
    if value is None:
        return None
    text = str(value).strip()
    if text.lower() in NULLS:
        return None
    if text.lower() == "true":
        return True
    if text.lower() == "false":
        return False
    raise ValueError(f"Not a Boolean encoding: {text[:40]!r}")


def number(value, *, integer=False, nonnegative=True):
    if value is None or str(value).strip().lower() in NULLS:
        return None
    result = float(value)
    if not math.isfinite(result) or (nonnegative and result < 0) or (integer and not result.is_integer()):
        raise ValueError("Invalid finite numeric value")
    return int(result) if integer else result


def canonical(value):
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() in NULLS:
        return ""
    try:
        obj = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return text
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def reference_basis(value):
    text = canonical(value)
    if not text:
        return ""
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError:
        return text
    if decoded is None or decoded == {} or decoded == []:
        return ""
    if isinstance(decoded, str) and decoded.strip().lower() in NULLS:
        return ""
    return text


def key_for(row, *, matched=False):
    framework = row.get("framework_under_validation") if matched else row.get("framework")
    if not framework and matched:
        framework = row.get("framework", "").removeprefix("CounterfactualValidation_")
    condition = row.get("condition")
    run = number(row.get("run"), integer=True)
    if not framework or not condition or run is None or run < 1:
        raise ValueError("Missing or invalid framework/condition/run identity")
    return str(framework), str(condition), run


class Issues:
    def __init__(self):
        self.counts = Counter()
        self.examples = []

    def add(self, kind, *, key=None, row=None, detail=""):
        self.counts[kind] += 1
        if len(self.examples) < 50:
            self.examples.append({"kind": kind, "key": key, "row": row, "detail": str(detail)[:300]})

    def report(self):
        return {"issue_counts": dict(self.counts), "issue_examples": self.examples}


class Seen:
    """Disk-backed uniqueness check keeps multi-million-row streams bounded."""
    def __enter__(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="taxi_reporting_keys_")
        self.db = sqlite3.connect(str(Path(self.temporary.name) / "keys.sqlite"))
        self.db.execute("CREATE TABLE seen (key TEXT PRIMARY KEY, payload TEXT)")
        return self

    def add(self, identity, payload=None):
        key = json.dumps(identity, separators=(",", ":"), ensure_ascii=False)
        saved = json.dumps(payload, ensure_ascii=False) if payload is not None else None
        cursor = self.db.execute("INSERT OR IGNORE INTO seen VALUES (?, ?)", (key, saved))
        self.previous = None
        if cursor.rowcount == 0:
            previous = self.db.execute("SELECT payload FROM seen WHERE key=?", (key,)).fetchone()[0]
            self.previous = json.loads(previous) if previous is not None else None
        return cursor.rowcount == 1

    def __exit__(self, *exc):
        self.db.close()
        self.temporary.cleanup()


def locate(directory, stem):
    matches = [p for p in (directory / f"{stem}.csv.gz", directory / f"{stem}.csv") if p.is_file()]
    if len(matches) != 1:
        raise ValueError(f"Expected one {stem}.csv or .csv.gz, found {len(matches)}")
    return matches[0]


def rows(path, required=()):
    # Native decisions may contain full recorded diagnostic arrays. The
    # standard 128-KiB CSV field limit is too small for legitimate evidence.
    csv.field_size_limit(2**31 - 1)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        missing = set(required) - set(fields)
        if missing or not fields:
            raise ValueError(f"Missing schema in {path.name}: {sorted(missing) if missing else 'empty file'}")
        last = time.monotonic()
        for index, row in enumerate(reader, start=1):
            if None in row:
                raise ValueError(f"Malformed CSV row {index} in {path.name}")
            if index % 50000 == 0 or time.monotonic() - last >= 10:
                print(f"[Taxi Drive reporting] {path.name}: {index:,} rows", flush=True)
                last = time.monotonic()
            yield index, row


def write_csv(path, records, fields=None):
    if fields is None:
        fields = list(dict.fromkeys(k for row in records for k in row))
    if not fields:
        fields = ["status"]
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        for row in records:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, sort_keys=True)
                             if isinstance(v, (dict, list, tuple)) else v for k, v in row.items()})
    temporary.replace(path)


def load_runs(directory):
    indexed = {}
    identities = defaultdict(set)
    for _, row in rows(locate(directory, "run_metrics"), (*KEY, "complete", "actual_executions",
            "common_subject_episodes", "common_task_failures", "failure_rate")):
        key = key_for(row)
        if key in indexed:
            raise ValueError(f"Duplicate run_metrics identity: {key}")
        for field in ("actual_executions", "common_subject_episodes", "common_task_failures"):
            row[field] = number(row[field], integer=True)
            if row[field] is None:
                raise ValueError(f"Missing {field} for {key}")
        row["failure_rate"] = number(row["failure_rate"])
        row["complete"] = boolean(row["complete"])
        for field in ("task", "environment", "agent", "study_id", "dataset"):
            if row.get(field):
                identities[field].add(row[field])
                if len(identities[field]) > 1:
                    raise ValueError(f"Mixed {field} identities in one reporting input")
        actual, eligible, failures = (row[field] for field in ("actual_executions", "common_subject_episodes", "common_task_failures"))
        if not 0 <= failures <= eligible <= actual:
            raise ValueError(f"Inconsistent episode counts for {key}")
        expected_rate = failures / eligible if eligible else None
        if (expected_rate is None) != (row["failure_rate"] is None) or (expected_rate is not None
                and not math.isclose(expected_rate, row["failure_rate"], rel_tol=1e-10, abs_tol=1e-12)):
            raise ValueError(f"Inconsistent saved failure rate for {key}")
        indexed[key] = row
    if not indexed:
        raise ValueError("run_metrics contains no data rows")
    return indexed


def ordered_keys(keys, framework_order):
    order = {name: i for i, name in enumerate(framework_order or [])}
    return sorted(keys, key=lambda k: (order.get(k[0], len(order)), k[0], *k[1:]))


def episodes(directory, output, runs, framework_order):
    issues, groups = Issues(), defaultdict(Counter)
    invalid, symptoms = set(), defaultdict(Counter)
    record_count = 0
    explicit_order_fields = set()
    with Seen() as seen:
        for index, row in rows(locate(directory, "episode_index"), (*KEY, "episode_id",
                "common_endpoint_eligible", "task_failure", "failure_types")):
            record_count += 1
            key = key_for(row)
            explicit_order_fields.update(set(row) & {"physical_execution_index", "charged_execution", "execution_index"})
            groups[key]["rows"] += 1
            if not row["episode_id"] or not seen.add((*key, row["episode_id"])):
                invalid.add(key); issues.add("missing_or_duplicate_episode_id", key=key, row=index)
                continue
            try:
                eligible = boolean(row["common_endpoint_eligible"])
                if eligible is None:
                    raise ValueError("Eligibility is missing")
                if not eligible:
                    continue
                failure = boolean(row["task_failure"])
                labels = json.loads(row["failure_types"])
                if failure is None or not isinstance(labels, list) or not all(isinstance(v, str) and v for v in labels):
                    raise ValueError("Eligible episode lacks Boolean failure or a valid symptom list")
                if labels and failure is False:
                    raise ValueError("Nonfailed episode carries failure symptoms")
                groups[key]["eligible"] += 1
                groups[key]["failures"] += int(failure)
                symptoms[key].update(set(labels))
            except (ValueError, TypeError, json.JSONDecodeError) as error:
                invalid.add(key); issues.add("invalid_episode_outcome", key=key, row=index, detail=error)
    if record_count == 0:
        raise ValueError("Episode table has a header but no data rows")
    summaries = []
    for key in ordered_keys(set(groups) | set(runs), framework_order):
        group, saved = groups[key], runs.get(key)
        expected = saved or {}
        mismatches = []
        for field, actual in (("actual_executions", group["rows"]), ("common_subject_episodes", group["eligible"]),
                              ("common_task_failures", group["failures"])):
            if expected.get(field) != actual:
                mismatches.append(field)
        rate = group["failures"] / group["eligible"] if group["eligible"] else None
        recorded_rate = expected.get("failure_rate")
        if (rate is None) != (recorded_rate is None) or (rate is not None and recorded_rate is not None
                and not math.isclose(rate, recorded_rate, rel_tol=1e-10, abs_tol=1e-12)):
            mismatches.append("failure_rate")
        if mismatches:
            invalid.add(key); issues.add("run_metrics_reconciliation_mismatch", key=key, detail=mismatches)
        status = ("blocked_invalid_or_unreconciled_evidence" if key in invalid else
                  "incomplete_saved_run" if not expected.get("complete") else
                  "not_applicable_no_common_episodes" if not group["eligible"] else "reconciled")
        usable = status == "reconciled"
        item = dict(zip(KEY, key)) | {"status": status, "physical_episode_rows": group["rows"],
            "eligible_episodes": group["eligible"] if key not in invalid else None,
            "failed_episodes": group["failures"] if key not in invalid and group["eligible"] else None,
            "failure_rate": rate if usable else None, "reconciliation_mismatches": mismatches}
        for symptom in SYMPTOMS:
            item[symptom + "_count"] = symptoms[key][symptom] if usable else None
            item[symptom + "_rate"] = symptoms[key][symptom] / group["eligible"] if usable else None
        item["other_symptom_counts"] = {s: n for s, n in symptoms[key].items() if s not in SYMPTOMS} if usable else {}
        summaries.append(item)
    path = output / "drive_episode_run_summary.csv"
    write_csv(path, summaries)
    aggregate = []
    grouped = defaultdict(list)
    for row in summaries:
        grouped[(row["framework"], row["condition"])].append(row)
    for (framework, condition), group in grouped.items():
        for symptom in SYMPTOMS:
            values = [row[symptom + "_rate"] for row in group if row[symptom + "_rate"] is not None]
            aggregate.append({"framework": framework, "condition": condition, "symptom": symptom,
                "mean_run_rate": sum(values) / len(values) if values else None,
                "valid_runs": len(values), "recorded_runs": len(group),
                "status": "complete_available_runs" if len(values) == len(group) else
                    "partial_available_runs" if values else "not_available",
                "aggregation": "unweighted mean of reconciled complete-run eligible-episode symptom rates"})
    symptom_path = output / "drive_episode_symptom_summary.csv"
    write_csv(symptom_path, aggregate)
    return {"status": "completed_with_blocked_groups" if invalid else "completed", "raw_rows": record_count,
        "run_groups": len(summaries), "blocked_groups": len(invalid),
        "chronology_recomputed": False, "explicit_order_fields_seen": sorted(explicit_order_fields),
        "chronology_note": "CSV order is not used as execution chronology; TTF is reported from saved run metrics separately",
        "files": [str(path), str(symptom_path)], **issues.report()}


def ttf(output, runs, framework_order):
    issues, records = Issues(), []
    required = ("first_failure_execution_index", "first_failure_wall_seconds", "first_failure_censored",
                "censoring_execution_count", "censoring_wall_seconds", "timing_comparable")
    for key in ordered_keys(runs, framework_order):
        row = runs[key]
        result = dict(zip(KEY, key)) | {"common_subject_episodes": row["common_subject_episodes"],
            "status": None, "event_observed": None, "execution_time_or_censor": None,
            "wall_time_or_censor_seconds": None, "wall_status": "not_available", "chronology_source": "saved_run_metrics_not_raw_reconstruction"}
        if row["common_subject_episodes"] == 0:
            result["status"] = "not_applicable_no_common_episodes"
        elif not row["complete"]:
            result["status"] = "not_evaluable_incomplete_saved_run"
        elif any(field not in row for field in required):
            result["status"] = "blocked_missing_ttf_schema"
            issues.add("missing_ttf_schema", key=key)
        else:
            try:
                event = row["common_task_failures"] > 0
                censor_flag = boolean(row["first_failure_censored"])
                execution = number(row["first_failure_execution_index"], integer=True)
                budget = number(row["censoring_execution_count"], integer=True)
                if censor_flag is None or censor_flag == event or budget is None or budget < 1:
                    raise ValueError("Inconsistent saved event/censoring status")
                if budget != row["actual_executions"]:
                    raise ValueError("Censoring execution count differs from the saved physical budget")
                if event and (execution is None or not 1 <= execution <= budget):
                    raise ValueError("Observed event has no valid saved first-failure index")
                if not event and execution is not None:
                    raise ValueError("No-failure run has a saved first-failure index")
                result.update(status="observed_failure" if event else "right_censored_no_failure",
                    event_observed=event, execution_time_or_censor=execution if event else budget)
                wall = number(row["first_failure_wall_seconds"] if event else row["censoring_wall_seconds"])
                if boolean(row["timing_comparable"]) is True and wall is not None:
                    result.update(wall_time_or_censor_seconds=wall, wall_status="recorded_comparable_interval")
                else:
                    result["wall_status"] = "unavailable_incomplete_or_noncomparable_clock"
            except ValueError as error:
                result.update(status="blocked_invalid_ttf_fields", event_observed=None,
                              execution_time_or_censor=None, wall_time_or_censor_seconds=None,
                              wall_status="blocked_invalid_ttf_fields")
                issues.add("invalid_ttf_fields", key=key, detail=error)
        records.append(result)
    path = output / "drive_ttf_by_run.csv"
    write_csv(path, records)
    return {"status": "completed_with_issues" if issues.counts else "completed", "files": [str(path)],
        "apfd_status": "not_computed_missing_prespecified_per_fault_detection_universe_and_cost_ordering",
        "ttf_scope": "Saved physical-execution index; heterogeneous native budgets are not a common eighteen-way ranking",
        **issues.report()}


def matched(directory, output, runs, framework_order):
    issues, groups, invalid = Issues(), defaultdict(Counter), set()
    expected = {}
    try:
        for _, row in rows(locate(directory, "mbrl_detection_by_run"), (*KEY, "complete", "validated_pairs", "new_failing_episodes", "inherited_failing_episodes")):
            key = key_for(row)
            if key in expected:
                raise ValueError(f"Duplicate matched summary: {key}")
            expected[key] = row
    except (ValueError, OSError) as error:
        expected = {}
        issues.add("saved_matched_summary_unavailable", detail=error)
    count = 0
    with Seen() as seen:
        for index, row in rows(locate(directory, "matched_counterfactuals"), ("condition", "run",
                "fault_evidence_episode_id", "reference_evidence_episode_id", "fault_failure", "reference_failure",
                "induced_failure", "inherited_failure", "same_environment_seed")):
            count += 1
            key = key_for(row, matched=True)
            groups[key]["rows"] += 1
            try:
                if not row["fault_evidence_episode_id"] or not row["reference_evidence_episode_id"]:
                    raise ValueError("Missing matched episode identity")
                if not seen.add((*key, row["fault_evidence_episode_id"])):
                    raise ValueError("Duplicate faulty episode in matched evidence")
                f, c = boolean(row["fault_failure"]), boolean(row["reference_failure"])
                if f is None or c is None or boolean(row["same_environment_seed"]) is not True:
                    raise ValueError("Missing Boolean outcomes or saved same-environment-seed assertion")
                if row.get("fault_environment_seed") and row.get("reference_environment_seed"):
                    if row["fault_environment_seed"] != row["reference_environment_seed"]:
                        raise ValueError("Recorded environment seeds differ")
                if boolean(row["induced_failure"]) != (f and not c) or boolean(row["inherited_failure"]) != (f and c):
                    raise ValueError("Saved induced/inherited flags disagree with paired outcomes")
                category = "new_failure" if f and not c else "inherited_failure" if f else "failure_removed" if c else "neither_failed"
                groups[key][category] += 1
                groups[key]["valid"] += 1
            except ValueError as error:
                invalid.add(key); issues.add("invalid_matched_pair", key=key, row=index, detail=error)
    all_keys = set(groups) | set(expected) | {key for key in runs if key[1] not in CONTROLS}
    records = []
    for key in ordered_keys(all_keys, framework_order):
        group, saved = groups[key], expected.get(key)
        if saved is not None:
            try:
                for field, actual in (("validated_pairs", group["valid"]), ("new_failing_episodes", group["new_failure"]),
                                      ("inherited_failing_episodes", group["inherited_failure"])):
                    if number(saved[field], integer=True) != actual:
                        raise ValueError(f"Mismatch in {field}")
                if "detected_observable_internal_fault" in saved and group["valid"]:
                    if boolean(saved["detected_observable_internal_fault"]) != (group["new_failure"] > 0):
                        raise ValueError("Mismatch in saved block discovery flag")
            except ValueError as error:
                invalid.add(key); issues.add("matched_summary_mismatch", key=key, detail=error)
        validation_complete = boolean(saved.get("complete")) if saved is not None else None
        complete = runs.get(key, {}).get("complete") is True and validation_complete is True
        evaluable = bool(group["valid"] and key not in invalid and complete)
        status = ("blocked_invalid_or_unreconciled_pairs" if key in invalid else "no_saved_pairs_not_evaluable" if not group["valid"]
            else "not_evaluable_incomplete_or_unknown_validation" if not complete else "reconciled_saved_pairs" if saved is not None
            else "valid_pairs_saved_summary_unavailable")
        item = dict(zip(KEY, key)) | {"status": status, "evaluable": evaluable,
            "raw_pair_rows": group["rows"], "validated_pairs": group["valid"] if evaluable else None,
            "new_failure_observed": group["new_failure"] > 0 if evaluable else None,
            "seed_verification": "saved_same_seed_assertion_checked; raw counterpart executions not independently revalidated"}
        for name in ("new_failure", "inherited_failure", "failure_removed", "neither_failed"):
            item[name + "_count"] = group[name] if evaluable else None
        records.append(item)
    path = output / "drive_matched_run_summary.csv"
    write_csv(path, records)
    grouped = defaultdict(list)
    for row in records:
        grouped[(row["framework"], row["condition"])].append(row)
    aggregates = []
    for (framework, condition), group in grouped.items():
        usable = [r for r in group if r["evaluable"]]
        discoveries = sum(r["new_failure_observed"] for r in usable)
        aggregates.append({"framework": framework, "condition": condition, "recorded_blocks": len(group),
            "valid_pair_blocks": len(usable), "new_failure_blocks": discoveries if usable else None,
            "no_new_failure_blocks": len(usable) - discoveries if usable else None,
            "not_evaluable_blocks": len(group) - len(usable),
            "new_failure_fraction_of_evaluable_blocks": discoveries / len(usable) if usable else None,
            "status": "all_recorded_blocks_evaluable" if len(usable) == len(group) else "partially_evaluable" if usable else "not_evaluable",
            "interpretation": "Matched newly failing task episodes under the tested rules, not native alarm sensitivity"})
    aggregate_path = output / "drive_matched_condition_summary.csv"
    write_csv(aggregate_path, aggregates)
    return {"status": "blocked_empty_pair_table" if count == 0 else "completed_with_blocked_groups" if invalid else "completed", "raw_rows": count,
        "run_groups": len(records), "files": [str(path), str(aggregate_path)], **issues.report()}


def native(directory, output, framework_order):
    issues, groups, invalid = Issues(), defaultdict(Counter), set()
    count = 0
    with Seen() as seen:
        for index, row in rows(locate(directory, "native_decisions"), (*KEY, "key", "claim", "unit", "truth", "native_alarm")):
            count += 1
            identity = key_for(row)
            if not row["claim"] or not row["unit"]:
                raise ValueError("Native decision lacks claim or unit")
            selectors = {name: canonical(row.get(name)) for name in SELECTORS if canonical(row.get(name))}
            variant = canonical(row.get("variant")) or "unrecorded_variant"
            if selectors:
                variant += " | " + json.dumps(selectors, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            basis = reference_basis(row.get("truth_basis"))
            group_key = (*identity, row["claim"], row["unit"], variant,
                         canonical(row.get("intervention_scope")) or "unrecorded_scope", basis or "unrecorded_truth_basis")
            group = groups[group_key]
            group["raw_decisions"] += 1
            if not row["key"] or not seen.add((*identity, row["key"]), payload=group_key):
                invalid.add(group_key); issues.add("missing_or_duplicate_native_key", key=identity, row=index)
                if row["key"] and seen.previous is not None:
                    invalid.add(tuple(seen.previous))
                continue
            try:
                truth, alarm = boolean(row["truth"]), boolean(row["native_alarm"])
                allowed = boolean(row.get("inference_eligible"))
                if allowed is False:
                    group["explicitly_ineligible"] += 1
                elif truth is None or not basis:
                    group["unknown_reference"] += 1
                elif alarm is None:
                    group["inconclusive_alarm"] += 1
                else:
                    label = ("T" if truth == alarm else "F") + ("P" if alarm else "N")
                    group[label] += 1
                    group["classified"] += 1
            except ValueError as error:
                group["invalid_boolean_encoding"] += 1
                invalid.add(group_key)
                issues.add("invalid_native_boolean", key=identity, row=index, detail=error)
    fields = (*KEY, "native_claim", "native_unit", "variant", "intervention_scope", "truth_basis")
    records = []
    for key in ordered_keys(groups, framework_order):
        group = groups[key]
        usable = group["classified"] > 0 and key not in invalid
        positive, negative = group["TP"] + group["FN"], group["FP"] + group["TN"]
        alarms = group["TP"] + group["FP"]
        item = dict(zip(fields, key)) | {"status": "blocked_invalid_or_duplicate_evidence" if key in invalid else
            "saved_reference_cases_classified" if usable else "no_classifiable_reference_cases",
            "reference_verification": "saved reference not independently revalidated",
            "raw_decisions": group["raw_decisions"], "classified_cases": group["classified"] if key not in invalid else None,
            "unknown_reference_cases": group["unknown_reference"], "inconclusive_alarm_cases": group["inconclusive_alarm"],
            "explicitly_ineligible_cases": group["explicitly_ineligible"], "invalid_boolean_cases": group["invalid_boolean_encoding"],
            "positive_reference_cases": positive if usable else None, "negative_reference_cases": negative if usable else None,
            "false_positive_rate": group["FP"] / negative if usable and negative else None,
            "false_negative_rate": group["FN"] / positive if usable and positive else None,
            "precision": group["TP"] / alarms if usable and alarms else None,
            "recall": group["TP"] / positive if usable and positive else None,
            "scope": "Within this exact claim/unit/variant/scope/reference basis only; not universal detector accuracy"}
        item.update({name: group[name] if usable else None for name in ("TP", "FP", "TN", "FN")})
        records.append(item)
    if count == 0:
        raise ValueError("Native decision table has a header but no data rows")
    path = output / "drive_native_confusion_by_run.csv"
    write_csv(path, records)
    return {"status": "completed_with_issues" if issues.counts else "completed", "raw_rows": count,
        "claim_run_groups": len(records), "files": [str(path)], **issues.report()}


def costs(directory, output, framework_order):
    issues, groups = Issues(), defaultdict(Counter)
    count = 0
    with Seen() as seen:
        for index, row in rows(locate(directory, "cost_invocations"), ("context_directory", "session_id", "hardware_id",
                "cost_scope", "framework", "condition", "measured_wall_seconds", "has_finish_record", "physical_wall_interval_additive")):
            count += 1
            key = (row["framework"] or "unrecorded_framework", row["condition"] or "unrecorded_condition",
                   row["hardware_id"] or "unrecorded_hardware", row["cost_scope"] or "unrecorded_scope")
            group = groups[key]
            group["input_rows"] += 1
            if not row["context_directory"] or not row["session_id"]:
                group["invalid_or_missing_identity"] += 1
                issues.add("missing_invocation_identity", key=key, row=index)
                continue
            if not seen.add((row["context_directory"], row["session_id"]), payload=key):
                group["duplicate_intervals"] += 1
                if seen.previous is not None and tuple(seen.previous) != key:
                    groups[tuple(seen.previous)]["conflicting_duplicate_identity"] += 1
                issues.add("duplicate_invocation_interval", key=key, row=index)
                continue
            group["unique_invocations"] += 1
            try:
                finish = boolean(row["has_finish_record"])
                additive = boolean(row["physical_wall_interval_additive"])
                lost = boolean(row.get("lost_unrecorded_wall_time_possible"))
                wall = number(row["measured_wall_seconds"])
                if additive is not True or finish is None:
                    raise ValueError("Missing additive-interval or finish-record contract")
                if finish is False or wall is None or lost is True:
                    group["missing_intervals"] += 1
                    if wall is not None and finish is True:
                        group["known_measured_seconds"] += wall
                        group["measured_intervals"] += 1
                else:
                    group["known_measured_seconds"] += wall
                    group["measured_intervals"] += 1
            except ValueError as error:
                group["invalid_intervals"] += 1
                issues.add("invalid_invocation_measurement", key=key, row=index, detail=error)
    if count == 0:
        raise ValueError("Cost invocation table has a header but no data rows")
    records = []
    for key in ordered_keys(groups, framework_order):
        group = groups[key]
        if not math.isfinite(group["known_measured_seconds"]):
            raise ValueError("Invocation subtotal exceeds finite numeric range")
        incomplete = sum(group[x] for x in ("missing_intervals", "duplicate_intervals", "invalid_intervals", "invalid_or_missing_identity", "conflicting_duplicate_identity"))
        records.append({"framework": key[0], "condition": key[1], "hardware_id": key[2], "cost_scope": key[3],
            "status": "incomplete_measured_subtotal_only" if incomplete else "recorded_intervals_complete",
            "input_rows": group["input_rows"], "unique_invocations": group["unique_invocations"],
            "measured_intervals": group["measured_intervals"], "missing_interval_count": group["missing_intervals"],
            "duplicate_interval_count": group["duplicate_intervals"], "invalid_interval_count": group["invalid_intervals"],
            "conflicting_duplicate_identity_count": group["conflicting_duplicate_identity"],
            "missing_identity_count": group["invalid_or_missing_identity"],
            "known_measured_subtotal_seconds": group["known_measured_seconds"] if group["measured_intervals"] else None,
            "complete_recorded_interval_total_seconds": group["known_measured_seconds"] if not incomplete else None,
            "end_to_end_study_elapsed_seconds": None,
            "interpretation": "Cumulative recorded invocation intervals only; no nested component sums, missing-time imputation, or causal hardware speed ranking"})
    path = output / "drive_cost_by_hardware_scope.csv"
    write_csv(path, records)
    return {"status": "completed_with_issues" if issues.counts or any(r["missing_interval_count"] for r in records) else "completed",
        "raw_rows": count, "files": [str(path)], "scope": "Known measured invocation subtotals, not complete experiment elapsed time", **issues.report()}


def run(tables_dir: Path, output_dir: Path, framework_order: list | None = None) -> dict:
    """Run code on saved Drive tables and return explicit per-section statuses."""
    tables_dir, output_dir = Path(tables_dir).resolve(), Path(output_dir).resolve()
    if output_dir == tables_dir or tables_dir in output_dir.parents:
        raise ValueError("Output must be outside the original table directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    result = {"source_directory": str(tables_dir), "output_directory": str(output_dir),
        "execution_scope": "read_only_saved_evidence_reporting; no experiments", "sections": {},
        "independent_reference_revalidation_performed": False, "new_framework_results_generated": False}
    try:
        runs = load_runs(tables_dir)
        result["run_metrics_status"] = "loaded_unique_run_identities"
    except (ValueError, OSError, csv.Error) as error:
        runs = None
        result["run_metrics_status"] = "blocked"
        result["run_metrics_error"] = str(error)
    stages = {"episodes": lambda: episodes(tables_dir, output_dir, runs, framework_order),
              "ttf": lambda: ttf(output_dir, runs, framework_order),
              "matched": lambda: matched(tables_dir, output_dir, runs, framework_order),
              "native": lambda: native(tables_dir, output_dir, framework_order),
              "costs": lambda: costs(tables_dir, output_dir, framework_order)}
    for name, callback in stages.items():
        print(f"[Taxi Drive reporting] Starting {name}", flush=True)
        if runs is None and name in {"episodes", "ttf", "matched"}:
            result["sections"][name] = {"status": "blocked", "reason": "run_metrics unavailable or invalid"}
            continue
        try:
            result["sections"][name] = callback()
        except (ValueError, OSError, csv.Error, KeyError, TypeError, sqlite3.Error) as error:
            result["sections"][name] = {"status": "blocked", "reason": f"{type(error).__name__}: {error}", "files": []}
        print(f"[Taxi Drive reporting] {name}: {result['sections'][name]['status']}", flush=True)
    result["status"] = "completed" if all(v["status"] == "completed" for v in result["sections"].values()) else "completed_with_blocked_or_qualified_sections"
    result["apfd_status"] = "not_computed_missing_prespecified_per_fault_detection_universe_and_cost_ordering"
    target = output_dir / "drive_reporting_summary.json"
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(target)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.tables, args.output)
