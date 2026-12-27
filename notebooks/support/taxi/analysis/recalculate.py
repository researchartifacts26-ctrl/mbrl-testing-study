"""Recalculate Taxi summaries from saved CSVs using the executed study routines."""

from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys

import numpy as np


INPUTS = (
    "run_metrics.csv", "failure_diversity.csv", "mbrl_detection_by_run.csv",
    "native_endpoint_by_run.csv", "native_alarm_rates_by_run.csv",
)
IDENTITY = ("dataset", "study_id", "task", "environment", "agent", "framework",
            "condition", "native_claim", "native_unit", "intervention_scope")
KEYS = {
    "run_aggregates": (*IDENTITY, "metric"),
    "pairwise_statistics": (*IDENTITY, "endpoint", "framework_left", "framework_right"),
    "mbrl_detection_statistics": (*IDENTITY, "endpoint", "framework_left", "framework_right"),
    "failure_diversity_aggregates": (*IDENTITY, "metric", "failure_type"),
    "native_endpoint_aggregates": (*IDENTITY, "study_fingerprint", "variant", "endpoint",
                                   "native_protocol_sha256", "metric"),
    "native_clean_fault_statistics": (*IDENTITY, "study_fingerprint", "variant", "endpoint"),
    "native_alarm_aggregates": (*IDENTITY, "study_fingerprint", "variant", "endpoint",
                                "native_protocol_sha256", "metric"),
}


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def value(text):
    if text == "":
        return None
    if text in {"True", "true"}:
        return True
    if text in {"False", "false"}:
        return False
    if text[0] in "[{":
        return json.loads(text)
    if re.fullmatch(r"[+-]?\d+", text):
        return int(text)
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", text):
        number = float(text)
        if not math.isfinite(number):
            raise ValueError("Nonfinite number in a saved CSV")
        return number
    return text


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return [{key: value(text) for key, text in row.items()}
                for row in csv.DictReader(stream)]


def clean(value):
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("A recalculated table contains a nonfinite number")
    return value


def write_csv(path, rows, fields=None):
    rows = [clean(row) for row in rows]
    fields = fields or list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(item, ensure_ascii=False, sort_keys=True,
                                            allow_nan=False)
                             if isinstance(item, (dict, list)) else item
                             for key, item in row.items()})


@contextmanager
def study_modules(source_dir):
    names = ("study_io", "inferential_statistics", "native_statistics")
    previous = {name: sys.modules.get(name) for name in names}
    loaded = {}
    try:
        for name in names:
            path = source_dir / (name + ".py")
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            loaded[name] = module
        yield loaded["inferential_statistics"], loaded["native_statistics"]
    finally:
        for name in names:
            if previous[name] is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous[name]


def diversity_summary(diversity, run_rows, config, summarize_runs, source_dir):
    tree = ast.parse((source_dir / "analysis.py").read_text())
    labels = next(ast.literal_eval(node.value) for node in tree.body
                  if isinstance(node, ast.Assign)
                  and any(isinstance(target, ast.Name) and target.id == "FAILURE_TYPES"
                          for target in node.targets))
    # The executed analysis.py diversity aggregation, using its label definition.
    run_lookup = {(r["framework"], r["condition"], r["run"]): r for r in run_rows}
    diversity_aggregates = []
    for label in labels:
        per_run = [{**row, "complete": run_lookup[(row["framework"], row["condition"], row["run"])]["complete"]}
                   for row in diversity if row["failure_type"] == label]
        summaries = summarize_runs(per_run, n_resamples=config["statistics"]["bootstrap_samples"],
            seed=config["master_seed"], metrics=("failure_episodes", "eligible_episodes",
                "prevalence_over_episodes", "prevalence_over_failures"))
        diversity_aggregates.extend({**row, "failure_type": label, "multi_label": True} for row in summaries)
    return diversity_aggregates


def equal(left, right):
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-10)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(equal(left[key], right[key]) for key in left)
    return left == right


def compare(name, rows, path):
    if not path.is_file():
        return {"table": name, "status": "saved_comparison_unavailable", "calculated_rows": len(rows)}, []
    saved = read_csv(path)
    keys = KEYS[name]
    def index(records):
        indexed = {}
        for row in records:
            key = json.dumps([row.get(field) for field in keys], sort_keys=True, allow_nan=False)
            if key in indexed:
                raise ValueError(f"Duplicate comparison key in {name}: {key}")
            indexed[key] = row
        return indexed
    expected, calculated = index(saved), index(clean(rows))
    mismatches = []
    compared_cells = 0
    for key in sorted(expected.keys() | calculated.keys()):
        if key not in expected or key not in calculated:
            mismatches.append({"table": name, "key": key, "column": "row_presence",
                               "saved": key in expected, "calculated": key in calculated})
            continue
        for column in sorted(expected[key].keys() | calculated[key].keys()):
            before, after = expected[key].get(column), calculated[key].get(column)
            compared_cells += 1
            if not equal(before, after):
                mismatches.append({"table": name, "key": key, "column": column,
                                   "saved": before, "calculated": after})
    report = {"table": name, "status": "match" if not mismatches else "mismatch",
              "saved_rows": len(saved), "calculated_rows": len(rows),
              "compared_cells": compared_cells, "mismatches": len(mismatches),
              "numeric_tolerance": "rtol=1e-10, atol=1e-10; statuses and missingness exact"}
    return report, mismatches


def recalculate(data_dir, source_dir, output_dir, config_path=None, manifest_path=None):
    data_dir, source_dir, output_dir = map(lambda p: Path(p).resolve(),
                                         (data_dir, source_dir, output_dir))
    if output_dir == data_dir or output_dir in data_dir.parents:
        raise ValueError("Output must not overwrite the saved result directory")
    if output_dir == source_dir or output_dir in source_dir.parents:
        raise ValueError("Output must not overwrite the study source directory")
    config_path = Path(config_path).resolve() if config_path else data_dir.parent / "provenance/study_config.json"
    manifest_path = Path(manifest_path).resolve() if manifest_path else config_path.with_name("campaign_manifest.json")
    config = json.loads(config_path.read_text())
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
    source_hashes = {name: sha256(source_dir / name) for name in
                     ("inferential_statistics.py", "native_statistics.py", "study_io.py", "analysis.py")}
    if manifest:
        definition = manifest["definition"]
        if definition["config"] != config:
            raise ValueError("Config differs from the saved execution manifest")
        for name, actual in source_hashes.items():
            if definition["sources"].get(name) != actual:
                raise ValueError(f"Executed-source identity mismatch: {name}")
    inputs = {name: read_csv(data_dir / name) for name in INPUTS}
    input_hashes = {name: sha256(data_dir / name) for name in INPUTS}
    runs = inputs["run_metrics.csv"]
    endpoints = inputs["native_endpoint_by_run.csv"]
    output_dir.mkdir(parents=True, exist_ok=True)
    report, mismatches = [], []
    with study_modules(source_dir) as (stats, native):
        calculations = (
            ("run_aggregates", lambda: stats.summarize_runs(runs,
                n_resamples=config["statistics"]["bootstrap_samples"], seed=config["master_seed"])),
            ("pairwise_statistics", lambda: stats.compare_runs(runs, config)),
            ("mbrl_detection_statistics", lambda: stats.compare_fault_detection(
                inputs["mbrl_detection_by_run.csv"], runs, config)),
            ("failure_diversity_aggregates", lambda: diversity_summary(
                inputs["failure_diversity.csv"], runs, config, stats.summarize_runs, source_dir)),
            ("native_endpoint_aggregates", lambda: native._aggregate(endpoints, config, ["value"])),
            ("native_clean_fault_statistics", lambda: native._paired_comparisons(endpoints, config)),
            ("native_alarm_aggregates", lambda: native._aggregate(
                inputs["native_alarm_rates_by_run.csv"], config,
                ["TP", "FP", "TN", "FN", "false_positive_rate", "false_negative_rate", "precision", "recall"])),
        )
        for name, calculate in calculations:
            print(f"Recalculating {name}", flush=True)
            rows = calculate()
            write_csv(output_dir / (name + ".csv"), rows)
            summary, differences = compare(name, rows, data_dir / (name + ".csv"))
            report.append(summary)
            mismatches.extend(differences)
            print(f"{name}: {summary['status']}, {len(rows)} rows", flush=True)
    unchanged = all(sha256(data_dir / name) == expected for name, expected in input_hashes.items())
    if not unchanged:
        raise RuntimeError("Saved input identity changed during recalculation")
    write_csv(output_dir / "equality_checks.csv", report)
    write_csv(output_dir / "equality_mismatches.csv", mismatches,
              fields=["table", "key", "column", "saved", "calculated"])
    audit = {
        "status": "match" if all(row["status"] == "match" for row in report) else "review_required",
        "scope": "Recalculation from saved run-level and framework-native CSV measurements",
        "raw_episode_or_native_reference_reverified": False,
        "executed_source_identity": "verified" if manifest else "manifest_unavailable",
        "source_sha256": source_hashes, "input_sha256": input_hashes,
        "saved_inputs_unchanged": unchanged, "config_sha256": sha256(config_path),
        "tables": report, "missing_values_replaced_with_zeros": False,
    }
    (output_dir / "validation.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    result = recalculate(args.data_dir, args.source_dir, args.output_dir, args.config, args.manifest)
    print(result["status"], flush=True)
    return 0 if result["status"] == "match" else 1


if __name__ == "__main__":
    raise SystemExit(main())
