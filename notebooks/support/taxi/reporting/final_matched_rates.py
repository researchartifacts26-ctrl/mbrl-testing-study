"""Calculate Taxi matched rates from saved run counts using the original bootstrap."""

import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import sys

import numpy as np

sys.dont_write_bytecode = True


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def calculate(repo, output):
    repo, output = repo.resolve(strict=True), output.resolve()
    if output.exists():
        raise FileExistsError("Use a new output directory.")
    for folder in (repo / "results", repo / "notebooks"):
        if output == folder or output.is_relative_to(folder) or folder.is_relative_to(output):
            raise ValueError("Output must be separate from the saved data and source files.")
    protocol_path = Path(__file__).with_name("r105_protocol.json")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    paths = {key: repo / item["path"] for key, item in protocol["sources"].items()}
    hashes = {key: digest(path) for key, path in paths.items()}
    for key, item in protocol["sources"].items():
        if hashes[key] != item["sha256"]:
            raise ValueError("Saved input or reporting source differs: " + item["path"])
    runtime = {"python": platform.python_version(), "numpy": np.__version__}
    if runtime != protocol["runtime"]:
        raise RuntimeError("Use the pinned analysis environment.")
    io = load("taxi_csv_io", paths["csv_reader"])
    statistics = load("taxi_original_statistics", paths["statistics"])
    records = io.read_csv(paths["observations"])
    repetitions = json.loads(paths["study_config"].read_text())["repetitions"]
    expected_runs = list(range(1, repetitions + 1))
    fields = ["validated_pairs", "new_failure_count", "inherited_failure_count",
              "failure_removed_count", "neither_failed_count"]
    groups, all_runs = defaultdict(list), defaultdict(list)
    unavailable = []
    for row in records:
        key = (row["framework"], row["condition"])
        run = row["run"]
        if type(run) is not int or run in all_runs[key]:
            raise ValueError("Invalid or duplicate run: " + str((*key, run)))
        all_runs[key].append(run)
        if row["evaluable"] is False and row["status"] == "no_saved_pairs_not_evaluable":
            if any(row[name] is not None for name in fields):
                raise ValueError("Unavailable counts are populated: " + str((*key, run)))
            unavailable.append(row)
            continue
        if row["evaluable"] is not True or row["status"] != "reconciled_saved_pairs":
            raise ValueError("Inconsistent eligibility: " + str((*key, run)))
        if any(type(row[name]) is not int or row[name] < 0 for name in fields):
            raise ValueError("Invalid matched counts: " + str((*key, run)))
        pairs = row["validated_pairs"]
        if pairs <= 0 or sum(row[name] for name in fields[1:]) != pairs:
            raise ValueError("Matched counts do not reconcile: " + str((*key, run)))
        if type(row["raw_pair_rows"]) is not int or row["raw_pair_rows"] < pairs:
            raise ValueError("Validated pairs exceed the raw count: " + str((*key, run)))
        if row["new_failure_observed"] is not (row["new_failure_count"] > 0):
            raise ValueError("New-failure flag differs from its count: " + str((*key, run)))
        groups[key].append(row)
    if any(sorted(runs) != expected_runs for runs in all_runs.values()):
        raise ValueError("The saved repetition inventory is incomplete.")

    summary, inputs, calls = [], [], []
    arguments = protocol["bootstrap_arguments"]
    for key, rows in sorted(groups.items()):
        rows.sort(key=lambda row: row["run"])
        if [row["run"] for row in rows] != expected_runs:
            raise ValueError("Incomplete eligible repetition set: " + str(key))
        rates = np.asarray([row["new_failure_count"] / row["validated_pairs"]
                            for row in rows], dtype=np.float64)
        for row, rate in zip(rows, rates):
            inputs.append({**row, "new_failure_fraction": float(rate)})
        if np.all(rates == rates[0]):
            interval = {"ci_low": None, "ci_high": None,
                        "ci_status": "descriptive_constant_run_rates"}
        else:
            interval = statistics._bootstrap(rates.tolist(), **arguments)
            calls.append({"framework": key[0], "condition": key[1],
                          "ordered_runs": expected_runs,
                          "input_rates_sha256": hashlib.sha256(rates.astype("<f8").tobytes()).hexdigest()})
        pairs = sum(row["validated_pairs"] for row in rows)
        new = sum(row["new_failure_count"] for row in rows)
        summary.append({
            "table_id": "R105", "framework": key[0], "condition": key[1],
            "runs": len(rows), "matched_pairs": pairs, "new_failures": new,
            "existing_failures": sum(row["inherited_failure_count"] for row in rows),
            "prevented_failures": sum(row["failure_removed_count"] for row in rows),
            "neither_failed": sum(row["neither_failed_count"] for row in rows),
            "pooled_percent": 100 * new / pairs,
            "unweighted_run_mean_percent": 100 * float(rates.mean()),
            "run_min_percent": 100 * float(rates.min()),
            "run_max_percent": 100 * float(rates.max()),
            "ci_low_percent": None if interval["ci_low"] is None else 100 * interval["ci_low"],
            "ci_high_percent": None if interval["ci_high"] is None else 100 * interval["ci_high"],
            "ci_status": interval["ci_status"],
        })
    if any(digest(paths[key]) != value for key, value in hashes.items()):
        raise RuntimeError("A saved input changed during calculation.")
    output.mkdir(parents=True)
    io.write_csv(output / "matched_rates.csv", summary)
    io.write_csv(output / "run_inputs.csv", inputs)
    io.write_csv(output / "unavailable_records.csv", unavailable, fields=list(records[0]))
    (output / "bootstrap_calls.json").write_text(json.dumps(calls, indent=2) + "\n")
    receipt = {
        "status": "calculated_from_saved_run_counts", "table_id": "R105",
        "runtime": runtime, "input_records": len(records), "eligible_run_records": len(inputs),
        "accounted_run_records": len(inputs) + len(unavailable),
        "unavailable_run_records": len(unavailable), "eligible_groups": len(summary),
        "nonconstant_interval_groups": len(calls), "descriptive_constant_groups": len(summary) - len(calls),
        "source_sha256": hashes, "protocol_sha256": digest(protocol_path),
        "adapter_sha256": digest(Path(__file__)), "bootstrap_arguments": arguments,
        "numeric_run_order": expected_runs, "historical_final_caller_recovered": False,
        "publication_endpoints_used_as_inputs": False, "saved_inputs_unchanged": True,
        "experiments_executed": False,
        "scope": "Same saved observations and original percentile bootstrap; the explicit run order and per-group seed reset define this reproducible call.",
        "limits": [
            "Some finite-bootstrap bounds differ from Online Resource 2; the separate review assesses compatibility with finite Monte Carlo variation.",
            "The historical final caller is not recovered. Matched-pair counts retain the original saved-reference verification scope.",
        ],
        "output_sha256": {path.name: digest(path) for path in sorted(output.iterdir())},
    }
    (output / "validation.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = calculate(args.repo, args.output)
    print(json.dumps({key: result[key] for key in ["status", "eligible_groups", "nonconstant_interval_groups",
                                                  "descriptive_constant_groups", "unavailable_run_records"]}, indent=2))


if __name__ == "__main__":
    main()
