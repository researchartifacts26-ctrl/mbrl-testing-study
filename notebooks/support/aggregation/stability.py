"""Recalculate final common and native repetition summaries from CSVs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


KEYS = ["configuration", "framework", "measure", "scope"]


def compare(actual, reference, keys):
    expected = pd.read_csv(reference)
    a = actual.sort_values(keys).reset_index(drop=True)
    b = expected.sort_values(keys).reset_index(drop=True)
    if a[keys].to_dict("records") != b[keys].to_dict("records"):
        raise ValueError("Repetition groups differ from the saved target: " + reference.name)
    checks = 0
    for column in b.columns:
        if column in keys:
            continue
        if not np.allclose(a[column], b[column], rtol=1e-10, atol=1e-10, equal_nan=True):
            raise ValueError("Recalculated field differs: " + reference.name + ":" + column)
        checks += len(a)
    return checks


def reproduce(repo, output_dir):
    repo, output = Path(repo).resolve(), Path(output_dir).resolve()
    data = repo / "results/Combined/stability"
    support = Path(__file__).resolve().parent
    reference = support / "reference/stability"
    provenance = json.loads((data / "provenance.json").read_text())
    for name, expected in provenance["input_sha256"].items():
        if hashlib.sha256((data / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Saved repetition CSV changed: " + name)
    if output.exists():
        raise FileExistsError("Use a new output directory")

    runs = pd.read_csv(data / "common_repetitions.csv", dtype={"budget": str})
    if runs.duplicated(["profile", "framework", "budget", "repetition"]).any():
        raise ValueError("Duplicate common repetition")
    if not runs.episodes.gt(0).all() or not runs.failures.between(0, runs.episodes).all():
        raise ValueError("Invalid common denominator or failure count")
    runs["FR"] = 100 * runs.failures / runs.episodes
    summary = (runs.groupby(["profile", "framework", "budget"], sort=False)["FR"]
               .agg(repetitions="count", mean_FR="mean", SD="std", minimum_FR="min", maximum_FR="max")
               .reset_index())
    if len(summary) != 84 or not summary.repetitions.eq(10).all():
        raise ValueError("Common repetition coverage differs from the original publication input")
    checks = compare(summary, reference / "common_summary.csv", ["profile", "framework", "budget"])
    pendulum = runs[runs.profile.eq("Pendulum") & runs.budget.eq("full")].copy()
    pendulum["group"] = np.where(pendulum.repetition <= 5, 1, 2)
    groups = (pendulum.groupby(["framework", "group"])["FR"]
              .agg(repetitions="count", mean_FR="mean", SD="std").reset_index())
    if not groups.repetitions.eq(5).all():
        raise ValueError("Pendulum execution-group coverage changed")

    binary = pd.read_csv(data / "native_binary_repetitions.csv")
    numeric = pd.read_csv(data / "native_numeric_repetitions.csv")
    for frame in (binary, numeric):
        if frame.duplicated(KEYS + ["repetition"]).any():
            raise ValueError("Duplicate native repetition within a claim and scope")
    if not (binary.positive + binary.negative).eq(binary.resolved).all():
        raise ValueError("Native resolved denominator differs from its outcome counts")
    rate = 100 * binary.positive.div(binary.resolved.where(binary.resolved.gt(0)))
    if not np.allclose(rate, binary.rate, atol=1e-12, rtol=0, equal_nan=True):
        raise ValueError("Saved native rates differ from their resolved denominators")
    binary["rate_percent"] = rate
    native = (binary.groupby(KEYS, sort=False, dropna=False)
              .agg(repetitions=("repetition", "count"), decided_reps=("rate_percent", "count"),
                   positive_total=("positive", "sum"), negative_total=("negative", "sum"),
                   unresolved_total=("unresolved", "sum"), resolved_min=("resolved", "min"),
                   resolved_max=("resolved", "max"), positive_mean=("positive", "mean"),
                   positive_min=("positive", "min"), positive_max=("positive", "max"),
                   unresolved_min=("unresolved", "min"), unresolved_max=("unresolved", "max"),
                   rate_mean=("rate_percent", "mean"), rate_sd=("rate_percent", "std"),
                   rate_min=("rate_percent", "min"), rate_max=("rate_percent", "max"))
              .reset_index())
    values = (numeric.groupby(KEYS, sort=False, dropna=False)["value"]
              .agg(repetitions="count", mean="mean", sd="std", minimum="min", maximum="max")
              .reset_index())
    checks += compare(native, reference / "native_binary_summary.csv", KEYS)
    checks += compare(values, reference / "native_numeric_summary.csv", KEYS)
    counts = (binary.groupby(KEYS, sort=False, dropna=False)["positive"]
              .agg(repetitions="count", mean="mean", sd="std", minimum="min", maximum="max")
              .reset_index())

    output.mkdir(parents=True)
    summary.to_csv(output / "common_stability.csv", index=False, float_format="%.12g")
    groups.to_csv(output / "pendulum_execution_groups.csv", index=False, float_format="%.12g")
    native.to_csv(output / "native_binary_summary.csv", index=False)
    values.to_csv(output / "native_numeric_summary.csv", index=False)
    counts.to_csv(output / "native_positive_count_summary.csv", index=False)
    receipt = {"status": "matched_final_saved_repetition_summaries", "reference_cells_checked": checks,
               "common_repetition_rows": len(runs), "native_binary_repetition_rows": len(binary),
               "native_numeric_repetition_rows": len(numeric), "common_groups": len(summary),
               "scope": "Sample SD and descriptive summaries of the final saved repetition vectors. Native unresolved outcomes do not enter resolved-outcome rates.",
               "source_scope": "Final publication repetition exports; this route does not repeat original raw-event extraction.",
               "new_experiments": False}
    (output / "validation.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    print(json.dumps(reproduce(**vars(parser.parse_args())), indent=2))
