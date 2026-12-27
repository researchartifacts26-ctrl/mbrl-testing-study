"""Recalculate AdaStop's native reference truth from saved Taxi census returns."""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


def sha(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def boolean(value):
    if value not in ("True", "False"):
        raise ValueError(f"Unresolved Boolean value: {value!r}")
    return value == "True"


def require(value, message):
    if not value:
        raise ValueError(message)


def write_csv(path, rows):
    require(bool(rows), f"No resolved rows for {path.name}")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(data, output):
    data, output = data.resolve(), output.resolve()
    require(not output.is_relative_to(data) and not data.is_relative_to(output),
            "Use an output directory outside the saved input tree.")
    require(not output.exists(), "Use a new output directory.")
    provenance = json.loads((data / "provenance.json").read_text())
    for name, expected in provenance["files"].items():
        require(sha(data / name) == expected, f"Saved input hash mismatch: {name}")

    domain_rows = read_csv(data / "domain.csv")
    domain = {int(r["state"]): boolean(r["default_start"]) for r in domain_rows}
    require(len(domain) == len(domain_rows) == provenance["reachable_nonterminal_states"], "Census domain mismatch.")
    reset = sorted(s for s, default in domain.items() if default)
    require(len(reset) == provenance["reset_states"], "Reset-domain denominator mismatch.")

    censuses = defaultdict(dict)
    for row in read_csv(data / "reference_returns.csv"):
        state = int(row["state"])
        q_hash = row["q_sha256"]
        require(state in domain and state not in censuses[q_hash], "Duplicate or invalid census state.")
        require(boolean(row["default_start"]) == domain[state], "Census reset-domain label mismatch.")
        value = float(row["return"])
        require(math.isfinite(value), "A saved census return is missing or nonfinite.")
        require(bool(row["episode_id"]), "A saved reference episode identifier is missing.")
        censuses[q_hash][state] = value
    require(len(censuses) == provenance["reference_table_count"], "Reference-table count mismatch.")
    require(all(set(rows) == set(domain) for rows in censuses.values()), "A saved census is incomplete.")

    comparisons = read_csv(data / "comparisons.csv")
    decisions = read_csv(data / "decision_records.csv")
    key = lambda r: (r["condition"], int(r["run"]))
    decision_map = {key(r): r for r in decisions}
    require(len(decision_map) == len(decisions), "Duplicate native decision.")
    require({key(r) for r in comparisons} == set(decision_map), "Native decisions and reference comparisons differ.")
    require(len(comparisons) == provenance["comparison_count"], "Comparison count mismatch.")

    rows = []
    for comparison in comparisons:
        record = decision_map[key(comparison)]
        require(record["framework"] == "AdaStop" and record["key"] == "decision/adastop/final", "Unexpected native decision.")
        require(record["claim"] == "frozen_policy_return_distributions_differ", "Native claim changed.")
        require(record["unit"] == "sequential_population_comparison", "Native analysis unit changed.")
        require(boolean(record["independent_truth_available"]), "The recorded native reference is unresolved.")
        require(bool(record["truth_reason"]), "The original reference reason is missing.")
        require(boolean(comparison["saved_census_receipt_verified"]), "Saved reference receipt is unresolved.")
        subject = censuses[comparison["subject_q_sha256"]]
        reference = censuses[comparison["reference_q_sha256"]]
        # The original campaign compares the complete default-reset return multisets.
        truth = sorted(subject[s] for s in reset) != sorted(reference[s] for s in reset)
        require(truth == boolean(record["truth"]), "Saved native truth differs from the exhaustive census comparison.")
        alarm = boolean(record["native_alarm"])
        label = ("TP" if alarm else "FN") if truth else ("FP" if alarm else "TN")
        require(label == record["confusion_class"], "Recorded native classification mismatch.")
        rows.append({"framework": record["framework"], "condition": record["condition"], "run": int(record["run"]),
                     "native_claim": record["claim"], "native_unit": record["unit"], "variant": record["variant"],
                     "subject_q_sha256": comparison["subject_q_sha256"], "reference_q_sha256": comparison["reference_q_sha256"],
                     "reset_states_per_arm": len(reset), "saved_truth": boolean(record["truth"]),
                     "recalculated_truth": truth, "native_alarm": alarm, "confusion_class": label,
                     "original_truth_reason": record["truth_reason"],
                     "reference_status": "recalculated_from_saved_exhaustive_censuses"})

    groups = defaultdict(list)
    for row in rows:
        groups[(row["condition"], row["framework"], row["native_claim"], row["native_unit"])].append(row)
    summary = []
    for (condition, framework, claim, unit), group in sorted(groups.items()):
        counts = {name: sum(r["confusion_class"] == name for r in group) for name in ("TP", "FN", "FP", "TN")}
        summary.append({"condition": condition, "framework": framework, "native_claim": claim, "native_unit": unit,
                        "positive_reference_cases": counts["TP"] + counts["FN"], "true_positives": counts["TP"],
                        "false_negatives": counts["FN"], "negative_reference_cases": counts["FP"] + counts["TN"],
                        "false_positives": counts["FP"], "true_negatives": counts["TN"], "resolved_checks": len(group),
                        "reference_status": "recalculated_from_saved_exhaustive_censuses"})
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "adastop_reference_by_run.csv", rows)
    write_csv(output / "adastop_reference_summary.csv", summary)
    receipt = {"status": "passed", "comparison_count": len(rows), "truth_bits_matching_saved_records": len(rows),
               "reset_states_per_arm": len(reset), "input_files_sha256": provenance["files"],
               "input_provenance_sha256": sha(data / "provenance.json"), "calculation_source_sha256": sha(Path(__file__)),
               "return_comparison_rule": provenance["rule"],
               "native_truth_recalculated_from_saved_exhaustive_censuses": True,
               "new_policy_or_environment_executions": 0, "raw_reference_trajectories_revalidated": False,
               "full_reference_journal_chains_revalidated": False, "limitations": provenance["limitations"],
               "output_files_sha256": {name: sha(output / name) for name in
                                       ("adastop_reference_by_run.csv", "adastop_reference_summary.csv")}}
    (output / "audit_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = run(args.data, args.output)
    print(f"Verified {receipt['comparison_count']} native comparisons from saved reference returns.")
