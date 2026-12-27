"""Recalculate the saved CartPole analyses and figures from CSV inputs."""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import shutil
import tempfile

import pandas as pd

from csv_io import Store, sha
import csv_transport
from source_io import modules, common_suffix, native_split, fault_split, inspector_blocks, panel_blocks, execute, with_reader
import presentation


def materialize(store, receipt, support, root):
    for row in store.get("native/files"):
        entry = receipt["files"][row["path"]]
        fmt = entry["format"]
        kwargs = {"sort_keys": fmt["sort_keys"], "ensure_ascii": fmt["ensure_ascii"], "allow_nan": False}
        if fmt["indent"] is None:
            kwargs["separators"] = (",", ":")
        else:
            kwargs["indent"] = fmt["indent"]
        path = root / row["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(row["value"], **kwargs) + fmt["newline"], encoding="utf-8")
        if path.stat().st_size != entry["bytes"] or sha(path) != entry["sha256"]:
            raise ValueError("CSV does not reconstruct the original input bytes: " + row["path"])
    destination = root / "metadata/metadata/inputs/parallel_runner/source" / receipt["source_code_id"]
    shutil.copytree(support / "scientific_source", destination)


def compact_inputs(data, store, faults, inspector, output):
    common_runs, physical_runs = defaultdict(list), defaultdict(list)
    original_input, original_overlap = inspector_blocks(inspector)
    input_code = compile(ast.Module(body=original_input, type_ignores=[]), inspector.__file__, "exec")
    values = {**vars(inspector), "counts": Counter(), "request_keys": Counter(),
              "nonempty_common_params": Counter()}
    count = 0
    for item in csv_transport.read(data / "common_inputs"):
        row = item["record"]
        key = tuple(item[k] for k in ("framework", "controller", "condition", "tester_rep"))
        if not faults.eligible(row) or not inspector.eligible(row):
            raise ValueError("Retained common input no longer satisfies its original eligibility rule")
        common_runs[key].append({"input_id": row["input_id"], "key": faults.initial_key(row),
            "failure": faults.projected_truth(row), "episode_id": row.get("episode_id"),
            "ordinal": row["_reporting_reduction"]["source_record_ordinal"],
            "charge_index": row.get("physical_execution_index"), "record_condition": row.get("condition")})
        values.update(row=row, compact_inputs=physical_runs[key])
        exec(input_code, values)
        count += 1
    output.mkdir(parents=True, exist_ok=True)
    values.update(common_runs=dict(physical_runs), OUT=output)
    execute(inspector, original_overlap, namespace=values)
    diagnostic = {"rows": count, "counts": dict(values["counts"]),
                  "request_keys": dict(values["request_keys"]),
                  "nonstandard_common_request_fields": dict(values["nonempty_common_params"]),
                  "overlap_comparisons": len(values["overlap"]),
                  "input_definition": "unrounded initial physical state; separately, physical state plus elapsed-step setting",
                  "calculation_source_sha256": sha(inspector.__file__),
                  "source_ids_preserved": True, "new_experiments": False}
    (output / "physical_input_checks.json").write_text(json.dumps(diagnostic, indent=2) + "\n")
    if any(value for key, value in diagnostic["counts"].items() if "mismatch" in key):
        raise ValueError("Original physical-input checks found a mismatch")
    validation_block, control_block = panel_blocks(faults)
    blocks = {"fault_validation": compile(ast.Module(body=validation_block, type_ignores=[]), faults.__file__, "exec"),
              "validation_control": compile(ast.Module(body=control_block, type_ignores=[]), faults.__file__, "exec")}
    panel_ns = {**vars(faults), "validations": [], "controls": []}
    for item in store.get("panel_records"):
        panel_ns.update(r=item["record"], n=item["ordinal"] + 1,
                        unit={"review_file": item["unit_file"]},
                        task={"role": item["role"], "controller": item["controller"]})
        exec(blocks[item["role"]], panel_ns)
    return dict(common_runs), panel_ns["validations"], panel_ns["controls"], diagnostic


def publication(report, common, native, fault, output):
    data = report.load(common, native, fault)
    data["curves"] = pd.read_csv(common / "discovery_curves.csv.gz")
    figures = report.build_figures(data, output / "figures")
    definitions = []

    class TablesOnly(report.Report):
        def save(self):
            destination = self.out / "tables"
            destination.mkdir(parents=True, exist_ok=True)
            for kind, *parts in self.items:
                if kind != "table":
                    continue
                table = parts[0]
                rows = [[str(value) for value in row] for row in presentation.rows(table, data, report)]
                pd.DataFrame(rows, columns=table["columns"]).to_csv(destination / (table["key"] + ".csv"), index=False)
                definitions.append({key: table[key] for key in ("key", "caption", "columns", "source")})

    for name, args in (("create_paper", (data, output, figures)), ("create_sup1", (data, output)),
                       ("create_sup2", (data, output, figures))):
        with_reader(getattr(report, name), Report=TablesOnly)(*args)
    (output / "table_definitions.json").write_text(json.dumps(definitions, indent=2, ensure_ascii=False) + "\n")
    qualifications = {
        "CP-R20": "The current overlap ledger uses unrounded physical states and, separately, states plus elapsed-step settings. Original input_id values retain generator bookkeeping and remain provenance identifiers. Repetition labels do not establish matched randomness.",
        "CP-R21": "Saved generated-case annotations are not verified matches. The later targeted audit halted with unresolved candidates; no verified induced-failure rate is available. Passing generated tests and generated-case sham controls are structurally outside the confirmation procedure.",
        "CP-R22_CP-R26": "Keep the recorded source GLM decisions, source ratio rules, paired sensitivity and corrected-power diagnostic fields separate. The original native killing criterion permits either direction of return difference.",
        "CP-R17_CP_F5": "The fixed-panel summary retains clean failures and clean-passing support. Value sign is a separate generic diagnostic. Component activation is reported separately for each controller profile.",
        "scope": "Original saved publication numbers and figures are regenerated. These later final-review qualifications accompany them; final combined Supplementary Material 2/manuscript selection remains pending."}
    (output / "publication_qualifications.json").write_text(json.dumps(qualifications, indent=2) + "\n")
    return figures


def value(cell):
    if cell == "":
        return None
    try:
        return json.loads(cell)
    except (ValueError, TypeError):
        return cell


def equal(a, b):
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, abs_tol=1e-10, rel_tol=1e-10)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    return a == b


def csv_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def compare(expected, actual):
    from itertools import zip_longest
    differences, count = [], 0
    for i, (left, right) in enumerate(zip_longest(csv_rows(expected), csv_rows(actual))):
        count += 1
        if left is None or right is None:
            differences.append({"row": i, "field": "row_count"})
            continue
        for key in left.keys() | right.keys():
            if not equal(value(left.get(key, "")), value(right.get(key, ""))):
                differences.append({"row": i, "field": key, "saved": left.get(key), "calculated": right.get(key)})
    return {"file": str(actual), "rows": count, "byte_equal": sha(expected) == sha(actual), "mismatches": differences}


def build(data_dir, output_dir, reference_dir=None, final_review_dir=None, support_dir=None):
    data = Path(data_dir).resolve()
    output = Path(output_dir).resolve()
    support = Path(support_dir).resolve() if support_dir else Path(__file__).resolve().parent
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use an absent or empty output directory")
    if any(output == p or output in p.parents or p in output.parents for p in (data, support)):
        raise ValueError("Output overlaps saved inputs")
    for name, expected in json.loads((support / "identity.json").read_text()).items():
        if sha(support / name) != expected:
            raise ValueError("Original source or export receipt changed: " + name)
    receipt = json.loads((support / "export_receipt.json").read_text())
    store = Store(data / "inputs")
    output.mkdir(parents=True, exist_ok=True)
    common, native, fault = [output / "machine_readable" / name for name in ("common", "native", "fault")]
    for path in (common, native, fault):
        path.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cartpole_csv_") as temporary, modules(support / "source") as mod:
        evidence = Path(temporary)
        materialize(store, receipt, support, evidence)
        a, n, f, inspector = (mod[k] for k in ("cartpole_adapter", "cartpole_native", "cartpole_faults", "final_review_matched_inspector"))
        summary = store.get("export_summary")
        values = {"evidence": evidence, "output": common, "summary": summary,
                  **{key: store.get("common/" + key) for key in ("jobs", "curves", "types", "inventories")}}
        values["row_count"] = sum(row["rows"] for row in values["inventories"])
        common_ns = execute(a, common_suffix(a), values)
        print("Recalculated common run summaries and original statistical families.", flush=True)
        metadata = evidence / "metadata"
        inputs = metadata / "metadata/inputs"
        plan = json.loads((inputs / "workload_plan.json").read_text())
        raw = store.get("native/raw_records")
        records = [n.normalized_record(row["framework"], row["identity"], row["raw"], row["source"], row["pointer"], row["scope"])
                   for row in raw]
        native_values = {"evidence_root": evidence, "output": native, "metadata": metadata, "inputs": inputs,
                         "plan": plan, "planned": {row["job_id"]: row for row in plan["jobs"]}, "summary": summary,
                         "preparation": json.loads((metadata / "PREPARATION_SUMMARY.json").read_text()),
                         "source_root": inputs / "parallel_runner/source" / plan["source_code_id"] / "cartpole_revision",
                         "records": records,
                         **{key: store.get("native/" + key) for key in ("job_rows", "checks", "dlbt_goals", "diagnostics")}}
        native_ns = execute(n, native_split(n)[1], native_values, quiet=True)
        print("Recalculated native outcomes and saved statistical checks.", flush=True)
        common_runs, validations, controls, physical = compact_inputs(data, store, f, inspector, output / "input_overlap")
        annotation_groups = defaultdict(Counter)
        for row in store.get("fault/annotation_groups"):
            annotation_groups[tuple(row["key"])] = Counter(row["counts"])
        fault_values = {"root": evidence, "out": fault, "export": summary, "common_runs": common_runs,
                        "validations": validations, "controls": controls, "confirmations": [],
                        "seen_rows": values["row_count"], "annotation_groups": annotation_groups,
                        **{key: store.get("fault/" + key) for key in ("activation", "receipts")}}
        fault_ns = execute(f, fault_split(f)[1], fault_values)
        print("Recalculated the fixed-input panel and final-review physical overlap.", flush=True)
        figures = publication(mod["cartpole_report"], common, native, fault, output)
    comparisons, figure_checks = [], []
    if reference_dir:
        reference = Path(reference_dir)
        for folder in ("machine_readable/common", "machine_readable/native", "machine_readable/fault", "tables"):
            for path in sorted((output / folder).iterdir()):
                if path.name.endswith((".csv", ".csv.gz")):
                    comparisons.append(compare(reference / folder / path.name, path))
        definitions = json.loads((reference / "figures/figure_inventory.json").read_text())
        generated = json.loads((output / "figures/figure_inventory.json").read_text())
        for old, new in zip(definitions, generated, strict=True):
            name = new["id"]
            figure_checks.append({"figure": name, "definition_equal": old == new,
                                  "png_byte_equal": sha(reference / "figures" / (name + ".png")) == sha(output / "figures" / (name + ".png"))})
    if final_review_dir:
        comparisons.append(compare(Path(final_review_dir) / "audit/independent_physical_input_overlap.csv",
                                   output / "input_overlap/independent_physical_input_overlap.csv"))
    mismatches = sum(len(row["mismatches"]) for row in comparisons)
    native_mismatches = sum(row["status"] != "match" for row in native_ns["arithmetic_checks"])
    figure_definition_mismatches = sum(not row["definition_equal"] for row in figure_checks)
    png_byte_differences = sum(not row["png_byte_equal"] for row in figure_checks)
    validation = {"status": "mismatch" if mismatches or native_mismatches or figure_definition_mismatches else
                  "matched_numeric_outputs_image_bytes_differ" if png_byte_differences else
                  "matched_saved_outputs" if reference_dir else "generated_not_target_compared",
                  "csv_comparisons": comparisons, "scientific_field_mismatches": mismatches,
                  "native_calculation_checks": len(native_ns["arithmetic_checks"]),
                  "native_calculation_mismatches": native_mismatches, "figure_checks": figure_checks,
                  "figure_definition_mismatches": figure_definition_mismatches,
                  "png_byte_differences": png_byte_differences,
                  "saved_per_job_measurements": len(values["jobs"]),
                  "retained_common_input_records_rechecked": physical["rows"],
                  "retained_panel_records_rechecked": len(store.get("panel_records")),
                  "current_physical_overlap_comparisons": physical["overlap_comparisons"],
                  "source_row_audit_at_export": {"units": receipt["original_unit_hashes_and_heads_checked"],
                                                "records": receipt["original_records_checked"]},
                  "replay_scope": "Recalculate original reductions from saved per-job measurements and native records; recheck retained common physical inputs and panel outcomes. Full review ZIP/row audit occurred at CSV export. Omitted full trajectories and RNG states are not replayed.",
                  "latest_generated_matched_audit": "separate halted audit; verified rates remain unavailable",
                  "new_experiments": False, "original_scientific_sources_modified": False,
                  "publication_selection": "Current Cartpole contribution only; final combined supplements/manuscript pending."}
    (output / "validation.json").write_text(json.dumps(validation, indent=2, ensure_ascii=False) + "\n")
    if validation["status"] == "mismatch":
        raise ValueError("Saved target mismatch; see validation.json")
    return validation


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--reference-dir")
    parser.add_argument("--final-review-dir")
    parser.add_argument("--support-dir")
    result = build(**vars(parser.parse_args()))
    print(json.dumps({key: value for key, value in result.items() if key != "csv_comparisons"}, indent=2))
