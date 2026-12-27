"""Regenerate the saved Taxi publication tables and figures from CSV inputs."""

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
import shutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@contextmanager
def reporting_modules(source):
    names = ("evidence", "build_tables", "generate_figures", "drive_reporting", "drive_provenance",
             "statistics_audit")
    previous = {name: sys.modules.get(name) for name in names}
    try:
        yield {name: load_module(name, source / (name + ".py")) for name in names}
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def copy_to(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def original_reduction(module, function, start_name, node_count=None, **inputs):
    """Execute only the original reduction after its unavailable raw-record pass."""
    tree = ast.parse(Path(module.__file__).read_text())
    body = next(node.body for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == function)
    start = next(i for i, node in enumerate(body)
                 if isinstance(node, ast.Assign) and any(
                     isinstance(target, ast.Name) and target.id == start_name
                     for target in node.targets))
    if not isinstance(body[-1], ast.Return):
        raise ValueError("The recorded reporting function structure has changed")
    statements = body[start:start + node_count] if node_count else body[start:-1]
    block = ast.Module(body=statements, type_ignores=[])
    namespace = dict(vars(module), **inputs)
    exec(compile(block, module.__file__, "exec"), namespace)
    return namespace


def normalize(value):
    if isinstance(value, np.ndarray):
        return normalize(value.tolist())
    if isinstance(value, np.generic):
        return normalize(value.item())
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {key: normalize(item) for key, item in value.items() if key != "source_sha256"}
    if isinstance(value, (list, tuple)):
        return [normalize(item) for item in value]
    return value


def compare_csv(expected, actual, aggregation):
    with expected.open(newline="", encoding="utf-8") as stream:
        before = list(csv.reader(stream))
    with actual.open(newline="", encoding="utf-8") as stream:
        after = list(csv.reader(stream))
    same_shape = len(before) == len(after) and all(len(a) == len(b) for a, b in zip(before, after))
    mismatches = []
    if not same_shape:
        mismatches.append({"row": None, "column": "shape", "saved": len(before), "calculated": len(after)})
    else:
        for i, (a, b) in enumerate(zip(before, after)):
            for j, (left, right) in enumerate(zip(a, b)):
                if left != right and not aggregation.equal(aggregation.value(left), aggregation.value(right)):
                    mismatches.append({"row": i, "column": j, "saved": left, "calculated": right})
    return {"file": actual.name, "status": "match" if not mismatches else "mismatch",
            "rows": max(0, len(after) - 1), "byte_equal": sha256(expected) == sha256(actual),
            "mismatches": mismatches}


def build(data_dir, source_dir, statistics_dir, aggregation_path, output_dir,
          reference_dir=None, support_dir=None):
    data_dir, source_dir, statistics_dir, aggregation_path, output_dir = (
        Path(path).resolve() for path in
        (data_dir, source_dir, statistics_dir, aggregation_path, output_dir))
    support_dir = Path(support_dir).resolve() if support_dir else Path(__file__).parent
    reference_dir = Path(reference_dir).resolve() if reference_dir else None
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Use an empty output directory")
    for source in (data_dir, source_dir, statistics_dir, support_dir / "source", support_dir / "metadata"):
        if output_dir == source or output_dir in source.parents:
            raise ValueError("Output must not contain or replace source inputs")
    metadata = support_dir / "metadata"
    identity = json.loads((metadata / "identity.json").read_text())
    for relative, expected in identity["files"].items():
        if sha256(support_dir / relative) != expected:
            raise ValueError(f"Reporting source/metadata changed: {relative}")
    for name, expected in identity["recorded_reporting_code_sha256"].items():
        if sha256(support_dir / "source" / name) != expected:
            raise ValueError(f"Reporting code differs from the saved publication manifest: {name}")
    layout = json.loads((metadata / "input_layout.json").read_text())
    input_hashes = {row["name"]: sha256(data_dir / row["name"]) for row in layout}
    for row in layout:
        if input_hashes[row["name"]] != row["sha256"]:
            raise ValueError(f"Saved Taxi input differs from the selected export: {row['name']}")
    output_dir.mkdir(parents=True, exist_ok=True)
    aggregation = load_module("taxi_csv_aggregation", aggregation_path)
    manifest = data_dir / "provenance/campaign_manifest.json"
    config_path = data_dir / "provenance/study_config.json"
    config = json.loads(config_path.read_text())
    recalculated = output_dir / "analysis"
    inference = aggregation.recalculate(data_dir, source_dir, recalculated, config_path, manifest)
    if inference["status"] != "match":
        raise ValueError("Recalculated study statistics differ from the saved tables")

    reduced = output_dir / "reporting_measurements"
    reduced.mkdir()
    checks = []
    with reporting_modules(support_dir / "source") as modules:
        reporting = modules["drive_reporting"]
        runs = reporting.load_runs(data_dir)
        ttf_status = reporting.ttf(reduced, runs, config["frameworks"])
        cost_status = reporting.costs(data_dir, reduced, config["frameworks"])
        original_reduction(reporting, "episodes", "aggregate", output=reduced,
                           summaries=aggregation.read_csv(data_dir / "drive_episode_run_summary.csv"))
        original_reduction(reporting, "matched", "grouped", output=reduced,
                           records=aggregation.read_csv(data_dir / "drive_matched_run_summary.csv"))
        provenance = modules["drive_provenance"]
        observability = original_reduction(provenance, "run", "aggregate", node_count=2,
            fault_rows=aggregation.read_csv(data_dir / "fault_observability_by_block.csv"),
            summary={"training_blocks_expected": config["repetitions"]})
        provenance._write_csv(reduced / "fault_observability_summary.csv", observability["aggregate"],
                              ["condition", "blocks_expected", "blocks_unresolved"])
        for path in sorted(reduced.glob("*.csv")):
            check = compare_csv(data_dir / path.name, path, aggregation)
            checks.append(dict(check, kind="reporting_reduction"))
            if check["status"] != "match":
                raise ValueError(f"Reporting reduction differs: {path.name}")

        with TemporaryDirectory(prefix="taxi_reporting_") as temporary:
            root = Path(temporary) / "mbrl_replication"
            temporary_config = root / "configurations/dynaq_taxi"
            shutil.copytree(metadata / "configuration", temporary_config)
            copy_to(metadata / "study_registry.json", root / "study_registry.json")
            for name in ("campaign_manifest.json", "study_config.json"):
                copy_to(data_dir / "provenance" / name,
                        temporary_config / "inputs/revised/provenance" / name)
            copy_to(source_dir / "train_dynaq.py", temporary_config / "source/campaign/train_dynaq.py")
            for row in layout:
                source = (recalculated / row["name"] if (recalculated / row["name"]).is_file() else
                          reduced / row["name"] if (reduced / row["name"]).is_file() else data_dir / row["name"])
                copy_to(source, temporary_config / row["relative"])
            fresh_statistics = output_dir / "statistics_audit"
            statistics_summary = modules["statistics_audit"].audit_directory(SimpleNamespace(
                evidence=temporary_config / "inputs/revised", original_evidence=data_dir,
                output=fresh_statistics, skip_bootstrap=False))
            statistics = temporary_config / "inputs/validation/statistics/recalculated"
            for name in ("statistics_audit_summary.json", "statistics_native_inference_summary.csv"):
                copy_to(fresh_statistics / name, statistics / name)
            tables = modules["build_tables"].build_tables(temporary_config, output_dir / "tables")
            figures = modules["generate_figures"].build_figures(temporary_config, output_dir / "figures")
            definitions = normalize(modules["generate_figures"].prepare_figures(temporary_config))
            definition_status = "not_compared"
            if reference_dir:
                saved_definitions = normalize(modules["generate_figures"].prepare_figures(reference_dir.parent.parent))
                definition_status = "match" if aggregation.equal(saved_definitions, definitions) else "mismatch"
                for table in tables:
                    name = table["id"] + ".csv"
                    checks.append(dict(compare_csv(reference_dir / "tables" / name,
                                                   output_dir / "tables" / name, aggregation), kind="publication_table"))
                for path in sorted((output_dir / "figures").glob("*.csv")):
                    checks.append(dict(compare_csv(reference_dir / "figures" / path.name, path, aggregation),
                                       kind="figure_data"))
            (output_dir / "figure_definitions.json").write_text(json.dumps(definitions, ensure_ascii=False, indent=2, allow_nan=False) + "\n")

    unchanged = all(sha256(data_dir / name) == digest for name, digest in input_hashes.items())
    if not unchanged:
        raise RuntimeError("A saved input changed during reporting")
    image_checks = []
    if reference_dir:
        for suffix in ("*.pdf", "*.png"):
            for path in sorted((output_dir / "figures").glob(suffix)):
                image_checks.append({"file": path.name, "byte_equal": sha256(path) == sha256(reference_dir / "figures" / path.name)})
    validation = {
        "status": "match" if reference_dir and definition_status == "match" and all(
            row["status"] == "match" for row in checks) else "review_required" if reference_dir else "generated_not_target_compared",
        "target": identity["target"], "publication_tables": len(tables), "figures": len(figures),
        "figure_definitions": definition_status, "checks": checks, "pdf_png_checks": image_checks,
        "inference": inference["status"], "ttf": ttf_status, "costs": cost_status,
        "saved_inputs_unchanged": unchanged, "input_sha256": input_hashes,
        "reporting_code_byte_identity": True, "experiments_executed": False,
        "statistics_summary_source": "Fresh unchanged statistics_audit.py on recalculated CSV tables",
        "statistics_audit_receipt": "statistics_audit/statistics_audit_summary.json",
        "statistics_raw_chronology_audited": statistics_summary["raw_chronology_audited_by_this_module"],
        "historical_statistics_summary_used_for_calculation": False,
        "raw_episode_or_matched_reference_reverified": False,
        "limits": [
            "Symptom and matched reductions use saved per-run summaries; the full raw passes were not repeated.",
            "Fault-observability counts use saved per-block evidence; underlying source/model/census receipts were not rerun.",
            "Native decision coverage and model/reference receipts retain their saved audit scope.",
            "Missing historical timers, full raw indexes and native reference validity are not reconstructed.",
            "Targets are the saved Taxi publication outputs; final supplement/manuscript selection is pending.",
        ],
    }
    (output_dir / "validation.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "source-dir", "statistics-dir", "aggregation-path", "output-dir"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--support-dir", type=Path)
    result = build(**vars(parser.parse_args()))
    print(json.dumps({key: result[key] for key in ("status", "publication_tables", "figures", "figure_definitions")}, indent=2))
    return 1 if result["status"] == "review_required" else 0


if __name__ == "__main__":
    raise SystemExit(main())
