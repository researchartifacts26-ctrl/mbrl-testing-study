"""Run the retained baseline reducers on compact saved CSV measurements."""

from __future__ import annotations

import ast
from contextlib import contextmanager
import copy
import importlib
import json
from pathlib import Path
import sys

import pandas as pd

from csv_io import sha


@contextmanager
def original_modules(directory):
    names = ("evidence_audit", "tables")
    prior = {name: sys.modules.pop(name, None) for name in names}
    sys.path.insert(0, str(directory))
    try:
        yield {name: importlib.import_module(name) for name in names}
    finally:
        sys.path.remove(str(directory))
        for name, value in prior.items():
            sys.modules.pop(name, None)
            if value is not None:
                sys.modules[name] = value


def original_statements(module, function, first, stop, namespace):
    tree = ast.parse(Path(module.__file__).read_text())
    body = next(node.body for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == function)

    def starts(node, name):
        return isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets)

    begin = next(i for i, node in enumerate(body) if starts(node, first))
    end = (next(i for i, node in enumerate(body) if i > begin and starts(node, stop))
           if stop else next(i for i, node in enumerate(body) if isinstance(node, ast.Return)))
    block = ast.Module(body=body[begin:end], type_ignores=[])
    exec(compile(block, module.__file__, "exec"), namespace)


def rebuild(data_dir, support_dir, output_dir, base, tables, equal):
    """Reuse original calculation statements; replace only their input/output paths."""
    plan = json.loads((support_dir / "metadata/baseline_reductions.json").read_text())
    for relative, record in plan["inputs"].items():
        path = data_dir / relative
        if path.stat().st_size != record["bytes"] or sha(path) != record["sha256"]:
            raise ValueError("Original CSV measurement changed: " + relative)
    out = output_dir / "audit/baseline_reductions"
    out.mkdir(parents=True, exist_ok=True)
    base, tables = copy.deepcopy(base), copy.deepcopy(tables)
    table_map = {table["id"]: table for table in tables}
    checks = []

    def checked(name, value, saved):
        if not equal(value, saved):
            raise ValueError("Baseline reduction differs from retained audit: " + name)
        checks.append(name)
        return value

    with original_modules(support_dir / "baseline_source") as modules:
        audit, formatter = modules["evidence_audit"], modules["tables"]

        def add(tid, columns, rows, note, **options):
            value = audit.clean_json(rows.to_dict("records") if isinstance(rows, pd.DataFrame) else rows)
            table = table_map[tid]
            checked(tid, value, table["rows"])
            table["rows"] = value
            table["display_rows"] = audit.clean_json(options.get("display_rows", value))
            return table

        inp, au = data_dir / "original_export", data_dir / "reporting/audit"
        namespace = {**vars(audit), "input_dir": inp, "out": out}
        original_statements(audit, "audit_faults", "panel", None, namespace)
        panel = pd.DataFrame(namespace["panel_rows"])
        base["panel"] = checked("panel", audit.clean_json(namespace["panel_rows"]), base["panel"])
        base["opponents"] = checked("opponents", audit.clean_json(namespace["opp_rows"]), base["opponents"])
        roles = audit.audit_native_outcomes(inp, out)
        base["native_roles"] = checked("native_roles", audit.clean_json(roles.to_dict("records")), base["native_roles"])
        r = pd.read_csv(au / "audit_run_metrics.csv")
        complete = r[r.complete & r.valid_allocated_cap_completion.fillna(False)
                     & (r.common_eligible_executions > 0)]
        native = pd.read_csv(au / "native_operational_agreement.csv")
        for column in native:
            if native[column].dtype == object:
                native[column] = native[column].map(
                    lambda value: json.loads(value) if isinstance(value, str) and value.startswith(("{", "[")) else value)
        namespace = {**vars(formatter), "inp": inp, "au": au,
                     "pr": support_dir / "metadata/base/protocol", "out": out, "add": add,
                     "r": r, "complete": complete, "roles": roles, "panel": panel,
                     "ttf": pd.read_csv(au / "audit_ttf.csv"),
                     "prefixes": pd.read_csv(au / "audit_prefixes.csv"),
                     "native": native, "native_status": pd.read_csv(au / "native_status_counts.csv"),
                     "matched": pd.read_csv(au / "matched_run_audit.csv"),
                     "costs": pd.read_csv(au / "cost_scope_audit.csv"),
                     "aggregates": audit.frame(inp, "run_aggregates"),
                     "fmap": {row["framework"]: row for row in base["fidelity"]},
                     "receipt": base["receipt"], "numeric": base["numeric"]}
        for first, stop in [("ncomplete", "ctrl"), ("t3", "rules"), ("s2", "md"),
                            ("mrdf", "gm"), ("ts", "mu")]:
            original_statements(formatter, "make_tables", first, stop, namespace)
        for key, variable in [("common", "common"), ("matched_summary", "ms"),
                              ("native_summary", "s5"), ("symptoms", "symptoms"),
                              ("ttf_summary", "ts"), ("timing_coverage", "tc")]:
            base[key] = checked(key, audit.clean_json(namespace[variable]), base[key])
    base["source_tables"] = tables
    receipt = {"status": "matched_retained_baseline", "recalculated_objects": checks,
               "inputs": plan["inputs"], "original_sources": plan["source_members"],
               "scope": plan["scope"], "target_values_used_as_calculation_inputs": False,
               "raw_index_validation_repeated": False,
               "retained_historical_measurements": [
                   "Per-run first-failure, matched-pair and prefix audit measurements",
                   "Per-claim native alarm/reference and per-scope cost measurements",
                   "S9 observed repeatability audit and S10 bounded guidance diagnostics",
                   "Receipt/trace-replay counts, source identities, recorded environments and historical schema inventory"]}
    (out / "validation.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return base, tables, receipt
