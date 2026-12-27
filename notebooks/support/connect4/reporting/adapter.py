"""Regenerate saved Connect4 tables and figures from verified CSV inputs."""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from contextlib import contextmanager
import csv
import importlib
import json
import math
from pathlib import Path
import sys
import types

from csv_io import ArchiveView, Store, canonical, digest, sha
import csv_transport
from baseline_reductions import rebuild as rebuild_baseline
from presentation import figure_builder, refresh as refresh_presentation


@contextmanager
def original_modules(source):
    names = [path.stem for path in source.glob("*.py")]
    prior = {name: sys.modules.pop(name, None) for name in names}
    sys.path.insert(0, str(source))
    try:
        yield {name: importlib.import_module(name) for name in
               ("runner", "amendments", "saved_observations", "saved_oracle", "analysis_closure")}
    finally:
        sys.path.remove(str(source))
        for name, value in prior.items():
            sys.modules.pop(name, None)
            if value is not None:
                sys.modules[name] = value


def io_view(function, **bindings):
    """Reuse the exact function bytecode with only its input reader replaced."""
    result = types.FunctionType(function.__code__, {**function.__globals__, **bindings},
                                function.__name__, function.__defaults__, function.__closure__)
    result.__kwdefaults__ = function.__kwdefaults__
    return result


def read_archive_documents(store, receipt, counterfactual_dir):
    events, costs, pairs = defaultdict(list), defaultdict(list), defaultdict(list)
    summaries = {row["job_id"]: row for row in store.get("starla_job_summaries")}
    diagnostics = {row["job_id"]: row for row in store.get("starla_diagnostics")}
    jobs = {(row["condition"], row["tester_rep"]): job for job, row in summaries.items()}
    for row in csv_transport.read(store.directory / "starla_events"):
        events[row["job_id"]].append(row["record"])
    for row in csv_transport.read(store.directory / "starla_cost_segments"):
        costs[row["job_id"]].append(row["record"])
    for row in csv_transport.read(counterfactual_dir):
        record = row["record"]
        if record.get("framework") == "STARLA":
            job = jobs[(record["condition"], int(record["tester_rep"]))]
            pairs[job].append(record)
    for rows in pairs.values():
        rows.sort(key=lambda row: row["event_index"])
    result = {}
    for kind, archive in receipt["archives"].items():
        documents = {}
        for name, entry in archive["members"].items():
            mode = entry["mode"]
            if mode == "object":
                value = store.get(entry["object"])
            elif mode == "native":
                job = entry["job_id"]
                value = {"events": events[job], "cost_segments": costs[job]}
            elif mode == "summary":
                value = summaries[entry["job_id"]]
            elif mode == "diagnostics":
                job = entry["job_id"]
                value = {**diagnostics[job], "counterfactuals": pairs[job]}
            else:
                raise ValueError("Unknown saved CSV view")
            if digest(value) != entry["retained_canonical_sha256"]:
                raise ValueError("CSV archive view differs from verified source: " + name)
            documents[name] = value
        result[kind] = documents
    return result


def write_original_outputs(module, **inputs):
    """Run the original table/figure-writing statements, stopping before prose PDFs."""
    tree = ast.parse(Path(module.__file__).read_text())
    body = next(node.body for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == "build_revision")
    start = next(i for i, node in enumerate(body)
                 if isinstance(node, ast.For) and isinstance(node.target, ast.Name)
                 and node.target.id == "table" and isinstance(node.iter, ast.Name)
                 and node.iter.id == "tables")
    end = next(i for i, node in enumerate(body)
               if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name)
                                                      and target.id == "figures" for target in node.targets))
    block = ast.Module(body=body[start:end + 1], type_ignores=[])
    namespace = {**vars(module), **inputs}
    exec(compile(block, module.__file__, "exec"), namespace)
    return namespace["figures"]


def cell(value):
    if value == "":
        return None
    try:
        return json.loads(value)
    except (ValueError, TypeError):
        return value


def equal(left, right):
    if type(left) is bool or type(right) is bool:
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-10)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(equal(left[k], right[k]) for k in left)
    return left == right


def compare_csv(expected, actual):
    with expected.open(encoding="utf-8", newline="") as stream:
        old = list(csv.DictReader(stream))
    with actual.open(encoding="utf-8", newline="") as stream:
        new = list(csv.DictReader(stream))
    changes, runtime = [], []
    if len(old) != len(new):
        changes.append({"field": "rows", "saved": len(old), "recalculated": len(new)})
    for index, (a, b) in enumerate(zip(old, new)):
        for key in set(a) | set(b):
            if not equal(cell(a.get(key, "")), cell(b.get(key, ""))):
                item = {"row": index, "field": key, "saved": a.get(key), "recalculated": b.get(key)}
                if actual.name == "S21.csv" and b.get("scope") == "This reporting revision" and key in {"python", "packages"}:
                    runtime.append(item)
                else:
                    changes.append(item)
    return {"file": actual.name, "rows": len(new), "byte_equal": sha(expected) == sha(actual),
            "mismatches": changes, "runtime_metadata_differences": runtime}


def verify_interval_source(support_dir, recorded_sha256):
    support_dir = Path(support_dir)
    source_name = "source/saved_statistics.py"
    supplied = json.loads((support_dir / "distribution_sources.json").read_text())[source_name]
    if recorded_sha256 != supplied["recorded_sha256"]:
        raise ValueError("Recorded Connect4 interval source identity differs")
    actual_sha256 = sha(support_dir / source_name)
    if actual_sha256 != supplied["sha256"]:
        raise ValueError("Connect4 interval source checksum differs")
    return {"recorded_sha256": recorded_sha256, "distribution_sha256": actual_sha256}


def final_matched_intervals(data_dir, output_dir, support_dir):
    data_dir, output_dir, support_dir = Path(data_dir), Path(output_dir), Path(support_dir)
    plan = json.loads((support_dir.parents[1] / 'replication/final_additional_interval_protocol.json').read_text())['R107_five_frameworks']
    path = data_dir / 'reporting/audit/matched_run_audit.csv'
    if sha(path) != plan['input_sha256']:
        raise ValueError('Original Connect4 matched input changed')
    source_authentication = verify_interval_source(support_dir, plan['source_sha256'])
    with original_modules(support_dir / 'source'):
        statistics = importlib.import_module('saved_statistics')
        if statistics.BOOTSTRAP_RESAMPLES != plan['draws']:
            raise ValueError('Original Connect4 bootstrap count changed')
        with path.open(newline='') as stream:
            inputs = list(csv.DictReader(stream))
        rows = []
        for framework in plan['frameworks']:
            for condition in plan['conditions']:
                group = [r for r in inputs if r['framework'] == framework and r['condition'] == condition]
                if [int(r['tester_rep']) for r in group] != list(range(1,11)):
                    raise ValueError('Missing or reordered Connect4 matched repetitions')
                denominators = [int(r['valid_pairs']) for r in group]
                new = [int(r['induced_failures']) for r in group]
                if any(d <= 0 or not 0 <= n <= d or int(r['unresolved_cases']) for r,n,d in zip(group,new,denominators)):
                    raise ValueError('Unresolved or invalid Connect4 matched outcomes')
                rates = [n/d for n,d in zip(new,denominators)]
                estimate = statistics._bootstrap_mean(rates, plan['seed'])
                rows.append({'framework': framework, 'condition': condition, 'runs': len(group),
                             'matched_pairs': sum(denominators), 'new_failures': sum(new),
                             'existing_failures': sum(int(r['inherited_failures']) for r in group),
                             'new_failure_percent': 100*sum(new)/sum(denominators),
                             'mean_new_fr_percent': 100*sum(rates)/len(rates),
                             'ci_low_percent': 100*estimate['lower'], 'ci_high_percent': 100*estimate['upper'],
                             'ci_status': 'recomputed_documented_five_framework_scope'})
    folder = output_dir / 'tables/final';folder.mkdir(parents=True,exist_ok=True)
    with (folder/'R107_five_frameworks.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    receipt = {'status': 'recomputed_documented_five_framework_scope', 'table': 'R107',
               'interval_pairs': len(rows), 'unavailable_supported_interval_pairs': 0,
               'seed': plan['seed'], 'bootstrap_draws': plan['draws'],
               'source_authentication': source_authentication,
               'historical_final_caller_retrieved': False, 'publication_endpoints_used_as_calculated_outputs': False,
               'unresolved_scope': 'All three STARLA additional intervals remain unresolved.', 'full_R107_reproduction': False}
    (output_dir/'final_intervals_validation.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return rows, receipt


def build(data_dir, output_dir, counterfactual_dir=None, reference_dir=None, support_dir=None):
    data_dir, output_dir = Path(data_dir).resolve(), Path(output_dir).resolve()
    support_dir = Path(support_dir).resolve() if support_dir else Path(__file__).resolve().parent
    counterfactual_dir = (Path(counterfactual_dir).resolve() if counterfactual_dir
                          else data_dir / "s85/recorded_counterfactuals")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Use an absent or empty output directory")
    for input_path in (data_dir, support_dir, counterfactual_dir):
        if output_dir == input_path or output_dir in input_path.parents or input_path in output_dir.parents:
            raise ValueError("Output overlaps input files")
    for relative, expected in json.loads((support_dir / "identity.json").read_text()).items():
        if sha(support_dir / relative) != expected:
            raise ValueError("Saved reporting source or metadata changed: " + relative)
    receipt = json.loads((support_dir / "metadata/csv_export_receipt.json").read_text())
    store = Store(data_dir / "reporting")
    base = {key: store.get("base/" + key) for key in receipt["base_keys"]}
    tables = [store.get("base_tables/" + key) for key in receipt["table_ids"]]
    base["source_tables"] = tables
    base, tables, baseline_check = rebuild_baseline(data_dir, support_dir, output_dir, base, tables, equal)
    receipts = {key: store.get("receipts/" + key) for key in receipt["receipt_keys"]}
    values = {str(path.relative_to(support_dir / "metadata/base")): path.read_bytes()
              for path in (support_dir / "metadata/base").rglob("*") if path.is_file()}
    values.update({str(path.relative_to(store.directory)): path.read_bytes()
                   for path in (store.directory / "audit").glob("*.csv")})
    documents = read_archive_documents(store, receipt, counterfactual_dir)

    def archive_factory(path, kind):
        return ArchiveView(kind, documents[kind], receipt["archives"][kind])

    with original_modules(support_dir / "source") as modules:
        amendments = io_view(modules["amendments"].load_amendments, _Archive=archive_factory)(
            "starla", "native_closure", "muprl")
        review = io_view(modules["saved_observations"]._load_review, _Archive=archive_factory)("starla")
        payload = {key: store.get("observations/payload/" + key) for key in receipt["observation_payload_keys"]}
        observations = modules["saved_observations"]._validate_payload(
            payload, store.get("observations/manifest"), review)
        modules["saved_observations"].assert_verified_observations(observations)
        if observations["verification_summary"] != receipt["observation_verification"]:
            raise ValueError("Recalculated observation checks differ from verified export")
        data, tables = modules["runner"].revise_data(base, tables, amendments, receipts)
        oracle = io_view(modules["saved_oracle"].compute_oracle_sensitivity, _Archive=archive_factory)
        closure = io_view(modules["analysis_closure"].complete_saved_analysis,
                          compute_oracle_sensitivity=oracle)(data, tables, amendments, values, "starla", observations=observations)
        checks = modules["runner"].validate_revision(base, data, tables, amendments)
        presentation_check = refresh_presentation(data, tables, base, amendments, closure, observations, store, modules)
        output_dir.mkdir(parents=True, exist_ok=True)
        for folder in ("tables", "figures", "audit"):
            (output_dir / folder).mkdir(exist_ok=True)
        figures = write_original_outputs(modules["runner"], out=output_dir, data=data, tables=tables,
                                         amendments=amendments, closure=closure, checks=checks,
                                         build_figures=figure_builder(modules["runner"].build_figures, data, io_view))
    comparisons, definitions, images = [], [], []
    if reference_dir:
        reference_dir = Path(reference_dir)
        for folder in ("tables", "figures"):
            for path in sorted((output_dir / folder).glob("*.csv")):
                comparisons.append(compare_csv(reference_dir / folder / path.name, path))
        saved_figures = json.loads((reference_dir / "figures/figure_manifest.json").read_text())
        if isinstance(saved_figures, dict):
            saved_figures = saved_figures["figures"]
        for old, new in zip(saved_figures, figures, strict=True):
            strip = lambda row: {k: v for k, v in row.items() if k not in {"outputs", "data_sha256"}}
            definitions.append({"figure": new["stem"], "match": equal(strip(old), strip(new))})
            images.append({"figure": new["stem"], "png_byte_equal":
                           sha(reference_dir / "figures" / (new["stem"] + ".png")) ==
                           sha(output_dir / "figures" / (new["stem"] + ".png"))})
    mismatches = sum(len(row["mismatches"]) for row in comparisons)
    validation = {"status": ("mismatch" if mismatches or any(not row["match"] for row in definitions)
                             else "matched_saved_reporting_outputs" if reference_dir else "generated_not_target_compared"),
                  "current_runs": len(closure["statistics"]["runs"]),
                  "planned_contrasts": len(closure["statistics"]["pairwise"]),
                  "valid_contrasts": sum(row["pvalue"] is not None for row in closure["statistics"]["pairwise"]),
                  "oracle_run_rule_rows": len(closure["oracle"]["run_rows"]),
                  "csv_comparisons": comparisons, "scientific_field_mismatches": mismatches,
                  "figure_definitions": definitions, "figure_images": images,
                  "new_experiments": False, "full_raw_revalidation": False,
                  "baseline_reductions": baseline_check, "presentation": presentation_check,
                  "scope": "Descriptive and statistical outputs use saved CSV measurements. This receipt records calculation checks and, when reference outputs are supplied, scientific-field and figure comparisons. Underlying raw indexes are outside this validation. Interval scopes and comparison differences are recorded separately.",
                  "limitations": ["Results concern the recorded method versions and observation cohorts.",
                                  "Native inconclusive, unsupported and unmeasured outcomes remain distinct from observed zero.",
                                  f"All {sum(row['endpoint'] == 'wall_seconds' for row in closure['statistics']['pairwise'])} elapsed-time contrasts are unavailable under the timing eligibility gate.",
                                  "CUSUM/MDPMorph source fidelity is documented in its source audit."]}
    _, validation["final_interval_additions"] = final_matched_intervals(data_dir, output_dir, support_dir)
    (output_dir / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    if validation["status"] == "mismatch":
        raise ValueError("Saved-target mismatch; see validation.json")
    return validation


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--counterfactual-dir")
    parser.add_argument("--reference-dir")
    parser.add_argument("--support-dir")
    args = parser.parse_args()
    result = build(**vars(args))
    print(json.dumps({key: value for key, value in result.items()
                      if key not in {"csv_comparisons", "figure_definitions", "figure_images"}}, indent=2))
