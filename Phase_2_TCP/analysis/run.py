"""Calculate TCP tables and figures from the saved CSV files."""

from pathlib import Path
import argparse
import hashlib
import json
import platform
import sys

import numpy as np
import pandas as pd
import scipy

if __package__:
    from . import frameworks
    from .statistics import analyse_runs, describe, normalise, mask_unavailable_metrics
    from .figures import plot_phase1, representative_costs
    from .tables import phase1_tables, signal_group_table
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from analysis import frameworks
    from analysis.statistics import analyse_runs, describe, normalise, mask_unavailable_metrics
    from analysis.figures import plot_phase1, representative_costs
    from analysis.tables import phase1_tables, signal_group_table


def input_path(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Input outside the study directory: {relative}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def read_inputs(root, manifest):
    frames, inventory = {}, []
    for item in manifest["datasets"]:
        path = input_path(root, item["path"])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if "sha256" in item and item["sha256"] != digest:
            raise ValueError(f"Input checksum mismatch: {item['path']}")
        data = pd.read_csv(path)
        if item.get("column_map"):
            data = data.rename(columns=item["column_map"])
        key = (item["environment"], item["phase"])
        if key in frames:
            raise ValueError(f"Duplicate input setting: {key}")
        frames[key] = data
        inventory.append({"environment": key[0], "phase": key[1], "path": item["path"],
                          "sha256": digest, "rows": len(data)})
    return frames, inventory


def primary_observations(root, specification, output):
    source_paths = specification["sources"]
    if set(source_paths) != set(frameworks.ENVIRONMENTS):
        raise ValueError("Framework synthesis requires the eight listed configurations.")
    common = frameworks.normalize(pd.read_csv(input_path(root, specification["common_pool"])), "common pool")
    common["environment"] = common.environment.replace({"StochasticWindy": "Windy"})
    common["phase"] = "Phase2"
    if (set(common.environment) != set(frameworks.DYNAQ)
            or set(common.framework) != {"RLMutation"} or len(common) != 320):
        raise ValueError("Expected 320 common-pool mutation observations across four Dyna-Q environments.")
    tables = []
    for environment in frameworks.ENVIRONMENTS:
        source = frameworks.normalize(pd.read_csv(input_path(root, source_paths[environment])), environment)
        source["environment"] = environment
        source["phase"] = "Phase2"
        source["source_file"] = source_paths[environment]
        if environment in frameworks.DYNAQ:
            mutation = common.loc[common.environment.eq(environment)].copy()
            mutation["source_file"] = specification["common_pool"]
            if len(source.loc[source.framework.eq("RLMutation")]) != 80 or len(mutation) != 80:
                raise ValueError(f"{environment}: expected 80 mutation observations.")
            source = pd.concat([source.loc[~source.framework.eq("RLMutation")], mutation], ignore_index=True)
        if set(source.framework) != set(frameworks.FRAMEWORKS):
            raise ValueError(f"{environment}: incomplete framework set.")
        tables.append(source)
    all_metrics = pd.concat(tables, ignore_index=True)
    columns = ["environment", "phase", "framework", "run", "tcp", "apfd", "fr", "n", "n_failures",
               "outcome_hash", "checkpoint_sha256", "source_file"]
    recorded = all_metrics[[c for c in columns if c in all_metrics]].copy()
    recorded["oracle"] = "recorded"
    directory = (root / specification["goal_directory"]).resolve()
    if not directory.is_relative_to(root.resolve()):
        raise ValueError("Goal-state input directory is outside the study directory.")
    data, proof = frameworks.apply_goal_oracle(recorded, directory, None, output)
    data.to_csv(output / "phase2_observations.csv", index=False)
    return data, all_metrics, proof


def run(root=None, output=None, make_figures=True):
    root = Path(root or Path(__file__).resolve().parents[1]).resolve()
    output = Path(output or root / "results" / "analysis").resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "analysis" / "input_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frames, inventory = read_inputs(root, manifest)
    framework_dir = output / "frameworks"
    framework_dir.mkdir(exist_ok=True)
    phase2, recorded_metrics, proof = primary_observations(root, manifest["framework_synthesis"], framework_dir)
    matrix, framework_summary, _ = frameworks.analyse_primary(phase2, framework_dir)
    if make_figures:
        frameworks.plot_results(matrix, framework_summary, framework_dir, show=False)
    all_summaries, all_comparisons = [], []
    for item in manifest["datasets"]:
        environment, phase = item["environment"], item["phase"]
        setting_output = output / environment / phase.lower()
        if phase == "Phase2":
            if environment not in frameworks.ENVIRONMENTS:
                raise ValueError(f"{environment} is outside the primary Phase2 analysis.")
            frame = phase2.loc[phase2.environment.eq(environment)].copy()
            saved = recorded_metrics.loc[recorded_metrics.environment.eq(environment)].copy()
            saved = normalise(saved, environment, phase)
            saved = mask_unavailable_metrics(saved, item.get("unavailable_metrics", {}))
            recorded_summary = describe(saved)
            recorded_summary["oracle"] = "recorded"
            setting_output.mkdir(parents=True, exist_ok=True)
            recorded_summary.to_csv(setting_output / "recorded_metric_summary.csv", index=False)
        else:
            frame = frames[(environment, phase)]
        result = analyse_runs(
            frame, environment=environment, phase=phase, output_dir=setting_output,
            framework=item.get("framework"),
            source_id=item.get("reporting_seed_id", item["source_id"]),
            reporting=item.get("reporting", "paired_signflip"),
            expected_run_ids=item.get("expected_run_ids"),
            expected_methods=item.get("expected_methods", item.get("methods")),
        )
        all_summaries.append(result["summary"])
        all_comparisons.append(result["comparisons"])
    summary = pd.concat(all_summaries, ignore_index=True)
    comparisons = pd.concat(all_comparisons, ignore_index=True)
    costs = representative_costs(summary, comparisons, output)
    phase1_tables(summary, comparisons, output / "tables")
    signal_group_table(summary, comparisons, output / "tables")
    if make_figures:
        plot_phase1(summary, output / "figures")
    summary.to_csv(output / "metric_summary.csv", index=False)
    comparisons.loc[comparisons.reference.eq("FIFO")].to_csv(output / "apfd_vs_fifo.csv", index=False)
    comparisons.loc[comparisons.reference.eq("Random")].to_csv(output / "apfd_vs_random.csv", index=False)
    pd.DataFrame(inventory).to_csv(output / "input_files.csv", index=False)
    settings = {
        "primary_metric": "APFD", "analysis_unit": "matched repetition/pool", "alpha": 0.05,
        "confidence_intervals": "pointwise paired percentile bootstrap, 10000 resamples",
        "framework_configurations": frameworks.ENVIRONMENTS,
        "framework_test": "joint block sign flips with best-method reselection",
        "framework_family_size": 6,
        "goal_oracle_definition": proof["definition"],
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__},
        "input_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    }
    (output / "analysis_settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    return {"summary": summary, "comparisons": comparisons,
            "frameworks": framework_summary, "heatmap": matrix, "costs": costs, "output": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    result = run(args.root, args.output, make_figures=not args.no_figures)
    print(f"Tables and figures: {result['output']}")


if __name__ == "__main__":
    main()
