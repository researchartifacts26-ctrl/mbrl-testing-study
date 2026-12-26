"""Notebook entry points for the unchanged recorded Connect Four implementation."""
from copy import deepcopy
import argparse
import importlib.util
import json
from pathlib import Path
import sys


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare_subject", "preflight", "frameworks", "analyze", "amendments"])
    parser.add_argument("--settings", type=Path, required=True)
    args = parser.parse_args()
    settings = json.loads(args.settings.read_text())
    package = Path(settings["base_package"])
    sys.path.insert(0, str(package))
    config = json.loads(Path(settings["config"]).read_text())
    if args.stage == "prepare_subject":
        profile = json.loads((package / "config/recovered_connect4_profile.json").read_text())
        helper = module(package / "tools/prepare_recovered_connect4.py", "recorded_subject_preparation")
        receipt = helper.prepare_recovered_model(
            Path(settings["checkpoint"]), Path(config["original_agents_root"]),
            recovery_report_path=package / profile["recovery_report_relative"],
            training_source_path=package / profile["training_source_relative"],
            provenance_path=package / profile["provenance_relative"],
            subject_contract=profile["subject_contract"], evaluation_plan=profile["evaluation_plan"],
            study_id=profile["study_id"], expected_run_name=profile["expected_run_name"])
        if receipt.get("status") not in {"prepared", "reused"}:
            raise RuntimeError(json.dumps(receipt))
        print(json.dumps(receipt, indent=2))
        return
    if args.stage == "amendments":
        # An independent process preserves the amendment's exact source namespace.
        bundle = Path(settings["targeted_bundle"])
        sys.path[0] = str(bundle / "package")
        sys.path.insert(0, str(bundle / "helpers"))
        from workflow import Runner
        runner = Runner(bundle, bundle / "package", config["project_root"],
                        settings["targeted_outputs"], settings["targeted_sha256"],
                        require_gpu=True, max_workers=4)
        runner.establish_baseline()
        runner.stage("muprl_saved_calibration", runner.muprl_audit)
        runner.stage("cusum_saved_trajectory_refit", runner.cusum_audit)
        runner.restore_subject()
        runner.stage("mdpmorph_premise_check", runner.mdpmorph_diagnostic)
        return
    from muzero_study.campaign import run
    config = deepcopy(config)
    if args.stage == "preflight":
        config["mode"] = "preflight"
    elif args.stage == "frameworks":
        config["mode"] = "continue_campaign"
        config["frameworks"] = [name for name in config["frameworks"] if name != "STARLA"]
    else:
        config["mode"] = "analyze_only"
    result = run(config)
    if args.stage == "preflight" and result.get("status") != "restored_verified_interfaces":
        raise RuntimeError(json.dumps(result))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
