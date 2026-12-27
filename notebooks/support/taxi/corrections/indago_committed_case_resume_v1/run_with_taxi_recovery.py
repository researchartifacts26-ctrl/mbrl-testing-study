"""Compose the recorded Taxi GLM correction with committed-case Indago recovery."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


BASE_HASHES = {
    "indago_taxi.py": "4089b87506516438143256d249b4bac3edb1b72218b0e7c3a24e531407d63351",
    "experiment_core.py": "9624ab226d0ed9d9c47c1a6c9f32af233fa4902496c73f23e538cd36913eb6da",
    "search_support.py": "e88ea35216550c3b037db286009a40b1eb6d3b16e6f719ae6388c609abeb1d97",
    "study_io.py": "b60469c9975d2462b10b1b29a846a94b51aef7a3415d67fd34de1a9dd166b182",
    "campaign.py": "77aa5dc84cdff32df2b272813eaf87e3a61530c858fdbbab4c9cdde4400f1364"}
GLM_HASHES = {
    "glm_finite_diagnostics_v1.py": "103bb86315e6ce88a083d1e8bebddf627262333a6dd0dcd580ed2ae8682913b3",
    "run_with_glm_correction.py": "8b840760e50b7fb40dc3397da3eed67fa31af953665bb1375ed048109f6f64b7"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--glm-runner", required=True, type=Path)
    parser.add_argument("command", choices=("check", "run", "analyze", "analysis-only",
                                            "prepare", "train", "conditions", "all"))
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    args, extra = parser.parse_known_args()
    source, project = args.source.resolve(), args.project.resolve()
    glm_runner = args.glm_runner.resolve()
    if sha(glm_runner) != GLM_HASHES["run_with_glm_correction.py"]:
        raise ValueError("The selected GLM runner is not the verified correction")
    for name, expected in BASE_HASHES.items():
        if sha(source / name) != expected:
            raise ValueError(f"Unsupported frozen source; preserve it and report this mismatch: {name}")
    for name, expected in GLM_HASHES.items():
        if sha(glm_runner.parent / name) != expected:
            raise ValueError(f"The required existing GLM correction differs: {name}")
    sys.path.insert(0, str(source))
    sys.path.insert(0, str(glm_runner.parent))
    correction_dir = Path(__file__).resolve().parent
    sys.path.insert(0, str(correction_dir))
    from study_io import digest, freeze_manifest, utc_now, write_json
    import indago_taxi
    import indago_resume_v1
    import campaign
    if Path(indago_resume_v1.__file__).resolve() != correction_dir / "indago_resume_v1.py":
        raise ValueError("Indago recovery module resolved to another directory")

    config = json.loads(args.config.read_text())
    study = config["study_id"]
    if not study.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Unsafe study identifier")
    manifest_path = project / "results/taxi/dynaq" / study / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    definition = manifest["definition"]
    observed = {p.name: sha(p) for p in sorted(source.glob("*.py"))}
    if (digest(definition) != manifest["fingerprint"] or definition["config"] != config
            or observed != definition["sources"]
            or digest(observed) != config["source_fingerprint"]):
        raise ValueError("Frozen campaign source/configuration verification failed")
    if sha(project / "agents/dynaq/taxi/original/dynaq_q.npy") != definition["published_q_file_sha256"]:
        raise ValueError("The preserved published Q-table changed")

    correction = {
        "correction_id": indago_resume_v1.CORRECTION_ID,
        "base_campaign_fingerprint": manifest["fingerprint"],
        "base_source_sha256": BASE_HASHES,
        "required_glm_correction_sha256": GLM_HASHES,
        "source_sha256": {name: sha(correction_dir / name) for name in
                          ("indago_resume_v1.py", "run_with_taxi_recovery.py")},
        "function": "indago_taxi.run_indago",
        "reason": "Committed requests can precede the periodic search cursor; regenerated floating metadata need not match.",
        "compatibility": "Keep committed requests and original Context checks; validate seed/cursor/predictor/history; use original hill climbing only for new cases.",
        "limitations": "Future unexecuted floating-point paths are not promised bitwise identical across numerical runtimes."}
    records = project / "artifacts/errata" / study / indago_resume_v1.CORRECTION_ID
    receipt = freeze_manifest(records / "correction.json", correction)
    audit = {"correction_id": indago_resume_v1.CORRECTION_ID,
             "correction_fingerprint": receipt["fingerprint"],
             "base_campaign_fingerprint": manifest["fingerprint"],
             "source_sha256": correction["source_sha256"]}

    # The existing GLM runner validates its own correction and installs its
    # runtime hook first. Compose ours at its campaign entry, before any Context.
    original_main = campaign.main

    def combined_campaign_main():
        previous_runtime = campaign.runtime_information

        def combined_runtime():
            runtime = previous_runtime()
            errata = list(runtime.get("execution_errata", []))
            if not any(item["correction_id"] == audit["correction_id"] for item in errata):
                errata.append(audit)
            runtime["execution_errata"] = errata
            return runtime

        campaign.runtime_information = combined_runtime
        indago_taxi.run_indago = indago_resume_v1.run_indago
        print("Indago committed-case recovery enabled; frozen source and guards retained.", flush=True)
        return original_main()

    campaign.main = combined_campaign_main
    spec = importlib.util.spec_from_file_location("taxi_existing_glm_correction", glm_runner)
    glm_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(glm_module)
    sys.argv = [str(glm_runner), "--source", str(source), args.command,
                "--project", str(project), "--config", str(args.config), *extra]
    glm_module.main()
    if args.command == "check":
        print("Indago recovery source/configuration verification passed.", flush=True)

    if args.command in {"analyze", "analysis-only", "all"}:
        output = project / "statistical_analysis/taxi" / study
        path = output / "analysis_manifest.json"
        if path.exists():
            report = json.loads(path.read_text())
            errata = list(report.get("execution_errata", []))
            if not any(item["correction_id"] == audit["correction_id"] for item in errata):
                errata.append(audit)
            report["execution_errata"] = errata
            write_json(path, report)
            write_json(output / "analysis_errata.json", {
                "execution_errata": errata, "status": "complete", "finished_at": utc_now()})


if __name__ == "__main__":
    main()
