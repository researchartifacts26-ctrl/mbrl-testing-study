"""Run the frozen Taxi release with one recorded statistical correction."""

import argparse
from pathlib import Path
import sys


CORRECTION_ID = "rlmutation_finite_glm_v1"
SUPPORTED_MUTATION_SHA256 = "910bb46c3335c2e4a88b67eb8c6168c593373b27b1e66e17e667184f9efdf9ef"


def main():
    import json
    import hashlib

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("command", choices=("check", "run", "analyze", "analysis-only",
                                            "prepare", "train", "conditions", "all"))
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    args, extra = parser.parse_known_args()
    source = args.source.resolve()
    project = args.project.resolve()
    configuration = json.loads(args.config.read_text())
    study_id = configuration["study_id"]
    if not study_id.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Unsafe study identifier")
    root = project / "results/taxi/dynaq" / study_id
    manifest = json.loads((root / "manifest.json").read_text())

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def digest(value):
        data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        return hashlib.sha256(data).hexdigest()

    definition = manifest["definition"]
    if digest(definition) != manifest["fingerprint"]:
        raise ValueError("The existing campaign manifest checksum failed")
    if configuration != definition["config"]:
        raise ValueError("The configuration differs from the existing campaign")
    observed = {p.name: sha(p) for p in sorted(source.glob("*.py"))}
    if observed != definition["sources"] or digest(observed) != configuration["source_fingerprint"]:
        raise ValueError("The frozen execution source changed; retain the original source files")
    if observed.get("mutation_taxi.py") != SUPPORTED_MUTATION_SHA256:
        raise ValueError("This correction is for the delivered Taxi v1 mutation implementation")
    qpath = project / "agents/dynaq/taxi/original/dynaq_q.npy"
    if sha(qpath) != definition["published_q_file_sha256"]:
        raise ValueError("The preserved original Q-table changed")

    # The correction is separate from the immutable experiment source. Both
    # identities are retained; no old source hash or journal is rewritten.
    sys.path.insert(0, str(source))
    from study_io import freeze_manifest, utc_now, write_json
    import mutation_taxi
    from glm_finite_diagnostics_v1 import source_gaussian_glm

    correction_source = Path(__file__).resolve().parent
    correction = {
        "correction_id": CORRECTION_ID,
        "base_campaign_fingerprint": manifest["fingerprint"],
        "base_mutation_source_sha256": SUPPORTED_MUTATION_SHA256,
        "function": "mutation_taxi.source_gaussian_glm",
        "source_sha256": {name: sha(correction_source / name) for name in
                          ("run_with_glm_correction.py", "glm_finite_diagnostics_v1.py")},
        "reason": "Exact-constant decimal scores and unavailable noncentral-F power must not produce NaN diagnostics or a false killed verdict.",
        "compatibility": "The exact paired test, boundary search, seeds, training, policy execution and raw evidence keys are unchanged.",
    }
    records = project / "artifacts/errata" / study_id / CORRECTION_ID
    receipt = freeze_manifest(records / "correction.json", correction)
    audit = {"correction_id": CORRECTION_ID, "correction_fingerprint": receipt["fingerprint"],
             "base_campaign_fingerprint": manifest["fingerprint"],
             "source_sha256": correction["source_sha256"]}
    mutation_taxi.source_gaussian_glm = source_gaussian_glm

    # Check the reported numerical edge in the actual worker interpreter.
    check = source_gaussian_glm([7.9] * 10, [-105.6] * 10)
    if check["status"] != "zero_within_group_variance" or check["native_killed"] is not None:
        raise RuntimeError("The constant-score correction check failed")
    json.dumps(check, allow_nan=False)
    check = source_gaussian_glm([1., 2., 3.], [1., 2., 3.])
    if abs(check["power_corrected"] - .05) > 1e-10:
        raise RuntimeError("The ordinary zero-effect power check failed")
    print("RLMutation statistical correction verified; frozen source and evidence preserved.", flush=True)
    if args.command == "check":
        return

    import campaign
    original_runtime_information = campaign.runtime_information

    def corrected_runtime_information():
        runtime = original_runtime_information()
        runtime["execution_errata"] = [audit]
        return runtime

    campaign.runtime_information = corrected_runtime_information

    # Analysis can be run separately after a runtime replacement. Record the
    # additional function identity beside each regenerated analysis manifest.
    import analysis
    original_analyze = analysis.analyze

    def corrected_analyze(project_path, selected_study):
        output = Path(project_path) / "statistical_analysis/taxi" / selected_study
        write_json(output / "analysis_errata.json", {
            "execution_errata": [audit], "status": "running", "started_at": utc_now()})
        result = original_analyze(project_path, selected_study)
        report_path = output / "analysis_manifest.json"
        report = json.loads(report_path.read_text())
        report["execution_errata"] = [audit]
        write_json(report_path, report)
        write_json(output / "analysis_errata.json", {
            "execution_errata": [audit], "status": "complete", "finished_at": utc_now()})
        return result

    analysis.analyze = corrected_analyze
    if args.command == "analysis-only":
        if extra:
            raise ValueError("Analysis-only mode does not accept experiment options")
        corrected_analyze(project, study_id)
    else:
        sys.argv = [str(source / "campaign.py"), args.command, "--project", str(project),
                    "--config", str(args.config), *extra]
        campaign.main()


if __name__ == "__main__":
    main()
