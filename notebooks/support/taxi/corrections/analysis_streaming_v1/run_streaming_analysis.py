"""Run the Taxi analysis repair without dispatching an experiment command."""

import argparse
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import resource
import sys
import time
import traceback
import uuid

# A Colab kernel can export an inline backend unavailable in the worker venv.
os.environ["MPLBACKEND"] = "Agg"

BASE_HASHES = {
    "analysis.py": "035435f2f4defbef302702a7f8a09b07a5e02c62e1da5768f51a1b16dd1c07b6",
    "inferential_statistics.py": "65c50017e25d9f3682ad2bf6f97b4a5ca6dd49321d71890193d2df6d986b8472",
    "native_statistics.py": "eaad144f7126b124e22aa8370de9f65d74e2ac4a747d6c0db2780f988204ca3b",
    "reviewer_analyses.py": "c7e4053366323db406a834a9957b34e2bfa4e0c70ae98458c543b5a6823e9215",
    "cost_accounting.py": "1eccdeede5af72b0cea1f1a77cc92010a275a7dae642d06d1c0272892120b7f9",
    "mutation_taxi.py": "910bb46c3335c2e4a88b67eb8c6168c593373b27b1e66e17e667184f9efdf9ef",
    "study_io.py": "b60469c9975d2462b10b1b29a846a94b51aef7a3415d67fd34de1a9dd166b182",
    "campaign.py": "77aa5dc84cdff32df2b272813eaf87e3a61530c858fdbbab4c9cdde4400f1364"}
GLM_HASHES = {
    "glm_finite_diagnostics_v1.py": "103bb86315e6ce88a083d1e8bebddf627262333a6dd0dcd580ed2ae8682913b3",
    "run_with_glm_correction.py": "8b840760e50b7fb40dc3397da3eed67fa31af953665bb1375ed048109f6f64b7"}
PATCH_FILES = ("streaming_units.py", "streaming_derived.py", "streaming_costs.py",
               "streaming_analysis.py", "run_streaming_analysis.py")


def sha(path):
    import hashlib
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def memory_snapshot():
    result = {}
    for name in ("/proc/meminfo", "/proc/self/status", "/proc/self/cgroup",
                 "/sys/fs/cgroup/memory.events", "/sys/fs/cgroup/memory.events.local",
                 "/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory.max"):
        path = Path(name)
        try:
            result[name] = path.read_text()
        except OSError:
            pass
    return result


def load_execution_receipt(project, study, correction_id, campaign_fingerprint):
    from study_io import digest
    path = project / "artifacts/errata" / study / correction_id / "correction.json"
    if not path.exists():
        return None
    saved = json.loads(path.read_text())
    definition = saved["definition"]
    if saved["fingerprint"] != digest(definition):
        raise ValueError(f"Correction receipt checksum failed: {path}")
    if (definition["base_campaign_fingerprint"] != campaign_fingerprint
            or definition["correction_id"] != correction_id):
        raise ValueError(f"Correction receipt belongs to another campaign: {path}")
    return {"correction_id": correction_id, "correction_fingerprint": saved["fingerprint"],
            "base_campaign_fingerprint": campaign_fingerprint,
            "source_sha256": definition["source_sha256"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--glm-runner", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="Verify identities and imports without reading result journals")
    args = parser.parse_args(argv)
    source, project = args.source.resolve(), args.project.resolve()
    glm_runner = args.glm_runner.resolve()
    patch = Path(__file__).resolve().parent
    if sha(glm_runner) != GLM_HASHES["run_with_glm_correction.py"]:
        raise ValueError("The selected GLM runner is not the verified correction")
    for name, expected in BASE_HASHES.items():
        if sha(source / name) != expected:
            raise ValueError(f"This analysis repair does not match the frozen source: {name}")
    for name, expected in GLM_HASHES.items():
        if sha(glm_runner.parent / name) != expected:
            raise ValueError(f"The recorded finite-GLM correction differs: {name}")
    sys.path.insert(0, str(source))
    sys.path.insert(0, str(glm_runner.parent))
    sys.path.insert(0, str(patch))
    from study_io import digest, freeze_manifest, utc_now, write_json

    # Reuse the existing correction's verification and numerical check. Its
    # check branch installs the GLM function and returns before campaign.main.
    spec = importlib.util.spec_from_file_location("verified_taxi_glm_runner", glm_runner)
    glm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(glm)
    previous_argv = sys.argv
    try:
        sys.argv = [str(glm_runner), "--source", str(source), "check",
                    "--project", str(project), "--config", str(args.config)]
        glm.main()
    finally:
        sys.argv = previous_argv

    import streaming_analysis
    import streaming_units
    import streaming_costs
    import streaming_derived
    for module in (streaming_analysis, streaming_units, streaming_costs, streaming_derived):
        if Path(module.__file__).resolve() != patch / (module.__name__ + ".py"):
            raise ValueError(f"Analysis module resolved outside this repair: {module.__name__}")
    config = json.loads(args.config.read_text())
    study = config["study_id"]
    manifest = json.loads((project / "results/taxi/dynaq" / study / "manifest.json").read_text())
    correction_id = streaming_analysis.ANALYSIS_ID
    definition = {"correction_id": correction_id,
                  "base_campaign_fingerprint": manifest["fingerprint"],
                  "base_analysis_source_sha256": BASE_HASHES,
                  "required_glm_correction_sha256": GLM_HASHES,
                  "source_sha256": {name: sha(patch / name) for name in PATCH_FILES},
                  "reason": "Original postprocessing retains unit trajectories and all-campaign row lists, exceeding practical RAM as evidence grows.",
                  "compatibility": "Stream the same validated evidence and preserve metric definitions, all-run statistical procedures, costs, colors, and complete curve prefixes.",
                  "scope": "Derived analysis only; no policy evaluation, training, budget changes, or journal writes."}
    records = project / "artifacts/errata" / study / correction_id
    receipt = freeze_manifest(records / "correction.json", definition)
    runtime = {"python": platform.python_version(), "packages": {
        name: importlib.metadata.version(name) for name in ("numpy", "scipy", "pandas", "matplotlib", "torch", "gymnasium")}}
    audit = {"correction_id": correction_id, "correction_fingerprint": receipt["fingerprint"],
             "base_campaign_fingerprint": manifest["fingerprint"],
             "source_sha256": definition["source_sha256"], "analysis_runtime": runtime}
    execution_errata = []
    for name in ("rlmutation_finite_glm_v1", "indago_committed_case_resume_v1"):
        entry = load_execution_receipt(project, study, name, manifest["fingerprint"])
        if entry is not None:
            execution_errata.append(entry)
    if not any(item["correction_id"] == "rlmutation_finite_glm_v1" for item in execution_errata):
        raise ValueError("The finite-GLM analysis correction receipt is missing")
    print("Streaming analysis verified. No experiment command will be launched.", flush=True)
    if args.check:
        return
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_" + uuid.uuid4().hex[:8]
    invocation_path = records / "analysis_invocations" / (stamp + ".json")
    started, wall, cpu = utc_now(), time.perf_counter(), time.process_time()
    invocation = {"status": "running", "started_at": started, "analysis_audit": audit,
                  "memory_before": memory_snapshot(), "cost_scope": "Analysis only; excluded from framework execution costs."}
    write_json(invocation_path, invocation)
    try:
        report = streaming_analysis.analyze(project, study, audit, execution_errata)
        invocation.update(status="complete", campaign_complete=report["campaign_complete"],
                          completed_native_units=report["completed_native_units"])
    except BaseException as exc:
        invocation.update(status="failed", exception_type=type(exc).__name__, exception=str(exc),
                          traceback=traceback.format_exc())
        output = project / "statistical_analysis/taxi" / study / correction_id
        write_json(output / "analysis_status.json", {"status": "failed", "started_at": started,
                   "failed_at": utc_now(), "exception_type": type(exc).__name__, "exception": str(exc),
                   "analysis_audit": audit, "execution_errata": execution_errata})
        raise
    finally:
        invocation.update(finished_at=utc_now(), wall_seconds=time.perf_counter() - wall,
                          cpu_seconds=time.process_time() - cpu,
                          peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                          memory_after=memory_snapshot())
        write_json(invocation_path, invocation)


if __name__ == "__main__":
    main()
