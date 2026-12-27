"""Launch the prospective study in a fresh Python process, preserving evidence.

The notebook kernel only mounts Drive and streams this process. Dependency
installation therefore cannot leave stale imported JAX/NumPy in the runner.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def verify_package():
    manifest = json.loads((ROOT / "release_manifest.json").read_text())
    for rel, expected in manifest["files"].items():
        path = ROOT / rel
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError("Package integrity check failed: " + rel)
    return manifest


def atom_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".partial")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(temp, path)


def dependency_setup(options, metadata):
    from crafter_revision.bootstrap import ensure_runtime, _run
    from crafter_revision.cost_analysis import CostInvocationRecorder
    with CostInvocationRecorder(metadata, "dependency_setup", latest_name="dependency_setup_receipt.json") as timing:
        with timing.stage("pinned_subject_dependencies"):
            receipt = ensure_runtime({"backend": options["backend"]})
        wanted = {"aalpy": "2.0.0", "scikit-learn": "1.5.2", "pandas": "2.2.3", "matplotlib": "3.9.2"}
        missing = []
        for name, version in wanted.items():
            try:
                actual = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                actual = None
            if actual != version:
                missing.append(f"{name}=={version}")
        with timing.stage("tester_dependencies"):
            if missing:
                _run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", *missing])
            try:
                torch_version = importlib.metadata.version("torch")
            except importlib.metadata.PackageNotFoundError:
                torch_version = ""
            if torch_version.split("+")[0] != "2.5.1":
                # Tester networks are explicitly CPU computations. The CPU wheel
                # avoids downloading an unused second CUDA dependency stack.
                _run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                      "torch==2.5.1", "--index-url", "https://download.pytorch.org/whl/cpu"])
        timing.details.update(runtime=receipt, tester_packages={name: importlib.metadata.version(name)
                              for name in (*wanted, "torch")},
                              runner_reexec_after_setup=True, installed_tester_specs=missing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--options", required=True)
    parser.add_argument("--phase", choices=["setup", "execute"], default="setup")
    args = parser.parse_args()
    options = json.loads(Path(args.options).read_text())
    overrides = options["overrides"]
    project = Path(overrides["project_root"])
    study = project / "dreamerv3_crafter" / overrides["study_id"]
    metadata = study / "metadata"
    metadata.mkdir(parents=True, exist_ok=True)
    worker = overrides["execution"]["worker_id"]
    receipt_path = metadata / f"launch_{worker}.json"
    start = time.monotonic()
    release = verify_package()
    receipt = {"schema": "crafter_v2_launch", "status": "starting",
               "package_id": release["package_id"], "study_id": overrides["study_id"],
               "python": sys.version, "worker_id": worker,
               "new_study_profile": True, "historical_results_imported": False,
               "elapsed_time_scope": "current_runner_process_phase; dependency_setup_has_separate_cost_receipt",
               "live_checkpoint_verified_here": False}
    atom_json(receipt_path, receipt)
    try:
        if options.get("mode") == "analyze_only":
            # Saved-evidence reporting needs no GPU, source clone, weights or
            # scientific dependency installation. Figures are best-effort.
            from crafter_revision.config import overnight_settings
            from crafter_revision.online_analysis_v2 import rollup
            config = overnight_settings(**overrides)
            result = rollup(config, make_figures=True)
            receipt.update(status="analysis_finished", result=result,
                           elapsed_seconds_observed=time.monotonic() - start,
                           new_environment_executions=0, new_learning_jobs=0)
            atom_json(receipt_path, receipt)
            print(json.dumps(result, indent=2), flush=True)
            return 0
        if sys.version_info[:2] not in ((3, 11), (3, 12)):
            raise RuntimeError("Use the restored Python 3.11/3.12 runtime; this release does not upgrade the scientific JAX pins.")
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        os.environ.setdefault("TF_CUDNN_DETERMINISTIC", "1")
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[key] = str(options.get("cpu_threads", 2))
        if options.get("mode", "continue_campaign") != "analyze_only":
            gpu = shutil.which("nvidia-smi")
            if not gpu:
                raise RuntimeError("No NVIDIA runtime visible. Reconnect the already selected L4/GPU, then rerun; no experiment started.")
            checked = subprocess.run([gpu, "-L"], capture_output=True, text=True, check=True)
            if "GPU" not in checked.stdout:
                raise RuntimeError("nvidia-smi did not list a GPU.")
            print(checked.stdout.strip(), flush=True)
        if args.phase == "setup":
            dependency_setup(overrides, metadata)
            print("Dependencies ready; starting a fresh pinned execution process.", flush=True)
            os.execv(sys.executable, [sys.executable, "-u", str(Path(__file__).resolve()),
                                     "--options", str(Path(args.options).resolve()), "--phase", "execute"])
        import torch
        torch.set_num_threads(int(options.get("cpu_threads", 2)))
        torch.set_num_interop_threads(1)
        from crafter_revision.bootstrap import verify_runtime
        from crafter_revision.config import overnight_settings, paths
        from crafter_revision.util import write_json, read_json
        from crafter_revision.campaign import run, progress
        from crafter_revision.native_readiness_v2 import native_readiness_report
        config = overnight_settings(**overrides)
        verify_runtime(config)
        write_json(metadata / f"launch_options_{worker}.json", options)
        write_json(metadata / f"native_readiness_{worker}.json", native_readiness_report(config))
        mode = options.get("mode", "continue_campaign")
        if mode == "analyze_only":
            result = run(config, mode=mode)
        else:
            preflight = run(config, mode="preflight")
            receipt["live_checkpoint_verified_here"] = bool(preflight["verification"]["production_gate"])
            receipt["status"] = "preflight_verified"
            atom_json(receipt_path, receipt)
            write_json(metadata / f"native_readiness_{worker}.json",
                       native_readiness_report(config, preflight["description"]))
            if mode not in ("preflight", "profile") and options.get("profile_before_first", True) and not (metadata / "profile.json").exists():
                run(config, mode="profile")
            if options.get("read_only_native_asset_audit", True) and worker == "worker_0":
                audit_receipt = metadata / "native_asset_audit" / "asset_audit.json"
                if not audit_receipt.exists():
                    try:
                        from audit_native_assets_v2 import run_audit
                        inventory = read_json(metadata / "source_inventory.json")
                        archive = inventory.get("archive_path")
                        if archive:
                            known_roots = options.get("audit_study_roots", [str(
                                project / "dreamerv3_crafter" / "dreamerv3_crafter_revision_v1")])
                            run_audit(archive, known_roots, metadata / "native_asset_audit", replay_samples=3)
                    except Exception as exc:
                        write_json(metadata / "native_asset_audit_unavailable.json",
                                   {"error_type": type(exc).__name__, "error": str(exc),
                                    "native_prerequisites_not_established": True})
                        print("Bounded asset audit unavailable; native prerequisites remain unresolved:", exc, flush=True)
            result = run(config, mode=mode, reps=options.get("repetitions"),
                         frameworks=options.get("frameworks"), conditions=options.get("conditions"),
                         stages=options.get("stages"))
        receipt.update(status="invocation_finished", elapsed_seconds_observed=time.monotonic() - start,
                       result=result, study_complete_not_implied=True,
                       live_results_directory=str(paths(config)["reviews"] / "live_v2"))
        atom_json(receipt_path, receipt)
        print("\nInvocation finished. Durable results:", study, flush=True)
        print("Tables and figures:", paths(config)["reviews"] / "live_v2", flush=True)
        print("Completion of this invocation does not assert all planned trials or native prerequisites are complete.", flush=True)
        print("Rerun the notebook to resume; completed execution keys are reused.", flush=True)
        return 0
    except BaseException as exc:
        receipt.update(status="stopped", error_type=type(exc).__name__, error=str(exc),
                       elapsed_seconds_observed=time.monotonic() - start,
                       completed_evidence_preserved=True)
        atom_json(receipt_path, receipt)
        print("STOPPED:", type(exc).__name__, str(exc), flush=True)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
