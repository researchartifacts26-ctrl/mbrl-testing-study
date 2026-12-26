"""Isolated Colab launcher for the explicitly approved six-pair amendment.

No host package is changed. The only automatic installs are the four small
execution dependencies into a task-local venv inheriting an already matching
Torch build. Missing/wrong Torch or Python stops before experiments.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
import venv
import zipfile


REQUIRED = {"torch": "2.14.1+cu130", "numpy": "2.4.6", "gym": "0.23.1",
            "Box2D": "2.3.10", "scipy": "1.17.0"}
PROBE_PREFIX = "MU_PRL_ENV_JSON="


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False,
                       indent=2, allow_nan=False) + "\n").encode("utf-8")


def save_json(path, value):
    path = Path(path)
    raw = json_bytes(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial_" + uuid.uuid4().hex)
    with temporary.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_bundle(bundle_root):
    """Check every bundled file before importing an execution module."""
    root = Path(bundle_root).resolve()
    pins = read_json(root / "BUNDLE_FILES.json")
    need(isinstance(pins, dict) and pins, "Empty helper bundle inventory")
    actual = set()
    for p in root.rglob("*"):
        need(not p.is_symlink(), "A helper bundle entry is linked")
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            if rel != "BUNDLE_FILES.json":
                actual.add(rel)
    need(actual == set(pins), "Helper bundle has missing or additional files")
    for rel, pin in pins.items():
        path = Path(rel)
        need(not path.is_absolute() and ".." not in path.parts,
             "Unsafe helper bundle entry")
        p = root / path
        need(p.stat().st_size == pin["bytes"] and sha_file(p) == pin["sha256"],
             "Helper bundle checksum mismatch: " + rel)
    return root


def pinned_file(path, pin, label):
    path = Path(path)
    need(path.is_file() and not path.is_symlink(), label + " is missing: " + str(path))
    need(path.stat().st_size == pin["bytes"] and sha_file(path) == pin["sha256"],
         label + " changed from the returned evidence. No new experiments were started.")


def check_study(baseline):
    root = Path(baseline["study_root"])
    need(root.is_dir(), "The saved LunarLander study is not on this mounted Drive: " + str(root))
    for rel, key in (("manifest.json", "manifest_pin"),
                     ("expected_units.json", "expected_units_pin"),
                     ("workload_plan.json", "workload_plan_pin")):
        pinned_file(root / rel, baseline[key], rel)
    return root


def resolve_base_checkpoint(baseline):
    """Only exact recorded/known shortcut paths; never search another campaign."""
    saved = baseline["manifest"]["subject"]["checkpoint"]["source_signature"]["path"]
    paths = [Path(saved),
             Path("/content/drive/MyDrive/mbrl-testing-frameworks-empirical-study/agents/muzero/lunalander/model.checkpoint"),
             Path("/content/drive/MyDrive/agents/muzero/lunalander/model.checkpoint")]
    expected = baseline["manifest"]["scientific_config"]["subject"]["checkpoint_sha256"]
    for path in paths:
        if path.is_file():
            need(path.stat().st_size == 100079 and sha_file(path) == expected,
                 "An existing base checkpoint at a known path has different bytes: " + str(path))
            return path
    raise FileNotFoundError("The verified base checkpoint is not at its recorded Drive path or known shortcut. "
                            "Restore the original agents shortcut; do not train/download a replacement.")


def execution_environment():
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        env.pop(key, None)
    env.update(PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    return env


def environment_probe(python):
    code = (
        "import importlib.metadata as m,json,sys; out={'python':list(sys.version_info[:3]),"
        "'prefix':sys.prefix,'base_prefix':sys.base_prefix,'packages':{}}\n"
        "for p in " + repr(list(REQUIRED)) + ":\n"
        " try: out['packages'][p]=m.version(p)\n"
        " except m.PackageNotFoundError: out['packages'][p]=None\n"
        "print(" + repr(PROBE_PREFIX) + "+json.dumps(out,sort_keys=True))"
    )
    result = subprocess.run([str(python), "-I", "-B", "-c", code],
                            capture_output=True, text=True, timeout=90,
                            env=execution_environment())
    need(result.returncode == 0, "Could not inspect execution interpreter: " + result.stderr[-3000:])
    lines = [x[len(PROBE_PREFIX):] for x in result.stdout.splitlines() if x.startswith(PROBE_PREFIX)]
    need(len(lines) == 1, "Interpreter probe did not return a unique result")
    return json.loads(lines[0])


def require_base_runtime(probe):
    need(probe["python"][:2] == [3, 13],
         "This continuation needs the saved Python 3.13 execution runtime. No experiment ran. "
         "Do not change the pinned protocol to bypass this check.")
    need(probe["packages"].get("torch") == REQUIRED["torch"],
         "The current interpreter does not contain Torch==" + REQUIRED["torch"] +
         ". No experiment ran and no replacement Torch/CUDA stack was installed. "
         "Use the original LunarLander execution runtime and rerun this cell.")


def stream_command(command, log_path, label, *, timeout=None):
    """Streaming subprocess with a 30-second liveness line and durable log."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(label, flush=True)
    messages = queue.Queue()
    process = subprocess.Popen(list(map(str, command)), stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1,
                               env=execution_environment(), start_new_session=True)

    def collect():
        try:
            for line in process.stdout:
                messages.put(line)
        finally:
            messages.put(None)

    thread = threading.Thread(target=collect, daemon=True)
    thread.start()
    started = time.monotonic()
    finished_output = False
    last_output = started
    try:
        with log_path.open("x", encoding="utf-8") as log:
            while not finished_output or process.poll() is None:
                if timeout is not None and time.monotonic() - started > timeout:
                    raise TimeoutError(label + " exceeded its setup time limit; no experiments were launched")
                try:
                    item = messages.get(timeout=1)
                except queue.Empty:
                    item = ""
                if item is None:
                    finished_output = True
                elif item:
                    print(item, end="", flush=True)
                    log.write(item)
                    log.flush()
                    last_output = time.monotonic()
                if time.monotonic() - last_output >= 30:
                    message = f"[{label}] still active; elapsed {(time.monotonic()-started)/60:.1f} minutes\n"
                    print(message, end="", flush=True)
                    log.write(message)
                    log.flush()
                    last_output = time.monotonic()
        return process.wait()
    except BaseException:
        if process.poll() is None:
            # Allow the scientific worker to record its interrupted attempt.
            try:
                os.killpg(process.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait(timeout=5)
        raise
    finally:
        if process.stdout:
            process.stdout.close()
        thread.join(timeout=2)


def _pip_exists(python):
    result = subprocess.run([str(python), "-I", "-B", "-m", "pip", "--version"],
                            capture_output=True, text=True, timeout=60,
                            env=execution_environment())
    return result.returncode == 0


def select_interpreter(local_root, launch_dir):
    """Never installs into sys.executable; never creates a fresh Torch stack."""
    host = Path(sys.executable)
    probe = environment_probe(host)
    require_base_runtime(probe)
    if probe["packages"] == REQUIRED:
        return str(host), {"mode": "matching_existing_interpreter", "probe": probe,
                           "host_environment_modified": False}
    signature = hashlib.sha256(json_bytes({"host": str(host), "pins": REQUIRED})).hexdigest()[:20]
    env_root = Path(local_root) / ("execution_venv_" + signature)
    need(not env_root.is_symlink(), "Execution venv is unexpectedly linked")
    python = env_root / "bin" / "python"
    if not python.is_file():
        print("Preparing an isolated execution environment; the notebook environment stays unchanged.", flush=True)
        venv.EnvBuilder(with_pip=False, system_site_packages=True).create(env_root)
    candidate = environment_probe(python)
    require_base_runtime(candidate)
    need(Path(candidate["prefix"]).resolve() == env_root.resolve() and
         candidate["prefix"] != candidate["base_prefix"], "Installer target is not the isolated execution venv")
    missing = [p + "==" + REQUIRED[p] for p in REQUIRED if candidate["packages"].get(p) != REQUIRED[p]]
    need(not any(x.startswith("torch==") for x in missing), "A new Torch install is not authorized")
    if missing:
        pip_command = None
        if _pip_exists(python):
            pip_command = [str(python), "-I", "-B", "-m", "pip"]
        else:
            code = stream_command([python, "-I", "-B", "-m", "ensurepip", "--upgrade"],
                                  Path(launch_dir) / "ensurepip.log", "Bootstrapping isolated pip", timeout=180)
            if code == 0 and _pip_exists(python):
                pip_command = [str(python), "-I", "-B", "-m", "pip"]
            elif _pip_exists(host):
                # Modern host pip can manage a pip-less venv without installing
                # anything into the host interpreter.
                check = subprocess.run([str(host), "-I", "-B", "-m", "pip", "--python", str(python), "--version"],
                                       capture_output=True, text=True, timeout=60,
                                       env=execution_environment())
                if check.returncode == 0:
                    pip_command = [str(host), "-I", "-B", "-m", "pip", "--python", str(python)]
        need(pip_command is not None, "Neither ensurepip nor a compatible host pip can manage the isolated runtime. "
             "No experiment ran. Keep the setup log for review.")
        code = stream_command(pip_command + ["install", "--disable-pip-version-check", "--no-input",
                              "--no-user", "--no-deps", "--ignore-installed", *missing],
                              Path(launch_dir) / "setup_dependencies.log",
                              "Installing exact isolated execution dependencies", timeout=1800)
        need(code == 0, "Isolated dependency setup failed. No experiment ran. See setup_dependencies.log in " + str(launch_dir))
    candidate = environment_probe(python)
    need(candidate["packages"] == REQUIRED, "Isolated dependency versions still differ; no experiment ran")
    return str(python), {"mode": "isolated_venv_inheriting_existing_torch", "probe": candidate,
                         "host_probe": probe, "host_environment_modified": False,
                         "installed_exact_requirements": missing}


def make_config(baseline, local_work, checkpoint):
    config = copy.deepcopy(baseline["manifest"]["scientific_config"])
    root = Path(baseline["study_root"])
    config.update(mode="continue_campaign", project_root=str(root.parent.parent),
                  local_work_root=str(local_work), original_agents_root=str(checkpoint.parents[2]),
                  selected_repetitions=[2, 4, 6, 7, 9, 10], first_repetition=1,
                  stages=["testing"], worker_id="muprl_cap1201", worker_count=1, worker_index=0,
                  heartbeat_seconds=30, device="cpu", profile_frozen=True, allow_native_learning=False)
    config["native"]["active_training_blocks"] = [10]
    config["subject"].update(checkpoint_path=str(checkpoint), trust_checkpoint_pickle=False)
    return config


def package_export(export_root, amendment_root, local_root, bundle_root):
    """Create/verify locally, then copy/verify on Drive before offering download."""
    export_root, amendment_root = Path(export_root).resolve(), Path(amendment_root).resolve()
    need(export_root.is_relative_to(amendment_root / "runs") and export_root.is_dir(),
         "Worker export is not an identified amendment run")
    files = []
    for path in sorted(export_root.rglob("*")):
        need(not path.is_symlink(), "A returned export file is linked")
        if path.is_file():
            need(path.suffix.lower() not in {".pt", ".pth", ".checkpoint", ".zip"},
                 "Unexpected model/archive in evidence-only review export")
            files.append(path)
    need(files and (export_root / "RUN_RESULT.json").is_file(), "Worker export has no final result")
    name = "Muzero_Lunarlander_MuPRL_Continuation_Review_" + export_root.name.removeprefix("run_") + ".zip"
    local_zip = Path(local_root) / name
    checks = []
    with zipfile.ZipFile(local_zip, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in files:
            rel = "evidence/" + path.relative_to(export_root).as_posix()
            raw = path.read_bytes()
            checks.append({"path": rel, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
            z.writestr(rel, raw)
        for path in sorted(Path(bundle_root).rglob("*")):
            if path.is_file():
                rel = "helper_source/" + path.relative_to(bundle_root).as_posix()
                raw = path.read_bytes()
                checks.append({"path": rel, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
                z.writestr(rel, raw)
        z.writestr("CAPTURED_FILE_CHECKSUMS.json", json_bytes(checks))
        z.writestr("README.txt", "Targeted six-pair amendment evidence; fixed cap1201, no new policy training.\n"
                   "An execution-complete status does not certify native validity or publication readiness.\n"
                   "Use the saved native decisions, including inconclusive outcomes.\n")
    with zipfile.ZipFile(local_zip) as z:
        need(z.testzip() is None, "Local review ZIP failed integrity verification")
    expected = sha_file(local_zip)
    exports = amendment_root / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    durable = exports / name
    need(not durable.exists(), "A review ZIP already exists at the newly generated output path")
    temporary = durable.with_name(durable.name + ".partial_" + uuid.uuid4().hex)
    shutil.copyfile(local_zip, temporary)
    need(sha_file(temporary) == expected, "Drive review ZIP checksum failed; original evidence is preserved")
    os.replace(temporary, durable)
    receipt = {"zip_path": str(durable), "sha256": expected, "bytes": durable.stat().st_size,
               "captured_files": len(checks), "local_crc_verified": True, "drive_copy_hash_verified": True,
               "run_directory": str(export_root)}
    save_json(exports / (name + ".manifest.json"), receipt)
    save_json(amendment_root / "LATEST_EXPORT.json", receipt)
    return receipt


def preserve_worker_stop(exc, baseline, launch_dir, local_root, bundle_root, previous_runs):
    """Package only this invocation's reporting files; never repair a unit."""
    amendment_root = Path(baseline["amendment_root"])
    runs = amendment_root / "runs"
    created = [p for p in runs.iterdir() if p.is_dir() and not p.is_symlink() and
               p.name not in previous_runs] if runs.is_dir() else []
    runtime_file = Path(launch_dir) / "RUNTIME_RECEIPT.json"
    runtime_sha = sha_file(runtime_file) if runtime_file.is_file() else None
    owned = []
    for candidate in created:
        receipt_file = candidate / "EXECUTION_RECEIPT.json"
        if runtime_sha and receipt_file.is_file() and not receipt_file.is_symlink():
            try:
                receipt = read_json(receipt_file)
            except (ValueError, OSError):
                continue
            if receipt.get("runtime_receipt_sha256") == runtime_sha:
                owned.append(candidate)
    if len(owned) == 1:
        export_root = owned[0]
    else:
        # Never guess between concurrent runs. Export the error and list only.
        name = "run_diagnostic_" + time.strftime("%Y%m%dT%H%M%SZ_", time.gmtime()) + uuid.uuid4().hex[:8]
        export_root = runs / name
        export_root.mkdir(parents=True, exist_ok=False)
    diagnostic = {"status": "guarded_stop", "type": type(exc).__name__, "message": str(exc),
        "traceback": traceback.format_exc(), "targeted_procedures_complete": False,
        "native_validity_certified": False, "new_attempts_in_this_invocation": "not inferred from the exception",
        "other_created_run_directories": [str(p) for p in created],
        "no_ledger_repair_or_cap_increase": True,
        "next_action": "Review saved units and this error before changing the campaign"}
    save_json(export_root / "LAUNCH_ABORT.json", diagnostic)
    if not (export_root / "RUN_RESULT.json").is_file():
        save_json(export_root / "RUN_RESULT.json", diagnostic)
    for name in ("AMENDMENT.json",):
        source = amendment_root / name
        target = export_root / name
        if source.is_file() and not target.exists():
            shutil.copyfile(source, target)
    exported = package_export(export_root, amendment_root, local_root, bundle_root)
    result = {"status": "guarded_stop", "targeted_procedures_complete": False,
              "completed_targeted_units": None, "new_committed_episode_events_total": None,
              "native_validity_certified": False, "full_publication_refresh_performed": False,
              "run_directory": str(export_root), "export": exported,
              "errors": [{"type": type(exc).__name__, "message": str(exc)}]}
    save_json(Path(launch_dir) / "LAUNCH_RESULT.json", result)
    return result


def child_main(bundle_root, local_root, launch_dir):
    bundle_root = verify_bundle(bundle_root)
    baseline = read_json(bundle_root / "baseline_inputs.json")
    check_study(baseline)
    checkpoint = resolve_base_checkpoint(baseline)
    local_root, launch_dir = Path(local_root), Path(launch_dir)
    local_work = local_root / "work"
    local_work.mkdir(parents=True, exist_ok=True)
    config = make_config(baseline, local_work, checkpoint)
    # All execution helpers are covered by the bundle checksum and imported
    # only inside this fresh, pinned, CPU-only child interpreter.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(bundle_root))
    import lunar_muprl_runtime as runtime
    import lunar_muprl_worker as worker
    import muprl_resume_guard as guard
    package_root = bundle_root / "scientific_source"
    runtime.verify_source(package_root, baseline)
    runtime.verify_dependencies()
    sys.path.insert(0, str(package_root / "src"))
    from lunar_revision.progress import Progress
    with Progress(launch_dir / "PROGRESS.json", seconds=30) as progress:
        progress(phase="read_only_asset_verification", production_episodes=0)
        assets = worker.prepare_assets(baseline["study_root"], local_work, progress)
        cache = {}
        subject, receipt = runtime.prepare(config, package_root,
            bundle_root / "runtime_adapter" / "accelerated_runtime.py", assets,
            baseline["observations"], local_work, baseline=baseline,
            network_cache=cache, progress=progress)
        save_json(launch_dir / "RUNTIME_RECEIPT.json", receipt)
        progress(phase="six_target_admission", production_episodes=0)
        runs = Path(baseline["amendment_root"]) / "runs"
        previous_runs = {p.name for p in runs.iterdir()} if runs.is_dir() else set()
        try:
            result = worker.run_targeted(config, subject, baseline["amendment_root"],
                                        guard, receipt, progress=progress, network_cache=cache)
        except Exception as exc:
            stopped = preserve_worker_stop(exc, baseline, launch_dir, local_root, bundle_root, previous_runs)
            progress(phase="guarded_stop", error_type=type(exc).__name__)
            print(json.dumps(stopped, indent=2, ensure_ascii=False), flush=True)
            return 3
        progress(phase="saving_verified_review_zip")
        exported = package_export(result.get("export_root", result["run_directory"]),
                                  baseline["amendment_root"], local_root, bundle_root)
        combined = {"status": result["status"],
                    "targeted_procedures_complete": result["targeted_procedures_complete"],
                    "completed_targeted_units": result["completed_targeted_units"],
                    "new_committed_episode_events_total": result["new_committed_episode_events_total"],
                    "native_validity_certified": False, "full_publication_refresh_performed": False,
                    "run_directory": result["run_directory"], "export": exported,
                    "errors": result["errors"]}
        save_json(launch_dir / "LAUNCH_RESULT.json", combined)
        progress(phase=result["status"], completed_targets=result["completed_targeted_units"])
        print(json.dumps(combined, indent=2, ensure_ascii=False), flush=True)
    return 0 if result["targeted_procedures_complete"] else 3


def _launch_unlocked(bundle_root, *, download=True):
    bundle_root = verify_bundle(bundle_root)
    baseline = read_json(bundle_root / "baseline_inputs.json")
    from google.colab import drive, files
    if not Path("/content/drive/MyDrive").is_dir():
        drive.mount("/content/drive")
    check_study(baseline)
    resolve_base_checkpoint(baseline)
    amendment_root = Path(baseline["amendment_root"])
    run_id = time.strftime("launch_%Y%m%dT%H%M%SZ_", time.gmtime()) + uuid.uuid4().hex[:8]
    launch_dir = amendment_root / "launcher_runs" / run_id
    launch_dir.mkdir(parents=True, exist_ok=False)
    # Stable local path gives every invocation of this helper the same OS lock
    # and venv. It never points inside the study or its analysis directories.
    local_root = Path(tempfile.gettempdir()) / "lunar_muprl_cap1201_0d08f21e541a70e89426"
    need(not local_root.is_symlink(), "Unexpected linked continuation work directory")
    local_root.mkdir(parents=True, exist_ok=True)
    save_json(launch_dir / "LAUNCH_REQUEST.json", {
        "fixed_physical_cap": 1201, "target_repetitions": [2, 4, 6, 7, 9, 10],
        "maximum_new_evaluations": 360, "new_policy_training": False,
        "single_writer_requirement": "No other notebook/runtime may write this LunarLander study concurrently",
        "bundle_root": str(bundle_root), "launcher_sha256": sha_file(__file__),
        "baseline_sha256": sha_file(bundle_root / "baseline_inputs.json")})
    print("Target: six existing NEI/block-10 pairs. Fixed total cap: 1201 per affected unit.")
    print("Keep all other LunarLander campaign/continuation cells stopped, including other Colab runtimes.")
    print("Saved progress and exports:", amendment_root, flush=True)
    try:
        python, setup = select_interpreter(local_root, launch_dir)
        save_json(launch_dir / "ENVIRONMENT_SETUP.json", setup)
        code = stream_command([python, "-I", "-B", "-u", str(bundle_root / "lunar_muprl_launch.py"),
                               "--child", "--bundle", str(bundle_root), "--local-root", str(local_root),
                               "--launch-dir", str(launch_dir)],
                              launch_dir / "execution.log", "Targeted LunarLander continuation")
        outcome_path = launch_dir / "LAUNCH_RESULT.json"
        if not outcome_path.is_file():
            raise RuntimeError("The guarded continuation stopped before a review ZIP was finalized (exit "
                               + str(code) + "). Saved log: " + str(launch_dir / "execution.log"))
        outcome = read_json(outcome_path)
        need(code in (0, 3) and ((code == 0) == (outcome.get("targeted_procedures_complete") is True)),
             "The child exit status and saved completion status disagree. Do not treat this run as complete; "
             "review the saved log and result at " + str(launch_dir))
        zip_path = Path(outcome["export"]["zip_path"])
        need(zip_path.is_file() and sha_file(zip_path) == outcome["export"]["sha256"],
             "Saved review ZIP verification failed; retain the run directory")
        print("\nSAVED TO DRIVE:", zip_path, flush=True)
        print("Status:", outcome["status"], "| completed targets:", outcome["completed_targeted_units"], "/ 6", flush=True)
        if download:
            try:
                # Download from a local copy; the verified Drive copy remains
                # authoritative if the browser is closed or disconnected.
                local_zip = local_root / zip_path.name
                if not local_zip.is_file() or sha_file(local_zip) != outcome["export"]["sha256"]:
                    shutil.copyfile(zip_path, local_zip)
                    need(sha_file(local_zip) == outcome["export"]["sha256"], "Download copy hash differs")
                files.download(str(local_zip))
            except Exception as exc:
                print("Automatic download did not start:", exc, flush=True)
                print("The verified ZIP is safe at the Drive path printed above.", flush=True)
        if not outcome["targeted_procedures_complete"]:
            print("Stopped without increasing the cap. Attach the review ZIP before changing anything.", flush=True)
        else:
            print("The six procedures are complete. Attach this ZIP for native-outcome review and the amended report.", flush=True)
        return outcome
    except BaseException as exc:
        try:
            save_json(launch_dir / "LAUNCH_ERROR.json", {"type": type(exc).__name__, "message": str(exc),
                "traceback": traceback.format_exc(), "no_automatic_cap_increase": True,
                "review_required_if_any_new_uncommitted_attempt": True})
        except OSError:
            pass
        print("\nStopped safely. Do not rerun the full campaign or edit an attempt ledger.")
        print("Setup/execution records:", launch_dir, flush=True)
        raise


def launch(bundle_root, *, download=True):
    """One local owner from environment setup through verified export."""
    import fcntl
    local_root = Path(tempfile.gettempdir()) / "lunar_muprl_cap1201_0d08f21e541a70e89426"
    need(not local_root.is_symlink(), "Unexpected linked continuation work directory")
    local_root.mkdir(parents=True, exist_ok=True)
    with (local_root / "launcher.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("This continuation cell is already active in this runtime; do not launch a second copy") from exc
        try:
            return _launch_unlocked(bundle_root, download=download)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", action="store_true", required=True)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--local-root", required=True)
    parser.add_argument("--launch-dir", required=True)
    args = parser.parse_args()
    try:
        sys.exit(child_main(args.bundle, args.local_root, args.launch_dir))
    except Exception as exc:
        save_json(Path(args.launch_dir) / "CHILD_ERROR.json", {"type": type(exc).__name__,
                   "message": str(exc), "traceback": traceback.format_exc()})
        raise
