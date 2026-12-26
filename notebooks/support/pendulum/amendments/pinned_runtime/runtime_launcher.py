"""Colab-side bridge: mount/download in Colab, experiment in pinned child only."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
import time
import uuid

from runtime_bootstrap import bootstrap, runtime_lock, verify_environment, child_environment


PHASES = ("preflight", "prepare", "profile", "first_order", "population", "status")
ORIGINAL_PAYLOAD_SHA = "2722ddb37eb2ae2505536451bf66efe05c013925e478811d24f07b608275d52e"
REQUIRED_FILES = {"frozen_payload.zip", "original_setup.py", "runtime_bootstrap.py",
                  "runtime_launcher.py", "pinned_child.py"}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify_bundle():
    directory = Path(__file__).absolute().parent
    require(not any(p.is_symlink() for p in (directory, *directory.parents)), "Unsafe launcher stage.")
    contract = json.loads((directory / "contract.json").read_text())
    require(contract["original_payload_sha256"] == ORIGINAL_PAYLOAD_SHA,
            "The source bundle is not the original reviewed C handoff-v1.")
    require(set(contract["files"]) == REQUIRED_FILES, "Incomplete launcher inventory.")
    for name, digest in contract["files"].items():
        file = directory / name
        require(Path(name).name == name and file.is_file() and not file.is_symlink(),
                "Missing or unsafe launcher file: " + name)
        require(hashlib.sha256(file.read_bytes()).hexdigest() == digest,
                "Launcher source changed: " + name)
    return directory, contract


def setup(runtime_root):
    verify_bundle()
    return bootstrap(Path(runtime_root))


def save_runtime_provenance(runtime_report):
    """Add a standalone receipt; never edit any campaign or prior evidence."""
    _, contract = verify_bundle()
    folder = Path("/content/drive/MyDrive/pets_c_pinned_runtime_receipts_v1")
    require(Path("/content/drive/MyDrive").is_dir(), "Mount your existing Drive first.")
    require(not any(p.is_symlink() for p in (folder, *folder.parents)),
            "The separate runtime receipt directory cannot traverse symlinks.")
    folder.mkdir(exist_ok=True)
    report = {"schema": "pets_c_pinned_runtime_provenance_v1",
              "runtime_report": runtime_report,
              "original_payload_sha256": ORIGINAL_PAYLOAD_SHA,
              "original_notebook_sha256": contract["original_notebook_sha256"],
              "scientific_source_changed": False,
              "recorded_version_profile_restored_not_original_Colab_binary": True,
              "experiment_started_by_setup": False,
              "campaign_paths": contract["paths"]}
    raw = (json.dumps(report, indent=2, sort_keys=True, default=str) + "\n").encode()
    path = folder / (hashlib.sha256(raw).hexdigest() + ".json")
    require(not path.is_symlink(), "Runtime provenance cannot be a symlink.")
    if path.exists():
        require(path.read_bytes() == raw, "A different provenance receipt occupies the same path.")
    else:
        with path.open("xb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
    return str(path)


def terminate_child(process):
    """Interrupt only our foreground child group; never detach or retry it."""
    if process.poll() is not None:
        return
    for sig, seconds in ((signal.SIGINT, 15), (signal.SIGTERM, 10), (signal.SIGKILL, 10)):
        if process.poll() is not None:
            return
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=seconds)
            return
        except subprocess.TimeoutExpired:
            continue
    require(process.poll() is not None,
            "Could not confirm that the pinned child stopped. Do not start another C writer.")


def stream_child(command, *, log_path, environment, lock_handle):
    started = time.monotonic()
    last_output = started
    process = None
    selector = selectors.DefaultSelector()
    try:
        with Path(log_path).open("xb", buffering=0) as logfile:
            process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, env=environment,
                start_new_session=True, pass_fds=(lock_handle.fileno(),),
                bufsize=0,
            )
            selector.register(process.stdout, selectors.EVENT_READ)
            while selector.get_map():
                events = selector.select(timeout=1.0)
                for key, _ in events:
                    block = os.read(key.fileobj.fileno(), 65536)
                    if not block:
                        selector.unregister(key.fileobj)
                        continue
                    logfile.write(block)
                    print(block.decode("utf-8", errors="replace"), end="", flush=True)
                    last_output = time.monotonic()
                if time.monotonic() - last_output >= 30:
                    print(f"[pinned launcher] child active={process.poll() is None}; "
                          f"phase elapsed={time.monotonic()-started:.0f}s; waiting for its next log.", flush=True)
                    last_output = time.monotonic()
                if process.poll() is not None and not events:
                    break
            return process.wait()
    except BaseException:
        if process is not None:
            print("[pinned launcher] Stopping this child; no retry is being started.", flush=True)
            terminate_child(process)
        raise
    finally:
        selector.close()
        if process is not None and process.stdout is not None:
            process.stdout.close()


def run_phase(phase, *, paths, runtime_root,
              confirm_previous_c_stopped=False, run_first_order=False,
              run_population=False):
    directory, contract = verify_bundle()
    require(phase in PHASES, "Unsupported continuation phase.")
    supplied = {key: str(value) for key, value in paths.items()}
    require(supplied == contract["paths"], "Keep the existing five Drive roots unchanged.")
    require(confirm_previous_c_stopped is True,
            "Confirm the previous writers stopped; a disconnected browser is not sufficient.")
    require(phase != "first_order" or run_first_order is True, "First-order continuation is disabled.")
    require(phase != "population" or run_population is True, "Population continuation is disabled.")
    root = Path(runtime_root)
    with runtime_lock(root) as lock_handle:
        # Read-only verification. Unlike setup(), this never installs anything.
        current = verify_environment(root)
        request_id = uuid.uuid4().hex
        runs = root / "launcher_runs"
        require(not runs.is_symlink(), "Unsafe launcher logs path.")
        runs.mkdir(exist_ok=True)
        request_path = runs / (request_id + ".request.json")
        outcome_path = runs / (request_id + ".outcome.json")
        log_path = runs / (request_id + ".stdout.log")
        request = {"schema": "pets_c_pinned_launcher_request_v1", "phase": phase,
                   "request_id": request_id, "paths": supplied,
                   "runtime_root": str(root), "outcome_path": str(outcome_path),
                   "confirm_previous_c_stopped": confirm_previous_c_stopped,
                   "run_first_order": run_first_order, "run_population": run_population}
        with request_path.open("x", encoding="utf-8") as handle:
            json.dump(request, handle, indent=2, sort_keys=True)
            handle.write("\n")
        command = [current["interpreter"], "-I", "-u", str(directory / "pinned_child.py"),
                   "--request", str(request_path)]
        print("[pinned launcher] Host Python " + sys.version.split()[0]
              + " is UI only; the experiment uses Python 3.13.16.", flush=True)
        print("[pinned launcher] Local log: " + str(log_path), flush=True)
        code = stream_child(command, log_path=log_path,
                            environment=child_environment(root), lock_handle=lock_handle)
        require(outcome_path.is_file(),
                "The child ended without a final wrapper result. Preserve the log and saved evidence; "
                "no automatic retry. Exit code=" + str(code))
        outcome = json.loads(outcome_path.read_text())
        require(outcome.get("request_id") == request_id and outcome.get("phase") == phase,
                "The child result does not match this invocation.")
        require(code == 0 and outcome.get("phase_succeeded") is True,
                "The pinned phase stopped for review. See its output above and local log; "
                "do not bypass a guard or delete evidence. Exit code=" + str(code))
        return outcome["result"]
