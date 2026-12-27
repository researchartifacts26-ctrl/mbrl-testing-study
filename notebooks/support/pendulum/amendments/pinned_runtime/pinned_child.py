"""Run unchanged PETS C handoff code only in the real pinned interpreter.

Colab's kernel mounts Drive and displays/downloads files. No notebook-side
version substitution or scientific-source modification is performed here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import traceback


PHASES = ("preflight", "prepare", "profile", "first_order", "population", "status")
ORIGINAL_PAYLOAD_SHA = "2722ddb37eb2ae2505536451bf66efe05c013925e478811d24f07b608275d52e"
REQUIRED_FILES = {"frozen_payload.zip", "original_setup.py", "runtime_bootstrap.py",
                  "runtime_launcher.py", "pinned_child.py"}
PATH_KEYS = (
    "ORIGINAL_PROJECT_ROOT", "OLD_C_PROJECT_ROOT", "RECOVERY_PROJECT_ROOT",
    "HANDOFF_PROJECT_ROOT", "DIAGNOSTIC_ROOT",
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify_bundle(directory):
    directory = Path(directory)
    require(not any(p.is_symlink() for p in (directory, *directory.parents)),
            "The launcher bundle must not traverse symlinks.")
    contract = json.loads((directory / "contract.json").read_text())
    require(contract["original_payload_sha256"] == ORIGINAL_PAYLOAD_SHA,
            "This launcher is not bound to the reviewed handoff-v1 payload.")
    require(set(contract["files"]) == REQUIRED_FILES, "Incomplete launcher inventory.")
    for name, digest in contract["files"].items():
        path = directory / name
        require(Path(name).name == name and not path.is_symlink() and path.is_file(),
                "Unsafe or missing launcher bundle member: " + name)
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest,
                "A launcher bundle member changed: " + name)
    require(hashlib.sha256((directory / "frozen_payload.zip").read_bytes()).hexdigest()
            == ORIGINAL_PAYLOAD_SHA, "Frozen scientific source bundle changed.")
    return contract


def validate_request(request, contract):
    require(request.get("phase") in PHASES, "Unsupported continuation phase.")
    require(request.get("paths") == contract["paths"],
            "The existing five Drive roots must remain unchanged; no alternate campaign is allowed.")
    require(request.get("confirm_previous_c_stopped") is True,
            "Confirm that all prior writers have actually stopped before continuing.")
    require(re.fullmatch(r"[0-9a-f]{32}", str(request.get("request_id", ""))) is not None,
            "Invalid local invocation identifier.")
    expected_outcome = (Path(request["runtime_root"]) / "launcher_runs"
                        / (request["request_id"] + ".outcome.json"))
    require(Path(request["outcome_path"]) == expected_outcome,
            "Wrapper outcomes must stay in this runtime's local invocation directory.")
    if request["phase"] == "first_order":
        require(request.get("run_first_order") is True, "Block-10 continuation is not enabled.")
    if request["phase"] == "population":
        require(request.get("run_population") is True,
                "Native population continuation and possible selected HOM work are not enabled.")


def load_original_setup(directory, request):
    namespace = {"__name__": "__pets_c_original_setup__",
                 "_bundle_path": str(Path(directory) / "frozen_payload.zip")}
    namespace.update({name: Path(request["paths"][name]) for name in PATH_KEYS})
    source_path = Path(directory) / "original_setup.py"
    # Only the two Colab mount statements and the payload-loading expression
    # differ from the original notebook setup. Every scientific module is the
    # byte-identical original, checked by its own embedded inventory.
    exec(compile(source_path.read_text(), str(source_path), "exec"), namespace)
    return namespace["handoff"], namespace["HANDOFF_ARGS"]


def dispatch(handoff, arguments, request):
    phase = request["phase"]
    confirmed = request["confirm_previous_c_stopped"]
    if phase == "preflight":
        return handoff.preflight(*arguments)
    if phase == "prepare":
        return handoff.prepare_handoff(*arguments, confirm_previous_c_stopped=confirmed)
    if phase == "profile":
        return handoff.profile_handoff(*arguments, confirm_previous_c_stopped=confirmed)
    if phase == "first_order":
        return handoff.run_handoff(*arguments, stage="first_order",
                                  confirm_previous_c_stopped=confirmed, confirm_run=True)
    if phase == "population":
        return handoff.run_handoff(*arguments, stage="population",
                                  confirm_previous_c_stopped=confirmed, confirm_run=True,
                                  confirm_higher_order_work=True)
    if phase == "status":
        status = handoff.saved_status(arguments[3])
        review = handoff.export_review(arguments[3])
        return {"status": "saved_status_exported", "saved_status": status,
                "review_zip": str(review), "experiment_resumed": False}
    raise RuntimeError("Unsupported phase.")


def phase_succeeded(phase, result):
    if not isinstance(result, dict):
        return False
    expected = {"preflight": "PREFLIGHT_CHECKED_NO_EXPERIMENT",
                "prepare": "HANDOFF_VERIFIED_NO_PRODUCTION_STARTED",
                "profile": "ready", "first_order": "pending_population",
                "status": "saved_status_exported"}
    status = result.get("status")
    if phase == "population":
        # Inconclusive inference is a retained scientific outcome, not proof of
        # execution failure or evidence that the complete population is done.
        return status == "complete" or (isinstance(status, str) and status.startswith("inconclusive_"))
    return status == expected.get(phase)


def write_outcome(path, result):
    path = Path(path)
    require(not any(p.is_symlink() for p in (path, *path.parents)),
            "Local outcome path cannot traverse symlinks.")
    # This unique invocation result is not an experimental checkpoint.
    with path.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    args = parser.parse_args(argv)
    directory = Path(__file__).absolute().parent
    contract = verify_bundle(directory)
    request_path = Path(args.request).absolute()
    require(not request_path.is_symlink(), "Request cannot be a symlink.")
    request = json.loads(request_path.read_text())
    validate_request(request, contract)
    # -I does not add this script's directory to sys.path. Only after validating
    # the bundle do we expose its wrapper modules to the pinned interpreter.
    sys.path.insert(0, str(directory))
    from runtime_bootstrap import verify_current_environment
    result = {"schema": "pets_c_pinned_launcher_outcome_v1", "phase": request["phase"],
              "request_id": request["request_id"], "experiment_automatic_retry": False,
              "original_payload_sha256": ORIGINAL_PAYLOAD_SHA}
    try:
        runtime = verify_current_environment(Path(request["runtime_root"]))
        result["actual_child_runtime"] = runtime
        print("[pinned child] Python=" + runtime["python_version"]
              + "; executable=" + str(sys.executable), flush=True)
        print("[pinned child] Running the original guarded phase: " + request["phase"], flush=True)
        handoff, arguments = load_original_setup(directory, request)
        observed = dispatch(handoff, arguments, request)
        result["result"] = observed
        result["phase_succeeded"] = phase_succeeded(request["phase"], observed)
        print(json.dumps(observed, indent=2, default=str), flush=True)
        write_outcome(request["outcome_path"], result)
        if not result["phase_succeeded"]:
            print("[stopped] The phase did not pass. Evidence is retained; no automatic retry.", flush=True)
            return 2
        return 0
    except BaseException as exc:
        result.update(phase_succeeded=False,
                      wrapper_error={"type": type(exc).__name__, "message": str(exc)})
        if not Path(request["outcome_path"]).exists():
            write_outcome(request["outcome_path"], result)
        traceback.print_exc()
        return 130 if isinstance(exc, KeyboardInterrupt) else 1


if __name__ == "__main__":
    raise SystemExit(main())
