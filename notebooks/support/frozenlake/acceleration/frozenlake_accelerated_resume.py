"""Versioned orchestration around the unchanged FrozenLake campaign CLI.

Native acceleration is restricted to verified calls of the original trainer.
The existing analysis supervisor and all scientific CLI gates remain active.
This launcher is single-owner; local locks do not coordinate Colab machines.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import uuid


VERSION = "frozenlake_accelerated_resume_v1"
BRIDGE_SHA256 = "49e10942f5cb9309da60df01b967db89a5e8974e8fc23dd7dc44b436bee6ae9d"
READER_SHA256 = "dca487b167f72b8510354ce5f9c92d76a848ddec4b2354daeffadaf335311383"
VALIDATION_SHA256 = "b03a89c4bc5b727a6b86e6d6d8f88d9a265b151457946a2cee8f7ceffb62c8b7"
HERE = Path(__file__).resolve().parent


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def emit(event, **fields):
    print(json.dumps({"event": event, "at_utc": utc_now(), **fields}, ensure_ascii=False,
                     allow_nan=False), flush=True)


def verify_extension():
    manifest_path = HERE / "extension_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("release_id") != "dynaq_frozenlake_accelerated_resume_20261114_v1":
        raise ValueError("Unexpected engineering extension release")
    paths = set()
    for row in manifest["files"]:
        path = (HERE / row["path"]).resolve()
        if not path.is_relative_to(HERE) or row["path"] in paths or file_hash(path) != row["sha256"]:
            raise ValueError("Engineering extension integrity failure: " + row["path"])
        paths.add(row["path"])
    if Path(__file__).name not in paths:
        raise ValueError("The launcher is missing from its engineering identity")
    return file_hash(manifest_path)


def load_module(name, path, expected=None):
    path = Path(path).resolve()
    if expected is not None and file_hash(path) != expected:
        raise ValueError("Unexpected helper identity: " + path.name)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_context(args):
    bridge = load_module("frozenlake_resume_bridge", args.bridge_path, BRIDGE_SHA256)
    reader = bridge.load_reader(args.reader_path)
    config = reader.read_json(args.config)
    context = bridge.load_context(reader=reader, package_root=args.package_root,
        project_root=args.project_root, local_work_root=args.local_root,
        campaign_id=config["campaign_id"])
    if context["manifest"]["definition"]["config"] != config:
        raise ValueError("Continuation config differs from the frozen campaign")
    if reader.read_json(args.registry) != context["manifest"]["definition"]["registry"]:
        raise ValueError("Continuation registry differs from the frozen campaign")
    from frozenlake_revision import cli
    if Path(cli.__file__).resolve() != context["source_root"] / "cli.py":
        raise ValueError("Imported CLI does not belong to the verified package")
    context.update(config=config, bridge=bridge, cli=cli)
    return context


def receipt_root(context):
    path = (context["project"] / "artifacts/dynaq_frozenlake/native_acceleration" /
            context["campaign_id"] / "executions")
    context["reader"].guard_persistent_output(path, context["project"],
                                            context["campaign"], context["package"])
    return path


def make_supplement(analysis_directory, context):
    costs = load_module("frozenlake_resume_profile_costs", HERE / "frozenlake_profile_costs.py")
    destination = (context["project"] / "statistical_analysis/dynaq_frozenlake" /
                   context["campaign_id"] / "execution_profiles" /
                   (Path(analysis_directory).name + "_" + uuid.uuid4().hex[:12]))
    result = costs.supplement(analysis_directory, receipt_root(context), destination)
    emit("execution_profile_costs_complete", output_directory=str(destination),
         original_efficiency_tables="unstratified actual costs; use this qualification for efficiency RQ")
    return result, destination


@contextmanager
def observed_startup_phases(cli):
    original = cli._CommandTiming.phase
    watched = {"runtime_check", "subject_setup_and_historical_inventory", "input_and_history_loading",
               "environment_conformance", "campaign_identity_and_persistence", "aggregation"}

    @contextmanager
    def phase(timing, name):
        began = time.perf_counter()
        if name in watched:
            emit("campaign_phase_started", phase=name)
        try:
            with original(timing, name):
                yield
        finally:
            if name in watched:
                emit("campaign_phase_returned", phase=name, observed_wall_seconds=time.perf_counter() - began,
                     additive_to_command_cost=False)
    cli._CommandTiming.phase = phase
    try:
        yield
    finally:
        cli._CommandTiming.phase = original


def run_gate(args):
    extension_hash = verify_extension()
    context = load_context(args)
    # This is the same dependency gate used by production, not only the small
    # separate profiling environment used for the initial engineering evidence.
    context["cli"]._runtime_check(context["config"])
    acceleration = load_module("frozenlake_native_acceleration", HERE / "frozenlake_native_acceleration.py")
    gates = (context["project"] / "artifacts/dynaq_frozenlake/native_acceleration" /
             context["campaign_id"] / "gates")
    context["reader"].guard_persistent_output(gates, context["project"], context["campaign"], context["package"])
    gate = acceleration.run_production_gate(package_root=context["package"], checks_root=HERE / "checks",
        profile_evidence_dir=Path(args.profile_evidence_dir), gates_root=gates)
    result = {"schema": VERSION, "status": "passed", "gate_receipt": str(gate),
              "gate_sha256": file_hash(gate), "extension_manifest_sha256": extension_hash,
              "campaign_id": context["campaign_id"],
              "campaign_fingerprint": context["manifest"]["fingerprint"],
              "baseline_scientific_source_unchanged": True,
              "compatibility_scope": "native trainer optimization; tested complete planning/episode boundaries",
              "profile_evidence_directory": str(Path(args.profile_evidence_dir).resolve()),
              "production_started": False}
    # Immutable amendment records the old scientific identity and new active
    # execution code together without changing the existing campaign manifest.
    context["reader"].write_json(Path(gate).parent / "campaign_amendment.json", result)
    target = Path(args.result_json).resolve()
    if not target.is_relative_to(context["local"]):
        raise ValueError("Gate handoff must be in the local work directory")
    context["reader"].write_json(target, result)
    emit("native_acceleration_gate_passed", **result)
    return 0


def parse_original(cli_args):
    values = list(cli_args)
    if values and values[0] == "--":
        values = values[1:]
    if not values or values[0] not in {"run", "validate"}:
        raise ValueError("Pass the unchanged run or validate CLI arguments after --")
    parser = argparse.ArgumentParser(add_help=False)
    for key in ("package-root", "project-root", "local-root", "config", "registry"):
        parser.add_argument("--" + key, required=True)
    chosen, _ = parser.parse_known_args(values)
    return values, chosen


def run_campaign(args):
    extension_hash = verify_extension()
    cli_args, chosen = parse_original(args.cli_args)
    chosen.bridge_path, chosen.reader_path = args.bridge_path, args.reader_path
    emit("continuation_identity_check_started", stage=args.stage)
    context = load_context(chosen)
    emit("continuation_identity_check_passed", campaign_id=context["campaign_id"], stage=args.stage)
    if cli_args[0] != args.stage:
        raise ValueError("Wrapper stage and original CLI stage differ")
    if args.stage == "validate":
        validation = load_module("frozenlake_cached_validation", HERE / "frozenlake_cached_validation.py",
                                 VALIDATION_SHA256)
        emit("validation_execution_profile", profile="source_snapshot_cache_v1",
             physical_validation_logic="unchanged", budgets="unchanged")
        with observed_startup_phases(context["cli"]):
            return validation.run_frozen_cli(cli_args, bridge_path=args.bridge_path, reader_path=args.reader_path)

    if not args.gate_receipt or not args.profile_evidence_dir:
        raise ValueError("Accelerated continuation requires the production-venv gate receipt and profile evidence")
    amendment = context["reader"].read_json(Path(args.gate_receipt).parent / "campaign_amendment.json")
    if (amendment["campaign_fingerprint"] != context["manifest"]["fingerprint"] or
            amendment["extension_manifest_sha256"] != extension_hash or
            amendment["gate_sha256"] != file_hash(args.gate_receipt)):
        raise ValueError("Acceleration amendment does not match this gate, code and frozen campaign")
    acceleration = load_module("frozenlake_native_acceleration", HERE / "frozenlake_native_acceleration.py")
    bridge = context["bridge"]
    original_analysis = bridge.analyze_with_cache
    outputs = []

    def analyzed(**kwargs):
        result = original_analysis(**kwargs)
        _, output = make_supplement(result["output_directory"], context)
        outputs.append(str(output))
        return result

    runner_identity = {"schema": VERSION, "launcher_sha256": file_hash(__file__),
        "extension_manifest_sha256": extension_hash, "bridge_sha256": BRIDGE_SHA256,
        "reader_sha256": READER_SHA256, "campaign_id": context["campaign_id"],
        "campaign_fingerprint": context["manifest"]["fingerprint"],
        "original_cli_arguments_sha256": context["reader"].checksum(context["reader"].json_bytes(cli_args)),
        "native_execution_parallelized": False,
        "validation_cost_qualification": "separate actual costs; original and cached source reads must not be pooled as homogeneous efficiency"}
    local_lock = context["local"] / "campaign_execution_locks" / (context["manifest"]["fingerprint"] + ".lock")
    try:
        bridge.analyze_with_cache = analyzed
        with context["reader"].local_lock(local_lock), observed_startup_phases(context["cli"]):
            with acceleration.verified_acceleration_scope(package_root=context["package"], checks_root=HERE / "checks",
                    profile_evidence_dir=Path(args.profile_evidence_dir), gate_receipt=Path(args.gate_receipt),
                    receipts_root=receipt_root(context), runner_identity=runner_identity):
                return bridge.run_frozen_cli(cli_args, reader_path=args.reader_path,
                    analysis_readers=args.analysis_readers,
                    analysis_stall_seconds=args.analysis_stall_seconds,
                    analysis_stop_grace_seconds=args.analysis_stop_grace_seconds)
    finally:
        bridge.analyze_with_cache = original_analysis
        if outputs:
            emit("qualified_efficiency_exports", output_directories=outputs,
                 native_training_budgets_changed=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    gate = sub.add_parser("gate")
    for key in ("package-root", "project-root", "local-root", "config", "registry", "profile-evidence-dir", "result-json"):
        gate.add_argument("--" + key, required=True)
    for part in (gate,):
        part.add_argument("--bridge-path", required=True)
        part.add_argument("--reader-path", required=True)
    for stage in ("run", "validate"):
        p = sub.add_parser(stage)
        p.add_argument("--bridge-path", required=True)
        p.add_argument("--reader-path", required=True)
        p.add_argument("--gate-receipt")
        p.add_argument("--profile-evidence-dir")
        p.add_argument("--analysis-readers", type=int, default=1)
        p.add_argument("--analysis-stall-seconds", type=float, default=600)
        p.add_argument("--analysis-stop-grace-seconds", type=float, default=2)
        p.add_argument("cli_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.stage == "gate":
        return run_gate(args)
    return run_campaign(args)


if __name__ == "__main__":
    raise SystemExit(main())
