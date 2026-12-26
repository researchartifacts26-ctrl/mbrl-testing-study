#!/usr/bin/env python3
"""Reuse verified source snapshots during the unchanged FrozenLake validate CLI.

Only validation.CommitStore's read-only source is redirected to the unchanged
v1 recovery reader. Mutable validation stores, leases, caps, physical episodes,
truth calculation, and original CLI/runtime checks remain in the frozen code.
Cache reuse verifies the current source head and captured cache integrity; it
does not freshly audit already captured source ancestors. Run validation only
with its existing single-owner discipline. This adapter adds no execution timer.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.util
from pathlib import Path
import sys
import threading
import time
import uuid


VERSION = "frozenlake_cached_validation_v1"
BRIDGE_SHA256 = "49e10942f5cb9309da60df01b967db89a5e8974e8fc23dd7dc44b436bee6ae9d"
READER_SHA256 = "dca487b167f72b8510354ce5f9c92d76a848ddec4b2354daeffadaf335311383"
_scope_guard = threading.Lock()


def _file_hash(path):
    import hashlib
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def load_bridge(path):
    """Load the exact already-tested bridge; reuse its source/cache gates."""
    path = Path(path).resolve()
    if not path.is_file() or _file_hash(path) != BRIDGE_SHA256:
        raise ValueError("Use the unchanged v2 watchdog campaign bridge with the pinned SHA-256")
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("frozenlake_bridge_v2_for_validation", path)
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    if bridge.READER_SHA256 != READER_SHA256:
        raise ValueError("Pinned bridge and validation adapter disagree about the recovery reader")
    return bridge


@contextlib.contextmanager
def _cached_source_scope(context, progress):
    """Patch one module symbol, then restore it even after failed validation.

    This is an internal fixture/integration seam, not a replacement for the
    production gates in run_frozen_cli. The cache identity is used verbatim.
    """
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("Cached validation must run sequentially in the main thread")
    if not _scope_guard.acquire(blocking=False):
        raise RuntimeError("A cached validation scope is already active in this process")
    validation, original = None, None
    try:
        validation = importlib.import_module("frozenlake_revision.validation")
        storage = importlib.import_module("frozenlake_revision.storage")
        original = validation.CommitStore
        if original is not storage.CommitStore:
            raise RuntimeError("Validation CommitStore is already substituted; refuse overlapping hooks")
        reader = context["reader"]
        cache = reader.SnapshotCache(context["cache_root"], context["cache_context"], progress,
                                     chunk_commits=128)
        cached = reader.cached_store_class(original, cache)
        stores = []

        def factory(*args, **kwargs):
            if kwargs.get("readonly") is True:
                store = cached(*args, **kwargs)
                stores.append(store)
                return store
            return original(*args, **kwargs)

        validation.CommitStore = factory
        yield {"cache": cache, "source_stores": stores}
    finally:
        if validation is not None and original is not None:
            validation.CommitStore = original
        _scope_guard.release()


def run_frozen_cli(cli_args, *, bridge_path, reader_path):
    """Pass original validate arguments unchanged under one scoped read hook.

    The CLI remains responsible for subject loading, runtime/preflight gates,
    ownership, selection, frozen validation cap, and both kinds of validation.
    No timeout wraps physical validation. Source acquisition is synchronous,
    as in the original CLI; the bridge's analysis watchdog is not repurposed
    around validation because validation can execute real episodes.
    """
    began, cpu_began = time.perf_counter(), time.process_time()
    cli_args = list(cli_args)
    if cli_args and cli_args[0] == "--":
        cli_args = cli_args[1:]
    if not cli_args or cli_args[0] != "validate":
        raise ValueError("Cached validation accepts only original CLI arguments beginning with validate")
    pick = argparse.ArgumentParser(add_help=False)
    for name in ("package-root", "project-root", "local-root", "config", "registry"):
        pick.add_argument("--" + name, required=True)
    chosen, _ = pick.parse_known_args(cli_args)
    bridge = load_bridge(bridge_path)
    reader = bridge.load_reader(reader_path)
    config = reader.read_json(chosen.config)
    context = bridge.load_context(reader=reader, package_root=chosen.package_root,
        project_root=chosen.project_root, local_work_root=chosen.local_root,
        campaign_id=config["campaign_id"])
    if config != context["manifest"]["definition"]["config"]:
        raise ValueError("Validation configuration differs from the frozen campaign")
    if reader.read_json(chosen.registry) != context["manifest"]["definition"]["registry"]:
        raise ValueError("Validation registry differs from the frozen campaign")
    cli = importlib.import_module("frozenlake_revision.cli")
    validation = importlib.import_module("frozenlake_revision.validation")
    for module, name in ((cli, "cli.py"), (validation, "validation.py")):
        if Path(module.__file__).resolve() != context["source_root"] / name:
            raise ValueError("Imported validation code is not the verified frozen package")

    invocation_id = uuid.uuid4().hex
    receipt_path = context["receipt_root"] / (invocation_id + ".cached_validation.json")
    lock = context["local"] / "analysis_recovery_locks" / (context["manifest"]["fingerprint"] + ".lock")
    receipt = {
        "schema": VERSION, "invocation_id": invocation_id, "stage": "validate",
        "started_at_utc": bridge.utc_now(), "status": "running",
        "adapter_sha256": _file_hash(__file__), "bridge_sha256": BRIDGE_SHA256,
        "reader_sha256": READER_SHA256,
        "campaign_fingerprint": context["manifest"]["fingerprint"],
        "input_hashes": context["input_hashes"], "cache_context": context["cache_context"],
        "runtime_gate_context": context["runtime"],
        "full_runtime_and_preflight_checks": "unchanged frozen CLI",
        "original_cli_arguments_preserved": True,
        "original_cli_arguments_sha256": reader.checksum(reader.json_bytes(cli_args)),
        "substituted_symbol": "frozenlake_revision.validation.CommitStore (readonly source only)",
        "mutable_validation_store": "original frozen CommitStore",
        "source_files_modified": False, "native_training_modified": False,
        "validation_logic_or_budgets_modified": False, "execution_parallelized": False,
        "cache_semantics": "verified current source head and captured cache; no fresh audit of cached ancestors",
        "source_acquisition_supervised": False, "physical_validation_deadline_added": False,
        "accounting_scope": "containing validation orchestration; includes original CLI and validation costs",
        "add_to_child_cli_or_validation_wall_seconds": False,
        "intrinsic_native_framework_efficiency": False,
        "execution_counter_source": "unchanged original CLI command and validation receipts",
        "phase_seconds": {"identity_and_setup": time.perf_counter() - began},
    }
    reader.write_json(receipt_path.with_suffix(".started.json"), receipt)
    progress = reader.Progress(interval=30)
    scope = None
    error = None
    try:
        with reader.local_lock(lock), progress, _cached_source_scope(context, progress) as scope:
            native_started = time.perf_counter()
            try:
                code = cli.main(cli_args)
            finally:
                receipt["phase_seconds"]["original_cli_inclusive"] = time.perf_counter() - native_started
            if context["input_hashes"] != {
                    "manifest.json": _file_hash(context["campaign"] / "manifest.json"),
                    "expected_units.json": _file_hash(context["expected_path"])}:
                raise ValueError("Frozen campaign metadata changed during validation")
            receipt.update(status="complete" if code == 0 else "returned_nonzero", returncode=code)
            return code
    except BaseException as exc:
        error = exc
        receipt.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                       exception_type=type(exc).__name__)
        raise
    finally:
        if scope is not None:
            receipt["source_snapshots"] = scope["cache"].captures
            receipt["cache_recoveries"] = scope["cache"].recoveries
            receipt["source_recovery"] = [{"unit": store.directory.name,
                "report": store.recovery_report} for store in scope["source_stores"]]
        with progress.guard:
            receipt["cache_counters"] = {key: progress.values[key] for key in
                ("verified_new_commits", "cached_commits", "durable_chunks", "snapshots_returned")}
        receipt.update(finished_at_utc=bridge.utc_now(), wall_seconds=time.perf_counter() - began,
                       cpu_seconds=time.process_time() - cpu_began,
                       timing_exclusions=["publication of this final adapter receipt"],
                       scoped_store_hook_restored=validation.CommitStore is importlib.import_module(
                           "frozenlake_revision.storage").CommitStore)
        try:
            reader.write_json(receipt_path, receipt)
        except BaseException as publication_error:
            if error is None:
                raise
            print("Cached validation receipt publication failed: " + type(publication_error).__name__,
                  file=sys.stderr, flush=True)
        else:
            bridge.emit("cached_validation_receipt", status=receipt["status"], receipt_path=str(receipt_path))


def main(argv=None):
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bridge-path", default=str(here / "frozenlake_campaign_bridge.py"))
    parser.add_argument("--reader-path", default=str(here / "frozenlake_analysis_recovery.py"))
    parser.add_argument("original_cli_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    return run_frozen_cli(args.original_cli_args, bridge_path=args.bridge_path, reader_path=args.reader_path)


if __name__ == "__main__":
    raise SystemExit(main())
