"""Prepare the exact saved μPRL controller and two existing evaluation assets.

Run in the launcher's dedicated Python 3.13 child process. This module installs
no dependencies, changes no study files, trains no controller, and runs no
production episode. The original recovery performs one declared reset and
one no-op development step. All subsequent checks use saved observations.
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import platform
import stat
import sys
import time
from fractions import Fraction
from pathlib import Path


REQUIRED_VERSIONS = {
    "torch": "2.14.1+cu130", "numpy": "2.4.6", "gym": "0.23.1",
    "Box2D": "2.3.10", "scipy": "1.17.0",
}
FROZEN_RUNTIME_KEYS = ("torch", "numpy", "gym", "Box2D")
ADAPTER_SHA256 = "143a8ffe4b112758c602be8bd8c1b9df12379753713f18f19fafc679e065dc4f"
SOURCE_ID = "88e8e479f53a4cc19ea9cc7d75390ffbba9e9a9027632ea5c825d4cab741aa37"
STUDY_FINGERPRINT = "0d08f21e541a70e8942633790ec92ee87bd4b046c513e68ccb12114d88f03358"
SUBJECT_ID = "muzero_lunarlander_2a58726bd07b30d05b1d"
ORIGINAL = "f85e09ee0712fca534ba9277f339dc75a2e1784b1201500f2e5b9c1374916c9a"
MUTANT = "bfec06d1c2499b58883b6181f57fad2634f971a8448b92c920ebea0286977963"
SDF_METADATA_ONLY = "7b99fb7cb426ed44e6a0310d261b3f89c24609465f0ebc5500c53d3c80791c63"
NETWORK_IDS = (ORIGINAL, MUTANT)
WEIGHT_PINS = {
    ORIGINAL: "7bb24c8248b36ab0e1b270ce0b80853b36d154b52e0b58801fbf3c470f1b6b95",
    MUTANT: "5dfed961237b61c8454607b862c0cf2e4d2c47eebf5e0bc78a573688a0092610",
}


class RuntimePreparationError(RuntimeError):
    """Stop before any production attempt when the runtime is not verified."""


def _need(condition, message):
    if not condition:
        raise RuntimePreparationError(message)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _same(left, right):
    return _canonical(left) == _canonical(right)


def _regular_file(path, label):
    path = Path(path)
    _need(path.is_absolute(), label + " must be an absolute path")
    # A symlink in a local staged path can redirect checks or later imports.
    for part in (path, *path.parents):
        _need(not part.is_symlink(), label + " contains a symbolic link")
    try:
        info = path.stat()
    except OSError as exc:
        raise RuntimePreparationError(label + " is unavailable: " + str(path)) from exc
    _need(stat.S_ISREG(info.st_mode), label + " is not a regular file")
    return path


def _file_hash(path, label="file", maximum=64 * 1024 * 1024):
    path = _regular_file(path, label)
    before = path.stat()
    _need(before.st_size <= maximum, label + " exceeds the bounded input size")
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    after = path.stat()
    _need((before.st_size, before.st_mtime_ns, before.st_ino) ==
          (after.st_size, after.st_mtime_ns, after.st_ino), label + " changed while read")
    return value.hexdigest()


def _validate_baseline(baseline):
    _need(isinstance(baseline, dict) and baseline.get("schema") ==
          "lunar_muprl_six_pair_approved_cap1201_v1", "Unexpected baseline schema")
    manifest = baseline.get("manifest", {})
    _need(manifest.get("source", {}).get("source_id") == SOURCE_ID,
          "Baseline scientific source identity differs")
    _need(manifest.get("study_fingerprint") == STUDY_FINGERPRINT and
          manifest.get("subject_id") == SUBJECT_ID, "Baseline study/subject identity differs")
    _need(baseline.get("runtime_versions") ==
          {k: REQUIRED_VERSIONS[k] for k in FROZEN_RUNTIME_KEYS},
          "Baseline frozen dependency versions differ")
    _need(set(baseline.get("assets", {})) == {ORIGINAL, MUTANT, SDF_METADATA_ONLY},
          "Baseline assets differ from the three block-10 metadata records")
    for key, value in WEIGHT_PINS.items():
        _need(baseline["assets"][key].get("inference_weights_sha256") == value,
              "Baseline native inference weights differ")
    return manifest


def verify_source(package_root, baseline):
    """Hash the exact frozen 23-file source inventory before importing it."""
    manifest = _validate_baseline(baseline)
    root = Path(package_root)
    _need(root.is_absolute() and root.is_dir() and not root.is_symlink(),
          "Use the absolute staged package directory")
    expected = manifest["source"].get("files", {})
    _need(isinstance(expected, dict) and len(expected) == 23 and _digest(expected) == SOURCE_ID,
          "Frozen source inventory is incomplete or self-inconsistent")
    actual = {}
    for subdirectory in ("src", "vendor"):
        for path in sorted((root / subdirectory).rglob("*")):
            if path.suffix in {".py", ".json"} and "__pycache__" not in path.parts:
                _need(path.is_file(), "Non-regular source inventory entry")
                relative = path.relative_to(root).as_posix()
                _need(relative in expected, "Additional unverified scientific source: " + relative)
                actual[relative] = _file_hash(path, "scientific source", 4 * 1024 * 1024)
    _need(actual == expected, "Scientific package files do not match the saved study")
    return {"source_id": SOURCE_ID, "file_count": len(actual), "files": actual,
            "package_root": str(root.resolve()), "passed": True}


def verify_dependencies():
    """Read-only exact-version checks; the launcher owns any isolated setup."""
    _need(sys.version_info[:2] == (3, 13),
          "Continuation requires Python 3.13; prepare a matched child interpreter")
    metadata = {}
    missing = []
    for package, expected in REQUIRED_VERSIONS.items():
        try:
            actual = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            missing.append(package + "==" + expected)
            continue
        metadata[package] = actual
        _need(actual == expected, "Dependency differs: " + package + "=" + actual +
              "; required " + expected + ". No production work was started.")
    _need(not missing, "Missing dependencies: " + ", ".join(missing))
    modules = {name: importlib.import_module(name) for name in REQUIRED_VERSIONS}
    for name, module in modules.items():
        _need(str(getattr(module, "__version__", "")) == REQUIRED_VERSIONS[name],
              "Imported " + name + " differs from its pinned package metadata")
    return modules, {
        "versions": metadata, "python_version": platform.python_version(),
        "python_executable": sys.executable, "python_minor_matches": True,
        "historical_final_python_version": "3.13.16",
        "python_patch_differs_from_last_invocation": platform.python_version() != "3.13.16",
        "scipy_pin_basis": "Declared continuation statistics version; historical SciPy version was not recorded",
    }


def _activate_package(package_root, source_receipt):
    root = Path(package_root).resolve()
    source = root / "src"
    for name, module in tuple(sys.modules.items()):
        if name == "lunar_revision" or name.startswith("lunar_revision."):
            path = getattr(module, "__file__", None)
            _need(path is not None, "Previously imported lunar_revision module has no source path")
            path = Path(path).resolve()
            _need(path.is_relative_to(root), "Another scientific package is already loaded")
            relative = path.relative_to(root).as_posix()
            _need(relative in source_receipt["files"] and
                  _file_hash(path, "loaded scientific source") == source_receipt["files"][relative],
                  "Loaded scientific module is outside the frozen source inventory")
    sys.dont_write_bytecode = True
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    importlib.invalidate_caches()
    return importlib.import_module("lunar_revision.config")


def _check_config(config, config_module, manifest, work_root, baseline):
    _need(isinstance(config, dict), "Configuration must be a mapping")
    _need(config.get("device", "cpu") == "cpu", "This verified continuation uses CPU execution")
    _need(config.get("allow_native_learning") is False, "New native learning must remain disabled")
    _need(config.get("subject", {}).get("trust_checkpoint_pickle", False) is False,
          "Unsafe checkpoint pickle loading is not enabled")
    _need(type(config.get("cpu_threads")) is int and config["cpu_threads"] == 1,
          "The frozen one-thread CPU configuration is required")
    _need(config.get("worker_count") == 1 and config.get("worker_index") == 0,
          "The targeted continuation requires one worker with its original unit identity")
    _need(config.get("native", {}).get("active_training_blocks") == [10],
          "Only block 10 may be selected for this continuation")
    _need(_same(config_module.scientific_config(config), manifest["scientific_config"]),
          "Scientific configuration differs from the saved study")
    local = Path(work_root)
    _need(local.is_absolute(), "Runtime work root must be absolute")
    for part in (local, *local.parents):
        _need(not part.is_symlink(), "Runtime work root contains a symbolic link")
    local = local.resolve()
    for name in ("study_root", "analysis_root"):
        protected = Path(baseline[name]).resolve()
        _need(not local.is_relative_to(protected) and not protected.is_relative_to(local),
              "Runtime staging overlaps a saved study or analysis directory")
    _need(not local.is_relative_to(Path(config_module.__file__).resolve().parents[2]),
          "Runtime staging must be outside the immutable scientific package")
    return local


def _set_cpu_execution(torch):
    _need(torch.get_default_dtype() == torch.float32,
          "Unexpected default dtype; float32 is required")
    if hasattr(torch, "get_default_device"):
        _need(torch.get_default_device().type == "cpu", "Default tensor device must be CPU")
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError as exc:
            raise RuntimePreparationError("Start a fresh child process before changing inter-op threads") from exc
    _need(torch.get_num_threads() == 1 and torch.get_num_interop_threads() == 1,
          "The single-thread CPU settings were not applied")


def _verify_subject(subject, manifest):
    observed = subject.subject_manifest
    expected = manifest["subject"]
    for key in ("subject_id", "identity", "controller_id", "controller", "precision", "torch_version"):
        _need(_same(observed.get(key), expected.get(key)), "Restored subject differs: " + key)
    _need(subject.subject_id == SUBJECT_ID and str(subject.device) == "cpu" and
          observed.get("device") == "cpu" and observed.get("weights_strictly_loaded") is True,
          "Subject was not strictly restored on CPU")
    _need(observed.get("checkpoint", {}).get("staged_sha256") ==
          expected["identity"]["checkpoint_sha256"], "Restored base checkpoint differs")
    preflight = observed.get("environment_preflight", {})
    _need(preflight.get("status") == "verified_reset_and_one_step" and
          preflight.get("development_physical_steps") == 1 and
          preflight.get("production_repetition") is False,
          "Unexpected recovery preflight scope")
    _need(_same(preflight, expected.get("environment_preflight")),
          "The saved one-reset/one-step environment probe no longer matches exactly")
    return {"passed": True, "subject_id": SUBJECT_ID,
            "controller_id": observed["controller_id"], "checkpoint_sha256": observed["identity"]["checkpoint_sha256"],
            "environment_preflight_exact_match": True, "environment_preflight": copy.deepcopy(preflight),
            "physical_environment_steps": 1, "production_episodes": 0}


def _validate_observations(observations, baseline, np):
    _need(_same(observations, baseline["observations"]), "Parity observations differ from the saved evidence")
    _need(isinstance(observations, list) and len(observations) == 8,
          "Use exactly the eight captured real observations")
    for observation in observations:
        array = np.asarray(observation, dtype=np.float32)
        _need(array.shape in {(8,), (1, 1, 8)} and bool(np.isfinite(array).all()),
              "Invalid saved parity observation")
    return {"count": 8, "sha256": _digest(observations),
            "provenance": copy.deepcopy(baseline["observation_provenance"])}


def _validate_assets(assets, baseline, work_root):
    _need(isinstance(assets, dict) and set(assets) == set(baseline["assets"]),
          "Prepared assets do not match the approved block-10 identities")
    for key, asset in assets.items():
        pin = baseline["assets"][key]
        _need(isinstance(asset, dict) and asset.get("status") == "complete" and
              asset.get("training_instance_id") == key and _same(asset.get("spec"), pin["spec"]),
              "Existing native asset metadata differs: " + key)
        for field in ("checkpoint_sha256", "inference_weights_sha256"):
            _need(asset.get(field) == pin[field], "Native asset hash metadata differs: " + key)
        if key in NETWORK_IDS:
            _need(asset.get("inference_weights") == "inference_weights.pt",
                  "Unexpected native inference filename")
            path = Path(asset["root"]) / asset["inference_weights"]
            _need(path.is_absolute() and path.resolve().is_relative_to(work_root),
                  "Native inference weights must be staged inside the local work root")
            _need(_file_hash(path, "staged native inference weights") == WEIGHT_PINS[key],
                  "Staged native inference weights differ: " + key)
    # Keep this JSON-only: caller's asset preparation has the full metadata/hash receipts.
    return json.loads(_canonical(assets))


def _fisher_exact_fraction(x_count, y_count, n=10):
    total_success = x_count + y_count
    low, high = max(0, total_success - n), min(n, total_success)
    denominator = math.comb(2 * n, total_success)
    probabilities = {
        k: Fraction(math.comb(n, k) * math.comb(n, total_success - k), denominator)
        for k in range(low, high + 1)
    }
    observed = probabilities[x_count]
    return sum((p for p in probabilities.values() if p <= observed), Fraction(0))


def _binomial_exact_fraction(b, c):
    total = b + c
    if not total:
        return Fraction(1)
    threshold = math.comb(total, b)
    numerator = sum(math.comb(total, k) for k in range(total + 1)
                    if math.comb(total, k) <= threshold)
    return Fraction(numerator, 2 ** total)


def verify_binary_statistics(paired_binary_evidence):
    """Exhaust the 286 possible 10-pair count tables, without experiment data."""
    comparisons = 0
    maximum_error = 0.0
    alpha = Fraction(1, 20)
    for both in range(11):
        for original_only in range(11 - both):
            for mutant_only in range(11 - both - original_only):
                neither = 10 - both - original_only - mutant_only
                left = [True] * both + [True] * original_only + [False] * mutant_only + [False] * neither
                right = [True] * both + [False] * original_only + [True] * mutant_only + [False] * neither
                observed = paired_binary_evidence(left, right, 0.05)
                fisher = _fisher_exact_fraction(both + original_only, both + mutant_only)
                paired = _binomial_exact_fraction(mutant_only, original_only)
                for field, exact in (("fisher_p_value", fisher), ("paired_mcnemar_p_value", paired)):
                    value = float(observed[field])
                    error = abs(value - float(exact))
                    _need(math.isfinite(value) and error <= 1e-12,
                          "Pinned statistics disagree with exact combinatorial probabilities")
                    maximum_error = max(maximum_error, error)
                weaker = original_only > mutant_only
                _need(observed["excluded_original_weaker"] == weaker and
                      observed["native_pair_killed"] == (not weaker and fisher < alpha) and
                      observed["paired_sensitivity_killed"] == (mutant_only > original_only and paired < alpha),
                      "Pinned statistics changed a μPRL ten-case decision")
                comparisons += 1
    _need(comparisons == 286, "Incomplete statistics verification")
    return {"passed": True, "scipy_version": REQUIRED_VERSIONS["scipy"],
            "contingency_tables_checked": comparisons, "matched_cases_per_suite": 10,
            "maximum_absolute_p_value_error": maximum_error,
            "decision_comparisons": "All native Fisher and paired McNemar decisions at alpha=0.05",
            "scope": "Complete binary count-table domain for the unchanged ten-case suites; no historical SciPy version claim"}


def _load_adapter(adapter_path):
    path = Path(adapter_path)
    _need(_file_hash(path, "runtime adapter", 128 * 1024) == ADAPTER_SHA256,
          "Runtime adapter differs from the saved verified parser-patched source")
    name = "_muprl_exact_acceleration_143a8ffe"
    _need(name not in sys.modules, "Prepare the runtime once per fresh child process")
    spec = importlib.util.spec_from_file_location(name, path)
    _need(spec is not None and spec.loader is not None, "Could not load the exact runtime adapter")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        _need(module.ADAPTER_VERSION == "1.0.2" and module.adapter_sha256() == ADAPTER_SHA256,
              "Imported runtime adapter identity differs")
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def _parity_and_cache(subject, native_networks, observations, adapter, network_cache, assets, progress=None):
    """Prove each weight set, then retain exactly the proven adapted clones."""
    _need(isinstance(network_cache, dict) and not network_cache,
          "Pass an empty explicit network cache to preparation")
    _need(set(native_networks) == set(NETWORK_IDS), "Exactly two native networks are required")
    base = subject.network
    reports = {}
    owner_network = None
    try:
        for identity, network in [("base", base), *((key, native_networks[key]) for key in NETWORK_IDS)]:
            subject.network = network
            if progress:
                progress({"phase": "cached_observation_parity", "network": identity,
                          "physical_environment_steps": 0})
            owner_network = network
            report = adapter.validate_and_install(subject, observations, ["clean"], benchmark_repeats=1)
            _need(report.get("passed") is True and report.get("status") == "verified_exact_observed_parity" and
                  report.get("physical_environment_steps") == 0 and
                  report.get("weights_and_configuration_unchanged") is True and
                  report.get("matched_comparisons") == 10 and report.get("total_comparisons") == 10 and
                  report.get("receipt", {}).get("identity", {}).get("runtime", {}).get("device") == "cpu",
                  "Exact CPU reference/adapter parity was not established")
            reports[identity] = report
            adapter.uninstall(subject)
            owner_network = None
        subject.network = base
        owner_network = base
        installed = adapter.install(subject)
        _need(installed["backend_identity"] == reports["base"]["receipt"]["backend_identity"],
              "Final base runtime differs from its parity proof")
        prepared = {}
        native_receipts = {}
        for identity in NETWORK_IDS:
            # The exact adapter explicitly supports native deep clones: the
            # shared bounded-integrity token and direct wrapper forwards survive.
            clone = subject.clone_network()
            clone.load_state_dict(native_networks[identity].state_dict(), strict=True)
            clone.eval()
            subject.network = clone
            actual = adapter._describe(subject)
            proof = reports[identity]["receipt"]
            _need(actual["backend_identity"] == proof["backend_identity"],
                  "Prepared native cache differs from its exact observed parity proof")
            prepared[identity] = clone
            native_receipts[identity] = {
                "passed": True, "backend_identity": actual["backend_identity"],
                "inference_weights_sha256": assets[identity]["inference_weights_sha256"],
                "network_weights_sha256": actual["identity"]["weights_sha256"],
                "device": "cpu", "precision": "float32", "cached_network_loads": 1,
                "source_network": identity,
            }
            subject.network = base
        network_cache.update(prepared)
        return reports, native_receipts, installed
    except BaseException:
        # Always uninstall against the subject/network that currently owns a
        # registered token before restoring the resident base network.
        if owner_network is not None:
            subject.network = owner_network
        adapter.uninstall(subject)
        subject.network = base
        network_cache.clear()
        raise
    finally:
        subject.network = base


def prepare(config, package_root, adapter_path, assets, observations, work_root,
            *, baseline, network_cache, progress=None):
    """Return (subject, JSON receipt); fill two verified native cache entries.

    All new files belong to the launcher's local work root. Study and analysis
    roots are never passed to a writable scientific object by this function.
    Existing metadata/checkpoint preparation belongs to the guarded worker.
    """
    started = time.perf_counter()
    manifest = _validate_baseline(baseline)
    _need(isinstance(network_cache, dict) and not network_cache,
          "A fresh empty network_cache mapping is required")
    source_receipt = verify_source(package_root, baseline)
    _need(_file_hash(Path(adapter_path), "runtime adapter", 128 * 1024) == ADAPTER_SHA256,
          "Unexpected runtime adapter")
    modules, dependency_receipt = verify_dependencies()
    config_module = _activate_package(package_root, source_receipt)
    local = _check_config(config, config_module, manifest, work_root, baseline)
    observation_receipt = _validate_observations(observations, baseline, modules["numpy"])
    prepared_assets = _validate_assets(assets, baseline, local)
    _set_cpu_execution(modules["torch"])
    native_statistics = importlib.import_module("lunar_revision.native_statistics")
    statistics_receipt = verify_binary_statistics(native_statistics.paired_binary_evidence)
    subject_module = importlib.import_module("lunar_revision.subject")
    profile = copy.deepcopy(config["subject"])
    profile["source_root"] = str(Path(package_root).resolve() / "vendor" / "muzero_general_0825bd")
    profile["trust_checkpoint_pickle"] = False
    profile["horizon"] = config["horizon"]
    profile["performance_threshold"] = float(config["oracle"]["legacy_threshold"])
    profile["primary_oracle"] = "physical_terminal"
    agents_root = config_module.resolve_agents_root(config)
    if progress:
        progress({"phase": "base_restore_and_declared_one_step_preflight", "production_episodes": 0})
    subject = subject_module.recover_subject(
        agents_root, local / "restored", profile, device="cpu", progress=progress, purpose="preflight")
    subject_receipt = _verify_subject(subject, manifest)
    native_learning = importlib.import_module("lunar_revision.native_learning")
    native_networks = {
        key: native_learning.load_asset_network(subject, prepared_assets[key]) for key in NETWORK_IDS
    }
    adapter = _load_adapter(adapter_path)
    reports, native_receipts, installed = _parity_and_cache(
        subject, native_networks, observations, adapter, network_cache, prepared_assets, progress)
    # Keep only the two ready-to-use cache networks; no optimizer/replay objects.
    del native_networks
    receipt = {
        "schema": "lunar_muprl_runtime_v1", "passed": True,
        "execution_device": "cpu", "native_learning_enabled": False,
        "new_controller_training_episodes": 0, "new_controller_optimizer_updates": 0,
        "production_episodes_during_preparation": 0, "development_resets": 1,
        "development_physical_steps": 1, "parity_physical_environment_steps": 0,
        "single_worker": True, "cpu_threads": 1, "torch_interop_threads": 1,
        "source": source_receipt, "dependencies": dependency_receipt,
        "subject_verification": subject_receipt, "statistics_verification": statistics_receipt,
        "saved_observations": observation_receipt, "prepared_assets": prepared_assets,
        "adapter_sha256": ADAPTER_SHA256, "adapter_version": "1.0.2",
        "base_parity": {"passed": True, "backend_identity": installed["backend_identity"]},
        "network_parity": native_receipts, "parity_reports": reports,
        "runtime_install_receipt": installed,
        "hardware": {"platform": platform.platform(), "machine": platform.machine(),
                     "python_version": platform.python_version(), "execution_device": "cpu"},
        "historical_execution": {"last_device": "cuda", "last_gpu": "Tesla T4",
            "earlier_gpu_in_invocation_history": "NVIDIA L4", "last_python_version": "3.13.16",
            "last_torch_version": "2.14.1+cu130", "historical_worker_count": 7},
        "efficiency_scope": "This one-worker CPU continuation is separately timed; do not pool its wall time with earlier mixed-device concurrent runs",
        "equivalence_scope": "Exact observed same-CPU reference/adapter signatures on eight saved inputs for three weight sets; no exhaustive or CPU/GPU equivalence claim",
        "preparation_wall_seconds": time.perf_counter() - started,
    }
    # Assert serializability before the caller starts a writable unit context.
    _canonical(receipt)
    return subject, receipt
