"""External orchestration for the already frozen PETS Pendulum study.

This module never starts an experiment, fits a tester, or changes pets_revision.
It reconstructs selectors around the production manifest, prepares an isolated
second project, and writes separate orchestration/provenance receipts.  Stop the
old production execution before bootstrap: stable-file checks detect changes;
they are not a distributed lock on Google Drive.
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import uuid


KNOWN_STUDY_ID = "pets_pendulum_neural_reuse_v3_audit_v3_0_2"
KNOWN_SOURCE_ID = "31dfafdf8f6ce79f6adce9ce49d54d63d9b90607ec333664d1b9c0268d2c4f83"
KNOWN_SCIENTIFIC_ID = "ed0625b39bc06c051cd9356ecdcf23105eaa34aeaa38657b8719c5cdb8d2c82b"
KNOWN_SUBJECT_ID = "b583c8af3be74b6db500ef0733038d6734793c1ed6c4de554e408e3f93f3e711"
COMMON_FRAMEWORKS = (
    "AdaStop", "DLBT", "QD-Testing", "STARLA", "Indago", "NR-RL", "SBF",
    "MDPFuzz", "pi-Fuzz", "GMBT", "CureFuzz", "FS", "MDPMorph",
)
NATIVE_FRAMEWORKS = ("F-Oracle", "CUSUM-RL", "AlphaTest", "μPRL")
REPETITIONS = {"A": (2, 3, 4, 5), "B": (6, 7, 8, 9, 10)}
_EXPECTED_CONDITIONS = ("clean", "sham", "dyn_delta_0p9", "member_lock_0", "cem_low_elites")
_JOB_FIELDS = ("framework", "condition", "tester_rep", "training_block", "stage")
_NATIVE_REL = Path("agents/pets/pendulum/native_learning")
_FITS_REL = Path("artifacts/pets_pendulum/tester_fits")
_RESULT_REL = Path("results/pets/pendulum") / KNOWN_STUDY_ID
_CONTROL_REL = Path("artifacts/pets_pendulum/parallel_continuation") / KNOWN_STUDY_ID
_BASELINE_SCOPE = "one_retained_reference_profile_not_full_rep1_session_audit"
_LAST_NOTICE = 0.0


class ParallelContinuationError(RuntimeError):
    """A frozen identity, immutable asset, or ownership check did not pass."""


def _notice(message, force=False):
    global _LAST_NOTICE
    current = time.monotonic()
    if force or current - _LAST_NOTICE >= 30:
        print(f"[{_now()}] parallel_setup {message}", flush=True)
        _LAST_NOTICE = current


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
            _notice("verifying snapshot file hashes")
    return h.hexdigest()


def _read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    try:
        with temporary.open("wb") as stream:
            stream.write(_canonical(value) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _absolute(path):
    path = Path(path).expanduser()
    if not path.is_absolute():
        raise ParallelContinuationError("Use absolute project and work-directory paths.")
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ParallelContinuationError("Project/work roots must not traverse symbolic links.")
    return path.resolve()


def _separate(a, b):
    a, b = _absolute(a), _absolute(b)
    if a == b or a in b.parents or b in a.parents:
        raise ParallelContinuationError("The two project roots must be separate, non-nested directories.")
    return a, b


def orchestration_root(project_root):
    """Location of external receipts; never a production unit or source file."""
    return _absolute(project_root) / _CONTROL_REL


def bootstrap_receipt_path(project_root):
    return orchestration_root(project_root) / "bootstrap_receipt.json"


def reference_profile_path(project_root):
    return orchestration_root(project_root) / "reference_profile.json"


def _tree_hashes(root):
    root = Path(root)
    if not root.is_dir() or root.is_symlink():
        raise ParallelContinuationError(f"Expected an ordinary immutable directory: {root}")
    hashes = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ParallelContinuationError(f"Symbolic links are not permitted in a copied evidence tree: {path}")
        if path.is_file():
            hashes[path.relative_to(root).as_posix()] = _sha(path)
        elif not path.is_dir():
            raise ParallelContinuationError(f"Unsupported filesystem object: {path}")
    return hashes


def _check_manifest(manifest):
    required = {"study_id": KNOWN_STUDY_ID, "source_id": KNOWN_SOURCE_ID,
                "scientific_config_id": KNOWN_SCIENTIFIC_ID, "subject_id": KNOWN_SUBJECT_ID,
                "worker_count": 1, "training_worker_id": 0, "schema": "pets_study_v3"}
    for key, wanted in required.items():
        if manifest.get(key) != wanted:
            raise ParallelContinuationError(f"Frozen production manifest {key} differs: {manifest.get(key)!r}")
    if _digest(manifest.get("scientific_config")) != KNOWN_SCIENTIFIC_ID:
        raise ParallelContinuationError("Production scientific configuration hash is invalid.")
    if _digest(manifest.get("source_files")) != KNOWN_SOURCE_ID:
        raise ParallelContinuationError("Production source-file manifest hash is invalid.")
    if manifest["scientific_config"].get("study_id") != KNOWN_STUDY_ID:
        raise ParallelContinuationError("Scientific configuration names a different study.")
    return manifest


def load_frozen_manifest(original_project_root):
    """Read the actual production manifest; diagnostic ZIPs are insufficient."""
    return _check_manifest(_read(_absolute(original_project_root) / _RESULT_REL / "manifest.json"))


def verify_frozen_source(manifest=None):
    """Verify installed Python bytes before using the unchanged study package."""
    package = importlib.import_module("pets_revision")
    directory = Path(package.__file__).resolve().parent
    files = {p.name: _sha(p) for p in sorted(directory.glob("*.py"))}
    if _digest(files) != KNOWN_SOURCE_ID:
        raise ParallelContinuationError(
            "Installed pets_revision source is not the frozen 3.0.2 release. "
            "Use the supplied untouched package and restart the runtime after replacing imports.")
    if manifest is not None and files != manifest.get("source_files"):
        raise ParallelContinuationError("Installed source bytes disagree with the production manifest.")
    return {"source_id": KNOWN_SOURCE_ID, "package_directory": str(directory), "source_files": files}


def _conditions(original):
    expected = _read(original / _RESULT_REL / "expected_units.json")
    if not isinstance(expected, list) or not expected:
        raise ParallelContinuationError("The production expected-unit inventory is missing or empty.")
    for job in expected:
        if not isinstance(job, dict) or set(job) != set(_JOB_FIELDS):
            raise ParallelContinuationError("Malformed production expected-unit inventory.")
    selected = {j["condition"] for j in expected if j["stage"] == "testing"}
    if selected != set(_EXPECTED_CONDITIONS):
        raise ParallelContinuationError(
            "Selected production conditions differ from this continuation plan; do not infer them from all supported faults.")
    present = {j["framework"] for j in expected if j["stage"] == "testing"}
    if present != set(COMMON_FRAMEWORKS):
        raise ParallelContinuationError("The expected common-testing framework inventory differs from the 13-method plan.")
    return _EXPECTED_CONDITIONS


def _agents_root(manifest):
    science = manifest["scientific_config"]
    relative = Path(science["subject_relative_dir"])
    source_text = manifest["historical_subject"]["source_dir"]
    source = Path(source_text)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts or not source.is_absolute():
        raise ParallelContinuationError("Malformed frozen subject source path.")
    if source.parts[-len(relative.parts):] != relative.parts:
        raise ParallelContinuationError("Frozen source_dir does not end in subject_relative_dir.")
    owner = Path(*source.parts[:-len(relative.parts)])
    if str(owner / relative) != source_text:
        raise ParallelContinuationError("Cannot reconstruct the exact frozen subject source_dir string.")
    return str(owner)


def make_config(original_project_root, role="A", worker_project_root=None,
                local_work_root=None, mode="continue_campaign", phase="common"):
    """Rebuild scientific fields exactly, changing only allowed selectors/storage.

    A owns common repetitions 2–5 in the original project. B owns 6–10 in an
    isolated project. Native work is a later A-only phase; RLMutation stays
    deferred with its original error evidence. No production function is called.
    """
    original = _absolute(original_project_root)
    manifest = load_frozen_manifest(original)
    verify_frozen_source(manifest)
    if role not in REPETITIONS or phase not in {"common", "native"}:
        raise ParallelContinuationError("role must be A/B and phase must be common/native.")
    if mode not in {"preflight", "profile", "continue_campaign", "analyze_only"}:
        raise ParallelContinuationError("This continuation plan does not use validate_first.")
    if phase == "native" and role != "A":
        raise ParallelContinuationError("Native continuation belongs only to coordinator A.")
    if role == "A":
        project = original if worker_project_root is None else _absolute(worker_project_root)
        if project != original:
            raise ParallelContinuationError("Coordinator A must retain the original production project.")
    else:
        project = (original.with_name(original.name + "-parallel-B") if worker_project_root is None
                   else _absolute(worker_project_root))
        _separate(original, project)
    local = _absolute(local_work_root or f"/content/pets_parallel_{role.lower()}")
    if local == original or original in local.parents or local in original.parents:
        raise ParallelContinuationError("The local scratch root must be outside the original project.")
    if local == project or project in local.parents or local in project.parents:
        raise ParallelContinuationError("The local scratch root must be outside the worker project.")
    from pets_revision.config import StudyConfig
    values = copy.deepcopy(manifest["scientific_config"])
    if "thresholds" in values:
        values["thresholds"] = tuple(values["thresholds"])
    values.update(original_agents_root=_agents_root(manifest), project_root=str(project),
                  local_work_root=str(local), mode=mode, worker_id=0, worker_count=1,
                  training_worker_id=0, tester_repetitions=REPETITIONS[role], first_rep=1,
                  native_blocks=tuple(range(1, 11)), first_training_block=1,
                  conditions=_conditions(original), frameworks=COMMON_FRAMEWORKS,
                  stages=("validation", "testing"), learning_enabled=False,
                  require_profile_for_learning=True, native_first_block_only=False,
                  device="cuda", torch_threads=1)
    if phase == "native":
        values.update(frameworks=NATIVE_FRAMEWORKS,
                      stages=("preparation", "validation", "native_population"), learning_enabled=True)
    config = StudyConfig(**values).validate()
    if config.scientific_id != KNOWN_SCIENTIFIC_ID or str(config.source_dir) != manifest["historical_subject"]["source_dir"]:
        raise ParallelContinuationError("Reconstructed configuration does not preserve frozen scientific/subject identity.")
    return config


def _control_signature(project):
    """Small mutable publication files, not stale heartbeat status semantics."""
    project = Path(project)
    root = project / _RESULT_REL
    paths = [root / "manifest.json", root / "expected_units.json", root / "progress.json",
             project / _NATIVE_REL / "training_index.json"]
    paths += sorted(root.glob("progress_worker_*.json")) + sorted(root.glob("status_worker_*.json"))
    return {str(p.relative_to(project)): _sha(p) if p.is_file() else None for p in paths}


def _unit_identities(result_root):
    rows = []
    for path in sorted((Path(result_root) / "units").glob("*/commit_manifest.json")):
        index = _read(path)
        identity = index.get("identity", {})
        if not all(k in identity for k in _JOB_FIELDS) or _digest(identity) != index.get("identity_hash"):
            raise ParallelContinuationError(f"Invalid canonical unit identity: {path}")
        job = {k: identity[k] for k in _JOB_FIELDS}
        if path.parent.name != _digest(job):
            raise ParallelContinuationError(f"Noncanonical unit directory: {path.parent}")
        for key, wanted in (("study_id", KNOWN_STUDY_ID), ("source_id", KNOWN_SOURCE_ID),
                            ("scientific_config_id", KNOWN_SCIENTIFIC_ID)):
            if identity.get(key) != wanted:
                raise ParallelContinuationError(f"Foreign unit identity in {path.parent}")
        rows.append((path.parent, identity))
    return rows


def _reject_original_b_work(original):
    conflicts = [str(path) for path, ident in _unit_identities(original / _RESULT_REL)
                 if ident["stage"] == "testing" and ident["tester_rep"] in REPETITIONS["B"]]
    progress_paths = [original / _RESULT_REL / "progress.json", *sorted((original / _RESULT_REL).glob("progress_worker_*.json"))]
    for path in progress_paths:
        if path.is_file():
            for jid, entry in _read(path).get("jobs", {}).items():
                job = entry.get("job", {})
                if job.get("stage") == "testing" and job.get("tester_rep") in REPETITIONS["B"]:
                    conflicts.append(f"{path}:{jid}")
    if conflicts:
        raise ParallelContinuationError(
            "The original project already contains testing work assigned to B (repetitions 6–10). "
            "Do not duplicate these histories in a fresh project. Conflicts: " + ", ".join(conflicts[:8]))


def _verify_panel(panel, manifest, conditions):
    from pets_revision.campaign import assert_control_catalogue
    from pets_revision.persistence import _verify_export_store
    meta = _read(panel / "catalogue_manifest.json")
    if (meta.get("source_id") != KNOWN_SOURCE_ID or meta.get("scientific_config_id") != KNOWN_SCIENTIFIC_ID
            or meta.get("sha256") != _sha(panel / "fault_catalogue.json")):
        raise ParallelContinuationError("Independent validation catalogue identity/hash conflict.")
    catalogue = _read(panel / "fault_catalogue.json")
    assert_control_catalogue(catalogue, expected_conditions=conditions)
    for condition in conditions:
        checked = _verify_export_store(panel / condition)
        identity = checked["identity"]
        if (identity.get("kind") != "independent_fault_validation" or identity.get("condition") != condition
                or identity.get("source_id") != manifest["source_id"]
                or identity.get("scientific_config_id") != manifest["scientific_config_id"]):
            raise ParallelContinuationError("Independent validation evidence identity mismatch.")


def _profile_identity(profile):
    for key, wanted in (("source_id", KNOWN_SOURCE_ID), ("scientific_config_id", KNOWN_SCIENTIFIC_ID),
                        ("subject_id", KNOWN_SUBJECT_ID), ("status", "complete")):
        if profile.get(key) != wanted:
            raise ParallelContinuationError(f"Reference/profile {key} does not match the frozen study.")
    if profile.get("production_observations") != 0 or profile.get("baseline_unchanged") is not True:
        raise ParallelContinuationError("Profile does not certify a disposable probe with unchanged baseline.")
    hardware = profile.get("hardware", {})
    if _digest({k: v for k, v in hardware.items() if k != "hardware_id"}) != hardware.get("hardware_id"):
        raise ParallelContinuationError("Profile hardware identity hash is invalid.")
    return profile


def capture_reference_profile(original_project_root):
    """Pin the retained pre-continuation reference before latest_profile changes.

    This is one retained profile, not a claim that every first-repetition session
    used the same hardware. Historical timing must be grouped by session data.
    """
    original = _absolute(original_project_root)
    load_frozen_manifest(original)
    destination = reference_profile_path(original)
    if destination.is_file():
        return _profile_identity(_read(destination))
    source = original / "artifacts/pets_pendulum" / KNOWN_STUDY_ID / "profiles/latest_profile.json"
    before = _sha(source)
    profile = _profile_identity(_read(source))
    if _sha(source) != before:
        raise ParallelContinuationError("Reference profile changed while being pinned. Stop the original execution.")
    _atomic_json(destination, profile)
    _atomic_json(destination.with_name("reference_profile_provenance.json"), {
        "schema": "pets_parallel_reference_v1", "captured_at": _now(), "source_path": str(source),
        "source_file_sha256": before, "reference_profile_id": profile["profile_id"],
        "baseline_scope": _BASELINE_SCOPE, "reference_profile_sha256": _sha(destination),
    })
    return profile


def _asset_inventory(project, manifest):
    """Select only published compatible assets and verify complete dependencies."""
    from pets_revision.persistence import _verify_installed_merge_assets
    native_root = project / _NATIVE_REL
    source_index = _read(native_root / "training_index.json")
    if source_index.get("schema") != "native_asset_index_v3":
        raise ParallelContinuationError("Unrecognized native training index schema.")
    # Compute the donor from the exact planner/normalizer frozen at restoration,
    # then copy its complete recursive checkpoint/history dependency closure.
    # Unrelated complete native mutants stay at coordinator A.
    from pets_revision.training import canonical_request
    from types import SimpleNamespace
    from pets_revision.config import StudyConfig
    from pets_revision.subject import PETSConfig
    science = manifest["scientific_config"]
    cfg = StudyConfig(**copy.deepcopy(science))
    baseline = SimpleNamespace(cfg=PETSConfig(**manifest["historical_subject"]["effective_planner"]),
                               checkpoint_hash=science["expected_checkpoint_sha256"],
                               normalization=manifest["historical_subject"]["normalization"])
    request = science.get("method_settings", {}).get("Indago", {}).get("training_request")
    if not request:
        raise ParallelContinuationError("The frozen scientific configuration lacks Indago's declared donor request.")
    donor_id = _digest(canonical_request(request, cfg, manifest["source_id"], baseline))
    available = source_index.get("assets", {})
    assets = {}
    visiting = set()

    def visit(tid):
        if tid in assets:
            return
        if tid in visiting:
            raise ParallelContinuationError("Cycle in native donor dependency graph.")
        if not isinstance(tid, str) or len(tid) != 64 or Path(tid).name != tid:
            raise ParallelContinuationError("Invalid native donor/dependency identity.")
        entry = available.get(tid)
        if not entry or entry.get("status") != "complete" or entry.get("source_id") != manifest["source_id"]:
            raise ParallelContinuationError(f"The exact frozen Indago donor/dependency is not complete and compatible: {tid}")
        visiting.add(tid)
        dependencies = set()
        for pointer in [entry["final_checkpoint"], *entry.get("checkpoints", {}).values()]:
            dependencies.add(pointer.get("storage_training_instance_id", tid))
            weights = pointer.get("inference_weights") or {}
            dependencies.add(weights.get("storage_training_instance_id", tid))
        prefix = entry.get("prefix_reuse") or {}
        dependencies.update(prefix[k] for k in ("source_training_instance_id", "resolved_checkpoint_owner") if prefix.get(k))
        dependencies.add(entry.get("trace_source", {}).get("training_instance_id", tid))
        for owner in sorted(dependencies - {tid}):
            visit(owner)
        visiting.remove(tid)
        assets[tid] = copy.deepcopy(entry)

    visit(donor_id)
    notes = [{"record_type_detail": "training_asset_consumer", "training_instance_id": tid}
             for tid in sorted(assets)]
    fits = {}
    for path in sorted((project / _FITS_REL).glob("*/manifest.json")):
        meta = _read(path)
        identity = meta.get("identity", {})
        if identity.get("scientific_key", {}).get("source_id") != manifest["source_id"]:
            continue
        fid = path.parent.name
        if len(fid) != 64 or _digest(identity) != fid or meta.get("fit_id") != fid:
            raise ParallelContinuationError(f"Invalid published fit identity: {path}")
        fits[fid] = meta
        notes.append({"mechanism": "tester_fit_asset", "fit_id": fid, "scientific_identity": identity})
    # Require the exact seven shared fits, not just one object of each kind.
    # Later per-repetition IOAlergia/STARLA fits remain legitimate new assets.
    required_fits = _required_shared_fit_ids(project, manifest, donor_id, assets[donor_id])
    missing = set(required_fits) - set(fits)
    if missing:
        raise ParallelContinuationError("Missing exact frozen shared tester fits: "
                                        + ", ".join(f"{required_fits[fid]}:{fid}" for fid in sorted(missing)))
    _verify_installed_merge_assets([{"records": notes}], project, manifest)
    return {"schema": source_index["schema"], "assets": assets}, fits, notes, donor_id


def _required_shared_fit_ids(project, manifest, donor_id, donor_entry):
    """Derive cache identities from frozen inputs without fitting or model loading."""
    from types import SimpleNamespace
    from pets_revision.config import FAULTS
    from pets_revision.subject import PETSConfig, PETSSubject
    from pets_revision.training import _LazyTrainingTraces
    from pets_revision.methods_guided import DEFAULTS as GUIDED_DEFAULTS, _digest as guided_digest
    from pets_revision.methods_fuzz import DEFAULTS as FUZZ_DEFAULTS, _normal_gmbt_data
    science = manifest["scientific_config"]
    historical = manifest["historical_subject"]
    planner = PETSConfig(**historical["effective_planner"])

    def subject_for(condition):
        subject = SimpleNamespace(checkpoint_hash=science["expected_checkpoint_sha256"],
                                  normalization=copy.deepcopy(historical["normalization"]),
                                  condition=copy.deepcopy(condition), origin="historical_checkpoint",
                                  cfg=planner, backend=science["controller_backend"])
        PETSSubject.refresh_identity(subject)
        return subject

    baseline = subject_for({"kind": "clean"})
    if baseline.subject_id != manifest["subject_id"]:
        raise ParallelContinuationError("Model-free frozen subject identity reconstruction failed.")
    required = {}

    def add(kind, provided, subject, label):
        key = {"provided": provided, "source_id": manifest["source_id"], "subject": subject}
        identity = {"kind": kind, "scientific_key": key, "implementation": "pets_revision_3.0.0"}
        required[_digest(identity)] = label

    indago = {**copy.deepcopy(GUIDED_DEFAULTS["Indago"]), **copy.deepcopy(science["method_settings"].get("Indago", {}))}
    records = list(_LazyTrainingTraces(Path(project) / _NATIVE_REL, manifest["source_id"], donor_id, donor_entry))
    trace_hash = guided_digest(records)
    for condition in _EXPECTED_CONDITIONS:
        active = subject_for(FAULTS[condition])
        provided = {"training_instance_id": donor_id, "training_trace_hash": trace_hash,
                    "target_model_id": active.model_id, "provenance_mode": indago["provenance_mode"],
                    "fit_config": {k: indago[k] for k in ("filter_fraction", "hidden_units", "epochs", "batch_size",
                        "learning_rate", "validation_fraction", "test_fraction", "auto_regressor_when_rare", "minimum_class_count")}}
        add("indago_surrogate", provided, active.subject_id, "Indago/" + condition)
    gmbt = {**copy.deepcopy(FUZZ_DEFAULTS["GMBT"]), **copy.deepcopy(science["method_settings"].get("GMBT", {}))}
    normal = _normal_gmbt_data(gmbt)
    provided = {"algorithm": "GMBT_DDPM_unconditional_normal_inputs_v1", "subject_dependency": "none",
                "input_domain": "theta/pi,omega;uniform[-1,1]^2",
                "config": {k: gmbt[k] for k in ("normal_pretrain_samples", "training_epochs",
                    "training_batches_per_epoch", "batch_size", "diffusion_steps", "hidden_widths", "learning_rate", "shared_fit_seed")},
                "data_sha256": hashlib.sha256(normal.astype("<f8").tobytes()).hexdigest()}
    add("gmbt_unconditional_ddpm", provided, None, "GMBT/shared")
    morph = {**copy.deepcopy(FUZZ_DEFAULTS["MDPMorph"]), **copy.deepcopy(science["method_settings"].get("MDPMorph", {}))}
    provided = {"algorithm": "MDPMorph_empirical_stochastic_PETS_v1", "subject_dependency": "clean",
                "model_id": baseline.model_id, "controller_id": baseline.controller_id,
                "config": {k: morph[k] for k in ("calibration_total_inputs", "calibration_fraction", "calibration_seed",
                    "noise_scale", "translation", "scale_factor", "tail_steps", "threshold_margin", "calibration_mutants", "evaluation_mutants")},
                "input_domain": "physical_theta_pi_omega1"}
    add("mdpmorph_thresholds", provided, baseline.subject_id, "MDPMorph/shared")
    return required


def _copy_file_progress(source, destination):
    with Path(source).open("rb") as incoming, Path(destination).open("wb") as outgoing:
        for block in iter(lambda: incoming.read(1024 * 1024), b""):
            outgoing.write(block)
            _notice("copying immutable prerequisite files")
    shutil.copystat(source, destination)
    return destination


def _copy_exact(source, destination, expected=None):
    source, destination = Path(source), Path(destination)
    if source.is_dir():
        hashes = _tree_hashes(source) if expected is None else expected
        if destination.exists():
            if _tree_hashes(destination) != hashes:
                raise ParallelContinuationError(f"Refusing to overwrite conflicting existing content: {destination}")
            return hashes
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".copying-" + uuid.uuid4().hex)
        shutil.copytree(source, temporary, copy_function=_copy_file_progress)
        if _tree_hashes(temporary) != hashes:
            raise ParallelContinuationError(f"Source changed or copy corrupted; staging retained: {temporary}")
        temporary.rename(destination)
        return hashes
    if source.is_symlink() or not source.is_file():
        raise ParallelContinuationError(f"Expected an ordinary source file: {source}")
    digest = _sha(source) if expected is None else expected
    if destination.exists():
        if not destination.is_file() or destination.is_symlink() or _sha(destination) != digest:
            raise ParallelContinuationError(f"Refusing to overwrite conflicting existing file: {destination}")
        return digest
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".copying-" + uuid.uuid4().hex)
    _copy_file_progress(source, temporary)
    if _sha(temporary) != digest:
        raise ParallelContinuationError(f"Source changed or copy corrupted; staging retained: {temporary}")
    temporary.rename(destination)
    return digest


def bootstrap_worker_b(original_project_root, worker_project_root):
    """Prepare B once while the original production execution is stopped.

    The published Indago donor dependency graph, complete fit directories, and the sealed
    independent panel are copied unchanged. Production testing/native unit
    directories are not copied. A completed bootstrap is verified idempotently;
    it is never refreshed from a now-running original project.
    """
    started = time.perf_counter()
    original, worker = _separate(original_project_root, worker_project_root)
    if bootstrap_receipt_path(worker).is_file():
        _notice("checking existing sealed Worker B bootstrap", force=True)
        return verify_worker_b_ready(original, worker)
    _notice("checking frozen identities and disjoint notebook ownership", force=True)
    manifest = load_frozen_manifest(original)
    verify_frozen_source(manifest)
    conditions = _conditions(original)
    _reject_original_b_work(original)
    if list((worker / _RESULT_REL / "units").glob("*/commit_manifest.json")):
        raise ParallelContinuationError("Worker B has evidence but no complete bootstrap receipt; do not overwrite or recopy it.")
    before = _control_signature(original)
    profile = capture_reference_profile(original)
    import torch
    precision_path = orchestration_root(original) / "continuation_precision.json"
    precision_now = _precision_now(torch)
    if precision_now["default_dtype"] != "torch.float32":
        raise ParallelContinuationError("Bootstrap runtime must retain the frozen float32 default dtype.")
    if precision_path.exists():
        precision_standard = _read(precision_path)
        if (precision_standard.get("schema") != "pets_parallel_precision_v1"
                or precision_standard.get("source_id") != KNOWN_SOURCE_ID
                or precision_standard.get("precision") != precision_now):
            raise ParallelContinuationError("Bootstrap precision differs from the pinned continuation standard.")
    else:
        precision_standard = {"schema": "pets_parallel_precision_v1", "created_at": _now(),
                              "source_id": KNOWN_SOURCE_ID, "precision": precision_now,
                              "scope": "A_B_continuation_runtime_only_not_historical_rep1"}
        _atomic_json(precision_path, precision_standard)
    frozen_source = Path(manifest["historical_subject"]["source_dir"])
    subject_hashes = manifest["historical_subject"].get("hashes", {})
    for relative in ("config.json", "env_spec.json", "checkpoint/ensemble.pt"):
        if subject_hashes.get(relative) != _sha(frozen_source / relative):
            raise ParallelContinuationError(f"Historical inference artifact differs from the frozen manifest: {relative}")
    _notice("verifying exact Indago donor and shared tester fits", force=True)
    index, fits, notes, donor_id = _asset_inventory(original, manifest)
    panel_rel = _RESULT_REL / "independent_validation"
    _verify_panel(original / panel_rel, manifest, conditions)
    tree_paths = [*[_NATIVE_REL / tid for tid in sorted(index["assets"])],
                  *[_FITS_REL / fid for fid in sorted(fits)], panel_rel]
    tree_hashes = {p.as_posix(): _tree_hashes(original / p) for p in tree_paths}
    payload_bytes = sum((original / relative / name).stat().st_size
                        for relative, hashes in tree_hashes.items() for name in hashes)
    source_files = {_RESULT_REL / "manifest.json": _sha(original / _RESULT_REL / "manifest.json"),
                    _RESULT_REL / "expected_units.json": _sha(original / _RESULT_REL / "expected_units.json")}
    worker.mkdir(parents=True, exist_ok=True)
    staging = worker / (".parallel_bootstrap_staging_" + uuid.uuid4().hex)
    staging.mkdir()
    # A failure leaves staging for inspection but never publishes a ready marker.
    for relative in tree_paths:
        _notice(f"staging prerequisite {tree_paths.index(relative) + 1}/{len(tree_paths)}", force=True)
        _copy_exact(original / relative, staging / relative, tree_hashes[relative.as_posix()])
    for relative, digest in source_files.items():
        _copy_exact(original / relative, staging / relative, digest)
    _atomic_json(staging / _NATIVE_REL / "training_index.json", index)
    _atomic_json(staging / _CONTROL_REL / "reference_profile.json", profile)
    _atomic_json(staging / _CONTROL_REL / "continuation_precision.json", precision_standard)
    from pets_revision.persistence import _verify_installed_merge_assets
    _verify_installed_merge_assets([{"records": notes}], staging, manifest)
    _verify_panel(staging / panel_rel, manifest, conditions)
    if _control_signature(original) != before:
        raise ParallelContinuationError("Original publication files changed during bootstrap. Stop its execution; staging was retained.")
    _reject_original_b_work(original)
    for relative in tree_paths:
        if _tree_hashes(original / relative) != tree_hashes[relative.as_posix()]:
            raise ParallelContinuationError(f"Original immutable payload changed during snapshot: {relative}")
    # Publish one immutable directory at a time; interrupted publication can be
    # repeated only if every already-published file is byte-identical.
    for relative in tree_paths:
        _notice(f"publishing verified prerequisite {tree_paths.index(relative) + 1}/{len(tree_paths)}", force=True)
        _copy_exact(staging / relative, worker / relative, tree_hashes[relative.as_posix()])
    for relative, digest in source_files.items():
        _copy_exact(staging / relative, worker / relative, digest)
    for relative in (_NATIVE_REL / "training_index.json", _CONTROL_REL / "reference_profile.json",
                     _CONTROL_REL / "continuation_precision.json"):
        _copy_exact(staging / relative, worker / relative)
    receipt = {
        "schema": "pets_parallel_bootstrap_v1", "status": "complete", "created_at": _now(),
        "original_project_root": str(original), "worker_project_root": str(worker),
        "study_id": KNOWN_STUDY_ID, "source_id": KNOWN_SOURCE_ID,
        "scientific_config_id": KNOWN_SCIENTIFIC_ID, "subject_id": KNOWN_SUBJECT_ID,
        "production_manifest_digest": _digest(manifest), "worker_count": 1,
        "worker_id": 0, "training_worker_id": 0, "assignment": {k: list(v) for k, v in REPETITIONS.items()},
        "common_frameworks": list(COMMON_FRAMEWORKS), "conditions": list(conditions),
        "native_coordinator": "A", "RLMutation": "deferred_original_error_retained",
        "source_control_signature": before, "snapshot_stability_checked": True,
        "distributed_lock_provided": False, "source_required_stopped_during_bootstrap": True,
        "source_subject_directory": str(frozen_source), "subject_hashes": subject_hashes,
        "immutable_tree_hashes": tree_hashes,
        "initial_training_index_sha256": _sha(worker / _NATIVE_REL / "training_index.json"),
        "initial_expected_units_sha256": _sha(worker / _RESULT_REL / "expected_units.json"),
        "native_asset_ids": sorted(index["assets"]), "tester_fit_ids": sorted(fits),
        "indago_donor_id": donor_id, "reference_profile_id": profile["profile_id"],
        "reference_profile_sha256": _sha(reference_profile_path(worker)),
        "continuation_precision_sha256": _sha(orchestration_root(worker) / "continuation_precision.json"),
        "baseline_scope": _BASELINE_SCOPE,
        "copying_is_new_training": False, "original_creation_times_preserved": True,
        "snapshot_payload_bytes": payload_bytes,
        "snapshot_payload_file_count": sum(map(len, tree_hashes.values())),
        "bootstrap_wall_seconds": time.perf_counter() - started,
        "bootstrap_cost_scope": "external_orchestration_not_new_tester_fit_or_native_learning",
        "new_DLBT_STARLA_fits_per_repetition_allowed": True,
        "precision_history_limitation": "The old profile did not record all TF32/backend flags; do not infer them.",
    }
    # The ready marker is last, after all hashes, native dependencies and panel
    # identities pass. It never changes either production source or old timings.
    _atomic_json(bootstrap_receipt_path(worker), receipt)
    shutil.rmtree(staging)
    _notice("Worker B bootstrap committed; checking immutable snapshot", force=True)
    return verify_worker_b_ready(original, worker)


def verify_worker_b_ready(original_project_root, worker_project_root):
    """Verify the sealed snapshot without reading live original native/fit assets.

    B may add its own later tester fits and unit histories. Initial immutable
    assets, panel, reference profile, and native index must remain unchanged.
    """
    original, worker = _separate(original_project_root, worker_project_root)
    # A small ownership scan is safe during A's disjoint work. It catches a
    # mistakenly resumed old all-repetitions runner before B executes again.
    _reject_original_b_work(original)
    receipt = _read(bootstrap_receipt_path(worker))
    expected = {"schema": "pets_parallel_bootstrap_v1", "status": "complete",
                "original_project_root": str(original), "worker_project_root": str(worker),
                "study_id": KNOWN_STUDY_ID, "source_id": KNOWN_SOURCE_ID,
                "scientific_config_id": KNOWN_SCIENTIFIC_ID, "subject_id": KNOWN_SUBJECT_ID,
                "worker_count": 1, "worker_id": 0, "training_worker_id": 0}
    for key, wanted in expected.items():
        if receipt.get(key) != wanted:
            raise ParallelContinuationError(f"Worker B bootstrap receipt disagrees on {key}.")
    if receipt.get("assignment") != {k: list(v) for k, v in REPETITIONS.items()}:
        raise ParallelContinuationError("Worker repetition assignment has changed.")
    manifest = _check_manifest(_read(worker / _RESULT_REL / "manifest.json"))
    verify_frozen_source(manifest)
    if _digest(manifest) != receipt.get("production_manifest_digest"):
        raise ParallelContinuationError("Worker manifest differs from its sealed bootstrap snapshot.")
    for relative, hashes in receipt["immutable_tree_hashes"].items():
        p = Path(relative)
        if p.is_absolute() or ".." in p.parts:
            raise ParallelContinuationError("Bootstrap receipt contains an escaping path.")
        if _tree_hashes(worker / p) != hashes:
            raise ParallelContinuationError(f"Worker's initial immutable payload changed: {relative}")
    if _sha(worker / _NATIVE_REL / "training_index.json") != receipt["initial_training_index_sha256"]:
        raise ParallelContinuationError("Worker B's native index changed; B must not train or publish native assets.")
    if _sha(reference_profile_path(worker)) != receipt["reference_profile_sha256"]:
        raise ParallelContinuationError("Worker B's pinned reference profile changed.")
    if _sha(orchestration_root(worker) / "continuation_precision.json") != receipt["continuation_precision_sha256"]:
        raise ParallelContinuationError("Worker B's pinned continuation precision changed.")
    _profile_identity(_read(reference_profile_path(worker)))
    for path, ident in _unit_identities(worker / _RESULT_REL):
        if (ident["stage"] != "testing" or ident["tester_rep"] not in REPETITIONS["B"]
                or ident["framework"] not in COMMON_FRAMEWORKS or ident["condition"] not in receipt["conditions"]):
            raise ParallelContinuationError(f"Worker B has a unit outside its assigned common-test scope: {path}")
    return receipt


def _runtime_differences(current, reference):
    """Separate strict runtime dimensions from host-platform reporting fields."""
    strict_keys = ("device", "gpu_memory_bytes", "cuda_available", "cuda_version", "python", "torch_threads", "packages")
    strict = {k: {"reference": reference.get(k), "current": current.get(k)}
              for k in strict_keys if reference.get(k) != current.get(k)}
    host = {k: {"reference": reference.get(k), "current": current.get(k)}
            for k in ("platform", "cpu_count") if reference.get(k) != current.get(k)}
    return {"strict": strict, "host": host, "full_hardware_id_equal": current.get("hardware_id") == reference.get("hardware_id")}


def _precision_now(torch):
    values = {"default_dtype": str(torch.get_default_dtype()),
              "float32_matmul_precision": torch.get_float32_matmul_precision(),
              "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
              "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
              "cudnn_deterministic": bool(torch.backends.cudnn.deterministic)}
    for label, getter in (("cuda_matmul_allow_tf32", lambda: torch.backends.cuda.matmul.allow_tf32),
                          ("cudnn_allow_tf32", lambda: torch.backends.cudnn.allow_tf32)):
        try:
            values[label] = bool(getter())
        except (AttributeError, RuntimeError) as exc:
            values[label] = {"not_available": type(exc).__name__}
    return values


def verify_frozen_runtime(config, original_project_root, reference_profile_path=None,
                          require_matching_gpu=True, require_profile=False):
    """Read-only runtime gate; profile generation remains an explicit notebook cell.

    GPU/package/CUDA/Python/thread mismatches block by default. A mismatch may be
    reported with require_matching_gpu=False for inspection only; notebooks must
    not treat that report as permission to pool efficiency timings.
    """
    original = _absolute(original_project_root)
    manifest = load_frozen_manifest(original)
    source = verify_frozen_source(manifest)
    if config.scientific_id != KNOWN_SCIENTIFIC_ID or (config.worker_count, config.worker_id, config.training_worker_id) != (1, 0, 0):
        raise ParallelContinuationError("Runtime config changed frozen identity or worker ownership.")
    if str(config.source_dir) != manifest["historical_subject"]["source_dir"]:
        raise ParallelContinuationError("Runtime selected a different historical subject source path.")
    from pets_revision.util import hardware
    import torch
    actual = hardware()
    if not actual.get("cuda_available") or not str(config.device).startswith("cuda"):
        raise ParallelContinuationError("This split requires an independent CUDA GPU runtime for each notebook.")
    if actual.get("torch_threads") != config.torch_threads:
        raise ParallelContinuationError("Set torch.set_num_threads(config.torch_threads) before runtime verification/profile.")
    environment = manifest["environment_implementation"]
    if actual.get("packages", {}).get("gymnasium") != environment.get("gymnasium_version"):
        raise ParallelContinuationError("Gymnasium differs from the frozen production environment implementation.")
    reference_path = (Path(reference_profile_path) if reference_profile_path is not None
                      else orchestration_root(config.project_root) / "reference_profile.json")
    reference = _profile_identity(_read(reference_path))
    differences = _runtime_differences(actual, reference["hardware"])
    if require_matching_gpu and differences["strict"]:
        raise ParallelContinuationError(
            "Runtime differs from the retained reference in timing/numerical dimensions: "
            + json.dumps(differences["strict"], ensure_ascii=False, sort_keys=True)
            + ". Restore compatible runtime settings or review a hardware-stratified plan before production.")
    precision = _precision_now(torch)
    if precision["default_dtype"] != "torch.float32":
        raise ParallelContinuationError("The runtime default dtype differs from the frozen float32 model protocol.")
    precision_path = orchestration_root(config.project_root) / "continuation_precision.json"
    precision_standard = _read(precision_path)
    if (precision_standard.get("schema") != "pets_parallel_precision_v1"
            or precision_standard.get("source_id") != KNOWN_SOURCE_ID
            or precision_standard.get("precision") != precision):
        raise ParallelContinuationError("Runtime TF32/precision/backend settings differ from the pinned A/B continuation standard.")
    local_profile = Path(config.project_root) / "artifacts/pets_pendulum" / KNOWN_STUDY_ID / "profiles/latest_profile.json"
    current_profile = None
    if require_profile:
        current_profile = _profile_identity(_read(local_profile))
        if current_profile["hardware"]["hardware_id"] != actual["hardware_id"]:
            raise ParallelContinuationError("This project's bounded profile is not for the current hardware/runtime; rerun profile.")
    return {"schema": "pets_parallel_runtime_check_v1", "checked_at": _now(),
            "study_id": KNOWN_STUDY_ID, "source_id": KNOWN_SOURCE_ID,
            "scientific_config_id": KNOWN_SCIENTIFIC_ID, "subject_id": KNOWN_SUBJECT_ID,
            "package_directory": source["package_directory"], "hardware": actual,
            "reference_profile_path": str(reference_path), "reference_profile_sha256": _sha(reference_path),
            "reference_profile_id": reference["profile_id"], "baseline_scope": _BASELINE_SCOPE,
            "runtime_comparison": differences, "strict_reference_dimensions_match": not differences["strict"],
            "precision_now": precision,
            "continuation_precision_sha256": _sha(precision_path),
            "continuation_precision_matches": True,
            "frozen_declared_precision": {k: manifest["historical_subject"].get(k)
                                          for k in ("model_dtype", "action_dtype", "planning_sample_dtype")},
            "historical_backend_precision_flags": "not_recorded_in_reference_profile",
            "efficiency_pooling": "group_by_actual_session_hardware_and_concurrency; do_not_assume_all_rep1_sessions_match",
            "local_profile_required": bool(require_profile),
            "local_profile_id": current_profile["profile_id"] if current_profile else None,
            "production_launched": False}


def record_runtime(config, role, original_project_root, reference_profile_path=None,
                   require_profile=False):
    """Write a new receipt, without changing original profile/session timings."""
    if role not in REPETITIONS:
        raise ParallelContinuationError("Unknown notebook role.")
    expected = make_config(original_project_root, role=role, worker_project_root=config.project_root,
                           local_work_root=config.local_work_root, mode=config.mode,
                           phase="native" if set(config.frameworks) == set(NATIVE_FRAMEWORKS) else "common")
    for field in ("frameworks", "conditions", "tester_repetitions", "stages", "learning_enabled",
                  "native_blocks", "native_first_block_only", "require_profile_for_learning"):
        if getattr(config, field) != getattr(expected, field):
            raise ParallelContinuationError(f"Notebook {role} changed its assigned {field} selector.")
    if role == "B":
        verify_worker_b_ready(original_project_root, config.project_root)
    report = verify_frozen_runtime(config, original_project_root, reference_profile_path,
                                  require_matching_gpu=True, require_profile=require_profile)
    gpu_inventory = None
    try:
        proc = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=10, check=False)
        if proc.returncode == 0:
            gpu_inventory = proc.stdout.strip().splitlines()
    except (OSError, subprocess.TimeoutExpired):
        pass
    report.update(role=role, project_root=str(config.project_root), repetitions=list(config.tester_repetitions),
                  frameworks=list(config.frameworks), stages=list(config.stages),
                  gpu_inventory=gpu_inventory,
                  concurrency_requirement="one_experimental_process_per_independent_GPU; external_contention_not_measured",
                  copies_preserve_asset_creation_costs=True,
                  campaign_makespan_is_not_sum_of_parallel_worker_wall_times=True)
    path = orchestration_root(config.project_root) / "runtime_receipts" / (role + "_" + uuid.uuid4().hex + ".json")
    _atomic_json(path, report)
    report["receipt_path"] = str(path)
    return report


def snapshot_terminal_export(source_result_root, destination, include_native=False):
    """Copy only sealed terminal units to a separate analysis-merge input.

    Stop the source writer first. Unfinished/native-error units stay at their
    owner and are listed in excluded_units.json; they are never reclassified as
    completed. This export does not contain the fit/native asset payloads needed
    for a resumable import or complete preparation-cost tables.
    """
    source, destination = _separate(source_result_root, destination)
    if destination.exists():
        raise ParallelContinuationError("Use a new destination for each sealed export snapshot.")
    manifest = _check_manifest(_read(source / "manifest.json"))
    verify_frozen_source(manifest)
    from pets_revision.persistence import _verify_export_unit, _terminal_export_status
    from pets_revision.persistence import CommitStore
    before = {p.name: _sha(p) for p in [source / "manifest.json", source / "expected_units.json",
              *sorted(source.glob("progress*.json")), *sorted(source.glob("status_worker_*.json"))] if p.is_file()}
    selected, excluded = [], []
    for path, identity in _unit_identities(source):
        stage = identity["stage"]
        if stage != "testing" and not include_native:
            excluded.append({"job_id": path.name, "reason": "native_scope_retained_at_coordinator", "identity": identity})
            continue
        store = CommitStore(path, identity, read_only=True)
        rows = store.records()
        status = str(rows[-1].get("status", "unfinished")) if rows and rows[-1].get("record_type") == "method_summary" else "unfinished"
        if not _terminal_export_status(status, stage):
            excluded.append({"job_id": path.name, "status": status, "reason": "unfinished_evidence_retained_at_owner", "identity": identity})
            continue
        if stage == "testing" and identity["condition"] not in {"clean", "sham"}:
            if not (path / "counterfactual_validation/commit_manifest.json").is_file() or not (path / "counterfactual_summary.json").is_file():
                excluded.append({"job_id": path.name, "status": status, "reason": "per_unit_validation_not_sealed", "identity": identity})
                continue
        checked = _verify_export_unit(path, manifest)
        selected.append((path, checked["tree_hashes"]))
    if not selected:
        raise ParallelContinuationError("No sealed terminal units are available to export.")
    temporary = destination.with_name(destination.name + ".staging-" + uuid.uuid4().hex)
    temporary.mkdir(parents=True)
    for path, hashes in selected:
        _copy_exact(path, temporary / "units" / path.name, hashes)
    for name in ("manifest.json", "expected_units.json"):
        _copy_exact(source / name, temporary / name, before[name])
    panel = source / "independent_validation"
    panel_hashes = None
    if panel.is_dir():
        _verify_panel(panel, manifest, _EXPECTED_CONDITIONS)
        panel_hashes = _tree_hashes(panel)
        _copy_exact(panel, temporary / "independent_validation", panel_hashes)
    after = {p.name: _sha(p) for p in [source / "manifest.json", source / "expected_units.json",
             *sorted(source.glob("progress*.json")), *sorted(source.glob("status_worker_*.json"))] if p.is_file()}
    if after != before or any(_tree_hashes(path) != hashes for path, hashes in selected):
        raise ParallelContinuationError("Source changed during export; staged snapshot retained and not published.")
    if panel_hashes is not None and _tree_hashes(panel) != panel_hashes:
        raise ParallelContinuationError("Independent validation changed during export.")
    _atomic_json(temporary / "excluded_units.json", excluded)
    report = {"schema": "pets_parallel_terminal_snapshot_v1", "created_at": _now(),
              "source_root": str(source), "source_id": KNOWN_SOURCE_ID,
              "production_manifest_digest": _digest(manifest),
              "included_unit_ids": [p.name for p, _ in selected], "excluded_units": excluded,
              "include_native": include_native, "native_or_fit_assets_copied": False,
              "incomplete_original_evidence_preserved": True, "source_stability_verified": True}
    _atomic_json(temporary / "snapshot_receipt.json", report)
    temporary.rename(destination)
    return report
