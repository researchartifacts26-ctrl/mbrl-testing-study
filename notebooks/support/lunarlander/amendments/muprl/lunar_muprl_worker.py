"""One explicitly approved, append-only μPRL continuation for six pinned units.

This additive worker never modifies the frozen executor source or manifest.  It
uses its original ExperimentContext, UnitStore and run_muprl, with a fixed 1201
physical-attempt cap and read-only access to three already trained block-10
assets.  Only the original and NEI networks may be evaluated.  Nothing in this
module launches a campaign, fits a policy, installs dependencies or runs an
analysis of the other 824 units.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time
import uuid


VERSION = "lunar_muprl_targeted_cap1201_v1"
CAP = 1201
BASE_EVENTS = 1159
BASE_ATTEMPTS = 1141
SOURCE_ID = "88e8e479f53a4cc19ea9cc7d75390ffbba9e9a9027632ea5c825d4cab741aa37"
STUDY_FINGERPRINT = "0d08f21e541a70e8942633790ec92ee87bd4b046c513e68ccb12114d88f03358"
SUBJECT_ID = "muzero_lunarlander_2a58726bd07b30d05b1d"
ORIGINAL = "f85e09ee0712fca534ba9277f339dc75a2e1784b1201500f2e5b9c1374916c9a"
SDF = "7b99fb7cb426ed44e6a0310d261b3f89c24609465f0ebc5500c53d3c80791c63"
NEI = "bfec06d1c2499b58883b6181f57fad2634f971a8448b92c920ebea0286977963"
TARGETS = {2: "125883bfb6127f196e0b", 4: "6cf13ab9ea01de2a290d",
           6: "a58d601e948b1afcfa92", 7: "36d3a210d16820cbd4f1",
           9: "f0daab7262b7e40db4ac", 10: "09e8145d2f751e30346a"}
RECORD_ID = "faa3b053999df60f33d6372bb91d90747e601031a0369ad300c8151c78115ad8"

ASSET_PINS = {
    ORIGINAL: {
        "metadata_size": 6924,
        "metadata_sha256": "36a8c240c77c14144a32c9c09dfab237963f3c09d1297141612f36c3b476c001",
        "checkpoint_sha256": "f6c1fff5cccbefe3a52e87f5465106ebe31aebfd40009f92c3ee08b9834aa710",
        "inference_weights_sha256": "7bb24c8248b36ab0e1b270ce0b80853b36d154b52e0b58801fbf3c470f1b6b95",
        "episodes": 10, "updates": 100,
    },
    SDF: {
        "metadata_size": 6972,
        "metadata_sha256": "c3102f40599207beae6e2d76c0a6f14248785fd535c311d18270c3c80a03ef7a",
        "checkpoint_sha256": "f9675fa90366b0be5fbc621d0cc73e159c49419750e40b9cdb9f64f8cae4c1df",
        "inference_weights_sha256": "35b587961664a693d407a8179aeb7f1853842e025eb5e45ef38c6996e2b9217e",
        "episodes": 10, "updates": 100,
    },
    NEI: {
        "metadata_size": 4506,
        "metadata_sha256": "eaf6610db95f3d6f3004cf0c944d497fd24f59f3a860b055cb484692bf8fb153",
        "checkpoint_sha256": "d9360d970f8d6e371ad81aebb4fba2dd15a143f45eef9d99b3cdede859246119",
        "inference_weights_sha256": "5dfed961237b61c8454607b862c0cf2e4d2c47eebf5e0bc78a573688a0092610",
        "episodes": 5, "updates": 50,
    },
}


class TargetedResumeError(RuntimeError):
    """Stop without silently expanding the approved execution scope."""


def _need(condition, message):
    if not condition:
        raise TargetedResumeError(message)


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _atomic_bytes(path, raw):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp_" + uuid.uuid4().hex)
    try:
        with temporary.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _immutable_bytes(path, raw):
    path = Path(path)
    if path.exists():
        _need(path.is_file() and path.read_bytes() == raw,
              "An immutable amendment artifact already exists with different bytes: " + str(path))
    else:
        _atomic_bytes(path, raw)
    return {"bytes": len(raw), "sha256": _sha(raw)}


def _write_json(path, value, immutable=False):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False,
                     indent=2, allow_nan=False).encode("utf-8") + b"\n"
    return (_immutable_bytes if immutable else _atomic_bytes)(path, raw)


def _safe_file(root, relative):
    root = Path(root)
    p = Path(relative)
    _need(not p.is_absolute() and ".." not in p.parts and p.parts,
          "Unsafe relative evidence path")
    target = root / p
    _need(not any(part.is_symlink() for part in (target, *target.parents)),
          "Evidence path contains a symbolic link")
    _need(target.resolve().is_relative_to(root.resolve()), "Evidence path escapes its root")
    _need(target.is_file() and not target.is_symlink(), "Required ordinary evidence file is missing: " + str(target))
    return target


def _metadata(study_root, asset_id):
    pins = ASSET_PINS[asset_id]
    source = _safe_file(Path(study_root) / "native_assets" / asset_id, "complete.json")
    raw = source.read_bytes()
    _need(len(raw) == pins["metadata_size"] and _sha(raw) == pins["metadata_sha256"],
          "Completed native-asset metadata changed: " + asset_id)
    meta = json.loads(raw)
    _need(meta.get("status") == "complete" and meta.get("training_instance_id") == asset_id,
          "Native asset is not the pinned completed asset")
    _need(meta.get("spec", {}).get("training_instance_id") == asset_id,
          "Native-asset spec identity differs")
    for name in ("checkpoint_sha256", "inference_weights_sha256", "episodes", "updates"):
        _need(meta.get(name) == pins[name], "Native asset field differs: " + name)
    if asset_id == NEI:
        _need(meta.get("prefix_reused_from") == ORIGINAL and
              meta.get("additional_native_training_seconds") == 0.0,
              "NEI lineage is not the saved original prefix")
    return meta, raw, source


def _stage_verified_file(source, target, expected_sha):
    """Reuse a verified local file; otherwise stream-copy while hashing once."""
    source, target = Path(source), Path(target)
    if target.is_file():
        _need(not target.is_symlink() and _sha_file(target) == expected_sha,
              "Existing staged weights differ; preserve them and inspect the runtime")
        return True
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp_" + uuid.uuid4().hex)
    h = hashlib.sha256()
    try:
        with source.open("rb") as inp, temporary.open("xb") as out:
            for block in iter(lambda: inp.read(4 * 1024 * 1024), b""):
                h.update(block)
                out.write(block)
            out.flush()
            os.fsync(out.fileno())
        _need(h.hexdigest() == expected_sha, "Existing native inference weights failed verification")
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()
    return False


def prepare_assets(study_root, local_work_root, progress=None):
    """Verify existing assets and stage only the two inference-weight files.

    Checkpoints are streamed for their hashes, never deserialized.  No asset
    preparation/training function is imported or called.  The SDF metadata is
    needed because the frozen method resolves it before skipping its saved
    record; its network is neither loaded nor evaluated.
    """
    for selected in (Path(study_root), Path(local_work_root)):
        _need(not any(part.is_symlink() for part in (selected, *selected.parents)),
              "Native asset/staging root contains a symbolic link")
    study_root = Path(study_root).resolve()
    staging = Path(local_work_root).resolve() / "muprl_cap1201_assets"
    _need(not any(part.is_symlink() for part in (staging, *staging.parents)),
          "Native inference staging contains a symbolic link")
    _need(not staging.is_relative_to(study_root), "Inference staging must be local, outside the durable study")
    assets = {}
    for asset_id in (ORIGINAL, SDF, NEI):
        if progress:
            progress(phase="verifying_saved_native_asset", training_instance_id=asset_id)
        meta, raw, source = _metadata(study_root, asset_id)
        asset_root = source.parent
        checkpoint = _safe_file(asset_root, meta["checkpoint"])
        _need(_sha_file(checkpoint) == ASSET_PINS[asset_id]["checkpoint_sha256"],
              "Existing native checkpoint hash differs: " + asset_id)
        staged_root = staging / asset_id
        weights_reused = None
        if asset_id in (ORIGINAL, NEI):
            weights = _safe_file(asset_root, meta["inference_weights"])
            weights_reused = _stage_verified_file(weights, staged_root / meta["inference_weights"],
                                                  ASSET_PINS[asset_id]["inference_weights_sha256"])
            _immutable_bytes(staged_root / "complete.json", raw)
        else:
            # It is intentionally metadata-only: requesting this network fails.
            staged_root = asset_root
        assets[asset_id] = {**meta, "root": str(staged_root), "reused": True,
            "_amendment_asset_verification": {
                "metadata_path": str(source), "metadata_sha256": _sha(raw),
                "checkpoint_path": str(checkpoint), "checkpoint_sha256_verified": True,
                "inference_weights_staged": asset_id in (ORIGINAL, NEI),
                "local_weights_reused": weights_reused,
                "native_training_performed": False,
                "checkpoint_deserialized": False,
            }}
    return assets


def _check_config_and_runtime(config, subject, runtime_receipt, network_cache):
    from lunar_revision import campaign
    from lunar_revision.config import scientific_config
    from lunar_revision.io import digest
    from lunar_revision import native_frameworks as nf

    root = campaign.study_root(config).resolve()
    manifest_path = _safe_file(root, "manifest.json")
    manifest_raw = manifest_path.read_bytes()
    manifest = json.loads(manifest_raw)
    source = campaign.source_manifest()
    _need(source.get("source_id") == SOURCE_ID and source == manifest.get("source"),
          "Frozen executor source is missing, changed, or supplemented")
    _need(manifest.get("study_fingerprint") == STUDY_FINGERPRINT and manifest.get("subject_id") == SUBJECT_ID,
          "Study/subject identity differs from the approved six units")
    _need(digest(scientific_config(config)) == digest(manifest["scientific_config"]),
          "Scientific settings differ from the frozen study")
    candidate = {"protocol": config["protocol"], "task": config["task"], "study_id": config["study_id"],
                 "source": source, "scientific_config": scientific_config(config),
                 "subject_id": subject.subject_manifest.get("subject_id")}
    _need(digest(candidate) == STUDY_FINGERPRINT, "Resident subject/config/source fingerprint differs")
    _need(config.get("worker_count") == 1 and config.get("worker_index") == 0,
          "Legacy per-unit worker identity must remain worker_count=1, worker_index=0")
    _need(config.get("allow_native_learning") is False, "Native policy training must be disabled")
    _need(nf.native_plan(config, subject.subject_manifest)["native_evaluation_caps"]["μPRL"] == 1200,
          "The frozen scientific cap must stay 1200; the declared amendment is applied only to its context")
    _need(isinstance(runtime_receipt, dict) and runtime_receipt.get("schema") == "lunar_muprl_runtime_v1" and
          runtime_receipt.get("passed") is True and runtime_receipt.get("native_learning_enabled") is False,
          "Missing successful targeted runtime parity receipt")
    _need(runtime_receipt.get("base_parity", {}).get("passed") is True,
          "Base-subject runtime parity was not verified")
    device = str(subject.device)
    _need(runtime_receipt.get("execution_device") == device,
          "Runtime receipt and resident subject disagree on device")
    parity = runtime_receipt.get("network_parity", {})
    _need(set(parity) == {ORIGINAL, NEI} and isinstance(network_cache, dict) and
          set(network_cache) == {ORIGINAL, NEI}, "Exactly the two verified block-10 networks are required")
    for asset_id in (ORIGINAL, NEI):
        item = parity[asset_id]
        _need(item.get("passed") is True and item.get("device") == device and
              item.get("inference_weights_sha256") == ASSET_PINS[asset_id]["inference_weights_sha256"] and
              bool(item.get("backend_identity")) and bool(item.get("network_weights_sha256")),
              "Native network lacks a matching parity/weight/device receipt")
        _need(network_cache[asset_id] is not None, "Verified native network is missing")
    assets = runtime_receipt.get("prepared_assets")
    _need(isinstance(assets, dict) and set(assets) == set(ASSET_PINS), "Prepared asset inventory differs")
    for asset_id, value in assets.items():
        metadata, _, _ = _metadata(root, asset_id)
        _need(all(value.get(k) == v for k, v in metadata.items()), "Prepared metadata differs from saved asset")
        checked = value.get("_amendment_asset_verification", {})
        _need(checked.get("metadata_sha256") == ASSET_PINS[asset_id]["metadata_sha256"] and
              checked.get("checkpoint_sha256_verified") is True and
              checked.get("native_training_performed") is False and
              checked.get("checkpoint_deserialized") is False,
              "Saved native asset verification is incomplete")
    return root, manifest_raw, manifest, source, assets


def _read_current(root, unit_id, guard, baseline=None, training_cases=None):
    unit_root = Path(root) / "units" / unit_id
    head_raw = _safe_file(unit_root, "commit.json.gz").read_bytes()
    ledger_raw = _safe_file(unit_root, "physical_attempts.json.gz").read_bytes()
    head, ledger = guard.decode_envelope(head_raw), guard.decode_envelope(ledger_raw)
    state_ref = head.get("algorithm_state")
    _need(isinstance(state_ref, str), "Unit has no committed algorithm state")
    state_raw = _safe_file(unit_root, state_ref).read_bytes()
    state = guard.decode_envelope(state_raw)
    refs = head.get("events")
    _need(isinstance(refs, list) and len(refs) >= BASE_EVENTS, "Committed history was shortened")
    expected = {ref.get("path") for ref in refs}
    event_root = unit_root / "events"
    _need(event_root.is_dir() and not event_root.is_symlink(), "Unit event directory is missing or linked")
    actual = set()
    for p in event_root.iterdir():
        _need(len(actual) < 4000 and p.is_file() and not p.is_symlink(),
              "Unexpected, linked, or oversized event-directory inventory")
        actual.add("events/" + p.name)
    _need(actual == expected,
          "Unreferenced or missing immutable event files exist; no automatic orphan adoption is authorized for " + unit_id)
    appended, appended_raw = [], []
    for ref in refs[BASE_EVENTS:]:
        raw = _safe_file(unit_root, ref["path"]).read_bytes()
        appended.append(guard.decode_envelope(raw))
        appended_raw.append((ref["path"], raw))
    if baseline is None:
        baseline = guard.baseline_from_raw(unit_id, head_raw, ledger_raw, state_raw)
    validation = guard.validate_progress(baseline, head, ledger, state, appended,
                                         training_cases=training_cases, fixed_cap=CAP)
    return {"unit_id": unit_id, "head": head, "ledger": ledger, "state_payload": state,
            "head_raw": head_raw, "ledger_raw": ledger_raw, "state_raw": state_raw,
            "state_ref": state_ref, "appended": appended, "appended_raw": appended_raw,
            "baseline": baseline, "validation": validation}


def _baseline_snapshot(amendment_root, unit_id, captured):
    root = Path(amendment_root) / "baseline" / unit_id
    files = {}
    for name, raw in (("commit.json.gz", captured["head_raw"]),
                      ("physical_attempts.json.gz", captured["ledger_raw"]),
                      (captured["state_ref"], captured["state_raw"])):
        files[name] = _immutable_bytes(root / name, raw)
    return files


def _load_baseline(amendment_root, unit_id, guard):
    root = Path(amendment_root) / "baseline" / unit_id
    head_raw = _safe_file(root, "commit.json.gz").read_bytes()
    head = guard.decode_envelope(head_raw)
    ledger_raw = _safe_file(root, "physical_attempts.json.gz").read_bytes()
    state_raw = _safe_file(root, head["algorithm_state"]).read_bytes()
    return guard.baseline_from_raw(unit_id, head_raw, ledger_raw, state_raw)


def _admit_all(root, amendment_root, guard, manifest_raw, source, training_cases):
    """All six original snapshots are durable before the first new invocation."""
    amendment_root = Path(amendment_root)
    _need(not any(part.is_symlink() for part in (amendment_root, *amendment_root.parents)),
          "Amendment output path contains a symbolic link")
    amendment_root = amendment_root.resolve()
    _need(amendment_root.is_relative_to(Path(root).resolve() / "reviews"),
          "The amendment must be in a separate directory under this study's reviews")
    manifest_path = amendment_root / "AMENDMENT.json"
    worker_sha = _sha_file(__file__)
    guard_sha = _sha_file(guard.__file__)
    expected = {"schema": VERSION, "scope": "six existing μPRL NEI block-10 pairs only",
        "study_fingerprint": STUDY_FINGERPRINT, "subject_id": SUBJECT_ID, "source_id": SOURCE_ID,
        "original_manifest_sha256": _sha(manifest_raw), "frozen_source": source,
        "targets": {str(k): v for k, v in TARGETS.items()},
        "old_physical_cap": 1200, "fixed_amended_physical_cap": CAP,
        "additional_allowance_per_target": 1, "maximum_new_evaluations_per_target": 60,
        "approval": "User explicitly approved the fixed 1200 to 1201 cap for these six existing units",
        "original_interrupted_attempts_remain_charged": True,
        "original_scientific_manifest_modified": False, "native_policy_training_authorized": False,
        "worker_sha256": worker_sha, "guard_sha256": guard_sha,
        "asset_metadata_sha256": {k: v["metadata_sha256"] for k, v in ASSET_PINS.items()},
        "reporting_scope": "Separate amendment evidence; pre-amendment publication remains frozen"}
    captured, baselines = {}, {}
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_bytes())
        _need(all(previous.get(k) == v for k, v in expected.items()) and
              set(previous) == set(expected) | {"created_at", "baseline_files"},
              "Existing amendment declaration is incompatible; no additional cap is granted")
        for unit_id in TARGETS.values():
            baseline = _load_baseline(amendment_root, unit_id, guard)
            baselines[unit_id] = baseline
            captured[unit_id] = _read_current(root, unit_id, guard, baseline, training_cases)
            for relative, check in previous["baseline_files"][unit_id].items():
                raw = _safe_file(amendment_root / "baseline" / unit_id, relative).read_bytes()
                _need(check == {"bytes": len(raw), "sha256": _sha(raw)}, "Immutable baseline manifest differs")
    else:
        # Admission reads and verifies every unit before writing any live unit.
        for unit_id in TARGETS.values():
            captured[unit_id] = _read_current(root, unit_id, guard, training_cases=training_cases)
            baselines[unit_id] = captured[unit_id]["baseline"]
        files = {uid: _baseline_snapshot(amendment_root, uid, value) for uid, value in captured.items()}
        _immutable_bytes(amendment_root / "baseline" / "manifest.json", manifest_raw)
        expected.update(created_at=_utc(), baseline_files=files)
        _write_json(manifest_path, expected, immutable=True)
    # A durable readback is the barrier for all six snapshots, including a
    # partially written first launch that stopped before creating its manifest.
    persisted = json.loads(_safe_file(amendment_root, "AMENDMENT.json").read_bytes())
    _need(all(persisted.get(k) == v for k, v in expected.items()),
          "Amendment declaration failed its durable readback")
    _need(_safe_file(amendment_root / "baseline", "manifest.json").read_bytes() == manifest_raw,
          "Original scientific manifest snapshot failed its durable readback")
    for unit_id in TARGETS.values():
        _load_baseline(amendment_root, unit_id, guard)
    return amendment_root, baselines, captured, {
        "amendment_manifest": str(manifest_path), "amendment_manifest_sha256": _sha_file(manifest_path),
        "worker_sha256": worker_sha, "guard_sha256": guard_sha,
        "fixed_physical_cap": CAP, "source_id": SOURCE_ID, "study_fingerprint": STUDY_FINGERPRINT}


def _export_current(root, run_root, unit_id, guard, baseline, training_cases):
    """Save an additive raw snapshot, including a blocked result if validation fails."""
    unit_root = Path(root) / "units" / unit_id
    destination = Path(run_root) / "units" / unit_id
    raw_head = _safe_file(unit_root, "commit.json.gz").read_bytes()
    raw_ledger = _safe_file(unit_root, "physical_attempts.json.gz").read_bytes()
    head = guard.decode_envelope(raw_head)
    ledger = guard.decode_envelope(raw_ledger)
    state_ref = head["algorithm_state"]
    state_raw = _safe_file(unit_root, state_ref).read_bytes()
    state = guard.decode_envelope(state_raw)
    files = {}
    for name, raw in (("commit.json.gz", raw_head), ("physical_attempts.json.gz", raw_ledger),
                      (state_ref, state_raw)):
        files[name] = _immutable_bytes(destination / name, raw)
    payloads = []
    for ref in head["events"][BASE_EVENTS:]:
        raw = _safe_file(unit_root, ref["path"]).read_bytes()
        files[ref["path"]] = _immutable_bytes(destination / ref["path"], raw)
        payloads.append(guard.decode_envelope(raw))
    validation, validation_error = None, None
    try:
        validation = guard.validate_progress(baseline, head, ledger, state, payloads,
                                             training_cases=training_cases, fixed_cap=CAP)
    except Exception as exc:
        validation_error = {"type": type(exc).__name__, "message": str(exc)}
    records = state.get("state", {}).get("records", [])
    summary = head.get("summary") or {}
    result = {"unit_id": unit_id, "tester_rep": head["identity"]["tester_rep"],
        "snapshot_at": _utc(), "fixed_physical_cap": CAP, "head_complete": head.get("complete"),
        "pair_records_in_committed_state": len(records),
        "new_committed_episode_events": sum(p["event"].get("record_type") == "episode" for p in payloads),
        "new_committed_decision_events": sum(p["event"].get("record_type") == "decision" for p in payloads),
        "charged_physical_attempts": len(ledger), "guard_validation": validation,
        "guard_validation_error": validation_error,
        "procedure_complete": bool(validation and validation["finished"]),
        "native_validity_certified": False,
        "native_validity_note": "Use the unmodified population decision fields, including null or inconclusive outcomes",
        "population_decisions": summary.get("population_decisions"),
        "native_population_summary_is_final_for_amendment": bool(validation and validation["finished"]),
        "source_head_payload_sha256": guard.digest(head), "source_ledger_payload_sha256": guard.digest(ledger),
        "files": files, "snapshot_directory": str(destination)}
    _write_json(destination / "native_records.json", records, immutable=True)
    _write_json(destination / "saved_native_summary.json", summary, immutable=True)
    population_path = summary.get("population_evidence_path")
    result["population_evidence_file_status"] = "no_saved_path"
    if population_path:
        candidate = Path(population_path)
        if not candidate.is_absolute():
            candidate = Path(root) / candidate
        # A saved absolute path can refer to a former Colab mount.  The head's
        # actual native records and summary are already exported above.  Never
        # follow an external path or let a missing old derived file prevent
        # preservation of a partial-stop diagnostic.
        if not candidate.resolve().is_relative_to(Path(root).resolve() / "native_population_evidence"):
            result["population_evidence_file_status"] = "saved_path_outside_current_study_not_followed"
        elif not candidate.is_file():
            result["population_evidence_file_status"] = "saved_derived_file_missing"
        else:
            _need(not any(part.is_symlink() for part in (candidate, *candidate.parents)),
                  "Native population evidence contains a symbolic link")
            raw = candidate.read_bytes()
            population = json.loads(raw)
            _need(population == {"framework": "μPRL", "tester_rep": head["identity"]["tester_rep"],
                                 "records": summary.get("native_decisions")},
                  "Saved native population file differs from the committed summary")
            _immutable_bytes(destination / "native_population_evidence.json", raw)
            result["population_evidence_file_status"] = "copied_and_bound_to_saved_summary"
    _write_json(destination / "MEASUREMENT.json", result, immutable=True)
    return result


def run_targeted(config, subject, amendment_root, guard_module, runtime_receipt,
                 progress=None, network_cache=None):
    """Append only the six approved missing pairs and export their saved evidence.

    A rerun uses the same amendment directory and the same total cap.  Durable
    events may replay without another attempt.  A new attempt without a durable
    outcome, an orphan event, changed evidence or runtime/source drift stops
    admission; it never earns another allowance.
    """
    from lunar_revision import native_frameworks as nf
    from lunar_revision import native_learning as nl
    from lunar_revision.context import ExperimentContext, _controller_identity
    from lunar_revision.persistence import UnitStore
    from lunar_revision.progress import Progress, hardware_info
    from lunar_revision.io import digest

    cfg = copy.deepcopy(config)
    cfg.update(mode="continue_campaign", frameworks=["μPRL"], conditions=["native_learning"],
               selected_repetitions=list(TARGETS), stages=["testing"],
               allow_native_learning=False, worker_count=1, worker_index=0)
    cfg.setdefault("native", {})["active_training_blocks"] = [10]
    root, manifest_raw, manifest, source, assets = _check_config_and_runtime(
        cfg, subject, runtime_receipt, network_cache)
    training_cases = copy.deepcopy(assets[ORIGINAL]["training_environment_inputs"][:10])
    _need(guard_module.CAP == CAP and set(guard_module.ANCHORS) == set(TARGETS.values()) and
          guard_module.RECORD_ID == RECORD_ID, "Target guard does not describe this amendment")

    # A local OS lock prevents duplicate cells in this runtime.  The user must
    # stop other Colab writers; a local lock cannot exclude another VM.
    import fcntl
    lock_root = Path(cfg["local_work_root"]) / "muprl_cap1201_locks"
    lock_root.mkdir(parents=True, exist_ok=True)
    lock_stream = (lock_root / (STUDY_FINGERPRINT + ".lock")).open("a+b")
    try:
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        lock_stream.close()
        raise TargetedResumeError("A targeted continuation is already active in this runtime") from exc

    started = time.monotonic()
    run_root = None
    owned_progress = None
    originals = None
    results, errors = [], []
    interrupted = False
    try:
        amendment_root, baselines, admitted, amendment = _admit_all(
            root, amendment_root, guard_module, manifest_raw, source, training_cases)
        run_id = time.strftime("run_%Y%m%dT%H%M%SZ_", time.gmtime()) + uuid.uuid4().hex[:8]
        run_root = amendment_root / "runs" / run_id
        run_root.mkdir(parents=True, exist_ok=False)
        # Each returned export root is self-contained and excludes the sibling
        # exports directory, so packaging it cannot recursively include ZIPs.
        _immutable_bytes(run_root / "AMENDMENT.json", (amendment_root / "AMENDMENT.json").read_bytes())
        _immutable_bytes(run_root / "baseline" / "manifest.json", manifest_raw)
        for unit_id in TARGETS.values():
            baseline = baselines[unit_id]
            for name in ("commit.json.gz", "physical_attempts.json.gz", baseline["head"]["algorithm_state"]):
                raw = _safe_file(amendment_root / "baseline" / unit_id, name).read_bytes()
                _immutable_bytes(run_root / "baseline" / unit_id / name, raw)
        for asset_id in ASSET_PINS:
            _, raw, _ = _metadata(root, asset_id)
            _immutable_bytes(run_root / "asset_metadata" / asset_id / "complete.json", raw)
        _immutable_bytes(run_root / "extension_source" / Path(__file__).name, Path(__file__).read_bytes())
        _immutable_bytes(run_root / "extension_source" / Path(guard_module.__file__).name,
                         Path(guard_module.__file__).read_bytes())
        _write_json(run_root / "RUNTIME_RECEIPT.json", runtime_receipt, immutable=True)
        runtime_hash = _sha_file(run_root / "RUNTIME_RECEIPT.json")
        receipt = {"schema": VERSION, "run_id": run_id, "started_at": _utc(),
                   "amendment": amendment, "runtime_receipt_sha256": runtime_hash,
                   "selected_unit_ids": list(TARGETS.values()), "policy_training_enabled": False,
                   "worker_count": 1, "execution_device": runtime_receipt["execution_device"],
                   "maximum_new_episode_calls": 360,
                   "pre_amendment_publication_modified": False}
        _write_json(run_root / "EXECUTION_RECEIPT.json", receipt, immutable=True)
        if progress is None:
            owned_progress = Progress(run_root / "PROGRESS.json", seconds=30)
            progress = owned_progress.__enter__()

        def deny_learning(*args, **kwargs):
            raise TargetedResumeError("This amendment forbids all new native-policy learning or asset creation")

        def existing_asset(ctx, block, mutation=None, environment=None, reward_policy=None, restart=0):
            _need(ctx.store.identity["unit_id"] in TARGETS.values() and block == 10 and restart == 0 and
                  not environment and reward_policy is None,
                  "Asset resolution exceeded the approved block-10 scope")
            _need(mutation in (None, {"operator": "SDF", "discount": 0.9}, {"operator": "NEI", "fraction": 0.5}),
                  "An unapproved native operator was requested")
            spec = nl.make_job_spec(ctx.subject.subject_manifest, nl.learning_settings(ctx.config),
                                   nl.seed_for(ctx.config["base_seed"], "native_training", 10),
                                   environment=environment, mutation=mutation, reward_policy=reward_policy)
            asset_id = spec["training_instance_id"]
            _need(asset_id in assets and spec == assets[asset_id]["spec"],
                  "Requested native asset does not match the verified frozen lineage")
            return copy.deepcopy(assets[asset_id])

        def cached_network(current_subject, asset):
            asset_id = asset.get("training_instance_id")
            _need(current_subject is subject and asset_id in (ORIGINAL, NEI) and
                  asset.get("spec") == assets[asset_id]["spec"] and
                  asset.get("inference_weights_sha256") == ASSET_PINS[asset_id]["inference_weights_sha256"],
                  "Only the two parity-verified native inference networks may run")
            return network_cache[asset_id]

        originals = (nf._asset, nf.load_asset_network, nf.ensure_learning_asset, nl.ensure_learning_asset)
        nf._asset, nf.load_asset_network = existing_asset, cached_network
        nf.ensure_learning_asset = nl.ensure_learning_asset = deny_learning

        class GuardedContext(ExperimentContext):
            def __init__(self, *args, approved_baseline, **kwargs):
                self.approved_baseline = approved_baseline
                self.approved_requests = []
                super().__init__(*args, **kwargs)
                _need(self.seed == approved_baseline["context_seed"], "Frozen context seed differs")
                _need(self.budget == 1200, "Unexpected original native cap")
                self.budget = CAP

            def execute(self, input_spec, role="search", intervention=None, controller=None, **kwargs):
                call_index = self.cursor - BASE_EVENTS
                policy_seed = kwargs.get("policy_seed")
                other = {k: v for k, v in kwargs.items() if k != "policy_seed"}
                request = guard_module.check_request(
                    self.approved_baseline, call_index, input_spec, role, intervention,
                    _controller_identity(controller), policy_seed, other,
                    training_cases=training_cases, prior_requests=self.approved_requests)
                _need(self.budget == CAP and len(self.attempts) <= CAP,
                      "The fixed amendment cap changed during execution")
                # A finished event may replay; a new physical call is allowed
                # only at its unique next ledger index.
                if self.cursor == len(self.store.head["events"]):
                    _need(len(self.attempts) == BASE_ATTEMPTS + call_index,
                          "An uncommitted physical attempt consumed the remaining allowance")
                value = super().execute(input_spec, role=role, intervention=intervention,
                                        controller=controller, **kwargs)
                self.approved_requests.append(request)
                _need(value.get("process_error") is None and value.get("oracle_eligible") is True and
                      type(value.get("failure")) is bool and type(value.get("return")) in (int, float) and
                      math.isfinite(value["return"]),
                      "A real saved native evaluation is ineligible; stop and review without another attempt")
                progress(phase="missing_pair_evaluation", tester_rep=self.tester_rep,
                         amendment_pair_calls=call_index + 1, amendment_pair_total=60,
                         physical_execution=value["physical_index"], reused=bool(value.get("replayed")))
                return value

            def decision(self, decision=None, **kwargs):
                value = dict(decision or {})
                value.update(kwargs)
                _need(self.cursor == BASE_EVENTS + 60 and len(self.approved_requests) == 60 and
                      value.get("record_id") == RECORD_ID and value.get("training_block") == 10 and
                      value.get("operator") == {"operator": "NEI", "fraction": 0.5} and
                      value.get("original_training_id") == ORIGINAL and value.get("mutant_training_id") == NEI,
                      "Only the measured missing block-10 NEI pair decision may be appended")
                return super().decision(value)

            record_decision = decision

        for rep, unit_id in TARGETS.items():
            baseline = baselines[unit_id]
            current = _read_current(root, unit_id, guard_module, baseline, training_cases)
            # No other writer is allowed to alter a target after all-six admission.
            _need(current["head_raw"] == admitted[unit_id]["head_raw"] and
                  current["ledger_raw"] == admitted[unit_id]["ledger_raw"],
                  "Target changed after amendment admission; stop concurrent writers")
            progress(phase="targeted_unit_start", framework="μPRL", condition="native_learning",
                     tester_rep=rep, unit_id=unit_id, fixed_physical_cap=CAP)
            if current["validation"]["finished"]:
                item = _export_current(root, run_root, unit_id, guard_module, baseline, training_cases)
                item["reused"] = True
                results.append(item)
                progress(phase="targeted_unit_reused", tester_rep=rep, reused=True)
                continue
            unit = copy.deepcopy(baseline["unit"])
            store = UnitStore(root / "units" / unit_id, copy.deepcopy(baseline["head"]["identity"]))
            _need(digest(store.head) == guard_module.digest(current["head"]),
                  "UnitStore did not load the admitted current head")
            ctx = GuardedContext(cfg, subject, store, progress, unit, root, approved_baseline=baseline)
            hardware = hardware_info()
            hardware["targeted_amendment"] = {**amendment, "run_id": run_id,
                "runtime_receipt_sha256": runtime_hash,
                "execution_device": runtime_receipt["execution_device"],
                "native_policy_training_enabled": False,
                "efficiency_scope": "separate amended continuation invocation"}
            invocation = store.begin_invocation(hardware)
            tick = time.monotonic()
            ctx.invocation_id, ctx.invocation_started = invocation, tick
            try:
                summary = nf.run_muprl(ctx, state=ctx.state)
                _need(isinstance(summary, dict) and summary.get("framework") == "μPRL",
                      "Frozen native method returned an unexpected result")
                summary = copy.deepcopy(summary)
                summary["primary_complete"] = bool(summary.get("complete", False))
                summary["method_status"] = summary.get("status")
                summary["independent_validation"] = {"complete": True, "status": "not_applicable"}
                # The frozen method checkpoints its new pair before returning.
                # An extra final checkpoint preserves its original campaign order.
                ctx.checkpoint(ctx.state or {})
                store.mark_elapsed(invocation, time.monotonic() - tick, finished=True)
                store.finish(summary)
                checked = _read_current(root, unit_id, guard_module, baseline, training_cases)
                _need(checked["validation"]["finished"],
                      "Native population procedure remains pending; no extra cap will be added")
            except (KeyboardInterrupt, SystemExit) as exc:
                interrupted = True
                try:
                    store.mark_elapsed(invocation, time.monotonic() - tick, finished=True)
                except Exception as save_error:
                    errors.append({"unit_id": unit_id, "operation": "save_interruption_timing",
                                   "type": type(save_error).__name__, "message": str(save_error)})
                errors.append({"unit_id": unit_id, "type": type(exc).__name__, "message": str(exc)})
            except Exception as exc:
                try:
                    store.mark_elapsed(invocation, time.monotonic() - tick, finished=True)
                except Exception as save_error:
                    errors.append({"unit_id": unit_id, "operation": "save_error_timing",
                                   "type": type(save_error).__name__, "message": str(save_error)})
                errors.append({"unit_id": unit_id, "type": type(exc).__name__, "message": str(exc)})
            item = _export_current(root, run_root, unit_id, guard_module, baseline, training_cases)
            item["reused"] = False
            results.append(item)
            _write_json(run_root / "RUN_RESULT.json", {"status": "running", "units": results, "errors": errors})
            if interrupted or errors:
                break
            progress(phase="targeted_unit_finished", tester_rep=rep, reused=False,
                     completed_targets=len(results), requested_targets=len(TARGETS))

        # Export all six, including targets not reached after a clean stop.  The
        # per-unit original journals remain authoritative and are never copied
        # over from this reporting tree.
        reported = {item["unit_id"] for item in results}
        for unit_id in TARGETS.values():
            if unit_id not in reported:
                item = _export_current(root, run_root, unit_id, guard_module, baselines[unit_id], training_cases)
                item["reused"] = True
                results.append(item)
        complete = all(item["procedure_complete"] for item in results) and len(results) == 6
        result = {"schema": VERSION,
            "status": "targeted_execution_complete" if complete else ("interrupted" if interrupted else "blocked" if errors else "targeted_execution_pending"),
            "targeted_procedures_complete": complete, "native_validity_certified": False,
            "full_publication_refresh_performed": False,
            "derived_population_files_export_complete": all(
                item["population_evidence_file_status"] == "copied_and_bound_to_saved_summary"
                for item in results),
            "publication_refresh_required": True,
            "fixed_physical_cap": CAP, "original_cap_preserved_in_frozen_manifest": 1200,
            "targeted_unit_count": 6, "completed_targeted_units": sum(x["procedure_complete"] for x in results),
            "new_committed_episode_events_total": sum(x["new_committed_episode_events"] for x in results),
            "units": results, "errors": errors, "finished_at": _utc(),
            "elapsed_wall_seconds": time.monotonic() - started,
            "amendment_root": str(amendment_root), "run_directory": str(run_root),
            "export_root": str(run_root), "export_directory": str(run_root),
            "resume_rule": "Use the same cell and amendment directory; the total cap stays 1201. New uncommitted attempts require review.",
            "reporting_rule": "Refresh publication in a separately identified amended report; do not replace the original frozen report."}
        _write_json(run_root / "RUN_RESULT.json", result)
        _write_json(amendment_root / "LATEST_RUN.json", {"run_directory": str(run_root),
                    "run_result": str(run_root / "RUN_RESULT.json"), "status": result["status"],
                    "finished_at": result["finished_at"]})
        progress(phase=result["status"], completed_targets=result["completed_targeted_units"],
                 requested_targets=6, new_committed_episode_events_total=result["new_committed_episode_events_total"])
        return result
    finally:
        if originals is not None:
            nf._asset, nf.load_asset_network, nf.ensure_learning_asset, nl.ensure_learning_asset = originals
        if owned_progress is not None:
            owned_progress.__exit__(None, None, None)
        try:
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)
        finally:
            lock_stream.close()
