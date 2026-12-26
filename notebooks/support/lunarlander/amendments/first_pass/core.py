"""Recover only reviewed first-pass gaps without changing the frozen package.

This extension has its own immutable amendment and code identity. The original
manifest remains the BASE protocol, not the complete provenance of an amended
execution. Original immutable event histories and interrupted attempts remain.
Only the first-repetition F-Oracle and MDPFuzz validation allowances gain one
attempt each. No native learner or full-campaign analysis is invoked here.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import csv
import functools
import hashlib
import io as stringio
import json
import os
import shutil
import time
import traceback
import uuid
import zipfile

from .native_helper import sanitize_cusum_diagnostics
from .guard_helper import writer_guard, inventory_prerequisites
from .reference_helper import recover_reference
from .validation_helper import recover_one_validation

VERSION = "1.0.0"
STUDY_ID = "muzero_lunarlander_reconstructed_0825bd_v1"
FINGERPRINT = "0d08f21e541a70e8942633790ec92ee87bd4b046c513e68ccb12114d88f03358"
CHECKPOINT = "e35caa344e5128ff087e7c4c65e6a202a4f9a3f5f57ddc24aa3f9f55a027e3db"
COMPANION = "dd16075d2cf918e6890f94abcda9a1814b68ce44871811e81c91a4dbd5c5f862"
TARGETS = {
    "CUSUM-RL": ("69393b4616214fc7172e", "offline_stationarity"),
    "F-Oracle": ("acdb32e6ee85caddf5e4", "native_learning"),
    "MDPFuzz": ("612de7b6755e5b552bb4", "sham"),
}
FOLDER = "first_pass_recovery_v1"


def _now():
    return datetime.now(timezone.utc).isoformat()


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_identity():
    files = {p.name: _sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))
             if not p.name.startswith("test_")}
    raw = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return {"version": VERSION, "files": files,
            "sha256": hashlib.sha256(raw).hexdigest()}


def _readonly_store(path, expected=None):
    from lunar_revision.io import load_envelope, digest, IntegrityError
    from lunar_revision.persistence import UnitStore
    path = Path(path)
    try:
        head = load_envelope(path / "commit.json.gz")
    except Exception:
        head = load_envelope(path / "commit.previous.json.gz")
    if expected is not None and digest(head["identity"]) != digest(expected):
        raise IntegrityError("Recovery target has a different committed identity: " + str(path))
    return UnitStore(path, head["identity"], readonly=True)


def _unit(config, framework):
    uid, condition = TARGETS[framework]
    return {"framework": framework, "condition": condition,
            "tester_rep": 1, "unit_id": uid}


def _expected_identity(config, manifest, framework):
    return {**_unit(config, framework), "task": config["task"],
            "study_id": config["study_id"], "study_fingerprint": manifest["study_fingerprint"],
            "subject_id": manifest["subject_id"], "source_id": manifest["source"]["source_id"],
            "worker_assignment": {"worker_count": 1, "worker_index": 0}}


def _attempts(store):
    from lunar_revision.io import load_envelope
    p = store.root / "physical_attempts.json.gz"
    return load_envelope(p) if p.is_file() else []


def _snapshot(store):
    from lunar_revision.io import digest
    attempts = _attempts(store)
    return {"identity": store.identity, "head_hash": digest(store.head),
            "event_references": deepcopy(store.head["events"]),
            "event_count": len(store.head["events"]),
            "algorithm_state_reference": store.head.get("algorithm_state"),
            "algorithm_cursor": store.head.get("algorithm_cursor"),
            "complete": bool(store.head.get("complete")),
            "summary": deepcopy(store.head.get("summary")),
            "attempt_count": len(attempts), "attempt_hash": digest(attempts),
            "attempt_statuses": [a.get("status") for a in attempts]}


def _coverage(root):
    from lunar_revision.io import read_json, digest
    expected = read_json(Path(root) / "expected_units.json")
    rows = []
    for unit in expected:
        if int(unit["tester_rep"]) != 1:
            continue
        path = Path(root) / "units" / unit["unit_id"]
        if not (path / "commit.json.gz").exists() and not (path / "commit.previous.json.gz").exists():
            rows.append({**unit, "recorded": False, "complete": False, "status": "missing"})
            continue
        store = _readonly_store(path)
        summary = store.head.get("summary") or {}
        rows.append({**unit, "recorded": True, "complete": bool(store.head["complete"]),
                     "status": summary.get("status", "pending"),
                     "reason": summary.get("reason", ""), "head_hash": digest(store.head),
                     "recovery_amendments": sorted(store.head.get("recovery_amendments", {})),
                     "scope": "commit-head coverage only; full metrics were not recomputed"})
    return rows


def _backup_small_files(source, destination, expected):
    from lunar_revision.io import atomic_bytes, IntegrityError, read_json, write_json, load_envelope, digest
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination / "snapshot_files.json"
    if marker.exists():
        for name, hashed in read_json(marker).items():
            if not (destination / name).is_file() or _sha(destination / name) != hashed:
                raise IntegrityError("An original recovery snapshot is missing or changed")
        return str(destination)
    current = _readonly_store(source)
    if digest(current.head) != expected["head_hash"] or digest(_attempts(current)) != expected["attempt_hash"]:
        raise IntegrityError("An initial snapshot is incomplete and the live evidence has advanced; later heads will not be mislabeled as original")
    hashes = {}
    for name in ("commit.json.gz", "commit.previous.json.gz", "physical_attempts.json.gz"):
        p = source / name
        if not p.exists():
            continue
        target = destination / name
        if not target.exists():
            atomic_bytes(target, p.read_bytes())
        elif _sha(target) != _sha(p):
            raise IntegrityError("Partial initial backup differs from the original evidence")
        hashes[name] = _sha(target)
    write_json(marker, hashes)
    return str(destination)


def _bind(store, amendment, operation):
    from lunar_revision.io import digest, IntegrityError
    entry = {"amendment_id": amendment["amendment_id"],
             "extension_sha256": amendment["extension"]["sha256"],
             "base_study_fingerprint": amendment["base_study_fingerprint"],
             "operation": operation,
             "interpretation": "Explicit recovery supplement; original physical attempts remain counted"}
    old = store.head.setdefault("recovery_amendments", {}).get(amendment["amendment_id"])
    if old is not None and digest(old) != digest(entry):
        raise IntegrityError("A different recovery binding already occupies this amendment ID")
    if old is None:
        store.head["recovery_amendments"][amendment["amendment_id"]] = entry
        store._save_head()
    return entry


def _cfg(config, framework):
    result = deepcopy(config)
    result.update(mode="continue_campaign", selected_repetitions=[1],
                  frameworks=[framework], conditions=[TARGETS[framework][1]],
                  device="cpu", stages=["validation"], allow_native_learning=False,
                  worker_id="worker_0", worker_count=1, worker_index=0)
    result["native"]["active_training_blocks"] = [1]
    return result


class _NoEpisodeSubject:
    def __init__(self, manifest):
        self.subject_manifest = manifest

    def run_episode(self, *args, **kwargs):
        raise RuntimeError("Offline recovery is not authorized to execute an episode")


def _set_cpu_threads(config):
    import torch
    torch.set_num_threads(int(config["cpu_threads"]))


def _context(config, manifest, framework, subject, progress, root):
    from lunar_revision.persistence import UnitStore
    from lunar_revision.context import ExperimentContext
    unit = _unit(config, framework)
    store = UnitStore(Path(root) / "units" / unit["unit_id"],
                      _expected_identity(config, manifest, framework))
    return ExperimentContext(_cfg(config, framework), subject, store, progress, unit, root)


@contextmanager
def _invocation(ctx, amendment, operation):
    from lunar_revision.progress import hardware_info
    hardware = hardware_info()
    hardware = {k: v for k, v in hardware.items()
                if k not in {"cuda", "device", "device_memory_bytes"}}
    hardware.update(execution_device="cpu", parallel_process_count=1,
                    live_worker_processes_at_invocation_start=1,
                    recovery_amendment_id=amendment["amendment_id"],
                    recovery_extension_sha256=amendment["extension"]["sha256"],
                    recovery_operation=operation,
                    timing_scope="Targeted recovery; do not pool with the five-worker production timings")
    invocation = ctx.store.begin_invocation(hardware)
    tick = time.monotonic()
    ctx.invocation_id = invocation
    ctx.invocation_started = tick
    try:
        yield
    finally:
        # Historical unfinished invocation records are deliberately untouched.
        ctx.store.mark_elapsed(invocation, time.monotonic() - tick, finished=True)


def recover_cusum(ctx, amendment):
    from lunar_revision import native_frameworks as native
    from lunar_revision.io import digest, IntegrityError
    if ctx.framework != "CUSUM-RL" or ctx.condition != "offline_stationarity" or ctx.tester_rep != 1:
        raise IntegrityError("CUSUM recovery is limited to the reviewed first-repetition unit")
    if ctx.store.head.get("complete"):
        return {"status": "already_complete", "reused": True, "new_physical_executions": 0,
                "summary": ctx.store.head.get("summary")}
    state = ctx.state
    if not isinstance(state, dict) or len(state.get("trajectories", [])) != 24:
        raise IntegrityError("Expected the 24 already checkpointed CUSUM trajectories; no recollection is authorized")
    if len(_attempts(ctx.store)) != 24 or any(a.get("status") != "finished" for a in _attempts(ctx.store)):
        raise IntegrityError("CUSUM attempt history differs from the reviewed 24 completed trajectories")
    trajectory_ids = [t["episode_id"] for t in state["trajectories"]]
    episodes = [ctx.store.read(i)["result"]["episode_id"]
                for i in range(len(ctx.store.head["events"]))
                if ctx.store.read(i).get("record_type") == "episode"]
    if trajectory_ids != episodes or len(set(trajectory_ids)) != 24:
        raise IntegrityError("CUSUM checkpoint trajectories differ from the committed episode sequence")
    original = native.linear_fqi_cusum
    before_attempts = digest(_attempts(ctx.store))
    binding = _bind(ctx.store, amendment, "offline_CUSUM_diagnostic_encoding")

    def repaired(*args, **kwargs):
        result = sanitize_cusum_diagnostics(original(*args, **kwargs))
        result["recovery_provenance"] = binding
        return result

    try:
        native.linear_fqi_cusum = repaired
        with _invocation(ctx, amendment, "offline_CUSUM_diagnostic_encoding"):
            summary = native.run_cusum(ctx, state=ctx.state)
            summary.update(primary_complete=bool(summary["complete"]),
                           method_status=summary["status"],
                           independent_validation={"complete": True, "status": "not_applicable"},
                           recovery_provenance=binding,
                           native_verdicts=[{"control": d.get("control"), "status": d.get("status"),
                                             "native_alarm": d.get("native_alarm"), "p_value": d.get("p_value"),
                                             "inference_eligible": d.get("inference_eligible")}
                                            for d in summary.get("native_decisions", [])],
                           procedure_completion_is_not_statistical_identification=True)
            ctx.store.finish(summary)
    finally:
        native.linear_fqi_cusum = original
    if digest(_attempts(ctx.store)) != before_attempts:
        raise IntegrityError("Offline CUSUM recovery unexpectedly changed its physical attempt history")
    return {"status": "recovered", "new_physical_executions": 0,
            "native_verdicts": summary["native_verdicts"], "summary": summary}


def _f_amendment(amendment, identity):
    return {"amendment_id": amendment["amendment_id"], "unit_id": TARGETS["F-Oracle"][0],
            "study_fingerprint": identity["study_fingerprint"], "source_id": identity["source_id"],
            "original_physical_cap": 3, "amended_physical_cap": 4, "max_new_attempts": 1,
            "allow_new_reference_execution": True,
            "reason": "Replace at most one reviewed interrupted attempt; retain its cost and the original three-attempt record"}


def _v_amendment(amendment):
    return {"amendment_id": amendment["amendment_id"], "unit_id": TARGETS["MDPFuzz"][0],
            "original_fingerprint": amendment["base_study_fingerprint"],
            "original_validation_attempt_count": 500, "allowed_extra_attempts": 1}


def _validate_base(config, package_root, companion):
    from lunar_revision import campaign
    from lunar_revision.config import scientific_config
    from lunar_revision.io import read_json, digest, IntegrityError
    package_root = Path(package_root).resolve()
    if campaign.package_root().resolve() != package_root:
        raise IntegrityError("The imported backend does not match the notebook's PACKAGE_ROOT")
    if _sha(companion.__file__) != COMPANION:
        raise IntegrityError("Unexpected parallel companion version; no recovery work was started")
    if config.get("study_id") != STUDY_ID or config.get("task") != "muzero_lunarlander":
        raise IntegrityError("This recovery is restricted to the reviewed LunarLander study")
    if config.get("worker_count") != 1 or config.get("worker_index") != 0:
        raise IntegrityError("The saved legacy partition must remain worker_count=1, worker_index=0")
    root = campaign.study_root(config)
    manifest = read_json(root / "manifest.json")
    if manifest.get("study_fingerprint") != FINGERPRINT:
        raise IntegrityError("This is not the reviewed frozen study fingerprint")
    fingerprint_payload = {k: v for k, v in manifest.items()
                           if k not in {"subject", "study_fingerprint"}}
    if digest(fingerprint_payload) != manifest["study_fingerprint"]:
        raise IntegrityError("The frozen manifest content no longer matches its recorded fingerprint")
    if digest(scientific_config(config)) != digest(manifest["scientific_config"]):
        raise IntegrityError("Notebook scientific settings differ from the frozen study; restore the original settings")
    source = campaign.source_manifest()
    if digest(source) != digest(manifest["source"]):
        raise IntegrityError("The original package source changed; source guards will not be bypassed")
    if manifest["subject"]["checkpoint"]["source_sha256"] != CHECKPOINT:
        raise IntegrityError("The recorded checkpoint is not the reviewed checkpoint")
    for framework in TARGETS:
        _readonly_store(root / "units" / TARGETS[framework][0],
                        _expected_identity(config, manifest, framework))
    return campaign, root, manifest


def _amendment(root, manifest, extension, before, snapshots):
    from lunar_revision.io import read_json, write_json, digest, IntegrityError
    folder = Path(root) / "recovery" / FOLDER
    path = folder / "amendment.json"
    if path.exists():
        value = read_json(path)
        content = {k: v for k, v in value.items() if k != "amendment_id"}
        if digest(content) != value.get("amendment_id"):
            raise IntegrityError("Recovery amendment failed its content identity check")
        if value["extension"] != extension or value["base_study_fingerprint"] != manifest["study_fingerprint"]:
            raise IntegrityError("A different recovery extension already owns this amendment; no new allowance is granted")
        return folder, value
    # Verify the exact reviewed gaps before granting any new physical allowance.
    f = snapshots["F-Oracle"]
    v = snapshots["MDPFuzz_validation"]
    if f["attempt_count"] != 3 or f["event_count"] != 2 or f["attempt_statuses"].count("interrupted_unknown_outcome") != 1:
        raise IntegrityError("F-Oracle is no longer the reviewed 2-complete/3-attempt gap; inspect it before applying this amendment")
    if v["attempt_count"] != 500 or v["event_count"] != 499 or v["attempt_statuses"].count("interrupted_unknown_outcome") != 1:
        raise IntegrityError("MDPFuzz validation is no longer the reviewed 499-complete/500-attempt gap")
    value = {"schema": "lunar_first_pass_recovery_amendment_v1", "created_at": _now(),
             "study_id": manifest["study_id"], "base_study_fingerprint": manifest["study_fingerprint"],
             "base_source_id": manifest["source"]["source_id"],
             "base_manifest_sha256": _sha(Path(root) / "manifest.json"),
             "subject_id": manifest["subject_id"], "checkpoint_sha256": CHECKPOINT,
             "extension": extension, "original_targets": snapshots,
             "original_first_repetition_coverage": before,
             "scope": "Explicit amended continuation; base manifest alone is not the full provenance of recovered results",
             "allowances": {"F-Oracle_reference": {"original_attempt_cap": 3, "effective_attempt_cap": 4,
                             "additional_attempts": 1, "target_completed_reference_episodes": 3},
                            "MDPFuzz_sham_validation": {"original_attempt_cap": 500, "effective_attempt_cap": 501,
                             "additional_attempts": 1, "target_completed_validation_pairs": 500}},
             "max_new_physical_executions": 2, "max_learning_episodes": 0, "max_optimizer_updates": 0,
             "interrupted_attempts_remain_counted": True,
             "same_amendment_never_grants_a_second_replacement": True,
             "primary_search_budget_horizon_seeds_and_oracles_changed": False,
             "timing_scope": "New recovery invocations are separately identified; incomplete historical timings remain incomplete",
             "not_completed_by_this_recovery": ["F-Oracle native learning/populations", "RLMutation and muPRL remaining training blocks",
                 "missing Indago history", "pi-Fuzz relaxation evidence", "FS specification mapping", "bounded inconclusive native outcomes"]}
    value["amendment_id"] = digest(value)
    folder.mkdir(parents=True, exist_ok=True)
    write_json(path, value)
    return folder, value


def _report_context(root):
    from lunar_revision.io import read_json
    folder = Path(root) / "recovery" / FOLDER
    return {"required_interpretation": "This study contains explicitly amended recovery executions. Read the amendment and recovery report; the original base manifest is not their complete provenance.",
            "amendment": read_json(folder / "amendment.json"),
            "recovery_report": read_json(folder / "recovery_report.json") if (folder / "recovery_report.json").exists() else None}


def attach_report_context(diagnostic_zip, root):
    """Append one unique supplementary entry; do not reread/recompute raw metrics."""
    from lunar_revision.io import canonical_bytes
    entry = "recovery_amendments/REQUIRED_RECOVERY_CONTEXT.json"
    raw = canonical_bytes(_report_context(root))
    path = Path(diagnostic_zip)
    with zipfile.ZipFile(path, "r") as archive:
        if entry in archive.namelist():
            if archive.read(entry) != raw:
                raise RuntimeError("This older ZIP already contains a different recovery snapshot; preserve it and export a new review")
            return str(path)
    temporary = path.with_name(path.name + ".recovery_" + uuid.uuid4().hex + ".tmp")
    try:
        shutil.copyfile(path, temporary)
        with zipfile.ZipFile(temporary, "a", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(entry, raw)
        with zipfile.ZipFile(temporary, "r") as archive:
            if archive.read(entry) != raw:
                raise RuntimeError("Recovery ZIP attachment did not verify")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return str(path)


def install_report_attachment(companion, root):
    """Parent-only reporting hook; original companion/worker code stays unchanged."""
    key = "_lunar_first_recovery_original_run_parallel"
    original = getattr(companion, key, None) or companion.run_parallel
    setattr(companion, key, original)
    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        result = original(*args, **kwargs)
        report = result.get("report") or {}
        supplied = args[0] if args else kwargs.get("config", {})
        from lunar_revision import campaign
        same_root = supplied.get("study_id") == STUDY_ID and campaign.study_root(supplied).resolve() == Path(root).resolve()
        if same_root and report.get("diagnostic_zip"):
            if not Path(report["diagnostic_zip"]).resolve().is_relative_to(Path(root).resolve()):
                raise RuntimeError("Review ZIP is outside the amended study; no attachment was written")
            attach_report_context(report["diagnostic_zip"], root)
            report["recovery_amendment_context_included"] = True
            print("Recovery amendment context included in the new diagnostic ZIP.", flush=True)
        return result
    companion.run_parallel = wrapped


def _persist_report(folder, report):
    from lunar_revision.io import write_json
    write_json(folder / "recovery_report.json", report)
    write_json(folder / "runs" / report["call_id"] / "recovery_report.json", report)


def _export(root, folder, report, amendment, before, inventory):
    from lunar_revision.io import write_json, atomic_bytes
    after = _coverage(root)
    targets = {uid for uid, _ in TARGETS.values()}
    before_by_id = {r["unit_id"]: r for r in before}
    changed_other = [r["unit_id"] for r in after if r["unit_id"] not in targets
                     and r.get("head_hash") != before_by_id[r["unit_id"]].get("head_hash")]
    report.update(finished_at=_now(), base_study_fingerprint=amendment["base_study_fingerprint"],
                  amendment_id=amendment["amendment_id"],
                  unrelated_unit_heads_unchanged=not changed_other,
                  unexpected_changed_unit_ids=changed_other,
                  recorded_units=sum(bool(r["recorded"]) for r in after),
                  completed_units=sum(bool(r["complete"]) for r in after),
                  full_metrics_recomputed=False,
                  completion_note="Coverage is current committed-head status. This is a recovery supplement, not a fresh full statistical analysis.")
    if changed_other:
        report["status"] = "unexpected_concurrent_change"
    report["after_targets"] = {}
    for framework, (uid, _) in TARGETS.items():
        store = _readonly_store(Path(root) / "units" / uid)
        snap = _snapshot(store)
        initial = amendment["original_targets"][framework]
        report["after_targets"][framework] = snap
        if snap["event_references"][:initial["event_count"]] != initial["event_references"]:
            report["status"] = "original_event_prefix_changed"
    val = _readonly_store(Path(root) / "validation_units" / TARGETS["MDPFuzz"][0])
    report["after_targets"]["MDPFuzz_validation"] = _snapshot(val)
    orig = amendment["original_targets"]["MDPFuzz_validation"]
    if val.head["events"][:orig["event_count"]] != orig["event_references"]:
        report["status"] = "original_validation_prefix_changed"
    if report["status"] in {"unexpected_concurrent_change", "original_event_prefix_changed", "original_validation_prefix_changed"}:
        report["targeted_gaps_resolved"] = False
    report["physical_attempt_deltas_from_original"] = {
        "CUSUM-RL": report["after_targets"]["CUSUM-RL"]["attempt_count"] - amendment["original_targets"]["CUSUM-RL"]["attempt_count"],
        "F-Oracle": report["after_targets"]["F-Oracle"]["attempt_count"] - amendment["original_targets"]["F-Oracle"]["attempt_count"],
        "MDPFuzz_primary": report["after_targets"]["MDPFuzz"]["attempt_count"] - amendment["original_targets"]["MDPFuzz"]["attempt_count"],
        "MDPFuzz_validation": report["after_targets"]["MDPFuzz_validation"]["attempt_count"] - orig["attempt_count"],
    }
    _persist_report(folder, report)
    write_json(folder / "prerequisite_inventory.json", inventory)
    write_json(folder / "coverage_after.json", after)
    out = stringio.StringIO()
    fields = ["framework", "condition", "tester_rep", "unit_id", "recorded", "complete", "status", "reason", "recovery_amendments"]
    writer = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore")
    writer.writeheader(); writer.writerows(after)
    atomic_bytes(folder / "coverage_after.csv", out.getvalue().encode())
    note = ("# LunarLander first-pass recovery supplement\n\n"
            "This is an explicitly amended continuation of the recorded base study. "
            "Original interrupted attempts and immutable event prefixes are retained. "
            "The allowance is at most one extra F-Oracle reference attempt and one extra "
            "MDPFuzz/sham validation attempt, with no training.\n\n"
            "CUSUM diagnostic serialization can be repaired while its scientific result "
            "remains inconclusive. F-Oracle reference completion does not complete its "
            "native training/population assay. Missing prerequisites are not fabricated.\n\n"
            "Read amendment.json, recovery_report.json, and coverage_after.csv. "
            "Full episode metrics were not recomputed. Keep the previous full diagnostic "
            "ZIP and use this supplement with it. Recovery timing must not be pooled "
            "with ordinary five-worker production timing.\n")
    atomic_bytes(folder / "REVIEW_RECOVERY.md", note.encode())
    target = folder / "runs" / report["call_id"] / "LunarLander_First_Recovery_Diagnostics.zip"
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".pending.zip")
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in ("amendment.json", "recovery_report.json", "coverage_after.json", "coverage_after.csv", "prerequisite_inventory.json", "REVIEW_RECOVERY.md"):
            archive.write(folder / name, name)
        for p in sorted((folder / "before").rglob("*.gz")):
            archive.write(p, str(p.relative_to(folder)))
        seen = set()
        def add_evidence(path):
            path = Path(path)
            if path.is_file():
                name = "current_evidence/" + str(path.relative_to(root))
                if name not in seen:
                    archive.write(path, name)
                    seen.add(name)
        # Only the three target heads, their new events, and the matched primary
        # for the new validation are exported; no all-campaign trace scan occurs.
        new_validation_ids = set()
        for name, (uid, _) in TARGETS.items():
            store = _readonly_store(Path(root) / "units" / uid)
            for fn in ("commit.json.gz", "commit.previous.json.gz", "physical_attempts.json.gz"):
                add_evidence(store.root / fn)
            for ref in store.head["events"][amendment["original_targets"][name]["event_count"]:]:
                add_evidence(store.root / ref["path"])
            if name in {"CUSUM-RL", "F-Oracle"} and store.head.get("algorithm_state"):
                add_evidence(store.root / store.head["algorithm_state"])
        for fn in ("commit.json.gz", "commit.previous.json.gz", "physical_attempts.json.gz"):
            add_evidence(val.root / fn)
        for ref in val.head["events"][orig["event_count"]:]:
            add_evidence(val.root / ref["path"])
            row = val.read(ref["index"])
            new_validation_ids.add(row["fault_episode_id"])
        for p in (val.root / "recovery_amendments").glob("*.json.gz"):
            add_evidence(p)
        if new_validation_ids:
            primary = _readonly_store(Path(root) / "units" / TARGETS["MDPFuzz"][0])
            for i, ref in enumerate(primary.head["events"]):
                row = primary.read(i)
                if row.get("record_type") == "episode" and row["result"]["episode_id"] in new_validation_ids:
                    add_evidence(primary.root / ref["path"])
                    new_validation_ids.remove(row["result"]["episode_id"])
                    if not new_validation_ids:
                        break
            if new_validation_ids:
                raise RuntimeError("Recovered validation has no matching primary evidence for export")
        for p in sorted(Path(__file__).parent.glob("*.py")):
            if not p.name.startswith("test_"):
                archive.write(p, "recovery_extension/" + p.name)
    os.replace(temp, target)
    write_json(folder / "latest_recovery.json", {"call_id": report["call_id"],
        "diagnostic_zip": str(target), "report": str(target.parent / "recovery_report.json")})
    return target, report


def recover_first_pass(config, package_root, *, companion, execute=True):
    """Recover the three reviewed units; never start training or a campaign."""
    from lunar_revision.io import read_json, write_json, digest, IntegrityError
    from lunar_revision.config import scientific_config, resolve_agents_root
    from lunar_revision.progress import Progress
    original_config_hash = digest(config)
    campaign, root, manifest = _validate_base(config, package_root, companion)
    extension = code_identity()
    before = _coverage(root)
    snapshots = {name: _snapshot(_readonly_store(root / "units" / uid))
                 for name, (uid, _) in TARGETS.items()}
    snapshots["MDPFuzz_validation"] = _snapshot(_readonly_store(root / "validation_units" / TARGETS["MDPFuzz"][0]))
    plan = {"study_id": STUDY_ID, "max_new_physical_executions": 2,
            "native_learning_episodes": 0, "optimizer_updates": 0,
            "CUSUM": "recompute two offline controls from the saved 24 trajectories",
            "F_Oracle": "finish only the 3-reference calibration; native learning remains pending",
            "MDPFuzz_sham": "finish only the missing matched-clean validation",
            "scope": "Two explicitly recorded replacement-attempt allowances; no implicit further retry",
            "full_campaign_or_full_analysis_started": False}
    print(json.dumps(plan, indent=2), flush=True)
    if not execute:
        return {"status": "inspection_only", "plan": plan, "targets": snapshots}

    report = {"schema": "lunar_first_pass_recovery_report_v1", "started_at": _now(),
              "call_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8],
              "status": "running", "plan": plan, "operations": {}, "training_executed": False,
              "checkpoint_restores": 0, "extension": extension}
    inventory = {"status": "not_yet_inspected"}
    folder = None; amendment = None
    with writer_guard(root, companion) as guard:
        # Read again after ownership is secured, before freezing initial snapshots.
        before = _coverage(root)
        snapshots = {name: _snapshot(_readonly_store(root / "units" / uid))
                     for name, (uid, _) in TARGETS.items()}
        snapshots["MDPFuzz_validation"] = _snapshot(_readonly_store(root / "validation_units" / TARGETS["MDPFuzz"][0]))
        folder, amendment = _amendment(root, manifest, extension, before, snapshots)
        install_report_attachment(companion, root)
        report["writer_guard"] = guard
        for name, (uid, _) in TARGETS.items():
            _backup_small_files(root / "units" / uid, folder / "before" / "units" / uid,
                                amendment["original_targets"][name])
        _backup_small_files(root / "validation_units" / TARGETS["MDPFuzz"][0],
                            folder / "before" / "validation_units" / TARGETS["MDPFuzz"][0],
                            amendment["original_targets"]["MDPFuzz_validation"])
        # Source modules are small and durable; original package remains untouched.
        for p in Path(__file__).parent.glob("*.py"):
            if p.name.startswith("test_"):
                continue
            dest = folder / "extension" / p.name
            dest.parent.mkdir(exist_ok=True)
            if not dest.exists():
                from lunar_revision.io import atomic_bytes
                atomic_bytes(dest, p.read_bytes())
            elif _sha(dest) != _sha(p):
                raise IntegrityError("Saved recovery code differs from the immutable amendment")
        _persist_report(folder, report)
        status_path = root / "status" / "first_pass_recovery.json"
        with Progress(status_path, 15) as progress:
            subject = None
            try:
                # The dummy subject makes accidental extra CUSUM simulation fail.
                ctx = _context(config, manifest, "CUSUM-RL", _NoEpisodeSubject(manifest["subject"]), progress, root)
                progress(phase="offline_recovery", framework="CUSUM-RL", condition="offline_stationarity")
                report["operations"]["CUSUM-RL"] = recover_cusum(ctx, amendment)
                _persist_report(folder, report)

                fstore = _readonly_store(root / "units" / TARGETS["F-Oracle"][0])
                fstate = fstore.algorithm_state() or {}
                vstore = _readonly_store(root / "validation_units" / TARGETS["MDPFuzz"][0])
                fsnap = _snapshot(fstore); vsnap = _snapshot(vstore)
                need_f = not fstate.get("reference") and fsnap["event_count"] < 3 and fsnap["attempt_count"] < 4
                need_v = vsnap["event_count"] < 500 and vsnap["attempt_count"] < 501
                if need_f or need_v:
                    _set_cpu_threads(config)
                    restore_cfg = _cfg(config, "F-Oracle")
                    restore_cfg["local_work_root"] = str(Path(config["local_work_root"]) / "first_pass_recovery")
                    progress(phase="restoring_once", framework="recovery", condition="clean")
                    subject = campaign._recover(restore_cfg, progress, "production")
                    # Normal guard is retained, without a new manifest/fingerprint.
                    checked = campaign.freeze_study(restore_cfg, subject)
                    if checked["study_fingerprint"] != amendment["base_study_fingerprint"]:
                        raise IntegrityError("Restored subject differs from the reviewed base study")
                    report["checkpoint_restores"] = 1
                else:
                    subject = _NoEpisodeSubject(manifest["subject"])

                ctx = _context(config, manifest, "F-Oracle", subject, progress, root)
                progress(phase="reference_recovery", framework="F-Oracle", condition="native_learning")
                fstate = ctx.state or {}
                fsummary = ctx.store.head.get("summary") or {}
                if fstate.get("reference"):
                    marker = fstate.get("reference_recovery") or {}
                    refs = [ctx.store.read(i)["result"]["episode_id"] for i in range(3)]
                    if (marker.get("amendment_id") != amendment["amendment_id"]
                            or marker.get("reference_hash") != digest(fstate["reference"])
                            or fstate["reference"].get("episode_ids") != refs):
                        raise IntegrityError("Saved F-Oracle reference lacks its verified recovery identity")
                finalized_reference = bool(fstate.get("reference")) and (
                    fsummary.get("status") == "reference_recovered_native_learning_pending"
                    or bool(fstate.get("records")) or bool(fsummary.get("complete")))
                if finalized_reference:
                    report["operations"]["F-Oracle"] = {"status": "reference_already_saved", "reused": True,
                        "new_physical_executions": 0, "native_learning_started": False}
                else:
                    _bind(ctx.store, amendment, "one_extra_reference_attempt")
                    with _invocation(ctx, amendment, "one_extra_reference_attempt"):
                        report["operations"]["F-Oracle"] = recover_reference(ctx, _f_amendment(amendment, ctx.store.identity))
                _persist_report(folder, report)

                ctx = _context(config, manifest, "MDPFuzz", subject, progress, root)
                progress(phase="validation_recovery", framework="MDPFuzz", condition="sham")
                if ctx.store.head.get("complete"):
                    report["operations"]["MDPFuzz_sham"] = {"status": "already_complete", "reused": True,
                        "new_physical_executions": 0}
                else:
                    previous = deepcopy(ctx.store.head.get("summary") or {})
                    if not previous.get("primary_complete"):
                        raise IntegrityError("MDPFuzz primary search is not complete; recovery will not start search")
                    binding = _bind(ctx.store, amendment, "one_extra_matched_validation_attempt")
                    with _invocation(ctx, amendment, "one_extra_matched_validation_attempt"):
                        validation = recover_one_validation(ctx, _v_amendment(amendment))
                        summary = {**previous, "independent_validation": validation,
                            "complete": bool(validation["complete"]),
                            "status": "complete_with_recovery_amendment" if validation["complete"] else "validation_pending",
                            "recovery_provenance": binding,
                            "original_validation_attempt_cap": 500,
                            "completion_requires_declared_recovery_amendment": True}
                        ctx.store.finish(summary)
                        report["operations"]["MDPFuzz_sham"] = {"status": summary["status"], "validation": validation}
                current_f = _readonly_store(root / "units" / TARGETS["F-Oracle"][0])
                current_m = _readonly_store(root / "units" / TARGETS["MDPFuzz"][0])
                current_c = _readonly_store(root / "units" / TARGETS["CUSUM-RL"][0])
                ready = bool((current_f.algorithm_state() or {}).get("reference")) and bool(current_m.head["complete"]) and bool(current_c.head["complete"])
                report["targeted_gaps_resolved"] = ready
                report["status"] = "targeted_recovery_finished" if ready else "recovery_allowance_exhausted_or_pending"
            except BaseException as exc:
                report.update(status="interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "stopped_with_error",
                              error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
                raise
            finally:
                try:
                    subject_dir = resolve_agents_root(config) / config["source_relative"]
                    inventory = inventory_prerequisites(subject_dir)
                except Exception as exc:
                    inventory = {"status": "inventory_unavailable", "error": str(exc)}
                if digest(config) != original_config_hash:
                    report["status"] = "original_configuration_changed"
                if campaign.source_manifest() != manifest["source"]:
                    report["status"] = "original_package_changed"
                target, report = _export(root, folder, report, amendment, before, inventory)
                print("Saved recovery diagnostic:", target, flush=True)
                print(json.dumps({k: report.get(k) for k in ("status", "completed_units", "recorded_units",
                      "physical_attempt_deltas_from_original", "training_executed", "unrelated_unit_heads_unchanged")}, indent=2), flush=True)
                if report["status"] in {"targeted_recovery_finished", "recovery_allowance_exhausted_or_pending"}:
                    progress(phase="finished", framework="recovery", condition="review_supplement_saved")
    install_report_attachment(companion, root)
    return {"status": report["status"], "diagnostic_zip": str(target), "report": report,
            "amendment_id": amendment["amendment_id"], "full_campaign_started": False}
