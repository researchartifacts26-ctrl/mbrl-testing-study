"""Prepare a nonresumable analysis project, preserving preparation-cost metadata.

Stop BOTH owner writers before calling. Stability checks are not a Drive lock.
Original evidence remains at its owners. This module never runs analysis,
training, or a tester, and never reads a pickle as executable data.
"""
from __future__ import annotations

from pathlib import Path
import shutil
import tempfile

import pets_parallel as p


def _id(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise p.ParallelContinuationError("Invalid content-addressed metadata ID.")
    return value


def _signature(project):
    root = project / p._RESULT_REL
    files = {root / n for n in ("manifest.json", "expected_units.json", "progress.json")}
    files.update(root.glob("progress_worker_*.json")); files.update(root.glob("status_worker_*.json"))
    files.update(root.rglob("commit_manifest.json")); files.update(root.glob("units/*/sessions/*.json"))
    files.add(project / p._NATIVE_REL / "training_index.json")
    files.update((project / p._NATIVE_REL).glob("*/manifest.json"))
    files.update((project / p._FITS_REL).glob("*/manifest.json"))
    result = {}
    for path in sorted(files):
        p._absolute(path)
        result[path.relative_to(project).as_posix()] = p._sha(path) if path.is_file() else None
    control = project / p._CONTROL_REL
    if control.exists():
        result.update({(p._CONTROL_REL / name).as_posix(): sha for name, sha in p._tree_hashes(control).items()})
    return result


def _inspect(project, role):
    from pets_revision.persistence import CommitStore
    units, training, fits = {}, set(), {}
    for directory, identity in p._unit_identities(project / p._RESULT_REL):
        stage = identity["stage"]
        if stage == "testing":
            allowed = (1, *p.REPETITIONS["A"]) if role == "A" else p.REPETITIONS["B"]
            if (identity["tester_rep"] not in allowed or identity["framework"] not in p.COMMON_FRAMEWORKS
                    or identity["condition"] not in p._EXPECTED_CONDITIONS):
                raise p.ParallelContinuationError(f"Unexpected {role} repetition/framework: {directory}")
        elif role != "A" or stage not in {"native_block", "native_population"}:
            raise p.ParallelContinuationError(f"Native work belongs only to A: {directory}")
        elif identity["condition"] != "clean" or identity["framework"] not in (*p.NATIVE_FRAMEWORKS, "RLMutation"):
            raise p.ParallelContinuationError(f"Unexpected native scope: {directory}")
        records = CommitStore(directory, identity, read_only=True).records()
        final = records[-1] if records and records[-1].get("record_type") == "method_summary" else {}
        index = p._read(directory / "commit_manifest.json")
        units[directory.name] = {"identity": identity, "owner": role, "source_path": str(directory),
            "durable_status": str(final.get("status", "unfinished")),
            "reason": final.get("summary", {}).get("reason"),
            "last_hash": index["last_hash"], "event_count": index["event_count"]}
        for row in records:
            if row.get("record_type_detail") == "training_asset_consumer":
                training.add(_id(row["training_instance_id"]))
            if row.get("mechanism") == "tester_fit_asset":
                fid, scientific = _id(row["fit_id"]), row.get("scientific_identity")
                if p._digest(scientific) != fid or (fid in fits and fits[fid] != scientific):
                    raise p.ParallelContinuationError("Conflicting recorded tester-fit identity.")
                fits[fid] = scientific
    return units, training, fits


def _metadata(projects, training, fits, staging):
    indexes, source_hashes, copied, entries, visiting = {}, {}, {}, {}, set()
    for role, project in projects.items():
        path = project / p._NATIVE_REL / "training_index.json"
        index = p._read(path) if path.is_file() else {"schema": "native_asset_index_v3", "assets": {}}
        if index.get("schema") != "native_asset_index_v3" or not isinstance(index.get("assets"), dict):
            raise p.ParallelContinuationError(f"Invalid {role} native index.")
        indexes[role] = index["assets"]

    def copy_file(role, relative, destination):
        source = projects[role] / relative
        p._absolute(source)
        digest = p._sha(source)
        source_hashes[f"{role}:{relative.as_posix()}"] = digest
        if destination in copied and copied[destination] != digest:
            raise p.ParallelContinuationError(f"Conflicting metadata bytes: {relative}")
        p._copy_exact(source, staging / destination, digest)
        copied[destination] = digest

    def visit(tid):
        _id(tid)
        if tid in entries:
            return
        if tid in visiting:
            raise p.ParallelContinuationError("Cyclic native metadata dependency.")
        visiting.add(tid)
        found = [(role, index[tid]) for role, index in indexes.items() if tid in index]
        if not found:
            raise p.ParallelContinuationError(f"Required native cost metadata missing: {tid}")
        entry = found[0][1]
        if any(p._canonical(value) != p._canonical(entry) for _, value in found):
            raise p.ParallelContinuationError(f"Conflicting native metadata for the same ID: {tid}")
        if (entry.get("training_instance_id") != tid or p._digest(entry.get("effective_request")) != tid
                or entry.get("source_id") != p.KNOWN_SOURCE_ID or entry.get("status") != "complete"):
            raise p.ParallelContinuationError(f"Incompatible consumed native metadata: {tid}")
        relative = p._NATIVE_REL / tid / "manifest.json"
        for role, _ in found:
            if p._read(projects[role] / relative) != entry:
                raise p.ParallelContinuationError(f"Native index/manifest conflict: {role}/{tid}")
            copy_file(role, relative, relative)
        lineage = entry.get("prefix_reuse") or {}
        dependencies = {lineage.get("source_training_instance_id"), lineage.get("resolved_checkpoint_owner"),
                        (entry.get("trace_source") or {}).get("training_instance_id")}
        for pointer in [entry.get("final_checkpoint", {}), *entry.get("checkpoints", {}).values()]:
            dependencies.add(pointer.get("storage_training_instance_id"))
            dependencies.add((pointer.get("inference_weights") or {}).get("storage_training_instance_id"))
        for dep in dependencies - {None, tid}:
            visit(dep)
        entries[tid] = entry
        visiting.remove(tid)

    for tid in sorted(training):
        visit(tid)
    for fid, scientific in sorted(fits.items()):
        relative = p._FITS_REL / fid / "manifest.json"
        found = [(role, project / relative) for role, project in projects.items() if (project / relative).is_file()]
        if not found:
            raise p.ParallelContinuationError(f"Required tester-fit cost metadata missing: {fid}")
        for role, path in found:
            meta = p._read(path)
            if (meta.get("fit_id") != fid or meta.get("identity") != scientific
                    or p._digest(meta.get("identity")) != fid or meta.get("created_by") != "pets_revision_3.0.0"):
                raise p.ParallelContinuationError(f"Incompatible tester-fit metadata: {role}/{fid}")
            copy_file(role, relative, relative)
    index_relative = p._NATIVE_REL / "training_index.json"
    p._atomic_json(staging / index_relative, {"schema": "native_asset_index_v3", "assets": entries})
    if p._read(staging / index_relative)["assets"] != entries:
        raise p.ParallelContinuationError("Union native index differs from original metadata.")
    copied[index_relative] = p._sha(staging / index_relative)
    return {"native_asset_ids": sorted(entries), "directly_consumed_native_ids": sorted(training),
            "tester_fit_ids": sorted(fits), "source_file_hashes": source_hashes,
            "copied_file_hashes": {k.as_posix(): v for k, v in copied.items()},
            "original_creation_costs_preserved": True, "native_payloads_copied": False,
            "tester_fit_pickles_copied": False, "payload_hashes_verified": False}


def prepare_analysis_archive(original_project_root, worker_b_project_root, analysis_project_root):
    """Return the canonical merged RESULT path; do not call analyze automatically.

    Stop A and B first. All three absolute project roots must be separate and
    non-nested; the analysis root must not exist, even as an empty directory.
    Missing/conflicting referenced cost metadata aborts publication. Temporary
    exports require extra disk space. On failure, staging is kept for diagnosis.
    Full expected inventory is retained: consult EXCLUDED_EVIDENCE.md before
    interpreting core analysis's absent-terminal-export 'not_started' rows.
    """
    original, worker = p._separate(original_project_root, worker_b_project_root)
    target = p._absolute(analysis_project_root)
    for project in (original, worker):
        p._separate(project, target)
    if target.exists():
        raise p.ParallelContinuationError("Analysis project must be new; existing roots are refused.")
    projects = {"A": original, "B": worker}
    before = {role: _signature(project) for role, project in projects.items()}
    manifests = {role: p.load_frozen_manifest(project) for role, project in projects.items()}
    if p._canonical(manifests["A"]) != p._canonical(manifests["B"]):
        raise p.ParallelContinuationError("Owner study manifests differ.")
    p.verify_frozen_source(manifests["A"])
    inspected, training, fits = {}, set(), {}
    for role, project in projects.items():
        units, tids, fids = _inspect(project, role)
        inspected[role] = units; training.update(tids)
        for fid, identity in fids.items():
            if fid in fits and fits[fid] != identity:
                raise p.ParallelContinuationError("Owners disagree on a tester-fit identity.")
            fits[fid] = identity
    target.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".pets-analysis-staging-", dir=target.parent))
    staged = work / "project"
    staged.mkdir()
    print(f"Preparing stopped-owner analysis snapshot; staging: {work}", flush=True)
    snapshots, excluded = {}, []
    for role, project in projects.items():
        receipt = p.snapshot_terminal_export(project / p._RESULT_REL, work / role, include_native=role == "A")
        snapshots[role] = receipt
        for row in receipt["excluded_units"]:
            excluded.append({**row, **inspected[role][row["job_id"]],
                "export_exclusion_reason": row["reason"],
                "core_analysis_absence_label": "not_started", "actual_not_started_claimed": False})
    from pets_revision.persistence import merge_exports
    merged = staged / p._RESULT_REL
    merge_exports([work / "A", work / "B"], merged, mode="analysis_only")
    for path in merged.glob("progress*.json"):
        progress = p._read(path)
        for jid, entry in progress.get("jobs", {}).items():
            if not (merged / "units" / _id(jid)).is_dir():
                raise p.ParallelContinuationError("Merged progress refers to a missing unit.")
            entry["path"] = str(target / p._RESULT_REL / "units" / jid)
        p._atomic_json(path, progress)
    metadata = _metadata(projects, training, fits, staged)
    provenance = {}
    for role, project in projects.items():
        source = project / p._CONTROL_REL
        relative = Path("analysis_provenance") / ("owner_" + role) / "parallel_continuation"
        provenance[role] = {"original_path": str(source), "copied_path": relative.as_posix(), "available": source.exists()}
        if source.exists():
            hashes = p._tree_hashes(source)
            p._copy_exact(source, staged / relative, hashes)
            metadata["copied_file_hashes"].update({(relative / name).as_posix(): sha for name, sha in hashes.items()})
            provenance[role]["file_hashes"] = hashes
    marker = p._read(merged / "merge_manifest.json")
    marker.update(terminal_snapshot_inputs_are_temporary=True,
                  owner_source_roots={r: str(v / p._RESULT_REL) for r, v in projects.items()},
                  terminal_snapshot_receipts=snapshots, external_metadata_only_preparation=True)
    p._atomic_json(merged / "merge_manifest.json", marker)
    # Retain the COMPLETE expected inventory; exclusions must never manufacture readiness.
    supplement = {"schema": "pets_analysis_exclusions_v1", "excluded_units": excluded,
        "interpretation": "For these IDs, core not_started means absent from terminal export, NOT owner execution history.",
        "owner_trees_retained": True, "full_expected_inventory_retained": True}
    p._atomic_json(merged / "excluded_units.json", supplement)
    p._atomic_json(staged / "excluded_units.json", supplement)
    lines = ["# Evidence excluded from the terminal analysis archive", "",
        "Read this supplement together with every core analysis progress table. Owners were required to stop before snapshotting.", "",
        "The full expected workload remains in expected_units.json. For the entries below, core `not_started` means **absent from this terminal-only archive**, not that execution never began. The durable owner status is shown explicitly. Pending/error units remain pending/error; a complete method summary can still be excluded when required validation is unsealed.", "",
        "| Owner | Framework | Condition | Stage | Rep/block | Durable owner status | Exclusion reason |",
        "| --- | --- | --- | --- | --- | --- | --- |"]
    for row in excluded:
        i = row["identity"]
        values = [row["owner"], i["framework"], i["condition"], i["stage"],
                  i.get("tester_rep") or i.get("training_block") or "population",
                  row["durable_status"], row["export_exclusion_reason"]]
        lines.append("| " + " | ".join(str(v).replace("|", "\\|") for v in values) + " |")
    lines += ["", "Full IDs, durable last hashes, reasons and original owner paths are in excluded_units.json.", "",
        "Preparation JSON metadata includes referenced assets from included and excluded histories and their native dependencies. Original creation costs are unchanged. Native checkpoint/history payloads and tester-fit pickles were not installed, so this project cannot resume experiments.", "",
        "Core cost tables include only assets referenced by imported terminal units and omit excluded units' execution costs. Full-campaign accounting still requires the excluded owner evidence. Available external runtime/precision/reference receipts are copied separately under analysis_provenance; this does not establish hardware equivalence.", "",
        "No analysis was run by this preparation function. No final-study completeness or hardware equivalence is asserted.", ""]
    text = "\n".join(lines)
    (staged / "EXCLUDED_EVIDENCE.md").write_text(text, encoding="utf-8")
    (merged / "EXCLUDED_EVIDENCE.md").write_text(text, encoding="utf-8")
    receipt = {"schema": "pets_preparation_metadata_analysis_archive_v1", "created_at": p._now(),
        "mode": "analysis_only", "continuation_allowed": False, "metadata_only_preparation_assets": True,
        "study_id": p.KNOWN_STUDY_ID, "source_id": p.KNOWN_SOURCE_ID,
        "scientific_config_id": p.KNOWN_SCIENTIFIC_ID, "subject_id": p.KNOWN_SUBJECT_ID,
        "owner_projects": {r: str(v) for r, v in projects.items()}, "analysis_project": str(target),
        "source_signatures": before, "terminal_snapshots": snapshots, "preparation_metadata": metadata,
        "runtime_provenance": provenance, "core_cost_tables_scope": "imported_terminal_unit_consumers_only",
        "excluded_unit_count": len(excluded), "full_expected_inventory_retained": True,
        "analysis_launched": False, "writers_required_stopped": True, "distributed_lock_provided": False,
        "terminal_snapshot_inputs_are_temporary": True,
        "core_absence_labels_require_exclusion_supplement": True}
    p._atomic_json(staged / "ANALYSIS_ONLY.json", receipt)
    (staged / "README_ANALYSIS_ONLY.md").write_text(
        "# Analysis-only project — do not resume\n\nRead EXCLUDED_EVIDENCE.md before interpreting progress. "
        "Full preparation payloads remain at their original owners. The JSON metadata preserves creation costs; "
        "it does not install trainable or executable assets. Use pets_revision.analysis.analyze on the canonical "
        "results directory, writing outputs outside the raw result tree. This archive is not proof of ten-run completion.\n",
        encoding="utf-8")
    for rel, digest in metadata["copied_file_hashes"].items():
        if p._sha(staged / rel) != digest:
            raise p.ParallelContinuationError(f"Copied metadata changed: {rel}; staging retained: {work}")
    if {r: _signature(v) for r, v in projects.items()} != before:
        raise p.ParallelContinuationError(f"Owner evidence changed; stop writers. Staging retained: {work}")
    p.verify_frozen_source(manifests["A"])
    # Exclusive reservation prevents replacing any pre-existing analysis directory.
    target.mkdir()
    staged.rename(target)
    shutil.rmtree(work)
    return target / p._RESULT_REL
