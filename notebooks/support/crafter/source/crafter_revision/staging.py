"""Read-only bounded source discovery and selective verified local staging.

No writes enter the shared source. A ZIP's central directory is read once for
an inventory. Replay/optimizer/history are excluded from acting imports unless
they are inseparable inside a native monolithic agent pickle (reported).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
import zipfile
from pathlib import Path, PurePosixPath

from .util import EvidenceError, PrerequisiteMissing, copy_verified, digest, file_hash, inside, now, read_json, write_json

RELATIVE_SUBJECT = Path("dreamerv3/crafter")
ROOT_CANDIDATES = [
    "/content/drive/MyDrive/mbrl-testing-frameworks-empirical-study/agents",
    "/content/drive/MyDrive/agents",
]
METADATA_NAMES = {"config.yaml", "config.yml", "config.json", "env_spec.json",
                  "manifest.json", "source_manifest.json", "SOURCE_MANIFEST.json",
                  "requirements.txt", "pip_freeze.txt", "git_commit.txt", "provenance.json"}


def discover_agents_root(explicit=None):
    candidates = [str(explicit)] if explicit else ROOT_CANDIDATES
    valid = []
    for candidate in candidates:
        root = Path(candidate)
        if (root / RELATIVE_SUBJECT).is_dir():
            valid.append(root)
    if not valid:
        raise PrerequisiteMissing(
            "Crafter source folder is not visible. Mount Drive in the receiving account and check "
            "the shortcut mbrl-testing-frameworks-empirical-study/agents/dreamerv3/crafter. "
            "Set ORIGINAL_AGENTS_ROOT to the directory ending in agents.", artifact=candidates)
    resolved = {str(p.resolve()) for p in valid}
    if len(resolved) > 1:
        # Do not guess among two independent trained subjects.
        raise EvidenceError(f"Multiple agent roots found; select ORIGINAL_AGENTS_ROOT: {list(map(str, valid))}")
    return valid[0]


def inventory(config, metadata_dir=None, heartbeat=None):
    root = discover_agents_root(config["source"].get("agents_root"))
    subject = root / RELATIVE_SUBJECT
    project = Path(config["project_root"])
    if inside(project, subject) or inside(subject, project):
        raise EvidenceError("Revision results and shared source must be separate trees")
    explicit_archive = config["source"].get("archive_path")
    archives = [Path(explicit_archive)] if explicit_archive else sorted(subject.glob("*.zip"))
    preferred = [p for p in archives if p.name == "crafter_full_complete.zip"]
    if not explicit_archive and len(preferred) == 1:
        archives = preferred
    if len(archives) > 1:
        raise EvidenceError(f"Select one archive explicitly; found {list(map(str, archives))}")
    if archives:
        path = archives[0]
        if not path.is_file() or not inside(path, subject):
            raise EvidenceError("Selected source archive must exist in the Crafter subject folder")
        st = path.stat()
        source_signature = {"path": str(path), "bytes": st.st_size, "mtime_ns": st.st_mtime_ns}
        cache = Path(metadata_dir) / "source_inventory.json" if metadata_dir else None
        if cache and cache.exists():
            old = read_json(cache)
            if old.get("source_signature") == source_signature:
                return old
        if heartbeat:
            heartbeat(phase="reading_archive_index", source=str(path))
        with zipfile.ZipFile(path) as z:
            entries = []
            names = set()
            for info in z.infolist():
                if info.is_dir():
                    continue
                p = PurePosixPath(info.filename)
                if p.is_absolute() or ".." in p.parts or "\\" in info.filename:
                    raise EvidenceError("Unsafe archive member")
                if info.filename in names:
                    raise EvidenceError(f"Duplicate archive member: {info.filename}")
                names.add(info.filename)
                entries.append({"name": info.filename, "size_bytes": info.file_size,
                                "compressed_bytes": info.compress_size, "crc32": info.CRC})
        result = {"source_kind": "zip", "source_root": str(root), "subject_directory": str(subject),
                  "source_signature": source_signature, "archive_path": str(path),
                  "members": entries, "inventory_at": now(),
                  "index_id": digest(entries), "source_read_only": True}
    else:
        entries = []
        # Only this selected subject is traversed; never scan MyDrive or sibling agents.
        for path in sorted(subject.rglob("*")):
            if path.is_file():
                st = path.stat()
                entries.append({"name": str(path.relative_to(subject)), "size_bytes": st.st_size,
                                "mtime_ns": st.st_mtime_ns})
        result = {"source_kind": "directory", "source_root": str(root),
                  "subject_directory": str(subject), "members": entries,
                  "inventory_at": now(), "index_id": digest(entries), "source_read_only": True}
    if metadata_dir:
        write_json(Path(metadata_dir) / "source_inventory.json", result)
    return result


def select_inference_members(inv, checkpoint_member=None):
    names = {m["name"] for m in inv["members"]}
    config_names = [n for n in names if PurePosixPath(n).name in ("config.yaml", "config.yml", "config.json")]
    agents = [n for n in names if PurePosixPath(n).name == "agent.pkl"]
    complete = [n for n in agents if str(PurePosixPath(n).parent / "done") in names]
    if checkpoint_member:
        candidate = checkpoint_member.rstrip("/")
        if not candidate.endswith("agent.pkl"):
            candidate += "/agent.pkl"
        if candidate not in names:
            raise PrerequisiteMissing(f"Selected checkpoint missing: {candidate}")
        selected = candidate
        if str(PurePosixPath(selected).parent / "done") not in names:
            raise EvidenceError("Selected elements checkpoint has no completion marker 'done'")
    elif len(complete) == 1:
        selected = complete[0]
    elif len(complete) > 1:
        # Source elements checkpoints are numeric IDs; select latest only if numerically ordered.
        parents = [PurePosixPath(n).parent.name for n in complete]
        if all(p.isdigit() for p in parents):
            selected = max(complete, key=lambda n: int(PurePosixPath(n).parent.name))
        else:
            raise EvidenceError("Several completed checkpoints exist. Select CHECKPOINT_MEMBER explicitly; "
                                "lexicographic 'latest' is not proof of training chronology: " + str(complete))
    else:
        raise PrerequisiteMissing("No completed native elements checkpoint with agent.pkl + done was found. "
                                  "The saved inventory identifies exact members; do not train or substitute a policy.",
                                  artifact={"agent_candidates": agents})
    parent = PurePosixPath(selected).parent
    # Prefer nearest ancestor configuration, not an unrelated run's file.
    near = []
    for ancestor in [parent, *parent.parents]:
        near = [n for n in config_names if PurePosixPath(n).parent == ancestor]
        if near:
            break
    if len(near) != 1:
        if len(config_names) == 1:
            near = config_names
        else:
            raise EvidenceError(f"Checkpoint configuration is ambiguous: {config_names}")
    required = {selected, str(parent / "done"), near[0]}
    metadata = {n for n in names if PurePosixPath(n).name in METADATA_NAMES
                and len(PurePosixPath(n).parts) <= 4 and "replay" not in n.lower()}
    required |= metadata
    return {"members": sorted(required), "agent_member": selected,
            "config_member": near[0], "checkpoint_directory_member": str(parent),
            "selection_rationale": "Explicit member or sole/latest numeric completed native checkpoint",
            "excluded_files": len(names - required),
            "selected_bytes": sum(m["size_bytes"] for m in inv["members"] if m["name"] in required),
            "monolithic_agent_pickle": True}


def stage_inference(inv, config, local_root, heartbeat=None):
    selection = select_inference_members(inv, config["source"].get("checkpoint_member"))
    reused = stage_persistent_inference_cache(inv, selection, config, local_root, heartbeat)
    if reused is not None:
        return reused
    key = digest({"index_id": inv["index_id"], "selection": selection})
    destination = Path(local_root) / "source" / key[:20]
    manifest_path = destination / "staged_manifest.json"
    if manifest_path.exists():
        old = read_json(manifest_path)
        # Hashing occurred at publication. Cheap unchanged local hit; recovery on a fresh runtime reimports.
        if all(Path(f["path"]).is_file() and Path(f["path"]).stat().st_size == f["size_bytes"]
               and Path(f["path"]).stat().st_mtime_ns == f["local_mtime_ns"] for f in old["files"]):
            return old
        raise EvidenceError("Staged source files changed. Use a new local staging directory, preserving evidence")
    destination.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(destination).free
    if free < selection["selected_bytes"] + 512 * 1024**2:
        raise EvidenceError(f"Insufficient local disk: need at least {selection['selected_bytes']} selected bytes")
    indexed = {m["name"]: m for m in inv["members"]}
    files = []
    z = zipfile.ZipFile(inv["archive_path"]) if inv["source_kind"] == "zip" else None
    try:
        for name in selection["members"]:
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if heartbeat:
                heartbeat(phase="staging_selected_checkpoint", member=name,
                          selected_bytes=selection["selected_bytes"])
            source = z.open(name) if z else (Path(inv["subject_directory"]) / name).open("rb")
            h, count, last = hashlib.sha256(), 0, time.monotonic()
            temporary = target.with_name(target.name + ".partial")
            with source, temporary.open("wb") as out:
                while block := source.read(8 * 1024 * 1024):
                    out.write(block); h.update(block); count += len(block)
                    if heartbeat and time.monotonic() - last >= 30:
                        heartbeat(phase="staging_selected_checkpoint", member=name, bytes_copied=count)
                        last = time.monotonic()
                out.flush(); os.fsync(out.fileno())
            if count != indexed[name]["size_bytes"]:
                raise EvidenceError("Selected member size mismatch")
            if file_hash(temporary, heartbeat) != h.hexdigest():
                raise EvidenceError("Selected member copy hash mismatch")
            os.replace(temporary, target)
            files.append({"member": name, "path": str(target), "sha256": h.hexdigest(),
                          "size_bytes": count, "local_mtime_ns": target.stat().st_mtime_ns})
    finally:
        if z:
            z.close()
    source_commit = config["source"].get("source_commit")
    inferred_provenance = []
    for item in files:
        if Path(item["path"]).name in ("git_commit.txt", "source_manifest.json", "SOURCE_MANIFEST.json", "provenance.json"):
            text = Path(item["path"]).read_text(errors="replace")[:200000]
            matches = re.findall(r"(?<![a-fA-F0-9])[a-fA-F0-9]{40}(?![a-fA-F0-9])", text)
            inferred_provenance.append({"member": item["member"], "candidate_commits": matches})
    result = {"artifact_id": digest([{k: f[k] for k in ("member", "sha256", "size_bytes")} for f in files]),
              "config_path": str(destination / selection["config_member"]),
              "checkpoint_dir": str(destination / selection["checkpoint_directory_member"]),
              "source_commit": source_commit, "source_commit_status": "declared" if source_commit else "unverified",
              "source_provenance_candidates": inferred_provenance,
              "files": files, "source_inventory_id": inv["index_id"], "selection": selection,
              "staged_at": now(), "monolithic_import_note":
              "agent.pkl may embed optimizer leaves; one import may need host RAM for them. "
              "The backend extracts a checked inference cache once; no replay directory is staged."}
    write_json(manifest_path, result, immutable=True)
    return result


def _export_locator(config):
    return (Path(config["project_root"]) / "dreamerv3_crafter" / config["study_id"] /
            "metadata" / "inference_export.json")


def publish_inference_cache(inv, staged, config, heartbeat=None):
    """After verified native import, publish a reusable acting-only source pointer."""
    if staged.get("inference_only"):
        return
    cache_root = config.get("backend", {}).get("inference_cache_dir")
    if not cache_root:
        return
    directory = Path(cache_root) / staged["artifact_id"]
    manifest_path = directory / "manifest.json"
    weights_path = directory / "acting.npz"
    if not manifest_path.exists() or not weights_path.exists():
        raise EvidenceError("Backend did not publish the expected verified inference cache")
    manifest = read_json(manifest_path)
    if manifest["artifact_id"] != staged["artifact_id"] or file_hash(weights_path, heartbeat) != manifest["cache_sha256"]:
        raise EvidenceError("Inference cache publication integrity failure")
    cfg = directory / ("source_config" + Path(staged["config_path"]).suffix)
    cfg_hash = copy_verified(staged["config_path"], cfg, heartbeat=heartbeat)
    locator = {"source_index_id": inv["index_id"], "source_signature": inv.get("source_signature"),
               "artifact_id": staged["artifact_id"], "selection": staged["selection"],
               "inference_cache_manifest": str(manifest_path), "manifest_sha256": file_hash(manifest_path),
               "inference_weights_path": str(weights_path), "weights_sha256": manifest["cache_sha256"],
               "config_path": str(cfg), "config_sha256": cfg_hash,
               "source_commit": staged.get("source_commit"),
               "source_provenance": staged.get("source_provenance", "recovered-compatible source; historical commit not established by weights alone"),
               "created_at": now()}
    write_json(_export_locator(config), locator)


def stage_persistent_inference_cache(inv, selection, config, local_root, heartbeat=None):
    locator_path = _export_locator(config)
    # Explicit authenticated acting-cache reuse imports tensors, not outcomes.
    reused_locator = config.get("backend", {}).get("reuse_inference_export")
    if not locator_path.exists() and reused_locator:
        locator_path = Path(reused_locator)
    if not locator_path.exists():
        return None
    locator = read_json(locator_path)
    if locator["source_index_id"] != inv["index_id"] or locator["selection"] != selection:
        return None
    if locator.get("source_signature") != inv.get("source_signature"):
        return None
    manifest_source = Path(locator["inference_cache_manifest"])
    if not manifest_source.exists() or file_hash(manifest_source) != locator["manifest_sha256"]:
        raise EvidenceError("Persistent inference-cache metadata changed; preserve evidence and reimport explicitly")
    target = Path(local_root) / "verified_inference" / locator["artifact_id"]
    target.mkdir(parents=True, exist_ok=True)
    receipt_path = target / "local_receipt.json"
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        if all(Path(f["path"]).exists() and Path(f["path"]).stat().st_size == f["size_bytes"]
               and Path(f["path"]).stat().st_mtime_ns == f["mtime_ns"] for f in receipt["files"]):
            return receipt["staged_manifest"]
    selected = [(locator["config_path"], target / Path(locator["config_path"]).name, locator["config_sha256"]),
                (locator["inference_weights_path"], target / "acting.npz", locator["weights_sha256"]),
                (str(manifest_source), target / "manifest.json", locator["manifest_sha256"])]
    records = []
    for source, dest, sha in selected:
        if heartbeat:
            heartbeat(phase="reusing_verified_acting_cache", member=str(dest.name), reused=True)
        copy_verified(source, dest, expected_hash=sha, heartbeat=heartbeat)
        st = dest.stat()
        records.append({"path": str(dest), "sha256": sha, "size_bytes": st.st_size, "mtime_ns": st.st_mtime_ns})
    staged = {"inference_only": True, "artifact_id": locator["artifact_id"],
              "inference_cache_manifest": str(target / "manifest.json"),
              "inference_weights_path": str(target / "acting.npz"), "config_path": str(selected[0][1]),
              "source_commit": locator.get("source_commit"), "source_provenance": locator.get("source_provenance"),
              "source_inventory_id": inv["index_id"], "selection": selection, "files": records,
              "original_pickle_reloaded": False, "recovery_verified": True,
              "verified_cache_locator": str(locator_path),
              "staged_at": now()}
    write_json(receipt_path, {"staged_manifest": staged, "files": records})
    return staged


def stage_learning_members(inv, members, target_dir, heartbeat=None):
    """Explicit native consumer only: no automatic history/replay expansion."""
    names = {m["name"] for m in inv["members"]}
    if not members or not set(members).issubset(names):
        raise PrerequisiteMissing("Native learner staging needs an explicit existing-member list")
    target_dir = Path(target_dir)
    result = []
    z = zipfile.ZipFile(inv["archive_path"]) if inv["source_kind"] == "zip" else None
    try:
        for name in members:
            p = PurePosixPath(name)
            if p.is_absolute() or ".." in p.parts:
                raise EvidenceError("Unsafe learner member")
            target = target_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if heartbeat:
                heartbeat(phase="staging_native_learner", member=name)
            source = z.open(name) if z else (Path(inv["subject_directory"]) / name).open("rb")
            tmp = target.with_suffix(target.suffix + ".partial")
            with source, tmp.open("wb") as out:
                shutil.copyfileobj(source, out, 8 * 1024 * 1024)
            sha = file_hash(tmp, heartbeat)
            if target.exists() and file_hash(target, heartbeat) != sha:
                raise EvidenceError("Conflicting existing learner artifact")
            os.replace(tmp, target)
            result.append({"path": str(target), "member": name, "sha256": sha,
                           "size_bytes": target.stat().st_size})
    finally:
        if z:
            z.close()
    return result
