"""Read-only recovery and explicit identity for the MuZero LunarLander subject.

An extension is not a serialization format. A ``.checkpoint.zip`` can be a
native torch archive or an outer archive containing a checkpoint. Neither a
filename nor matching tensor shapes proves a historical training identity.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile, is_zipfile


KNOWN_NOTEBOOK_CHECKPOINT_SHA256 = "e35caa344e5128ff087e7c4c65e6a202a4f9a3f5f57ddc24aa3f9f55a027e3db"
CANDIDATE_SOURCE_COMMIT = "0825bd544fc172a2e2dcc96d43711123222c4a2f"
SUBJECT_RELATIVE = Path("muzero/lunalander")


class ProvenanceError(RuntimeError):
    """A source/identity problem; never recoded as an agent failure."""


def sha256_file(path, block_size=4 * 1024 * 1024):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(block_size), b""):
            h.update(block)
    return h.hexdigest()


def canonical_id(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def json_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False))
    os.replace(temporary, path)


def resolve_subject_directory(original_agents_root=None):
    """Inspect only the selected subject; support either shared-folder shortcut."""
    proposed = []
    if original_agents_root:
        p = Path(original_agents_root)
        proposed.extend([p / SUBJECT_RELATIVE, p / "agents" / SUBJECT_RELATIVE])
        if p.name == "lunalander" and p.parent.name == "muzero":
            proposed.append(p)
    else:
        proposed.extend([
            Path("/content/drive/MyDrive/agents") / SUBJECT_RELATIVE,
            Path("/content/drive/MyDrive/mbrl-testing-frameworks-empirical-study/agents") / SUBJECT_RELATIVE,
        ])
    found = list(dict.fromkeys(p.resolve() for p in proposed if p.is_dir()))
    if len(found) != 1:
        raise ProvenanceError("Expected one selected muzero/lunalander directory; found "
                              f"{[str(p) for p in found]}. Checked {[str(p) for p in proposed]}.")
    return found[0]


def inspect_serialization(path):
    path = Path(path)
    summary = {"filename": path.name, "bytes": path.stat().st_size}
    if not is_zipfile(path):
        with path.open("rb") as f:
            magic = f.read(8).hex()
        return {**summary, "format": "nonzip_torch_or_pickle", "magic": magic}
    with ZipFile(path) as z:
        names = z.namelist()
        if any(n.endswith("/data.pkl") or n == "data.pkl" for n in names) and any(
                n.endswith("/version") or n == "version" for n in names):
            return {**summary, "format": "torch_zip", "members": len(names)}
        candidates = [i.filename for i in z.infolist() if not i.is_dir() and
                      (i.filename.endswith((".checkpoint", ".pt", ".pth")) or
                       i.filename.endswith(".checkpoint.zip"))]
        return {**summary, "format": "outer_zip", "members": len(names),
                "checkpoint_members": candidates}


def inventory_subject(original_agents_root=None):
    root = resolve_subject_directory(original_agents_root)
    records = []
    for path in sorted(root.rglob("*")):
        # This traversal is confined to the selected agent; it never loads tensors.
        if not path.is_file():
            continue
        lower = path.name.lower()
        if lower.endswith((".checkpoint", ".checkpoint.zip", ".pt", ".pth", ".json", ".yaml", ".yml", ".toml", ".py")):
            records.append({"path": str(path.relative_to(root)), "bytes": path.stat().st_size})
    return {"subject_directory": str(root), "files": records,
            "historical_provenance_present": (root / "subject_provenance.json").is_file()}


def select_checkpoint(subject_directory, requested=None):
    root = Path(subject_directory)
    if requested:
        p = Path(requested)
        if not p.is_absolute():
            p = root / p
        if not p.is_file():
            raise ProvenanceError(f"Explicit checkpoint does not exist: {p}")
        return p
    # No ranking by filename digits, timestamps, or optimistic 'best' guesses.
    candidates = [p for p in root.rglob("*") if p.is_file() and
                  p.name.endswith((".checkpoint", ".checkpoint.zip", ".pt", ".pth"))]
    if len(candidates) != 1:
        raise ProvenanceError("Set checkpoint_path to an exact artifact; candidates=" +
                              repr([str(p.relative_to(root)) for p in candidates]))
    return candidates[0]


def stage_checkpoint(source, local_root, expected_sha256=None, archive_member=None):
    """Stage one selected artifact. Rehash on changed stat/recovery, not per episode."""
    source, local_root = Path(source), Path(local_root)
    local_root.mkdir(parents=True, exist_ok=True)
    stat = source.stat()
    key = canonical_id({"path": str(source.resolve())})[:20]
    marker = local_root / f"import_{key}.json"
    signature = {"path": str(source.resolve()), "bytes": stat.st_size,
                 "mtime_ns": stat.st_mtime_ns}
    if marker.exists():
        previous = json.loads(marker.read_text())
        staged = Path(previous["staged_path"])
        if previous.get("source_signature") == signature and staged.exists():
            if expected_sha256 and previous["source_sha256"] != expected_sha256:
                raise ProvenanceError("Cached source hash differs from declared checkpoint.")
            # Validate immutable local bytes once per recovery/load, never per case.
            if sha256_file(staged) != previous["staged_sha256"]:
                raise ProvenanceError("Staged checkpoint changed; preserve evidence and re-import explicitly.")
            return staged, {**previous, "reused": True}
    digest = sha256_file(source)
    if expected_sha256 and digest != expected_sha256:
        raise ProvenanceError(f"Checkpoint hash mismatch: expected {expected_sha256}, observed {digest}")
    fmt = inspect_serialization(source)
    destination = local_root / f"checkpoint_{digest[:20]}.checkpoint"
    if fmt["format"] == "outer_zip":
        choices = fmt["checkpoint_members"]
        selected = archive_member if archive_member else (choices[0] if len(choices) == 1 else None)
        if selected not in choices:
            raise ProvenanceError(f"Outer archive requires exact archive_member; candidates={choices}")
        member_path = Path(selected)
        if member_path.is_absolute() or ".." in member_path.parts:
            raise ProvenanceError("Unsafe archive member path.")
        with ZipFile(source) as z, z.open(selected) as inp, destination.open("wb") as out:
            shutil.copyfileobj(inp, out, length=4 * 1024 * 1024)
        fmt["selected_member"] = selected
        nested = inspect_serialization(destination)
        if nested["format"] == "outer_zip":
            raise ProvenanceError("Nested outer archive requires explicit independent extraction/identity.")
    else:
        shutil.copyfile(source, destination)
    receipt = {"source_signature": signature, "source_sha256": digest,
               "matches_observed_public_inventory": digest == KNOWN_NOTEBOOK_CHECKPOINT_SHA256,
               "serialization": fmt, "staged_path": str(destination),
               "staged_sha256": sha256_file(destination), "reused": False}
    json_write(marker, receipt)
    return destination, receipt


def check_source_tree(root, expected_commit=None):
    root = Path(root)
    required = ("models.py", "self_play.py", "games/lunarlander.py", "games/abstract_game.py")
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise ProvenanceError(f"Incomplete MuZero source tree {root}: missing {missing}")
    manifest_path = root / "SOURCE_MANIFEST.json"
    supplied = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    actual = {name: sha256_file(root / name) for name in required}
    for name, digest in supplied.get("files", {}).items():
        if name in actual and actual[name] != digest:
            raise ProvenanceError(f"MuZero source hash conflict: {name}")
    commit = supplied.get("commit")
    git_dir = root / ".git"
    if git_dir.is_dir():
        import subprocess
        commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--"] + list(required), text=True).strip()
        if dirty:
            raise ProvenanceError("Selected MuZero source has local changes; export and hash them as a separate source identity.")
    if expected_commit and commit != expected_commit:
        raise ProvenanceError(f"Expected source commit {expected_commit}; observed {commit}")
    return {"path": str(root), "commit": commit, "files": actual,
            "source_id": canonical_id(actual), "reconstruction_candidate": supplied.get("historical_match") is False}


def recover_manifest(subject_directory, profile):
    root, profile = Path(subject_directory), dict(profile or {})
    sidecar = Path(profile.get("provenance_path") or root / "subject_provenance.json")
    if profile.get("provenance_path") and not sidecar.is_absolute():
        sidecar = root / sidecar
    provenance = json.loads(sidecar.read_text()) if sidecar.exists() else {}
    effective = dict(provenance)
    effective.update({k: v for k, v in profile.items() if v is not None and
                      not (k in {"effective_config", "environment_manifest"} and v == {} and provenance.get(k))})
    effective["provenance_path"] = str(sidecar) if sidecar.exists() else None
    mode = effective.get("subject_identity_mode", "historical_verified")
    blockers = []
    if mode == "historical_verified":
        for field in ("checkpoint_sha256", "source_commit", "effective_config", "environment_manifest", "historical_evidence"):
            if not effective.get(field):
                blockers.append(f"Missing {field} for historical identity.")
        for entry in effective.get("historical_evidence", []):
            if not isinstance(entry, dict) or not entry.get("path") or not entry.get("sha256"):
                blockers.append("Historical evidence entries need a real path and sha256.")
                continue
            path = Path(entry["path"])
            path = path if path.is_absolute() else root / path
            if not path.is_file() or sha256_file(path) != entry["sha256"]:
                blockers.append(f"Historical evidence missing or changed: {entry['path']}")
        env_fields = {"raw_class", "game_source_sha256", "gym_version", "box2d_version",
                      "action_mapping", "outer_wrappers", "wind_enabled"}
        if effective.get("environment_manifest") and not env_fields <= set(effective["environment_manifest"]):
            blockers.append("Historical environment manifest needs fields " +
                            repr(sorted(env_fields-set(effective["environment_manifest"]))))
    elif mode == "reconstructed_declared":
        if not effective.get("reconstruction_rationale"):
            blockers.append("A declared reconstruction requires a rationale and separate subject ID.")
    else:
        blockers.append(f"Unrecognized subject_identity_mode={mode!r}")
    return effective, blockers


def safe_torch_load(path, trust_checkpoint_pickle=False):
    """Prefer weights-only loading. Never monkey-patch torch.load globally."""
    import torch
    import numpy as np
    from importlib import import_module
    multiarray = import_module("numpy._core.multiarray" if hasattr(np, "_core") else "numpy.core.multiarray")
    memory_map = inspect_serialization(path)["format"] == "torch_zip"
    try:
        # Existing MuZero saves may contain numpy scalar training counters.
        safe_types = [multiarray.scalar, np.dtype, type(np.dtype("float64")),
                      type(np.dtype("float32")), type(np.dtype("int64"))]
        with torch.serialization.safe_globals(safe_types):
            value = torch.load(path, map_location="cpu", weights_only=True, mmap=memory_map)
    except Exception as exc:
        if not trust_checkpoint_pickle:
            raise ProvenanceError("Restricted checkpoint load failed. Inspect the serialization report; "
                                  "if this is your trusted original artifact, explicitly set "
                                  f"trust_checkpoint_pickle=True. Original error: {type(exc).__name__}: {exc}") from exc
        value = torch.load(path, map_location="cpu", weights_only=False, mmap=memory_map)
    if not isinstance(value, dict) or not isinstance(value.get("weights"), dict):
        raise ProvenanceError("Checkpoint must contain a weights state dict; no random network fallback.")
    return value
